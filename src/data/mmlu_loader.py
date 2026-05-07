"""MMLU dataset loading and ICL prompt formatting."""

import random
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

ANSWER_LETTERS = ["A", "B", "C", "D"]

# Subjects to exclude from the ICL demo pool when building eval pairs
# (keeps at least 10 distinct subjects for cross-task contrast).
_MMLU_SUBJECTS_CACHE: Optional[List[str]] = None


def _get_all_subjects() -> List[str]:
    global _MMLU_SUBJECTS_CACHE
    if _MMLU_SUBJECTS_CACHE is None:
        ds = load_dataset("cais/mmlu", "all", split="validation")
        _MMLU_SUBJECTS_CACHE = sorted(set(ds["subject"]))
    return _MMLU_SUBJECTS_CACHE


def format_mmlu_example(question: str, choices: List[str], answer_idx: Optional[int] = None) -> str:
    """Format one MMLU example as a prompt string.

    If answer_idx is None, the answer line is omitted (query mode).
    """
    lines = [f"Question: {question}"]
    for letter, choice in zip(ANSWER_LETTERS, choices):
        lines.append(f"{letter}. {choice}")
    if answer_idx is not None:
        lines.append(f"Answer: {ANSWER_LETTERS[answer_idx]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def build_icl_prompt(
    demos: List[Dict],
    query: Dict,
    n_shot: int,
) -> str:
    """Concatenate n_shot demo examples followed by the query (no answer).

    demos: list of dicts with keys {question, choices, answer}
    query: dict with same keys (answer used for evaluation, not in prompt)
    """
    demo_texts = []
    for demo in demos[:n_shot]:
        demo_texts.append(
            format_mmlu_example(demo["question"], demo["choices"], demo["answer"])
        )
    query_text = format_mmlu_example(query["question"], query["choices"], answer_idx=None)
    return "\n\n".join(demo_texts) + "\n\n" + query_text


class MMLUDataset(Dataset):
    """Tokenised MMLU dataset for fine-tuning (causal LM, answer token as label)."""

    def __init__(
        self,
        examples: List[Dict],
        demos_by_subject: Dict[str, List[Dict]],
        tokenizer,
        n_shot: int,
        max_seq_len: int,
        seed: int = 42,
    ):
        self.examples = examples
        self.demos_by_subject = demos_by_subject
        self.tokenizer = tokenizer
        self.n_shot = n_shot
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        subject = ex["subject"]

        # Sample n_shot demos from the same subject (exclude the current example).
        subject_pool = [e for e in self.demos_by_subject.get(subject, []) if e is not ex]
        if len(subject_pool) < self.n_shot:
            # Fall back to any subject if this one has too few examples.
            subject_pool = [e for e in sum(self.demos_by_subject.values(), []) if e is not ex]
        demos = self.rng.sample(subject_pool, min(self.n_shot, len(subject_pool)))

        prompt = build_icl_prompt(demos, ex, n_shot=self.n_shot)
        # Append the answer letter so the model is trained on the full token.
        full_text = prompt + " " + ANSWER_LETTERS[ex["answer"]]

        enc = self.tokenizer(
            full_text,
            max_length=self.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Label = input shifted by 1; mask everything except the final answer token.
        labels = input_ids.clone()
        labels[:-1] = -100  # only train on the last token (the answer letter)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "answer_idx": ex["answer"],
        }


class MMLUEvalDataset(Dataset):
    """MMLU eval dataset — returns a prompt (no answer) + the correct answer index."""

    def __init__(
        self,
        examples: List[Dict],
        demos_by_subject: Dict[str, List[Dict]],
        tokenizer,
        n_shot: int,
        max_seq_len: int,
        seed: int = 42,
    ):
        self.examples = examples
        self.demos_by_subject = demos_by_subject
        self.tokenizer = tokenizer
        self.n_shot = n_shot
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        ex = self.examples[idx]
        subject = ex["subject"]

        subject_pool = [e for e in self.demos_by_subject.get(subject, []) if e is not ex]
        if len(subject_pool) < self.n_shot:
            subject_pool = [e for e in sum(self.demos_by_subject.values(), []) if e is not ex]
        demos = self.rng.sample(subject_pool, min(self.n_shot, len(subject_pool)))

        prompt = build_icl_prompt(demos, ex, n_shot=self.n_shot)

        enc = self.tokenizer(
            prompt,
            max_length=self.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "answer_idx": ex["answer"],
            "subject": subject,
        }


def collate_fn_pad(batch: List[Dict], pad_token_id: int) -> Dict[str, torch.Tensor]:
    """Right-pad a batch of variable-length sequences."""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if k in ("answer_idx",):
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        elif k == "subject":
            out[k] = [b[k] for b in batch]
        else:
            seqs = [b[k] for b in batch]
            max_len = max(s.size(0) for s in seqs)
            pad_val = 0 if k == "attention_mask" else pad_token_id
            if k == "labels":
                pad_val = -100
            padded = torch.full((len(seqs), max_len), pad_val, dtype=seqs[0].dtype)
            for i, s in enumerate(seqs):
                padded[i, : s.size(0)] = s
            out[k] = padded
    return out


def load_mmlu(
    tokenizer,
    n_train: int,
    n_eval: int,
    n_shot: int,
    max_seq_len: int,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Return (train_loader, eval_loader) for MMLU."""
    rng = random.Random(seed)

    train_raw = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    val_raw = load_dataset("cais/mmlu", "all", split="validation")

    # Convert to list of plain dicts for easy manipulation.
    train_examples = [
        {"question": ex["question"], "choices": ex["choices"], "answer": ex["answer"], "subject": ex["subject"]}
        for ex in train_raw
    ]
    val_examples = [
        {"question": ex["question"], "choices": ex["choices"], "answer": ex["answer"], "subject": ex["subject"]}
        for ex in val_raw
    ]

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)
    train_examples = train_examples[:n_train]
    val_examples = val_examples[:n_eval]

    # Build demo pool per subject from the validation split (not overlapping with eval).
    demos_by_subject: Dict[str, List[Dict]] = {}
    for ex in val_examples + train_examples:
        demos_by_subject.setdefault(ex["subject"], []).append(ex)

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    train_ds = MMLUDataset(train_examples, demos_by_subject, tokenizer, n_shot, max_seq_len, seed)
    eval_ds = MMLUEvalDataset(val_examples, demos_by_subject, tokenizer, n_shot, max_seq_len, seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=4,  # overridden by trainer
        shuffle=True,
        collate_fn=lambda b: collate_fn_pad(b, pad_id),
        pin_memory=True,
        num_workers=2,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=8,
        shuffle=False,
        collate_fn=lambda b: collate_fn_pad(b, pad_id),
        pin_memory=True,
        num_workers=2,
    )
    return train_loader, eval_loader, demos_by_subject
