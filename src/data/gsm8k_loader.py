"""GSM8K dataset loading and ICL prompt formatting."""

import random
import re
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset


def extract_gsm8k_answer(answer_str: str) -> Optional[int]:
    """Extract the numeric answer after '####' in a GSM8K answer string."""
    match = re.search(r"####\s*([\d,]+)", answer_str)
    if match:
        return int(match.group(1).replace(",", ""))
    return None


def format_gsm8k_example(question: str, answer_str: Optional[str] = None) -> str:
    """Format one GSM8K example as a prompt string.

    If answer_str is None, omit the answer (query mode).
    We use a compact direct-answer format (no chain-of-thought) for training
    efficiency.  The numeric answer is placed after 'Answer:'.
    """
    lines = [f"Question: {question}"]
    if answer_str is not None:
        numeric = extract_gsm8k_answer(answer_str)
        lines.append(f"Answer: {numeric}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def build_gsm8k_icl_prompt(demos: List[Dict], query: Dict, n_shot: int) -> str:
    demo_texts = [
        format_gsm8k_example(d["question"], d["answer"]) for d in demos[:n_shot]
    ]
    query_text = format_gsm8k_example(query["question"], answer_str=None)
    return "\n\n".join(demo_texts) + "\n\n" + query_text


class GSM8KDataset(Dataset):
    """Tokenised GSM8K for fine-tuning (supervise all answer tokens, mask prompt)."""

    def __init__(
        self,
        examples: List[Dict],
        demo_pool: List[Dict],
        tokenizer,
        n_shot: int,
        max_seq_len: int,
        seed: int = 42,
    ):
        self.examples = examples
        self.demo_pool = demo_pool
        self.tokenizer = tokenizer
        self.n_shot = n_shot
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        demos = [d for d in self.demo_pool if d is not ex]
        demos = self.rng.sample(demos, min(self.n_shot, len(demos)))

        prompt = build_gsm8k_icl_prompt(demos, ex, self.n_shot)
        numeric_ans = extract_gsm8k_answer(ex["answer"])
        full_text = prompt + " " + str(numeric_ans)

        enc = self.tokenizer(
            full_text,
            max_length=self.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Determine the prompt boundary by tokenizing the prompt alone.
        # Masking up to prompt_len ensures ALL answer tokens (which may span
        # multiple sub-word tokens for numbers like 624 → ["6","2","4"]) are
        # supervised, rather than only the last token.
        prompt_enc = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )
        # Account for a BOS token prepended by the full-text tokenization.
        bos_offset = 1 if (
            len(input_ids) > 0
            and input_ids[0].item() == self.tokenizer.bos_token_id
        ) else 0
        prompt_len = prompt_enc["input_ids"].shape[1] + bos_offset

        labels = input_ids.clone()
        labels[:prompt_len] = -100  # mask prompt; supervise all answer tokens

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "numeric_answer": numeric_ans if numeric_ans is not None else -1,
        }


class GSM8KEvalDataset(Dataset):
    """GSM8K eval — prompt without answer, plus the ground-truth integer."""

    def __init__(
        self,
        examples: List[Dict],
        demo_pool: List[Dict],
        tokenizer,
        n_shot: int,
        max_seq_len: int,
        seed: int = 42,
    ):
        self.examples = examples
        self.demo_pool = demo_pool
        self.tokenizer = tokenizer
        self.n_shot = n_shot
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        ex = self.examples[idx]
        demos = [d for d in self.demo_pool if d is not ex]
        demos = self.rng.sample(demos, min(self.n_shot, len(demos)))

        prompt = build_gsm8k_icl_prompt(demos, ex, self.n_shot)
        numeric_ans = extract_gsm8k_answer(ex["answer"])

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
            "numeric_answer": numeric_ans if numeric_ans is not None else -1,
        }


def _collate_pad(batch: List[Dict], pad_id: int) -> Dict[str, torch.Tensor]:
    out = {}
    for k in batch[0]:
        if k == "numeric_answer":
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            seqs = [b[k] for b in batch]
            max_len = max(s.size(0) for s in seqs)
            pad_val = 0 if k == "attention_mask" else (-100 if k == "labels" else pad_id)
            padded = torch.full((len(seqs), max_len), pad_val, dtype=seqs[0].dtype)
            for i, s in enumerate(seqs):
                padded[i, : s.size(0)] = s
            out[k] = padded
    return out


def load_gsm8k(
    tokenizer,
    n_train: int,
    n_eval: int,
    n_shot: int,
    max_seq_len: int,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    rng = random.Random(seed)

    train_raw = load_dataset("gsm8k", "main", split="train")
    test_raw = load_dataset("gsm8k", "main", split="test")

    train_examples = [{"question": ex["question"], "answer": ex["answer"]} for ex in train_raw]
    test_examples = [{"question": ex["question"], "answer": ex["answer"]} for ex in test_raw]

    rng.shuffle(train_examples)
    rng.shuffle(test_examples)
    train_examples = train_examples[:n_train]
    test_examples = test_examples[:n_eval]

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    train_ds = GSM8KDataset(train_examples, train_examples, tokenizer, n_shot, max_seq_len, seed)
    eval_ds = GSM8KEvalDataset(test_examples, train_examples, tokenizer, n_shot, max_seq_len, seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        collate_fn=lambda b: _collate_pad(b, pad_id),
        pin_memory=True,
        num_workers=2,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=4,
        shuffle=False,
        collate_fn=lambda b: _collate_pad(b, pad_id),
        pin_memory=True,
        num_workers=2,
    )
    return train_loader, eval_loader
