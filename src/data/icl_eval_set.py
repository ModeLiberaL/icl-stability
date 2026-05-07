"""Build and persist the fixed ICL evaluation set used for the ICS probe and L_func_icl.

Each element is a triple (query, D1_text, D2_text) where:
  - query  : the question text (no answer) from MMLU
  - D1_text: 5-shot prompt prefix from the SAME subject as the query
  - D2_text: 5-shot prompt prefix from a DIFFERENT subject

D1 and D2 are tokenised, truncated/padded to exactly max_demo_tokens so that
the resulting attention distributions have the same support size.  This is a
deliberate design choice: equal-length prefixes ensure that the last-token
attention distributions for D1 and D2 are over identically sized position
spaces, making Frobenius-norm and KL comparisons well-defined.

The set is built once and saved to disk as a .pt file.  If the file already
exists it is loaded directly to ensure consistency across E1 and E2 runs.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset

from data.mmlu_loader import (
    ANSWER_LETTERS,
    build_icl_prompt,
    format_mmlu_example,
)


def _build_demo_text(demos: List[Dict], n_shot: int) -> str:
    """Render n_shot demo examples as a text block (no trailing query)."""
    parts = [format_mmlu_example(d["question"], d["choices"], d["answer"]) for d in demos[:n_shot]]
    return "\n\n".join(parts)


def build_icl_eval_set(
    n_pairs: int,
    tokenizer,
    max_demo_tokens: int,
    max_query_tokens: int,
    n_shot: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """Return a list of tokenised (query, D1, D2) evaluation triples.

    Each element is a dict:
      input_ids_d1    : LongTensor [max_demo_tokens + query_len]
      attention_mask_d1
      input_ids_d2    : LongTensor [same length]
      attention_mask_d2
      query_start_pos : int — index in input_ids_d1/d2 where the query begins
      answer_idx      : int — correct MMLU answer (0-3)

    D1 and D2 prefixes are padded on the RIGHT to exactly max_demo_tokens so
    that the full sequences have identical length.  Attention masks mark
    padding positions as 0.
    """
    rng = random.Random(seed)

    ds = load_dataset("cais/mmlu", "all", split="validation")
    by_subject: Dict[str, List[Dict]] = {}
    for ex in ds:
        by_subject.setdefault(ex["subject"], []).append(
            {"question": ex["question"], "choices": ex["choices"], "answer": ex["answer"], "subject": ex["subject"]}
        )

    subjects = [s for s in by_subject if len(by_subject[s]) >= n_shot + 1]
    if len(subjects) < 2:
        raise ValueError("Not enough MMLU subjects with sufficient examples.")

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def tokenize_and_pad_demo(demo_text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tokenizer(
            demo_text,
            max_length=max_demo_tokens,
            truncation=True,
            padding="max_length",  # right-pad to exactly max_demo_tokens
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def tokenize_query(query_text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tokenizer(
            query_text,
            max_length=max_query_tokens,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    pairs = []
    attempts = 0
    while len(pairs) < n_pairs and attempts < n_pairs * 10:
        attempts += 1

        subj_q = rng.choice(subjects)
        pool_q = by_subject[subj_q]
        query_ex = rng.choice(pool_q)

        # D1: demos from the same subject as the query (excluding query itself)
        demo1_pool = [e for e in pool_q if e is not query_ex]
        if len(demo1_pool) < n_shot:
            continue
        demos1 = rng.sample(demo1_pool, n_shot)

        # D2: demos from a different subject
        other_subjects = [s for s in subjects if s != subj_q]
        subj_d2 = rng.choice(other_subjects)
        demos2 = rng.sample(by_subject[subj_d2], n_shot)

        demo_text1 = _build_demo_text(demos1, n_shot)
        demo_text2 = _build_demo_text(demos2, n_shot)

        query_text = format_mmlu_example(query_ex["question"], query_ex["choices"], answer_idx=None)
        # Remove the trailing "Answer:" newline for cleaner concatenation.
        # The full sequence will be: [D_tokens | query_tokens]

        ids_demo1, mask_demo1 = tokenize_and_pad_demo(demo_text1)
        ids_demo2, mask_demo2 = tokenize_and_pad_demo(demo_text2)

        # Tokenise the query WITHOUT a BOS token since the demos already have one.
        ids_query, mask_query = tokenize_query(query_text)
        # Strip leading BOS from query if tokenizer adds it.
        if ids_query[0] == tokenizer.bos_token_id:
            ids_query = ids_query[1:]
            mask_query = mask_query[1:]

        # Concatenate: [demo_prefix | query]
        ids_d1 = torch.cat([ids_demo1, ids_query], dim=0)
        mask_d1 = torch.cat([mask_demo1, mask_query], dim=0)
        ids_d2 = torch.cat([ids_demo2, ids_query], dim=0)
        mask_d2 = torch.cat([mask_demo2, mask_query], dim=0)

        # Both sequences are identical length: max_demo_tokens + len(ids_query)
        query_start_pos = max_demo_tokens

        pairs.append({
            "input_ids_d1": ids_d1,
            "attention_mask_d1": mask_d1,
            "input_ids_d2": ids_d2,
            "attention_mask_d2": mask_d2,
            "query_start_pos": query_start_pos,
            "answer_idx": query_ex["answer"],
        })

    if len(pairs) < n_pairs:
        raise RuntimeError(
            f"Could only build {len(pairs)}/{n_pairs} ICL eval pairs. "
            "Try reducing n_shot or n_pairs."
        )

    return pairs[:n_pairs]


def save_icl_eval_set(pairs: List[Dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(pairs, path)


def load_icl_eval_set(path: str) -> List[Dict]:
    return torch.load(path, weights_only=False)


def get_or_build_icl_eval_set(
    path: str,
    tokenizer,
    n_pairs: int,
    max_demo_tokens: int,
    max_query_tokens: int,
    n_shot: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """Load from disk if cached; otherwise build and save."""
    if Path(path).exists():
        return load_icl_eval_set(path)
    pairs = build_icl_eval_set(n_pairs, tokenizer, max_demo_tokens, max_query_tokens, n_shot, seed)
    save_icl_eval_set(pairs, path)
    return pairs


class ICLEvalDataLoader:
    """Infinite random-order iterator over ICL eval pairs, yielding mini-batches."""

    def __init__(self, pairs: List[Dict], batch_size: int, device: torch.device, seed: int = 42):
        self.pairs = pairs
        self.batch_size = batch_size
        self.device = device
        self.rng = random.Random(seed)
        self._indices = list(range(len(pairs)))
        self.rng.shuffle(self._indices)
        self._pos = 0

    def __iter__(self):
        return self

    def __next__(self) -> Dict[str, torch.Tensor]:
        if self._pos + self.batch_size > len(self._indices):
            self.rng.shuffle(self._indices)
            self._pos = 0

        batch_idx = self._indices[self._pos: self._pos + self.batch_size]
        self._pos += self.batch_size
        batch = [self.pairs[i] for i in batch_idx]

        # Collate into batched tensors.
        out: Dict[str, torch.Tensor] = {}
        for k in ("input_ids_d1", "attention_mask_d1", "input_ids_d2", "attention_mask_d2"):
            out[k] = torch.stack([b[k] for b in batch]).to(self.device)
        # query_start_pos is identical for all pairs (same max_demo_tokens).
        out["query_start_pos"] = batch[0]["query_start_pos"]
        # answer_idx is required for behavioural ICL-GAP evaluation (v2 fix).
        out["answer_idx"] = torch.tensor(
            [b["answer_idx"] for b in batch], dtype=torch.long
        ).to(self.device)
        return out
