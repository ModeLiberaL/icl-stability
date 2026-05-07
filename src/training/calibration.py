"""Calibration metrics: Expected Calibration Error (ECE).

ECE is measured over MMLU (4-choice MC) and GSM8K (numeric answer) splits.

For MMLU, confidence = max softmax probability over the four letter tokens
(A, B, C, D) at the "Answer:" position; correctness = argmax matches label.

For GSM8K (existing, evaluate_ece_gsm8k): probes the first generated token
after the prompt — kept for backwards-compat with logged runs.

For GSM8K (new, evaluate_gsm8k_answer_logprob): teacher-forced forward pass
over prompt + ground-truth answer tokens; returns mean per-token log-prob as
a continuous training-dynamics signal (higher = less surprised by GT answer).

Both functions set model.eval() on entry and model.train() on exit.
"""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

MMLU_ANSWER_LETTERS = ["A", "B", "C", "D"]


def _ece_from_bins(
    confidences: List[float],
    correctness: List[bool],
    n_bins: int = 10,
) -> float:
    n = len(confidences)
    if n == 0:
        return float("nan")
    bin_size = 1.0 / n_bins
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b * bin_size, (b + 1) * bin_size
        in_bin = [(c, r) for c, r in zip(confidences, correctness) if lo < c <= hi]
        if not in_bin:
            continue
        mean_conf = sum(c for c, _ in in_bin) / len(in_bin)
        mean_acc = sum(float(r) for _, r in in_bin) / len(in_bin)
        ece += abs(mean_acc - mean_conf) * len(in_bin) / n
    return ece


@torch.no_grad()
def evaluate_icl_gap(
    model,
    icl_eval_loader,
    tokenizer,
    device: torch.device,
    n_batches: int = 50,
) -> Dict[str, float]:
    """Behavioural ICL-GAP probe.

    For each (D1, D2, query, answer) tuple we compute multiple-choice
    accuracy over ' A', ' B', ' C', ' D' at the last input position,
    separately under matched (D1) and mismatched (D2) prefixes:
        ICL-GAP  =  acc(D1) - acc(D2)
    Each batch dict must contain `input_ids_d1`, `attention_mask_d1`,
    `input_ids_d2`, `attention_mask_d2`, and `answer_idx`.
    """
    letter_ids = torch.tensor(
        [tokenizer.encode(" " + l, add_special_tokens=False)[-1] for l in MMLU_ANSWER_LETTERS],
        device=device,
    )

    model.eval()
    correct_d1: List[bool] = []
    correct_d2: List[bool] = []

    for batch_idx, batch in enumerate(icl_eval_loader):
        if batch_idx >= n_batches:
            break

        for key_in, key_mask, sink in (
            ("input_ids_d1", "attention_mask_d1", correct_d1),
            ("input_ids_d2", "attention_mask_d2", correct_d2),
        ):
            input_ids = batch[key_in].to(device) if not batch[key_in].is_cuda else batch[key_in]
            attention_mask = (
                batch[key_mask].to(device) if not batch[key_mask].is_cuda else batch[key_mask]
            )
            answer_idx = batch["answer_idx"]
            if not torch.is_tensor(answer_idx):
                answer_idx = torch.tensor(answer_idx, dtype=torch.long, device=device)
            elif not answer_idx.is_cuda:
                answer_idx = answer_idx.to(device)

            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            )
            last_pos = attention_mask.sum(dim=1) - 1
            for i in range(input_ids.size(0)):
                logits_last = outputs.logits[i, last_pos[i], :]
                letter_logits = logits_last[letter_ids]
                pred = letter_logits.argmax(dim=0)
                sink.append(pred.item() == answer_idx[i].item())

    model.train()

    acc_d1 = sum(correct_d1) / len(correct_d1) if correct_d1 else float("nan")
    acc_d2 = sum(correct_d2) / len(correct_d2) if correct_d2 else float("nan")
    return {
        "acc_d1": acc_d1,
        "acc_d2": acc_d2,
        "icl_gap": acc_d1 - acc_d2,
        "n": len(correct_d1),
    }


@torch.no_grad()
def evaluate_ece_mmlu(
    model,
    eval_loader: DataLoader,
    tokenizer,
    device: torch.device,
    n_batches: Optional[int] = None,
) -> Dict[str, float]:
    """ECE on MMLU.

    For each example the model sees the prompt up to "Answer:"; we read logits
    at the last non-padding position and extract probabilities for tokens
    ' A', ' B', ' C', ' D' (space-prefixed, as produced by most tokenisers).
    """
    letter_ids = torch.tensor(
        [tokenizer.encode(" " + l, add_special_tokens=False)[-1] for l in MMLU_ANSWER_LETTERS],
        device=device,
    )

    model.eval()
    confidences: List[float] = []
    correctness: List[bool] = []

    for batch_idx, batch in enumerate(eval_loader):
        if n_batches is not None and batch_idx >= n_batches:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        answer_idx = batch["answer_idx"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        # Index of the last non-padding token for each item.
        last_pos = attention_mask.sum(dim=1) - 1  # (batch,)

        for i in range(input_ids.size(0)):
            logits_last = outputs.logits[i, last_pos[i], :]  # (vocab,)
            letter_logits = logits_last[letter_ids]           # (4,)
            probs = F.softmax(letter_logits, dim=-1)
            conf, pred = probs.max(dim=0)
            confidences.append(conf.item())
            correctness.append(pred.item() == answer_idx[i].item())

    model.train()

    n = len(confidences)
    return {
        "ece": _ece_from_bins(confidences, correctness),
        "accuracy": sum(correctness) / n if n else float("nan"),
        "mean_confidence": sum(confidences) / n if n else float("nan"),
        "n": n,
    }


@torch.no_grad()
def evaluate_ece_gsm8k(
    model,
    eval_loader: DataLoader,
    tokenizer,
    device: torch.device,
    n_batches: Optional[int] = None,
) -> Dict[str, float]:
    """ECE on GSM8K using the first generated token.

    Confidence = max-softmax at the first new position after the prompt.
    Correct = the decoded token matches the leading digit of the numeric answer.
    """
    # Build the set of token IDs that could represent a digit (with/without space prefix).
    digit_ids: set = set()
    for d in "0123456789":
        for prefix in ("", " "):
            for tok in tokenizer.encode(prefix + d, add_special_tokens=False):
                digit_ids.add(tok)
    digit_ids.discard(tokenizer.bos_token_id)

    model.eval()
    confidences: List[float] = []
    correctness: List[bool] = []

    for batch_idx, batch in enumerate(eval_loader):
        if n_batches is not None and batch_idx >= n_batches:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        numeric_answer = batch["numeric_answer"]  # (batch,) long

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        last_pos = attention_mask.sum(dim=1) - 1  # (batch,)

        for i in range(input_ids.size(0)):
            logits_last = outputs.logits[i, last_pos[i], :]  # (vocab,)
            probs = F.softmax(logits_last.float(), dim=-1)
            conf, pred_tok = probs.max(dim=0)
            pred_str = tokenizer.decode([pred_tok.item()]).strip()
            try:
                pred_digit = int(pred_str[0]) if pred_str else -1
                gt_str = str(numeric_answer[i].item())
                is_correct = pred_digit == int(gt_str[0]) if gt_str else False
            except (ValueError, IndexError):
                is_correct = False
            confidences.append(conf.item())
            correctness.append(is_correct)

    model.train()

    n = len(confidences)
    return {
        "ece": _ece_from_bins(confidences, correctness),
        "accuracy": sum(correctness) / n if n else float("nan"),
        "mean_confidence": sum(confidences) / n if n else float("nan"),
        "n": n,
    }


@torch.no_grad()
def evaluate_gsm8k_answer_logprob(
    model,
    eval_loader: DataLoader,
    tokenizer,
    device: torch.device,
    n_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Continuous GSM8K signal: mean per-token log-prob of the ground-truth answer.

    Uses a single teacher-forced forward pass per sample (prompt + answer tokens)
    instead of generation.  Returns mean_answer_logprob in (-inf, 0]: higher
    (less negative) means the model assigns more probability mass to the correct
    answer, making it suitable for tracking smooth training dynamics.

    This is NOT an accuracy metric.  Use it alongside evaluate_ece_gsm8k to
    separate calibration (ECE/accuracy) from training-progress (log-prob).
    """
    model.eval()
    all_logprobs: List[float] = []

    for batch_idx, batch in enumerate(eval_loader):
        if n_batches is not None and batch_idx >= n_batches:
            break

        input_ids = batch["input_ids"].to(device)       # (B, L) right-padded prompt
        attention_mask = batch["attention_mask"].to(device)
        numeric_answer = batch["numeric_answer"]         # (B,) CPU long tensor

        seq_lens = attention_mask.sum(dim=1)             # (B,) true prompt lengths

        for i in range(input_ids.size(0)):
            gt = numeric_answer[i].item()
            if gt == -1:
                continue  # ground truth unavailable; skip

            prompt_len = int(seq_lens[i].item())
            # Strip right-padding so the forward pass sees only real tokens.
            prompt_ids = input_ids[i, :prompt_len].unsqueeze(0)  # (1, L)

            # " <gt>" — leading space mirrors how the answer follows "Answer:"
            ans_ids = tokenizer.encode(" " + str(gt), add_special_tokens=False)
            if not ans_ids:
                continue
            ans_len = len(ans_ids)
            ans_tensor = torch.tensor(
                [ans_ids], dtype=torch.long, device=device
            )  # (1, A)

            # Concatenate prompt + answer for one teacher-forced forward pass.
            full_ids = torch.cat([prompt_ids, ans_tensor], dim=1)  # (1, L+A)
            outputs = model(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                use_cache=False,
            )

            # logits[t] is the distribution for the token at position t+1.
            # Answer token a_j lives at full_ids position L+j; its predicting
            # logit is at index L+j-1.  The slice [L-1 : L+A-1] covers all A
            # answer positions with shape (A, vocab).
            ans_logits = outputs.logits[
                0, prompt_len - 1 : prompt_len + ans_len - 1, :
            ]  # (A, vocab)
            lp = F.log_softmax(ans_logits.float(), dim=-1)
            token_lp = lp[
                torch.arange(ans_len, device=device), ans_tensor[0]
            ]  # (A,)
            # Length-normalise: average per-token log-prob, not sum.
            all_logprobs.append(token_lp.mean().item())

    model.train()

    n = len(all_logprobs)
    return {
        "mean_answer_logprob": sum(all_logprobs) / n if n else float("nan"),
        "n": n,
    }
