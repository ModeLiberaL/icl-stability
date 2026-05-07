#!/usr/bin/env bash
# One-command evaluation launcher.
#
# Usage:
#   bash scripts/eval.sh [CHECKPOINT_DIR] [SEED]
#
# Defaults:
#   CHECKPOINT_DIR = outputs/e2/F_KL/checkpoint-5000
#   SEED           = 42
#
# Computes ICS, ICL-GAP, MMLU accuracy/ECE, and the GSM8K log-prob sentinel on
# the fixed eval probes and writes a one-row CSV to results/eval_<arm>.csv.
set -euo pipefail

CKPT="${1:-outputs/e2/F_KL/checkpoint-5000}"
SEED="${2:-42}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED="$SEED"

python - <<PY "$CKPT" "$SEED"
import json, sys, csv
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))

import torch
from data.icl_eval_set import get_or_build_icl_eval_set, ICLEvalDataLoader
from data.mmlu_loader import load_mmlu
from data.gsm8k_loader import load_gsm8k
from models.model_loader import load_model_and_tokenizer
from probes.ics_probe import evaluate_ics_probe
from training.calibration import (
    evaluate_ece_mmlu,
    evaluate_ece_gsm8k,
    evaluate_gsm8k_answer_logprob,
    evaluate_icl_gap,
)
from utils.config import load_config

ckpt, seed = sys.argv[1], int(sys.argv[2])
cfg = load_config("configs/e2_layer_freezing.yaml", "configs/base.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(seed)

print(f"[eval] Loading checkpoint: {ckpt}")
model, tokenizer = load_model_and_tokenizer(
    ckpt, dtype=cfg["model"].get("dtype", "bfloat16"),
    gradient_checkpointing=False,
)
model.to(device).eval()

mmlu_train, mmlu_eval, _ = load_mmlu(
    tokenizer,
    n_train=cfg["data"]["mmlu_n_train"], n_eval=cfg["data"]["mmlu_n_eval"],
    n_shot=cfg["data"]["n_shot"], max_seq_len=cfg["data"]["max_seq_len"],
    seed=seed,
)
_, gsm_eval = load_gsm8k(
    tokenizer,
    n_train=cfg["data"]["gsm8k_n_train"], n_eval=cfg["data"]["gsm8k_n_eval"],
    n_shot=cfg["data"]["n_shot"], max_seq_len=cfg["data"]["max_seq_len"],
    seed=seed,
)
icl_pairs = get_or_build_icl_eval_set(
    path="outputs/eval/icl_eval_set_seed42.pt",
    tokenizer=tokenizer, n_pairs=cfg["probe"]["icl_eval_set_size"],
    max_demo_tokens=cfg["data"]["max_demo_tokens"],
    max_query_tokens=cfg["data"]["max_query_tokens"],
    n_shot=cfg["data"]["n_shot"], seed=seed,
)
icl_loader = ICLEvalDataLoader(icl_pairs, batch_size=cfg["probe"]["icl_eval_batch_size"], device=device, seed=seed)

ics, per_layer = evaluate_ics_probe(model, icl_loader, cfg["probe"]["layers"], device, n_batches=25)
gap = evaluate_icl_gap(model, icl_loader, tokenizer, device, n_batches=25)
mmlu = evaluate_ece_mmlu(model, mmlu_eval, tokenizer, device, n_batches=30)
gsm  = evaluate_ece_gsm8k(model, gsm_eval, tokenizer, device, n_batches=30)
gsm_lp = evaluate_gsm8k_answer_logprob(model, gsm_eval, tokenizer, device, n_batches=30)

out = {
    "checkpoint": ckpt, "seed": seed,
    "ICS": ics, "ICS_per_layer": per_layer,
    "ICL_GAP": gap, "MMLU": mmlu, "GSM8K_ECE": gsm,
    "GSM8K_logprob": gsm_lp,
}

Path("results").mkdir(parents=True, exist_ok=True)
arm = Path(ckpt).parts[-2] if len(Path(ckpt).parts) >= 2 else "model"
with open(f"results/eval_{arm}.json", "w") as f:
    json.dump(out, f, indent=2)
with open(f"results/eval_{arm}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "ICS", "ICL_GAP", "MMLU_acc", "MMLU_ECE", "GSM8K_logprob"])
    w.writerow([arm, ics, gap["icl_gap"], mmlu["accuracy"], mmlu["ece"], gsm_lp["mean_answer_logprob"]])

print(json.dumps({"ICS": ics, **gap, "MMLU_acc": mmlu["accuracy"], "MMLU_ECE": mmlu["ece"]}, indent=2))
PY
