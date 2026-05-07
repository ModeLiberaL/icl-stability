#!/usr/bin/env bash
# One-command training launcher.
#
# Usage:
#   bash scripts/train.sh [ARM] [SEED]
#
# Defaults:  ARM=F_KL  SEED=42
#
# ARM ∈ {F_A, F_M, F_None, F_KL}
#   F_A     : freeze attention; train MLP + LayerNorm + LM head
#   F_M     : freeze MLP; train attention + LayerNorm + LM head
#   F_None  : full fine-tuning, no auxiliary loss
#   F_KL    : full fine-tuning + ICS-maximising regulariser  (the headline arm)
#
# Environment knobs:
#   CUDA_VISIBLE_DEVICES   default: 0
#   E1_OUTPUT_DIR          default: outputs/e1   (transition checkpoint root)
#
# This script first runs E1 (only if no transition checkpoint exists) and then
# runs E2 with the requested arm.  Both phases are deterministic for a given
# (seed, arm) pair.
set -euo pipefail

ARM="${1:-F_KL}"
SEED="${2:-42}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

E1_OUTPUT_DIR="${E1_OUTPUT_DIR:-outputs/e1}"
TRANSITION_CKPT="${E1_OUTPUT_DIR}/transition_checkpoint"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED="$SEED"

if [[ ! -d "$TRANSITION_CKPT" ]]; then
    echo "[train.sh] No E1 transition checkpoint found at $TRANSITION_CKPT — running E1."
    python scripts/run_e1.py \
        --config configs/e1_transition_detection.yaml \
        --base_config configs/base.yaml \
        --seed "$SEED"
else
    echo "[train.sh] Reusing E1 transition checkpoint at $TRANSITION_CKPT."
fi

echo "[train.sh] Launching E2, arm=$ARM, seed=$SEED"
python scripts/run_e2.py \
    --config configs/e2_layer_freezing.yaml \
    --base_config configs/base.yaml \
    --arm "$ARM" \
    --transition_checkpoint_dir "$TRANSITION_CKPT" \
    --seed "$SEED"
