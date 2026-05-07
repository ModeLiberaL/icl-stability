"""E1: ICL phase-transition detection.

Trains from scratch on interleaved MMLU + GSM8K with ICL prompts, monitoring
the ICS probe every eval_every_steps steps.  Saves a dedicated transition
checkpoint and writes transition_meta.json when the phase transition fires.
Training continues to max_steps regardless so probe curves are fully recorded.

Usage:
    python scripts/run_e1.py [--config configs/e1_transition_detection.yaml]
                             [--base_config configs/base.yaml]
                             [--seed 42]
                             [--device cuda]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow imports from the project's src/ directory (relative-path safe).
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from data.gsm8k_loader import load_gsm8k
from data.icl_eval_set import get_or_build_icl_eval_set, ICLEvalDataLoader
from data.mmlu_loader import load_mmlu
from models.model_loader import load_model_and_tokenizer
from probes.ics_probe import TransitionDetector, evaluate_ics_probe
from training.trainer import Trainer
from utils.config import apply_overrides, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="E1: ICL phase-transition detection")
    p.add_argument("--config", default="configs/e1_transition_detection.yaml")
    p.add_argument("--base_config", default="configs/base.yaml")
    p.add_argument("--seed", type=int, default=None, help="Override config seed")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.base_config)

    if args.seed is not None:
        cfg = apply_overrides(cfg, {"seed": args.seed})

    seed: int = cfg.get("seed", 42)
    import random as _random
    import numpy as _np
    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    probe_cfg = cfg["probe"]
    out_cfg = cfg["output"]

    # -- Model --
    logger.info(f"Loading model: {model_cfg['name']}")
    model, tokenizer = load_model_and_tokenizer(
        model_cfg["name"],
        dtype=model_cfg.get("dtype", "bfloat16"),
        gradient_checkpointing=model_cfg.get("gradient_checkpointing", True),
    )
    model.to(device)

    # -- Data --
    logger.info("Loading MMLU...")
    mmlu_train_loader, mmlu_eval_loader, _ = load_mmlu(
        tokenizer,
        n_train=data_cfg["mmlu_n_train"],
        n_eval=data_cfg["mmlu_n_eval"],
        n_shot=data_cfg["n_shot"],
        max_seq_len=data_cfg["max_seq_len"],
        seed=seed,
    )
    logger.info("Loading GSM8K...")
    gsm8k_train_loader, gsm8k_eval_loader = load_gsm8k(
        tokenizer,
        n_train=data_cfg["gsm8k_n_train"],
        n_eval=data_cfg["gsm8k_n_eval"],
        n_shot=data_cfg["n_shot"],
        max_seq_len=data_cfg["max_seq_len"],
        seed=seed,
    )

    # -- ICL eval set (cached on disk) --
    icl_eval_cache = str(Path(out_cfg["probe_log"]).parent / "icl_eval_set.pt")
    logger.info("Building / loading ICL eval set...")
    icl_eval_pairs = get_or_build_icl_eval_set(
        path=icl_eval_cache,
        tokenizer=tokenizer,
        n_pairs=probe_cfg["icl_eval_set_size"],
        max_demo_tokens=data_cfg["max_demo_tokens"],
        max_query_tokens=data_cfg["max_query_tokens"],
        n_shot=data_cfg["n_shot"],
        seed=seed,
    )
    icl_eval_loader = ICLEvalDataLoader(
        icl_eval_pairs,
        batch_size=probe_cfg["icl_eval_batch_size"],
        device=device,
        seed=seed,
    )

    # -- Pretrained ICS baseline --
    logger.info("Computing pretrained ICS baseline (no training yet)...")
    baseline_ics, baseline_per_layer = evaluate_ics_probe(
        model, icl_eval_loader, probe_cfg["layers"], device, n_batches=25
    )
    logger.info(f"Pretrained baseline ICS: {baseline_ics:.4f}")

    # Write partial meta so E2 can find the baseline even before detection.
    Path(out_cfg["transition_meta"]).parent.mkdir(parents=True, exist_ok=True)
    with open(out_cfg["transition_meta"], "w") as f:
        json.dump(
            {
                "baseline_ics": baseline_ics,
                "baseline_per_layer": baseline_per_layer,
                "transition_step": None,
            },
            f,
            indent=2,
        )

    transition_detector = TransitionDetector(
        baseline_ics=baseline_ics,
        ics_rise_threshold=probe_cfg.get("ics_rise_threshold", 0.50),
        consecutive_checkpoints=probe_cfg.get("consecutive_checkpoints", 3),
    )

    # -- Train --
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        mmlu_train_loader=mmlu_train_loader,
        mmlu_eval_loader=mmlu_eval_loader,
        gsm8k_train_loader=gsm8k_train_loader,
        gsm8k_eval_loader=gsm8k_eval_loader,
        icl_eval_loader=icl_eval_loader,
        cfg=cfg,
        device=device,
        arm="F_None",
        transition_detector=transition_detector,
        output_dir=str(Path(out_cfg["probe_log"]).parent),
        probe_log_path=out_cfg["probe_log"],
        ece_log_path=out_cfg["ece_log"],
        transition_checkpoint_dir=out_cfg["transition_checkpoint_dir"],
        transition_meta_path=out_cfg["transition_meta"],
    )

    logger.info("Starting E1 training...")
    transition_ckpt = trainer.train()

    if transition_ckpt:
        logger.info(f"Transition checkpoint: {transition_ckpt}")
    else:
        logger.warning(
            "No phase transition detected during E1. "
            "Consider increasing max_steps or lowering ics_rise_threshold."
        )

    logger.info("E1 complete.")


if __name__ == "__main__":
    main()
