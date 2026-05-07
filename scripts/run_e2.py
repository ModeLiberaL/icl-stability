"""E2: Selective layer-freezing intervention.

All four arms branch from the SAME transition checkpoint saved by E1 at T*.
Training continues for the remaining (max_steps - T*) steps.

Arms:
  F_A    – freeze attention Q/K/V/O; train MLP + LayerNorm + LM head
  F_M    – freeze MLP; train attention + LayerNorm + LM head
  F_None – no freezing (baseline continuation)
  F_KL   – no freezing + L_func_icl geometry regularisation

Usage:
    python scripts/run_e2.py --arm F_KL
                             [--config configs/e2_layer_freezing.yaml]
                             [--base_config configs/base.yaml]
                             [--transition_checkpoint_dir outputs/e1/transition_checkpoint]
                             [--lambda_kl 0.05]
                             [--seed 42]
                             [--device cuda]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from data.gsm8k_loader import load_gsm8k
from data.icl_eval_set import get_or_build_icl_eval_set, ICLEvalDataLoader
from data.mmlu_loader import load_mmlu
from models.model_loader import load_model_and_tokenizer
from training.layer_freezing import setup_arm
from training.trainer import Trainer
from utils.config import apply_overrides, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

VALID_ARMS = ("F_A", "F_M", "F_None", "F_KL")


def parse_args():
    p = argparse.ArgumentParser(description="E2: Selective layer freezing")
    p.add_argument("--config", default="configs/e2_layer_freezing.yaml")
    p.add_argument("--base_config", default="configs/base.yaml")
    p.add_argument("--arm", choices=VALID_ARMS, default=None)
    p.add_argument("--transition_checkpoint_dir", default=None)
    p.add_argument("--lambda_kl", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.base_config)

    overrides = {}
    if args.arm is not None:
        overrides["arm"] = args.arm
    if args.transition_checkpoint_dir is not None:
        overrides["transition_checkpoint_dir"] = args.transition_checkpoint_dir
    if args.lambda_kl is not None:
        overrides["regularisation.lambda_kl"] = args.lambda_kl
    if args.seed is not None:
        overrides["seed"] = args.seed
    if overrides:
        cfg = apply_overrides(cfg, overrides)

    arm: str = cfg.get("arm", "F_None")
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

    transition_ckpt_dir = cfg.get("transition_checkpoint_dir", "outputs/e1/transition_checkpoint")

    # -- Read T* from E1 metadata --
    meta_path = Path(transition_ckpt_dir).parent / "transition_meta.json"
    transition_step = 0
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        transition_step = meta.get("transition_step") or 0
        logger.info(f"E1 transition step T*={transition_step}")
    else:
        logger.warning(
            f"transition_meta.json not found at {meta_path}. "
            "Assuming T*=0 (starting from transition checkpoint as-is)."
        )

    remaining_steps = max(1, cfg["training"]["max_steps"] - transition_step)
    cfg = apply_overrides(cfg, {"training.max_steps": remaining_steps})
    logger.info(f"Arm={arm} | Remaining steps: {remaining_steps}")

    # -- Resolve output paths ({arm} placeholder substitution) --
    out_raw = cfg.get("output", {})
    arm_out_dir = out_raw.get("run_dir", "outputs/e2/{arm}").replace("{arm}", arm)
    probe_log_path = out_raw.get("probe_log", f"outputs/e2/{arm}/probe_log.jsonl").replace("{arm}", arm)
    ece_log_path = out_raw.get("ece_log", f"outputs/e2/{arm}/ece_log.jsonl").replace("{arm}", arm)

    # -- Load model from E1 transition checkpoint --
    logger.info(f"Loading model from: {transition_ckpt_dir}")
    model, tokenizer = load_model_and_tokenizer(
        transition_ckpt_dir,
        dtype=model_cfg.get("dtype", "bfloat16"),
        gradient_checkpointing=model_cfg.get("gradient_checkpointing", True),
    )
    model.to(device)

    # -- Arm-specific parameter freezing --
    setup_arm(model, arm, probe_layers=probe_cfg["layers"])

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

    # -- ICL eval set: eval / regulariser pairs are DISJOINT (v2 fix).
    # The regulariser uses a different seed, producing a disjoint-by-construction
    # set of (query, D1, D2, answer) tuples.  This is the contamination fix
    # described in the paper appendix (F_KL_v1 -> F_KL_v2).
    icl_eval_cache = str(Path(probe_log_path).parent / "icl_eval_set_seed42.pt")
    icl_train_cache = str(Path(probe_log_path).parent / "icl_train_set_seed99.pt")

    icl_eval_pairs = get_or_build_icl_eval_set(
        path=icl_eval_cache,
        tokenizer=tokenizer,
        n_pairs=probe_cfg["icl_eval_set_size"],
        max_demo_tokens=data_cfg["max_demo_tokens"],
        max_query_tokens=data_cfg["max_query_tokens"],
        n_shot=data_cfg["n_shot"],
        seed=seed,  # eval uses seed 42 by default
    )
    icl_eval_loader = ICLEvalDataLoader(
        icl_eval_pairs,
        batch_size=probe_cfg["icl_eval_batch_size"],
        device=device,
        seed=seed,
    )

    icl_train_loader = None
    if arm == "F_KL":
        icl_train_seed = cfg.get("regularisation", {}).get("icl_train_seed", 99)
        icl_train_pairs = get_or_build_icl_eval_set(
            path=icl_train_cache,
            tokenizer=tokenizer,
            n_pairs=probe_cfg["icl_eval_set_size"],
            max_demo_tokens=data_cfg["max_demo_tokens"],
            max_query_tokens=data_cfg["max_query_tokens"],
            n_shot=data_cfg["n_shot"],
            seed=icl_train_seed,
        )
        icl_train_loader = ICLEvalDataLoader(
            icl_train_pairs,
            batch_size=probe_cfg["icl_eval_batch_size"],
            device=device,
            seed=icl_train_seed,
        )
        logger.info(
            f"F_KL train-reg ICL: {len(icl_train_pairs)} pairs (seed={icl_train_seed}) | "
            f"eval ICL: {len(icl_eval_pairs)} pairs (seed={seed})"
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
        icl_train_loader=icl_train_loader,
        cfg=cfg,
        device=device,
        arm=arm,
        transition_detector=None,
        output_dir=arm_out_dir,
        probe_log_path=probe_log_path,
        ece_log_path=ece_log_path,
        start_step=transition_step,
    )

    logger.info(f"Starting E2 (arm={arm})...")
    trainer.train()
    logger.info(f"E2 ({arm}) complete.")


if __name__ == "__main__":
    main()
