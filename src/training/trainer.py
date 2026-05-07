"""Main training loop for E1 and E2 experiments.

Handles:
  - Interleaved MMLU + GSM8K training (alternating batches, both CE loss)
  - Periodic ICS probe and ECE evaluation
  - Rolling checkpoint window (keep_last_n)
  - E1 transition detection: saves a dedicated checkpoint and metadata when fired
  - E2 F_KL arm: L_func_icl regularisation appended to CE loss each step
  - JSONL logging of probe and calibration metrics; optional W&B
"""

import itertools
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, get_cosine_schedule_with_warmup

from data.icl_eval_set import ICLEvalDataLoader
from probes.ics_probe import TransitionDetector, evaluate_ics_probe
from training.calibration import (
    evaluate_ece_mmlu,
    evaluate_ece_gsm8k,
    evaluate_gsm8k_answer_logprob,
    evaluate_icl_gap,
)
from training.losses import compute_l_func_icl
from utils.logger import JSONLLogger

logger = logging.getLogger(__name__)


def _make_train_iter(mmlu_loader: DataLoader, gsm8k_loader: DataLoader) -> Iterator:
    """Yield batches in round-robin MMLU / GSM8K order, cycling indefinitely."""
    while True:
        for mmlu_batch, gsm8k_batch in zip(mmlu_loader, gsm8k_loader):
            yield mmlu_batch
            yield gsm8k_batch


def _build_optimizer(model: PreTrainedModel, lr: float, weight_decay: float, optimizer_type: str):
    from training.layer_freezing import get_optimizer_param_groups
    param_groups = get_optimizer_param_groups(model, weight_decay)
    if optimizer_type == "adamw_8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(param_groups, lr=lr)
        except ImportError:
            logger.warning("bitsandbytes not available; falling back to standard AdamW.")
    return AdamW(param_groups, lr=lr)


class Trainer:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        mmlu_train_loader: DataLoader,
        mmlu_eval_loader: DataLoader,
        gsm8k_train_loader: DataLoader,
        gsm8k_eval_loader: DataLoader,
        icl_eval_loader: ICLEvalDataLoader,
        cfg: dict,
        device: torch.device,
        arm: str = "F_None",
        icl_train_loader: Optional[ICLEvalDataLoader] = None,
        transition_detector: Optional[TransitionDetector] = None,
        output_dir: str = "outputs",
        probe_log_path: str = "outputs/probe_log.jsonl",
        ece_log_path: str = "outputs/ece_log.jsonl",
        transition_checkpoint_dir: Optional[str] = None,
        transition_meta_path: Optional[str] = None,
        start_step: int = 0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.mmlu_train_loader = mmlu_train_loader
        self.mmlu_eval_loader = mmlu_eval_loader
        self.gsm8k_train_loader = gsm8k_train_loader
        self.gsm8k_eval_loader = gsm8k_eval_loader
        self.icl_eval_loader = icl_eval_loader
        # Separate train-regulariser ICL loader prevents probe contamination
        # (the F_KL_v2 fix described in the paper appendix).  If None, falls
        # back to the eval loader for backwards compatibility with F_KL_v1.
        self.icl_train_loader = icl_train_loader if icl_train_loader is not None else icl_eval_loader
        self.cfg = cfg
        self.device = device
        self.arm = arm
        self.transition_detector = transition_detector
        self.output_dir = Path(output_dir)
        self.transition_checkpoint_dir = transition_checkpoint_dir
        self.transition_meta_path = transition_meta_path
        self.start_step = start_step

        train_cfg = cfg["training"]
        self.max_steps: int = train_cfg["max_steps"]
        self.grad_accum_steps: int = train_cfg["gradient_accumulation_steps"]
        self.max_grad_norm: float = train_cfg["max_grad_norm"]
        self.probe_layers: List[int] = cfg["probe"]["layers"]
        self.eval_every: int = cfg["probe"]["eval_every_steps"]
        self.log_every: int = cfg["logging"]["log_every_steps"]
        self.save_every: int = cfg["checkpoint"]["save_every_steps"]
        self.keep_last_n: int = cfg["checkpoint"]["keep_last_n"]
        self.lambda_kl: float = cfg.get("regularisation", {}).get("lambda_kl", 0.05)
        self.use_wandb: bool = cfg["logging"].get("use_wandb", False)

        self.optimizer = _build_optimizer(
            model,
            train_cfg["lr"],
            train_cfg["weight_decay"],
            train_cfg.get("optimizer", "adamw"),
        )
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=train_cfg["warmup_steps"],
            num_training_steps=self.max_steps,
        )

        self.probe_logger = JSONLLogger(probe_log_path)
        self.ece_logger = JSONLLogger(ece_log_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._saved_checkpoints: List[str] = []

        if self.use_wandb:
            import wandb
            wandb.init(
                project=cfg["logging"].get("wandb_project", "icl_calibration"),
                entity=cfg["logging"].get("wandb_entity"),
                config=cfg,
                resume="allow",
            )

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, step: int, subdir: Optional[str] = None) -> str:
        ckpt_dir = Path(subdir) if subdir else self.output_dir / f"checkpoint-{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        torch.save(
            {
                "step": step,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            ckpt_dir / "trainer_state.pt",
        )
        logger.info(f"Checkpoint saved: {ckpt_dir}")

        if subdir is None:
            # Rolling window: remove oldest if exceeding keep_last_n.
            self._saved_checkpoints.append(str(ckpt_dir))
            if len(self._saved_checkpoints) > self.keep_last_n:
                oldest = self._saved_checkpoints.pop(0)
                if Path(oldest).exists():
                    shutil.rmtree(oldest)

        return str(ckpt_dir)

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _run_probe_eval(self, step: int) -> float:
        mean_ics, per_layer = evaluate_ics_probe(
            self.model, self.icl_eval_loader, self.probe_layers, self.device, n_batches=25
        )
        record = {"step": step, "ics": mean_ics, "per_layer": per_layer}
        self.probe_logger.write(record)
        logger.info(f"[Step {step}] ICS={mean_ics:.4f} | per_layer={per_layer}")
        if self.use_wandb:
            import wandb
            wandb.log({"probe/ics": mean_ics, "step": step})
        return mean_ics

    def _run_ece_eval(self, step: int) -> None:
        mmlu = evaluate_ece_mmlu(
            self.model, self.mmlu_eval_loader, self.tokenizer, self.device, n_batches=30
        )
        gsm8k = evaluate_ece_gsm8k(
            self.model, self.gsm8k_eval_loader, self.tokenizer, self.device, n_batches=30
        )
        gsm8k_lp = evaluate_gsm8k_answer_logprob(
            self.model, self.gsm8k_eval_loader, self.tokenizer, self.device, n_batches=30
        )
        # Behavioural ICL-GAP on the same eval ICL set used by the ICS probe.
        icl_gap = evaluate_icl_gap(
            self.model, self.icl_eval_loader, self.tokenizer, self.device, n_batches=25
        )
        record = {
            "step": step,
            "mmlu": mmlu,
            "gsm8k": gsm8k,
            "gsm8k_logprob": gsm8k_lp,
            "icl_gap": icl_gap,
        }
        self.ece_logger.write(record)
        logger.info(
            f"[Step {step}] ECE mmlu={mmlu['ece']:.4f} acc={mmlu['accuracy']:.4f} | "
            f"gsm8k={gsm8k['ece']:.4f} acc={gsm8k['accuracy']:.4f} | "
            f"gsm8k_lp={gsm8k_lp['mean_answer_logprob']:.4f} | "
            f"ICL_GAP acc_d1={icl_gap['acc_d1']:.4f} acc_d2={icl_gap['acc_d2']:.4f} "
            f"gap={icl_gap['icl_gap']:+.4f}"
        )
        if self.use_wandb:
            import wandb
            wandb.log({
                "ece/mmlu": mmlu["ece"], "acc/mmlu": mmlu["accuracy"],
                "ece/gsm8k": gsm8k["ece"], "acc/gsm8k": gsm8k["accuracy"],
                "gsm8k/mean_answer_logprob": gsm8k_lp["mean_answer_logprob"],
                "icl_gap/acc_d1": icl_gap["acc_d1"],
                "icl_gap/acc_d2": icl_gap["acc_d2"],
                "icl_gap/gap": icl_gap["icl_gap"],
                "step": step,
            })

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def train(self) -> Optional[str]:
        """Run training.  Returns path to transition checkpoint if E1 fires."""
        self.model.train()
        step = self.start_step
        transition_ckpt_path: Optional[str] = None

        train_iter = _make_train_iter(self.mmlu_train_loader, self.gsm8k_train_loader)
        accum_loss = 0.0
        self.optimizer.zero_grad()
        t0 = time.time()

        while step < self.max_steps:
            # -- Gradient accumulation --
            for _ in range(self.grad_accum_steps):
                batch = next(train_iter)
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch.get("labels")
                if labels is not None:
                    labels = labels.to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                (outputs.loss / self.grad_accum_steps).backward()
                accum_loss += outputs.loss.item() / self.grad_accum_steps

            # -- F_KL regularisation (one ICL batch per optimizer step) --
            if self.arm == "F_KL":
                # Use the dedicated train-regulariser loader (disjoint from eval).
                icl_batch = next(self.icl_train_loader)
                reg_loss = self.lambda_kl * compute_l_func_icl(
                    self.model,
                    icl_batch["input_ids_d1"].to(self.device),
                    icl_batch["attention_mask_d1"].to(self.device),
                    icl_batch["input_ids_d2"].to(self.device),
                    icl_batch["attention_mask_d2"].to(self.device),
                    self.probe_layers,
                )
                reg_loss.backward()
                accum_loss += reg_loss.item()

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.max_grad_norm,
            )
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
            step += 1

            # -- Logging --
            if step % self.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                logger.info(
                    f"Step {step}/{self.max_steps} | loss={accum_loss:.4f} | "
                    f"lr={lr:.2e} | elapsed={time.time() - t0:.1f}s"
                )
                if self.use_wandb:
                    import wandb
                    wandb.log({"train/loss": accum_loss, "train/lr": lr, "step": step})
                accum_loss = 0.0
                t0 = time.time()

            # -- Probe + ECE eval + transition detection --
            if step % self.eval_every == 0:
                mean_ics = self._run_probe_eval(step)
                self._run_ece_eval(step)

                if self.transition_detector is not None and not self.transition_detector.transition_detected:
                    fired = self.transition_detector.update(mean_ics, step)
                    if fired:
                        t_step = self.transition_detector.transition_step
                        logger.info(
                            f"Phase transition at T*={t_step} "
                            f"(detected at step {step}, ICS={mean_ics:.4f})"
                        )
                        transition_ckpt_path = self._save_checkpoint(
                            step, subdir=self.transition_checkpoint_dir
                        )
                        if self.transition_meta_path:
                            Path(self.transition_meta_path).parent.mkdir(parents=True, exist_ok=True)
                            with open(self.transition_meta_path, "w") as f:
                                json.dump(
                                    {
                                        "transition_step": t_step,
                                        "detection_step": step,
                                        "ics_at_detection": mean_ics,
                                        "baseline_ics": self.transition_detector.baseline,
                                        "threshold_ics": self.transition_detector.threshold,
                                    },
                                    f,
                                    indent=2,
                                )

            # -- Regular checkpoint --
            if step % self.save_every == 0:
                self._save_checkpoint(step)

        # Final eval and checkpoint.
        self._run_probe_eval(step)
        self._run_ece_eval(step)
        self._save_checkpoint(step)

        return transition_ckpt_path
