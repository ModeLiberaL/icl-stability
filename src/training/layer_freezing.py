"""Layer freezing for E2 arms.

Arms:
  F_A    – freeze attention Q/K/V/O weights; train MLP + LayerNorm + LM head
  F_M    – freeze MLP gate/up/down weights; train attention + LayerNorm + LM head
  F_None – no freezing (baseline continuation)
  F_KL   – no freezing (L_func_icl regularisation is handled in the trainer)

Freezing applies to ALL transformer layers, not just probe layers, so the
causal hypothesis is tested globally.

Llama-2 / Mistral layer attribute names:
  self_attn : {q_proj, k_proj, v_proj, o_proj}
  mlp       : {gate_proj, up_proj, down_proj}
  layernorms: {input_layernorm, post_attention_layernorm}
"""

import logging
from typing import Dict, List, Optional, Tuple

from transformers import PreTrainedModel

logger = logging.getLogger(__name__)

VALID_ARMS = ("F_A", "F_M", "F_None", "F_KL")

_ATTN_SUBMODULE_ATTRS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_SUBMODULE_ATTRS = ("gate_proj", "up_proj", "down_proj")


def _freeze_linear(module) -> int:
    """Set requires_grad=False on weight (and bias if present). Returns frozen param count."""
    frozen = 0
    if hasattr(module, "weight") and module.weight is not None:
        module.weight.requires_grad = False
        frozen += module.weight.numel()
    if hasattr(module, "bias") and module.bias is not None:
        module.bias.requires_grad = False
        frozen += module.bias.numel()
    return frozen


def setup_arm(
    model: PreTrainedModel,
    arm: str,
    probe_layers: Optional[List[int]] = None,
) -> None:
    """Configure requires_grad for the given E2 arm in-place."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm '{arm}'. Valid: {VALID_ARMS}")

    # Start from a clean slate: all trainable.
    for p in model.parameters():
        p.requires_grad = True

    if arm in ("F_None", "F_KL"):
        logger.info(f"Arm {arm}: all parameters trainable.")
        return

    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise RuntimeError(
            f"Cannot locate transformer layers on {type(model).__name__}. "
            "Expected model.model.layers (Llama-2 / Mistral layout)."
        )

    frozen_count = 0
    attr_names = _ATTN_SUBMODULE_ATTRS if arm == "F_A" else _MLP_SUBMODULE_ATTRS
    submodule_attr = "self_attn" if arm == "F_A" else "mlp"

    for layer in model.model.layers:
        submodule = getattr(layer, submodule_attr)
        for name in attr_names:
            if hasattr(submodule, name):
                frozen_count += _freeze_linear(getattr(submodule, name))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Arm {arm}: froze {frozen_count / 1e6:.1f}M params | "
        f"trainable {trainable / 1e6:.1f}M / {total / 1e6:.1f}M"
    )


def get_optimizer_param_groups(
    model: PreTrainedModel, weight_decay: float
) -> List[Dict]:
    """Separate bias / LayerNorm parameters (no weight decay) from the rest."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ("bias", "norm", "layernorm", "ln_")):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
