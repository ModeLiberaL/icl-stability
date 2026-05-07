"""Model and tokenizer loading utilities."""

import logging
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "bfloat16",
    gradient_checkpointing: bool = True,
    device_map: str = "auto",
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and its tokenizer.

    Flash attention is intentionally NOT enabled here because we need to
    materialise attention weight matrices for the ICS probe and L_func_icl.
    If a future experiment does not require attention weights (e.g. for
    full-scale ablations), pass attn_implementation="flash_attention_2"
    and disable probe computation.
    """
    torch_dtype = getattr(torch, dtype)

    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Llama-2 and Mistral don't have a pad token; use EOS.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model: {model_name} in {dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        # Standard (eager) attention so weights are materialised.
        attn_implementation="eager",
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # gradient_checkpointing_enable sets use_cache=False automatically on
        # modern transformers; assert to catch version drift.
        assert not model.config.use_cache, (
            "use_cache must be False when gradient_checkpointing is enabled. "
            "Check your transformers version (>=4.38 recommended)."
        )

    model.train()
    return model, tokenizer


def get_model_layer_count(model: PreTrainedModel) -> int:
    """Return the number of transformer decoder layers."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return len(model.model.layers)
    raise ValueError(f"Cannot determine layer count for {type(model).__name__}")


def freeze_non_trainable(model: PreTrainedModel) -> None:
    """Set requires_grad=False for all parameters (used before selectively unfreezing)."""
    for p in model.parameters():
        p.requires_grad = False


def count_trainable_params(model: PreTrainedModel) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
