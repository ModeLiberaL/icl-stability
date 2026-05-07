"""Utilities for capturing attention weight matrices from specific layers.

Design rationale
----------------
`output_attentions=True` on the full model returns a 32-element tuple.
For Llama-2-7B at bf16, each layer's attention tensor is roughly:
    batch × heads × seq × seq × 2 bytes
    = 2 × 32 × 640 × 640 × 2 ≈ 52 MB per layer
At 32 layers: ~1.7 GB simultaneously in GPU memory.

We avoid this by immediately extracting only the probe-layer tensors and
deleting the rest of the output object.  The key insight: once we hold
references to probe tensors, the Python GC frees non-probe attention
tensors when the output object is deleted — even though they share the
computation graph with the model's outputs, because the non-probe tensors
are no longer referenced from *outside* the output object.

The ProbeForwardContext class below encapsulates this pattern cleanly.
"""

import contextlib
from typing import Dict, List, Optional

import torch
from transformers import PreTrainedModel


class ProbeForwardContext:
    """Context manager that runs a forward pass and returns only selected layers' attentions.

    Usage:
        with ProbeForwardContext(model, probe_layers) as pfc:
            logits = pfc.forward(input_ids=..., attention_mask=...)
            attentions = pfc.attentions   # dict[layer_idx -> Tensor]

    The caller retains attention tensors for probe_layers only; the remaining
    32 - len(probe_layers) tensors are freed when __exit__ is called.

    grad_enabled: if False, wraps the forward pass in torch.no_grad()
                  (use for probe evaluation; set True for L_func_icl backprop).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        probe_layers: List[int],
        grad_enabled: bool = False,
    ):
        self.model = model
        self.probe_layers = probe_layers
        self.grad_enabled = grad_enabled
        self.attentions: Dict[int, torch.Tensor] = {}
        self._outputs = None

    def __enter__(self):
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        ctx = contextlib.nullcontext() if self.grad_enabled else torch.no_grad()
        with ctx:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
            )

        # Extract probe layers BEFORE deleting outputs.
        # These tensors stay in the computation graph when grad_enabled=True.
        for i in self.probe_layers:
            self.attentions[i] = outputs.attentions[i]

        # Free the full attention tuple; non-probe tensors become unreferenced.
        logits = outputs.logits
        del outputs
        return logits

    def __exit__(self, *args):
        # Callers hold probe attention tensors; don't clear self.attentions here.
        pass


def get_pretrained_attention_baseline(
    model: PreTrainedModel,
    icl_eval_pairs: list,
    probe_layers: List[int],
    device: torch.device,
    n_samples: int = 50,
    batch_size: int = 2,
) -> Dict[int, torch.Tensor]:
    """Compute the mean pretrained attention patterns over n_samples ICL eval pairs.

    Returns a dict {layer_idx: mean_attn_tensor} where each tensor has shape
    (heads, seq_len, seq_len) — averaged over batch and samples.

    This baseline is stored once at the start of E1 and used to compute the
    Retrieval Geometry Score at each checkpoint.
    """
    import random
    samples = random.sample(icl_eval_pairs, min(n_samples, len(icl_eval_pairs)))

    layer_accum: Dict[int, List[torch.Tensor]] = {i: [] for i in probe_layers}

    model.eval()
    for start in range(0, len(samples), batch_size):
        batch = samples[start: start + batch_size]
        ids = torch.stack([b["input_ids_d1"] for b in batch]).to(device)
        mask = torch.stack([b["attention_mask_d1"] for b in batch]).to(device)

        pfc = ProbeForwardContext(model, probe_layers, grad_enabled=False)
        with pfc:
            pfc.forward(ids, mask)

        for i in probe_layers:
            # Average over batch; keep (heads, seq, seq) as float32 on CPU.
            layer_accum[i].append(pfc.attentions[i].mean(dim=0).float().cpu())

    baseline: Dict[int, torch.Tensor] = {}
    for i in probe_layers:
        baseline[i] = torch.stack(layer_accum[i]).mean(dim=0)  # (heads, seq, seq)

    model.train()
    return baseline
