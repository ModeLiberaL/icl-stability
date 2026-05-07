"""In-Context Sensitivity (ICS) Probe.

Measures how much the model's attention at the last query token changes when
the in-context demonstration set is swapped from D1 to D2.

A HIGH ICS score means the model is in *inference-like* mode: its attention
pattern at the prediction position is strongly sensitive to which demos are
shown.

A LOW ICS score means the model is in *retrieval-like* mode: it pays
attention to the structural pattern of the demos, not their specific content.

The phase transition is defined as ICS rising >threshold above the pretrained
baseline for `consecutive_checkpoints` consecutive evaluation points.

Design note on which token position to use
-------------------------------------------
We use the LAST token of the formatted prompt (the position right before the
model generates the answer).  For MMLU this is the ":" after "Answer".
This is the model's "summary" step — the position where calibrated confidence
in the answer lives.  Using a middle-of-query token would be noisier.

The `query_start_pos` field in each ICL eval pair encodes the index of the
first query token.  The last token is `seq_len - 1` (since we don't append
the answer during ICS evaluation).  We use `seq_len - 1` throughout.
"""

from typing import Dict, List, Optional, Tuple

import torch


def compute_ics_probe(
    attn_d1: Dict[int, torch.Tensor],
    attn_d2: Dict[int, torch.Tensor],
    probe_layers: List[int],
    last_token_pos: int,
) -> Tuple[float, Dict[int, float]]:
    """Compute the ICS score between two attention snapshots.

    Parameters
    ----------
    attn_d1, attn_d2 : dicts mapping layer_idx -> Tensor (batch, heads, seq, seq)
        Attention weights from forward passes with D1 and D2 prefixes.
        Both must have identical sequence lengths (guaranteed by our
        fixed-length ICL eval set construction).
    probe_layers : layer indices to aggregate over.
    last_token_pos : sequence position of the last input token.

    Returns
    -------
    ics_mean : float — mean ICS over probe layers and heads.
    per_layer : dict mapping layer_idx -> per-layer ICS.
    """
    per_layer: Dict[int, float] = {}
    for i in probe_layers:
        a1 = attn_d1[i][:, :, last_token_pos, :]  # (batch, heads, seq)
        a2 = attn_d2[i][:, :, last_token_pos, :]
        # Frobenius norm of the difference, averaged over batch and heads.
        diff = torch.norm(a1.float() - a2.float(), dim=-1)  # (batch, heads)
        per_layer[i] = diff.mean().item()

    ics_mean = sum(per_layer.values()) / len(per_layer)
    return ics_mean, per_layer


def evaluate_ics_probe(
    model,
    icl_eval_loader,
    probe_layers: List[int],
    device: torch.device,
    n_batches: int = 25,
) -> Tuple[float, Dict[int, float]]:
    """Run ICS probe evaluation over n_batches from the ICL eval loader.

    Returns (mean_ics, per_layer_ics).
    """
    from models.attention_hooks import ProbeForwardContext

    model.eval()
    all_ics: List[float] = []
    per_layer_accum: Dict[int, List[float]] = {i: [] for i in probe_layers}

    for _, batch in zip(range(n_batches), icl_eval_loader):
        last_token_pos = batch["input_ids_d1"].shape[1] - 1

        pfc_d1 = ProbeForwardContext(model, probe_layers, grad_enabled=False)
        with pfc_d1:
            pfc_d1.forward(
                input_ids=batch["input_ids_d1"].to(device),
                attention_mask=batch["attention_mask_d1"].to(device),
            )

        pfc_d2 = ProbeForwardContext(model, probe_layers, grad_enabled=False)
        with pfc_d2:
            pfc_d2.forward(
                input_ids=batch["input_ids_d2"].to(device),
                attention_mask=batch["attention_mask_d2"].to(device),
            )

        ics, per_layer = compute_ics_probe(
            pfc_d1.attentions, pfc_d2.attentions, probe_layers, last_token_pos
        )
        all_ics.append(ics)
        for i, v in per_layer.items():
            per_layer_accum[i].append(v)

    model.train()
    mean_ics = sum(all_ics) / len(all_ics)
    per_layer_mean = {i: sum(v) / len(v) for i, v in per_layer_accum.items()}
    return mean_ics, per_layer_mean


class TransitionDetector:
    """Stateful detector for the ICL phase transition.

    Fires when the ICS probe exceeds `baseline * (1 + ics_rise_threshold)`
    for `consecutive_checkpoints` consecutive probe evaluations.

    Records T* (the training step at which the first of the consecutive
    threshold-crossing checkpoints occurred).
    """

    def __init__(
        self,
        baseline_ics: float,
        ics_rise_threshold: float = 0.50,
        consecutive_checkpoints: int = 3,
    ):
        self.baseline = baseline_ics
        self.threshold = baseline_ics * (1.0 + ics_rise_threshold)
        self.consecutive = consecutive_checkpoints
        self._run: int = 0          # current consecutive-exceed count
        self._run_start_step: Optional[int] = None
        self.transition_detected: bool = False
        self.transition_step: Optional[int] = None

    def update(self, ics: float, step: int) -> bool:
        """Feed a new ICS measurement.  Returns True if transition just fired."""
        if self.transition_detected:
            return False

        if ics > self.threshold:
            if self._run == 0:
                self._run_start_step = step
            self._run += 1
        else:
            self._run = 0
            self._run_start_step = None

        if self._run >= self.consecutive:
            self.transition_detected = True
            self.transition_step = self._run_start_step
            return True
        return False
