"""L_func_icl: Functional ICL-geometry regularisation loss (F_KL arm).

Encourages the model to maintain sensitivity to the in-context demonstration
set by penalising the collapse of attention divergence between matched (D1)
and mismatched (D2) demonstration prefixes.

The loss is the negative mean Frobenius norm of the attention difference at
the last query token across probe layers and heads:

    L_func_icl = -mean_{l in probe_layers} ||A_l(D1)[last] - A_l(D2)[last]||_F

where A_l(D)[last] has shape (batch, heads, seq_len) and the Frobenius norm is
taken over seq_len, then averaged over batch and heads.

This directly mirrors the ICS probe metric, making the regularisation
loss interpretable alongside probe evaluations logged during training.
"""

from typing import List

import torch

from models.attention_hooks import ProbeForwardContext


def compute_l_func_icl(
    model,
    input_ids_d1: torch.Tensor,
    attention_mask_d1: torch.Tensor,
    input_ids_d2: torch.Tensor,
    attention_mask_d2: torch.Tensor,
    probe_layers: List[int],
) -> torch.Tensor:
    """Return scalar L_func_icl for a batch of (D1, D2, query) triples.

    Two separate forward passes are performed with grad enabled so that
    gradients flow back through the attention weights into the model parameters.
    The returned value is negative ICS — minimising it maximises context
    sensitivity.
    """
    last_token_pos = input_ids_d1.shape[1] - 1

    pfc_d1 = ProbeForwardContext(model, probe_layers, grad_enabled=True)
    with pfc_d1:
        pfc_d1.forward(input_ids_d1, attention_mask_d1)

    pfc_d2 = ProbeForwardContext(model, probe_layers, grad_enabled=True)
    with pfc_d2:
        pfc_d2.forward(input_ids_d2, attention_mask_d2)

    layer_diffs: List[torch.Tensor] = []
    for i in probe_layers:
        # (batch, heads, seq_len) — last-token row of attention matrix
        a1 = pfc_d1.attentions[i][:, :, last_token_pos, :].float()
        a2 = pfc_d2.attentions[i][:, :, last_token_pos, :].float()
        # ||a1 - a2||_F over seq_len, averaged over batch and heads
        diff = torch.norm(a1 - a2, dim=-1).mean()
        layer_diffs.append(diff)

    ics = torch.stack(layer_diffs).mean()
    return -ics  # minimise → maximise ICS
