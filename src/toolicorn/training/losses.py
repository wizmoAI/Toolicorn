"""Losses on one batch: logits (rows x candidates) and fit targets (rows x candidates, bool).

Rows where nothing fits have no True; rows with several correct candidates (also_fits) several.

sigmoid:  mean yes/no loss (binary cross-entropy) over all pairs. Rows where nothing fits teach "none of these
          fits". pos_weight weighs the rare "fits" pairs (default K-1).
softmax:  -log of the softmax probability on the set C of correct candidates, -log sum_{k in C} softmax(z)_k
          (one correct tool: the usual cross-entropy). Only rows with a correct candidate (a softmax cannot say
          "none fits"; the sigmoid part handles those rows). Clean ranking.
loss:     softmax + bce_weight * sigmoid

Starting values of a model that still guesses, with K candidates: softmax ~ ln K (2.08 for K=8), sigmoid
~ ln 2 * 2(K-1)/K with pos_weight K-1 (1.21).
"""

from dataclasses import dataclass

import torch
from torch.nn import functional

from toolicorn.config.train import LossConfig


@dataclass(frozen=True, slots=True)
class LossParts:
    """The loss to back-propagate and its parts for logging."""

    total: torch.Tensor
    parts: dict[str, float]


def loss_parts(logits: torch.Tensor, targets: torch.Tensor, settings: LossConfig) -> LossParts:
    """The training loss of a batch (see the module docstring)."""
    n_candidates = logits.shape[1]
    pos_weight = float(n_candidates - 1 if settings.pos_weight is None else settings.pos_weight)
    weight = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    l_sigmoid = functional.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), pos_weight=weight)
    parts = {"sigmoid": l_sigmoid.item()}
    has = targets.any(-1)  # rows with at least one correct candidate
    total = settings.bce_weight * l_sigmoid
    if has.any():
        z_has, t_has = logits[has], targets[has]
        # -log sum_{k in C} softmax(z)_k = logsumexp(all) - logsumexp(correct)
        l_softmax = (torch.logsumexp(z_has, -1) - torch.logsumexp(z_has.masked_fill(~t_has, float("-inf")), -1)).mean()
        parts = {"softmax": l_softmax.item(), **parts}
        total = total + l_softmax
    return LossParts(total, parts)
