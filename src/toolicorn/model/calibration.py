"""Calibration: logits -> calibrated probabilities and the decision confidence.

Per tool:      p_k = sigmoid(z_k / temperature + bias), the probability that tool k fits, independent of the other
               candidates and of how many there are.
Decision:      q = sigmoid(a * z(1) + sum_j c_j * (z(1) - z(j)) + d), the probability that the best tool is the
               right one, from the best score z(1) and its lead over the next m-1 scores. Without decision
               calibration, q is the p of the best tool.
The router calls the best tool if q >= threshold, otherwise no tool. The rationale is in docs/design.md.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch

# Fewer candidates than m: the missing competitors count as this far below the best score (a clear lead)
MISSING_COMPETITOR_GAP = 10.0


@dataclass(frozen=True, slots=True)
class DecisionCalibration:
    """q = sigmoid(weights . [z(1), z(1) - z(2), ..., z(1) - z(m)] + bias)."""

    weights: tuple[float, ...]
    bias: float

    @property
    def m(self) -> int:
        """How many of the best scores the confidence uses."""
        return len(self.weights)


@dataclass(frozen=True, slots=True)
class Calibration:
    """Everything that turns a scorer's logits into decisions."""

    temperature: float = 1.0
    bias: float = 0.0
    threshold: float = 0.5
    decision: DecisionCalibration | None = None

    def to_dict(self) -> dict[str, Any]:
        """The calibration as stored in a router's config."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Calibration":
        """The calibration from a router's config."""
        decision = data.get("decision")
        return cls(
            temperature=float(data["temperature"]),
            bias=float(data["bias"]),
            threshold=float(data["threshold"]),
            decision=DecisionCalibration(tuple(decision["weights"]), float(decision["bias"])) if decision else None,
        )


def tool_probabilities(logits: torch.Tensor, calibration: Calibration) -> torch.Tensor:
    """Calibrated per-tool probabilities (same shape as the logits)."""
    return torch.sigmoid(logits / calibration.temperature + calibration.bias)


def decision_features(logits: torch.Tensor, decision_m: int) -> torch.Tensor:
    """(... x m): [z(1), z(1)-z(2), ..., z(1)-z(m)], the best score and its lead over the next m-1 (m = decision_m)."""
    top = logits.topk(min(decision_m, logits.shape[-1]), dim=-1).values
    if top.shape[-1] < decision_m:
        pad = (top[..., :1] - MISSING_COMPETITOR_GAP).expand(*top.shape[:-1], decision_m - top.shape[-1])
        top = torch.cat([top, pad], dim=-1)
    return torch.cat([top[..., :1], top[..., :1] - top[..., 1:]], dim=-1)


def decision_confidence(logits: torch.Tensor, calibration: Calibration) -> torch.Tensor:
    """Q per row: calibrated probability that the best tool is the right one."""
    if calibration.decision is None:
        return tool_probabilities(logits, calibration).max(-1).values
    features = decision_features(logits.float(), calibration.decision.m)
    weights = torch.tensor(calibration.decision.weights, dtype=features.dtype, device=features.device)
    return torch.sigmoid(features @ weights + calibration.decision.bias)
