"""Decisions at a threshold and the threshold rules. Shared by calibration, training and validation.

Inputs are calibrated probabilities p (rows x candidates), fit targets (rows x candidates, bool: candidate k fits
row i; no True: nothing fits) and optionally the decision confidence q per row (default: p of the best tool).
"""

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

NO_DECISION = -1  # in a decision tensor: no tool is called
DEFAULT_GRID = (0.05, 0.95)  # thresholds tried by the cost rule
MAX_WRONG_GRID = (0.05, 0.99)  # thresholds tried by the max_wrong_call rule
GRID_STEP = 0.01
_SHARE_TOLERANCE = 1e-6  # float32 shares: 1/10 is 0.10000000149
_COST_TOLERANCE = 1e-9  # costs this close count as equal
NEUTRAL_THRESHOLD = 0.5  # among equally good thresholds, the one nearest to this


def decisions(p: torch.Tensor, threshold: float, conf: torch.Tensor | None = None) -> torch.Tensor:
    """Per row: index of the chosen tool, or NO_DECISION if its confidence is below the threshold."""
    best = p.argmax(-1)
    confidence = p.max(-1).values if conf is None else conf
    return torch.where(confidence >= threshold, best, torch.full_like(best, NO_DECISION))


@dataclass(frozen=True, slots=True)
class Outcomes:
    """Per row: a tool was called, the called tool fits, some candidate fits."""

    chose: torch.Tensor
    fits: torch.Tensor
    has_fit: torch.Tensor

    @property
    def right(self) -> torch.Tensor:
        """A fitting tool was called, or no tool when nothing fits."""
        return torch.where(self.chose, self.fits, ~self.has_fit)

    @property
    def wrong_call(self) -> torch.Tensor:
        """A tool was called and it does not fit (a wrong tool, or a tool when nothing fits)."""
        return self.chose & ~self.fits

    @property
    def missed_call(self) -> torch.Tensor:
        """No tool was called although one fits."""
        return ~self.chose & self.has_fit


def outcomes(p: torch.Tensor, targets: torch.Tensor, threshold: float, conf: torch.Tensor | None = None) -> Outcomes:
    """The outcome of the decisions at a threshold."""
    chosen = decisions(p, threshold, conf)
    chose = chosen != NO_DECISION
    fits = targets.gather(1, chosen.clamp(min=0)[:, None]).squeeze(1) & chose
    return Outcomes(chose=chose, fits=fits, has_fit=targets.any(-1))


@dataclass(frozen=True, slots=True)
class ThresholdRule:
    """How the threshold is chosen: fixed, at most a share of wrong calls, or the lowest cost."""

    threshold: float | None = None  # fixed
    max_wrong_call: float | None = None  # the lowest threshold with at most this share of wrong calls
    wrong_tool_cost: float = 1.0  # cost rule: a wrong call costs this many missed calls
    none_share: float | None = None  # cost rule: weigh rows as if this share needed no tool (None: as they are)

    def describe(self) -> str:
        """One line for logs and reports."""
        if self.threshold is not None:
            return f"fixed threshold {self.threshold}"
        if self.max_wrong_call is not None:
            return f"at most {self.max_wrong_call:.1%} wrong calls"
        return f"cost: a wrong call costs {self.wrong_tool_cost}x a missed one, nothing-fits share {self.none_share}"


def decision_cost(
    p: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
    conf: torch.Tensor | None = None,
    *,
    wrong_tool_cost: float = 1.0,
    none_share: float | None = None,
) -> float:
    """Mean cost of the decisions: a wrong call costs wrong_tool_cost, a missed call 1, a right decision 0.

    none_share weighs the rows where nothing fits so that they make up this share (None: as they are).
    With wrong_tool_cost 1 and none_share None the cost is 1 - accuracy.
    """
    out = outcomes(p, targets, threshold, conf)
    cost = torch.where(out.wrong_call, torch.full_like(p[:, 0], wrong_tool_cost), out.missed_call.to(p.dtype))
    has = out.has_fit
    if none_share is None or has.all() or (~has).all():
        return cost.mean().item()
    return ((1 - none_share) * cost[has].mean() + none_share * cost[~has].mean()).item()


def wrong_call_rate(
    p: torch.Tensor, targets: torch.Tensor, threshold: float, conf: torch.Tensor | None = None
) -> float:
    """Share of all rows where a tool is called and it is the wrong one (also: a tool when nothing fits)."""
    return outcomes(p, targets, threshold, conf).wrong_call.float().mean().item()


def _grid(bounds: tuple[float, float]) -> list[float]:
    low, high = bounds
    return [round(t, 2) for t in torch.arange(low, high + GRID_STEP / 2, GRID_STEP).tolist()]


def choose_threshold(
    p: torch.Tensor,
    targets: torch.Tensor,
    conf: torch.Tensor | None = None,
    *,
    wrong_tool_cost: float = 1.0,
    none_share: float | None = None,
) -> float:
    """The threshold (0.05 to 0.95) with the lowest decision cost; by default the highest accuracy.

    On small or easy row sets the cost is often the same over a wide range: then the threshold of that range
    nearest to 0.5 is taken, not its lowest end.
    """
    grid = _grid(DEFAULT_GRID)
    costs = [decision_cost(p, targets, t, conf, wrong_tool_cost=wrong_tool_cost, none_share=none_share) for t in grid]
    lowest = min(costs)
    best = [t for t, cost in zip(grid, costs, strict=True) if cost <= lowest + _COST_TOLERANCE]
    return min(best, key=lambda t: abs(t - NEUTRAL_THRESHOLD))


def threshold_for_max_wrong(
    p: torch.Tensor, targets: torch.Tensor, max_wrong_call: float, conf: torch.Tensor | None = None
) -> float:
    """The lowest threshold (0.05 to 0.99) whose wrong-call rate is at most max_wrong_call.

    If none reaches it, the highest one, with a warning: the limit is stricter than the router can be here.
    """
    grid = _grid(MAX_WRONG_GRID)
    for threshold in grid:
        if wrong_call_rate(p, targets, threshold, conf) <= max_wrong_call + _SHARE_TOLERANCE:
            return threshold
    highest = grid[-1]
    logger.warning(
        "no threshold keeps wrong calls at or below %.1f%% (at %s: %.1f%%): using %s",
        100 * max_wrong_call,
        highest,
        100 * wrong_call_rate(p, targets, highest, conf),
        highest,
    )
    return highest


def pick_threshold(
    p: torch.Tensor, targets: torch.Tensor, rule: ThresholdRule, conf: torch.Tensor | None = None
) -> float:
    """The threshold the rule chooses on these rows."""
    if rule.threshold is not None:
        return rule.threshold
    if rule.max_wrong_call is not None:
        return threshold_for_max_wrong(p, targets, rule.max_wrong_call, conf)
    return choose_threshold(p, targets, conf, wrong_tool_cost=rule.wrong_tool_cost, none_share=rule.none_share)
