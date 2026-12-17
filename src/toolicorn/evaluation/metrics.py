"""Metrics on calibrated probabilities p (rows x candidates) and fit targets (rows x candidates, bool).

Decision (what the router does): the most probable tool if its decision confidence q >= threshold, else no tool.
- acc             share of rows decided right: a fitting tool, or no tool when nothing fits
- missed_call     rows where a tool fits: share decided "no tool" (gave up although a tool would have been right)
- wrong_tool      rows where a tool fits: share where a tool that does not fit was called
- no_tool_recall  rows where nothing fits: share decided "no tool"
- false_call      rows where nothing fits: share where a tool was called anyway (= 1 - no_tool_recall)
- direct_pick     rows where nothing fits: share where a direct-answer tool has the highest p (diagnostic)
On rows where a tool fits, acc + missed_call + wrong_tool = 1.
Ranking (rows where a tool fits, threshold ignored): rank_acc (a fitting tool is ranked first), top3.
Probabilities: nll (mean yes/no loss over all pairs), ece (calibration error of q: rows grouped in bins of 0.1,
|mean q - share where the best tool fits| weighted by the bin's share), ece_top3 (the same for the three most
probable tools of every row).
"""

import itertools
import math
from collections.abc import Sequence
from typing import TypedDict

import torch
from torch.nn import functional

from toolicorn.data.sampling import Row
from toolicorn.evaluation.scoring import collect_logits, direct_mask
from toolicorn.model.calibration import Calibration, decision_confidence, tool_probabilities
from toolicorn.model.decision import outcomes
from toolicorn.model.scorer import Scorer

THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
TOP_K = 3
DEFAULT_BINS = 10
_EPS = 1e-7


class Metrics(TypedDict, total=False):
    """Metrics of a set of rows (keys are missing when a metric has no rows to be computed on)."""

    acc: float
    missed_call: float
    wrong_tool: float
    no_tool_recall: float
    false_call: float
    direct_pick: float
    rank_acc: float
    top3: float
    nll: float
    ece: float
    ece_top3: float
    cost: float


class Bin(TypedDict):
    """One confidence bin of a reliability diagram."""

    bin: str
    share: float
    confidence: float
    accuracy: float


def format_metrics(m: Metrics) -> str:
    """One log line: "acc 0.912, nll 0.301, ..."."""
    return ", ".join(f"{k} {v:.3f}" for k, v in m.items())


def _bins(conf: torch.Tensor, hit: torch.Tensor, n_bins: int) -> list[Bin]:
    out: list[Bin] = []
    edges = torch.linspace(0, 1, n_bins + 1).tolist()
    for low, high in itertools.pairwise(edges):
        mask = (conf > low) & (conf <= high) if low > 0 else (conf >= low) & (conf <= high)
        if mask.any():
            out.append(
                {
                    "bin": f"{low:.1f}-{high:.1f}",
                    "share": mask.float().mean().item(),
                    "confidence": conf[mask].mean().item(),
                    "accuracy": hit[mask].float().mean().item(),
                }
            )
    return out


def _ece(bins: Sequence[Bin]) -> float:
    return sum(b["share"] * abs(b["confidence"] - b["accuracy"]) for b in bins)


def _fits_at(targets: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return targets.gather(1, index.clamp(min=0)[:, None]).squeeze(1)


def reliability(
    p: torch.Tensor, targets: torch.Tensor, conf: torch.Tensor | None = None, n_bins: int = DEFAULT_BINS
) -> list[Bin]:
    """Best tool per row, in confidence bins: share of rows, mean confidence, share where that tool fits."""
    confidence = p.max(-1).values if conf is None else conf
    return _bins(confidence, _fits_at(targets, p.argmax(-1)), n_bins)


def top_k_reliability(p: torch.Tensor, targets: torch.Tensor, k: int = TOP_K, n_bins: int = DEFAULT_BINS) -> list[Bin]:
    """The same for the k most probable tools of every row (the shortlist)."""
    idx = p.topk(min(k, p.shape[1]), dim=-1).indices
    return _bins(p.gather(1, idx).flatten(), targets.gather(1, idx).flatten(), n_bins)


def decision_metrics(
    p: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
    conf: torch.Tensor | None = None,
    direct: torch.Tensor | None = None,
) -> Metrics:
    """The decision metrics at a threshold (see the module docstring)."""
    out = outcomes(p, targets, threshold, conf)
    has = out.has_fit
    result: Metrics = {"acc": out.right.float().mean().item()}
    if has.any():
        result["missed_call"] = out.missed_call[has].float().mean().item()
        result["wrong_tool"] = out.wrong_call[has].float().mean().item()
    if (~has).any():
        result["no_tool_recall"] = (~out.chose[~has]).float().mean().item()
        result["false_call"] = out.chose[~has].float().mean().item()
        if direct is not None:
            result["direct_pick"] = _fits_at(direct, p.argmax(-1))[~has].float().mean().item()
    return result


def metrics(
    p: torch.Tensor,
    targets: torch.Tensor,
    *,
    threshold: float = 0.5,
    conf: torch.Tensor | None = None,
    n_bins: int = DEFAULT_BINS,
    direct: torch.Tensor | None = None,
) -> Metrics:
    """All metrics of a set of rows.

    Args:
        p: per-tool probabilities (rows x candidates).
        targets: fit targets (rows x candidates).
        threshold: the decision threshold.
        conf: decision confidence q per row (default: p of the best tool).
        n_bins: confidence bins of the calibration error.
        direct: mask of the direct-answer tools (rows x candidates), for direct_pick.

    Returns:
        The metrics.
    """
    result = decision_metrics(p, targets, threshold, conf, direct)
    has = targets.any(-1)
    if has.any():
        p_fit, targets_fit = p[has], targets[has]
        result["rank_acc"] = _fits_at(targets_fit, p_fit.argmax(-1)).float().mean().item()
        top = p_fit.topk(min(TOP_K, p.shape[1]), -1).indices
        result["top3"] = targets_fit.gather(1, top).any(-1).float().mean().item()
    # NaN probabilities (a diverged model) give a NaN loss instead of an error, so training can react to it
    nan = torch.isnan(p).any().item()
    result["nll"] = (
        math.nan if nan else functional.binary_cross_entropy(p.clamp(_EPS, 1 - _EPS), targets.float()).item()
    )
    result["ece"] = _ece(reliability(p, targets, conf, n_bins))
    result["ece_top3"] = _ece(top_k_reliability(p, targets, TOP_K, n_bins))
    return result


def threshold_table(
    p: torch.Tensor,
    targets: torch.Tensor,
    conf: torch.Tensor | None = None,
    thresholds: Sequence[float] = THRESHOLDS,
    direct: torch.Tensor | None = None,
) -> dict[float, Metrics]:
    """Decision metrics for several thresholds: what the router would do with each."""
    return {t: decision_metrics(p, targets, t, conf, direct) for t in thresholds}


def calibrated_metrics(
    calibration: Calibration, logits: torch.Tensor, targets: torch.Tensor, direct: torch.Tensor | None = None
) -> Metrics:
    """The metrics of logits that were already scored, with a given calibration and its threshold."""
    return metrics(
        tool_probabilities(logits, calibration),
        targets,
        threshold=calibration.threshold,
        conf=decision_confidence(logits, calibration),
        direct=direct,
    )


def evaluate(scorer: Scorer, rows: Sequence[Row], batch_size: int = 16) -> Metrics:
    """Metrics of a scorer with its current calibration and threshold on fixed rows."""
    logits, targets = collect_logits(scorer, rows, batch_size)
    return metrics(
        scorer.probabilities(logits),
        targets,
        threshold=scorer.threshold,
        conf=scorer.decision_confidence(logits),
        direct=direct_mask(scorer, rows),
    )
