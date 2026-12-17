"""Calibration of a trained scorer, and the choice of the threshold.

The weights stay fixed; a few numbers are fitted on held-out rows:
1. temperature, bias: p = sigmoid(z / temperature + bias), fitted on the top_k candidates of every row (the many
   clearly wrong candidates would dominate the fit otherwise).
2. decision calibration (decision_m >= 1): q = sigmoid(a * z(1) + sum_j c_j * (z(1) - z(j)) + d), fitted on every
   row with target "the best tool fits".
3. the threshold, by a ThresholdRule (fixed, at most a share of wrong calls, or the lowest cost).
The rationale is in docs/design.md.
"""

import logging
import math

import torch
from torch.nn import functional

from toolicorn.config.train import CalibrationConfig
from toolicorn.data.sampling import Row
from toolicorn.errors import TrainingError
from toolicorn.evaluation.scoring import collect_logits
from toolicorn.model.calibration import (
    Calibration,
    DecisionCalibration,
    decision_confidence,
    decision_features,
    tool_probabilities,
)
from toolicorn.model.decision import ThresholdRule, pick_threshold
from toolicorn.model.scorer import Scorer

logger = logging.getLogger(__name__)

_LBFGS_LR = 0.1
_SIGMOID_ITERATIONS = 200
_DECISION_ITERATIONS = 300
_DECISION_L2 = 1e-3


def fit_sigmoid(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """(temperature, bias) minimising the yes/no loss of sigmoid(z / temperature + bias) against targets."""
    z, t = logits.flatten().float(), targets.flatten().float()
    log_temperature = torch.zeros(1, requires_grad=True)  # temperature = exp(log_temperature) stays > 0
    bias = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS(
        [log_temperature, bias], lr=_LBFGS_LR, max_iter=_SIGMOID_ITERATIONS, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = functional.binary_cross_entropy_with_logits(z / log_temperature.exp() + bias, t)
        loss.backward()
        return loss

    loss = opt.step(closure)
    temperature, fitted_bias = log_temperature.exp().item(), bias.item()
    _check_fit("temperature and bias", [temperature, fitted_bias], loss)
    return temperature, fitted_bias


def best_fits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per row: does the highest-scoring candidate fit?"""
    return targets.gather(1, logits.argmax(-1, keepdim=True)).squeeze(1)


def fit_decision(logits: torch.Tensor, targets: torch.Tensor, decision_m: int) -> DecisionCalibration:
    """Logistic regression on [z(1), the leads over the next decision_m - 1], target: the best tool fits."""
    features = decision_features(logits.float(), decision_m)
    hit = best_fits(logits, targets).float()
    weights = torch.zeros(decision_m, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([weights, bias], lr=_LBFGS_LR, max_iter=_DECISION_ITERATIONS, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = (
            functional.binary_cross_entropy_with_logits(features @ weights + bias, hit)
            + _DECISION_L2 * (weights**2).sum()
        )
        loss.backward()
        return loss

    loss = opt.step(closure)
    fitted = DecisionCalibration(tuple(float(v) for v in weights.detach()), bias.item())
    _check_fit("the decision calibration", [*fitted.weights, fitted.bias], loss)
    return fitted


def _check_fit(what: str, values: list[float], loss: torch.Tensor | float | None) -> None:
    """Log the final loss of a fit and refuse non-finite results."""
    final = float(loss.detach()) if isinstance(loss, torch.Tensor) else math.nan if loss is None else float(loss)
    logger.debug("calibration: %s fitted, final loss %.4f", what, final)
    if not all(math.isfinite(v) for v in values):
        msg = f"calibration failed: {what} is not finite ({values}); check the validation rows"
        raise TrainingError(msg)


def top_k_mask(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Mask of the k highest-scoring candidates per row."""
    idx = logits.topk(min(k, logits.shape[1]), dim=-1).indices
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, idx, value=True)


def threshold_rule(settings: CalibrationConfig) -> ThresholdRule:
    """The threshold rule of a CalibrationConfig."""
    return ThresholdRule(
        threshold=settings.threshold,
        max_wrong_call=settings.max_wrong_call,
        wrong_tool_cost=settings.wrong_tool_cost,
        none_share=settings.none_share,
    )


MIN_CALIBRATION_ROWS = 200


def _warn_if_weak(targets: torch.Tensor) -> None:
    """Warn when the calibration rows are too few, or none of them is a row where nothing fits."""
    n_rows = len(targets)
    if n_rows < MIN_CALIBRATION_ROWS:
        logger.warning(
            "calibration on only %d rows (fewer than %d): temperature, bias and threshold are uncertain",
            n_rows,
            MIN_CALIBRATION_ROWS,
        )
    if n_rows and targets.any(-1).all():
        logger.warning(
            "no calibration row where nothing fits: the threshold rule cannot see false calls "
            "(use p_missing > 0, or requests that need no tool)"
        )


def calibrate(
    scorer: Scorer,
    rows: list[Row],
    *,
    top_k: int,
    decision_m: int,
    rule: ThresholdRule,
    batch_size: int = 16,
) -> Calibration:
    """Fit temperature and bias, the decision calibration (decision_m >= 1) and the threshold.

    The scorer is not changed: assign the result to scorer.calibration.

    Args:
        scorer: the scorer.
        rows: held-out rows (validation, or the user's own requests).
        top_k: temperature and bias are fitted on the top_k candidates of every row.
        decision_m: the decision confidence uses the best score and its lead over the next m-1 (0: off).
        rule: how the threshold is chosen.
        batch_size: rows per model call.

    Returns:
        The fitted calibration.
    """
    logits, targets = collect_logits(scorer, rows, batch_size)
    return calibrate_logits(logits, targets, top_k=top_k, decision_m=decision_m, rule=rule)


def calibrate_logits(
    logits: torch.Tensor, targets: torch.Tensor, *, top_k: int, decision_m: int, rule: ThresholdRule
) -> Calibration:
    """calibrate() on logits that were already scored (rows x candidates), so rows are not scored twice."""
    _warn_if_weak(targets)
    selected = top_k_mask(logits, top_k)
    temperature, bias = fit_sigmoid(logits[selected], targets[selected].float())
    calibration = Calibration(temperature=temperature, bias=bias)
    p = tool_probabilities(logits, calibration)
    if decision_m >= 1:
        decision = fit_decision(logits, targets, decision_m)
        calibration = Calibration(temperature=temperature, bias=bias, decision=decision)
        conf = decision_confidence(logits, calibration)
    else:
        conf = None
    threshold = pick_threshold(p, targets, rule, conf)
    return Calibration(temperature=temperature, bias=bias, threshold=threshold, decision=calibration.decision)
