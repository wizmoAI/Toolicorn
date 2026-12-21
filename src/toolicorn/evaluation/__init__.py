"""Scoring rows and the metrics on them, shared by training, calibration and validation.

scoring.py   rows / pairs -> logits and fit targets
metrics.py   decisions at a threshold, ranking, calibration error
"""

from toolicorn.evaluation.metrics import Metrics, decision_metrics, evaluate, metrics, threshold_table
from toolicorn.evaluation.scoring import collect_logits, fit_targets, score_pairs, score_rows

__all__ = [
    "Metrics",
    "collect_logits",
    "decision_metrics",
    "evaluate",
    "fit_targets",
    "metrics",
    "score_pairs",
    "score_rows",
    "threshold_table",
]
