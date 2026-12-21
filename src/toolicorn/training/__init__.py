"""Training and calibration of a router.

trainer.py       train() (data -> trained, calibrated, saved router) and fit() (the loop)
losses.py        sigmoid / combined loss
calibration.py   temperature and bias on the top candidates, decision calibration, threshold
recalibrate.py   recalibrate() a trained router on its own validation split or on your requests
"""

from toolicorn.training.calibration import calibrate, fit_decision, fit_sigmoid, threshold_rule
from toolicorn.training.losses import LossParts, loss_parts
from toolicorn.training.recalibrate import RecalibrationResult, recalibrate
from toolicorn.training.trainer import FitResult, fit, train

__all__ = [
    "FitResult",
    "LossParts",
    "RecalibrationResult",
    "calibrate",
    "fit",
    "fit_decision",
    "fit_sigmoid",
    "loss_parts",
    "recalibrate",
    "threshold_rule",
    "train",
]
