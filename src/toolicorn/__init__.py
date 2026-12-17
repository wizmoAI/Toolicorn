"""Toolicorn (TOOL-Intent Calibrated Open Routing Network): picks the right tool for an agent, or none.

    from toolicorn import Toolicorn
    router = Toolicorn.from_pretrained("path/or/hub-id")
    router.route("weather in Vienna?", tools)     # tools ranked by the calibrated probability that they fit
    router.decide("weather in Vienna?", tools)    # .tool to call (None: no tool), .confidence

    toolicorn.enable_logging()                     # show progress of train(), validate(), ... in a script

Packages: config (settings), data (datasets, candidates, mining), model (the router, calibration, tool formats),
evaluation (scoring, metrics), training (training, calibration, recalibration), validation (reports).
The settings and errors import without torch; the rest is imported on first use.
"""

import logging
from importlib import metadata as _metadata
from typing import TYPE_CHECKING

from toolicorn._lazy import lazy
from toolicorn.config import (
    CalibrationConfig,
    DataConfig,
    EvalProtocol,
    LossConfig,
    MineConfig,
    OptimConfig,
    RecalibrateConfig,
    SamplingConfig,
    TrainConfig,
    ValidateConfig,
    toolicorn_home,
)
from toolicorn.errors import ToolicornError
from toolicorn.log import enable_logging

if TYPE_CHECKING:
    from toolicorn.data.build import build_dataset
    from toolicorn.data.dataset import load_requests, load_tools
    from toolicorn.data.mining import mine_hard_negatives
    from toolicorn.hub import publish
    from toolicorn.model.formats import convert, convert_tool_files, save_tools
    from toolicorn.model.router import Toolicorn, ToolSet
    from toolicorn.model.tools import Decision, Route
    from toolicorn.training.recalibrate import recalibrate
    from toolicorn.training.trainer import train
    from toolicorn.validation.summary import report_text
    from toolicorn.validation.validate import validate

try:
    __version__ = _metadata.version("toolicorn")
except _metadata.PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

logging.getLogger(__name__).addHandler(logging.NullHandler())

_EXPORTS = {
    "Decision": "toolicorn.model.tools",
    "Route": "toolicorn.model.tools",
    "ToolSet": "toolicorn.model.router",
    "Toolicorn": "toolicorn.model.router",
    "build_dataset": "toolicorn.data.build",
    "load_requests": "toolicorn.data.dataset",
    "load_tools": "toolicorn.data.dataset",
    "mine_hard_negatives": "toolicorn.data.mining",
    "publish": "toolicorn.hub",
    "recalibrate": "toolicorn.training.recalibrate",
    "train": "toolicorn.training.trainer",
    "validate": "toolicorn.validation.validate",
    "convert": "toolicorn.model.formats",
    "convert_tool_files": "toolicorn.model.formats",
    "save_tools": "toolicorn.model.formats",
    "report_text": "toolicorn.validation.summary",
}
__getattr__, __dir__ = lazy(__name__, _EXPORTS, globals())

__all__ = [
    "CalibrationConfig",
    "DataConfig",
    "Decision",
    "EvalProtocol",
    "LossConfig",
    "MineConfig",
    "OptimConfig",
    "RecalibrateConfig",
    "Route",
    "SamplingConfig",
    "ToolSet",
    "Toolicorn",
    "ToolicornError",
    "TrainConfig",
    "ValidateConfig",
    "__version__",
    "build_dataset",
    "convert",
    "convert_tool_files",
    "enable_logging",
    "load_requests",
    "load_tools",
    "mine_hard_negatives",
    "publish",
    "recalibrate",
    "report_text",
    "save_tools",
    "toolicorn_home",
    "train",
    "validate",
]
