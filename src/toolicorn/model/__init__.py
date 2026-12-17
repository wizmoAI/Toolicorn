"""The router, its calibration and tool formats.

router.py        Toolicorn: scoring, route, decide, save / load
scorer.py        Scorer (the interface calibration and validation need) and CalibratedScorer
calibration.py   logits -> calibrated probabilities and decision confidence
decision.py      decisions at a threshold, outcomes, threshold rules
formats.py       tool definitions (MCP, OpenAI, Anthropic, JSON schema) -> Toolicorn tools
tools.py         Tool, tool_text, Route, Decision
The torch-free parts (formats, tools) import without torch.
"""

from typing import TYPE_CHECKING

from toolicorn._lazy import lazy
from toolicorn.model.formats import ToolSpec
from toolicorn.model.tools import Decision, Route, Tool, tool_text

if TYPE_CHECKING:
    from toolicorn.model.calibration import Calibration, DecisionCalibration
    from toolicorn.model.router import Toolicorn, ToolSet
    from toolicorn.model.scorer import CalibratedScorer, Scorer

__getattr__, __dir__ = lazy(
    __name__,
    {
        "CalibratedScorer": "toolicorn.model.scorer",
        "Calibration": "toolicorn.model.calibration",
        "DecisionCalibration": "toolicorn.model.calibration",
        "Scorer": "toolicorn.model.scorer",
        "ToolSet": "toolicorn.model.router",
        "Toolicorn": "toolicorn.model.router",
    },
    globals(),
)

__all__ = [
    "CalibratedScorer",
    "Calibration",
    "Decision",
    "DecisionCalibration",
    "Route",
    "Scorer",
    "Tool",
    "ToolSet",
    "ToolSpec",
    "Toolicorn",
    "tool_text",
]
