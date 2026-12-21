"""The interface every scorer has (the router, test fakes), and its shared part.

Calibration, metrics and validation only need a Scorer: logits for (request, candidate texts) plus a calibration.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

import torch

from toolicorn.model.calibration import Calibration, decision_confidence, tool_probabilities
from toolicorn.model.tools import Tool


@runtime_checkable
class Scorer(Protocol):
    """Anything that scores (request, candidate) pairs and holds a calibration."""

    calibration: Calibration
    direct: list[Tool]

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
        """Logits (len(queries) x candidates per query); every query has the same number of candidates."""
        ...

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Calibrated per-tool probabilities."""
        ...

    def decision_confidence(self, logits: torch.Tensor) -> torch.Tensor:
        """Calibrated probability that the best tool is right, per row."""
        ...

    def direct_texts(self) -> frozenset[str]:
        """What the encoder reads for the direct-answer tools."""
        ...

    @property
    def threshold(self) -> float:
        """The decision threshold."""
        ...


class CalibratedScorer:
    """The calibration part of a Scorer: one Calibration and the direct-answer tools.

    Subclasses provide logits().
    """

    calibration: Calibration
    direct: list[Tool]

    def __init__(self) -> None:
        """Start uncalibrated, without direct-answer tools."""
        self.calibration = Calibration()
        self.direct = []

    @property
    def threshold(self) -> float:
        """The decision threshold (chosen during calibration)."""
        return self.calibration.threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self.calibration = replace(self.calibration, threshold=value)

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Calibrated per-tool probabilities."""
        return tool_probabilities(logits, self.calibration)

    def decision_confidence(self, logits: torch.Tensor) -> torch.Tensor:
        """Calibrated probability that the best tool is right, per row."""
        return decision_confidence(logits, self.calibration)

    def direct_texts(self) -> frozenset[str]:
        """What the encoder reads for the direct-answer tools."""
        return frozenset(d.text for d in self.direct)
