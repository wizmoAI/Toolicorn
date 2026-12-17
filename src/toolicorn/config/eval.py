"""The evaluation protocol: how validation and test rows are built.

Training settings (SamplingConfig) shape what the model sees while it learns. The evaluation protocol describes
the situation the router is measured in, e.g. "8 tools offered, and in 10% of the requests none of them fits".
The two are independent, so changing a training setting never changes the test.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from toolicorn.config.base import check_at_least, check_probability


@dataclass(frozen=True)
class EvalProtocol:
    """How validation and test rows are built; stored with every router and printed in every report."""

    n_candidates: int = field(default=8, metadata={"help": "evaluation: candidate tools offered per request"})
    p_missing: float = field(
        default=0.1, metadata={"help": "evaluation: share of requests whose correct tool is not offered"}
    )
    n_hard: int = field(default=3, metadata={"help": "evaluation: hard negatives per request"})
    seed: int = field(default=0, metadata={"help": "evaluation: seed of the candidate draws"})

    def __post_init__(self) -> None:
        """Check the settings."""
        check_at_least("n_candidates", self.n_candidates, 1)
        check_probability("p_missing", self.p_missing)
        check_at_least("n_hard", self.n_hard, 0)

    def to_dict(self) -> dict[str, Any]:
        """The protocol as a JSON-friendly dict."""
        return asdict(self)

    def describe(self) -> str:
        """One line for logs and reports."""
        return f"K={self.n_candidates}, p_missing={self.p_missing}, n_hard={self.n_hard}, seed={self.seed}"


@dataclass(frozen=True)
class EvalOverrides:
    """Changes to a router's evaluation protocol (None keeps the router's value)."""

    n_candidates: int | None = field(default=None, metadata={"help": "candidate tools per request"})
    p_missing: float | None = field(default=None, metadata={"help": "share of requests whose correct tool is left out"})
    n_hard: int | None = field(default=None, metadata={"help": "hard negatives per request"})
    seed: int | None = field(default=None, metadata={"help": "seed of the candidate draws"})

    def apply(self, protocol: EvalProtocol) -> EvalProtocol:
        """The protocol with the values that are set here."""
        changes = {k: v for k, v in asdict(self).items() if v is not None}
        return replace(protocol, **changes)
