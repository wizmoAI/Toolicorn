"""Settings for `toolicorn validate` / toolicorn.validate(). Every field is also a command-line option."""

from dataclasses import dataclass, field

from toolicorn.config.base import check_at_least, check_device, coerce_groups, paths_as_str
from toolicorn.config.eval import EvalOverrides
from toolicorn.config.train import DataSource


@dataclass(frozen=True)
class ValidateConfig:
    """What to validate a trained router on, and where the report goes."""

    router: str = field(metadata={"help": "router folder (.../runs/<id>/router) or Hugging Face repo id"})
    test: DataSource | None = field(
        default=None,
        metadata={
            "cli_type": str,
            "help": "test requests (JSON list or JSON lines); without them, the router's validation requests are "
            "scored and the numbers are optimistic (they chose the epoch and the calibration)",
        },
    )
    tools: DataSource | None = field(
        default=None,
        metadata={"cli_type": str, "help": "the tools of the test requests (default: the router's training tools)"},
    )
    hard_negatives: str | None = field(
        default=None,
        metadata={"help": "hard negatives for the test requests (default: the training ones, with the training tools)"},
    )
    pairs_per_call: int = field(
        default=128, metadata={"help": "request-tool pairs per model call (lower it if the GPU runs out of memory)"}
    )
    eval: EvalOverrides = field(default_factory=EvalOverrides, metadata={"prefix": "eval-"})
    device: str = field(default="auto", metadata={"help": "auto (cuda, then mps, then cpu), cpu, mps, cuda or cuda:N"})
    out: str | None = field(
        default=None,
        metadata={
            "help": "report JSON (default: validation.json in the router folder, for Hub routers in "
            "$TOOLICORN_HOME/reports/<owner>--<name>)"
        },
    )

    def __post_init__(self) -> None:
        """Turn the eval group given as a dict into EvalOverrides; check the settings."""
        coerce_groups(self)
        paths_as_str(self, "router", "test", "tools", "hard_negatives", "out")
        check_device("device", self.device)
        check_at_least("pairs_per_call", self.pairs_per_call, 1)
