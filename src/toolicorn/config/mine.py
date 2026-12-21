"""Settings for `toolicorn mine` / toolicorn.mine_hard_negatives(). Every field is also a command-line option."""

from dataclasses import dataclass, field
from typing import Literal

from toolicorn.config.base import check_at_least, check_device, check_probability, paths_as_str
from toolicorn.config.constants import EMBED_MODEL, HARD_NEGATIVES_FILE
from toolicorn.errors import ConfigError

Pooling = Literal["cls", "mean"]


@dataclass(frozen=True)
class MineConfig:
    """Hard-negative mining with an embedding model."""

    tools: str | None = field(
        default=None,
        metadata={"help": "the tools (the output of `toolicorn format`); required"},
    )
    requests: list[str] = field(
        default_factory=list,
        metadata={
            "help": "request files to mine for, e.g. train.jsonl validation.jsonl test.jsonl (all you will use); "
            "required"
        },
    )
    revision: str | None = field(default=None, metadata={"help": "branch / tag / commit of Hub data"})
    embed_model: str = field(default=EMBED_MODEL, metadata={"help": "Hugging Face embedding model"})
    pooling: Pooling = field(
        default="cls", metadata={"help": "how a text becomes one vector: cls (BGE models) or mean (e5, gte, ...)"}
    )
    k: int = field(default=20, metadata={"help": "hard negatives stored per request"})
    margin: float = field(
        default=0.95, metadata={"help": "drop tools more similar than margin x the correct tool's similarity"}
    )
    batch_size: int = field(default=64, metadata={"help": "embedding batch size"})
    max_length: int = field(default=256, metadata={"help": "max tokens per text"})
    device: str = field(default="auto", metadata={"help": "auto (cuda, then mps, then cpu), cpu, mps, cuda or cuda:N"})
    cache: str | None = field(
        default=None, metadata={"help": "embedding cache file (default: $TOOLICORN_HOME/embeddings.pt)"}
    )
    out: str | None = field(
        default=None, metadata={"help": f"output JSON (default: $TOOLICORN_HOME/{HARD_NEGATIVES_FILE})"}
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        paths_as_str(self, "tools", "requests", "cache", "out")
        if self.requests and self.tools is None:
            msg = (
                "request files were given without tools: hard negatives are tools, so give the tools too "
                '(tools="tools.json" or --tools tools.json)'
            )
            raise ConfigError(msg)
        check_device("device", self.device)
        check_at_least("k", self.k, 1)
        check_probability("margin", self.margin)
        check_at_least("batch_size", self.batch_size, 1)
        check_at_least("max_length", self.max_length, 8)
