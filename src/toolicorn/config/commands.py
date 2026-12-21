"""Settings for `toolicorn calibrate`, `push`, `route` and `format`. Every field is also a command-line option."""

from dataclasses import dataclass, field

from toolicorn.config.base import check_at_least, check_device, check_probability, paths_as_str
from toolicorn.config.constants import DEFAULT_NONE_SHARE, DEFAULT_WRONG_TOOL_COST
from toolicorn.config.train import DataSource
from toolicorn.errors import ConfigError
from toolicorn.model.formats import PrefixMode


@dataclass(frozen=True)
class RecalibrateConfig:
    """Fit a trained router's calibration and threshold again (the weights stay as they are)."""

    router: str = field(metadata={"help": "router folder or Hugging Face repo id"})
    val: DataSource | None = field(
        default=None,
        metadata={
            "cli_type": str,
            "help": "your requests to calibrate on (JSON list or JSON lines); default: the router's validation "
            "requests",
        },
    )
    tools: DataSource | None = field(
        default=None,
        metadata={"cli_type": str, "help": "the tools of --val (default: the router's training tools)"},
    )
    hard_negatives: str | None = field(default=None, metadata={"help": "hard negatives of --val (optional)"})
    n_candidates: int | None = field(
        default=None, metadata={"help": "tools you offer per request (default: the router's protocol)"}
    )
    p_missing: float | None = field(
        default=None, metadata={"help": "how often none of the offered tools fits (default: the router's protocol)"}
    )
    decision_m: int | None = field(
        default=None,
        metadata={"help": "decision calibration: best score + lead over the next m-1 tools (0 = off)"},
    )
    threshold: float | None = field(default=None, metadata={"help": "fixed decision threshold"})
    max_wrong_call: float | None = field(
        default=None, metadata={"help": "the lowest threshold with at most this share of wrong calls, e.g. 0.02"}
    )
    wrong_tool_cost: float = field(
        default=DEFAULT_WRONG_TOOL_COST,
        metadata={"help": f"cost rule: a wrong call costs this many missed calls (default {DEFAULT_WRONG_TOOL_COST})"},
    )
    none_share: float | None = field(
        default=DEFAULT_NONE_SHARE,
        metadata={
            "flag": "threshold-none-share",
            "help": "cost rule: weigh the rows as if this share needed no tool; none: weigh them as they are",
        },
    )
    use_direct: bool | None = field(
        default=None,
        metadata={
            "flag": "direct",
            "help": "offer the direct-answer tools (--no-direct: the router never answers directly); default: as the "
            "router does",
        },
    )
    device: str = field(default="auto", metadata={"help": "auto (cuda, then mps, then cpu), cpu, mps, cuda or cuda:N"})
    out: str | None = field(default=None, metadata={"help": "write the recalibrated router to this folder (a copy)"})
    in_place: bool = field(default=False, metadata={"help": "overwrite the router folder itself (local routers only)"})

    def __post_init__(self) -> None:
        """Check the settings."""
        paths_as_str(self, "router", "val", "tools", "hard_negatives", "out")
        check_device("device", self.device)
        check_at_least("n_candidates", self.n_candidates, 1)
        check_probability("p_missing", self.p_missing)
        check_at_least("decision_m", self.decision_m, 0)
        check_probability("threshold", self.threshold)
        check_probability("max_wrong_call", self.max_wrong_call)
        check_at_least("wrong_tool_cost", self.wrong_tool_cost, 0.0)
        check_probability("none_share", self.none_share)
        if (self.out is None) == (not self.in_place):
            msg = "give exactly one of out (a folder for the recalibrated copy) and in_place=True"
            raise ConfigError(msg)


@dataclass(frozen=True)
class PushConfig:
    """Upload a trained router to the Hugging Face Hub."""

    router: str = field(metadata={"help": "router folder"})
    repo: str = field(metadata={"help": "Hugging Face model repo id"})
    public: bool = field(default=False, metadata={"help": "make the repo public (default: private)"})


@dataclass(frozen=True)
class RouteConfig:
    """Rank the tools for one request."""

    router: str = field(metadata={"positional": True, "help": "router folder or Hugging Face repo id"})
    query: str = field(metadata={"positional": True, "help": "the request"})
    tools: str = field(
        metadata={"help": "JSON file: {name: description}, a list of descriptions, or MCP / OpenAI / Anthropic tools"}
    )
    top_k: int = field(default=5, metadata={"help": "tools to show"})
    device: str = field(default="auto", metadata={"help": "auto (cuda, then mps, then cpu), cpu, mps, cuda or cuda:N"})
    use_direct: bool | None = field(
        default=None,
        metadata={"flag": "direct", "help": "offer the direct-answer tools (default: as the router does)"},
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        check_device("device", self.device)
        check_at_least("top_k", self.top_k, 1)


@dataclass(frozen=True)
class DatasetConfig:
    """Your tools and requests -> tools.json + train / validation / test request files in a folder."""

    tools: str = field(metadata={"help": "your tools: the output of `toolicorn format`, or any format it accepts"})
    requests: str = field(
        metadata={"help": "your requests: JSON list or JSON lines of {query, tool_id (null: no tool), split?}"}
    )
    out: str = field(metadata={"help": "the folder to write tools.json, train.jsonl, validation.jsonl, test.jsonl to"})
    val_share: float = field(default=0.1, metadata={"help": "share of requests without a split that go to val"})
    test_share: float = field(default=0.1, metadata={"help": "share of requests without a split that go to test"})
    seed: int = field(default=0, metadata={"help": "seed of the random assignment"})


@dataclass(frozen=True)
class FormatConfig:
    """Convert tool definitions (MCP, OpenAI, Anthropic, JSON schema) into Toolicorn tools."""

    files: list[str] = field(
        metadata={"positional": True, "help": "JSON files, e.g. one MCP tools/list result per server"}
    )
    out: str | None = field(default=None, metadata={"help": "output JSON {'tools': [...]} (default: print it)"})
    with_params: bool = field(
        default=False, metadata={"help": "add the parameters to the description (the router was trained without)"}
    )
    max_words: int | None = field(default=None, metadata={"help": "cut longer descriptions (default: keep, warn)"})
    prefix_mode: PrefixMode = field(
        default="auto",
        metadata={"help": "file name before the tool names: auto = only where two files share a name"},
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        if not self.files:
            msg = "give at least one file"
            raise ConfigError(msg)
        check_at_least("max_words", self.max_words, 1)
