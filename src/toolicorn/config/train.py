"""Settings for `toolicorn train` / toolicorn.train(). Every field is also a command-line option.

TrainConfig holds what most runs change (base model, epochs, ...). The other settings are grouped: DataConfig
(tools, training and validation requests), SamplingConfig (training candidates), LossConfig, CalibrationConfig,
OptimConfig and the evaluation protocol (EvalProtocol).
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, TypeAlias

from toolicorn.config.base import (
    check_at_least,
    check_device,
    check_probability,
    coerce_groups,
    config_from_dict,
    paths_as_str,
)
from toolicorn.config.constants import (
    DEFAULT_NONE_SHARE,
    DEFAULT_WRONG_TOOL_COST,
    HARD_NEGATIVES_FILE,
    TRAINING_INFO_FILE,
)
from toolicorn.config.eval import EvalProtocol
from toolicorn.errors import ConfigError, RouterFormatError
from toolicorn.jsonfile import read_json_object

# A data input: a local file, a Hugging Face dataset spec ("owner/name" or "owner/name/file"), or records in memory
DataSource: TypeAlias = str | Sequence[Mapping[str, Any]]
IN_MEMORY = "in-memory"  # how records given in memory are stored in training_info.json (with their sha256)
_SOURCE = {"cli_type": str}  # the command line takes a path or Hub spec


@dataclass(frozen=True)
class DataConfig:
    """The training data: the tools, the training and validation requests, and how they are used.

    tools and train are required for training (local files, Hub files "owner/name/file" or records in memory).
    """

    tools: DataSource | None = field(
        default=None,
        metadata={**_SOURCE, "help": "the tools: the output of `toolicorn format` or any format it accepts"},
    )
    train: DataSource | None = field(
        default=None, metadata={**_SOURCE, "help": "training requests (JSON list or JSON lines)"}
    )
    val: DataSource | None = field(
        default=None,
        metadata={
            **_SOURCE,
            "help": "validation requests (best epoch, calibration); without them, 10%% of the training requests are "
            "held out at random",
        },
    )
    revision: str | None = field(default=None, metadata={"help": "branch / tag / commit of Hub data"})
    hard_negatives: str | None = field(
        default=None,
        metadata={
            "help": f"hard negatives from `toolicorn mine` ({HARD_NEGATIVES_FILE}): local file or Hugging Face "
            "dataset repo id; strongly recommended"
        },
    )
    unseen_tool_share: float = field(
        default=0.0,
        metadata={
            "help": "share of the tools with validation requests held out of training (never trained on, never a wrong "
            "candidate), to measure how the router does on new tools; validation then mixes seen and unseen tools, "
            "so for your own tools keep 0 or recalibrate afterwards"
        },
    )
    unseen_seed: int = field(default=0, metadata={"help": "which tools are held out as unseen"})
    max_queries_per_tool: int | None = field(
        default=None,
        metadata={
            "help": "for unbalanced data: at most this many training requests per tool, so a few frequent tools do "
            "not dominate (drops requests, adds none; no-tool and direct-answer requests are not capped)"
        },
    )
    max_queries: int | None = field(
        default=None,
        metadata={"help": "train on a sample of this many training requests; validation stays the same"},
    )
    use_direct: bool = field(
        default=True,
        metadata={
            "flag": "direct",
            "help": "offer the direct-answer tools (--no-direct: the router never answers directly; their requests "
            "then need no tool)",
        },
    )

    def __post_init__(self) -> None:
        """Check the settings; a path given as Path becomes a string."""
        paths_as_str(self, "tools", "train", "val", "hard_negatives")
        check_at_least("max_queries_per_tool", self.max_queries_per_tool, 1)
        check_at_least("max_queries", self.max_queries, 1)
        if not 0.0 <= self.unseen_tool_share < 1.0:
            msg = f"unseen_tool_share must be at least 0 and below 1, got {self.unseen_tool_share}"
            raise ConfigError(msg)
        if self.tools is None and (self.train is not None or self.val is not None):
            msg = (
                "training or validation requests were given without tools: their tool ids are checked against the "
                'tools, so give tools too (tools="tools.json" or --tools tools.json)'
            )
            raise ConfigError(msg)


@dataclass(frozen=True)
class SamplingConfig:
    """How the candidates of a training row are drawn."""

    n_candidates: int = field(default=8, metadata={"help": "training: candidate tools per request"})
    n_hard: int = field(default=3, metadata={"help": "training: hard negatives per row (the rest random)"})
    p_missing: float = field(
        default=0.2,
        metadata={"help": "training: chance to drop the correct tool, so that no candidate fits (teaches 'no tool')"},
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        min_candidates = 2
        check_at_least("n_candidates", self.n_candidates, min_candidates)
        check_at_least("n_hard", self.n_hard, 0)
        check_probability("p_missing", self.p_missing)


@dataclass(frozen=True)
class LossConfig:
    """The training loss: softmax ranking + bce_weight * per-tool sigmoid (see toolicorn.training.losses)."""

    bce_weight: float = field(
        default=0.5, metadata={"help": "weight of the sigmoid part: loss = softmax + weight * sigmoid"}
    )
    pos_weight: float | None = field(
        default=None,
        metadata={
            "help": "weight of 'fits' pairs in the sigmoid part (default: the candidates per row minus 1, counting "
            "the direct-answer tools too)"
        },
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        check_at_least("bce_weight", self.bce_weight, 0.0)
        check_at_least("pos_weight", self.pos_weight, 0.0)


@dataclass(frozen=True)
class CalibrationConfig:
    """Calibration and the threshold rule (see toolicorn.training.calibration)."""

    top_k: int = field(
        default=3,
        metadata={"flag": "calib-top-k", "help": "temperature and bias are fitted on the top k candidates per row"},
    )
    decision_m: int = field(
        default=2,
        metadata={
            "help": "decision confidence from the best score and its lead over the next m-1 tools (0 = the best "
            "tool's probability)"
        },
    )
    threshold: float | None = field(
        default=None,
        metadata={"help": "fixed decision threshold (default: chosen on validation by the rule below)"},
    )
    wrong_tool_cost: float = field(
        default=DEFAULT_WRONG_TOOL_COST,
        metadata={
            "help": "cost rule: a wrong tool call (wrong tool, or a tool when none fits) costs this many missed "
            "calls; 1 = highest accuracy"
        },
    )
    max_wrong_call: float | None = field(
        default=None,
        metadata={
            "help": "instead of the cost rule: the lowest threshold with at most this share of wrong calls, "
            "e.g. 0.02 for tools that send, pay or delete"
        },
    )
    none_share: float | None = field(
        default=DEFAULT_NONE_SHARE,
        metadata={
            "flag": "threshold-none-share",
            "help": "cost rule: weigh the rows as if this share of requests needed no tool (None: as they are)",
        },
    )

    def __post_init__(self) -> None:
        """Check the settings."""
        check_at_least("top_k", self.top_k, 1)
        check_at_least("decision_m", self.decision_m, 0)
        check_probability("threshold", self.threshold)
        check_at_least("wrong_tool_cost", self.wrong_tool_cost, 0.0)
        check_probability("max_wrong_call", self.max_wrong_call)
        check_probability("none_share", self.none_share)


@dataclass(frozen=True)
class OptimConfig:
    """Optimiser, memory and logging."""

    weight_decay: float = field(default=0.01, metadata={"help": "AdamW weight decay"})
    warmup: float = field(default=0.06, metadata={"help": "learning-rate warmup, share of the steps"})
    grad_clip: float = field(default=1.0, metadata={"help": "gradient norm clipping"})
    gradient_checkpointing: bool = field(
        default=True, metadata={"help": "recompute activations instead of storing them: much less memory"}
    )
    mixed_precision: bool = field(
        default=True,
        metadata={"help": "mixed precision on CUDA: bfloat16 where supported, else float16 (MPS and CPU: float32)"},
    )
    empty_cache: bool = field(
        default=False, metadata={"help": "return cached GPU memory every 50 steps (helps when MPS memory grows)"}
    )
    log_every: int = field(default=100, metadata={"help": "log the training loss every N steps"})

    def __post_init__(self) -> None:
        """Check the settings."""
        check_at_least("weight_decay", self.weight_decay, 0.0)
        check_probability("warmup", self.warmup)
        check_at_least("grad_clip", self.grad_clip, 0.0)
        check_at_least("log_every", self.log_every, 1)


@dataclass(frozen=True)
class TrainConfig:
    """All settings of a training run."""

    data: DataConfig = field(default_factory=DataConfig, metadata={"prefix": ""})
    base: str = field(
        default="bert-base-uncased",
        metadata={"help": "any Hugging Face encoder, or a reranker such as BAAI/bge-reranker-base"},
    )
    init_router: str | None = field(
        default=None,
        metadata={
            "help": "fine-tuning: start from this trained router (folder or Hugging Face repo) instead of a base "
            "model; base and max_length are then the router's"
        },
    )
    max_length: int = field(default=256, metadata={"help": "max tokens per (request, tool description) pair"})
    epochs: int = field(default=3, metadata={"help": "training epochs"})
    lr: float = field(default=2e-5, metadata={"help": "learning rate"})
    batch_size: int = field(default=8, metadata={"help": "requests per step (pairs = batch_size x K)"})
    seed: int = field(default=0, metadata={"help": "training randomness: model start values, order, candidates"})
    device: str = field(default="auto", metadata={"help": "auto (cuda, then mps, then cpu), cpu, mps, cuda or cuda:N"})
    out: str | None = field(
        default=None, metadata={"help": "output folder (default: a new $TOOLICORN_HOME/runs/<timestamp>-<id>)"}
    )
    save_checkpoints: bool = field(
        default=False, metadata={"help": "write a checkpoint to the output folder after every epoch (for --resume)"}
    )
    resume: bool = field(
        default=False, metadata={"help": "continue a run from the checkpoint in --out (after a crash or a sleep)"}
    )
    overwrite: bool = field(
        default=False, metadata={"help": "replace a router that already exists in the output folder"}
    )
    push_to_hub: str | None = field(
        default=None, metadata={"help": "upload the trained router to this Hugging Face model repo (private)"}
    )
    sampling: SamplingConfig = field(default_factory=SamplingConfig, metadata={"prefix": ""})
    loss: LossConfig = field(default_factory=LossConfig, metadata={"prefix": "loss-"})
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig, metadata={"prefix": ""})
    optim: OptimConfig = field(default_factory=OptimConfig, metadata={"prefix": ""})
    eval: EvalProtocol = field(default_factory=EvalProtocol, metadata={"prefix": "eval-"})

    def __post_init__(self) -> None:
        """Turn groups given as dicts into their dataclass; paths given as Path into strings; check the settings."""
        coerce_groups(self)
        paths_as_str(self, "base", "init_router", "out")
        check_device("device", self.device)
        min_length = 8
        check_at_least("max_length", self.max_length, min_length)
        check_at_least("epochs", self.epochs, 1)
        check_at_least("lr", self.lr, 0.0)
        check_at_least("batch_size", self.batch_size, 1)


def records_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """The sha256 of records given in memory, independent of their order."""
    lines = sorted(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str) for r in records)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def stored_source(source: DataSource | None) -> str | None:
    """How a data input is written to training_info.json: its path, or "in-memory:<sha256>" for records."""
    if source is None or isinstance(source, str):
        return source
    return f"{IN_MEMORY}:{records_sha256(source)}"


def is_in_memory(source: object) -> bool:
    """Whether a stored data input was records in memory (they cannot be loaded again)."""
    return isinstance(source, str) and source.startswith(f"{IN_MEMORY}:")


def stored_config(cfg: TrainConfig) -> dict[str, Any]:
    """The settings as training_info.json stores them: records in memory become "in-memory:<sha256>"."""
    data = cfg.data
    plain = replace(cfg, data=replace(data, tools=None, train=None, val=None))
    out = asdict(plain)
    out["data"].update({k: stored_source(getattr(data, k)) for k in ("tools", "train", "val")})
    return out


def config_of_router(router_dir: str | Path) -> TrainConfig | None:
    """The TrainConfig a router was trained with (from its training_info.json), or None if it has none."""
    path = Path(router_dir) / TRAINING_INFO_FILE
    if not path.exists():
        return None
    stored = read_json_object(path, error=RouterFormatError).get("config")
    if not isinstance(stored, dict):
        msg = f"{path} has no settings ('config')"
        raise RouterFormatError(msg)
    return config_from_dict(TrainConfig, stored, where=str(path))
