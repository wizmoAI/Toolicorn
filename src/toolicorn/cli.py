"""Command line: a thin layer over the Python API.

Every option is generated from the settings dataclasses (toolicorn.config), so every setting is defined once:

    toolicorn format github_mcp.json slack_mcp.json --out my_tools.json
    toolicorn dataset --tools my_tools.json --requests my_requests.jsonl --out my_data
    toolicorn mine --tools my_data/tools.json --requests my_data/train.jsonl my_data/validation.jsonl
    toolicorn train --tools my_data/tools.json --train my_data/train.jsonl --val my_data/validation.jsonl
    toolicorn validate --router ~/.cache/toolicorn/runs/<id>/router --test my_data/test.jsonl
    toolicorn calibrate --router <router> --tools my_tools.json --val my_requests.jsonl --out my_router
    toolicorn route <router> "weather in Vienna?" --tools tools.json
    toolicorn push --router <router> --repo you/toolicorn-router
"""

import argparse
import json
import logging
import sys
import types
import typing
from collections.abc import Callable, Sequence
from dataclasses import MISSING, Field, fields, is_dataclass
from importlib import metadata
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from toolicorn.config import MineConfig, RecalibrateConfig, TrainConfig, ValidateConfig
from toolicorn.config.commands import DatasetConfig, FormatConfig, PushConfig, RouteConfig
from toolicorn.errors import ToolicornError
from toolicorn.jsonfile import read_json
from toolicorn.log import enable_logging

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

logger = logging.getLogger(__name__)

Handler = Callable[[Any], int]
ConfigT = TypeVar("ConfigT", bound="DataclassInstance")
_DEST_SEPARATOR = "__"


# ---------------------------------------------------------------- options from dataclasses


def _unwrap_optional(hint: object) -> object:
    """X for X | None, else the hint itself."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return hint


def _default(f: Field[Any]) -> object:
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    return MISSING


def _optional_number(kind: type[float]) -> Callable[[str], float | None]:
    """An argparse type for X | None numbers: "none" gives None."""

    def convert(value: str) -> float | None:
        return None if value.lower() == "none" else kind(value)

    convert.__name__ = kind.__name__  # argparse names the type in its error messages
    return convert


def _argument(f: Field[Any], hint: object) -> dict[str, Any]:
    """Argparse keyword arguments for one field."""
    kind = f.metadata.get("cli_type") or _unwrap_optional(hint)  # cli_type: a field that Python also takes as records
    help_text = str(f.metadata.get("help", "")).replace("%", "%%")
    kwargs: dict[str, Any] = {"help": help_text}
    default = _default(f)
    if kind is bool:
        kwargs["action"] = argparse.BooleanOptionalAction
    elif typing.get_origin(kind) is Literal:
        choices = list(typing.get_args(kind))
        kwargs["choices"] = choices
        kwargs["type"] = type(choices[0])
    elif typing.get_origin(kind) is list:
        (item,) = typing.get_args(kind)
        kwargs["type"] = item
        kwargs["nargs"] = "+" if f.metadata.get("positional") else "*"
    elif kind in (int, float) and kind is not hint:  # an optional number: "none" unsets it
        kwargs["type"] = _optional_number(kind)
        kwargs["help"] = f"{help_text} (none: unset)"
    else:
        kwargs["type"] = kind
    if default is not MISSING:
        kwargs["default"] = default
    elif not f.metadata.get("positional"):
        kwargs["required"] = True
    return kwargs


def add_options(parser: argparse.ArgumentParser, cls: type, *, prefix: str = "", path: tuple[str, ...] = ()) -> None:
    """Add one option per field of a settings dataclass (nested groups recursively)."""
    hints = typing.get_type_hints(cls)
    for f in fields(cls):
        hint = hints[f.name]
        if isinstance(hint, type) and is_dataclass(hint):
            group_prefix = f.metadata.get("prefix", f"{f.name}-")
            add_options(parser, hint, prefix=prefix + group_prefix, path=(*path, f.name))
            continue
        dest = _DEST_SEPARATOR.join((*path, f.name))
        kwargs = _argument(f, hint)
        if f.metadata.get("positional"):
            parser.add_argument(dest, metavar=f.name.upper(), **kwargs)
        else:
            flag = f.metadata.get("flag") or prefix + f.name.replace("_", "-")
            if kwargs.get("action") is None:
                kwargs["metavar"] = flag.replace("-", "_").upper()
            parser.add_argument(f"--{flag}", dest=dest, **kwargs)


def build_config(cls: type[ConfigT], namespace: argparse.Namespace, path: tuple[str, ...] = ()) -> ConfigT:
    """The settings dataclass from parsed options (the inverse of add_options)."""
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        hint = hints[f.name]
        if isinstance(hint, type) and is_dataclass(hint):
            kwargs[f.name] = build_config(hint, namespace, (*path, f.name))
        else:
            kwargs[f.name] = getattr(namespace, _DEST_SEPARATOR.join((*path, f.name)))
    return cls(**kwargs)


# ---------------------------------------------------------------- commands


def _train(cfg: TrainConfig) -> int:
    from toolicorn.training.trainer import train  # noqa: PLC0415 - commands import their part on use

    train(cfg)
    return 0


def _mine(cfg: MineConfig) -> int:
    from toolicorn.data.mining import mine_hard_negatives  # noqa: PLC0415

    print(f"hard negatives -> {mine_hard_negatives(cfg)}")
    return 0


def _validate(cfg: ValidateConfig) -> int:
    from toolicorn.validation.summary import report_text  # noqa: PLC0415
    from toolicorn.validation.validate import validate  # noqa: PLC0415

    print(report_text(validate(cfg)))
    return 0


def _calibrate(cfg: RecalibrateConfig) -> int:
    from toolicorn.training.recalibrate import recalibrate  # noqa: PLC0415

    print(recalibrate(cfg).summary())
    return 0


def _push(cfg: PushConfig) -> int:
    from toolicorn.hub import publish  # noqa: PLC0415

    print(publish(cfg.router, cfg.repo, private=not cfg.public))
    return 0


def _route(cfg: RouteConfig) -> int:
    from toolicorn.model.router import Toolicorn  # noqa: PLC0415

    router = Toolicorn.from_pretrained(cfg.router, device=cfg.device)
    tools = router.prepare_tools(read_json(cfg.tools))
    decision = router.decide(cfg.query, tools, direct=cfg.use_direct)
    called = decision.tool.name if decision.tool else "no tool"
    print(f"decision: {called} (confidence {decision.confidence:.0%}, threshold {router.threshold:.0%})")
    for route in decision.ranking[: cfg.top_k]:
        print(f"{route.probability:6.1%}  {route.name}")
    return 0


def _format(cfg: FormatConfig) -> int:
    from toolicorn.model.formats import convert_tool_files, save_tools  # noqa: PLC0415

    tools, notes = convert_tool_files(
        cfg.files, with_params=cfg.with_params, max_words=cfg.max_words, prefix_mode=cfg.prefix_mode
    )
    for note in notes:
        print(f"warning: {note}", file=sys.stderr)
    if not cfg.out:
        print(json.dumps({"tools": [t.to_dict() for t in tools]}, indent=2, ensure_ascii=False))
        return 0
    save_tools(tools, cfg.out)
    if tools:
        example = tools[0].text
        print(f"{len(tools)} tools -> {cfg.out}; the router reads e.g. {example!r}", file=sys.stderr)
    else:
        print("no tools found", file=sys.stderr)
    return 0


def _dataset(cfg: DatasetConfig) -> int:
    from toolicorn.data.build import build_dataset  # noqa: PLC0415

    files = build_dataset(
        cfg.tools, cfg.requests, out=cfg.out, val_share=cfg.val_share, test_share=cfg.test_share, seed=cfg.seed
    )
    print(files.summary())
    return 0


COMMANDS: dict[str, tuple[type, Handler, str]] = {
    "train": (TrainConfig, _train, "train and calibrate a router"),
    "mine": (MineConfig, _mine, "mine hard negatives with an embedding model"),
    "validate": (ValidateConfig, _validate, "validation report of a trained router (test split)"),
    "calibrate": (RecalibrateConfig, _calibrate, "fit the calibration and threshold again, also on your own data"),
    "push": (PushConfig, _push, "upload a trained router to the Hugging Face Hub (local paths removed)"),
    "route": (RouteConfig, _route, "rank tools for one request with a trained router"),
    "format": (FormatConfig, _format, "tool definitions (MCP, OpenAI, Anthropic, JSON schema) -> Toolicorn tools"),
    "dataset": (DatasetConfig, _dataset, "your tools + your requests -> a dataset for fine-tuning"),
}


def _version() -> str:
    try:
        return metadata.version("toolicorn")
    except metadata.PackageNotFoundError:  # a source tree that is not installed
        return "0.0.0+unknown"


def parser() -> argparse.ArgumentParser:
    """The argument parser of all commands."""
    root = argparse.ArgumentParser(prog="toolicorn", description="TOOL-Intent Calibrated Open Routing Network")
    root.add_argument("-v", "--verbose", action="store_true", help="also show detailed progress (debug messages)")
    root.add_argument("--version", action="version", version=f"toolicorn {_version()}")
    sub = root.add_subparsers(dest="command", required=True)
    for name, (cls, handler, help_text) in COMMANDS.items():
        command = sub.add_parser(
            name, help=help_text, description=cls.__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        add_options(command, cls)
        command.set_defaults(handler=handler, config_class=cls)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the exit code (0 ok, 1 a Toolicorn error, 2 wrong options)."""
    args = parser().parse_args(argv)
    enable_logging(verbose=args.verbose)
    try:
        config = build_config(args.config_class, args)
        return int(args.handler(config))
    except ToolicornError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
