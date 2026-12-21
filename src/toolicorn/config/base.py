"""Helpers shared by the settings dataclasses: checks for __post_init__ and loading from a dict."""

import logging
import re
import typing
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path, PurePath
from typing import Any, TypeVar

from toolicorn.errors import ConfigError

logger = logging.getLogger(__name__)

ConfigT = TypeVar("ConfigT")


def check_probability(name: str, value: float | None) -> None:
    """Raise ConfigError unless value is None or in [0, 1]."""
    if value is not None and not 0.0 <= value <= 1.0:
        msg = f"{name} must be between 0 and 1, got {value}"
        raise ConfigError(msg)


def check_at_least(name: str, value: float | None, minimum: float) -> None:
    """Raise ConfigError unless value is None or at least minimum."""
    if value is not None and value < minimum:
        msg = f"{name} must be at least {minimum}, got {value}"
        raise ConfigError(msg)


def _group_fields(cls: type) -> dict[str, type]:
    """The fields of a settings dataclass that are settings groups themselves (name -> group class)."""
    hints = typing.get_type_hints(cls)
    return {
        f.name: hints[f.name] for f in fields(cls) if isinstance(hints[f.name], type) and is_dataclass(hints[f.name])
    }


def _unknown(cls: type, keys: Iterable[str], where: str, *, strict: bool) -> None:
    unknown = sorted(set(keys) - {f.name for f in fields(cls)})
    if not unknown:
        return
    if strict:
        known = ", ".join(f.name for f in fields(cls))
        msg = f"{where}: unknown settings {', '.join(unknown)} (known: {known})"
        raise ConfigError(msg)
    logger.warning("%s: ignoring unknown settings %s", where, ", ".join(unknown))


_DEVICE = re.compile(r"auto|cpu|mps|cuda(:\d+)?")


def check_device(name: str, value: str) -> None:
    """Raise ConfigError unless value is auto, cpu, mps, cuda or cuda:N (checked without importing torch)."""
    if not _DEVICE.fullmatch(value):
        msg = f"{name} must be auto, cpu, mps, cuda or cuda:N, got {value!r}"
        raise ConfigError(msg)


def config_from_dict(cls: type[ConfigT], data: Mapping[str, Any], *, where: str, strict: bool = False) -> ConfigT:
    """Build a settings dataclass from a dict such as the "config" of training_info.json.

    Nested settings groups are built recursively.

    Args:
        cls: the settings dataclass.
        data: its fields as a dict (`dataclasses.asdict` of an instance).
        where: where the dict comes from, for messages.
        strict: raise ConfigError for unknown keys (settings written by hand); otherwise they are ignored with a
            warning (settings stored by another version).

    Returns:
        The settings.
    """
    if not is_dataclass(cls):
        msg = f"{cls!r} is not a dataclass"
        raise TypeError(msg)
    _unknown(cls, data, where, strict=strict)
    groups = _group_fields(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name in groups and isinstance(value, Mapping):
            value = config_from_dict(groups[f.name], value, where=f"{where}.{f.name}", strict=strict)
        kwargs[f.name] = value
    return cls(**kwargs)


def paths_as_str(config: object, *names: str) -> None:
    """In __post_init__: fields given as a Path (or a list of Paths) become strings, as from the command line."""
    for name in names:
        value = getattr(config, name)
        if isinstance(value, PurePath):
            object.__setattr__(config, name, str(value))
        elif isinstance(value, list) and any(isinstance(v, PurePath) for v in value):
            object.__setattr__(config, name, [str(v) if isinstance(v, PurePath) else v for v in value])


def coerce_groups(config: object) -> None:
    """In __post_init__: turn the settings groups given as a dict (or a plain value) into their dataclass.

    A group whose field has metadata {"from_str": name} also accepts a string or path for that field, e.g.
    TrainConfig(data="file.json") is TrainConfig(data=DataConfig(path="file.json")).

    Raises:
        ConfigError: a group is neither its dataclass, a dict nor (where allowed) a string or path.
    """
    owner = type(config).__name__
    for f in fields(config):  # type: ignore[arg-type]
        group = _group_fields(type(config)).get(f.name)
        if group is None:
            continue
        value = getattr(config, f.name)
        if isinstance(value, group):
            continue
        from_str = f.metadata.get("from_str")
        if from_str and isinstance(value, str | Path):
            value = group(**{from_str: str(value)})
        elif isinstance(value, Mapping):
            value = config_from_dict(group, value, where=f"{owner}.{f.name}", strict=True)
        else:
            accepted = f"a {group.__name__}, a dict" + (" or a path" if from_str else "")
            msg = f"{owner}.{f.name} must be {accepted}, got {type(value).__name__}"
            raise ConfigError(msg)
        object.__setattr__(config, f.name, value)  # frozen dataclass: only in __post_init__


def apply_overrides(config: ConfigT, overrides: Mapping[str, Any]) -> ConfigT:
    """Config with some fields replaced.

    A dict for a settings group changes only the fields it names (train(..., sampling={"n_candidates": 4})); a
    plain value for a group with "from_str" metadata changes that field (train(..., data="file.json")).

    Raises:
        ConfigError: an unknown setting.
    """
    cls = type(config)
    _unknown(cls, overrides, cls.__name__, strict=True)
    groups = _group_fields(cls)
    by_name = {f.name: f for f in fields(config)}  # type: ignore[arg-type]
    changes: dict[str, Any] = {}
    for name, value in overrides.items():
        group = groups.get(name)
        from_str = by_name[name].metadata.get("from_str") if group else None
        if group and isinstance(value, Mapping):
            changes[name] = apply_overrides(getattr(config, name), value)
        elif group and from_str and isinstance(value, str | Path):
            changes[name] = apply_overrides(getattr(config, name), {from_str: str(value)})
        else:
            changes[name] = value
    return replace(config, **changes)  # type: ignore[type-var]


def make_config(cls: type[ConfigT], base: ConfigT | None, overrides: Mapping[str, Any]) -> ConfigT:
    """The settings of a call: base (or the defaults) with the overrides.

    Raises:
        ConfigError: an unknown or a missing setting.
    """
    if base is not None:
        return apply_overrides(base, overrides)
    _unknown(cls, overrides, cls.__name__, strict=True)
    try:
        return cls(**overrides)
    except TypeError as e:  # a required setting is missing
        msg = f"{cls.__name__}: {e}"
        raise ConfigError(msg) from e
