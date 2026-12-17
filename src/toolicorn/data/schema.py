"""Typed records for tools, requests and hard negatives, with validation on load.

Tools file: what `toolicorn format` writes ({"tools": [...]}), any format it accepts, or Parquet (one tool per row):

    {"tools": [{"tool_id": str, "name": str?, "descriptions": [str, ...], "category": str?, "source": str?,
                "parameters": {...}?}, ...]}

Request file (JSON list, JSON lines or Parquet, one per purpose: train, val, test), or the same records in memory:

    {"query": str, "tool_id": str | null, "also_fits": [tool_id, ...]?, "candidates": [tool_id, ...]?,
     "source": str?}

- tool_id null: the request needs no tool (and no direct-answer tool fits). NaN (pandas) is read as null.
- name: shown to the encoder as "name: description"; without one, the id in snake_case.
- descriptions[0] is the canonical description (evaluation, inference); the others are wordings used in training.
- also_fits: other tools that would do the job just as well; never used as wrong candidates for this request.
- candidates: tools that are plausible but wrong for this request (hard negatives).
- category "direct_answer": a tool for requests the language model answers itself (small talk, writing, ...).
  Offered with every tool set and never held out.
- source: where the tool or request comes from (free text); kept, not used by Toolicorn.
Other keys are allowed and ignored. Request texts must be unique within a file and across the files of a call.
"""

import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from toolicorn.errors import DatasetError
from toolicorn.model.formats import convert_tool, display_name, unwrap
from toolicorn.model.tools import Tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Query:
    """A request with the tool that fits it.

    tool_ids is empty for a request that needs no tool and has one entry otherwise (other tools that fit as well are
    in also_fits).
    """

    text: str
    tool_ids: tuple[str, ...] = ()
    also_fits: frozenset[str] = frozenset()
    candidates: tuple[str, ...] = ()
    source: str | None = None

    @property
    def tool_id(self) -> str | None:
        """The tool of the request; None if it needs no tool."""
        return self.tool_ids[0] if self.tool_ids else None

    @property
    def needs_no_tool(self) -> bool:
        """Whether no tool fits the request."""
        return not self.tool_ids

    def to_dict(self) -> dict[str, Any]:
        """The request as it is stored in a dataset file."""
        out: dict[str, Any] = {"query": self.text, "tool_id": self.tool_id}
        if self.also_fits:
            out["also_fits"] = sorted(self.also_fits)
        if self.candidates:
            out["candidates"] = list(self.candidates)
        if self.source is not None:
            out["source"] = self.source
        return out


@dataclass(frozen=True, slots=True)
class HardNegatives:
    """The output of `toolicorn mine`.

    negatives: request text -> the most similar wrong tools (most similar first).
    data_fingerprint: the fingerprint of the tools they were mined for (None in files without it).
    """

    negatives: Mapping[str, tuple[str, ...]]
    data_fingerprint: str | None = None

    @classmethod
    def from_dict(cls, raw: object, *, where: str) -> "HardNegatives":
        """Parse a hard-negatives file (a "duplicates" section of older files is ignored)."""
        data = _mapping(raw, where)
        negatives = _mapping(data.get("negatives"), f"{where}: negatives")
        return cls(
            negatives={str(q): tuple(map(str, ts)) for q, ts in negatives.items()},
            data_fingerprint=_optional_str(data, "data_fingerprint", where),
        )


# ---------------------------------------------------------------- parsing helpers


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        msg = f"{where}: expected a JSON object, got {type(value).__name__}"
        raise DatasetError(msg)
    return value


def _list(raw: Mapping[str, Any], key: str, where: str) -> list[Any]:
    value = raw.get(key)
    if not isinstance(value, list):
        msg = f"{where}: '{key}' must be a list"
        raise DatasetError(msg)
    return value


def _str(item: Mapping[str, Any], key: str, where: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value:
        msg = f"{where}: '{key}' must be a non-empty string"
        raise DatasetError(msg)
    return value


def _optional_str(item: Mapping[str, Any], key: str, where: str) -> str | None:
    value = item.get(key)
    if value is not None and not isinstance(value, str):
        msg = f"{where}: '{key}' must be a string or null"
        raise DatasetError(msg)
    return value


def _str_list(item: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = item.get(key) or []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        msg = f"{where}: '{key}' must be a list of strings"
        raise DatasetError(msg)
    return tuple(value)


def _tool(raw: object, where: str) -> Tool:
    item = _mapping(raw, where)
    parameters = item.get("parameters")
    tool_id = _str(item, "tool_id", where)
    descriptions = _str_list(item, "descriptions", where)
    if not descriptions:
        hint = ' (did you mean "descriptions": [...]?)' if "description" in item else ""
        msg = f"{where}: tool {tool_id!r} has no descriptions{hint}"
        raise DatasetError(msg)
    return Tool(
        tool_id=tool_id,
        descriptions=descriptions,
        # without a name, the encoder reads the id in snake_case, as for tools given at inference
        name=_optional_str(item, "name", where) or display_name(tool_id),
        category=_optional_str(item, "category", where),
        source=_optional_str(item, "source", where),
        parameters=parameters if isinstance(parameters, Mapping) else None,
    )


def _query(raw: object, where: str) -> Query:
    item = _mapping(raw, where)
    if "tool_id" not in item:
        msg = f"{where}: 'tool_id' is missing (use null for a request that needs no tool)"
        raise DatasetError(msg)
    tool_id = _optional_str(item, "tool_id", where)
    return Query(
        text=_str(item, "query", where),
        tool_ids=(tool_id,) if tool_id else (),
        also_fits=frozenset(_str_list(item, "also_fits", where)),
        candidates=_str_list(item, "candidates", where),
        source=_optional_str(item, "source", where),
    )


def _check_unique(values: Iterable[str], what: str, where: str) -> None:
    twice = sorted(v for v, n in Counter(values).items() if n > 1)
    if twice:
        shown = ", ".join(repr(v[:60]) for v in twice[:5])
        msg = f"{where}: {len(twice)} {what}(s) occur more than once, e.g. {shown}"
        raise DatasetError(msg)


def parse_tools(raw: object, *, where: str) -> tuple[Tool, ...]:
    """Tools from a tools file's content or a list of tool records (any format `toolicorn format` accepts).

    Raises:
        DatasetError: a tool is malformed, has no description, or a tool id occurs twice.
    """
    tools = []
    for i, spec in enumerate(unwrap(raw)):
        if isinstance(spec, Mapping) and "tool_id" in spec:
            tools.append(_tool(spec, f"{where}: tools[{i}]"))
        else:
            tools.append(convert_tool(spec)[0])
    _check_unique((t.tool_id for t in tools), "tool_id", where)
    return tuple(tools)


def parse_requests(raw: object, *, where: str) -> tuple[Query, ...]:
    """Requests from a request file's content or a list of records (NaN values are read as missing).

    Raises:
        DatasetError: not a list of objects, a request is malformed, or a request text occurs twice.
    """
    if not isinstance(raw, list):
        msg = f"{where}: expected a list of requests (JSON list or JSON lines), got {type(raw).__name__}"
        raise DatasetError(msg)
    queries = tuple(_query(_nan_as_none(r, f"{where}[{i}]"), f"{where}[{i}]") for i, r in enumerate(raw))
    _check_unique((q.text for q in queries), "request text", where)
    return queries


def _nan_as_none(raw: object, where: str) -> Mapping[str, Any]:
    """A record with NaN values (empty cells of a pandas DataFrame) as None: tool_id NaN means no tool."""
    item = _mapping(raw, where)
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in item.items()}
