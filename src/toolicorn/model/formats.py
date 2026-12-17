"""Tool definitions in the formats agents use -> Toolicorn tools.

Accepted (one tool, a list, or a file holding them):
  MCP          {"name", "title"?, "description", "inputSchema"}; a tools/list result {"tools": [...]}, also inside
               a JSON-RPC answer {"jsonrpc", "result": {"tools": [...]}}
  OpenAI       {"type": "function", "function": {"name", "description", "parameters"}}, and the flat form of the
               Responses API {"type": "function", "name", "description", "parameters"}
  Anthropic    {"name", "description", "input_schema"}
  JSON schema  {"title", "description", "type": "object", "properties": ...}   (the title is the name)
  Toolicorn    {"tool_id", "name", "descriptions": [...]}                       (kept as it is)
  simple       {"name": "description", ...} or ["description", ...]

Out: Tool objects (tool_id: the name to call, as given; name: what the encoder reads; descriptions).
The encoder reads "name: description". Training names are snake_case words, so the name it reads is the given
name in snake_case (createIssue -> create_issue); the tool_id stays the original, so the agent can call it.
Training and inference use this one conversion, so a tool is read the same way in both.

Parameters are left out by default: the router was trained on name + description only. with_params=True adds
them (for experiments).
"""

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, TypeAlias

from toolicorn.errors import DatasetError
from toolicorn.jsonfile import read_json
from toolicorn.model.tools import Tool

logger = logging.getLogger(__name__)

# One tool or several, in any accepted format: a dict, a list of dicts or plain descriptions
ToolSpec: TypeAlias = Mapping[str, Any] | Sequence[Mapping[str, Any] | str]
# Put the file name before the tool names of several files: "auto" only where two files share a name
PrefixMode = Literal["auto", "always", "never"]

_WARNED: set[str] = set()  # conversion warnings already logged
LONG = 120  # words; longer descriptions are cut by the encoder's max_length (warned, not shortened)
_WORDS_NEXT_TO_REQUEST = 60  # about this many words of max_length are left for the request
_MAX_PARAMS = 8
_PARAM_DESCRIPTION_CHARS = 80
_SHOWN_IN_ERRORS = 10
_TOOL_KEYS = ("name", "function", "title", "tool_id")
_CONTENT_KEYS = ("description", "descriptions", "function", "inputSchema", "input_schema", "parameters", "properties")


def display_name(name: str) -> str:
    """The name as the encoder reads it: snake_case words."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).strip())
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", s)  # HTTPRequest -> HTTP_Request
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _text(value: object) -> str:
    return " ".join(str(value or "").split())


def _params(schema: Mapping[str, Any] | None) -> str:
    props = (schema or {}).get("properties") or {}
    if not isinstance(props, Mapping) or not props:
        return ""
    parts = []
    for name, spec in list(props.items())[:_MAX_PARAMS]:
        description = _text(spec.get("description")) if isinstance(spec, Mapping) else ""
        shown = display_name(name).replace("_", " ")
        parts.append(shown + (f" ({description[:_PARAM_DESCRIPTION_CHARS]})" if description else ""))
    return "Parameters: " + ", ".join(parts) + "."


def _cut(text: str, max_words: int | None) -> str:
    words = text.split()
    if not max_words or len(words) <= max_words:
        return text
    short = " ".join(words[:max_words])
    end = max(short.rfind(". "), short.rfind("! "), short.rfind("? "))
    return short[: end + 1] if end > len(short) // 2 else short + " ..."


def _is_tool(d: Mapping[str, Any]) -> bool:
    return any(k in d for k in _TOOL_KEYS) and any(k in d for k in _CONTENT_KEYS)


def unwrap(obj: object) -> list[Any]:
    """The list of tool definitions inside a file's content."""
    if isinstance(obj, Mapping):
        content: Mapping[str, Any] = obj
        result = content.get("result")
        if isinstance(result, Mapping) and "tools" in result:  # JSON-RPC answer
            content = result
        if isinstance(content.get("tools"), list):  # tools/list, Toolicorn dataset
            return list(content["tools"])
        if _is_tool(content):
            return [content]
        if all(isinstance(v, str) for v in content.values()):  # {"name": "description"}
            return [{"name": k, "description": v} for k, v in content.items()]
        msg = "not a tool definition: expected a tool, a list of tools or {'tools': [...]}"
        raise DatasetError(msg)
    if isinstance(obj, list):
        return obj
    msg = f"not a tool definition: {type(obj).__name__}"
    raise DatasetError(msg)


def _toolicorn_tool(spec: Mapping[str, Any]) -> Tool:
    tool_id = str(spec.get("tool_id") or spec["name"])
    descriptions = spec["descriptions"]
    if not isinstance(descriptions, list) or not descriptions or not all(isinstance(d, str) for d in descriptions):
        msg = f"tool {tool_id!r}: 'descriptions' must be a non-empty list of strings"
        raise DatasetError(msg)
    parameters = spec.get("parameters")
    return Tool(
        tool_id=tool_id,
        descriptions=tuple(descriptions),
        name=str(spec.get("name") or display_name(tool_id)),
        category=spec.get("category"),
        source=spec.get("source"),
        parameters=parameters if isinstance(parameters, Mapping) else None,
    )


def convert_tool(spec: object, *, with_params: bool = False, max_words: int | None = None) -> tuple[Tool, list[str]]:
    """One tool definition -> (Toolicorn tool, warnings)."""
    notes: list[str] = []
    if isinstance(spec, str):  # a plain description: read as it is
        text = _text(spec)
        return Tool(tool_id=spec, descriptions=(text,), name=text), notes
    if not isinstance(spec, Mapping):
        msg = f"not a tool definition: {spec!r:.80}"
        raise DatasetError(msg)
    if "descriptions" in spec and ("tool_id" in spec or "name" in spec):  # already a Toolicorn tool
        return _toolicorn_tool(spec), notes
    function = spec["function"] if isinstance(spec.get("function"), Mapping) else spec  # OpenAI chat completions
    annotations = function.get("annotations") or {}
    name = function.get("name") or function.get("title") or annotations.get("title")
    if not name:
        msg = f"tool without a name: {json.dumps(spec)[:120]}"
        raise DatasetError(msg)
    schema = (
        function.get("inputSchema")
        or function.get("input_schema")
        or function.get("parameters")
        or (function if "properties" in function else None)
    )
    description = _text(function.get("description"))
    if not description:
        title = _text(function.get("title") or annotations.get("title"))
        description = title if title and title != name else display_name(name).replace("_", " ")
        notes.append(f"{name}: no description, using {description!r} (the router routes much better with one)")
    if with_params and (params := _params(schema)):
        description = f"{description} {params}"
    if len(description.split()) > LONG and not max_words:
        notes.append(
            f"{name}: description has {len(description.split())} words; the encoder reads about "
            f"{LONG + _WORDS_NEXT_TO_REQUEST} together with the request (max_length), the rest is cut"
        )
    tool = Tool(tool_id=str(name), descriptions=(_cut(description, max_words),), name=display_name(name) or str(name))
    return tool, notes


def _prefixed(tool: Tool, prefix: str) -> Tool:
    """A tool of one of several servers: the prefix before its id and name."""
    return replace(tool, tool_id=f"{prefix}.{tool.tool_id}", name=display_name(f"{prefix}_{tool.name}"))


def _check_unique(tools: Sequence[Tool], hint: str = "") -> None:
    twice = sorted(t for t, n in Counter(t.tool_id for t in tools).items() if n > 1)
    if twice:
        msg = f"tool names that occur twice: {', '.join(twice[:_SHOWN_IN_ERRORS])}{hint}"
        raise DatasetError(msg)


def convert(
    obj: object, *, with_params: bool = False, max_words: int | None = None, prefix: str = ""
) -> tuple[list[Tool], list[str]]:
    """All tools in obj -> (Toolicorn tools, warnings).

    Args:
        obj: tool definitions in any accepted format.
        with_params: add the parameters to the descriptions.
        max_words: cut longer descriptions.
        prefix: put before every tool_id and name (e.g. the server name), for tools of several servers in one set.

    Returns:
        The tools and the conversion warnings.
    """
    tools, notes = [], []
    for spec in unwrap(obj):
        tool, tool_notes = convert_tool(spec, with_params=with_params, max_words=max_words)
        tools.append(_prefixed(tool, prefix) if prefix else tool)
        notes += tool_notes
    _check_unique(tools)
    return tools, notes


def save_tools(tools: Sequence[Tool], path: str | Path) -> Path:
    """Write tools as a Toolicorn tools file {"tools": [...]} (what `toolicorn format --out` writes)."""
    out = Path(path).expanduser()
    out.write_text(json.dumps({"tools": [t.to_dict() for t in tools]}, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out


def encoder_inputs(obj: object) -> list[Tool]:
    """The tools of any accepted format, ready for scoring (Tool.text); conversion warnings are logged once."""
    tools, notes = convert(obj)
    for note in notes:
        if note not in _WARNED:  # once per tool and process: an agent loop converts the same tools again and again
            _WARNED.add(note)
            logger.warning(note)
    return tools


def convert_tool_files(
    paths: Sequence[str | Path],
    *,
    with_params: bool = False,
    max_words: int | None = None,
    prefix_mode: PrefixMode = "auto",
) -> tuple[list[Tool], list[str]]:
    """Tools of several files (e.g. one per MCP server) as one set.

    Args:
        paths: the files.
        with_params: add the parameters to the descriptions.
        max_words: cut longer descriptions.
        prefix_mode: put the file name before the tools of a file: "auto" only where two files have a tool of the
            same name, "always", or "never" (duplicates are then an error).

    Returns:
        The tools and the conversion warnings.
    """
    per_file = []
    for path in map(Path, paths):
        content = read_json(path)
        tools, notes = convert(content, with_params=with_params, max_words=max_words)
        per_file.append((path, tools, notes))
    seen = Counter(t.tool_id for _, tools, _ in per_file for t in tools)
    out, notes_out = [], []
    for path, tools, notes in per_file:
        notes_out += [f"{path.name}: {note}" for note in notes]
        stem = display_name(path.stem)
        for tool in tools:
            clash = seen[tool.tool_id] > 1
            out.append(_prefixed(tool, stem) if prefix_mode == "always" or (prefix_mode == "auto" and clash) else tool)
    _check_unique(out, " (use prefix_mode='always')")
    return out, notes_out
