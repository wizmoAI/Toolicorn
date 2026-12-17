"""Loading tools, requests and hard negatives (local, Hub or in memory), fingerprints and checks.

Every data input is a local file, a Hugging Face dataset spec ("owner/name" for the default file of that role, or
"owner/name/file") or records in memory (a list of dicts). Files are JSON, JSON lines or Parquet (.parquet, the
format of Hugging Face datasets, e.g. "owner/name/queries/train-00000-of-00001.parquet"; needs pyarrow). The formats
are described in toolicorn.data.schema.
"""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from toolicorn.config.constants import HARD_NEGATIVES_FILE, REQUEST_FILES, TOOLS_FILE
from toolicorn.config.train import DataSource, records_sha256
from toolicorn.data.schema import HardNegatives, Query, parse_requests, parse_tools
from toolicorn.errors import DatasetError, SourceNotFoundError
from toolicorn.hub import resolve_file
from toolicorn.jsonfile import read_json
from toolicorn.model.tools import Tool

Role = Literal["train", "val", "test"]
_FINGERPRINT_LENGTH = 16
_READ_BLOCK = 1 << 20
_SHOWN_IDS = 10
PARQUET_SUFFIX = ".parquet"


def _without_none(value: Any) -> Any:  # noqa: ANN401 - any value of a Parquet row
    """The value without None entries in its dicts (a Parquet struct column holds every key, None where missing).

    Only for nested values: a top-level None is meaningful (tool_id None is a request that needs no tool).
    """
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_none(v) for v in value]
    return value


def read_parquet(path: str | Path) -> list[dict[str, Any]]:
    """The rows of a Parquet file (the format of Hugging Face datasets) as records; None inside nested fields left out.

    Raises:
        ImportError: pyarrow is not installed (pip install 'toolicorn[parquet]').
        DatasetError: the file is not a valid Parquet file.
    """
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency, only needed for Parquet files
    except ImportError as e:
        msg = f"{path}: reading Parquet files needs pyarrow: pip install 'toolicorn[parquet]'"
        raise ImportError(msg) from e
    try:
        rows = pq.read_table(Path(path)).to_pylist()
    except (OSError, ValueError) as e:  # pyarrow's ArrowIOError and ArrowInvalid
        msg = f"{path}: not a valid Parquet file ({e})"
        raise DatasetError(msg) from e
    return [{k: _without_none(v) for k, v in r.items()} for r in rows]


def is_parquet(path: str | Path) -> bool:
    """True for a .parquet file (read with read_parquet), False for JSON or JSON lines."""
    return Path(path).suffix.lower() == PARQUET_SUFFIX


def read_tools_file(path: str | Path) -> object:
    """The content of a tools file: JSON (any format `toolicorn format` accepts) or Parquet (one tool per row).

    Raises:
        SourceNotFoundError: no such file.
        DatasetError: the file is not valid JSON or Parquet.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        msg = f"file not found: {file}"
        raise SourceNotFoundError(msg)
    return read_parquet(file) if is_parquet(file) else read_json(file)


def read_records(path: str | Path) -> list[Any]:
    """The records of a JSON list, a JSON-lines file or a Parquet file.

    Raises:
        SourceNotFoundError: no such file.
        DatasetError: a line or the file is not valid JSON, or not a valid Parquet file.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        msg = f"file not found: {file}"
        raise SourceNotFoundError(msg)
    if is_parquet(file):
        return read_parquet(file)
    text = file.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        content = read_json(file)
        return content if isinstance(content, list) else [content]
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            msg = f"{file}: line {number} is not valid JSON ({e})"
            raise DatasetError(msg) from e
    return rows


def load_tools(source: DataSource, *, revision: str | None = None) -> tuple[Tool, ...]:
    """The tools of a tools file (JSON or Parquet), a Hub spec or tool records in memory.

    Raises:
        DatasetError: a tool is malformed or a tool id occurs twice.
    """
    if isinstance(source, str):
        path = resolve_file(source, TOOLS_FILE, revision=revision)
        return parse_tools(read_tools_file(path), where=str(path))
    return parse_tools(list(source), where="tools (in memory)")


def load_requests(source: DataSource, role: Role, *, revision: str | None = None) -> tuple[Query, ...]:
    """The requests of a request file (JSON list, JSON lines or Parquet), a Hub spec or records in memory.

    Raises:
        DatasetError: a request is malformed or a request text occurs twice.
    """
    if isinstance(source, str):
        path = resolve_file(source, REQUEST_FILES[role], revision=revision)
        return parse_requests(read_records(path), where=str(path))
    return parse_requests(list(source), where=f"{role} requests (in memory)")


def load_hard_negatives(spec: str) -> HardNegatives:
    """Load the output of `toolicorn mine` (local file or Hub)."""
    path = resolve_file(spec, HARD_NEGATIVES_FILE)
    return HardNegatives.from_dict(read_json(path), where=str(path))


def fingerprint(source: DataSource | None, filename: str, *, revision: str | None = None) -> str | None:
    """A short sha256 of a data input (file, Hub file or records), to notice when data changed since training.

    Returns:
        The fingerprint, or None when there is no input or the file cannot be found.
    """
    if source is None:
        return None
    if not isinstance(source, str):
        return records_sha256(source)[:_FINGERPRINT_LENGTH]
    try:
        path = resolve_file(source, filename, revision=revision)
    except SourceNotFoundError:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_READ_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()[:_FINGERPRINT_LENGTH]


def check_requests(tools: Sequence[Tool], files: Mapping[str, Sequence[Query]]) -> None:
    """The checks of a call's data, before any model is loaded.

    Raises:
        DatasetError: a request names a tool id (tool_id, also_fits, candidates) that is not among the tools (all
            unknown ids are listed with their counts), or a request text occurs in two files.
    """
    known = {t.tool_id for t in tools}
    used = Counter(t for queries in files.values() for q in queries for t in (*q.tool_ids, *q.also_fits, *q.candidates))
    missing = {t: n for t, n in used.items() if t not in known}
    if missing:
        ranked = sorted(missing.items(), key=lambda kv: -kv[1])
        shown = ", ".join(f"{t} ({n}x)" for t, n in ranked[:_SHOWN_IDS])
        more = f" and {len(missing) - _SHOWN_IDS} more" if len(missing) > _SHOWN_IDS else ""
        msg = f"{len(missing)} tool ids in the requests are not among the tools: {shown}{more}"
        raise DatasetError(msg)
    seen: dict[str, str] = {}
    for name, queries in files.items():
        for q in queries:
            if seen.get(q.text, name) != name:
                msg = f"the request {q.text[:60]!r} is in both {seen[q.text]} and {name}: every request belongs to one"
                raise DatasetError(msg)
            seen[q.text] = name


def untrained_tools(train: Iterable[Query], others: Iterable[Query], direct: Collection[str]) -> list[str]:
    """Tools of evaluation requests that no training request has (those rows measure tools never trained on)."""
    trained = {t for q in train for t in q.tool_ids}
    return sorted({t for q in others for t in q.tool_ids if t not in trained and t not in direct})


def cap_requests_per_tool(
    queries: Sequence[Query], max_queries_per_tool: int | None, *, direct: Collection[str] = (), seed: int = 0
) -> list[Query]:
    """Keep at most max_queries_per_tool requests per tool (a fixed random sample), for unbalanced data.

    When a few tools have many more requests than the rest (e.g. requests taken from real logs, where search gets
    2,000 and most tools 30), training mostly sees those few tools and the router favours them. With a cap of e.g.
    50, every tool contributes at most 50 requests. No-tool requests and the requests of direct-answer tools are not
    capped: direct-answer tools are offered with every tool set and should be as frequent as chat is in real
    requests. The cap only drops requests, it adds none, so tools with few requests stay rare.

    Args:
        queries: the requests (training uses it on the training requests only, never on validation or test).
        max_queries_per_tool: the cap; None or 0 keeps every request.
        direct: the direct-answer tools (not capped).
        seed: seed of the sample.

    Returns:
        The kept requests.
    """
    if not max_queries_per_tool:
        return list(queries)
    rng = random.Random(seed)
    by_tool: dict[str | None, list[Query]] = {}
    for q in queries:
        by_tool.setdefault(q.tool_id, []).append(q)
    kept: list[Query] = []
    for tool_id, group in by_tool.items():
        capped = tool_id is not None and tool_id not in direct and len(group) > max_queries_per_tool
        kept += rng.sample(group, max_queries_per_tool) if capped else group
    return kept


def with_direct_tools(tools: Sequence[Tool], direct: Sequence[Tool]) -> tuple[Tool, ...]:
    """Add a router's direct-answer tools to the tools, as they are offered at inference.

    A router stores its direct-answer tools and offers them with every tool set. Tools of your own usually do not
    list them; without this, fine-tuning, validation and recalibration on such data would not offer them, and a
    fine-tuned router would lose them. Tools whose name is already a tool id or name of the tools are skipped.
    """
    have = {t.tool_id for t in tools} | {t.name for t in tools if t.name}
    return (*tools, *(Tool.direct_answer(d.name, d.description) for d in direct if d.name not in have))


def without_direct(queries: Sequence[Query], direct: Collection[str]) -> tuple[Query, ...]:
    """The requests as if there were no direct-answer tools: their requests need no tool."""
    return tuple(
        replace(q, tool_ids=tuple(t for t in q.tool_ids if t not in direct), also_fits=q.also_fits - set(direct))
        for q in queries
    )
