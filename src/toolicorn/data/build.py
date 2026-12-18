"""Your tools and requests -> a dataset folder in the Hub layout (the `toolicorn dataset` command).

    toolicorn format github_mcp.json --out my_tools.json
    toolicorn dataset --tools my_tools.json --requests my_requests.jsonl --out my_data

Writes tools.json, train.jsonl, validation.jsonl and test.jsonl. Requests: a JSON list or JSON lines of
{"query", "tool_id" (null: no tool), "also_fits"?, "candidates"?, "source"?, "split"?}. A request with a "split"
(train / val / test) goes to that file; the others are assigned at random (val_share, test_share, seed).
"""

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolicorn.config.constants import REQUEST_FILES, TOOLS_FILE
from toolicorn.data.dataset import Role, check_requests, read_records, read_tools_file
from toolicorn.data.schema import Query, parse_requests, parse_tools
from toolicorn.errors import ConfigError, DatasetError
from toolicorn.model.formats import save_tools

_SPLITS: dict[str, Role] = {"train": "train", "val": "val", "validation": "val", "test": "test"}


@dataclass(frozen=True)
class DatasetFiles:
    """The files `build_dataset` wrote."""

    tools: Path
    train: Path
    val: Path
    test: Path
    counts: dict[str, int]  # requests per file, and the number of tools

    def summary(self) -> str:
        """What `toolicorn dataset` prints: the counts and the next steps."""
        folder = self.tools.parent
        return (
            f"{self.counts['tools']} tools; train {self.counts['train']}, val {self.counts['val']}, test "
            f"{self.counts['test']} requests -> {folder}\n"
            f"next: toolicorn mine --tools {self.tools} --requests {self.train} {self.val} {self.test}\n"
            f"      toolicorn train --init-router <router> --tools {self.tools} --train {self.train} --val {self.val}\n"
            f"      toolicorn validate --router <run>/router --test {self.test}"
        )


def save_requests(queries: Sequence[Query], path: str | Path) -> Path:
    """Write requests as JSON lines (one request per line)."""
    out = Path(path).expanduser()
    out.write_text("".join(json.dumps(q.to_dict(), ensure_ascii=False) + "\n" for q in queries), encoding="utf-8")
    return out


def build_dataset(
    tools: str | Path | Sequence[Any],
    requests: str | Path | Sequence[Any],
    *,
    out: str | Path,
    val_share: float = 0.1,
    test_share: float = 0.1,
    seed: int = 0,
) -> DatasetFiles:
    """Check your tools and requests and write them as tools.json + train / validation / test request files.

        files = build_dataset("my_tools.json", "my_requests.jsonl", out="my_data")
        train(tools=files.tools, train=files.train, val=files.val)

    Args:
        tools: a tools file (any format `toolicorn format` accepts) or tool records.
        requests: a request file (JSON list or JSON lines) or request records.
        out: the folder to write to.
        val_share: share of the requests without a "split" that go to validation.
        test_share: the same for the test.
        seed: seed of the random assignment.

    Returns:
        The written files.

    Raises:
        DatasetError: the tools or requests are malformed, a request names an unknown tool, a split is unknown,
            or the validation or test set is empty although its share is above 0.
    """
    if not (val_share >= 0 and test_share >= 0 and val_share + test_share <= 1):
        msg = f"val_share and test_share must be at least 0 and sum to at most 1, got {val_share} + {test_share}"
        raise ConfigError(msg)
    tool_list = parse_tools(read_tools_file(tools) if isinstance(tools, str | Path) else list(tools), where=str(tools))
    records = read_records(requests) if isinstance(requests, str | Path) else list(requests)
    rng = random.Random(seed)
    parts: dict[Role, list[Any]] = {"train": [], "val": [], "test": []}
    for i, record in enumerate(records):
        given = record.get("split") if isinstance(record, dict) else None
        if given is not None and given not in _SPLITS:
            msg = f"request {i}: unknown split {given!r} (use train, val or test)"
            raise DatasetError(msg)
        draw = rng.random()
        drawn: Role = "test" if draw < test_share else "val" if draw < test_share + val_share else "train"
        parts[_SPLITS[given] if given else drawn].append(record)
    queries: dict[str, tuple[Query, ...]] = {
        role: parse_requests(rows, where=f"{requests} ({role})") for role, rows in parts.items()
    }
    check_requests(tool_list, queries)
    for role, share in (("val", val_share), ("test", test_share)):
        if share > 0 and not queries[role]:
            msg = (
                f"the {role} set is empty ({len(records)} requests, {role}_share={share}): add requests, give some a "
                f'"split": "{role}", or set {role}_share=0'
            )
            raise DatasetError(msg)
    folder = Path(out).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    paths = {role: save_requests(qs, folder / REQUEST_FILES[role]) for role, qs in queries.items()}
    return DatasetFiles(
        tools=save_tools(tool_list, folder / TOOLS_FILE),
        train=paths["train"],
        val=paths["val"],
        test=paths["test"],
        counts={"tools": len(tool_list), **{role: len(qs) for role, qs in queries.items()}},
    )
