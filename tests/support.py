"""Builders and fakes shared by the tests (see conftest.py for the fixtures)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from toolicorn.config.constants import CONFIG_FILE, TRAINING_INFO_FILE
from toolicorn.config.train import DataConfig, TrainConfig, stored_config
from toolicorn.data.prepare import Prepared, prepare
from toolicorn.data.schema import parse_requests, parse_tools
from toolicorn.model.router import FORMAT_VERSION
from toolicorn.model.scorer import CalibratedScorer
from toolicorn.model.tools import Tool

CHAT = Tool.direct_answer("chat", "casual small talk")


Parts = dict[str, list[dict[str, Any]]]  # "tools", "train", "val", "test" -> records


def data_parts(
    *,
    n_tools: int = 30,
    n_queries: int = 300,
    direct: Sequence[str] = ("chat",),
    n_direct_queries: int = 30,
    n_no_tool: int = 0,
    names: bool = True,
) -> Parts:
    """Tools and requests where request i asks for tool i % n_tools with the word "thing<k>".

    Of every ten rounds over the tools, one goes to val, two to test and seven to train.
    """
    tools: list[dict[str, Any]] = [
        {"tool_id": f"t{i}", **({"name": f"t{i}"} if names else {}), "descriptions": [f"does thing{i} well"]}
        for i in range(n_tools)
    ]
    tools += [
        {"tool_id": d, "name": d, "descriptions": [CHAT.description if d == "chat" else f"{d} answers"],
         "category": "direct_answer"}
        for d in direct
    ]  # fmt: skip
    queries: list[dict[str, Any]] = [
        {"query": f"please thing{i % n_tools} now {i}", "tool_id": f"t{i % n_tools}", "source": "generated/writer-a"}
        for i in range(n_queries)
    ]
    queries += [
        {"query": f"hello small talk {i}", "tool_id": direct[i % len(direct)], "source": "generated/writer-b"}
        for i in range(n_direct_queries if direct else 0)
    ]
    queries += [{"query": f"unrelated words {i}", "tool_id": None} for i in range(n_no_tool)]
    role = ("val", "test", "test", *["train"] * 7)
    parts: Parts = {"tools": tools, "train": [], "val": [], "test": []}
    for k, q in enumerate(queries):
        rounds = k // n_tools if k < n_queries else k  # tool requests by round: every tool is in every file
        parts[role[rounds % len(role)]].append(q)
    return parts


def write_data(folder: Path, parts: Parts | None = None) -> dict[str, Path]:
    """Write tools.json and train / val / test request files (JSON lines); returns their paths."""
    parts = parts if parts is not None else data_parts()
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"tools": folder / "tools.json"}
    paths["tools"].write_text(json.dumps({"tools": parts["tools"]}), encoding="utf-8")
    for role in ("train", "val", "test"):
        paths[role] = folder / f"{role}.jsonl"
        paths[role].write_text("".join(json.dumps(r) + "\n" for r in parts.get(role, [])), encoding="utf-8")
    return paths


def prepared(settings: DataConfig | None = None, parts: Parts | None = None, **kwargs: Any) -> Prepared:  # noqa: ANN401 - data_parts arguments
    """The prepared data of data_parts (in memory)."""
    parts = parts if parts is not None else data_parts(**kwargs)
    tools = parse_tools(parts["tools"], where="tools")
    requests = {r: parse_requests(parts[r], where=r) for r in ("train", "val", "test") if parts.get(r)}
    return prepare(tools, settings or DataConfig(), requests)  # type: ignore[arg-type]


def write_router(folder: Path, files: dict[str, Path], **data_settings: Any) -> Path:  # noqa: ANN401 - DataConfig fields
    """A router folder without weights trained on files (training_info.json, toolicorn_config.json)."""
    router = folder / "router"
    router.mkdir(parents=True)
    data = DataConfig(tools=str(files["tools"]), train=str(files["train"]), val=str(files["val"]), **data_settings)
    cfg = TrainConfig(data=data)
    trained = sorted({json.loads(line)["tool_id"] or "" for line in files["train"].read_text().splitlines()} - {""})
    info = {"config": stored_config(cfg), "trained_tools": trained, "train_direct_share": 0.0}
    (router / TRAINING_INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    config = {
        "format_version": FORMAT_VERSION,
        "base_model": "none",
        "max_length": 64,
        "calibration": {"temperature": 1.0, "bias": 0.0, "threshold": 0.5, "decision": None},
        "direct": [{"name": CHAT.name, "description": CHAT.description}],
    }
    (router / CONFIG_FILE).write_text(json.dumps(config), encoding="utf-8")
    return router


def word_logits(queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
    """Shared words of request and candidate, minus 1.5."""
    return torch.tensor(
        [
            [float(len(set(q.lower().split()) & set(c.lower().replace("_", " ").replace(":", " ").split()))) - 1.5
             for c in row]
            for q, row in zip(queries, candidates, strict=True)
        ]
    )  # fmt: skip


class WordScorer(CalibratedScorer):
    """Scores a pair by shared words; records every pair it scores."""

    def __init__(self, direct: Sequence[Tool] = (CHAT,)) -> None:
        """A scorer with the given direct-answer tools."""
        super().__init__()
        self.direct = list(direct)
        self.use_direct = True
        self.seen: list[tuple[str, str]] = []

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
        """Word-overlap logits."""
        self.seen += [(q, c) for q, row in zip(queries, candidates, strict=True) for c in row]
        return word_logits(queries, candidates)


class SavingWordScorer(WordScorer):
    """A WordScorer that can be saved like a router (only its config)."""

    def save_pretrained(self, path: Path) -> Path:
        """Write the config part of a router folder."""
        path.mkdir(parents=True, exist_ok=True)
        config = {
            "format_version": FORMAT_VERSION,
            "base_model": "none",
            "max_length": 64,
            "calibration": self.calibration.to_dict(),
            "direct": [{"name": d.name, "description": d.description} for d in self.direct],
            "use_direct": self.use_direct,
        }
        (path / CONFIG_FILE).write_text(json.dumps(config), encoding="utf-8")
        return path


class TableScorer(CalibratedScorer, nn.Module):
    """A trainable scorer: one weight per candidate text (enough to learn which tool texts fit)."""

    def __init__(self, texts: Sequence[str]) -> None:
        """One weight per text."""
        nn.Module.__init__(self)
        CalibratedScorer.__init__(self)
        self.index = {t: i for i, t in enumerate(texts)}
        self.weights = nn.Parameter(torch.zeros(len(texts)))

    @property
    def device(self) -> torch.device:
        """The device of the weights."""
        return self.weights.device

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:  # noqa: ARG002
        """The weight of every candidate text (the request is ignored)."""
        return torch.stack([self.weights[[self.index[c] for c in row]] for row in candidates])


class PairScorer(CalibratedScorer, nn.Module):
    """A trainable cross-scorer: dot product of a learned vector of the request's first word and of the candidate.

    It can only rank right if training works, so it checks the whole loop without a language model.
    """

    def __init__(self, words: Sequence[str], texts: Sequence[str], dim: int = 8) -> None:
        """Vectors for the first words of requests and for candidate texts."""
        nn.Module.__init__(self)
        CalibratedScorer.__init__(self)
        self.word_index = {w: i for i, w in enumerate(words)}
        self.text_index = {t: i for i, t in enumerate(texts)}
        generator = torch.Generator().manual_seed(0)
        self.words = nn.Parameter(0.1 * torch.randn(len(words), dim, generator=generator))
        self.texts = nn.Parameter(0.1 * torch.randn(len(texts), dim, generator=generator))

    @property
    def device(self) -> torch.device:
        """The device of the weights."""
        return self.words.device

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
        """Vector of the request's first word . vector of every candidate text."""
        q = self.words[[self.word_index[query.split()[0]] for query in queries]]
        c = torch.stack([self.texts[[self.text_index[t] for t in row]] for row in candidates])
        return torch.einsum("bd,bkd->bk", q, c)
