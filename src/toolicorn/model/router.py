"""The router: a cross-encoder over (request, tool description) pairs, with calibrated decisions."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from toolicorn.config.constants import CONFIG_FILE
from toolicorn.device import resolve_device
from toolicorn.errors import ConfigError, RouterFormatError
from toolicorn.hub import resolve_dir
from toolicorn.jsonfile import read_json_object
from toolicorn.model.calibration import Calibration
from toolicorn.model.formats import ToolSpec, encoder_inputs
from toolicorn.model.scorer import CalibratedScorer
from toolicorn.model.tools import Decision, Route, Tool

FORMAT_VERSION = 1  # the layout of CONFIG_FILE; other versions are refused (retrain the router)
_PAD_MULTIPLE = 64  # pad batches to a multiple of this: few distinct shapes, so GPU caches stop growing (MPS)
_DEFAULT_BATCH = 64


@dataclass(frozen=True, slots=True)
class ToolSet:
    """Tools converted once for scoring (see Toolicorn.prepare_tools)."""

    inputs: tuple[Tool, ...]

    def __len__(self) -> int:
        """Number of tools."""
        return len(self.inputs)


def _toolset(tools: ToolSpec | ToolSet | object) -> ToolSet:
    """Convert tools in any accepted format (see toolicorn.model.formats) once, to score them many times."""
    return tools if isinstance(tools, ToolSet) else ToolSet(tuple(encoder_inputs(tools)))


class Toolicorn(CalibratedScorer, nn.Module):
    """Scores (request, tool description) pairs; per tool a calibrated probability that it fits.

    Works with any Hugging Face encoder (BERT, DeBERTa, ModernBERT, ...), loaded as
    AutoModelForSequenceClassification with one output: its classification head gives one logit per pair.
    A reranker such as BAAI/bge-reranker-base keeps its trained head. A saved router is a plain Hugging Face model
    plus toolicorn_config.json (calibration and direct-answer tools).
    """

    def __init__(self, base: str = "bert-base-uncased", max_length: int = 256) -> None:
        """Load the encoder and tokenizer of a base model (or of a saved router's folder).

        The encoder is loaded in float32: a checkpoint saved in float16 (deberta-v3) breaks training on MPS. A
        classifier with another number of labels gets a new one-output head.
        """
        nn.Module.__init__(self)
        CalibratedScorer.__init__(self)
        self.encoder: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=1, dtype=torch.float32, ignore_mismatched_sizes=True
        )
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(base)
        self.base = base
        self.max_length = max_length
        self.use_direct = True  # offer the direct-answer tools (stored; decide(direct=...) overrides it per call)
        self.path: Path | None = None  # the folder it was loaded from or (by train) saved to

    @property
    def device(self) -> torch.device:
        """The device of the weights."""
        return next(self.parameters()).device

    def enable_gradient_checkpointing(self) -> None:
        """Recompute activations in the backward pass instead of storing them (less memory, ~30% more compute)."""
        self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ------------------------------------------------------------ save / load

    def save_pretrained(self, path: str | Path) -> Path:
        """Write a self-contained folder: model and tokenizer (plain Hugging Face) plus toolicorn_config.json."""
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        config = {
            "format_version": FORMAT_VERSION,
            "base_model": self.base,
            "max_length": self.max_length,
            "calibration": self.calibration.to_dict(),
            "direct": [{"name": d.name, "description": d.description} for d in self.direct],
            "use_direct": self.use_direct,
        }
        (folder / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
        return folder

    @classmethod
    def from_pretrained(
        cls, path_or_repo: str | Path, *, device: str | None = None, revision: str | None = None
    ) -> "Toolicorn":
        """Load a folder written by save_pretrained, or a Hugging Face model repo.

        device: "auto" or None (cuda, then mps, then cpu), or any torch device ("cpu", "cuda:1", ...).

        Raises:
            RouterFormatError: the folder is not a router of this format.
        """
        folder = resolve_dir(str(path_or_repo), repo_type="model", revision=revision)
        config = read_router_config(folder)
        model = cls(str(folder), int(config["max_length"]))
        model.base = str(config["base_model"])
        model.calibration = Calibration.from_dict(config["calibration"])
        model.direct = stored_direct_tools(folder)
        model.use_direct = bool(config.get("use_direct", True))
        model.path = folder
        return model.to(resolve_device(device or "auto")).eval()

    # ------------------------------------------------------------ scoring

    def encode(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> dict[str, torch.Tensor]:
        """Tokenise B requests x K candidates as B*K (request, candidate) pairs, on the model's device."""
        pairs_query = [q for q, row in zip(queries, candidates, strict=True) for _ in row]
        pairs_tool = [c for row in candidates for c in row]
        batch = self.tokenizer(
            pairs_query,
            pairs_tool,
            padding=True,
            pad_to_multiple_of=math.gcd(_PAD_MULTIPLE, self.max_length),  # must divide max_length
            truncation="longest_first",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """One logit per tokenised pair."""
        logits: torch.Tensor = self.encoder(**inputs).logits
        return logits.squeeze(-1)

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
        """Logits (len(queries) x candidates per request)."""
        scores: torch.Tensor = self(**self.encode(queries, candidates))
        return scores.view(len(queries), -1)

    @torch.no_grad()
    def _logits_of(self, query: str, texts: Sequence[str], batch_size: int) -> torch.Tensor:
        self.eval()
        parts = [self.logits([query], [texts[i : i + batch_size]])[0] for i in range(0, len(texts), batch_size)]
        return torch.cat(parts).float()

    def prepare_tools(self, tools: ToolSpec | ToolSet | object) -> ToolSet:
        """Convert tools once (conversion warnings are logged once), to route many requests with them."""
        return _toolset(tools)

    def route(
        self, query: str, tools: ToolSpec | ToolSet, *, top_k: int | None = None, batch_size: int = _DEFAULT_BATCH
    ) -> list[Route]:
        """Rank the tools for one request by the calibrated probability that each fits (highest first).

        Each probability is independent of the other tools and of how many are offered; they need not sum to 1.
        The direct-answer tools are not part of the ranking.
        """
        if top_k is not None and top_k < 1:
            msg = f"top_k must be at least 1, got {top_k}"
            raise ConfigError(msg)
        toolset = _toolset(tools)
        if not toolset.inputs:
            return []
        p = self.probabilities(self._logits_of(query, [e.text for e in toolset.inputs], batch_size))
        ranked = _ranking(toolset.inputs, p)
        return list(ranked if top_k is None else ranked[:top_k])

    def offered_direct(self, direct: bool | None = None) -> list[Tool]:
        """The direct-answer tools offered with a tool set: none if direct is False (default: use_direct)."""
        return list(self.direct) if (self.use_direct if direct is None else direct) else []

    def decide(
        self,
        query: str,
        tools: ToolSpec | ToolSet,
        *,
        threshold: float | None = None,
        direct: bool | None = None,
        batch_size: int = _DEFAULT_BATCH,
    ) -> Decision:
        """The tool to call, or none.

        The direct-answer tools are offered on top of the given tools (also when no tools are given), unless
        direct is False (default: the router's use_direct). confidence: calibrated probability that the best tool is
        right (from its score and its lead over the next tools). Decision.tool is None if confidence is below the
        threshold (default: the one chosen in calibration). Decision.ranking holds the given tools, most probable
        first.

        Raises:
            ConfigError: a given tool has the name of an offered direct-answer tool.
        """
        return self.decide_many([query], tools, threshold=threshold, direct=direct, batch_size=batch_size)[0]

    def decide_many(
        self,
        queries: Sequence[str],
        tools: ToolSpec | ToolSet,
        *,
        threshold: float | None = None,
        direct: bool | None = None,
        batch_size: int = _DEFAULT_BATCH,
    ) -> list[Decision]:
        """decide() for many requests with the same tools, scored in batches of about batch_size pairs."""
        inputs = _toolset(tools).inputs
        offered = self.offered_direct(direct)
        clash = sorted({d.name for d in offered} & {e.tool_id for e in inputs})
        if clash:
            msg = f"tools {clash} have the name of a direct-answer tool: rename them, or pass direct=False"
            raise ConfigError(msg)
        texts = [e.text for e in inputs] + [d.text for d in offered]
        if not texts:
            return [Decision(tool=None, best=None, confidence=0.0) for _ in queries]
        shown = [(e.tool_id, e.description) for e in inputs] + [(d.name, d.description) for d in offered]
        limit = self.threshold if threshold is None else threshold
        decisions = []
        for logits in self._logits_many(queries, texts, batch_size):
            p = self.probabilities(logits)
            confidence = float(self.decision_confidence(logits[None])[0])
            top = int(p.argmax())
            best = Route(shown[top][0], float(p[top]), shown[top][1])
            decisions.append(
                Decision(
                    tool=best if confidence >= limit else None,
                    best=best,
                    confidence=confidence,
                    direct=top >= len(inputs),
                    ranking=_ranking(inputs, p[: len(inputs)]),
                )
            )
        return decisions

    @torch.no_grad()
    def _logits_many(self, queries: Sequence[str], texts: Sequence[str], batch_size: int) -> list[torch.Tensor]:
        """Logits of every request with the same candidate texts (one row per request)."""
        if len(texts) > batch_size:
            return [self._logits_of(q, texts, batch_size) for q in queries]
        self.eval()
        per_call = max(1, batch_size // len(texts))
        rows: list[torch.Tensor] = []
        for start in range(0, len(queries), per_call):
            chunk = list(queries[start : start + per_call])
            rows.extend(self.logits(chunk, [list(texts)] * len(chunk)).float())
        return rows


def _ranking(inputs: Sequence[Tool], p: torch.Tensor) -> tuple[Route, ...]:
    routes = (Route(e.tool_id, float(prob), e.description) for e, prob in zip(inputs, p.tolist(), strict=True))
    return tuple(sorted(routes, key=lambda r: r.probability, reverse=True))


def stored_direct_tools(folder: Path) -> list[Tool]:
    """The direct-answer tools a router folder stores (read from its config; the weights are not loaded)."""
    return [Tool.direct_answer(d["name"], d["description"]) for d in read_router_config(folder)["direct"]]


def read_router_config(folder: Path) -> dict[str, Any]:
    """The toolicorn_config.json of a router folder.

    Raises:
        RouterFormatError: the file is missing, or has another format version or missing keys.
    """
    path = folder / CONFIG_FILE
    if not path.exists():
        msg = f"{folder} has no {CONFIG_FILE}: not a Toolicorn router, or one from an older version (retrain it)"
        raise RouterFormatError(msg)
    config = read_json_object(path, error=RouterFormatError)
    if config.get("format_version") != FORMAT_VERSION:
        msg = (
            f"{folder} was made by another Toolicorn version (format {config.get('format_version')}, "
            f"needed {FORMAT_VERSION}): retrain it"
        )
        raise RouterFormatError(msg)
    missing = {"base_model", "max_length", "calibration", "direct"} - set(config)
    if missing:
        msg = f"{path} is missing {sorted(missing)}"
        raise RouterFormatError(msg)
    return config
