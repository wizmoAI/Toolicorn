"""Hard negatives: the most similar wrong tools per request, found with an embedding model.

Training on tools that look plausible but are wrong teaches the router to tell similar tools apart. The
similarity of a request and a tool is the highest cosine similarity of the request with any of the tool's
descriptions (training also shows one description at a time). A tool almost as similar to the request as the
correct one (more than margin x its similarity) is not stored as a hard negative: it is often a valid alternative,
not a wrong answer. Requests that two tools really fit say so themselves, with also_fits.

Embeddings are cached, so mining again with another k or margin is fast. The dataset itself is not changed:

    hard_negatives.json  {"model", "pooling", "similarity", "k", "margin", "negatives": {request: [tool_id, ...]}}
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from toolicorn.config.base import make_config
from toolicorn.config.constants import HARD_NEGATIVES_FILE, TOOLS_FILE
from toolicorn.config.env import toolicorn_home
from toolicorn.config.mine import MineConfig
from toolicorn.data.dataset import check_requests, fingerprint, load_requests, load_tools
from toolicorn.data.embedding import Embedder, TextEmbedder
from toolicorn.data.schema import Query
from toolicorn.device import resolve_device
from toolicorn.errors import ConfigError
from toolicorn.model.tools import Tool

logger = logging.getLogger(__name__)

CACHE_FILE = "embeddings.pt"
_NO_CORRECT_TOOL = -1
# similarity used for requests without a correct tool: above any cosine, so the positive-aware filter keeps all
_NO_FILTER_SIMILARITY = 9.0
_CHUNK = 1024


def owner_index(owner: Sequence[int], n_tools: int) -> torch.Tensor:
    """n_tools x max descriptions: the description rows of every tool, padded with -1."""
    rows: list[list[int]] = [[] for _ in range(n_tools)]
    for description, tool in enumerate(owner):
        rows[tool].append(description)
    width = max(map(len, rows))
    return torch.tensor([row + [-1] * (width - len(row)) for row in rows])


@torch.no_grad()
def topk_similar(
    queries: torch.Tensor,
    descriptions: torch.Tensor,
    owner: Sequence[int],
    correct: Sequence[int],
    *,
    k: int,
    margin: float,
    device: str,
) -> list[list[int]]:
    """Per request: up to k most similar wrong tools (indices), most similar first.

    Args:
        queries: request embeddings.
        descriptions: description embeddings; owner[r] is the tool of description r.
        owner: tool index of every description.
        correct: index of the correct tool of every request, or -1 for no-tool requests.
        k: tools per request.
        margin: drop tools more similar than margin x the correct tool's similarity.
        device: where to compute.

    Returns:
        The tool indices per request.
    """
    n_tools = max(owner) + 1
    emb = descriptions.to(device)
    idx = owner_index(owner, n_tools).to(device)
    result = []
    for start in range(0, len(queries), _CHUNK):
        sim_desc = queries[start : start + _CHUNK].to(device) @ emb.T  # chunk x descriptions
        pad = torch.full((len(sim_desc), 1), -float("inf"), device=device, dtype=sim_desc.dtype)
        sim = torch.cat([sim_desc, pad], dim=1)[:, idx].amax(dim=-1)  # chunk x tools; column -1 = padding
        pos = torch.tensor(correct[start : start + _CHUNK], device=device)
        has = pos != _NO_CORRECT_TOOL
        rows = torch.arange(len(pos), device=device)
        pos_sim = torch.where(has, sim[rows, pos.clamp(min=0)], torch.full_like(sim[:, 0], _NO_FILTER_SIMILARITY))
        sim[margin * pos_sim[:, None] < sim] = -float("inf")  # positive-aware filter
        sim[rows[has], pos[has]] = -float("inf")  # never the correct tool itself
        top = sim.topk(min(k, sim.shape[1]), dim=-1)
        for js, vs in zip(top.indices.tolist(), top.values.tolist(), strict=True):
            result.append([j for j, v in zip(js, vs, strict=True) if v != -float("inf")])
    return result


def _embeddings(
    cfg: MineConfig, tools: Sequence[Tool], queries: Sequence[Query], cache_path: Path, embedder: TextEmbedder | None
) -> dict[str, Any]:
    """Embeddings of requests and descriptions, from the cache if it matches."""
    ids, texts = [t.tool_id for t in tools], [q.text for q in queries]
    key = {"model": cfg.embed_model, "pooling": cfg.pooling, "tool_ids": ids, "queries": texts}
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True)
        if all(cache.get(k) == v for k, v in key.items()):
            logger.info("using cached embeddings %s", cache_path)
            return dict(cache)
    embedder = embedder or Embedder(
        cfg.embed_model,
        pooling=cfg.pooling,
        batch_size=cfg.batch_size,
        max_length=cfg.max_length,
        device=resolve_device(cfg.device),
    )
    logger.info("embedding with %s", cfg.embed_model)
    owner = [k for k, t in enumerate(tools) for _ in t.descriptions]
    cache = {
        **key,
        "Q": embedder.embed(texts, label="requests"),
        "E": embedder.embed([d for t in tools for d in t.descriptions], label="tool descriptions"),
        "owner": owner,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    return cache


def mine_hard_negatives(
    config: MineConfig | None = None,
    /,
    *,
    embedder: TextEmbedder | None = None,
    **overrides: Any,  # noqa: ANN401 - any MineConfig field
) -> Path:
    """Find the most similar wrong tools per request.

        hard = mine_hard_negatives(tools="tools.json", requests=["train.jsonl", "val.jsonl", "test.jsonl"])
        train(tools="tools.json", train="train.jsonl", val="val.jsonl", hard_negatives=hard)

    Args:
        config: the settings to start from (default: MineConfig()).
        embedder: the embedding model (default: config.embed_model with its pooling).
        **overrides: settings that replace those of config (tools, requests, out, k, ...).

    Returns:
        The file written (config.out, default $TOOLICORN_HOME/hard_negatives.json; content: see the module docstring).
    """
    cfg = make_config(MineConfig, config or MineConfig(), overrides)
    cache_path = Path(cfg.cache).expanduser() if cfg.cache else toolicorn_home() / CACHE_FILE
    out_path = Path(cfg.out).expanduser() if cfg.out else toolicorn_home() / HARD_NEGATIVES_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tools_source, request_sources = _sources(cfg)
    tools = list(load_tools(tools_source, revision=cfg.revision))
    files = {str(s): load_requests(s, "train", revision=cfg.revision) for s in request_sources}
    check_requests(tools, files)
    index = {t.tool_id: k for k, t in enumerate(tools)}
    queries = [q for qs in files.values() for q in qs]
    logger.info("%d tools, %d requests", len(tools), len(queries))
    emb = _embeddings(cfg, tools, queries, cache_path, embedder)

    device = resolve_device(cfg.device)
    correct = [index[q.tool_id] if q.tool_id else _NO_CORRECT_TOOL for q in queries]
    found = topk_similar(emb["Q"], emb["E"], emb["owner"], correct, k=cfg.k, margin=cfg.margin, device=device)
    negatives = {q.text: [tools[j].tool_id for j in js] for q, js in zip(queries, found, strict=True)}
    result = {
        "data_fingerprint": fingerprint(tools_source, TOOLS_FILE, revision=cfg.revision),
        "model": cfg.embed_model,
        "pooling": cfg.pooling,
        "similarity": "max over descriptions",
        "k": cfg.k,
        "margin": cfg.margin,
        "negatives": negatives,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "saved %s: %d requests, %.1f hard negatives each on average",
        out_path,
        len(negatives),
        sum(map(len, found)) / max(1, len(found)),
    )
    return out_path


def _sources(cfg: MineConfig) -> tuple[str, list[str]]:
    """The tools and request files to mine (both required: there is no default dataset)."""
    missing = [
        name for name, given in (("tools", cfg.tools is not None), ("requests", bool(cfg.requests))) if not given
    ]
    if missing or cfg.tools is None:  # the second check only tells mypy that tools is set below
        msg = (
            f"mining needs your data, but {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. "
            "Toolicorn has no built-in dataset.\n"
            '  Python: mine_hard_negatives(tools="tools.json", requests=["train.jsonl", "validation.jsonl", '
            '"test.jsonl"])\n'
            "  CLI:    toolicorn mine --tools tools.json --requests train.jsonl validation.jsonl test.jsonl\n"
            "Give every request file you will train or validate with: requests without hard negatives only get "
            "random wrong tools."
        )
        raise ConfigError(msg)
    return cfg.tools, list(cfg.requests)
