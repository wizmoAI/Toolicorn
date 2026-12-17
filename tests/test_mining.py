"""Hard-negative mining with a stand-in embedding model (no download)."""

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from tests.support import write_data
from toolicorn.config.mine import MineConfig
from toolicorn.data.dataset import load_hard_negatives
from toolicorn.data.mining import (
    mine_hard_negatives,
    owner_index,
    topk_similar,
)

VOCAB = ["weather", "forecast", "email", "mail", "music", "song", "calendar", "please", "send", "play"]


class BagOfWords:
    """Normalised word counts over a small vocabulary; counts how many texts it embedded."""

    def __init__(self) -> None:
        self.n_texts = 0

    def embed(self, texts: Sequence[str], *, label: str = "texts") -> torch.Tensor:  # noqa: ARG002 - protocol
        self.n_texts += len(texts)
        rows = [torch.tensor([float(w in t.lower()) for w in VOCAB]) + 0.01 for t in texts]
        return torch.nn.functional.normalize(torch.stack(rows), dim=-1)


def _data(tmp_path: Path) -> dict[str, Path]:
    tools = [
        {"tool_id": "weather", "name": "weather", "descriptions": ["weather forecast"]},
        {"tool_id": "forecast", "name": "forecast", "descriptions": ["the weather forecast for a city"]},
        {"tool_id": "email", "name": "email", "descriptions": ["send an email", "send mail"]},
        {"tool_id": "music", "name": "music", "descriptions": ["play a song"]},
    ]
    train = [
        {"query": "please weather forecast", "tool_id": "weather"},
        {"query": "please send email", "tool_id": "email"},
    ]
    val = [{"query": "play music song", "tool_id": None}]
    return write_data(tmp_path, {"tools": tools, "train": train, "val": val, "test": []})


def test_mining_finds_similar_wrong_tools_and_caches(tmp_path: Path) -> None:
    files = _data(tmp_path)
    cfg = MineConfig(
        tools=str(files["tools"]),
        requests=[str(files["train"]), str(files["val"])],
        cache=str(tmp_path / "cache.pt"),
        out=str(tmp_path / "hn.json"),
    )
    embedder = BagOfWords()
    path = mine_hard_negatives(cfg, embedder=embedder)
    assert path == tmp_path / "hn.json"
    result = json.loads(path.read_text())
    assert "weather" not in result["negatives"]["please weather forecast"]  # never the correct tool
    assert result["negatives"]["play music song"][0] == "music"  # a no-tool request: the most similar tool
    hard = load_hard_negatives(str(tmp_path / "hn.json"))
    assert hard.negatives["please send email"] and json.loads((tmp_path / "hn.json").read_text())["pooling"] == "cls"
    n_first = embedder.n_texts
    mine_hard_negatives(cfg, embedder=embedder, k=1)
    assert embedder.n_texts == n_first  # the cache is used


def test_positive_aware_filter_drops_tools_as_similar_as_the_correct_one() -> None:
    queries = torch.eye(3)
    descriptions = torch.tensor([[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.0, 1.0, 0.0]])
    found = topk_similar(queries, descriptions, [0, 1, 2], [0, -1, -1], k=2, margin=0.95, device="cpu")
    assert found[0] == [2]  # tool 1 is almost as similar as the correct tool 0: a likely alternative, dropped
    assert found[1] == [2, 1]


def test_owner_index_pads_with_minus_one() -> None:
    assert owner_index([0, 0, 1], 2).tolist() == [[0, 1], [2, -1]]


def test_mining_needs_tools_and_requests() -> None:
    import pytest  # noqa: PLC0415

    from toolicorn.errors import ConfigError  # noqa: PLC0415

    with pytest.raises(ConfigError, match="tools and requests are missing"):
        mine_hard_negatives()
    with pytest.raises(ConfigError, match="requests is missing"):
        mine_hard_negatives(tools="tools.json")
    with pytest.raises(ConfigError, match="without tools"):
        mine_hard_negatives(requests=["train.jsonl"])
