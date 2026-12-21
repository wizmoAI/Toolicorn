"""Fine-tuning keeps the router's direct-answer tools, also on data that does not list them."""

import json
from pathlib import Path

import pytest
import torch

from tests.support import CHAT, data_parts, write_data, write_router
from toolicorn import Toolicorn, train
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import DataConfig, OptimConfig, SamplingConfig, TrainConfig
from toolicorn.data.dataset import with_direct_tools
from toolicorn.data.schema import parse_tools
from toolicorn.model.tools import Tool
from toolicorn.validation.router_data import load_router_data

WORDS = ["please", "do", "job", "number", "hello", "small", "talk", "casual", "does", "for", "you", "chat", "tool"]


def test_with_direct_tools_adds_the_missing_ones_and_skips_known_names() -> None:
    tools = parse_tools(data_parts(n_tools=3, n_queries=6, direct=("chat",))["tools"], where="t")
    out = with_direct_tools(tools, [CHAT, Tool.direct_answer("write_text", "writes texts")])
    assert [t.tool_id for t in out if t.is_direct] == ["chat", "write_text"]
    assert with_direct_tools(out, [CHAT]) == out


def test_validation_offers_the_routers_direct_tools_on_data_without_them(tmp_path: Path) -> None:
    files = write_data(tmp_path, data_parts(n_tools=10, n_queries=60, direct=()))
    router = write_router(tmp_path, files)  # stores the direct-answer tool "chat"
    assert load_router_data(str(router)).prep.direct == ("chat",)


@pytest.fixture(scope="module")
def tiny_encoder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny BERT built locally (no download)."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, *"abcdefghijklmnopqrstuvwxyz0123456789_:"]
    (folder / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(str(folder / "vocab.txt")).save_pretrained(folder)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
    )
    BertForSequenceClassification(config).save_pretrained(folder)
    return folder


def _cfg(data: dict[str, Path], out: Path, **kwargs: object) -> TrainConfig:
    return TrainConfig(
        data=DataConfig(tools=str(data["tools"]), train=str(data["train"]), val=str(data["val"])),
        epochs=1,
        batch_size=4,
        max_length=32,
        device="cpu",
        out=str(out),
        sampling=SamplingConfig(n_candidates=4),
        optim=OptimConfig(gradient_checkpointing=False),
        eval=EvalProtocol(n_candidates=4),
        **kwargs,  # type: ignore[arg-type]
    )


def test_fine_tuning_keeps_the_routers_direct_tools(tiny_encoder: Path, tmp_path: Path) -> None:
    tools = [{"tool_id": f"t{i}", "name": f"tool_{i}", "descriptions": [f"does job {i} for you"]} for i in range(8)]
    tools.append({"tool_id": "chat", "name": "chat", "descriptions": [CHAT.description], "category": "direct_answer"})
    queries = [{"query": f"please do job {i % 8} number {i}", "tool_id": f"t{i % 8}"} for i in range(32)]
    queries += [{"query": f"hello small talk {i}", "tool_id": "chat"} for i in range(8)]
    base = write_data(tmp_path / "base_data", {"tools": tools, "train": queries[::2], "val": queries[1::2], "test": []})
    train(_cfg(base, tmp_path / "base", base=str(tiny_encoder)))

    own = [{"tool_id": f"u{i}", "name": f"my_tool_{i}", "descriptions": [f"does job {i} for you"]} for i in range(6)]
    requests = [{"query": f"please do job {i % 6} number {i}", "tool_id": f"u{i % 6}"} for i in range(32)]
    # no direct-answer tools and no direct-answer requests
    mine = write_data(tmp_path / "mine", {"tools": own, "train": requests[::2], "val": requests[1::2], "test": []})
    train(_cfg(mine, tmp_path / "tuned", init_router=str(tmp_path / "base" / "router")))

    tuned = Toolicorn.from_pretrained(tmp_path / "tuned" / "router", device="cpu")
    assert [d.name for d in tuned.direct] == ["chat"]
    decision = tuned.decide("hello small talk", {"my_tool_0": "does job 0 for you"})
    assert decision.best is not None and {decision.best.name} <= {"chat", "my_tool_0"}


class _Words:
    """A fake embedding model: normalised word counts (no download)."""

    def embed(self, texts: list[str], *, label: str = "texts") -> torch.Tensor:  # noqa: ARG002 - protocol
        vocab = [*WORDS, *(str(i) for i in range(6))]
        weight = [1.0] * len(WORDS) + [5.0] * 6  # the job number tells the tools apart (no near-duplicates)
        rows = [
            torch.tensor([w * (v in t.lower().split()) for v, w in zip(vocab, weight, strict=True)]) + 0.01
            for t in texts
        ]
        return torch.nn.functional.normalize(torch.stack(rows), dim=-1)


def test_the_readme_flow_in_python(tiny_encoder: Path, tmp_path: Path) -> None:
    from toolicorn import build_dataset, mine_hard_negatives, recalibrate, report_text, validate  # noqa: PLC0415

    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps([{"name": f"tool_{i}", "description": f"does job {i} for you"} for i in range(6)]))
    requests = tmp_path / "requests.jsonl"
    rows = [{"query": f"please do job {i % 6} number {i}", "tool_id": f"tool_{i % 6}"} for i in range(60)]
    requests.write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = build_dataset(tools, requests, out=tmp_path / "data", val_share=0.2, test_share=0.2)
    hard = mine_hard_negatives(
        tools=files.tools, requests=[files.train, files.val, files.test], out=tmp_path / "hn.json",
        cache=tmp_path / "c.pt", embedder=_Words(),
    )  # fmt: skip
    router = train(
        tools=files.tools,
        train=files.train,
        val=files.val,
        hard_negatives=hard,
        base=str(tiny_encoder),
        epochs=1,
        batch_size=4,
        max_length=32,
        device="cpu",
        out=tmp_path / "run",
        sampling={"n_candidates": 4},
        optim={"gradient_checkpointing": False},
        eval={"n_candidates": 4},
    )
    assert router.path == tmp_path / "run" / "router"
    report = validate(router.path, test=files.test, device="cpu")
    assert report["sets"]["test"]["K=4"]["n"] == files.counts["test"] and "VALIDATION" in report_text(report)
    result = recalibrate(router.path, max_wrong_call=0.05, out=tmp_path / "strict", device="cpu")
    assert result.target == tmp_path / "strict" and "threshold" in result.summary()
