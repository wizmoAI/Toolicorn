"""End to end with a tiny real encoder: train -> save -> load -> decide / route -> recalibrate -> CLI."""

import json
from pathlib import Path

import pytest

from tests.support import write_data
from toolicorn import Decision, Route, Toolicorn, TrainConfig, train
from toolicorn.cli import main
from toolicorn.config.commands import RecalibrateConfig
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import DataConfig, OptimConfig, SamplingConfig
from toolicorn.training.recalibrate import recalibrate

TINY = "hf-internal-testing/tiny-random-bert"
pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("run")
    tools = [{"tool_id": f"t{i}", "name": f"tool_{i}", "descriptions": [f"does job{i} for you"]} for i in range(8)]
    queries = [{"query": f"please do job{i % 8} number {i}", "tool_id": f"t{i % 8}"} for i in range(24)]
    queries += [{"query": f"something unrelated {i}", "tool_id": None} for i in range(4)]
    write_data(folder, {"tools": tools, "train": queries[:20], "val": [], "test": queries[20:]})
    return folder


@pytest.fixture(scope="module")
def trained(folder: Path) -> Path:
    cfg = TrainConfig(
        data=DataConfig(tools=str(folder / "tools.json"), train=str(folder / "train.jsonl")),  # no val: held out
        base=TINY,
        epochs=1,
        batch_size=4,
        max_length=48,  # not a multiple of 64: padding follows gcd(64, max_length)
        out=str(folder / "out"),
        sampling=SamplingConfig(n_candidates=4),
        optim=OptimConfig(gradient_checkpointing=False),
        eval=EvalProtocol(n_candidates=4),
    )
    router = train(cfg)
    assert router.path == folder / "out" / "router"
    return router.path


def test_load_decide_and_route(trained: Path) -> None:
    router = Toolicorn.from_pretrained(trained, device="cpu")
    tools = {"tool_0": "does job0 for you", "tool_1": "does job1 for you", "tool_2": "does job2 for you"}
    decision = router.decide("please do job1", tools)
    assert isinstance(decision, Decision) and 0.0 <= decision.confidence <= 1.0
    assert decision.tool is None or isinstance(decision.tool, Route)
    ranked = router.route("please do job1", tools, top_k=2)
    assert len(ranked) == 2 and ranked[0].probability >= ranked[1].probability
    info = json.loads((trained / "training_info.json").read_text())
    assert info["config"]["data"]["tools"] and info["val_held_out"] and info["n_val"] == 2 and len(info["epochs"]) == 1


def test_recalibrate_with_a_fixed_threshold(trained: Path, tmp_path: Path) -> None:
    result = recalibrate(RecalibrateConfig(router=str(trained), threshold=0.6, out=str(tmp_path / "copy")))
    assert result.model.threshold == 0.6
    assert Toolicorn.from_pretrained(tmp_path / "copy", device="cpu").threshold == 0.6


def test_command_line_validate_and_route(
    trained: Path, folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    test = str(folder / "test.jsonl")
    assert main(["validate", "--router", str(trained), "--test", test, "--out", str(tmp_path / "report.json")]) == 0
    assert "VALIDATION" in capsys.readouterr().out and (tmp_path / "report.json").exists()
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps({"tool_0": "does job0 for you", "tool_1": "does job1 for you"}))
    assert main(["route", str(trained), "please do job0", "--tools", str(tools), "--top-k", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("decision: ") and len(out.strip().splitlines()) == 2
