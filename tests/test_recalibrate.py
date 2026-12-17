"""Recalibration on the router's own validation requests or on yours; never overwrites by accident."""

import json
from pathlib import Path

import pytest

from tests.support import SavingWordScorer, write_data
from toolicorn.config.commands import RecalibrateConfig
from toolicorn.errors import ConfigError
from toolicorn.training.recalibrate import recalibrate


def _own_requests(tmp_path: Path) -> dict[str, Path]:
    tools = [{"tool_id": f"myTool{i}", "name": f"my_tool{i}", "descriptions": [f"handles job{i}"]} for i in range(12)]
    val = [{"query": f"please job{i} now {k}", "tool_id": f"myTool{i}"} for i in range(12) for k in range(3)]
    return write_data(tmp_path / "mine", {"tools": tools, "train": [], "val": val, "test": []})


def test_recalibrate_on_your_own_requests_writes_a_copy(tmp_path: Path, router_dir: Path) -> None:
    files = _own_requests(tmp_path)
    config = RecalibrateConfig(
        router=str(router_dir),
        tools=str(files["tools"]),
        val=str(files["val"]),
        n_candidates=6,
        p_missing=0.3,
        max_wrong_call=0.05,
        out=str(tmp_path / "copy"),
    )
    result = recalibrate(config, model=SavingWordScorer())  # type: ignore[arg-type]
    info = json.loads((tmp_path / "copy" / "training_info.json").read_text())
    assert result.target == tmp_path / "copy" and result.n_rows == info["calibration"]["rows"] == 36
    assert info["calibration"]["protocol"]["n_candidates"] == 6 and "at most 5.0%" in result.rule.describe()
    stored = json.loads((tmp_path / "copy" / "toolicorn_config.json").read_text())["calibration"]
    assert stored["threshold"] == result.model.threshold and result.model.threshold in result.thresholds


def test_recalibrate_on_the_routers_own_validation_requests_in_place(router_dir: Path) -> None:
    result = recalibrate(RecalibrateConfig(router=str(router_dir), in_place=True), model=SavingWordScorer())  # type: ignore[arg-type]
    assert result.target == router_dir and result.source == "the router's validation requests"
    assert "before:" in result.summary() and "<- chosen" in result.summary()
    assert json.loads((router_dir / "training_info.json").read_text())["recalibrated"] is True


def test_overwriting_needs_an_explicit_in_place() -> None:
    with pytest.raises(ConfigError, match="in_place"):
        RecalibrateConfig(router="r")


def test_recalibrate_without_direct_answers_stores_the_switch(router_dir: Path) -> None:
    model = SavingWordScorer()
    result = recalibrate(str(router_dir), in_place=True, use_direct=False, model=model)  # type: ignore[arg-type]
    assert result.model.use_direct is False
    assert json.loads((router_dir / "toolicorn_config.json").read_text())["use_direct"] is False


def test_a_router_trained_in_memory_needs_val(tmp_path: Path, router_dir: Path) -> None:
    info_path = router_dir / "training_info.json"
    info = json.loads(info_path.read_text())
    info["config"]["data"].update({"train": "in-memory:abc", "val": "in-memory:def"})
    info_path.write_text(json.dumps(info))
    with pytest.raises(ConfigError, match="in memory"):
        recalibrate(str(router_dir), in_place=True, model=SavingWordScorer())  # type: ignore[arg-type]
    files = _own_requests(tmp_path)
    val = [json.loads(line) for line in files["val"].read_text().splitlines()]
    result = recalibrate(  # type: ignore[arg-type]
        str(router_dir), tools=str(files["tools"]), val=val, out=str(tmp_path / "c"), model=SavingWordScorer()
    )
    assert result.n_rows == 36 and result.source.startswith("in-memory:")
