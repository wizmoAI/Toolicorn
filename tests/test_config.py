"""Settings are checked when they are made, and stored settings load with a warning for unknown keys."""

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from toolicorn.config import env
from toolicorn.config.base import apply_overrides, config_from_dict, make_config
from toolicorn.config.commands import RecalibrateConfig
from toolicorn.config.eval import EvalOverrides, EvalProtocol
from toolicorn.config.train import (
    DataConfig,
    SamplingConfig,
    TrainConfig,
    config_of_router,
    is_in_memory,
    stored_config,
    stored_source,
)
from toolicorn.config.validate import ValidateConfig
from toolicorn.errors import ConfigError


@pytest.mark.parametrize(
    "make",
    [
        lambda: SamplingConfig(p_missing=1.5),
        lambda: SamplingConfig(n_candidates=1),
        lambda: DataConfig(train="t.jsonl"),  # requests without their tools
        lambda: DataConfig(unseen_tool_share=1.0),
        lambda: TrainConfig(epochs=0),
        lambda: TrainConfig(batch_size=0),
        lambda: EvalProtocol(p_missing=-0.1),
        lambda: ValidateConfig(router="r", pairs_per_call=0),
        lambda: RecalibrateConfig(router="r"),  # neither out nor in_place
        lambda: RecalibrateConfig(router="r", out="x", in_place=True),
    ],
)
def test_invalid_settings_are_rejected(make: object) -> None:
    with pytest.raises(ConfigError):
        make()  # type: ignore[operator]


def test_eval_overrides_change_only_what_is_set() -> None:
    assert EvalOverrides(p_missing=0.3).apply(EvalProtocol()) == EvalProtocol(p_missing=0.3)


def test_training_settings_and_the_protocol_are_independent() -> None:
    cfg = TrainConfig()
    assert (cfg.eval.p_missing, cfg.sampling.p_missing) == (0.1, 0.2)


def test_stored_settings_round_trip_and_unknown_keys_are_warned(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = replace(TrainConfig(), data=DataConfig(tools="t.json", train="a.jsonl", max_queries_per_tool=50))
    stored = stored_config(cfg)
    stored["old_setting"] = 1
    stored["data"]["negative_pool"] = "all"
    (tmp_path / "training_info.json").write_text(json.dumps({"config": stored}))
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        assert config_of_router(tmp_path) == cfg
    assert "old_setting" in caplog.text and "negative_pool" in caplog.text
    assert config_of_router(tmp_path / "nothing") is None
    assert config_from_dict(EvalProtocol, {"n_candidates": 4}, where="x") == EvalProtocol(n_candidates=4)


def test_run_folders_are_unique_and_not_created(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TOOLICORN_HOME", str(tmp_path))
    a, b = env.run_dir(), env.run_dir()
    assert a != b and a.parent == tmp_path / "runs" and not a.exists()


def test_reports_of_hub_routers_go_to_the_home_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TOOLICORN_HOME", str(tmp_path))
    hub_cache = tmp_path / "hf" / "snapshot"
    assert env.report_dir("owner/name", hub_cache, is_local=False) == tmp_path / "reports" / "owner--name"
    assert env.report_dir("runs/1/router", hub_cache, is_local=True) == hub_cache


def test_records_in_memory_are_stored_by_their_hash() -> None:
    records = [{"query": "b", "tool_id": None}, {"query": "a", "tool_id": "t"}]
    stored = stored_config(TrainConfig(data=DataConfig(tools=[{"tool_id": "t", "descriptions": ["x"]}], train=records)))
    assert stored["data"]["train"] == stored_source(list(reversed(records)))  # independent of the order
    assert is_in_memory(stored["data"]["train"]) and is_in_memory(stored["data"]["tools"])


def test_groups_accept_a_dict_or_the_group() -> None:
    cfg = TrainConfig(data={"tools": "t.json", "train": "a.jsonl"}, sampling={"n_candidates": 4})
    assert cfg.data.tools == "t.json" and cfg.sampling.n_candidates == 4
    with pytest.raises(ConfigError, match="unknown settings nope"):
        TrainConfig(sampling={"nope": 1})
    with pytest.raises(ConfigError, match="must be a DataConfig"):
        TrainConfig(data=3)  # type: ignore[arg-type]


def test_overrides_change_only_the_named_fields() -> None:
    base = TrainConfig(data=DataConfig(tools="t.json", train="a.jsonl", unseen_tool_share=0.1))
    cfg = apply_overrides(base, {"data": {"train": "b.jsonl"}, "loss": {"bce_weight": 1.0}, "epochs": 1})
    assert (cfg.data.train, cfg.data.unseen_tool_share, cfg.loss.bce_weight, cfg.loss.pos_weight, cfg.epochs) == (
        "b.jsonl",
        0.1,
        1.0,
        None,
        1,
    )
    with pytest.raises(ConfigError, match="unknown settings"):
        apply_overrides(base, {"epoch": 1})
    with pytest.raises(ConfigError, match="ValidateConfig"):
        make_config(ValidateConfig, None, {})  # the router is required


def test_train_takes_the_data_inputs_as_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    from toolicorn.training import trainer  # noqa: PLC0415

    class StopError(Exception):
        pass

    seen = []

    def stop(cfg: object) -> None:  # records the config, then ends train() early
        seen.append(cfg)
        raise StopError

    monkeypatch.setattr(trainer, "_pin_dataset", stop)
    with pytest.raises(StopError):
        trainer.train(tools="t.json", train="a.jsonl", val="b.jsonl", data={"unseen_tool_share": 0.1}, epochs=1)
    data = seen[0].data
    assert (data.tools, data.train, data.val, data.unseen_tool_share, seen[0].epochs) == (
        "t.json",
        "a.jsonl",
        "b.jsonl",
        0.1,
        1,
    )
    with pytest.raises(ConfigError, match="not both"):
        trainer.train(tools="t.json", train="a.jsonl", data="other.json")


def test_settings_stored_by_an_older_version_still_load(caplog: pytest.LogCaptureFixture) -> None:
    from toolicorn.config.base import config_from_dict  # noqa: PLC0415

    cfg = config_from_dict(TrainConfig, {"sampling": {"n_candidates": 4, "p_context": 0.05}}, where="old run")
    assert cfg.sampling.n_candidates == 4 and "p_context" in caplog.text
