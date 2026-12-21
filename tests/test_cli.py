"""The command line: options generated from the settings, one-line errors, every command reachable."""

import json
from pathlib import Path

import pytest

from toolicorn.cli import COMMANDS, build_config, main, parser
from toolicorn.config.train import TrainConfig


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_every_command_has_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    assert exit_info.value.code == 0 and "usage: toolicorn" in capsys.readouterr().out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("toolicorn ")


def test_defaults_of_the_generated_options_are_the_settings_defaults() -> None:
    args = parser().parse_args(["train"])
    assert build_config(TrainConfig, args) == TrainConfig()
    argv = ["train", "--tools", "t.json", "--train", "a.jsonl", "--val", "b.jsonl", "--unseen-tool-share", "0.1"]
    args = parser().parse_args([*argv, "--no-gradient-checkpointing", "--eval-p-missing", "0.3"])
    cfg = build_config(TrainConfig, args)
    data = cfg.data
    assert (data.tools, data.train, data.val, data.unseen_tool_share) == ("t.json", "a.jsonl", "b.jsonl", 0.1)
    assert not cfg.optim.gradient_checkpointing and cfg.eval.p_missing == 0.3


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--overwrite", "yes-please"],  # a flag takes no value
        ["train", "--unseen-tool-share", "many"],
        ["validate", "--router", "r", "--examples", "x"],
        ["route", "router-only"],
    ],
)
def test_wrong_options_exit_with_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["train", "--epochs", "0"], "epochs must be at least 1"),
        (["validate", "--router", "/no/such/router"], "local folder not found"),
        (["calibrate", "--router", "r"], "out"),
    ],
)
def test_toolicorn_errors_are_one_line_and_exit_1(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err


def test_format_writes_toolicorn_tools(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "server.json"
    source.write_text(json.dumps({"tools": [{"name": "getWeather", "description": "Weather for a city."}]}))
    out = tmp_path / "tools.json"
    assert main(["format", str(source), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["tools"][0]["name"] == "get_weather"
    assert "get_weather: Weather for a city." in capsys.readouterr().err
    assert main(["format", str(source)]) == 0 and '"tool_id": "getWeather"' in capsys.readouterr().out


def test_invalid_json_is_a_one_line_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / "tools.json"
    broken.write_text("{not json")
    assert main(["format", str(broken)]) == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_optional_numbers_accept_none_and_devices_are_checked() -> None:
    args = parser().parse_args(["train", "--threshold-none-share", "none"])
    cfg = build_config(TrainConfig, args)
    assert cfg.calibration.none_share is None
    assert main(["train", "--device", "gpu"]) == 1


def test_dataset_builds_a_fine_tuning_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps({"tools": [{"name": "getWeather", "description": "Weather for a city."}]}))
    requests = tmp_path / "requests.jsonl"
    lines = [json.dumps({"query": f"weather in town {i}", "tool_id": "getWeather"}) for i in range(40)]
    lines.append(json.dumps({"query": "hello", "tool_id": None, "split": "test"}))
    requests.write_text("\n".join(lines))
    out = tmp_path / "data"
    assert main(["dataset", "--tools", str(tools), "--requests", str(requests), "--out", str(out)]) == 0
    files = {f.name: f.read_text().splitlines() for f in out.iterdir()}
    assert set(files) == {"tools.json", "train.jsonl", "validation.jsonl", "test.jsonl"}
    assert sum(len(files[f]) for f in ("train.jsonl", "validation.jsonl", "test.jsonl")) == 41
    assert '"hello"' in "".join(files["test.jsonl"]) and "toolicorn mine" in capsys.readouterr().out
    requests.write_text('{"query": "x", "tool_id": "nope"}\n{broken')
    assert main(["dataset", "--tools", str(tools), "--requests", str(requests), "--out", str(out)]) == 1


PYTHON_EQUIVALENT = {
    "train": "train",
    "mine": "mine_hard_negatives",
    "validate": "validate",
    "calibrate": "recalibrate",
    "push": "publish",
    "route": "Toolicorn",
    "format": "convert_tool_files",
    "dataset": "build_dataset",
}


def test_every_command_has_a_public_python_function() -> None:
    import toolicorn  # noqa: PLC0415
    from toolicorn.cli import COMMANDS  # noqa: PLC0415

    assert set(COMMANDS) == set(PYTHON_EQUIVALENT)
    for name in PYTHON_EQUIVALENT.values():
        assert name in toolicorn.__all__ and callable(getattr(toolicorn, name))


def test_format_and_dataset_write_the_same_files_as_python(tmp_path: Path) -> None:
    import toolicorn  # noqa: PLC0415

    mcp = tmp_path / "mcp.json"
    mcp.write_text(json.dumps({"tools": [{"name": "getWeather", "description": "Weather for a city."}]}))
    assert main(["format", str(mcp), "--out", str(tmp_path / "cli.json")]) == 0
    tools, _ = toolicorn.convert_tool_files([mcp])
    toolicorn.save_tools(tools, tmp_path / "py.json")
    assert (tmp_path / "cli.json").read_text() == (tmp_path / "py.json").read_text()

    requests = tmp_path / "r.jsonl"
    requests.write_text(
        "".join(json.dumps({"query": f"weather {i}", "tool_id": "getWeather"}) + "\n" for i in range(40))
    )
    assert main(["dataset", "--tools", str(mcp), "--requests", str(requests), "--out", str(tmp_path / "a")]) == 0
    files = toolicorn.build_dataset(mcp, requests, out=tmp_path / "b")
    for name in ("tools.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    assert files.train == tmp_path / "b" / "train.jsonl"


def test_calibrate_prints_what_python_returns(
    router_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support import SavingWordScorer  # noqa: PLC0415
    from toolicorn.model.router import Toolicorn  # noqa: PLC0415
    from toolicorn.training.recalibrate import recalibrate  # noqa: PLC0415

    monkeypatch.setattr(Toolicorn, "from_pretrained", classmethod(lambda _cls, _path, **_kw: SavingWordScorer()))
    assert main(["calibrate", "--router", str(router_dir), "--out", str(tmp_path / "cli")]) == 0
    printed = capsys.readouterr().out.strip()
    result = recalibrate(str(router_dir), out=str(tmp_path / "cli"))
    assert printed == result.summary()


def test_validate_prints_the_report_text(
    router_dir: Path, data_files: dict[str, Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support import WordScorer  # noqa: PLC0415
    from toolicorn import report_text, validate  # noqa: PLC0415
    from toolicorn.model.router import Toolicorn  # noqa: PLC0415

    monkeypatch.setattr(Toolicorn, "from_pretrained", classmethod(lambda _cls, _path, **_kw: WordScorer()))
    assert main(["validate", "--router", str(router_dir), "--test", str(data_files["test"])]) == 0
    assert capsys.readouterr().out.strip() == report_text(validate(str(router_dir), test=str(data_files["test"])))
