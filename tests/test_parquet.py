"""Parquet data files: requests and tools, as Hugging Face datasets store them."""

import builtins
from pathlib import Path
from typing import Any

import pytest

from toolicorn.data.dataset import load_requests, load_tools, read_parquet, read_records
from toolicorn.errors import DatasetError

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_requests_from_parquet_with_missing_fields(tmp_path: Path) -> None:
    path = write_parquet(
        tmp_path / "train.parquet",
        [
            {"query": "will it rain", "tool_id": "get_weather", "also_fits": None},
            {"query": "hi there", "tool_id": None, "also_fits": None},
            {"query": "forecast please", "tool_id": "get_weather", "also_fits": ["get_rain"]},
        ],
    )
    queries = load_requests(str(path), "train")
    assert [q.tool_ids for q in queries] == [("get_weather",), (), ("get_weather",)]
    assert [q.also_fits for q in queries] == [frozenset(), frozenset(), frozenset({"get_rain"})]
    assert read_records(path)[1] == {"query": "hi there", "tool_id": None, "also_fits": None}  # top level: kept


def test_tools_from_parquet_with_a_struct_column(tmp_path: Path) -> None:
    path = write_parquet(
        tmp_path / "tools.parquet",
        [
            {
                "tool_id": "get_weather",
                "name": "get_weather",
                "descriptions": ["Weather forecast."],
                "parameters": {"city": "string", "days": None},
            },
            {"tool_id": "send_email", "name": None, "descriptions": ["Send an email."], "parameters": None},
        ],
    )
    weather, email = load_tools(str(path))
    assert weather.parameters == {"city": "string"}  # the struct's missing key is not read as None
    assert email.name == "send_email"
    assert email.parameters is None


def test_an_invalid_parquet_file_is_a_dataset_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    bad.write_text("not parquet")
    with pytest.raises(DatasetError, match=r"bad\.parquet: not a valid Parquet file"):
        read_parquet(bad)


def test_without_pyarrow_the_error_says_what_to_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_pyarrow(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pyarrow)
    with pytest.raises(ImportError, match=r"toolicorn\[parquet\]"):
        read_parquet(tmp_path / "x.parquet")
