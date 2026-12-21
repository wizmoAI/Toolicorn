"""Tools and requests are checked on load: clear errors instead of a KeyError deep inside."""

import json
import math
from pathlib import Path

import pytest

from tests.support import data_parts, write_data
from toolicorn.data.dataset import load_hard_negatives, load_requests, load_tools, read_records
from toolicorn.data.schema import HardNegatives, parse_requests, parse_tools
from toolicorn.errors import DatasetError


def test_requests_round_trip() -> None:
    parts = data_parts(n_tools=3, n_queries=6, n_no_tool=2)
    queries = parse_requests(parts["train"], where="train")
    assert parse_requests([q.to_dict() for q in queries], where="again") == queries


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"query": "q"}, "'tool_id' is missing"),
        ({"query": "q", "tool_id": 3}, "must be a string or null"),
        ({"tool_id": None}, "'query' must be a non-empty string"),
        ("just text", "expected a JSON object"),
    ],
)
def test_malformed_requests_are_rejected_with_the_place(raw: object, message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        parse_requests([raw], where="r.jsonl")


def test_requests_must_be_a_list() -> None:
    with pytest.raises(DatasetError, match="expected a list of requests"):
        parse_requests({"queries": []}, where="r.json")


def test_nan_from_pandas_is_read_as_missing() -> None:
    (q,) = parse_requests([{"query": "hi", "tool_id": math.nan, "source": math.nan}], where="df")
    assert q.needs_no_tool and q.source is None


def test_duplicate_request_texts_are_rejected() -> None:
    # hard negatives are keyed by request text: two requests with one text would share them
    with pytest.raises(DatasetError, match="request text"):
        parse_requests([{"query": "same", "tool_id": "a"}, {"query": "same", "tool_id": "b"}], where="r")


def test_duplicate_tool_ids_are_rejected() -> None:
    with pytest.raises(DatasetError, match="tool_id"):
        parse_tools([{"tool_id": "a", "descriptions": ["x"]}] * 2, where="t")


def test_unknown_keys_are_ignored() -> None:
    assert parse_requests([{"query": "q", "tool_id": None, "rewritten_from": "x"}], where="r")[0].text == "q"


def test_tools_in_any_format_toolicorn_format_accepts() -> None:
    tools = parse_tools({"tools": [{"name": "get_weather", "description": "Weather."}]}, where="mcp")
    assert tools[0].tool_id == "get_weather" and tools[0].descriptions == ("Weather.",)


def test_files_are_read_and_named_in_errors(tmp_path: Path) -> None:
    files = write_data(tmp_path)
    assert len(load_tools(str(files["tools"]))) == 31
    assert len(load_requests(str(files["train"]), "train")) == len(data_parts()["train"])
    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps(data_parts()["val"]))
    assert len(load_requests(str(as_list), "val")) == len(data_parts()["val"])
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"query": "a", "tool_id": null}\n{not json\n')
    with pytest.raises(DatasetError, match=r"bad\.jsonl: line 2 is not valid JSON"):
        read_records(bad)


def test_hard_negatives(tmp_path: Path) -> None:
    path = tmp_path / "hn.json"
    path.write_text(json.dumps({"negatives": {"q": ["a"]}, "duplicates": {"a": [["b", 0.9]]}}))  # older file
    hard = load_hard_negatives(str(path))
    assert hard.negatives == {"q": ("a",)}
    with pytest.raises(DatasetError):
        HardNegatives.from_dict({"negatives": []}, where="x")


def test_a_tool_without_descriptions_is_an_error_with_a_hint() -> None:
    with pytest.raises(DatasetError, match="did you mean"):
        parse_tools([{"tool_id": "a", "description": "x"}], where="t")


def test_a_tool_without_a_name_is_read_with_its_id() -> None:
    (tool,) = parse_tools([{"tool_id": "getWeather", "descriptions": ["x"]}], where="t")
    assert tool.name == "get_weather"
