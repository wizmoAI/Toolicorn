"""Tool definitions in agent formats -> Toolicorn tools, and the same text at inference."""

import json
import logging
from pathlib import Path

import pytest

from toolicorn.errors import DatasetError
from toolicorn.model.formats import convert, convert_tool_files, display_name, encoder_inputs

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
    "required": ["city"],
}
MCP = {
    "name": "getForecast",
    "title": "Weather forecast",
    "description": "Weather forecast\n  for a city.",
    "inputSchema": SCHEMA,
}


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("getForecast", "get_forecast"),
        ("get_weather", "get_weather"),
        ("github.list-repos", "github_list_repos"),
        ("sendHTTPRequest", "send_http_request"),
        ("Search", "search"),
    ],
)
def test_display_name_is_snake_case(name: str, shown: str) -> None:
    assert display_name(name) == shown


@pytest.mark.parametrize(
    "obj",
    [
        {"tools": [MCP]},
        {"jsonrpc": "2.0", "id": 1, "result": {"tools": [MCP]}},
        [
            {
                "type": "function",
                "function": {"name": "getForecast", "description": MCP["description"], "parameters": SCHEMA},
            }
        ],
        [{"type": "function", "name": "getForecast", "description": MCP["description"], "parameters": SCHEMA}],
        [{"name": "getForecast", "description": MCP["description"], "input_schema": SCHEMA}],
        {"title": "getForecast", "description": MCP["description"], **SCHEMA},
    ],
)
def test_every_format_gives_the_same_tool(obj: object) -> None:
    tools, notes = convert(obj)
    assert [t.to_dict() for t in tools] == [
        {"tool_id": "getForecast", "name": "get_forecast", "descriptions": ["Weather forecast for a city."]}
    ]
    assert not notes


def test_parameters_only_on_request_and_long_descriptions_warned_or_cut() -> None:
    tools, _ = convert([MCP], with_params=True)
    assert tools[0].description == "Weather forecast for a city. Parameters: city (City name), days."
    long = {"name": "x", "description": "First sentence here. " + "word " * 200}
    assert "203 words" in convert([long])[1][0]
    assert convert([long], max_words=4)[0][0].description == "First sentence here."
    assert convert([long], max_words=10)[0][0].description == "First sentence here. " + "word " * 7 + "..."


def test_toolicorn_tools_pass_through_and_simple_forms() -> None:
    mine = {"tool_id": "t1", "name": "get_weather", "descriptions": ["a", "b"], "category": "x"}
    assert [t.to_dict() for t in convert({"tools": [mine]})[0]] == [mine]
    assert convert({"get_weather": "weather"})[0][0].descriptions == ("weather",)
    with pytest.raises(DatasetError, match="occur twice"):
        convert([{"name": "a", "description": "x"}, {"name": "a", "description": "y"}])


def test_files_of_two_servers_get_a_prefix_only_where_names_collide(tmp_path: Path) -> None:
    github = {"tools": [{"name": "search", "description": "code"}, {"name": "createIssue", "description": "issue"}]}
    (tmp_path / "github.json").write_text(json.dumps(github))
    (tmp_path / "slack.json").write_text(json.dumps({"tools": [{"name": "search", "description": "messages"}]}))
    files = [tmp_path / "github.json", tmp_path / "slack.json"]
    tools, _ = convert_tool_files(files)
    assert [(t.tool_id, t.name) for t in tools] == [
        ("github.search", "github_search"),
        ("createIssue", "create_issue"),
        ("slack.search", "slack_search"),
    ]
    assert all("." in t.tool_id for t in convert_tool_files(files, prefix_mode="always")[0])
    with pytest.raises(DatasetError, match="prefix_mode"):
        convert_tool_files(files, prefix_mode="never")


def test_inference_reads_what_the_converter_writes() -> None:
    assert [(e.tool_id, e.description) for e in encoder_inputs({"tools": [MCP]})] == [
        ("getForecast", "Weather forecast for a city.")
    ]
    assert encoder_inputs({"tools": [MCP]})[0].text == "get_forecast: Weather forecast for a city."
    assert encoder_inputs(["plain description"])[0].text == "plain description"


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        ({"web": "Search the web"}, [("web", "Search the web")]),
        (["Search the web"], [("Search the web", "Search the web")]),
        ([{"name": "email", "description": "Send an email", "input_schema": {}}], [("email", "Send an email")]),
    ],
)
def test_simple_tool_forms(tools: object, expected: list[tuple[str, str]]) -> None:
    assert [(e.tool_id, e.description) for e in encoder_inputs(tools)] == expected


def test_missing_description_falls_back_to_the_name_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        assert [(e.tool_id, e.description) for e in encoder_inputs([{"name": "get_weather"}])] == [
            ("get_weather", "get weather")
        ]
    assert "no description" in caplog.text
    with pytest.raises(DatasetError):
        encoder_inputs([{"description": "no name"}, 5])


def test_conversion_warnings_are_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    tools = [{"name": "warned_once_tool"}]
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        encoder_inputs(tools)
        encoder_inputs(tools)
    assert caplog.text.count("warned_once_tool: no description") == 1
