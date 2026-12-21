"""Reading JSON files: every failure is a clear Toolicorn error, with the original cause kept."""

import json
from pathlib import Path

import pytest

from toolicorn.errors import DatasetError, RouterFormatError, SourceNotFoundError
from toolicorn.jsonfile import read_json, read_json_object


def test_reads_json_and_objects(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"a": [1, 2]}), encoding="utf-8")
    assert read_json(path) == {"a": [1, 2]}
    assert read_json_object(str(path)) == {"a": [1, 2]}


def test_a_missing_file_is_also_a_file_not_found_error(tmp_path: Path) -> None:
    with pytest.raises(SourceNotFoundError, match="file not found") as caught:
        read_json(tmp_path / "missing.json")
    assert isinstance(caught.value, FileNotFoundError)  # callers may catch the standard exception
    assert isinstance(caught.value.__cause__, FileNotFoundError)


def test_a_folder_is_named_as_a_folder(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="is a folder, expected a JSON file"):
        read_json(tmp_path)


def test_invalid_json_and_the_error_class(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"broken\.json: not valid JSON"):
        read_json(broken)
    with pytest.raises(RouterFormatError, match="not valid JSON"):
        read_json(broken, error=RouterFormatError)
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(DatasetError, match="not UTF-8"):
        read_json(binary)


def test_an_object_is_required_where_asked(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(RouterFormatError, match="expected a JSON object, got list"):
        read_json_object(path, error=RouterFormatError)
