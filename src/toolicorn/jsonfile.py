"""Reading JSON files with clear errors instead of a traceback."""

import json
from pathlib import Path
from typing import Any

from toolicorn.errors import DatasetError, SourceNotFoundError, ToolicornError


def read_json(path: str | Path, *, error: type[ToolicornError] = DatasetError) -> object:
    """The content of a JSON file.

    Raises:
        SourceNotFoundError: the file does not exist.
        error: the path is a folder, or the file is not valid JSON (DatasetError by default; RouterFormatError for
            router files).
    """
    file = Path(path).expanduser()
    if file.is_dir():  # checked first: on Windows, reading a folder raises PermissionError, not IsADirectoryError
        msg = f"{file} is a folder, expected a JSON file"
        raise error(msg)
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        msg = f"file not found: {file}"
        raise SourceNotFoundError(msg) from e
    except UnicodeDecodeError as e:
        msg = f"{file}: not valid JSON (not UTF-8 text: {e})"
        raise error(msg) from e
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        msg = f"{file}: not valid JSON ({e})"
        raise error(msg) from e


def read_json_object(path: str | Path, *, error: type[ToolicornError] = DatasetError) -> dict[str, Any]:
    """The content of a JSON file that must be an object."""
    content = read_json(path, error=error)
    if not isinstance(content, dict):
        msg = f"{path}: expected a JSON object, got {type(content).__name__}"
        raise error(msg)
    return content
