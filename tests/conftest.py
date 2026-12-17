"""Shared fixtures; builders and fakes are in support.py."""

from pathlib import Path

import pytest

from tests.support import WordScorer, write_data, write_router


@pytest.fixture
def data_files(tmp_path: Path) -> dict[str, Path]:
    """The default test data as files: tools.json, train.jsonl, val.jsonl, test.jsonl."""
    return write_data(tmp_path / "data")


@pytest.fixture
def router_dir(tmp_path: Path, data_files: dict[str, Path]) -> Path:
    """A router folder (no weights) trained on data_files."""
    return write_router(tmp_path, data_files)


@pytest.fixture
def scorer() -> WordScorer:
    """A word-overlap scorer with the direct-answer tool "chat"."""
    return WordScorer()


@pytest.fixture(autouse=True)
def _fresh_conversion_warnings() -> None:
    """Conversion warnings are logged once per process; every test starts without any."""
    from toolicorn.model import formats  # noqa: PLC0415

    formats._WARNED.clear()
