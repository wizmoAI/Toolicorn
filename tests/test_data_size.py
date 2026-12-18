"""Too little data: clear errors where training cannot work, warnings where it works badly."""

import logging
from pathlib import Path

import pytest

from tests.support import data_parts, prepared
from toolicorn import build_dataset
from toolicorn.config.train import TrainConfig
from toolicorn.errors import DatasetError
from toolicorn.training.trainer import _check_data_size


def test_one_tool_is_too_few_to_train() -> None:
    with pytest.raises(DatasetError, match="at least 2 are needed"):
        _check_data_size(prepared(n_tools=1, n_queries=30), TrainConfig())


def test_few_tools_and_few_requests_only_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        _check_data_size(prepared(n_tools=3, n_queries=30), TrainConfig())
    assert "fewer than n_candidates" in caplog.text and "fewer than 10 training requests" in caplog.text


def test_enough_data_gives_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        _check_data_size(prepared(n_tools=10, n_queries=200), TrainConfig())
    assert not caplog.text


def test_build_dataset_refuses_an_empty_test_set(tmp_path: Path) -> None:
    parts = data_parts(n_tools=3, n_queries=6)
    requests = [{**r, "split": "train"} for r in parts["train"]]  # every request fixed to train: no test requests
    with pytest.raises(DatasetError, match="test set is empty"):
        build_dataset(parts["tools"], requests, out=tmp_path, val_share=0, test_share=0.1)
    assert build_dataset(parts["tools"], requests, out=tmp_path, val_share=0, test_share=0).counts["test"] == 0
