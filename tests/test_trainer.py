"""The training loop: one history entry per epoch, the best epoch kept in memory, NaN handled."""

import math
from pathlib import Path

import pytest
import torch

from tests.support import TableScorer
from toolicorn.config.train import SamplingConfig, TrainConfig
from toolicorn.data.candidates import Item
from toolicorn.data.prepare import Prepared
from toolicorn.data.sampling import Row
from toolicorn.errors import ConfigError, TrainingError
from toolicorn.training.trainer import fit

DESCRIPTIONS = {f"t{i}": (f"tool {i}",) for i in range(6)}
PREP = Prepared(DESCRIPTIONS, {}, (), (), (), train_pool=tuple(DESCRIPTIONS), eval_pool=tuple(DESCRIPTIONS))
ITEMS = [Item(f"q{i}", (f"t{i % 3}",), (), frozenset()) for i in range(12)]
VAL = [
    Row("v0", ("tool 0", "tool 3", "tool 4"), (0,), ("t0", "t3", "t4")),
    Row("v1", ("tool 3", "tool 4", "tool 5"), (), ("t3", "t4", "t5")),
]


def _cfg(tmp_path: Path, epochs: int = 3) -> TrainConfig:
    sampling = SamplingConfig(n_candidates=3, p_missing=0.1)
    return TrainConfig(epochs=epochs, batch_size=4, lr=0.5, out=str(tmp_path), sampling=sampling)


def test_fit_records_every_epoch_and_keeps_the_best_in_memory(tmp_path: Path) -> None:
    model = TableScorer([d[0] for d in DESCRIPTIONS.values()])
    result = fit(model, ITEMS, VAL, PREP, _cfg(tmp_path))  # type: ignore[arg-type]
    history = result.history
    assert [h["epoch"] for h in history] == [0, 1, 2] and sum(h["kept"] for h in history) == 1
    kept = next(h for h in history if h["kept"])
    assert kept["val"]["nll"] == min(h["val"]["nll"] for h in history)
    assert all(h["train_loss"] > 0 for h in history)
    assert not list(tmp_path.iterdir())  # no checkpoint file


def test_fit_raises_when_every_epoch_is_nan(tmp_path: Path) -> None:
    class NanScorer(TableScorer):
        def logits(self, queries, candidates):  # noqa: ANN001, ANN202 - test override
            return super().logits(queries, candidates) * math.nan

    model = NanScorer([d[0] for d in DESCRIPTIONS.values()])
    with pytest.raises(TrainingError, match="NaN in every epoch"):
        fit(model, ITEMS, VAL, PREP, _cfg(tmp_path, epochs=1))  # type: ignore[arg-type]


def test_fit_needs_requests_and_validation_rows(tmp_path: Path) -> None:
    model = TableScorer(["tool 0"])
    with pytest.raises(ConfigError):
        fit(model, [], VAL, PREP, _cfg(tmp_path))  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        fit(model, ITEMS, [], PREP, _cfg(tmp_path))  # type: ignore[arg-type]


def test_zero_epochs_are_rejected_when_configured() -> None:
    with pytest.raises(ConfigError, match="epochs"):
        TrainConfig(epochs=0)


def test_table_scorer_is_a_scorer() -> None:
    assert torch.equal(TableScorer(["a"]).logits(["q"], [["a"]]), torch.zeros(1, 1))


def test_an_existing_router_is_not_overwritten_by_accident(tmp_path: Path) -> None:
    from toolicorn.training.trainer import _output_folder  # noqa: PLC0415 - a private helper

    (tmp_path / "router").mkdir()
    with pytest.raises(ConfigError, match="exists"):
        _output_folder(TrainConfig(out=str(tmp_path)))
    assert _output_folder(TrainConfig(out=str(tmp_path), overwrite=True)) == tmp_path


def test_training_info_records_the_environment_and_local_data_is_not_pinned(tmp_path: Path) -> None:
    from datetime import datetime, timezone  # noqa: PLC0415

    from toolicorn.training.trainer import _environment, _pin_dataset  # noqa: PLC0415 - private helpers

    env = _environment("cpu", datetime.now(timezone.utc))
    assert env["device"] == "cpu" and env["versions"]["torch"] and env["started"] and env["minutes"] >= 0
    local = TrainConfig(data={"tools": str(tmp_path / "tools.json"), "train": str(tmp_path / "train.jsonl")})
    assert _pin_dataset(local) == local


def test_resume_from_a_checkpoint_gives_the_same_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from toolicorn.training import trainer  # noqa: PLC0415

    texts = [d[0] for d in DESCRIPTIONS.values()]
    straight = fit(TableScorer(texts), ITEMS, VAL, PREP, _cfg(tmp_path, epochs=2))  # type: ignore[arg-type]
    checkpoint = tmp_path / "checkpoint.pt"
    real_epoch = trainer._train_epoch

    def crash_in_epoch_1(*args: object) -> float:
        if args[-1] == 1:
            raise KeyboardInterrupt
        return real_epoch(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(trainer, "_train_epoch", crash_in_epoch_1)
    with pytest.raises(KeyboardInterrupt):
        fit(
            TableScorer(texts),
            ITEMS,
            VAL,
            PREP,
            replace(_cfg(tmp_path, epochs=2), save_checkpoints=True),
            checkpoint=checkpoint,
        )  # type: ignore[arg-type]
    monkeypatch.setattr(trainer, "_train_epoch", real_epoch)
    resumed_cfg = replace(_cfg(tmp_path, epochs=2), resume=True)
    resumed = fit(TableScorer(texts), ITEMS, VAL, PREP, resumed_cfg, checkpoint=checkpoint)  # type: ignore[arg-type]
    assert [h["val"]["nll"] for h in resumed.history] == pytest.approx([h["val"]["nll"] for h in straight.history])
    assert torch.allclose(resumed.model.weights, straight.model.weights)


def test_training_needs_tools_and_training_requests() -> None:
    from toolicorn.training.trainer import train  # noqa: PLC0415

    with pytest.raises(ConfigError, match="tools and train are missing"):
        train()  # no default dataset: nothing is trained on data the user did not name
    with pytest.raises(ConfigError, match="train is missing"):
        train(tools="tools.json")
    with pytest.raises(ConfigError, match="without tools"):
        train(train="train.jsonl")
