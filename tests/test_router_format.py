"""The saved router: a plain Hugging Face sequence-classification model plus toolicorn_config.json."""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForSequenceClassification

from toolicorn.model.calibration import Calibration, DecisionCalibration
from toolicorn.model.router import Toolicorn
from toolicorn.model.tools import Tool

TINY = "hf-internal-testing/tiny-random-bert"
pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> tuple[Toolicorn, Path]:
    path = tmp_path_factory.mktemp("router")
    router = Toolicorn(TINY, max_length=48).to("cpu").eval()
    router.calibration = Calibration(1.3, -0.2, 0.6, DecisionCalibration((1.0, 0.5), 0.1))
    router.direct = [Tool.direct_answer("chat", "small talk")]
    router.save_pretrained(path)
    return router, path


def test_a_saved_router_loads_with_plain_transformers_and_gives_the_same_logits(saved: tuple[Toolicorn, Path]) -> None:
    router, path = saved
    plain = AutoModelForSequenceClassification.from_pretrained(path).eval()
    assert plain.config.num_labels == 1
    batch = router.encode(["weather in Vienna?"], [["get_weather: the forecast", "send_email: write a mail"]])
    with torch.no_grad():
        theirs = plain(**{k: v.cpu() for k, v in batch.items()}).logits.squeeze(-1)
        torch.testing.assert_close(router(**batch), theirs)


def test_round_trip_keeps_weights_calibration_and_direct_tools(saved: tuple[Toolicorn, Path]) -> None:
    router, path = saved
    loaded = Toolicorn.from_pretrained(path, device="cpu")
    assert loaded.calibration == router.calibration and loaded.direct == router.direct
    batch = router.encode(["hi"], [["a: b", "c: d"]])
    with torch.no_grad():
        torch.testing.assert_close(router(**batch), loaded(**batch))
