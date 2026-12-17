"""Losses, calibration and the threshold rules."""

import logging

import pytest
import torch

from tests.support import WordScorer
from toolicorn.config.train import LossConfig
from toolicorn.data.sampling import Row
from toolicorn.model.calibration import (
    MISSING_COMPETITOR_GAP,
    Calibration,
    DecisionCalibration,
    decision_confidence,
    decision_features,
    tool_probabilities,
)
from toolicorn.model.decision import (
    NO_DECISION,
    ThresholdRule,
    choose_threshold,
    decision_cost,
    decisions,
    outcomes,
    pick_threshold,
    threshold_for_max_wrong,
    wrong_call_rate,
)
from toolicorn.training.calibration import calibrate, fit_decision, fit_sigmoid, top_k_mask
from toolicorn.training.losses import loss_parts

LOGITS = torch.tensor([[3.0, 0.0, 0.0, 0.0], [0.0, 2.0, 1.0, -1.0], [-2.0, -3.0, -1.0, -4.0]])
TARGETS = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)


def test_softmax_part_with_one_correct_tool_is_cross_entropy() -> None:
    parts = loss_parts(LOGITS[:2], TARGETS[:2], LossConfig()).parts
    expected = torch.nn.functional.cross_entropy(LOGITS[:2], torch.tensor([0, 1])).item()
    assert parts["softmax"] == pytest.approx(expected, abs=1e-5)


def test_softmax_part_of_several_correct_tools_is_the_mass_on_the_set() -> None:
    z = torch.tensor([[2.0, 0.5, 1.0, -1.0]])
    t = torch.tensor([[True, False, True, False]])
    p = torch.softmax(z, -1)[0]
    assert loss_parts(z, t, LossConfig()).parts["softmax"] == pytest.approx(-torch.log(p[0] + p[2]).item(), abs=1e-5)


def test_combined_loss_ignores_rows_where_nothing_fits_in_the_softmax() -> None:
    loss = loss_parts(LOGITS, TARGETS, LossConfig(bce_weight=0.5))
    assert loss.total.item() == pytest.approx(loss.parts["softmax"] + 0.5 * loss.parts["sigmoid"], abs=1e-5)
    only_none = loss_parts(LOGITS[2:], TARGETS[2:], LossConfig())
    assert "softmax" not in only_none.parts and only_none.total.item() > 0


def test_sigmoid_probability_does_not_depend_on_the_number_of_candidates() -> None:
    cal = Calibration()
    assert torch.isclose(
        tool_probabilities(torch.tensor([[3.0, 0.0]]), cal)[0, 0],
        tool_probabilities(torch.tensor([[3.0] + [0.0] * 63]), cal)[0, 0],
    )


def test_decisions_and_outcomes() -> None:
    p = torch.tensor([[0.9, 0.1], [0.3, 0.2], [0.1, 0.95]])
    t = torch.tensor([[True, False], [True, False], [False, False]])
    assert decisions(p, 0.5).tolist() == [0, NO_DECISION, 1]
    out = outcomes(p, t, 0.5)
    assert out.right.tolist() == [True, False, False]
    assert out.missed_call.tolist() == [False, True, False] and out.wrong_call.tolist() == [False, False, True]


def test_choosing_any_tool_that_fits_is_right() -> None:
    p, t = torch.tensor([[0.1, 0.2, 0.9]]), torch.tensor([[False, True, True]])
    assert outcomes(p, t, 0.5).right.tolist() == [True]


def test_cost_rule_with_costly_wrong_calls_is_stricter() -> None:
    p = torch.tensor([[0.9, 0.1], [0.55, 0.1], [0.6, 0.1], [0.65, 0.1]])
    t = torch.tensor([[True, False], [True, False], [False, False], [False, False]])
    assert decision_cost(p, t, 0.5) == 0.5 and decision_cost(p, t, 0.5, wrong_tool_cost=2) == 1.0
    assert decision_cost(p, t, 0.7, none_share=0.5) == pytest.approx(0.25)
    p2 = torch.tensor([[0.60, 0.1], [0.62, 0.1], [0.64, 0.1], [0.63, 0.1]])
    t2 = torch.tensor([[True, False], [True, False], [True, False], [False, False]])
    assert choose_threshold(p2, t2) < 0.6 and choose_threshold(p2, t2, wrong_tool_cost=3) == 0.64


def test_the_lowest_threshold_that_keeps_wrong_calls_below_a_limit() -> None:
    p = torch.tensor([[(i + 1) / 10, 0.0] for i in range(10)])
    t = torch.tensor([[i < 7, i >= 7] for i in range(10)])
    assert wrong_call_rate(p, t, 0.05) == pytest.approx(0.3)
    assert threshold_for_max_wrong(p, t, 0.0) == 0.99  # the wrong calls are the most confident rows
    flipped = p.flip(0)
    best = threshold_for_max_wrong(flipped, t, 0.0)
    assert wrong_call_rate(flipped, t, best) == 0.0 and wrong_call_rate(flipped, t, best - 0.01) > 0
    assert threshold_for_max_wrong(flipped, t, 0.1) < best
    assert pick_threshold(p, t, ThresholdRule(threshold=0.42)) == 0.42


def test_top_k_mask() -> None:
    assert top_k_mask(torch.tensor([[5.0, 4.0, 3.0, 9.0, 1.0]]), 3).tolist() == [[True, True, False, True, False]]


def test_fit_sigmoid_recovers_temperature_and_bias() -> None:
    torch.manual_seed(0)
    z = torch.randn(20000) * 2
    temperature, bias = fit_sigmoid(z, torch.bernoulli(torch.sigmoid(z / 2.0 - 1.0)))
    assert temperature == pytest.approx(2.0, abs=0.2) and bias == pytest.approx(-1.0, abs=0.15)


def test_decision_features() -> None:
    f = decision_features(torch.tensor([[2.0, -1.5, 0.0], [2.0, 1.9, 0.0]]), 2)
    assert torch.allclose(f, torch.tensor([[2.0, 2.0], [2.0, 0.1]]))
    padded = decision_features(torch.tensor([[1.0, 0.0]]), 3)
    assert padded.shape == (1, 3) and padded[0, 2] == MISSING_COMPETITOR_GAP


def test_fit_decision_learns_that_a_clear_lead_means_right() -> None:
    torch.manual_seed(0)
    z = torch.randn(4000, 8)
    top = z.topk(2, -1).values
    lead = top[:, 0] - top[:, 1]
    right = (lead > 0.8) | (torch.rand(4000) < 0.5)
    t = torch.zeros(4000, 8, dtype=torch.bool)
    t[right.nonzero().flatten(), z.argmax(-1)[right]] = True
    dec = fit_decision(z, t, 2)
    assert dec.weights[1] > 0  # a bigger lead -> more confident
    q = decision_confidence(z, Calibration(decision=dec))
    assert q[lead > 0.8].mean() > q[lead < 0.2].mean()


def test_calibration_round_trip() -> None:
    cal = Calibration(1.5, -0.2, 0.7, DecisionCalibration((1.0, 0.5), -0.3))
    assert Calibration.from_dict(cal.to_dict()) == cal


def test_calibrate_returns_a_calibration_and_leaves_the_scorer_alone() -> None:
    texts = ("tool_3: thing number3", "tool_4: thing number4", "chat: casual small talk")
    rows = [
        Row("number3 thing", texts, (0,), ("t3", "t4", "chat")),
        Row("casual small talk", texts, (2,), ("t3", "t4", "chat")),
    ]
    scorer = WordScorer()
    cal = calibrate(scorer, rows * 20, top_k=3, decision_m=1, rule=ThresholdRule())
    assert scorer.calibration == Calibration() and 0 < cal.threshold < 1 and cal.decision is not None


def test_a_flat_cost_curve_gives_a_threshold_near_the_middle() -> None:
    p = torch.tensor([[0.99, 0.0], [0.98, 0.0], [0.01, 0.0]])  # easy rows: every threshold in between is perfect
    t = torch.tensor([[True, False], [True, False], [False, False]])
    assert choose_threshold(p, t) == 0.5


def test_weak_calibration_data_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    texts = ("tool_3: thing number3", "tool_4: thing number4", "chat: casual small talk")
    rows = [Row("number3 thing", texts, (0,), ("t3", "t4", "chat"))] * 10
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        calibrate(WordScorer(), rows, top_k=3, decision_m=1, rule=ThresholdRule())
    assert "only 10 rows" in caplog.text and "no calibration row where nothing fits" in caplog.text
