"""Metrics and scoring: direct-answer tools are ordinary candidates, every pair is scored once."""

import pytest
import torch

from tests.support import WordScorer
from toolicorn.data.sampling import Row
from toolicorn.evaluation.metrics import decision_metrics, evaluate, metrics, threshold_table
from toolicorn.evaluation.scoring import direct_mask, fit_targets, score_pairs


def test_metric_keys() -> None:
    p = torch.tensor([[0.9, 0.1], [0.2, 0.1]])
    t = torch.tensor([[True, False], [False, False]])
    assert {"acc", "no_tool_recall", "false_call", "wrong_tool", "rank_acc", "top3", "ece", "ece_top3"} <= set(
        metrics(p, t)
    )


def test_direct_answer_tools_are_ordinary_candidates() -> None:
    p = torch.tensor(
        [
            [0.9, 0.1, 0.0],  # tool 0 right
            [0.1, 0.1, 0.9],  # direct request, its direct-answer tool wins: right
            [0.9, 0.1, 0.1],  # direct request, but tool 0 called: wrong tool
            [0.1, 0.1, 0.9],  # nothing fits, a direct-answer tool wins: wrong call
            [0.1, 0.1, 0.1],  # nothing fits, nothing called: right
        ]
    )
    t = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)
    m = metrics(p, t, threshold=0.5, direct=torch.tensor([[False, False, True]] * 5))
    assert m["acc"] == pytest.approx(0.6) and m["wrong_tool"] == pytest.approx(1 / 3)
    assert (m["no_tool_recall"], m["missed_call"], m["false_call"], m["direct_pick"]) == (0.5, 0.0, 0.5, 0.5)


def test_threshold_table_has_one_row_per_threshold() -> None:
    p, t = torch.tensor([[0.9, 0.1]]), torch.tensor([[True, False]])
    table = threshold_table(p, t, thresholds=(0.5, 0.95))
    assert table[0.5] == decision_metrics(p, t, 0.5) and table[0.95]["missed_call"] == 1.0


def test_fit_targets_and_direct_mask() -> None:
    rows = [Row("q", ("chat: casual small talk", "other"), (0,), ("chat", "x")), Row("q", ("x", "y"), (), ("x", "y"))]
    assert fit_targets(rows, 2).tolist() == [[True, False], [False, False]]
    mask = direct_mask(WordScorer(), rows)
    assert mask is not None and mask.tolist() == [[True, False], [False, False]]
    assert direct_mask(WordScorer(direct=()), rows) is None


def test_every_distinct_pair_is_scored_once(scorer: WordScorer) -> None:
    calls = []
    pairs = [("q one", "t a"), ("q one", "t a"), ("q two", "t b")] * 5
    out = score_pairs(scorer, pairs, per_call=2, progress=lambda done, total, _: calls.append((done, total)))
    assert len(scorer.seen) == 2 and set(out) == {("q one", "t a"), ("q two", "t b")} and calls[-1] == (2, 2)


def test_evaluate_uses_the_scorer_calibration(scorer: WordScorer) -> None:
    rows = [Row("thing3 now", ("does thing3 well", "does thing4 well"), (0,), ("t3", "t4"))] * 4
    assert evaluate(scorer, rows)["acc"] == 0.0  # logit -0.5: p 0.38, below the threshold
    scorer.threshold = 0.3
    assert evaluate(scorer, rows)["acc"] == 1.0
