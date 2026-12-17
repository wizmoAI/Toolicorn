"""The validation log: results per set and K."""

from typing import Any

from toolicorn.validation import summary


def metrics(acc: float, missed_call: float = 0.1) -> dict[str, float]:
    return {"acc": acc, "missed_call": missed_call, "no_tool_recall": 0.9, "false_call": 0.1, "wrong_tool": 0.02,
            "rank_acc": 0.95, "ece": 0.05}  # fmt: skip


def report(acc: float = 0.85, missed_call: float = 0.15) -> dict[str, Any]:
    return {
        "router": "r",
        "evaluated_on": "test",
        "n_candidates": 8,
        "direct": ["chat"],
        "calibration": {"temperature": 1.2, "bias": -0.1, "threshold": 0.4, "decision": {"weights": [1, 1], "bias": 0}},
        "protocol": {"n_candidates": 8, "p_missing": 0.2},
        "sets": {
            "test split": {"K=8": {"n": 100, **metrics(acc, missed_call)}, "K=64": {"n": 50, **metrics(0.7)}},
            "my set": {"K=8": {"n": 50, **metrics(0.8)}},
        },
    }


def test_table_is_aligned_and_skips_missing_columns() -> None:
    lines = summary.table({"a": (10, {"acc": 0.5}), "bb": (None, {"acc": 0.25})})
    assert len({len(x) for x in lines}) == 1 and "ece" not in lines[0]
    assert "0.500" in lines[1] and "0.250" in lines[2]
