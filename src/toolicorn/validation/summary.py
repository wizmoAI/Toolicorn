"""The validation log as text.

Results per set and K. Pure formatting; the command line prints it. Every single decision is in the predictions file
next to the report (validation_predictions.jsonl).
"""

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

# label -> (number of requests, metrics)
Rows: TypeAlias = Mapping[str, tuple[int | None, Mapping[str, Any]]]
Columns: TypeAlias = Sequence[tuple[str, str]]

# (metric, header), in reading order
COLUMNS: Columns = (
    ("acc", "acc"),
    ("missed_call", "missed"),
    ("no_tool_recall", "recall"),
    ("false_call", "false"),
    ("wrong_tool", "wrong"),
    ("rank_acc", "rank"),
    ("ece", "ece"),
)
REPORT_FILE = "validation.json"

BAR, LINE = "=" * 100, "-" * 100


def _num(m: Mapping[str, Any], key: str) -> str:
    value = m.get(key)
    return "-" if value is None else f"{value:.3f}"


def table(rows: Rows, columns: Columns = COLUMNS, label: str = "") -> list[str]:
    """A fixed-width table; columns that no row has are left out."""
    cols = [(k, h) for k, h in columns if any(k in m for _, m in rows.values())]
    width = max([len(label), *(len(k) for k in rows)])
    out = [f"{label:<{width}}  {'n':>5}  " + "  ".join(f"{h:>8}" for _, h in cols)]
    for name, (n, m) in rows.items():
        count = "" if n is None else n
        out.append(f"{name:<{width}}  {count:>5}  " + "  ".join(f"{_num(m, k):>8}" for k, _ in cols))
    return out


def key_rows(report: Mapping[str, Any]) -> Rows:
    """'test split K=8' -> (n, metrics) for every set and K of a report."""
    return {f"{s} {k}": (m["n"], m) for s, part in report["sets"].items() for k, m in part.items()}


def report_text(report: Mapping[str, Any]) -> str:
    """The readable validation report (what `toolicorn validate` prints): print(report_text(validate(...)))."""
    return "\n".join(summary(report))


def _unseen_rows(report: Mapping[str, Any]) -> list[str]:
    """With unseen tools: the results of the seen and the unseen tools apart."""
    if not report.get("unseen_tools"):
        return []
    rows = {
        f"{s} {k} {group}": (m["n"], m)
        for s, part in report["sets"].items()
        for k, result in part.items()
        for group, m in (result.get("per_tools") or {}).items()
    }
    return ["", f"{len(report['unseen_tools'])} unseen tools (held out of training):", *table(rows, label="by tools")]


def summary(report: Mapping[str, Any]) -> list[str]:
    """The whole validation log of a report."""
    calibration = report["calibration"]
    decision = calibration.get("decision")
    out = [
        BAR,
        f"VALIDATION  {report['router']}",
        f"evaluated on {report['evaluated_on']}  |  threshold {calibration['threshold']:.2f}, temperature "
        f"{calibration['temperature']:.2f}, bias {calibration['bias']:.2f}"
        + (f", decision m={len(decision['weights'])}" if decision else ""),
        f"K={report['n_candidates']} tools per request + {len(report['direct'])} direct-answer tools "
        f"({', '.join(report['direct']) or '-'}); protocol "
        + ", ".join(f"{k}={v}" for k, v in report["protocol"].items()),
        LINE,
        *table(key_rows(report), label="results (calibrated)"),
        *_unseen_rows(report),
    ]
    return out
