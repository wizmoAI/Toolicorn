"""The validation report of a trained router: how well does it pick the right tool?

Sets, all scored with the router's own calibration and threshold:
  test          the test requests (test=); without them, the router's validation requests (optimistic: they chose
                the epoch and the calibration)
  extra sets    any other candidate lists, built by the caller (validate(extra_sets={name: builder})); scored and
                reported exactly like the test
Next to the report, validation_predictions.jsonl holds one line per scored row: the offered tools (and what the
encoder read for each), the right answers, every tool's probability, the confidence, the decision and its outcome
(correct, wrong_tool, missed_call, false_call). Error analysis is a few lines of pandas on it, and another model can
be scored on exactly the same rows.
Candidates (toolicorn.data.candidates): K tools per request (the protocol's n_candidates) plus the direct-answer
tools. To measure with more offered tools, validate again with a larger K (--eval-n-candidates 64): the lists are
nested, so the larger K only adds tools to the same requests. Every distinct (request, tool) pair is scored once.
"""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import torch

from toolicorn.config import seeds
from toolicorn.config.base import make_config
from toolicorn.config.constants import REQUEST_FILES, TOOLS_FILE
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import stored_source
from toolicorn.config.validate import ValidateConfig
from toolicorn.data.candidates import Entry, entries_for
from toolicorn.data.dataset import fingerprint
from toolicorn.data.prepare import Prepared
from toolicorn.errors import ConfigError
from toolicorn.evaluation.metrics import Metrics, metrics, threshold_table
from toolicorn.evaluation.scoring import score_pairs
from toolicorn.model.decision import NO_DECISION, decision_cost, decisions
from toolicorn.model.router import Toolicorn
from toolicorn.model.scorer import Scorer
from toolicorn.validation.router_data import RouterData, load_router_data
from toolicorn.validation.summary import REPORT_FILE

logger = logging.getLogger(__name__)

REPORT_FORMAT = 5  # 5: predictions file instead of diagnosis; 4: test= instead of splits; 3: one K per report
PREDICTIONS_SUFFIX = "_predictions.jsonl"
PROBABILITY_DIGITS = 4
TEST_SET = "test"
PAD_LOGIT = -1e4  # logit of a padding column (fewer tools than K): probability ~ 0
THRESHOLD_GRID = tuple(round(0.1 + 0.05 * i, 2) for i in range(17))

SetBuilder = Callable[[Prepared, EvalProtocol, int], list[Entry]]
"""Builds the candidate lists of an extra set: (the router's prepared data, the evaluation protocol, n) -> entries.
n is the number of offered tools (K): every entry needs at least n tools in `ordered`, or the row is padded."""


class SetResult(Metrics, total=False):
    """Metrics of one set at one K, with the number of requests."""

    n: int
    per_kind: dict[str, Any]
    per_tools: dict[str, Metrics]  # with unseen tools: rows of seen and of unseen tools apart
    thresholds: dict[float, Metrics]
    ci95: dict[str, tuple[float, float]] | None  # reserved for confidence intervals of the metrics (not filled yet)


class Report(TypedDict):
    """The content of validation.json."""

    format: int
    router: str
    test: str | None  # the test requests (None: the router's validation requests)
    evaluated_on: str
    n_queries: int
    n_candidates: int
    calibration: dict[str, Any]
    protocol: dict[str, Any]
    direct: list[str]
    unseen_tools: list[str]
    fingerprints: dict[str, str | None]
    threshold_rule: dict[str, Any]
    train_direct_share: float
    data_warnings: list[str]
    n_pairs: int
    sets: dict[str, dict[str, SetResult]]
    path: str  # where the report was written
    predictions_path: str  # one line per scored row (see the module docstring)


@dataclass(frozen=True)
class _Plan:
    """Which requests are scored, and at which K."""

    n_main: int
    sets: dict[str, list[Entry]]
    evaluated_on: str
    n_queries: int


@dataclass(frozen=True)
class _Matrix:
    """The entries of one set at one K: offered tools, probabilities, confidence, targets, direct-answer mask."""

    offered: list[list[str | None]]
    p: torch.Tensor
    q: torch.Tensor
    targets: torch.Tensor
    direct: torch.Tensor

    def subset(self, rows: torch.Tensor) -> "_Matrix":
        """Only some rows."""
        offered = [self.offered[i] for i in rows.tolist()]
        return _Matrix(offered, self.p[rows], self.q[rows], self.targets[rows], self.direct[rows])


def _plan(data: RouterData, protocol: EvalProtocol, extra_sets: Mapping[str, SetBuilder]) -> _Plan:
    prep = data.prep
    queries, evaluated_on = prep.test, "test"
    if not queries:
        logger.warning(
            "no test requests (test=): scoring the router's VALIDATION requests. They chose the best epoch and the "
            "calibration, so the numbers are optimistic."
        )
        queries, evaluated_on = prep.val, "val (optimistic)"
    n_main = min(protocol.n_candidates, len(prep.eval_pool))
    sets = {TEST_SET: entries_for(prep, queries, protocol, seed_offset=seeds.TEST_ROWS)}
    for name, build in extra_sets.items():
        if name in sets:
            msg = f"extra set {name!r}: the name is taken"
            raise ConfigError(msg)
        sets[name] = build(prep, protocol, n_main)
    return _Plan(n_main=n_main, sets=sets, evaluated_on=evaluated_on, n_queries=len(queries))


def _score(scorer: Scorer, plan: _Plan, prep: Prepared, config: ValidateConfig) -> dict[tuple[str, str], float]:
    pairs = [
        (e.query, prep.text_of(t))
        for entries in plan.sets.values()
        for e in entries
        for t in e.offered(plan.n_main, prep.direct)
    ]
    logger.info("scoring %d distinct request-tool pairs (%d per call)", len(set(pairs)), config.pairs_per_call)

    def progress(done: int, total: int, seconds: float) -> None:
        left = f", ~{seconds / done * (total - done) / 60:.1f} min left" if done < total else ""
        logger.debug("  %d/%d pairs, %.1f min%s", done, total, seconds / 60, left)

    return score_pairs(scorer, pairs, per_call=config.pairs_per_call, progress=progress)


def _matrix(
    scorer: Scorer, entries: Sequence[Entry], n: int, prep: Prepared, scores: dict[tuple[str, str], float]
) -> _Matrix:
    """Offered tools, probabilities, confidence, fit targets and direct-answer mask of the entries at K=n."""
    offered: list[list[str | None]] = [list(e.offered(n, prep.direct)) for e in entries]
    width = max(len(o) for o in offered)
    offered = [o + [None] * (width - len(o)) for o in offered]  # pool too small for n: pad
    logits = torch.tensor(
        [
            [scores[(e.query, prep.text_of(t))] if t else PAD_LOGIT for t in o]
            for e, o in zip(entries, offered, strict=True)
        ]
    )
    targets = torch.tensor([[t in e.fits for t in o] for e, o in zip(entries, offered, strict=True)], dtype=torch.bool)
    direct = torch.tensor([[t in prep.direct for t in o] for o in offered], dtype=torch.bool)
    return _Matrix(offered, scorer.probabilities(logits), scorer.decision_confidence(logits), targets, direct)


def _set_metrics(matrix: _Matrix, threshold: float, n: int) -> SetResult:
    found = metrics(matrix.p, matrix.targets, threshold=threshold, conf=matrix.q, direct=matrix.direct)
    result = {"n": n, **found, "ci95": None}
    return cast("SetResult", result)  # Metrics plus n; per_kind and thresholds are added by the caller


def _groups(keys: Sequence[str]) -> dict[str, torch.Tensor]:
    out: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        out.setdefault(key, []).append(i)
    return {group: torch.tensor(rows) for group, rows in sorted(out.items())}


def _results(
    scorer: Scorer, plan: _Plan, data: RouterData, scores: dict[tuple[str, str], float]
) -> tuple[dict[str, dict[str, SetResult]], dict[str, _Matrix]]:
    prep, threshold = data.prep, scorer.threshold
    rule = data.train_cfg.calibration
    sets: dict[str, dict[str, SetResult]] = {}
    matrices: dict[str, _Matrix] = {}
    k = plan.n_main
    for name, entries in plan.sets.items():
        sets[name] = {}
        if not entries:
            continue
        matrix = _matrix(scorer, entries, k, prep, scores)
        matrices[name] = matrix
        result = _set_metrics(matrix, threshold, len(entries))
        result["per_kind"] = {
            kind: _set_metrics(matrix.subset(rows), threshold, len(rows))
            for kind, rows in _groups([e.kind for e in entries]).items()
        }
        if prep.unseen:
            unseen = set(prep.unseen)
            tools_of = ["unseen" if (e.expected_tool or e.removed) in unseen else "seen" for e in entries]
            result["per_tools"] = {
                group: _set_metrics(matrix.subset(rows), threshold, len(rows))
                for group, rows in _groups(tools_of).items()
            }
        if name == TEST_SET:
            table = threshold_table(matrix.p, matrix.targets, matrix.q, THRESHOLD_GRID, matrix.direct)
            for value, row in table.items():
                row["cost"] = decision_cost(
                    matrix.p,
                    matrix.targets,
                    value,
                    matrix.q,
                    wrong_tool_cost=rule.wrong_tool_cost,
                    none_share=rule.none_share,
                )
            result["thresholds"] = table
        sets[name] = {f"K={k}": result}
    return sets, matrices


def report_path(config: ValidateConfig, data: RouterData, default_name: str = REPORT_FILE) -> Path:
    """Where the report is written."""
    return Path(config.out).expanduser() if config.out else data.report_dir / default_name


def validate(
    router: str | Path | ValidateConfig | None = None,
    /,
    config: ValidateConfig | None = None,
    *,
    model: Scorer | None = None,
    label: str | None = None,
    extra_sets: Mapping[str, SetBuilder] | None = None,
    **overrides: Any,  # noqa: ANN401 - any ValidateConfig field
) -> Report:
    """Build the candidate lists, score them once, and return (and save) the report.

        validate("runs/r/router", test="test.jsonl")
        validate("runs/r/router", test="test.jsonl", eval={"n_candidates": 64})   # more offered tools

    Args:
        router: the router (folder or Hub repo id), or the whole ValidateConfig.
        config: the settings to start from; with neither, router is required.
        model: score with this instead of the router (anything with the Scorer interface). The requests,
            candidates and metrics stay those of config.router, so reports compare row by row.
        label: its name in the report.
        extra_sets: more sets to score besides the test split, name -> builder (see SetBuilder).
        **overrides: fields that replace those of config.

    Returns:
        The report (print it with toolicorn.report_text); report["path"] is where it was saved.
    """
    if isinstance(router, ValidateConfig):
        config, router = router, None
    if router is not None:
        overrides = {"router": str(router), **overrides}
    config = make_config(ValidateConfig, config, overrides)
    data = load_router_data(config.router, tools=config.tools, test=config.test, hard_negatives=config.hard_negatives)
    scorer: Scorer = model or Toolicorn.from_pretrained(data.router_dir, device=config.device)
    protocol = config.eval.apply(data.train_cfg.eval)
    plan = _plan(data, protocol, extra_sets or {})
    logger.info("evaluated on %s; protocol %s; K=%d", plan.evaluated_on, protocol.describe(), plan.n_main)
    scores = _score(scorer, plan, data.prep, config)
    sets, matrices = _results(scorer, plan, data, scores)
    rule = data.train_cfg.calibration
    path = report_path(config, data)
    predictions_path = path.with_name(f"{path.stem}{PREDICTIONS_SUFFIX}")
    fingerprints = {
        "tools": fingerprint(data.train_cfg.data.tools, TOOLS_FILE, revision=data.train_cfg.data.revision),
        "test": fingerprint(config.test, REQUEST_FILES["test"], revision=data.train_cfg.data.revision),
    }
    report: Report = {
        "format": REPORT_FORMAT,
        "router": label or config.router,
        "test": stored_source(config.test),
        "evaluated_on": plan.evaluated_on,
        "n_queries": plan.n_queries,
        "n_candidates": plan.n_main,
        "calibration": scorer.calibration.to_dict(),
        "protocol": protocol.to_dict(),
        "direct": list(data.prep.direct),
        "unseen_tools": list(data.prep.unseen),
        "fingerprints": fingerprints,
        "threshold_rule": {"wrong_tool_cost": rule.wrong_tool_cost, "none_share": rule.none_share},
        "train_direct_share": float(data.info.get("train_direct_share", data.prep.direct_share())),
        "data_warnings": data.data_warnings,
        "n_pairs": len(scores),
        "sets": sets,
        "path": str(path),
        "predictions_path": str(predictions_path),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = prediction_rows(plan, data.prep, matrices, scorer.threshold)
    predictions_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    logger.info("saved the report to %s and %d predictions to %s", path, len(rows), predictions_path)
    return report


def _outcome(has_fit: bool, chose: bool, chosen_fits: bool) -> str:
    """The outcome of one decision, as the metrics count it."""
    if has_fit:
        return ("correct" if chosen_fits else "wrong_tool") if chose else "missed_call"
    return "false_call" if chose else "correct"


def prediction_rows(
    plan: _Plan, prep: Prepared, matrices: Mapping[str, _Matrix], threshold: float
) -> list[dict[str, Any]]:
    """Every scored row with its decision, as validation_predictions.jsonl stores it (one dict per line).

    Per row: the set, the request, its kind ("tool", "direct", "missing"), the right answers (expected; empty: nothing
    fits) and the tool taken out of a "missing" row, the offered tools in scoring order (direct-answer tools included)
    with what the encoder read and the calibrated probability of each, the most probable tool (best), the decision
    confidence, the called tool (chosen; None: no tool), the outcome and whether the decision was right.
    """
    rows = []
    for name, entries in plan.sets.items():
        matrix = matrices.get(name)
        if matrix is None:
            continue
        picked = decisions(matrix.p, threshold, matrix.q).tolist()
        for i, e in enumerate(entries):
            columns = [j for j, t in enumerate(matrix.offered[i]) if t is not None]  # without padding
            offered = [cast("str", matrix.offered[i][j]) for j in columns]
            expected = sorted(e.fits & set(offered))
            best = offered[max(columns, key=lambda j: matrix.p[i, j].item())] if offered else None
            chosen = matrix.offered[i][picked[i]] if picked[i] != NO_DECISION else None
            outcome = _outcome(bool(expected), chosen is not None, chosen in expected)
            rows.append(
                {
                    "set": name,
                    "query": e.query,
                    "kind": e.kind,
                    "expected": expected,
                    "removed": e.removed,
                    "offered": offered,
                    "texts": [prep.text_of(t) for t in offered],
                    "probabilities": [round(matrix.p[i, j].item(), PROBABILITY_DIGITS) for j in columns],
                    "best": best,
                    "confidence": round(matrix.q[i].item(), PROBABILITY_DIGITS),
                    "chosen": chosen,
                    "outcome": outcome,
                    "correct": outcome == "correct",
                }
            )
    return rows
