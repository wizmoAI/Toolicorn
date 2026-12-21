"""The validation report with an injected scorer: test requests, the predictions file, unseen tools, extra sets."""

import json
import logging
from pathlib import Path

import pytest
import torch

from tests.support import WordScorer, word_logits, write_router
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.validate import ValidateConfig
from toolicorn.data.candidates import Entry, entries_for
from toolicorn.data.prepare import Prepared
from toolicorn.errors import DatasetError
from toolicorn.evaluation.metrics import metrics
from toolicorn.validation.validate import validate


def test_report_on_the_test_requests(router_dir: Path, data_files: dict[str, Path], scorer: WordScorer) -> None:
    report = validate(ValidateConfig(router=str(router_dir), test=str(data_files["test"])), model=scorer)
    test = report["sets"]["test"]
    assert report["evaluated_on"] == "test" and report["n_candidates"] == 8 and set(test) == {"K=8"}
    assert len(scorer.seen) == report["n_pairs"]  # every distinct pair once, nothing twice
    assert test["K=8"]["n"] == report["n_queries"] == len(data_files["test"].read_text().splitlines())
    assert test["K=8"]["rank_acc"] > 0.8  # shared words rank the right tool first
    assert "diagnosis" not in report  # every decision is in the predictions file instead
    saved = json.loads(Path(report["path"]).read_text())
    assert Path(report["path"]) == router_dir / "validation.json" and saved["sets"]["test"]["K=8"]["n"] == 66
    assert report["fingerprints"]["test"] and report["test"] == str(data_files["test"])


def test_without_test_requests_the_validation_requests_are_optimistic(
    router_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        report = validate(str(router_dir), model=WordScorer())
    assert report["evaluated_on"] == "val (optimistic)" and "optimistic" in caplog.text


def test_the_predictions_file_has_every_decision_and_reproduces_the_metrics(
    router_dir: Path, data_files: dict[str, Path]
) -> None:
    report = validate(str(router_dir), test=str(data_files["test"]), model=WordScorer())
    path = Path(report["predictions_path"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert path.name == "validation_predictions.jsonl" and len(rows) == report["n_queries"]
    keys = {"set", "query", "kind", "expected", "removed", "offered", "texts", "probabilities", "best", "confidence",
            "chosen", "outcome", "correct"}  # fmt: skip
    assert all(set(r) == keys for r in rows)
    k8 = report["sets"]["test"]["K=8"]
    # the outcomes are exactly what the metrics count
    assert sum(r["correct"] for r in rows) / len(rows) == pytest.approx(k8["acc"])
    fits = [r for r in rows if r["expected"]]
    for outcome in ("missed_call", "wrong_tool"):
        assert sum(r["outcome"] == outcome for r in fits) / len(fits) == pytest.approx(k8[outcome])
    for r in rows:
        assert len(r["offered"]) == len(r["texts"]) == len(r["probabilities"])
        assert r["best"] == r["offered"][r["probabilities"].index(max(r["probabilities"]))]
        assert r["chosen"] in (None, r["best"]) and r["correct"] == (r["outcome"] == "correct")
        no_call = r["outcome"] == "missed_call" or (r["outcome"] == "correct" and not r["expected"])
        assert (r["chosen"] is None) == no_call
    # another model scores the same rows on its own: the same definitions give the same numbers
    scorer = WordScorer()
    logits = word_logits([r["query"] for r in rows], [r["texts"] for r in rows])
    targets = torch.tensor([[t in r["expected"] for t in r["offered"]] for r in rows])
    direct = torch.tensor([[t == "chat" for t in r["offered"]] for r in rows])
    p, q = scorer.probabilities(logits), scorer.decision_confidence(logits)
    again = metrics(p, targets, threshold=scorer.threshold, conf=q, direct=direct)
    assert again["acc"] == pytest.approx(report["sets"]["test"]["K=8"]["acc"])


def test_more_offered_tools_through_the_protocol(router_dir: Path, data_files: dict[str, Path]) -> None:
    report = validate(str(router_dir), test=str(data_files["test"]), model=WordScorer(), eval={"n_candidates": 16})
    assert report["n_candidates"] == 16 and list(report["sets"]["test"]) == ["K=16"]
    assert report["protocol"]["n_candidates"] == 16


def test_unseen_tools_are_reported_apart(tmp_path: Path, data_files: dict[str, Path]) -> None:
    router = write_router(tmp_path / "u", data_files, unseen_tool_share=0.2)
    info = json.loads((router / "training_info.json").read_text())
    info["unseen_tools"] = ["t1", "t2", "t3"]
    (router / "training_info.json").write_text(json.dumps(info))
    report = validate(str(router), test=str(data_files["test"]), model=WordScorer())
    by_tools = report["sets"]["test"]["K=8"]["per_tools"]
    assert report["unseen_tools"] == ["t1", "t2", "t3"] and set(by_tools) == {"seen", "unseen"}
    assert by_tools["unseen"]["n"] < by_tools["seen"]["n"]


def test_a_test_request_that_the_router_trained_on_is_an_error(
    router_dir: Path, data_files: dict[str, Path], tmp_path: Path
) -> None:
    leaked = tmp_path / "leaked.jsonl"
    leaked.write_text(data_files["train"].read_text().splitlines()[0] + "\n")
    with pytest.raises(DatasetError, match="training or validation requests of the router"):
        validate(str(router_dir), test=str(leaked), model=WordScorer())


def test_extra_set_and_output_path(router_dir: Path, data_files: dict[str, Path], tmp_path: Path) -> None:
    def build(prep: Prepared, protocol: EvalProtocol, n: int) -> list[Entry]:
        assert n == 8 and protocol.n_candidates == 8
        return entries_for(prep, prep.test[:10], protocol, seed_offset=99)

    out = tmp_path / "reports" / "r.json"
    config = ValidateConfig(router=str(router_dir), test=str(data_files["test"]), out=str(out))
    report = validate(config, model=WordScorer(), extra_sets={"mine": build})
    assert list(report["sets"]) == ["test", "mine"] and out.exists()
    predictions = (tmp_path / "reports" / "r_predictions.jsonl").read_text().splitlines()
    assert report["sets"]["mine"]["K=8"]["n"] == 10
    assert sum(json.loads(line)["set"] == "mine" for line in predictions) == 10
    with pytest.raises(ValueError, match="taken"):
        validate(ValidateConfig(router=str(router_dir)), model=WordScorer(), extra_sets={"test": build})


def test_other_tools_do_not_reuse_the_training_hard_negatives(router_dir: Path) -> None:
    from toolicorn.config.train import DataConfig  # noqa: PLC0415
    from toolicorn.validation.router_data import _settings  # noqa: PLC0415 - a private helper

    trained = DataConfig(tools="t.json", train="a.jsonl", val="b.jsonl", hard_negatives="hn.json")
    other = _settings(trained, router_dir, tools="mine.json", test="x", val=None, hard_negatives=None, use_direct=None)
    own = _settings(trained, router_dir, tools=None, test="x", val=None, hard_negatives=None, use_direct=None)
    assert other.hard_negatives is None and own.hard_negatives == "hn.json"
