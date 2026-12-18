"""Evaluation candidate lists: nested over K, independent of the training settings, one sampler for all sets."""

import random
from dataclasses import replace
from pathlib import Path

from tests.support import data_parts, prepared, write_data
from toolicorn.config import seeds
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import DataConfig
from toolicorn.data.candidates import Item, draw_candidates, entries_for
from toolicorn.data.prepare import Prepared, load_prepared
from toolicorn.data.sampling import fixed_rows


def _prep(**kwargs: object) -> Prepared:
    return prepared(**kwargs)  # type: ignore[arg-type]


def test_lists_are_nested_over_k() -> None:
    prep = _prep()
    protocol = EvalProtocol(p_missing=0.3)
    short = entries_for(prep, prep.test, protocol, seed_offset=0)
    long = entries_for(prep, prep.test, replace(protocol, n_candidates=20), seed_offset=0)
    assert all(len(e.ordered) == 20 for e in long)
    for a, b in zip(short, long, strict=True):
        assert (a.kind, a.fits) == (b.kind, b.fits) and b.ordered[: len(a.ordered)] == a.ordered
    missing = [e for e in short if e.kind == "missing"]
    assert missing and all(e.removed not in e.ordered and not e.fits for e in missing)


def test_training_settings_never_change_the_evaluation_rows() -> None:
    prep = _prep()
    assert fixed_rows(prep, prep.test, EvalProtocol(), seed_offset=0) == fixed_rows(
        prep, prep.test, EvalProtocol(), seed_offset=0
    )
    assert fixed_rows(prep, prep.test, EvalProtocol(), seed_offset=seeds.VALIDATION_ROWS) != fixed_rows(
        prep, prep.test, EvalProtocol(), seed_offset=seeds.TEST_ROWS
    )


def test_the_protocol_changes_the_rows() -> None:
    prep = _prep()
    few = entries_for(prep, prep.test, EvalProtocol(p_missing=0.0), seed_offset=0)
    many = entries_for(prep, prep.test, EvalProtocol(p_missing=0.5), seed_offset=0)
    assert sum(e.kind == "missing" for e in many) > sum(e.kind == "missing" for e in few) == 0


def test_rows_have_every_direct_answer_tool_and_do_not_put_the_right_tool_first() -> None:
    prep = _prep()
    rows = fixed_rows(prep, prep.test, EvalProtocol(), seed_offset=0)
    assert all(len(r.candidates) == 9 and "chat" in r.tool_ids for r in rows)
    assert len({r.fits for r in rows if r.fits}) > 1  # the right tool is at different positions


def test_a_tool_without_a_name_is_read_with_its_id() -> None:
    unnamed = prepared(names=False, direct=())  # the id is the name, as at inference
    assert unnamed.names["t3"] == "t3"


def test_data_in_memory_equals_the_same_data_in_files(tmp_path: Path) -> None:
    files = write_data(tmp_path)
    from_files = load_prepared(DataConfig(tools=str(files["tools"]), train=str(files["train"]), val=str(files["val"])))
    parts = data_parts()
    in_memory = load_prepared(DataConfig(tools=parts["tools"], train=parts["train"], val=parts["val"]))
    assert from_files.train == in_memory.train and from_files.val == in_memory.val
    assert dict(from_files.descriptions) == dict(in_memory.descriptions)


def test_candidates_depend_on_the_request_not_its_position() -> None:
    prep = _prep()
    forward = entries_for(prep, prep.test, EvalProtocol(), seed_offset=0)
    backward = entries_for(prep, list(reversed(prep.test)), EvalProtocol(), seed_offset=0)
    assert {e.query: e.ordered for e in forward} == {e.query: e.ordered for e in backward}


def test_hard_negatives_never_make_a_row_wider_than_n() -> None:
    # few tools: more hard negatives (3) than free places (n=2); all rows of a batch need the same width
    pool = ["a", "b", "c"]
    for item in (Item("x", ("a",), ("b", "c"), frozenset()), Item("y", (), ("a", "b", "c"), frozenset())):
        drawn = draw_candidates(item, pool, 2, random.Random(0), direct=[], p_missing=0.0, n_hard=3)
        assert len(drawn.ordered) == 2
