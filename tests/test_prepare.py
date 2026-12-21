"""Tools + request files -> prepared data: checks on load, hold-out, unseen tools, caps and samples."""

import logging
from dataclasses import replace

import pytest

from tests.support import data_parts, prepared
from toolicorn.config.train import DataConfig
from toolicorn.data.dataset import cap_requests_per_tool
from toolicorn.data.prepare import check_fingerprints
from toolicorn.data.schema import Query, parse_requests
from toolicorn.errors import ConfigError, DatasetError

BIG = {"n_tools": 30, "n_queries": 600, "direct": ()}


def _texts(queries: tuple[Query, ...]) -> list[str]:
    return [q.text for q in queries]


def test_max_queries_samples_training_only() -> None:
    full = prepared(**BIG)
    small = prepared(DataConfig(max_queries=100), **BIG)
    assert _texts(full.val) == _texts(small.val) and _texts(full.test) == _texts(small.test)
    assert len(small.train) == 100 and set(_texts(small.train)) <= set(_texts(full.train))
    assert small.train_pool == full.train_pool


def test_the_seed_changes_the_training_sample_but_not_val_and_test() -> None:
    from tests.support import parse_tools, prepare  # noqa: PLC0415

    parts = data_parts(**BIG)
    tools = parse_tools(parts["tools"], where="t")
    requests = {r: parse_requests(parts[r], where=r) for r in ("train", "val", "test")}
    a = prepare(tools, DataConfig(max_queries=100), requests, seed=0)
    b = prepare(tools, DataConfig(max_queries=100), requests, seed=1)
    assert _texts(a.test) == _texts(b.test) and _texts(a.val) == _texts(b.val)
    assert _texts(a.train) != _texts(b.train)


def test_without_validation_requests_a_tenth_of_training_is_held_out(caplog: pytest.LogCaptureFixture) -> None:
    parts = {**data_parts(), "val": []}
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        prep = prepared(parts=parts)
    assert len(prep.val) == round(len(parts["train"]) * 0.1) and len(prep.train) + len(prep.val) == len(parts["train"])
    assert not set(_texts(prep.val)) & set(_texts(prep.train)) and "held out for validation" in caplog.text
    assert prepared(parts=parts).val == prep.val  # the same every time


def test_unseen_tools_are_held_out_of_training_but_validated() -> None:
    settings = DataConfig(unseen_tool_share=0.2, unseen_seed=3)
    prep = prepared(settings, **BIG)
    unseen = set(prep.unseen)
    assert len(unseen) == 6  # 20% of the 30 tools with validation requests
    assert not unseen & set(prep.train_pool) and unseen <= set(prep.eval_pool)
    assert not any(set(q.tool_ids) & unseen for q in prep.train)
    assert any(set(q.tool_ids) & unseen for q in prep.val)
    assert prepared(settings, **BIG).unseen == prep.unseen  # unseen_seed fixes them
    assert prepared(replace(settings, unseen_seed=4), **BIG).unseen != prep.unseen


def test_unseen_tool_share_must_leave_tools_and_warns_when_few(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(ConfigError, match="below 1"):
        DataConfig(unseen_tool_share=1.0)
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        prepared(DataConfig(unseen_tool_share=0.1), n_tools=20, n_queries=200, direct=())
    assert "too few to measure" in caplog.text


def test_training_pool_has_tools_without_requests() -> None:
    parts = data_parts(n_tools=30, n_queries=300, direct=())
    parts["tools"] += [{"tool_id": f"x{i}", "descriptions": [f"extra {i}"]} for i in range(10)]
    prep = prepared(parts=parts)
    assert {f"x{i}" for i in range(10)} <= set(prep.train_pool)


def test_the_cap_is_applied_to_training_only() -> None:
    tools = [{"tool_id": f"t{i}", "descriptions": [f"tool {i}"]} for i in range(3)]
    reqs = {r: [{"query": f"{r}{i}-{k}", "tool_id": f"t{i}"} for i in range(3) for k in range(n)]
            for r, n in (("train", 14), ("val", 2), ("test", 4))}  # fmt: skip
    prep = prepared(DataConfig(max_queries_per_tool=5), parts={"tools": tools, **reqs})
    assert (len(prep.test), len(prep.val), len(prep.train)) == (12, 6, 15)


def test_cap_keeps_no_tool_and_direct_answer_requests() -> None:
    raw = (
        [{"query": f"a{i}", "tool_id": "a"} for i in range(5)]
        + [{"query": f"b{i}", "tool_id": "b"} for i in range(80)]
        + [{"query": f"c{i}", "tool_id": "chat"} for i in range(80)]
        + [{"query": f"n{i}", "tool_id": None} for i in range(70)]
    )
    out = cap_requests_per_tool(parse_requests(raw, where="r"), 50, direct={"chat"})
    counts = {t: sum(q.tool_id == t for q in out) for t in ("a", "b", "chat", None)}
    assert counts == {"a": 5, "b": 50, "chat": 80, None: 70}


def test_unknown_tool_ids_are_an_error_with_counts() -> None:
    parts = data_parts(n_tools=3, n_queries=30, direct=())
    parts["train"] += [{"query": f"odd {i}", "tool_id": "nope"} for i in range(3)]
    parts["val"] += [{"query": "odd val", "tool_id": "t1", "also_fits": ["gone"]}]
    with pytest.raises(DatasetError, match=r"2 tool ids .*nope \(3x\), gone \(1x\)"):
        prepared(parts=parts)


def test_a_request_in_two_files_is_an_error() -> None:
    parts = data_parts(n_tools=3, n_queries=30, direct=())
    parts["test"].append(parts["train"][0])
    with pytest.raises(DatasetError, match="is in both train and test"):
        prepared(parts=parts)


def test_evaluation_tools_without_training_requests_are_warned(caplog: pytest.LogCaptureFixture) -> None:
    parts = data_parts(n_tools=3, n_queries=30, direct=())
    parts["tools"].append({"tool_id": "fresh", "descriptions": ["a new tool"]})
    parts["test"].append({"query": "use the new one", "tool_id": "fresh"})
    with caplog.at_level(logging.WARNING, logger="toolicorn"):
        prepared(parts=parts)
    assert "have no training requests" in caplog.text and "fresh" in caplog.text


def test_direct_answer_tools_are_outside_the_pools_and_in_training() -> None:
    prep = prepared(direct=("chat", "write"))
    assert prep.direct == ("chat", "write")
    assert not set(prep.direct) & (set(prep.eval_pool) | set(prep.train_pool))
    assert {q.tool_id for q in prep.train} >= {"chat", "write"}


def test_direct_share_without_training_requests_is_zero() -> None:
    prep = prepared(parts={**data_parts(), "train": []})
    assert prep.train == () and prep.direct_share() == 0.0


def test_check_fingerprints() -> None:
    assert check_fingerprints({"tools": "aa"}, {"tools": "aa"}) == []
    assert "changed" in check_fingerprints({"tools": "aa"}, {"tools": "bb"})[0]
    assert "no data fingerprints" in check_fingerprints(None, {"tools": "aa"})[0]


def test_without_direct_answers_their_requests_need_no_tool() -> None:
    prep = prepared(DataConfig(use_direct=False), direct=("chat",))
    assert prep.direct == () and "chat" not in prep.descriptions
    small_talk = [q for q in prep.train + prep.val + prep.test if q.text.startswith("hello small talk")]
    assert small_talk and all(q.needs_no_tool for q in small_talk)


def test_training_width_leaves_room_for_also_fits_so_rows_have_equal_width() -> None:
    import random  # noqa: PLC0415

    from toolicorn.data.candidates import draw_candidates  # noqa: PLC0415

    parts = data_parts(n_tools=5, n_queries=50, direct=(), n_direct_queries=0)
    assert prepared(parts=parts).training_width(8) == 4  # pool of 5 minus the request's own tool
    parts["train"][0]["also_fits"] = ["t1"]  # request of t0 that t1 fits as well
    prep = prepared(parts=parts)
    n = prep.training_width(8)
    assert n == 3
    rng = random.Random(0)
    for q in prep.train:
        for p_missing in (0.0, 1.0):
            drawn = draw_candidates(
                prep.item(q, prep.train_pool), prep.train_pool, n, rng, direct=(), p_missing=p_missing, n_hard=3
            )
            assert len(drawn.ordered) == n
