"""The candidate sampler: one procedure for training, validation and test sets."""

import random

import pytest

from toolicorn.config.train import SamplingConfig
from toolicorn.data.candidates import Candidates, Catalog, Item, draw_candidates, random_prefix, stable_order
from toolicorn.data.sampling import Row, training_row
from toolicorn.errors import DatasetError

POOL = [f"t{i}" for i in range(10)]
DESCRIPTIONS = {t: (f"d{t[1:]}", f"d{t[1:]}-variant") for t in POOL} | {"chat": ("c",), "write": ("w",)}
NAMES = {t: f"tool_{t[1:]}" for t in POOL}


def item(*tool_ids: str, hard: tuple[str, ...] = (), avoid: frozenset[str] = frozenset()) -> Item:
    return Item("q", tool_ids, hard, avoid)


def draw(it: Item, n: int = 8, seed: int = 0, *, p_missing: float = 0.0, n_hard: int = 3) -> Candidates:
    return draw_candidates(it, POOL, n, random.Random(seed), direct=(), p_missing=p_missing, n_hard=n_hard)


def row(
    it: Item,
    n: int = 5,
    seed: int = 0,
    *,
    direct: tuple[str, ...] = (),
    p_missing: float = 0.0,
) -> Row:
    settings = SamplingConfig(p_missing=p_missing, n_hard=3)
    catalog = Catalog(DESCRIPTIONS, NAMES, direct)
    return training_row(it, random.Random(seed), pool=POOL, n=n, catalog=catalog, settings=settings)


def test_correct_tool_first_then_distinct_wrong_tools() -> None:
    drawn = draw(item("t3"))
    assert drawn.ordered[0] == "t3" and len(set(drawn.ordered)) == 8
    assert drawn.fits == {"t3"} and drawn.kind == "tool"


def test_no_tool_request_has_nothing_that_fits() -> None:
    drawn = draw(item())
    assert drawn.kind == "no_tool" and not drawn.fits and len(drawn.ordered) == 8


def test_missing_tool_and_its_also_fits_stay_out() -> None:
    for seed in range(30):
        drawn = draw(item("t3", avoid=frozenset({"t4"})), n=6, seed=seed, p_missing=1.0)
        assert drawn.kind == "missing" and drawn.removed == "t3" and not drawn.fits
        assert not {"t3", "t4"} & set(drawn.ordered)


def test_also_fits_are_never_wrong_candidates() -> None:
    for seed in range(30):
        drawn = draw(item("t3", hard=("t1", "t5"), avoid=frozenset({"t1", "t2"})), n=6, seed=seed)
        assert not {"t1", "t2"} & set(drawn.ordered)


@pytest.mark.parametrize("n_hard", [0, 1, 3])
def test_hard_negatives_come_right_after_the_correct_tool(n_hard: int) -> None:
    drawn = draw(item("t3", hard=("t1", "t2", "t4", "t5")), n_hard=n_hard)
    assert set(drawn.ordered[1 : 1 + n_hard]) <= {"t1", "t2", "t4", "t5"}


def test_lists_are_nested_over_n() -> None:
    for seed in range(10):
        short = draw(item("t3", hard=("t1",)), n=4, seed=seed)
        long = draw(item("t3", hard=("t1",)), n=9, seed=seed)
        assert long.ordered[:4] == short.ordered and long.fits == short.fits


def test_random_prefix_does_not_depend_on_the_length() -> None:
    a = random_prefix(POOL, 3, random.Random(1), exclude={"t0"})
    b = random_prefix(POOL, 9, random.Random(1), exclude={"t0"})
    assert b[:3] == a and "t0" not in b and len(b) == 9


def test_direct_answer_tools_come_on_top_and_are_never_removed() -> None:
    for seed in range(30):
        r = row(item("t3"), n=6, seed=seed, p_missing=1.0, direct=("chat", "write"))
        assert len(r.candidates) == 8 and {"chat", "write"} <= set(r.tool_ids) and not r.fits
        r = row(item("chat"), n=6, seed=seed, p_missing=1.0, direct=("chat", "write"))
        assert [r.tool_ids[i] for i in r.fits] == ["chat"]


def test_a_direct_answer_tool_in_also_fits_is_a_second_right_answer() -> None:
    r = row(item("chat", avoid=frozenset({"write"})), n=6, direct=("chat", "write"))
    assert sorted(r.tool_ids[i] for i in r.fits) == ["chat", "write"]


def test_training_rows_show_every_tool_with_its_name() -> None:
    assert all(c.startswith("tool_") for s in range(20) for c in row(item("t0"), seed=s).candidates)


def test_too_many_tools_or_too_small_a_pool_raise() -> None:
    with pytest.raises(DatasetError, match="needs 5 tools"):
        row(item(*POOL[:5]), n=5)
    with pytest.raises(DatasetError, match="pool too small"):
        row(item("t0", avoid=frozenset(POOL[1:])), n=4)


def test_stable_order_is_fixed_and_not_the_draw_order() -> None:
    tools = [f"t{i}" for i in range(8)]
    assert stable_order("q", tools) == stable_order("q", list(reversed(tools)))
    assert any(stable_order(f"q{i}", tools)[0] != "t0" for i in range(5))
