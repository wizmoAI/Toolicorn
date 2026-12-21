"""The rows a model scores: training rows (candidates drawn again every epoch) and fixed evaluation rows.

A Row is what the model scores: the request, the texts of the offered tools, the positions that fit (empty: none
fits; several: also_fits) and the offered tool ids. "No tool" is not a candidate: it is the
decision when no candidate is likely enough. Which tools are offered is decided in toolicorn.data.candidates.
"""

import logging
import random
from collections.abc import Collection, Sequence
from typing import NamedTuple

from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import SamplingConfig
from toolicorn.data.candidates import Catalog, Entry, Item, draw_candidates, entries_for
from toolicorn.data.prepare import Prepared
from toolicorn.data.schema import Query
from toolicorn.errors import DatasetError
from toolicorn.model.tools import tool_text

logger = logging.getLogger(__name__)


class Row(NamedTuple):
    """One scored row."""

    query: str
    candidates: tuple[str, ...]  # what the encoder reads per offered tool
    fits: tuple[int, ...]  # positions of the fitting candidates (empty: nothing fits)
    tool_ids: tuple[str, ...]  # the offered tools, same order as candidates


def build_row(query: str, offered: Sequence[str], fits: Collection[str], texts: Sequence[str]) -> Row:
    """A row from the offered tool ids (in their final order) and the text the encoder reads for each."""
    positions = tuple(i for i, t in enumerate(offered) if t in fits)
    return Row(query, tuple(texts), positions, tuple(offered))


def training_row(
    item: Item, rng: random.Random, *, pool: Sequence[str], n: int, catalog: Catalog, settings: SamplingConfig
) -> Row:
    """A training row: n real tools plus the direct-answer tools, shuffled.

    Each tool is shown as "name: description" with a random one of its descriptions.

    Raises:
        DatasetError: the request needs n or more tools, or the pool has fewer than n usable tools.
    """
    if len(item.tool_ids) >= n:
        msg = f"request {item.query[:60]!r} needs {len(item.tool_ids)} tools, but only {n} candidates are offered"
        raise DatasetError(msg)
    drawn = draw_candidates(
        item, pool, n, rng, direct=catalog.direct, p_missing=settings.p_missing, n_hard=settings.n_hard
    )
    if len(drawn.ordered) < n:
        msg = f"pool too small: {len(drawn.ordered)} usable tools for {n} candidates"
        raise DatasetError(msg)
    offered = [*drawn.ordered, *catalog.direct]
    rng.shuffle(offered)
    texts = [tool_text(catalog.names.get(t, ""), rng.choice(catalog.descriptions[t])) for t in offered]
    return build_row(item.query, offered, drawn.fits, texts)


def evaluation_rows(prep: Prepared, entries: Sequence[Entry], n: int) -> list[Row]:
    """Rows to score from candidate lists: the first n real tools plus the direct-answer tools.

    All rows of a batch need the same width. If some request cannot be offered n tools (a small tool set: a request
    whose tool is removed needs n wrong ones), every row offers as many as all requests can, with a warning.
    """
    available = min((len(e.ordered) for e in entries), default=n)
    if available < n:
        logger.warning(
            "only %d tools can be offered with every request (%d wanted, %d tools in the pool): rows use %d",
            available,
            n,
            len(prep.eval_pool),
            available,
        )
        n = available
    rows = []
    for e in entries:
        offered = e.offered(n, prep.direct)
        rows.append(build_row(e.query, offered, e.fits, [prep.text_of(t) for t in offered]))
    return rows


def fixed_rows(prep: Prepared, queries: Sequence[Query], protocol: EvalProtocol, *, seed_offset: int) -> list[Row]:
    """Deterministic evaluation rows of requests (canonical descriptions, names always shown)."""
    n = min(protocol.n_candidates, len(prep.eval_pool))
    return evaluation_rows(prep, entries_for(prep, queries, protocol, seed_offset=seed_offset), n)
