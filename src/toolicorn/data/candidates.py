"""Which tools are offered with a request: one sampler for training, validation and test sets.

    Item --draw_candidates--> Candidates      one draw of the real tools offered with a request
    Entry                                     evaluation: a request with its candidates in draw order

draw_candidates() picks the real tools offered with a request:

    ordered = [the correct tool(s), hard negatives, random tools]

The direct-answer tools (small talk, writing, ...) come on top in every row: they are ordinary candidates,
always offered and never removed. With p_missing the correct tool of a single-tool request is left out, so that
nothing fits ("missing"). The also_fits of a request (Item.avoid) are never its wrong candidates.

The random tools are a shuffled prefix of the pool: the first n tools are the same whatever the longest list is,
so the K=8 tools of a request are a subset of its K=64 tools (a protocol with more tools only adds tools).

Evaluation (entries_for): every request has its own random generator, seeded by the protocol seed, the row set
(toolicorn.config.seeds) and the request text, so adding, removing and reordering requests never
changes the candidates of another request.
The rows that are scored are built in toolicorn.data.sampling.
"""

import hashlib
import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from toolicorn.config.eval import EvalProtocol
from toolicorn.data.schema import Query

if TYPE_CHECKING:
    from toolicorn.data.prepare import Prepared

Kind = Literal["tool", "direct", "missing", "no_tool"]


class Item(NamedTuple):
    """A request before its candidates are drawn."""

    query: str
    tool_ids: tuple[str, ...]  # the tools that fit: empty for a no-tool request
    hard: tuple[str, ...]  # hard negatives, most similar first
    avoid: frozenset[str]  # never wrong candidates: the request's also_fits


@dataclass(frozen=True, slots=True)
class Catalog:
    """What the encoder can read for every tool."""

    descriptions: Mapping[str, Sequence[str]]  # tool_id -> descriptions (the first is the canonical one)
    names: Mapping[str, str]  # tool_id -> name
    direct: Sequence[str]  # the direct-answer tools: in every row on top of the real tools


@dataclass(frozen=True, slots=True)
class Candidates:
    """The real tools offered with a request (direct-answer tools come on top)."""

    ordered: tuple[str, ...]  # fitting tool(s), hard negatives, random tools; the first n are offered at K=n
    fits: frozenset[str]  # tools that are right answers (also direct-answer tools in also_fits)
    kind: Kind
    removed: str | None  # the correct tool taken out of a "missing" request


def kind_of(tool_ids: tuple[str, ...], *, missing: bool, direct: Collection[str]) -> Kind:
    """What kind of request a row is."""
    if not tool_ids:
        return "no_tool"
    if missing:
        return "missing"
    return "direct" if tool_ids[0] in direct else "tool"


def request_seed(seed: int, text: str) -> str:
    """The seed of a request's candidate draw: the row-set seed and the request text, not its position.

    So inserting, removing or reordering requests never changes another request's candidates.
    """
    return f"{seed}-{hashlib.blake2b(text.encode(), digest_size=8).hexdigest()}"


def random_prefix(pool: Sequence[str], n: int, rng: random.Random, *, exclude: Collection[str]) -> list[str]:
    """The first n tools of a random order of pool (without exclude).

    A partial Fisher-Yates shuffle: the first n entries do not depend on how many more would be drawn.
    """
    available = [t for t in pool if t not in exclude]
    n = min(n, len(available))
    for i in range(n):
        j = rng.randrange(i, len(available))
        available[i], available[j] = available[j], available[i]
    return available[:n]


def draw_candidates(
    item: Item,
    pool: Sequence[str],
    n: int,
    rng: random.Random,
    *,
    direct: Collection[str],
    p_missing: float,
    n_hard: int,
) -> Candidates:
    """The real tools offered with a request.

    Args:
        item: the request.
        pool: tools that can be wrong candidates.
        n: how many real tools to offer (fewer if the pool is too small).
        rng: random source; the result depends only on its state, not on n beyond the prefix rule.
        direct: the direct-answer tools (offered on top, so never drawn here).
        p_missing: chance to leave out the correct tool of a single-tool request.
        n_hard: hard negatives to use at most; the rest of the list is random tools.

    Returns:
        The offered tools, which of them fit, and the kind of request.
    """
    correct = item.tool_ids
    missing = len(correct) == 1 and correct[0] not in direct and rng.random() < p_missing
    fits = set() if missing else set(correct)
    fits |= {t for t in direct if t in item.avoid and t not in correct}  # a direct-answer tool in also_fits
    real = [] if missing else [t for t in correct if t not in direct]
    exclude = set(correct) | set(item.avoid) | set(direct)
    hard = [t for t in dict.fromkeys(item.hard) if t not in exclude]
    rng.shuffle(hard)
    hard = hard[: max(0, min(n_hard, n - len(real)))]  # never more than n tools: all rows of a batch need one width
    rest = random_prefix(pool, n - len(real) - len(hard), rng, exclude=exclude | set(hard))
    return Candidates(
        ordered=tuple(real + hard + rest),
        fits=frozenset(fits),
        kind=kind_of(correct, missing=missing, direct=direct),
        removed=correct[0] if missing else None,
    )


def stable_order(query: str, tool_ids: Sequence[str]) -> list[str]:
    """A fixed pseudo-random order of the offered tools of a request.

    Evaluation rows must not list the correct tool first (ties would favour it), and the order must be the same
    wherever the row is built.
    """

    def key(tool_id: str) -> bytes:
        return hashlib.blake2b(f"{query}\x00{tool_id}".encode(), digest_size=8).digest()

    return sorted(tool_ids, key=key)


@dataclass(frozen=True, slots=True)
class Entry:
    """One request with its candidate list."""

    query: str
    ordered: tuple[str, ...]  # real tools in draw order; the first n are offered at K=n
    fits: frozenset[str]  # tools that are right answers; empty: nothing fits
    kind: Kind
    expected_tool: str | None  # the correct tool of a single-tool request
    removed: str | None  # the correct tool taken out of a "missing" request
    item_id: str | None = None

    def offered(self, n: int, direct: Sequence[str]) -> list[str]:
        """The tools offered at K=n, in a fixed order that does not put the correct tool first."""
        return stable_order(self.query, [*self.ordered[:n], *direct])


def entries_for(
    prep: "Prepared",
    queries: Sequence[Query],
    protocol: EvalProtocol,
    *,
    seed_offset: int,
) -> list[Entry]:
    """Candidate lists of requests, following the evaluation protocol.

    Args:
        prep: the prepared data.
        queries: the requests.
        protocol: candidates per request, p_missing, hard negatives, seed.
        seed_offset: the row set (toolicorn.config.seeds), so validation and test rows differ.

    Returns:
        One entry per request.
    """
    direct = set(prep.direct)
    pool_set = set(prep.eval_pool)
    out = []
    for q in queries:
        rng = random.Random(request_seed(protocol.seed + seed_offset, q.text))
        drawn = draw_candidates(
            prep.item(q, pool_set),
            prep.eval_pool,
            protocol.n_candidates,
            rng,
            direct=direct,
            p_missing=protocol.p_missing,
            n_hard=protocol.n_hard,
        )
        out.append(
            Entry(
                query=q.text,
                ordered=drawn.ordered,
                fits=drawn.fits,
                kind=drawn.kind,
                expected_tool=q.tool_id,
                removed=drawn.removed,
            )
        )
    return out
