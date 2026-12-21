"""Tools and request files -> the prepared data: pools, hard negatives, unseen tools.

The same inputs and settings always give the same result, so validation and recalibration rebuild exactly the
validation requests of a router from its training_info.json (also the ones held out of the training requests).
"""

import logging
import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from toolicorn.config import seeds
from toolicorn.config.constants import HARD_NEGATIVES_FILE, REQUEST_FILES, TOOLS_FILE, VAL_HOLDOUT_SHARE
from toolicorn.config.train import DataConfig, DataSource
from toolicorn.data.candidates import Catalog, Item
from toolicorn.data.dataset import (
    Role,
    cap_requests_per_tool,
    check_requests,
    fingerprint,
    load_hard_negatives,
    load_requests,
    load_tools,
    untrained_tools,
    with_direct_tools,
    without_direct,
)
from toolicorn.data.schema import HardNegatives, Query
from toolicorn.errors import ConfigError
from toolicorn.model.tools import Tool, tool_text

logger = logging.getLogger(__name__)

_FEW_UNSEEN = 5  # fewer unseen tools than this are too few to measure


@dataclass(frozen=True, slots=True)
class Prepared:
    """Tools and requests ready for training and evaluation, with the candidate pools and hard negatives."""

    descriptions: Mapping[str, tuple[str, ...]]
    names: Mapping[str, str]
    train: tuple[Query, ...]
    val: tuple[Query, ...]
    test: tuple[Query, ...]
    train_pool: tuple[str, ...]  # wrong candidates in training (without the unseen tools)
    eval_pool: tuple[str, ...]  # wrong candidates in validation and test (all real tools)
    mined: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # request text -> hard negatives
    direct: tuple[str, ...] = ()  # direct-answer tools: in every candidate set, not in the pools
    unseen: tuple[str, ...] = ()  # tools held out of training (DataConfig.unseen_tool_share)

    def item(self, query: Query, pool: Collection[str]) -> Item:
        """A request ready for candidate drawing.

        hard: the mined hard negatives (most similar first) and the request's own candidates that are in pool;
        avoid: the request's also_fits (other tools that do the job as well): never wrong candidates.
        """
        avoid = query.also_fits
        hard = [
            t
            for t in dict.fromkeys([*self.mined.get(query.text, ()), *query.candidates])
            if t in pool and t not in avoid
        ]
        return Item(query.text, query.tool_ids, tuple(hard), avoid)

    @property
    def catalog(self) -> Catalog:
        """Descriptions, names and direct-answer tools, for drawing training rows."""
        return Catalog(self.descriptions, self.names, self.direct)

    def text_of(self, tool_id: str) -> str:
        """What the encoder reads for a tool in evaluation: "name: canonical description"."""
        return tool_text(self.names.get(tool_id, ""), self.descriptions[tool_id][0])

    def direct_tools(self) -> list[Tool]:
        """The direct-answer tools as the router stores them."""
        return [Tool.direct_answer(self.names.get(t) or t, self.descriptions[t][0]) for t in self.direct]

    def direct_share(self) -> float:
        """Share of the training requests whose answer is a direct-answer tool (0 without training requests)."""
        if not self.train:
            return 0.0
        return sum(q.tool_id in self.direct for q in self.train) / len(self.train)

    def training_width(self, n_candidates: int) -> int:
        """Real candidates per training row: n_candidates, but at most what every row can fill.

        A row's wrong candidates never include its own tools or its also_fits, so with few tools a row can run out
        of candidates; all rows of a batch must have the same width. With many tools this is n_candidates.
        """
        pool = set(self.train_pool)
        own = max((len((set(q.tool_ids) | q.also_fits) & pool) for q in self.train), default=0)
        return max(1, min(n_candidates, len(pool) - max(own, 1)))


def prepare(
    tools: Sequence[Tool],
    settings: DataConfig,
    requests: Mapping[Role, Sequence[Query]],
    *,
    seed: int = 0,
    hard_negatives: HardNegatives | None = None,
    unseen: Sequence[str] | None = None,
) -> Prepared:
    """Check the requests against the tools and build the pools.

    Args:
        tools: the tools, with a router's direct-answer tools (see with_direct_tools).
        settings: unseen tools, caps and direct answers.
        requests: the request lists by role. Without "val", VAL_HOLDOUT_SHARE of the training requests are held
            out for validation; "test" is scored by validate.
        seed: training seed: the hold-out, max_queries_per_tool and max_queries samples depend on it.
        hard_negatives: the output of `toolicorn mine`.
        unseen: the unseen tools of a trained router (default: drawn with settings.unseen_tool_share).

    Returns:
        The prepared data.

    Raises:
        DatasetError: unknown tool ids in the requests, or a request in two files (see check_requests).
        ConfigError: unseen_tool_share leaves no training tool.
    """
    train, val, test = (tuple(requests.get(role, ())) for role in ("train", "val", "test"))
    if not settings.use_direct:
        dropped = {t.tool_id for t in tools if t.is_direct}
        tools = tuple(t for t in tools if not t.is_direct)
        train, val, test = (without_direct(qs, dropped) for qs in (train, val, test))
    direct_ids = tuple(sorted(t.tool_id for t in tools if t.is_direct))
    check_requests(tools, {"train": train, "val": val, "test": test})
    descriptions = {t.tool_id: t.descriptions for t in tools}
    if train and not val:
        train, val = (tuple(part) for part in _hold_out(list(train), seed))
    real = sorted(t for t in descriptions if t not in direct_ids)
    unseen_ids = tuple(unseen) if unseen is not None else _draw_unseen(val, real, settings)
    kept = [q for q in train if not set(q.tool_ids) & set(unseen_ids)]
    kept = cap_requests_per_tool(kept, settings.max_queries_per_tool, direct=direct_ids, seed=seed)
    train = tuple(_training_sample(kept, settings, seed=seed))
    if train and (never := untrained_tools(train, [*val, *test], [*direct_ids, *unseen_ids])):
        logger.warning(
            "%d tools of the validation / test requests have no training requests (their rows measure tools the "
            "router was not trained on), e.g. %s",
            len(never),
            ", ".join(never[:5]),
        )
    logger.info(
        "%d tools (%d direct-answer: %s); train %d, val %d, test %d requests",
        len(descriptions),
        len(direct_ids),
        ", ".join(direct_ids) or "-",
        len(train),
        len(val),
        len(test),
    )
    mined = _mined(hard_negatives, [*train, *val, *test])
    return Prepared(
        descriptions=descriptions,
        names={t.tool_id: t.name for t in tools},
        train=tuple(train),
        val=tuple(val),
        test=tuple(test),
        train_pool=tuple(t for t in real if t not in set(unseen_ids)),
        eval_pool=tuple(real),
        mined=mined,
        direct=direct_ids,
        unseen=unseen_ids,
    )


def _hold_out(train: list[Query], seed: int) -> tuple[list[Query], list[Query]]:
    """No validation requests: VAL_HOLDOUT_SHARE of the training requests at random (fixed by seed)."""
    n = max(1, round(len(train) * VAL_HOLDOUT_SHARE))
    held = set(random.Random(seed + seeds.VAL_HOLDOUT).sample(range(len(train)), n))
    logger.warning(
        "no validation requests: %d of the %d training requests are held out for validation; the best epoch and the "
        "calibration are fitted on them",
        len(held),
        len(train),
    )
    return [q for i, q in enumerate(train) if i not in held], [q for i, q in enumerate(train) if i in held]


def _draw_unseen(val: Sequence[Query], real: Sequence[str], settings: DataConfig) -> tuple[str, ...]:
    """The tools held out of training: a share of the real tools that have validation requests."""
    if not settings.unseen_tool_share:
        return ()
    eligible = sorted({t for q in val for t in q.tool_ids if t in set(real)})
    n = round(len(eligible) * settings.unseen_tool_share)
    if n >= len(real):
        msg = f"unseen_tool_share={settings.unseen_tool_share} leaves no tool to train on"
        raise ConfigError(msg)
    if n < _FEW_UNSEEN:
        logger.warning("only %d unseen tools (of %d with validation requests): too few to measure", n, len(eligible))
    unseen = tuple(sorted(random.Random(settings.unseen_seed).sample(eligible, n)))
    logger.info("%d unseen tools: no training requests, never a wrong candidate in training", len(unseen))
    return unseen


def _training_sample(train: list[Query], settings: DataConfig, *, seed: int) -> list[Query]:
    """max_queries: a sample of the training requests; validation stays unchanged."""
    if settings.max_queries and settings.max_queries < len(train):
        logger.info("max_queries=%d: training on a sample, validation unchanged", settings.max_queries)
        return random.Random(seed + seeds.SINGLE_SAMPLE).sample(train, settings.max_queries)
    return train


def _mined(hard_negatives: HardNegatives | None, queries: Sequence[Query]) -> dict[str, tuple[str, ...]]:
    if hard_negatives is None:
        logger.info("no hard negatives: only the requests' own candidates and random wrong tools")
        return {}
    mined = dict(hard_negatives.negatives)
    logger.info("hard negatives: %d/%d requests covered", sum(q.text in mined for q in queries), len(queries))
    return mined


def load_prepared(
    settings: DataConfig,
    *,
    seed: int = 0,
    direct: Sequence[Tool] = (),
    test: DataSource | None = None,
    load_train: bool = True,
    unseen: Sequence[str] | None = None,
) -> Prepared:
    """Load the tools, requests and hard negatives a DataConfig names, and prepare them.

    Args:
        settings: the data settings.
        seed: the training seed (hold-out and samples).
        direct: a router's direct-answer tools; those the tools do not list are added (see with_direct_tools).
        test: test requests to load too.
        load_train: False skips the training requests when the validation requests are given (validate,
            recalibrate); they are needed when the validation requests were held out of them.
        unseen: the unseen tools of a trained router (default: drawn with settings.unseen_tool_share).
    """
    if settings.tools is None:
        msg = "no tools: give tools (a tools file, a Hub spec or tool records)"
        raise ConfigError(msg)
    tools = load_tools(settings.tools, revision=settings.revision)
    if settings.use_direct:
        tools = with_direct_tools(tools, direct)
    sources: dict[Role, DataSource | None] = {
        "train": settings.train if load_train or settings.val is None else None,
        "val": settings.val,
        "test": test,
    }
    requests = {
        role: load_requests(s, role, revision=settings.revision) for role, s in sources.items() if s is not None
    }
    hard = load_hard_negatives(settings.hard_negatives) if settings.hard_negatives else None
    if hard is not None and hard.data_fingerprint:
        current = fingerprint(settings.tools, TOOLS_FILE, revision=settings.revision)
        if current and current != hard.data_fingerprint:
            logger.warning(
                "the hard negatives were mined for other tools (fingerprint %s, now %s): run `toolicorn mine` again",
                hard.data_fingerprint,
                current,
            )
    return prepare(tools, settings, requests, seed=seed, hard_negatives=hard, unseen=unseen)


def data_fingerprints(settings: DataConfig) -> dict[str, str | None]:
    """Fingerprints of the tools, request files and hard negatives a DataConfig uses (stored with every router)."""
    revision = settings.revision
    return {
        "tools": fingerprint(settings.tools, TOOLS_FILE, revision=revision),
        "train": fingerprint(settings.train, REQUEST_FILES["train"], revision=revision),
        "val": fingerprint(settings.val, REQUEST_FILES["val"], revision=revision),
        "hard_negatives": fingerprint(settings.hard_negatives, HARD_NEGATIVES_FILE),
    }


def check_fingerprints(stored: Mapping[str, Any] | None, current: Mapping[str, str | None]) -> list[str]:
    """Warnings when the data differs from what a router was trained on (its evaluation rows then differ)."""
    if not stored:
        return ["the router has no data fingerprints: cannot check that the data is unchanged"]
    return [
        f"{name} changed since this router was trained (fingerprint {old} -> {current.get(name)}): evaluation rows "
        "differ, results are not comparable with earlier ones"
        for name, old in stored.items()
        if old and current.get(name) and old != current.get(name)
    ]
