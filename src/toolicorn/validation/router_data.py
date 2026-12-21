"""A trained router's data: its training settings, tools and the requests to score (test, or its validation)."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from toolicorn.config.constants import TRAINING_INFO_FILE
from toolicorn.config.env import report_dir
from toolicorn.config.train import DataConfig, DataSource, TrainConfig, config_of_router, is_in_memory
from toolicorn.data.dataset import Role, load_requests
from toolicorn.data.prepare import Prepared, check_fingerprints, data_fingerprints, load_prepared
from toolicorn.errors import ConfigError, DatasetError, RouterFormatError, ToolicornError
from toolicorn.hub import looks_local, resolve_dir
from toolicorn.jsonfile import read_json_object
from toolicorn.model.router import read_router_config, stored_direct_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouterData:
    """What validating or recalibrating a router needs."""

    router_dir: Path
    train_cfg: TrainConfig
    prep: Prepared
    data_warnings: list[str]
    report_dir: Path  # where reports about this router are written
    info: dict[str, Any]  # its training_info.json (empty without one)


def router_info(router_dir: Path) -> dict[str, Any]:
    """A router's training_info.json, or {} if it has none."""
    path = router_dir / TRAINING_INFO_FILE
    return read_json_object(path, error=RouterFormatError) if path.exists() else {}


def _settings(
    data: DataConfig,
    router_dir: Path,
    *,
    tools: DataSource | None,
    test: DataSource | None,
    val: DataSource | None,
    hard_negatives: str | None,
    use_direct: bool | None,
) -> DataConfig:
    """What to load: the given tools and requests, or the router's own tools and validation requests."""
    own_tools = tools is None
    if use_direct is None:
        use_direct = bool(read_router_config(router_dir).get("use_direct", True))  # recalibration may change it
    settings = replace(
        data,
        tools=data.tools if own_tools else tools,
        hard_negatives=hard_negatives if hard_negatives or not own_tools else data.hard_negatives,
        use_direct=use_direct,
    )
    if test is not None or val is not None:
        return replace(settings, train=None, val=val)
    own = data.train if data.val is None else data.val  # validation requests held out of the training ones, or given
    if own is None or is_in_memory(own) or is_in_memory(data.tools):
        msg = "the router was trained on data in memory: give the requests to score (test= / val=) and tools="
        raise ConfigError(msg)
    return settings


def load_router_data(
    router: str,
    *,
    tools: DataSource | None = None,
    test: DataSource | None = None,
    val: DataSource | None = None,
    hard_negatives: str | None = None,
    use_direct: bool | None = None,
) -> RouterData:
    """The router's folder, settings and the requests to score, with warnings if its data changed.

    Args:
        router: router folder or Hugging Face repo id.
        tools: the tools of the given requests (default: the router's training tools).
        test: test requests (validate).
        val: requests to calibrate on (recalibrate). Without test and val: the router's own validation requests,
            rebuilt exactly (also when they were held out of its training requests).
        hard_negatives: hard negatives for the given requests (default: the training ones, with the training tools).
        use_direct: offer the direct-answer tools (default: as the router does).

    Returns:
        The router's data.

    Raises:
        ConfigError: no training_info.json and no tools or requests given, or the router's own validation requests
            are needed but were records in memory.
        DatasetError: a test request is also a training or validation request of the router.
    """
    router_dir = resolve_dir(router, repo_type="model")
    info = router_info(router_dir)
    train_cfg = config_of_router(router_dir)
    if train_cfg is None:
        if tools is None or (test is None and val is None):
            msg = f"{router_dir} has no {TRAINING_INFO_FILE}: give tools and the requests to score"
            raise ConfigError(msg)
        train_cfg = TrainConfig()
    elif tools is None and is_in_memory(train_cfg.data.tools):
        msg = "the router was trained on tools in memory: give tools= too"
        raise ConfigError(msg)
    settings = _settings(
        train_cfg.data,
        router_dir,
        tools=tools,
        test=test,
        val=val,
        hard_negatives=hard_negatives,
        use_direct=use_direct,
    )
    warnings: list[str] = []
    if tools is None:
        warnings = check_fingerprints(info.get("fingerprints"), data_fingerprints(settings))
        for warning in warnings:
            logger.warning(warning)
    prep = load_prepared(
        settings,
        seed=train_cfg.seed,
        direct=stored_direct_tools(router_dir) if settings.use_direct else (),
        test=test,
        load_train=settings.val is None,
        unseen=info.get("unseen_tools") or (),
    )
    if test is not None:
        _warn_untrained(info, prep)
        if tools is None:
            _check_no_leak(train_cfg.data, prep)
    return RouterData(
        router_dir=router_dir,
        train_cfg=replace(train_cfg, data=settings),
        prep=prep,
        data_warnings=warnings,
        report_dir=report_dir(router, router_dir, is_local=looks_local(router) or Path(router).expanduser().is_dir()),
        info=info,
    )


def _check_no_leak(data: DataConfig, prep: Prepared) -> None:
    """A test request must not be a training or validation request of the router (when those can be loaded)."""
    seen: set[str] = set()
    own: tuple[tuple[Role, DataSource | None], ...] = (("train", data.train), ("val", data.val))
    for role, source in own:
        if source is None or is_in_memory(source):
            continue
        try:
            seen |= {q.text for q in load_requests(source, role, revision=data.revision)}
        except ToolicornError as e:  # not reachable here: nothing to compare with
            logger.info("the router's %s requests cannot be loaded (%s): not checked against the test", role, e)
    leaked = [q.text for q in prep.test if q.text in seen]
    if leaked:
        msg = f"{len(leaked)} test requests are training or validation requests of the router, e.g. {leaked[0][:60]!r}"
        raise DatasetError(msg)


def _warn_untrained(info: dict[str, Any], prep: Prepared) -> None:
    trained = set(info.get("trained_tools") or ())
    if not trained:
        return
    never = sorted({t for q in prep.test for t in q.tool_ids} - trained - set(prep.direct) - set(prep.unseen))
    if never:
        logger.warning(
            "%d tools of the test requests had no training requests (their rows measure tools the router was not "
            "trained on), e.g. %s",
            len(never),
            ", ".join(never[:5]),
        )
