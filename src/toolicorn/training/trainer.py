"""Training a router from tools and request files (the formats are described in toolicorn.data.schema).

    from toolicorn import train
    router = train(tools="tools.json", train="train.jsonl", val="val.jsonl", data={"unseen_tool_share": 0.1})

Command line (same settings):

    toolicorn train --tools tools.json --train train.jsonl --val val.jsonl --unseen-tool-share 0.1
"""

import contextlib
import json
import logging
import math
import platform
import random
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, TypedDict

import torch
from transformers import get_linear_schedule_with_warmup, set_seed

from toolicorn.config import seeds
from toolicorn.config.base import make_config
from toolicorn.config.constants import TRAINING_INFO_FILE
from toolicorn.config.env import run_dir
from toolicorn.config.train import TrainConfig, stored_config
from toolicorn.data.candidates import Item
from toolicorn.data.prepare import Prepared, data_fingerprints, load_prepared
from toolicorn.data.sampling import Row, fixed_rows, training_row
from toolicorn.device import free_memory, resolve_device
from toolicorn.errors import ConfigError, DatasetError, TrainingError
from toolicorn.evaluation.metrics import Metrics, calibrated_metrics, evaluate, format_metrics
from toolicorn.evaluation.scoring import collect_logits, direct_mask, score_rows
from toolicorn.hub import dataset_commit, publish, resolve_dir
from toolicorn.model.calibration import Calibration
from toolicorn.model.router import Toolicorn, stored_direct_tools
from toolicorn.training.calibration import calibrate_logits, threshold_rule
from toolicorn.training.losses import loss_parts

logger = logging.getLogger(__name__)

Precision = Literal["bf16", "fp16", "fp32"]
_COMMIT_LENGTH = 40  # a git commit sha: already pinned
CHECKPOINT_FILE = "checkpoint.pt"  # in the run folder, with save_checkpoints
EMPTY_CACHE_EVERY = 50  # steps, with OptimConfig.empty_cache
EVAL_BATCH_FACTOR = 2  # evaluation batches are this many times the training batch (no gradients)


class EpochStats(TypedDict, total=False):
    """One epoch of training_info["epochs"]."""

    epoch: int  # counted from 0, as in the log
    val: Metrics  # uncalibrated validation metrics
    train_loss: float
    minutes_total: float
    kept: bool  # this epoch's weights are the router's (lowest validation nll)


class TrainingInfo(TypedDict, total=False):
    """Content of training_info.json, stored with every router."""

    environment: dict[str, Any]
    config: dict[str, Any]
    n_candidates_used: int
    epochs: list[EpochStats]
    val_before: Metrics
    val_after: Metrics
    val_by_tools: dict[str, Metrics]  # with unseen tools: validation after calibration, seen and unseen apart
    n_train: int
    n_val: int
    val_held_out: bool  # no validation requests were given: they were held out of the training requests
    train_direct_share: float
    unseen_tools: list[str]
    trained_tools: list[str]  # the tools with training requests (validate warns about test tools outside them)
    fingerprints: dict[str, str | None]
    recalibrated: bool
    calibration: dict[str, Any]


@dataclass
class FitResult:
    """The trained model (with the best epoch's weights) and one entry per epoch."""

    model: Toolicorn
    history: list[EpochStats] = field(default_factory=list)


@dataclass
class _EpochState:
    """What stays the same from step to step and epoch to epoch."""

    rng: random.Random
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    clock: "_Clock"
    precision: Precision = "fp32"
    scaler: torch.amp.GradScaler | None = None  # float16 only: scales the loss so small gradients do not vanish


@dataclass
class _Clock:
    start: float
    steps_done: int = 0
    steps_total: int = 0

    def seconds_per_step(self) -> float:
        return (time.perf_counter() - self.start) / max(1, self.steps_done)

    def minutes(self) -> float:
        return (time.perf_counter() - self.start) / 60


def _precision(model: Toolicorn, cfg: TrainConfig) -> Precision:
    """bfloat16 on GPUs that support it, float16 (with loss scaling) on older CUDA GPUs (T4, V100), else float32."""
    if not cfg.optim.mixed_precision or model.device.type != "cuda":
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def _autocast(precision: Precision) -> contextlib.AbstractContextManager[Any]:
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def _batches(items: list[Item], batch_size: int) -> Iterator[list[Item]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _training_rows(batch: Sequence[Item], prep: Prepared, cfg: TrainConfig, rng: random.Random) -> list[Row]:
    """Rows for one step: the candidates are drawn again every epoch."""
    n = prep.training_width(cfg.sampling.n_candidates)
    return [
        training_row(item, rng, pool=prep.train_pool, n=n, catalog=prep.catalog, settings=cfg.sampling)
        for item in batch
    ]


def _train_epoch(
    model: Toolicorn, items: list[Item], prep: Prepared, cfg: TrainConfig, state: _EpochState, epoch: int
) -> float:
    """One pass over the training requests; returns the mean training loss."""
    rng, optimizer, scheduler, clock = state.rng, state.optimizer, state.scheduler, state.clock
    model.train()
    rng.shuffle(items)
    steps_per_epoch = math.ceil(len(items) / cfg.batch_size)
    window: dict[str, float] = {}  # the last log_every steps
    total_loss = 0.0
    for step, batch in enumerate(_batches(items, cfg.batch_size), 1):
        with _autocast(state.precision):
            logits, targets = score_rows(model, _training_rows(batch, prep, cfg, rng))
            loss = loss_parts(logits.float(), targets, cfg.loss)
        optimizer.zero_grad()
        if state.scaler is None:
            loss.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optimizer.step()
        else:
            state.scaler.scale(loss.total).backward()
            state.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            state.scaler.step(optimizer)
            state.scaler.update()
        scheduler.step()

        clock.steps_done += 1
        total_loss += loss.total.item()
        for name, value in {"loss": loss.total.item(), **loss.parts}.items():
            window[name] = window.get(name, 0.0) + value
        if cfg.optim.empty_cache and step % EMPTY_CACHE_EVERY == 0:
            free_memory()
        if step % cfg.optim.log_every == 0 or step == 1:
            n_window = 1 if step == 1 else cfg.optim.log_every
            minutes_left = clock.seconds_per_step() * (clock.steps_total - clock.steps_done) / 60
            logger.info(
                "  epoch %d step %d/%d: %s | epoch avg %.3f  (%.2fs/step, ~%.0f min left)",
                epoch,
                step,
                steps_per_epoch,
                ", ".join(f"{k} {v / n_window:.3f}" for k, v in window.items()),
                total_loss / step,
                clock.seconds_per_step(),
                minutes_left,
            )
            window = {}
    return total_loss / max(1, steps_per_epoch)


def fit(
    model: Toolicorn,
    items: Sequence[Item],
    val_rows: list[Row],
    prep: Prepared,
    cfg: TrainConfig,
    *,
    checkpoint: Path | None = None,
) -> FitResult:
    """The training loop. Candidates are drawn again every epoch; the epoch with the lowest validation loss is kept.

    Args:
        model: the router to train (changed in place).
        items: the training requests.
        val_rows: fixed validation rows, so every epoch is scored on the same candidates.
        prep: the prepared data (descriptions, names, pools, direct-answer tools).
        cfg: the training settings.
        checkpoint: where to write a checkpoint after every epoch (cfg.save_checkpoints) and resume from
            (cfg.resume).

    Returns:
        The model with the best epoch's weights and the history.

    Raises:
        ConfigError: there are no training requests or no validation rows.
        TrainingError: the validation loss is NaN in every epoch.
    """
    if not items or not val_rows:
        msg = f"training needs training requests and validation rows (got {len(items)} and {len(val_rows)})"
        raise ConfigError(msg)
    rng = random.Random(cfg.seed)
    model.calibration = Calibration()
    model.direct = prep.direct_tools()
    model.use_direct = cfg.data.use_direct
    shuffled = list(items)
    steps_total = cfg.epochs * math.ceil(len(shuffled) / cfg.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.optim.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.optim.warmup * steps_total), steps_total)
    n_shown = prep.training_width(cfg.sampling.n_candidates)
    logger.info(
        "training: %d epoch(s), %d requests x %d candidates per step (%d tools + %d direct), bce_weight=%s",
        cfg.epochs,
        cfg.batch_size,
        n_shown + len(prep.direct),
        n_shown,
        len(prep.direct),
        cfg.loss.bce_weight,
    )
    precision = _precision(model, cfg)
    logger.info("precision: %s", precision)
    state = _EpochState(
        rng=rng,
        optimizer=optimizer,
        scheduler=scheduler,
        precision=precision,
        scaler=torch.amp.GradScaler("cuda") if precision == "fp16" else None,
        clock=_Clock(start=time.perf_counter(), steps_total=steps_total),
    )
    eval_batch = EVAL_BATCH_FACTOR * cfg.batch_size
    history: list[EpochStats] = []
    best_nll, best_state = math.inf, None
    progress = _Progress(items=items, shuffled=shuffled, history=history, best_nll=best_nll, best_state=best_state)
    first_epoch = 0
    if checkpoint is not None and cfg.resume and checkpoint.exists():
        first_epoch = _load_checkpoint(checkpoint, model, state, progress)
        best_nll, best_state = progress.best_nll, progress.best_state
        logger.info("resumed from %s after epoch %d", checkpoint, first_epoch - 1)
    for epoch in range(first_epoch, cfg.epochs):
        train_loss = _train_epoch(model, shuffled, prep, cfg, state, epoch)
        stats: EpochStats = {"epoch": epoch, "val": evaluate(model, val_rows, eval_batch)}
        logger.info("epoch %d: val %s", epoch, format_metrics(stats["val"]))
        nll = stats["val"]["nll"]
        kept = not math.isnan(nll) and nll < best_nll
        if math.isnan(nll):
            logger.warning("epoch %d: validation loss is NaN, its weights are not kept", epoch)
        if kept:
            best_nll = nll
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            for earlier in history:
                earlier["kept"] = False
        history.append(
            {**stats, "train_loss": train_loss, "minutes_total": round(state.clock.minutes(), 1), "kept": kept}
        )
        if checkpoint is not None and cfg.save_checkpoints:
            progress.best_nll, progress.best_state = best_nll, best_state
            _save_checkpoint(checkpoint, epoch, model, state, progress)
    if best_state is None:
        msg = "the validation loss was NaN in every epoch: lower the learning rate or check the data"
        raise TrainingError(msg)
    model.load_state_dict(best_state)
    return FitResult(model, history)


@dataclass
class _Progress:
    """How far a run is: the current order of the requests, the history and the best epoch so far."""

    items: Sequence[Item]  # in their original order
    shuffled: list[Item]
    history: list[EpochStats]
    best_nll: float = math.inf
    best_state: dict[str, torch.Tensor] | None = None


def _save_checkpoint(path: Path, epoch: int, model: Toolicorn, state: _EpochState, progress: _Progress) -> None:
    """Everything needed to continue after this epoch (written to a temporary file first, then renamed)."""
    position = {id(item): i for i, item in enumerate(progress.items)}
    content = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "scheduler": state.scheduler.state_dict(),
        "scaler": state.scaler.state_dict() if state.scaler else None,
        "rng": state.rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "order": [position[id(item)] for item in progress.shuffled],
        "history": progress.history,
        "best_nll": progress.best_nll,
        "best_state": progress.best_state,
        "steps_done": state.clock.steps_done,
    }
    partial = path.with_suffix(".tmp")
    torch.save(content, partial)
    partial.replace(path)
    logger.info("checkpoint after epoch %d: %s", epoch, path)


def _load_checkpoint(path: Path, model: Toolicorn, state: _EpochState, progress: _Progress) -> int:
    """Restore a checkpoint into the model, state and progress; returns the next epoch."""
    content = torch.load(path, map_location="cpu", weights_only=False)  # our own file: rng states and history
    model.load_state_dict(content["model"])
    state.optimizer.load_state_dict(content["optimizer"])
    state.scheduler.load_state_dict(content["scheduler"])
    if state.scaler is not None and content["scaler"] is not None:
        state.scaler.load_state_dict(content["scaler"])
    state.rng.setstate(content["rng"])
    torch.set_rng_state(content["torch_rng"])
    progress.shuffled[:] = [progress.items[i] for i in content["order"]]
    progress.history[:] = content["history"]
    progress.best_nll, progress.best_state = float(content["best_nll"]), content["best_state"]
    state.clock.steps_done = content["steps_done"]
    return int(content["epoch"]) + 1


def _missing_data_message(missing: list[str]) -> str:
    """The error for train() without tools or training requests: what is missing and how to give it."""
    return (
        f"train() needs your data, but {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. "
        "Toolicorn has no built-in dataset.\n"
        '  Python: train(tools="tools.json", train="train.jsonl", val="validation.jsonl", ...)\n'
        "  CLI:    toolicorn train --tools tools.json --train train.jsonl --val validation.jsonl\n"
        'Each can be a local file, a Hub file ("owner/name/train.jsonl") or a list of records. '
        "`toolicorn dataset` writes these files from your tools and requests."
    )


def _pin_dataset(cfg: TrainConfig) -> TrainConfig:
    """Hub data is pinned to its current commit, so the stored settings load exactly these files later."""
    data = cfg.data
    if not isinstance(data.tools, str) or (data.revision and len(data.revision) == _COMMIT_LENGTH):
        return cfg
    commit = dataset_commit(data.tools, revision=data.revision)
    if commit is None:
        return cfg
    logger.info("dataset pinned to commit %s", commit)
    return replace(cfg, data=replace(data, revision=commit))


DATA_INPUTS = ("tools", "train", "val", "hard_negatives")  # data settings that train() also takes as keywords


def _data_keywords(overrides: dict[str, Any]) -> dict[str, Any]:
    """train(tools=..., train=..., val=...): the data inputs as keywords go into the data group."""
    given = {k: overrides.pop(k) for k in DATA_INPUTS if k in overrides}
    if not given:
        return overrides
    data = overrides.get("data", {})
    if not isinstance(data, Mapping):
        msg = "give the data either as keywords (tools=, train=, val=) or as data=, not both"
        raise ConfigError(msg)
    return {**overrides, "data": {**data, **given}}


def _by_tools(model: Toolicorn, prep: Prepared, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, Metrics]:
    """Validation metrics of the seen and the unseen tools apart (rows of other requests are in neither)."""
    unseen = set(prep.unseen)
    groups = {
        "seen": [i for i, q in enumerate(prep.val) if q.tool_id and q.tool_id not in unseen],
        "unseen": [i for i, q in enumerate(prep.val) if q.tool_id in unseen],
    }
    return {
        name: calibrated_metrics(model.calibration, logits[rows], targets[rows])
        for name, rows in groups.items()
        if rows
    }


def _git_commit() -> str | None:
    """The git commit of the toolicorn source, if it is run from a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def _package_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _environment(device: str, started: datetime) -> dict[str, Any]:
    """Versions, device, start time and duration of a run (stored in training_info.json)."""
    return {
        "python": platform.python_version(),
        "versions": {p: _package_version(p) for p in ("toolicorn", "torch", "transformers", "huggingface_hub")},
        "device": device,
        "started": started.isoformat(timespec="seconds"),
        "minutes": round((datetime.now(timezone.utc) - started).total_seconds() / 60, 1),
        "git_commit": _git_commit(),
    }


def _output_folder(cfg: TrainConfig) -> Path:
    """The run folder: the given one, or a new one under $TOOLICORN_HOME/runs."""
    if cfg.out:
        out = Path(cfg.out).expanduser()
        if (out / "router").exists() and not cfg.overwrite:
            msg = f"{out / 'router'} exists: choose another out, or pass overwrite=True (--overwrite)"
            raise ConfigError(msg)
        out.mkdir(parents=True, exist_ok=True)
        return out
    out = run_dir()
    out.mkdir(parents=True, exist_ok=False)
    return out


MIN_TRAINING_TOOLS = 2  # below: no wrong candidate, nothing to learn
FEW_REQUESTS_PER_TOOL = 10  # below: a warning, the router and its calibration become unreliable


def _check_data_size(prep: Prepared, cfg: TrainConfig) -> None:
    """Too little data: an error where training cannot work, a warning where it works badly.

    Raises:
        DatasetError: fewer than MIN_TRAINING_TOOLS tools to train on.
    """
    pool = set(prep.train_pool)
    if len(pool) < MIN_TRAINING_TOOLS:
        msg = (
            f"{len(pool)} tool(s) to train on (direct-answer and unseen tools not counted): at least "
            f"{MIN_TRAINING_TOOLS} are needed, so that a request has a wrong candidate"
        )
        raise DatasetError(msg)
    if len(pool) < cfg.sampling.n_candidates:
        logger.warning(
            "only %d tools to train on, fewer than n_candidates=%d: rows offer fewer candidates than a router in use",
            len(pool),
            cfg.sampling.n_candidates,
        )
    per_tool = dict.fromkeys(sorted(pool), 0)
    for query in prep.train:
        for tool_id in set(query.tool_ids) & pool:
            per_tool[tool_id] += 1
    few = [f"{t} ({n})" for t, n in per_tool.items() if n < FEW_REQUESTS_PER_TOOL]
    if few:
        logger.warning(
            "%d of %d tools have fewer than %d training requests, e.g. %s: the router and its calibration will be "
            "unreliable for them",
            len(few),
            len(pool),
            FEW_REQUESTS_PER_TOOL,
            ", ".join(few[:5]),
        )


def _initial_model(cfg: TrainConfig, device: str) -> Toolicorn:
    if cfg.init_router:  # fine-tuning: the router's encoder and head as the starting point
        model = Toolicorn.from_pretrained(cfg.init_router, device=device)
        logger.info("fine-tuning router %s (base %s)", cfg.init_router, model.base)
    else:
        model = Toolicorn(cfg.base, cfg.max_length).to(device)
        logger.info("base model %s", cfg.base)
    if cfg.optim.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    return model


def train(
    config: TrainConfig | None = None,
    /,
    **overrides: Any,  # noqa: ANN401 - any TrainConfig field, a dict for a settings group, the data inputs
) -> Toolicorn:
    """Train, calibrate and save a router; returns it (router.path: where it was saved).

        train(tools="tools.json", train="train.jsonl", val="val.jsonl", epochs=1, sampling={"n_candidates": 4})
        train(tools=tool_records, train=df.to_dict("records"))   # data in memory: lists of dicts
        train(TrainConfig(...))

    Args:
        config: the settings to start from (default: TrainConfig()).
        **overrides: fields that replace those of config; a dict changes only the named fields of a group. The data
            inputs tools, train, val and hard_negatives can be given directly (they belong to the data group).

    Returns:
        The router, saved to router.path (<out>/router) with its training_info.json.
    """
    cfg = make_config(TrainConfig, config or TrainConfig(), _data_keywords(dict(overrides)))
    missing = [name for name in ("tools", "train") if getattr(cfg.data, name) is None]
    if missing:
        raise ConfigError(_missing_data_message(missing))
    cfg = _pin_dataset(cfg)
    started = datetime.now(timezone.utc)
    set_seed(cfg.seed)
    # fine-tuning: the router's direct-answer tools stay candidates (and stay in the router), also when the data
    # does not list them
    direct = stored_direct_tools(resolve_dir(cfg.init_router, repo_type="model")) if cfg.init_router else []
    prep = load_prepared(cfg.data, seed=cfg.seed, direct=direct)
    if direct:
        logger.info("fine-tuning: direct-answer tools of %s: %s", cfg.init_router, ", ".join(prep.direct) or "-")
    _check_data_size(prep, cfg)
    train_pool = set(prep.train_pool)
    items = [prep.item(q, train_pool) for q in prep.train]
    logger.info(
        "training rows: K=%d + %d direct-answer tools, p_missing=%s, n_hard=%d; evaluation rows: %s",
        prep.training_width(cfg.sampling.n_candidates),
        len(prep.direct),
        cfg.sampling.p_missing,
        cfg.sampling.n_hard,
        cfg.eval.describe(),
    )
    val_rows = fixed_rows(prep, prep.val, cfg.eval, seed_offset=seeds.VALIDATION_ROWS)

    device = resolve_device(cfg.device)
    logger.info("device: %s", device)
    out = _output_folder(cfg)
    model = _initial_model(cfg, device)
    checkpoint = out / CHECKPOINT_FILE if cfg.save_checkpoints or cfg.resume else None
    result = fit(model, items, val_rows, prep, cfg, checkpoint=checkpoint)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)  # finished: the router folder holds the best weights

    logits, targets = collect_logits(model, val_rows)  # scored once: metrics before and after, and the fit
    mask = direct_mask(model, val_rows)
    before = calibrated_metrics(model.calibration, logits, targets, mask)
    model.calibration = calibrate_logits(
        logits,
        targets,
        top_k=cfg.calibration.top_k,
        decision_m=cfg.calibration.decision_m,
        rule=threshold_rule(cfg.calibration),
    )
    after = calibrated_metrics(model.calibration, logits, targets, mask)
    logger.info("calibration: %s", model.calibration)
    logger.info("  before: %s", format_metrics(before))
    logger.info("  after:  %s", format_metrics(after))
    by_tools = _by_tools(model, prep, logits, targets) if prep.unseen else {}
    for name, found in by_tools.items():
        logger.info("  %s tools: %s", name, format_metrics(found))

    router_dir = model.save_pretrained(out / "router")
    info: TrainingInfo = {
        "config": stored_config(cfg),
        "n_candidates_used": prep.training_width(cfg.sampling.n_candidates),
        "epochs": result.history,
        "val_before": before,
        "val_after": after,
        "n_train": len(prep.train),
        "n_val": len(prep.val),
        "val_held_out": cfg.data.val is None,
        "train_direct_share": prep.direct_share(),
        "unseen_tools": list(prep.unseen),
        "trained_tools": sorted({t for q in prep.train for t in q.tool_ids}),
        "fingerprints": data_fingerprints(cfg.data),
        "environment": _environment(device, started),
    }
    if by_tools:
        info["val_by_tools"] = by_tools
    (router_dir / TRAINING_INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.info("saved router to %s (validate it with `toolicorn validate --router %s`)", router_dir, router_dir)
    if cfg.push_to_hub:
        publish(router_dir, cfg.push_to_hub, private=True)  # the same upload as `toolicorn push`
    model.path = router_dir
    return model
