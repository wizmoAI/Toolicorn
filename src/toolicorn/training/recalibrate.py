"""Recalibrate a trained router: fit its calibration and threshold again, the weights stay as they are.

The confidence depends on how many tools are offered and how often none fits, and the right threshold on what a
wrong call costs. So recalibrate on your own requests (and setting) without retraining:

    toolicorn calibrate --router <r> --tools my_tools.json --val my_requests.jsonl --n-candidates 20 --out my_router
"""

import json
import logging
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from toolicorn.config import seeds
from toolicorn.config.base import make_config
from toolicorn.config.commands import RecalibrateConfig
from toolicorn.config.constants import TRAINING_INFO_FILE
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import TrainConfig, stored_source
from toolicorn.data.sampling import fixed_rows
from toolicorn.errors import ConfigError, DatasetError, RouterFormatError
from toolicorn.evaluation.metrics import Metrics, calibrated_metrics, format_metrics, threshold_table
from toolicorn.evaluation.scoring import collect_logits, direct_mask
from toolicorn.hub import looks_local
from toolicorn.jsonfile import read_json_object
from toolicorn.model.decision import ThresholdRule
from toolicorn.model.router import Toolicorn
from toolicorn.training.calibration import calibrate_logits
from toolicorn.validation.router_data import load_router_data
from toolicorn.validation.summary import table

logger = logging.getLogger(__name__)

TABLE_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


THRESHOLD_COLUMNS = (
    ("acc", "acc"),
    ("missed_call", "missed"),
    ("wrong_tool", "wrong"),
    ("false_call", "false"),
    ("no_tool_recall", "recall"),
)


@dataclass(frozen=True)
class RecalibrationResult:
    """The recalibrated router and what the calibration was fitted on."""

    model: Toolicorn
    target: Path  # where it was saved
    source: str  # which requests the calibration was fitted on
    n_rows: int
    protocol: EvalProtocol
    rule: ThresholdRule
    before: Metrics
    after: Metrics
    thresholds: dict[float, Metrics]  # what other thresholds would do on these rows

    def summary(self) -> str:
        """What `toolicorn calibrate` prints: before / after and what other thresholds would do."""
        chosen = self.model.threshold
        rows = {f"{t:.2f}" + (" <- chosen" if t == chosen else ""): (None, m) for t, m in self.thresholds.items()}
        return "\n".join(
            [
                f"calibrated on {self.n_rows} rows from {self.source}; {self.protocol.describe()}",
                f"threshold rule: {self.rule.describe()}",
                f"before: {format_metrics(self.before)}",
                f"after:  {format_metrics(self.after)}",
                "what other thresholds would do on these rows",
                "(missed / wrong: rows where a tool fits; false / recall: rows where nothing fits):",
                *table(rows, THRESHOLD_COLUMNS, label="threshold"),
                f"saved to {self.target} (per call: router.decide(query, tools, threshold=...))",
            ]
        )


def _rule(cfg: RecalibrateConfig, train_cfg: TrainConfig) -> ThresholdRule:
    own = train_cfg.calibration
    threshold = cfg.threshold
    if threshold is None and cfg.val is None and cfg.max_wrong_call is None:
        threshold = own.threshold  # the router's own rows and rule: a fixed threshold stays fixed
    return ThresholdRule(
        threshold=threshold,
        max_wrong_call=cfg.max_wrong_call,
        wrong_tool_cost=cfg.wrong_tool_cost,
        none_share=cfg.none_share,
    )


def _threshold_table(
    model: Toolicorn, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None
) -> dict[float, Metrics]:
    p, conf = model.probabilities(logits), model.decision_confidence(logits)
    thresholds = sorted({*TABLE_THRESHOLDS, model.threshold})
    return threshold_table(p, targets, conf, thresholds, mask)


def _target(cfg: RecalibrateConfig, router_dir: Path) -> Path:
    if cfg.in_place:
        if not looks_local(cfg.router):
            msg = f"{cfg.router} is a Hugging Face repo: give out (a folder for the recalibrated copy)"
            raise ConfigError(msg)
        return router_dir
    if cfg.out is None:
        msg = "give out or in_place"
        raise ConfigError(msg)
    target = Path(cfg.out).expanduser()
    shutil.copytree(router_dir, target, dirs_exist_ok=True)
    return target


def _update_info(target: Path, cfg: RecalibrateConfig, result: dict[str, Any], decision_m: int) -> None:
    info_path = target / TRAINING_INFO_FILE
    info: dict[str, Any] = read_json_object(info_path, error=RouterFormatError) if info_path.exists() else {}
    info.update({"val_after": result["after"], "recalibrated": True, "calibration": result["calibration"]})
    config = info.get("config", {}).get("calibration")
    if config is not None and cfg.val is None:  # the router's own rows: its settings change with it
        config["decision_m"] = decision_m
        config["threshold"] = result["calibration"]["rule"]["threshold"]
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def recalibrate(
    router: str | Path | RecalibrateConfig | None = None,
    /,
    config: RecalibrateConfig | None = None,
    *,
    model: Toolicorn | None = None,
    **overrides: Any,  # noqa: ANN401 - any RecalibrateConfig field
) -> RecalibrationResult:
    """Fit the calibration (temperature, bias, decision calibration) and the threshold of a router again.

        recalibrate("runs/r/router", tools="my_tools.json", val="my_requests.jsonl", out="runs/r2")

    Args:
        router: the router (folder or Hub repo id), or the whole RecalibrateConfig.
        config: which router, which requests (its own validation requests, or yours), your setting (n_candidates,
            p_missing), the threshold rule, and where to write the result; with neither, router is required.
        model: the loaded router (default: loaded from config.router).
        **overrides: fields that replace those of config.

    Returns:
        The recalibrated router, saved to config.out (or in place), and the numbers before and after.
    """
    if isinstance(router, RecalibrateConfig):
        config, router = router, None
    if router is not None:
        overrides = {"router": str(router), **overrides}
    config = make_config(RecalibrateConfig, config, overrides)
    data = load_router_data(
        config.router,
        tools=config.tools,
        val=config.val,
        hard_negatives=config.hard_negatives,
        use_direct=config.use_direct,
    )  # the data is loaded and checked before the model
    router_dir, train_cfg, prep = data.router_dir, data.train_cfg, data.prep
    model = model or Toolicorn.from_pretrained(router_dir, device=config.device)
    model.use_direct = train_cfg.data.use_direct
    protocol = replace(
        train_cfg.eval,
        n_candidates=config.n_candidates or train_cfg.eval.n_candidates,
        p_missing=train_cfg.eval.p_missing if config.p_missing is None else config.p_missing,
    )
    queries = prep.val
    if not queries:
        msg = "no requests to calibrate on"
        raise DatasetError(msg)
    source = "the router's validation requests" if config.val is None else str(stored_source(config.val))
    rows = fixed_rows(prep, queries, protocol, seed_offset=seeds.VALIDATION_ROWS)
    rule = _rule(config, train_cfg)
    decision_m = train_cfg.calibration.decision_m if config.decision_m is None else config.decision_m
    logger.info(
        "calibrating on %d rows from %s; %s; decision m=%d; threshold rule: %s",
        len(rows),
        source,
        protocol.describe(),
        decision_m,
        rule.describe(),
    )
    logits, targets = collect_logits(model, rows)  # scored once: before, the fit, after and the threshold table
    mask = direct_mask(model, rows)
    before = calibrated_metrics(model.calibration, logits, targets, mask)
    model.calibration = calibrate_logits(
        logits, targets, top_k=train_cfg.calibration.top_k, decision_m=decision_m, rule=rule
    )
    after = calibrated_metrics(model.calibration, logits, targets, mask)
    target = _target(config, router_dir)
    model.save_pretrained(target)
    summary = {
        "after": after,
        "calibration": {
            "val": stored_source(config.val),
            "rows": len(rows),
            "protocol": protocol.to_dict(),
            "rule": asdict(rule),
            "decision_m": decision_m,
            "threshold": model.threshold,
        },
    }
    _update_info(target, config, summary, decision_m)
    logger.info("saved to %s", target)
    return RecalibrationResult(
        model=model,
        target=target,
        source=source,
        n_rows=len(rows),
        protocol=protocol,
        rule=rule,
        before=before,
        after=after,
        thresholds=_threshold_table(model, logits, targets, mask),
    )
