"""The training loop learns: a trivially separable task ends far above chance (a broken loop fails here)."""

from pathlib import Path

from tests.support import PairScorer, prepared
from toolicorn.config import seeds
from toolicorn.config.eval import EvalProtocol
from toolicorn.config.train import DataConfig, SamplingConfig, TrainConfig
from toolicorn.data.sampling import fixed_rows
from toolicorn.evaluation.metrics import evaluate
from toolicorn.training.trainer import fit

WORDS = [f"w{i}" for i in range(12)]


def test_the_loop_learns_which_tool_fits(tmp_path: Path) -> None:
    tools = [{"tool_id": w, "name": "", "descriptions": [f"tool for {w}"]} for w in WORDS]
    train = [{"query": f"{w} request {k}", "tool_id": w} for w in WORDS for k in range(24)]
    val = [{"query": f"{w} request {k}", "tool_id": w} for w in WORDS for k in range(24, 30)]
    prep = prepared(DataConfig(), parts={"tools": tools, "train": train, "val": val})
    cfg = TrainConfig(
        epochs=6, lr=0.05, batch_size=16, out=str(tmp_path), sampling=SamplingConfig(n_candidates=6, p_missing=0.0)
    )
    model = PairScorer(WORDS, [f"{w}: tool for {w}" for w in WORDS])  # a tool without a name is read with its id
    rows = fixed_rows(prep, prep.val, EvalProtocol(n_candidates=6, p_missing=0.0), seed_offset=seeds.VALIDATION_ROWS)
    before = evaluate(model, rows)["rank_acc"]
    items = [prep.item(q, set(prep.train_pool)) for q in prep.train]
    result = fit(model, items, rows, prep, cfg)  # type: ignore[arg-type]
    after = evaluate(result.model, rows)["rank_acc"]
    assert before < 0.5 and after > 0.95
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
