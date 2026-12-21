"""Turning candidate rows into logits and fit targets."""

import logging
import time
from collections.abc import Callable, Sequence

import torch
from torch import nn

from toolicorn.data.sampling import Row
from toolicorn.model.scorer import Scorer

logger = logging.getLogger(__name__)

Progress = Callable[[int, int, float], None]  # (pairs done, pairs in total, seconds so far)
_PROGRESS_STEPS = 10


def fit_targets(rows: Sequence[Row], n_candidates: int) -> torch.Tensor:
    """Targets (rows x candidates, bool): candidate k fits row i."""
    targets = torch.zeros(len(rows), n_candidates, dtype=torch.bool)
    for i, row in enumerate(rows):
        targets[i, list(row.fits)] = True
    return targets


def direct_mask(scorer: Scorer, rows: Sequence[Row]) -> torch.Tensor | None:
    """Mask (rows x candidates): the candidate is one of the scorer's direct-answer tools (None if it has none).

    Candidates are recognised by their text (in evaluation always "name: description"). Only used for diagnostics.
    """
    texts = scorer.direct_texts()
    if not texts:
        return None
    return torch.tensor([[t in texts for t in row.candidates] for row in rows], dtype=torch.bool)


def score_rows(scorer: Scorer, rows: Sequence[Row]) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits and targets (rows x candidates) of a batch of rows, keeping the graph (training)."""
    logits = scorer.logits([r.query for r in rows], [r.candidates for r in rows])
    return logits, fit_targets(rows, logits.shape[1]).to(logits.device)


@torch.no_grad()
def collect_logits(scorer: Scorer, rows: Sequence[Row], batch_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits and targets of all rows, on CPU. All rows must have the same number of candidates."""
    if isinstance(scorer, nn.Module):
        scorer.eval()
    logits, targets = [], []
    for start in range(0, len(rows), batch_size):
        z, t = score_rows(scorer, rows[start : start + batch_size])
        logits.append(z.float().cpu())
        targets.append(t.cpu())
    return torch.cat(logits), torch.cat(targets)


@torch.no_grad()
def score_pairs(
    scorer: Scorer, pairs: Sequence[tuple[str, str]], *, per_call: int = 128, progress: Progress | None = None
) -> dict[tuple[str, str], float]:
    """The logit of every distinct (request text, tool text) pair, each scored once.

    Pairs are sorted by length before batching: a batch is padded to its longest pair, so similar lengths waste
    little compute. per_call pairs go into one model call: big enough for the GPU, small enough for its memory.

    Args:
        scorer: the scorer.
        pairs: the pairs (duplicates are scored once).
        per_call: pairs per model call.
        progress: called about ten times with (done, total, seconds).

    Returns:
        pair -> logit.
    """
    if isinstance(scorer, nn.Module):
        scorer.eval()
    unique = sorted(set(pairs), key=lambda p: len(p[0]) + len(p[1]))
    out: dict[tuple[str, str], float] = {}
    start_time, step = time.perf_counter(), max(1, len(unique) // _PROGRESS_STEPS)
    for start in range(0, len(unique), per_call):
        part = unique[start : start + per_call]
        z = scorer.logits([q for q, _ in part], [[t] for _, t in part]).float().cpu().view(-1)
        out.update(zip(part, z.tolist(), strict=True))
        done = min(start + per_call, len(unique))
        if progress and (done // step != (done - len(part)) // step or done == len(unique)):
            progress(done, len(unique), time.perf_counter() - start_time)
    return out
