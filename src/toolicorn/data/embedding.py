"""Text embeddings with a Hugging Face encoder (hard-negative mining)."""

import logging
from collections.abc import Sequence
from typing import Protocol

import torch
from torch.nn import functional
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from toolicorn.config.mine import Pooling
from toolicorn.device import pick_device

logger = logging.getLogger(__name__)

_PROGRESS_EVERY = 50  # batches


class TextEmbedder(Protocol):
    """Texts -> normalised vectors (toolicorn.data.embedding.Embedder, or a stand-in in tests)."""

    def embed(self, texts: Sequence[str], *, label: str = "texts") -> torch.Tensor:
        """One normalised vector per text."""
        ...


class Embedder:
    """An embedding model: texts -> normalised vectors (cosine similarity = dot product)."""

    def __init__(
        self,
        model_name: str,
        *,
        pooling: Pooling = "cls",
        batch_size: int = 64,
        max_length: int = 256,
        device: str | None = None,
    ) -> None:
        """Load the model (float16 on a GPU, float32 on CPU)."""
        self.device = device or pick_device()
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
        self.model: PreTrainedModel = AutoModel.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.model_name = model_name
        self.pooling: Pooling = pooling
        self.batch_size = batch_size
        self.max_length = max_length

    @torch.no_grad()
    def embed(self, texts: Sequence[str], *, label: str = "texts") -> torch.Tensor:
        """Normalised embeddings (len(texts) x hidden size, on CPU). Sorted by length for less padding."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = torch.empty(len(texts), self.model.config.hidden_size)
        for n_batch, start in enumerate(range(0, len(texts), self.batch_size)):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer(
                [texts[j] for j in idx],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            out[idx] = functional.normalize(pool(hidden, batch["attention_mask"], self.pooling).float(), dim=-1).cpu()
            if n_batch % _PROGRESS_EVERY == 0:
                logger.debug("  %s: %d/%d", label, min(start + self.batch_size, len(texts)), len(texts))
        return out


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: Pooling) -> torch.Tensor:
    """One vector per text: the [CLS] vector (BGE models) or the mean over the real tokens (e5, gte, ...)."""
    if pooling == "cls":
        return hidden[:, 0]
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
