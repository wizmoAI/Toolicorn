"""Device selection and GPU memory."""

import gc

import torch


def pick_device() -> str:
    """The fastest available device: cuda, then mps (Apple), then cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str) -> str:
    """A device setting as torch understands it: "auto" becomes pick_device(), anything else stays."""
    return pick_device() if device == "auto" else device


def free_memory() -> None:
    """Return cached GPU memory to the system (no-op on CPU)."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
