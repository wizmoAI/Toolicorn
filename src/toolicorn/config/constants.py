"""Shared constants. No dependencies."""

from typing import Final

# File names of a dataset (what `toolicorn dataset` writes; the default file of an `owner/name` Hub spec)
TOOLS_FILE: Final = "tools.json"
REQUEST_FILES: Final = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}
HARD_NEGATIVES_FILE: Final = "hard_negatives.json"

# Training without validation requests: this share of the training requests is held out for validation
VAL_HOLDOUT_SHARE: Final = 0.1

# Files of a router folder
CONFIG_FILE: Final = "toolicorn_config.json"  # calibration and direct-answer tools
TRAINING_INFO_FILE: Final = "training_info.json"  # settings, history and data fingerprints

# Default embedding model for hard-negative mining
EMBED_MODEL: Final = "BAAI/bge-m3"

# Threshold cost rule: a wrong tool call costs this many missed calls (training and recalibration)
DEFAULT_WRONG_TOOL_COST: Final = 1.5

# Cost rule: weigh the calibration rows as if this share of requests needed no tool
DEFAULT_NONE_SHARE: Final = 0.15

# Tools with this category are direct-answer tools: offered with every tool set, never held out
DIRECT_ANSWER_CATEGORY: Final = "direct_answer"
