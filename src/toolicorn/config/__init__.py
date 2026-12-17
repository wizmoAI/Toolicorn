"""Settings: dataclasses for every command, constants, paths and environment variables.

constants.py   default repos, models and thresholds
env.py         the environment variables Toolicorn reads and the folders derived from them
seeds.py       the seeding scheme
eval.py        EvalProtocol: how validation and test rows are built
train.py       TrainConfig and its groups
validate.py    ValidateConfig
mine.py        MineConfig
commands.py    RecalibrateConfig; the settings of the other commands (command line only, not exported here)
"""

from toolicorn.config.commands import RecalibrateConfig
from toolicorn.config.env import run_dir, toolicorn_home
from toolicorn.config.eval import EvalOverrides, EvalProtocol
from toolicorn.config.mine import MineConfig
from toolicorn.config.train import (
    CalibrationConfig,
    DataConfig,
    LossConfig,
    OptimConfig,
    SamplingConfig,
    TrainConfig,
    config_of_router,
)
from toolicorn.config.validate import ValidateConfig

__all__ = [
    "CalibrationConfig",
    "DataConfig",
    "EvalOverrides",
    "EvalProtocol",
    "LossConfig",
    "MineConfig",
    "OptimConfig",
    "RecalibrateConfig",
    "SamplingConfig",
    "TrainConfig",
    "ValidateConfig",
    "config_of_router",
    "run_dir",
    "toolicorn_home",
]
