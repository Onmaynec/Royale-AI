"""Stable, importable environment factory used by RoyaleLearn workers.

RoyaleLearn resolves the callable by its dotted module path, so unlike
functools.partial this factory works when environments are rebuilt on Windows.
The active experiment is an explicit JSON snapshot, inherited by workers as an
absolute path through ROYALE_AI_ENV_CONFIG.
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import TrainingConfig
from .engine import make_training_env

FACTORY_CONFIG_ENV = "ROYALE_AI_ENV_CONFIG"


def get_factory_config() -> TrainingConfig:
    """Load the immutable-on-disk configuration snapshot for this training run."""
    config_path = os.environ.get(FACTORY_CONFIG_ENV)
    if not config_path:
        raise RuntimeError(
            f"{FACTORY_CONFIG_ENV} is not set. Start training through "
            "'python main.py train --config configs/train.json' instead of "
            "calling build_env() directly."
        )
    path = Path(config_path)
    if not path.is_absolute():
        raise RuntimeError(f"{FACTORY_CONFIG_ENV} must be an absolute path: {path}")
    from .artifacts import load_snapshot
    return load_snapshot(path)


def build_env():
    """Required zero-argument, module-level RoyaleLearn environment function."""
    return make_training_env(get_factory_config())
