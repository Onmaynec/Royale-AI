"""Factory for real, external calibrated RoyaleSim battles via RoyaleGym."""
from __future__ import annotations

from .config import TrainingConfig
from .decks import load_decks, make_universal_mutator


def make_training_env(config: TrainingConfig, *, state_mutator=None):
    try:
        from royalegym import (
            ClashParallelEnv, RustEngine, SpatialObsBuilder, TileActionParser,
            CombinedReward, CrownReward, TowerHPReward, WinLossReward,
            GameOverCondition,
        )
    except ImportError as exc:
        raise RuntimeError(
            'RoyaleGym not installed. Install Python 3.12 and run: pip install "royalegym[all]"'
        ) from exc
    return ClashParallelEnv(
        RustEngine(),
        state_mutator=state_mutator if state_mutator is not None else make_universal_mutator(
            load_decks(config.curated_decks), config.random_deck_fraction
        ),
        obs_builder=SpatialObsBuilder(),
        action_parser=TileActionParser(),
        reward_fn=CombinedReward([
            (WinLossReward(), 1.0),
            (CrownReward(), 0.2),
            (TowerHPReward(), 0.1),
        ]),
        termination_cond=GameOverCondition(),
        truncation_cond=None,
        decision_ms=config.decision_ms,
    )
