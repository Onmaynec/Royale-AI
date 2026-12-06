"""Validated training configuration, free of third-party runtime imports."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    random_deck_fraction: float = 0.65
    n_envs: int = 4
    opponent: str = "self"
    device: str = "auto"
    trunk_channels: int = 32
    trunk_blocks: int = 2
    steps_per_update: int = 2048
    ppo_minibatch_size: int = 256
    ppo_epochs: int = 2
    policy_lr: float = 0.0002
    critic_lr: float = 0.0002
    ppo_ent_coef: float = 0.01
    checkpoint_every: int = 25_000
    timestep_limit: int = 50_000
    decision_ms: int = 500
    save_dir: str = "runs/universal_v020"
    curated_decks: str = "configs/decks.json"
    seed: int = 42
    viewer: bool = False

    def __post_init__(self) -> None:
        integers = ("n_envs", "trunk_channels", "trunk_blocks", "steps_per_update",
                    "ppo_minibatch_size", "ppo_epochs", "checkpoint_every",
                    "timestep_limit", "decision_ms", "seed")
        for key in integers:
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        for key in ("random_deck_fraction", "policy_lr", "critic_lr", "ppo_ent_coef"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        for key in ("opponent", "device", "save_dir", "curated_decks"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"{key} must be a string")
        if type(self.viewer) is not bool or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid viewer or seed (0..2**32-1)")
        if not 0 <= self.random_deck_fraction <= 1:
            raise ValueError("random_deck_fraction must be within [0,1]")
        if self.n_envs < 1 or self.n_envs > 128:
            raise ValueError("n_envs must be within [1,128]")
        if self.opponent not in {"self", "random", "noop"}:
            raise ValueError("opponent must be one of self/random/noop")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto/cpu/cuda")
        for key in ("trunk_channels", "trunk_blocks", "steps_per_update", "ppo_minibatch_size",
                    "ppo_epochs", "checkpoint_every", "timestep_limit", "decision_ms"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.steps_per_update % self.ppo_minibatch_size:
            raise ValueError("steps_per_update must be divisible by ppo_minibatch_size")
        if self.decision_ms % 50:
            raise ValueError("decision_ms must be a multiple of 50 (sim tick)")
        if self.ppo_ent_coef < 0 or self.policy_lr <= 0 or self.critic_lr <= 0:
            raise ValueError("Invalid loss coefficient / learning rate")
        if not self.save_dir.strip() or not self.curated_decks.strip():
            raise ValueError("paths cannot be empty")

    @classmethod
    def load(cls, file: str | Path) -> "TrainingConfig":
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Config must contain a JSON object")
        fields = set(cls.__dataclass_fields__)
        unknown = set(data) - fields
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def learner_args(self) -> dict:
        return {
            "n_envs": self.n_envs,
            "seed": self.seed,
            "opponent": self.opponent,
            "device": self.device,
            "trunk_channels": self.trunk_channels,
            "trunk_blocks": self.trunk_blocks,
            "steps_per_update": self.steps_per_update,
            "ppo_batch_size": self.steps_per_update,
            "ppo_minibatch_size": self.ppo_minibatch_size,
            "ppo_epochs": self.ppo_epochs,
            "policy_lr": self.policy_lr,
            "critic_lr": self.critic_lr,
            "ppo_ent_coef": self.ppo_ent_coef,
            "checkpoint_every": self.checkpoint_every,
            "timestep_limit": self.timestep_limit,
            "save_dir": self.save_dir,
            "viser": self.viewer,
            "log_to_wandb": False,
        }
