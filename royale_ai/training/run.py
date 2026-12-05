"""Train one deck-conditioned neural policy by self-play in RoyaleGym.

This does *not* send any input to real gameplay, BlueStacks or an account.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from .config import TrainingConfig
from .factory import FACTORY_CONFIG_ENV, build_env


def plan_training(config_path: str | Path, *, steps: int | None = None,
                  device: str | None = None) -> TrainingConfig:
    cfg = TrainingConfig.load(config_path)
    if steps is not None:
        cfg = replace(cfg, timestep_limit=steps)
    if device is not None:
        cfg = replace(cfg, device=device)
    # Eagerly validate decks before launching workers / costly model loading.
    from .decks import load_decks
    load_decks(cfg.curated_decks)
    return cfg


def train(cfg: TrainingConfig, *, resume: bool = False) -> None:
    from .recovery import preflight
    result = preflight(cfg, resume=resume)
    print(json.dumps({'training_preflight': result}, indent=2))
    try:
        from royalelearn import Learner
    except ImportError as exc:
        raise RuntimeError('RoyaleLearn not installed. Run: pip install "royalegym[all]"') from exc

    # Best-effort RNG initialization for reproducible research; multi-process
    # and GPU training still require independent rerun verification.
    import random
    random.seed(cfg.seed)
    try:
        import numpy as np
        np.random.seed(cfg.seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
    except ImportError:
        pass

    # Keep a config record next to all generated checkpoints. The environment
    # factory is top-level and pickleable for spawning worker processes on Windows.
    save = Path(cfg.save_dir).resolve()
    save.mkdir(parents=True, exist_ok=True)

    # All env workers need the same paths even if Windows starts fresh interpreters.
    # Save a complete snapshot instead of relying on a process-local closure.
    decks = Path(cfg.curated_decks).resolve()
    if not decks.is_file():
        raise FileNotFoundError(f"Deck list not found: {decks}")
    factory_cfg = replace(cfg, curated_decks=str(decks), save_dir=str(save))
    factory_config_path = save / "environment_factory_config.json"
    temp_path = save / f".environment_factory_config.{os.getpid()}.tmp"
    temp_path.write_text(json.dumps(asdict(factory_cfg), indent=2), encoding="utf-8")
    temp_path.replace(factory_config_path)

    # Never overwrite older training metadata or checkpoint files on resume.
    experiment_file = save / "experiment.json"
    if not experiment_file.exists():
        experiment_file.write_text(
            json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                        "configuration": asdict(cfg),
                        "engine": "RoyaleGym/RoyaleSim (external dependency)",
                        "scope": "offline simulator only"}, indent=2),
            encoding="utf-8",
        )

    # RoyaleLearn requires an importable *top-level function* (not partial,
    # closures or lambdas). The factory loads the snapshot in every worker.
    prior_env = os.environ.get(FACTORY_CONFIG_ENV)
    os.environ[FACTORY_CONFIG_ENV] = str(factory_config_path)
    try:
        # RoyaleLearn's resume=True loads the FULL checkpoint (optimizers,
        # schedules, RNG and ladder), not only actor weights. Preflight above
        # ensures the user explicitly opts in and requests a higher total.
        learner = Learner(build_env, resume=resume, **cfg.learner_args())
        learner.learn()
        learner.save(str(save / "final_model"))
    finally:
        if prior_env is None:
            os.environ.pop(FACTORY_CONFIG_ENV, None)
        else:
            os.environ[FACTORY_CONFIG_ENV] = prior_env
