"""Train one deck-conditioned neural policy by self-play in RoyaleGym.

This does *not* send any input to real gameplay, BlueStacks or an account.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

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


@contextmanager
def run_lock(save_dir):
    """Exclusive sibling lock; never steal a lock after an uncertain crash."""
    from .diagnostics import RunError
    save = Path(save_dir).resolve()
    save.parent.mkdir(parents=True, exist_ok=True)
    lock = save.parent / ("." + save.name + ".royale-lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RunError(f"Run is locked: {lock}. Inspect the owner before removing a stale lock.") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def train(cfg: TrainingConfig, *, resume: bool = False) -> None:
    with run_lock(cfg.save_dir):
        _train_locked(cfg, resume=resume)


def _train_locked(cfg: TrainingConfig, *, resume: bool = False) -> None:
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
    effective_seed = result.get("effective_seed", cfg.seed)
    if type(effective_seed) is not int or not 0 <= effective_seed < 2**32:
        raise ValueError("Invalid seed stored in checkpoint")
    random.seed(effective_seed)
    try:
        import numpy as np
        np.random.seed(effective_seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(effective_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(effective_seed)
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
        learner_args = cfg.learner_args()
        learner_args["seed"] = effective_seed
        learner = Learner(build_env, resume=resume, **learner_args)
        learner.learn()
        learner.save(str(save / "final_model"))
    finally:
        if prior_env is None:
            os.environ.pop(FACTORY_CONFIG_ENV, None)
        else:
            os.environ[FACTORY_CONFIG_ENV] = prior_env
