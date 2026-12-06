"""Короткая интеграционная проверка на CPU без телефона и пользовательских весов."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from royale_ai.training.arena import evaluate
from royale_ai.training.benchmark import verify
from royale_ai.training.config import TrainingConfig
from royale_ai.training.diagnostics import latest_checkpoint, validate_checkpoint
from royale_ai.training.preserve import preserve_checkpoints
from royale_ai.training.run import train


def main():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        cfg = TrainingConfig(n_envs=1, opponent="random", device="cpu",
                             trunk_channels=16, trunk_blocks=1, steps_per_update=128,
                             ppo_minibatch_size=64, ppo_epochs=1, timestep_limit=128,
                             checkpoint_every=128, seed=42, save_dir=str(root / "run"),
                             curated_decks=str(ROOT / "configs/decks.json"))
        train(cfg)
        run = Path(cfg.save_dir)
        assert json.loads((run / "config.json").read_text())["master_seed"] == 42
        train(replace(cfg, timestep_limit=256), resume=True)
        checkpoint, manifest = latest_checkpoint(run)
        assert not validate_checkpoint(checkpoint, manifest)
        assert manifest["cumulative_timesteps"] >= 256
        assert manifest["identity"]["master_seed"] == 42
        assert verify(42)["deterministic"]
        assert preserve_checkpoints(run, root / "archive")["source_untouched"]
        report = evaluate(run, "random", pairs=1, greedy=False,
                          factory_config=run / "environment_factory_config.json",
                          output=root / "arena.json")
        assert report["evaluation"]["games"] == 2
        print("CPU integration smoke: OK")


if __name__ == "__main__":
    main()
