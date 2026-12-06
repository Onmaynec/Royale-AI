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
from royale_ai.training.artifacts import build_bundle, verify_bundle, restore_bundle, load_snapshot
from royale_ai.training.research import evaluate_league, FrozenActor, DistributionTrace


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
        # Freeze the full run, transfer to a different absolute directory, resume.
        bundle, restored = root / "bundle", root / "new machine" / "restored"
        saved = build_bundle(run, bundle)
        assert restore_bundle(bundle, restored)["state_digest"] == saved["latest_state_digest"]
        assert verify_bundle(bundle) == saved
        train(replace(load_snapshot(restored / "environment_factory_config.json"), timestep_limit=384), resume=True)
        assert latest_checkpoint(restored)[1]["cumulative_timesteps"] >= 384
        assert verify_bundle(bundle) == saved
        assert len(list((restored / "research/history").glob("*.started.json"))) == 3
        # Diagnostic decoder must produce exactly native Bot decisions for the
        # same seed/observation stream. The environment is read only here.
        from royalelearn import Learner
        from royale_ai.training.engine import make_training_env
        actor = FrozenActor(run / "final_model")
        env = make_training_env(cfg)
        try:
            obs, _ = env.reset(seed=731)
            observation = obs["blue"]
            for mode in ("argmax", "stochastic"):
                native = Learner.load_policy(str(run / "final_model"), greedy=(mode == "argmax"))
                diagnostic = actor.player(mode, 0, DistributionTrace())
                for _ in range(5):
                    assert diagnostic(observation) == native(observation)
        finally:
            env.close()
        # One seed is intentionally smoke-only, with both sides and both modes.
        suite = json.loads((ROOT / "configs/evaluation.json").read_text())
        suite.update(seeds=suite["seeds"][:1], opponents=["defend"])
        (root / "evaluation_decks.json").write_bytes((ROOT / "configs/evaluation_decks.json").read_bytes())
        suite_file = root / "suite.json"
        suite_file.write_text(json.dumps(suite))
        league = evaluate_league(run, run / "environment_factory_config.json", suite_file,
                                 root / "league.json", references=(restored,))
        assert len(league["results"]) == 4
        assert all(r["evaluation"]["games"] == 2 and r["distribution"]["calls"] > 0
                   and not r["evaluation"]["a_demonstrably_better"] for r in league["results"])
        print("CPU integration smoke: OK")


if __name__ == "__main__":
    main()
