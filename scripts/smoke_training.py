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
                                 root / "league.json", references=(restored,), modes=("argmax", "stochastic", "grouped"))
        assert len(league["results"]) == 6
        assert len(league["decoder_comparisons"]) == 4
        assert all(r["direction_supported"] is None for r in league["decoder_comparisons"])
        assert all(r["evaluation"]["games"] == 2 and r["distribution"]["calls"] > 0
                   and not r["evaluation"]["a_demonstrably_better"] for r in league["results"])
        # Real simulator capture + frozen policy reader. Neither modifies a checkpoint.
        from royale_ai.training.observations import capture, evaluate as replay, load_capture
        from royale_ai.training.simulator_audit import audit
        from royale_ai.training.lab import catalogue, select, compare, dashboard
        stored = root / "observations.json"
        config = run / "environment_factory_config.json"
        captured = capture(config, stored, frames=16, seed=731)
        second = root / "observations-repeat.json"
        assert capture(config, second, frames=16, seed=731)["sha256"] == captured["sha256"]
        data, frames = load_capture(stored)
        for mode in ("argmax", "stochastic", "grouped"):
            decisions = replay(stored, run, config, mode=mode)
            assert decisions == replay(stored, run, config, mode=mode)
            assert decisions["legal_decisions"] == len(frames)
            assert all(frame["action_mask"][action] for frame, action in zip(frames, decisions["actions"]))
            if mode != "grouped":
                native = Learner.load_policy(str(run / "final_model"), greedy=(mode == "argmax"))
                assert [native(frame) for frame in frames] == decisions["actions"]
        audit_result = audit(cfg, ROOT / "configs/evaluation_decks.json")
        # Initial bar sensitivity is a known limitation, NOT a silently passed check.
        failed = [r for r in audit_result["checks"] if not r["pass"]]
        assert len(audit_result["checks"]) == 39
        assert len(failed) == 12 and all(r["name"].endswith("/hidden_elixir") and
                                        r["evidence"]["changed_vector_fields"] == ["enemy_elixir"] for r in failed)
        from royale_ai.training.dynamic_audit import audit_dynamic
        dynamic = audit_dynamic(cfg, ROOT / "configs/evaluation_decks.json", seeds=(42001,))
        assert dynamic["passed"] and len(dynamic["scenarios"]) == 6
        assert dynamic["total_matched_frames"] == 366 and dynamic["total_matched_placements"] == 18
        entries = catalogue([run, restored], verify=True)["experiments"]
        assert len(entries) == 2 and all(r["status"] == "ready" for r in entries)
        assert select([run, restored], "2:.")[1]["timesteps"] >= 384
        # A second actor on the same suite, not a match against itself.
        first = evaluate_league(run, config, suite_file, root / "league_a.json", modes=("argmax",))
        second = evaluate_league(restored, restored / "environment_factory_config.json", suite_file,
                                 root / "league_b.json", modes=("argmax",))
        assert first["evaluation_environment_sha256"] == second["evaluation_environment_sha256"]
        comparison = compare(root / "league_a.json", root / "league_b.json")["matchups"]
        assert len(comparison) == 1 and comparison[0]["delta_ci95_bounded_pairs"] == [-1., 1.]
        panel = dashboard([run, restored], [root], root / "lab.html")
        assert len(panel["reports"]) >= 3
        print("CPU integration smoke: OK")


if __name__ == "__main__":
    main()
