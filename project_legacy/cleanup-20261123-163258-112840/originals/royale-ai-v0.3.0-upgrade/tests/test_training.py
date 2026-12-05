"""Dependency-free tests for the research harness; simulated engine is a MOCK."""
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from royale_ai.training.config import TrainingConfig
from royale_ai.training.decks import DeckSpec, load_decks, make_universal_mutator, select_deck
from royale_ai.training.run import plan_training

ROOT = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    def test_config_defaults(self):
        cfg = TrainingConfig.load(ROOT / "configs/train.json")
        self.assertEqual(cfg.n_envs, 4)
        self.assertEqual(cfg.opponent, "self")
        self.assertEqual(cfg.steps_per_update, cfg.learner_args()["ppo_batch_size"])
        self.assertEqual(cfg.learner_args()["n_envs"], 4)

    def test_invalid_settings(self):
        bad = [dict(n_envs=0), dict(random_deck_fraction=-0.1),
               dict(device="nvidia"), dict(ppo_minibatch_size=3),
               dict(decision_ms=111), dict(policy_lr=0), dict(opponent="foo")]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_unknown_config_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text('{"not_a_field": 55}')
            with self.assertRaises(ValueError):
                TrainingConfig.load(p)

    def test_override_steps_and_device(self):
        with patch('royale_ai.training.decks.load_decks', return_value=[]):
            cfg = plan_training(ROOT / "configs/train.json", steps=12345, device="cpu")
        self.assertEqual(cfg.timestep_limit, 12345)
        self.assertEqual(cfg.device, "cpu")


class DecksTest(unittest.TestCase):
    def test_decks_valid(self):
        decks = load_decks(ROOT / "configs/decks.json")
        self.assertEqual(len(decks), 2)
        self.assertEqual([len(d.cards) for d in decks], [8, 8])

    def test_invalid_deck_rejected(self):
        for decks in ([], [{"id": "x", "weight": 1, "cards": ["x"] * 8}],
                      [{"id": "x", "weight": 0, "cards": list("abcdefgh")}],
                      [{"id": "x", "weight": 1, "cards": list("abcdefgh")},
                       {"id": "x", "weight": 1, "cards": list("abcdefgh")}]):
            with self.subTest(decks=decks):
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d) / "deck.json"
                    p.write_text(json.dumps(decks))
                    with self.assertRaises(ValueError):
                        load_decks(p)

    def test_weighted_sampling_determinism(self):
        decks = load_decks(ROOT / "configs/decks.json")
        rng1, rng2 = np.random.default_rng(14), np.random.default_rng(14)
        seq1 = [select_deck(rng1, decks).id for _ in range(80)]
        seq2 = [select_deck(rng2, decks).id for _ in range(80)]
        self.assertEqual(seq1, seq2)
        self.assertEqual(set(seq1), {"basic_control", "hog_cycle"})

    def test_sampler_uses_both_curated_decks(self):
        fake = types.ModuleType("royalegym")
        class StateMutator:
            pass
        class MatchSetup:
            def __init__(self, decks): self.decks = decks
        class DefaultStateMutator:
            def build(self, rng, cards): return MatchSetup(["random", "random"])
        fake.StateMutator = StateMutator
        fake.MatchSetup = MatchSetup
        fake.DefaultStateMutator = DefaultStateMutator
        fake.deck_ids = lambda names, cards: tuple(names)
        decks = load_decks(ROOT / "configs/decks.json")
        with patch.dict(sys.modules, {"royalegym": fake}):
            mixed = make_universal_mutator(decks, random_fraction=0.0)
            rng = np.random.default_rng(5)
            samples = [mixed.build(rng, []).decks for _ in range(50)]
            self.assertTrue(all(len(d[0]) == 8 and len(d[1]) == 8 for d in samples))
            # The independent draw must sometimes choose two different decks.
            self.assertTrue(any(s[0] != s[1] for s in samples))
            random_only = make_universal_mutator(decks, random_fraction=1.0)
            self.assertEqual(random_only.build(rng, []).decks, ["random", "random"])
            # Required for RoyaleLearn environment comparisons on resume.
            self.assertEqual(mixed.config()["random_fraction"], 0.0)
            self.assertEqual(len(mixed.config()["decks"]), 2)
            self.assertEqual(mixed.config()["decks"][0]["id"], decks[0].id)
            with self.assertRaises(ValueError):
                make_universal_mutator(decks, random_fraction=1.01)


class IntegrationMockTest(unittest.TestCase):
    def test_environment_factory_contract(self):
        fake = types.ModuleType("royalegym")
        fake.StateMutator = type("StateMutator", (), {})
        fake.MatchSetup = lambda decks: {"decks": decks}
        fake.DefaultStateMutator = type("DefaultStateMutator", (), {"build": lambda *a: None})
        fake.deck_ids = lambda names, cards: list(names)
        calls = []
        class Env:
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)
        fake.ClashParallelEnv = Env
        for name in ("RustEngine", "SpatialObsBuilder", "TileActionParser", "WinLossReward",
                     "CrownReward", "TowerHPReward", "GameOverCondition"):
            setattr(fake, name, type(name, (), {}))
        fake.CombinedReward = lambda rewards: rewards
        from royale_ai.training.engine import make_training_env
        with patch.dict(sys.modules, {"royalegym": fake}):
            with patch("royale_ai.training.engine.load_decks", return_value=load_decks(ROOT / "configs/decks.json")):
                env = make_training_env(TrainingConfig())
        self.assertIsInstance(env, Env)
        self.assertEqual(calls[0]["decision_ms"], 500)
        self.assertEqual(len(calls[0]["reward_fn"]), 3)

    def test_runner_calls_learner_and_writes_metadata(self):
        from royale_ai.training.factory import FACTORY_CONFIG_ENV, build_env, get_factory_config
        fake = types.ModuleType("royalelearn")
        called = []
        class Learner:
            def __init__(self, factory, **kwargs):
                # RoyaleLearn's actual _dotted() contract rejects functools.partial.
                self_name = getattr(factory, "__qualname__", "")
                self_mod = getattr(factory, "__module__", "")
                assert callable(factory) and self_name and "<" not in self_name and "." not in self_name
                assert self_mod == "royale_ai.training.factory" and factory is build_env
                assert os.environ.get(FACTORY_CONFIG_ENV)
                cfg = get_factory_config()
                assert Path(cfg.curated_decks).is_absolute()
                assert Path(cfg.curated_decks).is_file()
                called.append((factory, kwargs, cfg))
            def learn(self): called.append("learn")
            def save(self, path): called.append(("save", path))
        fake.Learner = Learner
        from royale_ai.training.run import train
        with tempfile.TemporaryDirectory() as d:
            cfg = replace(TrainingConfig(), save_dir=str(Path(d) / "trained"),
                          curated_decks=str(ROOT / "configs/decks.json"))
            previous = os.environ.get(FACTORY_CONFIG_ENV)
            with patch.dict(sys.modules, {"royalelearn": fake}):
                train(cfg)
                # Repeat invocation must retain the user's experiment metadata.
                experiment_path = Path(cfg.save_dir) / "experiment.json"
                experiment_path.write_text('{"original":true}', encoding="utf-8")
                from royale_ai.training.diagnostics import RunError
                with self.assertRaisesRegex(RunError, 'already contains data'):
                    train(cfg)
                self.assertEqual(json.loads(experiment_path.read_text()), {"original": True})
            self.assertEqual(os.environ.get(FACTORY_CONFIG_ENV), previous)
            snapshot = Path(cfg.save_dir) / "environment_factory_config.json"
            self.assertTrue(snapshot.is_file())
            self.assertEqual(json.loads(snapshot.read_text())["random_deck_fraction"], 0.65)
            self.assertEqual(called[0][1]["opponent"], "self")
            self.assertEqual(called[1], "learn")
            self.assertTrue(called[2][1].endswith("final_model"))

    def test_factory_config_round_trips_in_fresh_interpreter(self):
        from royale_ai.training.factory import FACTORY_CONFIG_ENV, get_factory_config, build_env
        self.assertEqual(build_env.__module__, "royale_ai.training.factory")
        self.assertEqual(build_env.__qualname__, "build_env")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"n_envs": 7}), encoding="utf-8")
            with patch.dict(os.environ, {FACTORY_CONFIG_ENV: str(path)}):
                self.assertEqual(get_factory_config().n_envs, 7)
                process = subprocess.run([
                    sys.executable, "-c",
                    "from royale_ai.training.factory import get_factory_config; print(get_factory_config().n_envs)",
                ], cwd=str(ROOT), capture_output=True, text=True,
                   env=os.environ.copy(), timeout=15)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(process.stdout.strip(), "7")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, FACTORY_CONFIG_ENV):
                    get_factory_config()


class RosterMockTest(unittest.TestCase):
    def test_roster_with_fake_engine(self):
        fake = types.ModuleType("royalegym")
        decks = load_decks(ROOT / "configs/decks.json")
        card_names = sorted({c for d in decks for c in d.cards})
        fake.RustEngine = lambda: types.SimpleNamespace(cards=lambda: [
            types.SimpleNamespace(name=name, card_id=i) for i, name in enumerate(card_names)
        ])
        from royale_ai.training.roster import audit
        with patch.dict(sys.modules, {"royalegym": fake}):
            result = audit(str(ROOT / "configs/decks.json"))
        self.assertTrue(result["all_curated_cards_supported"])
        self.assertEqual(result["curated_decks"], 2)


class BattleSimulationMockTest(unittest.TestCase):
    def test_benchmark_and_reproducibility_with_mock_engine(self):
        from royale_ai.training.benchmark import run_battle, benchmark, verify
        # Use simple deterministic mock with the documented PettingZoo-style API.
        fake = types.ModuleType("royalegym")
        fake.RustEngine = lambda: None
        fake.DefaultStateMutator = lambda: None
        class FakeEnv:
            def __init__(self, **kwargs): self.agents = []
            def reset(self, seed):
                self.tick, self.agents = 0, ["blue", "red"]
                return self.obs(), {}
            def obs(self):
                return {a: {"action_mask": np.array([True, False, True]),
                            "grid": np.array([self.tick, 4])} for a in self.agents}
            def step(self, actions):
                self.tick += 1
                end = self.tick == 3
                if end: self.agents = []
                return (self.obs(), {"blue": float(actions["blue"]), "red": float(actions["red"])},
                        {"blue": end, "red": end}, {"blue": False, "red": False}, {})
            @property
            def battle_state(self):
                return types.SimpleNamespace(winner=0, tick=self.tick,
                    players=[types.SimpleNamespace(crowns=1), types.SimpleNamespace(crowns=0)])
            def close(self): pass
        fake.ClashParallelEnv = FakeEnv
        with patch.dict(sys.modules, {"royalegym": fake}):
            a, b = run_battle(7, detailed=True), run_battle(7, detailed=True)
            self.assertEqual(a, b)
            self.assertEqual(a["decisions"], 3)
            self.assertTrue(verify(7)["deterministic"])
            with tempfile.TemporaryDirectory() as d:
                output = Path(d) / "bench.json"
                report = benchmark(3, 5, output=output)
                self.assertEqual(report["matches"], 3)
                self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
