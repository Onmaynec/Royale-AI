"""Research lab and observation contract regressions without engine imports."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from royale_ai.training import lab, observations as obs
from royale_ai.training.diagnostics import RunError
from royale_ai.phone.perception import FIELDS
from test_recovery import mock_run


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class ObservationTest(unittest.TestCase):
    def setUp(self):
        def field(shape, dtype, high):
            return {"shape": shape, "dtype": dtype, "low": [0.], "high": [high]}
        self.contract = {
            "obs_space": {"spatial": field([2, 1, 2], "float32", 64),
                          "vector": field([3], "float32", 1),
                          "action_mask": field([3], "int8", 1),
                          "mask_planes": field([1, 1, 2], "int8", 1)},
            "spatial_layout": [["a", False], ["b", False]], "vector_layout": [["field", 0, 3]],
            "tiles": [1, 2], "hand_size": 1, "n_actions": 3, "frame_stack": 1, "num_cards": 5,
            "decision_ms": 500, "decision_ticks": 10, "tick_ms": 50,
            "regular_ticks": 2000, "overtime_ticks": 1000, "engine_build_digest": "test",
            "obs_digest": "test",
        }
        self.arrays = {"spatial": np.zeros((2, 1, 2), np.float32), "vector": np.zeros(3, np.float32),
                       "action_mask": np.array([1, 1, 0], np.int8),
                       "mask_planes": np.array([[[1, 0]]], np.int8)}
        self.payload = {"schema": 1, "source": "simulator", "runtime": obs.RUNTIME, "contract": self.contract,
                        "seed": 1, "seat": "blue", "frames": [{"index": 0, "tick": 0, "recorded_action": 1,
                              "observation": {k: v.tolist() for k, v in self.arrays.items()}}]}

    def write(self, path, payload, correct=True):
        data = copy.deepcopy(payload)
        data["sha256"] = obs.digest(data) if correct else "invalid"
        dump(path, data)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "capture.json"
            self.write(p, self.payload)
            loaded, arrays = obs.load_capture(p, self.contract)
            self.assertEqual(obs.summarize(loaded)["frames"], 1)
            for k, array in self.arrays.items():
                self.assertEqual(array.dtype, arrays[0][k].dtype)
                np.testing.assert_array_equal(array, arrays[0][k])

    def test_reject_native_dtype_shape_mask_and_nonfinite(self):
        for key, v in (("spatial", np.zeros((2, 1, 2), np.float64)),
                       ("vector", np.array([0, 0, np.nan], np.float32)),
                       ("action_mask", np.array([0, 1, 0], np.int8)),
                       ("action_mask", np.array([1, 0, 1], np.int8)),
                       ("mask_planes", np.ones((1, 1, 2), np.int8)),
                       ("vector", np.zeros(2, np.float32))):
            with self.subTest(key=key, v=v), self.assertRaises(RunError):
                obs.validate({**self.arrays, key: v}, self.contract)

    def test_reject_untrusted_capture_metadata_and_illegal_action(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "capture.json"
            for change in ({"source": "phone"}, {"schema": True}, {"runtime": {}}, {"frames": []},
                           {"frames": [{**self.payload["frames"][0], "recorded_action": 2}]}):
                with self.subTest(change=change):
                    self.write(p, {**self.payload, **change})
                    with self.assertRaises(RunError):
                        obs.load_capture(p)
            self.write(p, self.payload, correct=False)
            with self.assertRaisesRegex(RunError, "checksum"):
                obs.load_capture(p)
            self.write(p, self.payload)
            with self.assertRaisesRegex(RunError, "contract differs"):
                obs.load_capture(p, {**self.contract, "obs_digest": "different"})

    def test_wrong_order_and_float_mask(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "capture.json"
            record = copy.deepcopy(self.payload["frames"][0])
            self.write(p, {**self.payload, "frames": [record, {**record, "index": 1, "tick": 20}]})
            with self.assertRaisesRegex(RunError, "ordered"):
                obs.load_capture(p)
            record["observation"]["action_mask"] = [1., .5, 0.]
            self.write(p, {**self.payload, "frames": [record]})
            with self.assertRaisesRegex(RunError, "binary"):
                obs.load_capture(p)

    def test_perception_never_promoted_to_policy_input(self):
        report = obs.vision_gap({"schema": 1, "fields": dict.fromkeys(FIELDS, "known")})
        self.assertFalse(report["policy_ready"])
        self.assertFalse(report["device_input"])
        self.assertEqual(set(report["missing_policy_inputs"]), obs.KEYS)


def fixture(root):
    run = mock_run(root)
    index = run / "checkpoints/index.json"
    d = json.loads(index.read_text())
    d["format_version"] = 1
    dump(index, d)
    return run


def league_report(score=.5):
    fp = {"policy.json": "1"*64, "actor.safetensors": "2"*64}
    pair = {"seed": 7, "a_deck": "held1", "b_deck": "held2", "a_scores": [score, score]}
    return {"schema": 1, "candidate_fingerprint": fp, "suite_sha256": "3"*64,
            "factory_config_sha256": "4"*64, "heldout_decks_sha256": "5"*64,
            "evaluation_environment_sha256": "6"*64, "seeds": [7], "runtime": {"royalegym": "pinned"},
            "results": [{"mode": "argmax", "opponent": "random", "opponent_fingerprint": None,
                         "evaluation": {"a_score": score, "games": 2, "a_score_ci95_bounded_pairs": [0., 1.]},
                         "pairs": [pair]}]}


class LabTest(unittest.TestCase):
    def test_discovery_hash_selection_and_partial_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = fixture(root)
            item = lab.catalogue([root])["experiments"][0]
            self.assertEqual(item["status"], "ready")
            cp, info = lab.select([root], item["id"])
            self.assertEqual(info["status"], "verified")
            self.assertEqual(cp.name, item["latest"])
            (cp / "model.bin").write_bytes(b"corrupted")
            self.assertEqual(lab.catalogue([root], verify=True)["experiments"][0]["status"], "partial")
            with self.assertRaises(RunError):
                lab.select([root], item["id"])
            # Bad index never maps arbitrary paths.
            p = run / "checkpoints/index.json"
            dump(p, {"format_version": 1, "entries": [{"name": "../outside"}]})
            self.assertEqual(lab.catalogue([root])["experiments"][0]["status"], "invalid")

    def test_latest_by_metadata_not_name_or_index_order(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = fixture(root)
            idx = run / "checkpoints"
            old = idx / "000000002000"
            newer = idx / "000000000001"
            shutil.copytree(old, newer)
            manifest = json.loads((newer / "manifest.json").read_text())
            manifest.update(cumulative_env_steps=4000, iteration=2)
            dump(newer / "manifest.json", manifest)
            data = json.loads((idx / "index.json").read_text())
            data["entries"].insert(0, {"name": newer.name, "iteration": 2, "cumulative_env_steps": 4000})
            dump(idx / "index.json", data)
            record = lab.catalogue([run])["experiments"][0]
            self.assertEqual(record["latest"], newer.name)
            self.assertEqual(lab.select([run], record["id"])[0].name, newer.name)

    def test_archived_checkpoint_no_index(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = fixture(root)
            dest = root / "archive" / "123"
            shutil.copytree(run / "checkpoints/000000002000", dest)
            record = lab.catalogue([dest.parent])["experiments"][0]
            self.assertEqual(record["kind"], "archive")
            self.assertEqual(lab.select([dest.parent], record["id"])[0].resolve(), dest.resolve())

    def test_compare_different_training_snapshot_same_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b = root / "a.json", root / "b.json"
            dump(a, league_report(1.))
            other = league_report(0.)
            other["factory_config_sha256"] = "7"*64
            dump(b, other)
            self.assertEqual(lab.compare(a, b)["matchups"][0]["delta"], 1.)
            self.assertEqual(len(lab.report_catalogue([root])), 2)
            other["evaluation_environment_sha256"] = "8"*64
            dump(b, other)
            with self.assertRaisesRegex(RunError, "Different evaluation design"):
                lab.compare(a, b)

    def test_grouped_revision_and_summary_verified(self):
        from royale_ai.training.decoders import GROUPED_REVISION, compare_decoders
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "league.json"
            record = league_report(.5)
            item = copy.deepcopy(record["results"][0])
            item["mode"] = "grouped"
            record["results"].append(item)
            dump(p, record)
            with self.assertRaisesRegex(RunError, "revision"):
                lab._league(p)
            record["decoder_revision"] = GROUPED_REVISION
            record["decoder_comparisons"] = compare_decoders(record["results"], record["seeds"])
            dump(p, record)
            self.assertEqual(len(lab.report_catalogue([root])), 1)
            record["decoder_comparisons"][0]["delta_score"] = 1.
            dump(p, record)
            with self.assertRaisesRegex(RunError, "pair traces"):
                lab._league(p)

    def test_malformed_score_and_pair_assignments(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"a.json", Path(d)/"b.json"
            dump(a, league_report(.5))
            other = league_report(.5)
            other["results"][0]["pairs"][0]["a_deck"] = "different"
            dump(b, other)
            with self.assertRaisesRegex(RunError, "Different modes"):
                lab.compare(a, b)
            other["results"][0]["evaluation"]["a_score"] = 1.
            dump(b, other)
            with self.assertRaisesRegex(RunError, "Score and pair"):
                lab.compare(a, b)

    def test_main_menu_no_historical_checkpoint_targets(self):
        root = Path(__file__).resolve().parents[1]
        menu = (root / "RoyaleAI.bat").read_text(encoding="utf-8")
        self.assertIn("lab menu", menu)
        for fixed in ("51k", "100k", "125k", "150k", "150000", "policy_recovery_train"):
            self.assertNotIn(fixed, menu)
        self.assertTrue((root / "scripts/legacy_launchers/RoyaleAI-v0.8.0.bat.txt").is_file())
        self.assertTrue((root / "project_legacy").is_dir())
        self.assertTrue((root / "reports_archive").is_dir())

    def test_dashboard_escaping_and_independent_journal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            report = league_report()
            report["results"][0]["opponent"] = "<script>alert(1)</script>"
            dump(root / "league.json", report)
            dest = root / "dashboard.html"
            data = lab.dashboard([root], [root], dest)
            self.assertEqual(len(data["reports"]), 1)
            self.assertNotIn("<script>", dest.read_text(encoding="utf-8"))
            self.assertIn("&lt;script&gt;", dest.read_text(encoding="utf-8"))
            a = lab.journal(root / "journal", "select", {"id": "test"})
            b = lab.journal(root / "journal", "select", {"id": "test"})
            self.assertNotEqual(a, b)
            self.assertEqual(len(list((root / "journal").glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
