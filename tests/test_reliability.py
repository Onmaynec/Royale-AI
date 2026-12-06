"""Регрессии v0.6.0; все касания только на подменённом устройстве."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from test_autocal import make_frame
from test_recovery import mock_run
from royale_ai.phone.adb import AdbClient, AdbError
from royale_ai.phone.autocal import scan_layout, VISION_REVISION
from royale_ai.phone.controller import Controller
from royale_ai.phone.live import _build_guard
from royale_ai.phone.replay import replay
from royale_ai.phone.session import SessionRuntime, SessionStop, SessionStorage, exit_status
from royale_ai.training.config import TrainingConfig
from royale_ai.training.diagnostics import validate_checkpoint, latest_checkpoint, RunError
from royale_ai.training.recovery import preflight
from royale_ai.training.run import run_lock
from royale_ai.training.arena import evaluate
from scripts import organize_project as organizer


class ReliabilityTests(unittest.TestCase):
    def test_cli_redirected_cp1252_is_utf8(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        root = Path(__file__).resolve().parents[1]
        run = subprocess.run([sys.executable, str(root / "main.py"), "--help"],
            cwd=root, env=env, capture_output=True, check=True)
        self.assertIn("обучение", run.stdout.decode("utf-8"))

    def test_selected_frame_with_chat_blocks_second_tap(self):
        frame = make_frame()
        profile, vision = _build_guard("fake", frame, scan_layout(frame).layout)
        overlay = frame.copy()
        for y in (790, 834):
            for x in (82, 188, 294):
                overlay[y:y+28, x:x+94] = (245, 245, 245)
        self.assertEqual(scan_layout(overlay).hand_overlay, "quick_chat")
        self.assertGreater(min(vision.anchor_scores(overlay)), .9)
        ctrl = Controller(profile)
        _, move = ctrl.consider(vision.analyse(frame))
        frames = iter([frame, overlay])
        taps = []
        client = SimpleNamespace(capture_game=lambda: next(frames),
                                 tap=lambda x, y, **kw: taps.append((x, y)))
        with self.assertRaises(RuntimeError):
            ctrl.dispatch(client, vision, move, sleep=lambda _: None)
        self.assertEqual(taps, [move.select])
        self.assertTrue(ctrl.stopped)

    def test_manual_arm_requires_fresh_key_and_two_ready_frames(self):
        from royale_ai.phone.live import run_live
        import numpy as np
        ready = make_frame(8)
        menu = np.zeros_like(ready)
        frames = iter([menu, ready, ready, ready, ready])
        # First two requests are too early. The third frame is stable but
        # no new key is pressed; only the fourth may arm.
        keys = iter([ord("a"), ord("a"), 255, ord("a"), ord("q")])
        fake_cv2 = SimpleNamespace(WINDOW_AUTOSIZE=1, WND_PROP_VISIBLE=1,
            namedWindow=lambda *a: None, imshow=lambda *a: None,
            waitKey=lambda _: next(keys), getWindowProperty=lambda *a: 1,
            destroyAllWindows=lambda: None)
        profile = SimpleNamespace(automatic=True)
        scene = SimpleNamespace(battle=True, elixir=8,
            slots=tuple(SimpleNamespace(visible=True) for _ in range(4)),
            pressure=0, lane=None)
        vision = SimpleNamespace(analyse=lambda _: scene)
        client = SimpleNamespace(serial="fake", capture_game=lambda: next(frames),
            tap=lambda *a, **k: self.fail("unexpected tap"))
        def write_png(path, frame):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, {"cv2": fake_cv2}), \
                patch("royale_ai.phone.live._overlay", side_effect=lambda frame, *a: frame), \
                patch("royale_ai.phone.live._build_guard", return_value=(profile, vision)) as build:
            args = SimpleNamespace(execute=True, headless=False, interval=.6, max_seconds=60.,
                max_actions=3, record_every=0, profile=None, output=Path(work)/"run")
            self.assertEqual(run_live(args, client, sleep=lambda _: None, write_png=write_png), 0)
            build.assert_called_once()
            events = [json.loads(row) for row in (args.output/"events.jsonl").read_text().splitlines()]
            self.assertEqual([e["frame"] for e in events if e["event"] == "armed"], [4])

    def test_both_modes_report_unconfirmed_input_as_failure(self):
        self.assertEqual(exit_status(None), 0)
        self.assertEqual(exit_status(SimpleNamespace(stopped=False,pending=None)), 0)
        self.assertEqual(exit_status(SimpleNamespace(stopped=False,pending=object())), 1)
        self.assertEqual(exit_status(SimpleNamespace(stopped=True,pending=None)), 1)
        self.assertEqual(exit_status(None,locked=True), 1)

    def test_key_during_adb_wait_cannot_arm_later(self):
        keys = iter([ord("a"), 255])
        cv2 = SimpleNamespace(waitKey=lambda _: next(keys), getWindowProperty=lambda *a: 1, WND_PROP_VISIBLE=1)
        runtime = SessionRuntime(SimpleNamespace(), cv2, "test", 0, 60, clock=lambda: 0)
        runtime.preview_ready = True
        self.assertFalse(runtime.check())
        self.assertFalse(runtime.preview())

    def test_oversized_image_header_rejected_before_decode(self):
        from royale_ai.phone.images import decode_image
        from io import BytesIO
        from PIL import Image
        stream = BytesIO()
        Image.new("RGB", (400, 400)).save(stream, format="PNG")
        with patch("royale_ai.phone.images.MAX_IMAGE_PIXELS", 100), patch("cv2.imdecode") as decoder:
            with self.assertRaisesRegex(ValueError, "разрешения"):
                decode_image(stream.getvalue())
            decoder.assert_not_called()

    def test_elixir_nearly_full_does_not_round_up(self):
        for level in (9.8, 9.85, 9.9, 9.95):
            self.assertNotEqual(scan_layout(make_frame(level)).level, 10)
        self.assertEqual(scan_layout(make_frame(10)).level, 10)

    def test_manifest_empty_and_missing_inventory_entry(self):
        with tempfile.TemporaryDirectory() as work:
            run = mock_run(Path(work))
            cp, manifest = latest_checkpoint(run)
            empty = dict(manifest, files={})
            self.assertTrue(validate_checkpoint(cp, empty))
            del manifest["files"]["actor_critic/critic.safetensors"]
            self.assertTrue(validate_checkpoint(cp, manifest))
            (cp / "manifest.json").write_text(json.dumps(empty))
            with self.assertRaisesRegex(RunError, "integrity failed"):
                preflight(TrainingConfig(save_dir=str(run), timestep_limit=50000), resume=True)

    def test_legacy_actual_seed_is_preserved(self):
        with tempfile.TemporaryDirectory() as work:
            run = mock_run(Path(work))
            cp, manifest = latest_checkpoint(run)
            manifest["identity"] = {"master_seed": 12345}
            (cp / "manifest.json").write_text(json.dumps(manifest))
            result = preflight(TrainingConfig(save_dir=str(run), timestep_limit=50000), resume=True)
            self.assertEqual(result["effective_seed"], 12345)
            self.assertEqual(TrainingConfig(seed=99).learner_args()["seed"], 99)

    def test_strict_configuration(self):
        for kwargs in ({"n_envs": 1.5}, {"ppo_epochs": True}, {"policy_lr": float("nan")},
                       {"critic_lr": float("inf")}, {"viewer": "true"}, {"seed": -1},
                       {"save_dir": 123}, {"decision_ms": 3.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_exclusive_run_lock_released_after_exception(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "run"
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with run_lock(folder):
                    with self.assertRaisesRegex(RunError, "locked"):
                        with run_lock(folder):
                            self.fail("Concurrent owner permitted")
                    raise RuntimeError("test failure")
            with run_lock(folder):
                pass

    def test_replay_frames_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for path in (root / "session/frames/1.png", root / "session/diagnostics/2.png"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            self.assertEqual(len(replay(root, decoder=lambda _: make_frame())), 2)
            with ZipFile(root / "session.zip", "w") as archive:
                archive.write(root / "session/frames/1.png", "session/frames/1.png")
                archive.write(root / "session/diagnostics/2.png", "session/diagnostics/2.png")
            self.assertEqual(len(replay(root / "session.zip", decoder=lambda _: make_frame())), 2)
            with patch("royale_ai.phone.replay.MAX_REPLAY_IMAGES", 1):
                with self.assertRaisesRegex(ValueError, "лимит"):
                    replay(root, decoder=lambda _: make_frame())

    def test_stop_interrupts_adb_wait(self):
        from royale_ai.phone.adb import AdbClient
        client = object.__new__(AdbClient)
        client.executable, client.timeout = sys.executable, 10
        calls = 0
        def stop():
            nonlocal calls
            calls += 1
            if calls >= 3:
                raise SessionStop("user_stop")
        client.stop_check = stop
        with self.assertRaisesRegex(SessionStop, "user_stop"):
            client._run(["-c", "import time; time.sleep(10)"])

    def test_expired_frame_after_focus_sends_no_tap(self):
        client = object.__new__(AdbClient)
        client.stop_check = None
        client.require_game = lambda: None
        client.command = lambda *a: self.fail("stale frame dispatched")
        with self.assertRaisesRegex(AdbError, "устарел"):
            client.tap(1, 1, width=100, height=100, valid_until=0)

    def test_storage_budget(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            storage = SessionStorage(root, max_images=1, max_bytes=100)
            storage.write(lambda p, f: p.write_bytes(b"fixture"), root / "1.png", None)
            with self.assertRaisesRegex(SessionStop, "image_limit"):
                storage.write(lambda p, f: p.write_bytes(b"fixture"), root / "2.png", None)

    def test_doctor_refuses_missing_engine(self):
        from royale_ai.training.doctor import diagnostic
        with patch("royale_ai.training.doctor.importlib.import_module", side_effect=ImportError("missing")):
            out = diagnostic()
        self.assertFalse(out["ready_for_training"])
        self.assertIn("royalesim", out["errors"])

    def test_previous_arena_result_preserved_on_failure(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "arena.json"
            path.write_text('{"old": true}')
            with patch("royale_ai.training.arena._evaluate", side_effect=RuntimeError("crash")):
                with self.assertRaisesRegex(RuntimeError, "crash"):
                    evaluate("a", "b", factory_config="config", output=path)
            self.assertFalse(path.exists())
            old = list(path.parent.glob("arena.json.previous-*"))
            self.assertEqual(len(old), 1)
            self.assertTrue(json.loads(old[0].read_text())["old"])

    def test_organizer_rejects_conflict_and_can_restore_unchanged(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for directory in ("royale_ai", "configs", "scripts"):
                (root / directory).mkdir()
            (root / "main.py").touch()
            (root / "scripts/organize_project.py").touch()
            readme = root / "README.md"
            readme.write_text("original")
            original = root / "arena_action_diagnose.bat"
            original.write_text('cd /d "%~dp0"\necho original')
            with patch.object(organizer, "ROOT", root), patch.object(organizer, "BACKUP_ROOT", root / "project_legacy"):
                organizer.apply()
                edited = root / "scripts/launchers/arena_action_diagnose.bat"
                snapshot = edited.read_bytes()
                edited.write_text("modified")
                with self.assertRaisesRegex(RuntimeError, "destination changed"):
                    organizer.restore_latest()
                self.assertEqual(edited.read_text(), "modified")
                self.assertFalse(original.exists())
                edited.write_bytes(snapshot)
                new_readme = readme.read_bytes()
                readme.write_text("changed")
                with self.assertRaisesRegex(RuntimeError, "destination changed"):
                    organizer.restore_latest()
                self.assertEqual(readme.read_text(), "changed")
                readme.write_bytes(new_readme)
                organizer.restore_latest()
                self.assertTrue(original.exists())
                self.assertEqual(readme.read_text(), "original")


if __name__ == "__main__":
    unittest.main()
