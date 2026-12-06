"""Регрессии v0.7.0: только искусственные кадры и подменённый ADB."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from royale_ai.phone.adb import AdbClient
from royale_ai.phone.autocal import scan_layout
from royale_ai.phone.cli import handle, run_loop
from royale_ai.phone.controller import Controller
from royale_ai.phone.corpus import FieldMetrics, evaluate, initialise, validate_manifest, write_report
from royale_ai.phone.live import run_live
from royale_ai.phone.perception import TemporalTracker, classify_screen, inspect_frame
from royale_ai.phone.profiling import StageProfiler
from royale_ai.phone.replay import replay
from royale_ai.phone.synthetic_corpus import build, _frame
from royale_ai.phone.vision_settings import DEFAULT_SETTINGS, DetectorSettings, load_settings


class PerceptionTest(unittest.TestCase):
    def test_classifier_and_no_inference_for_unknown(self):
        for name,expected in (("water_full","battle_hud"),("missing_slot","partial_hud"),
                              ("chat","overlay"),("lobby","unknown"),("result","unknown"),("landscape","unknown")):
            frame,_,_=_frame(name,55,1)
            scan,obs=inspect_frame(frame)
            self.assertEqual(classify_screen(scan),expected)
            self.assertFalse(obs["execution"]["allowed"])
            for field in ("battle_mode","troops","tower_health","timer","card_1","cost_1"):
                self.assertIsNone(obs["fields"][field])

    def test_duplicate_slot_rejected_at_both_resolutions(self):
        for scale in (1,2):
            for seed in (12,123,999):
                frame,_,_=_frame("duplicate_slot",seed,scale)
                self.assertEqual(scan_layout(frame).slot_visible,(False,False,True,True))

    def test_temporal_no_stale_state_across_gap_or_resolution(self):
        tracker=TemporalTracker()
        full,_,_=_frame("water_full",1,1)
        menu,_,_=_frame("lobby",1,1)
        frame2,_,_=_frame("water_partial",2,2)
        def step(frame,index,session="s",timestamp=None):
            return inspect_frame(frame,tracker=tracker,session=session,index=index,timestamp=timestamp)[1]
        self.assertEqual(step(full,0)["temporal"]["ready_streak"],1)
        self.assertTrue(step(full,1)["temporal"]["stable_geometry"])
        result=step(menu,2)
        self.assertFalse(result["temporal"]["stable_geometry"])
        self.assertIsNone(result["fields"]["elixir"])
        self.assertEqual(step(full,3)["temporal"]["ready_streak"],1)
        self.assertEqual(step(full,5)["temporal"]["ready_streak"],1)
        self.assertEqual(step(frame2,6)["temporal"]["ready_streak"],1)
        self.assertEqual(step(frame2,7,"other",1)["temporal"]["ready_streak"],1)
        self.assertEqual(step(frame2,8,"other",4)["temporal"]["ready_streak"],1)

    def test_invalid_frame_types_and_sizes(self):
        for frame in (None,np.zeros((100,100)),np.zeros((900,400,3),np.float32),np.zeros((900,0,3),np.uint8)):
            self.assertIsNone(scan_layout(frame).layout)

    def test_real_client_and_cli_fail_closed_before_capture(self):
        client=object.__new__(AdbClient)
        args=argparse.Namespace(phone_command="run",execute=True,auto_arm=False)
        with patch("royale_ai.phone.cli._client",side_effect=AssertionError("ADB started")):
            with self.assertRaisesRegex(ValueError,"тип боя"):
                handle(args)
        with self.assertRaisesRegex(ValueError,"тип боя"):
            run_live(args,client)
        with self.assertRaisesRegex(ValueError,"тип боя"):
            run_loop(args,client)
        controller=Controller(None)
        with self.assertRaisesRegex(ValueError,"тип боя"):
            controller.dispatch(client,None,None)

    def test_settings_version_and_validation(self):
        for kwargs in ({"track_min":float("nan")},{"hud_stripe_min":True},{"geometry_tolerance":0},{"anchor_std_min":500}):
            with self.assertRaises(ValueError):
                DetectorSettings(**kwargs)
        with TemporaryDirectory() as work:
            path=Path(work)/"settings.json"
            path.write_text(json.dumps(DEFAULT_SETTINGS.as_dict()),encoding="utf-8")
            self.assertEqual(load_settings(path),DEFAULT_SETTINGS)
            path.write_text('{"schema":1,"revision":"old","thresholds":{}}',encoding="utf-8")
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_profiler_percentiles_and_stage_counts(self):
        p=StageProfiler()
        for value in range(1,21):
            p.record("analysis",value)
        p.input(99,123)
        r=p.report()
        self.assertEqual(r["stages"]["analysis"]["p50_ms"],10.5)
        self.assertEqual(r["stages"]["analysis"]["p95_ms"],19)
        self.assertEqual(r["input_bytes"],99)
        self.assertFalse(r["gpu_used"])
        with patch("royale_ai.phone.profiling.sys.platform","win32"):
            self.assertIsNone(p.report()["process_peak_rss_bytes"])

    def test_abstention_not_reported_as_correct(self):
        m=FieldMetrics()
        m.add("slot_1",True,None)
        m.add("slot_1",True,True)
        m.add("slot_1",False,True)
        m.add("slot_1",None,True)
        r=m.report()
        self.assertEqual(r["accuracy"],.333333)
        self.assertEqual(r["recall"],.5)
        self.assertEqual(r["fp"],1)
        self.assertEqual(r["fn"],1)
        self.assertEqual(r["false_assertions_on_unknown"],1)


class CorpusTest(unittest.TestCase):
    def test_heldout_corpus_metrics_and_no_device(self):
        with TemporaryDirectory() as work, patch("royale_ai.phone.adb.AdbClient",side_effect=AssertionError("USB accessed")):
            manifest=build(Path(work)/"corpus")
            r=evaluate(manifest,include_rows=True)
            self.assertEqual(r["frames"],28)
            self.assertEqual(r["sources"],{"synthetic":28})
            self.assertEqual(r["metrics"]["hud"]["fp"],0)
            self.assertEqual(r["metrics"]["hud"]["fn"],0)
            self.assertEqual(r["metrics"]["geometry"]["accuracy"],1.)
            self.assertEqual(r["metrics"]["elixir"]["mae"],0.)
            self.assertEqual(r["metrics"]["screen"]["abstentions"],4)
            self.assertEqual(r["metrics"]["slot_1"]["accuracy"],1.)
            self.assertEqual(r["field_availability"]["card_1"]["known"],0)
            self.assertEqual(r["metrics"]["card_1"]["accuracy"],None)
            self.assertEqual(r["stable_frames"],5)
            self.assertFalse(r["execution_allowed"])
            self.assertTrue(all(not row["observation"]["execution"]["allowed"] for row in r["rows"]))
            self.assertEqual(r["profiling"]["stages"]["decode"]["count"],28)
            output=Path(work)/"report.json"
            write_report(output,r)
            with self.assertRaises(FileExistsError):
                write_report(output,r)

    def test_import_never_guesses_labels_or_overwrites(self):
        import cv2
        with TemporaryDirectory() as work:
            root=Path(work)
            frame,_,_=_frame("water_full",1,1)
            (root/"001.png").write_bytes(cv2.imencode(".png",frame)[1].tobytes())
            with self.assertRaisesRegex(ValueError,"authorized"):
                initialise(root,session="local",split="test",authorized=False)
            manifest=initialise(root,session="local",split="test",authorized=True)
            data=json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["frames"][0]["labels"],{})
            r=evaluate(manifest)
            self.assertEqual(r["metrics"],{})
            self.assertEqual(r["label_count"],0)
            self.assertEqual(r["sources"],{"own_authorized":1})
            with self.assertRaises(ValueError):
                initialise(root,session="local",split="test",authorized=True)
            (root/"001.png").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                evaluate(manifest)

    def test_leakage_and_unsafe_manifest_rejected(self):
        a={"file":"a.png","sha256":"a"*64,"session":"s","index":0,"split":"dev",
           "provenance":"synthetic","labels":{"hud":True}}
        b=dict(a,file="b.png",session="t",split="test")
        with self.assertRaisesRegex(ValueError,"dev и test"):
            validate_manifest({"schema":1,"frames":[a,b]})
        b.update(sha256="b"*64,session="s")
        with self.assertRaisesRegex(ValueError,"сеанс"):
            validate_manifest({"schema":1,"frames":[a,b]})
        for name in ("../a.png","/a.png","a//b.png","C:/a.png","a\\b.png"):
            with self.assertRaises(ValueError):
                validate_manifest({"schema":1,"frames":[dict(a,file=name)]})
        with self.assertRaises(ValueError):
            validate_manifest({"schema":1,"frames":[dict(a,labels={"elixir":True})]})

    def test_replay_exports_observation_without_temporal_join(self):
        import cv2
        with TemporaryDirectory() as work:
            path=Path(work)/"frame.png"
            frame,_,_=_frame("water_full",1,1)
            path.write_bytes(cv2.imencode(".png",frame)[1].tobytes())
            r=replay(path)[0]
            self.assertIsNone(r["perception"]["temporal"])
            self.assertFalse(r["perception"]["execution"]["allowed"])
