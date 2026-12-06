from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

from royale_ai.phone.adb import AdbClient, AdbError, parse_focus, find_adb


class AdbTests(unittest.TestCase):
    def result(self, stdout=b"", stderr=b"", code=0):
        return subprocess.CompletedProcess([],code,stdout,stderr)

    def test_pins_usb_device_and_validates_game(self):
        with patch("royale_ai.phone.adb.subprocess.run", side_effect=[
            self.result(b"usb-device\n"),self.result(b"device\n"),
            self.result(b"  mCurrentFocus=Window{f u0 com.supercell.clashroyale/.Game}\n"),
            self.result()
        ]) as run:
            adb = AdbClient("adb")
            adb.tap(30,40,width=100,height=100)
        self.assertEqual(run.call_args_list[0].args[0],["adb","-d","get-serialno"])
        self.assertEqual(run.call_args_list[-1].args[0],
                         ["adb","-s","usb-device","shell","input","tap","30","40"])
        self.assertTrue(all("shell" not in call.kwargs for call in run.call_args_list))

    def test_modern_display_dump_and_package_only_window(self):
        dump = """WINDOW MANAGER DISPLAY CONTENTS (dumpsys window displays)
  Display: mDisplayId=0
    mCurrentFocus=Window{f u0 com.supercell.clashroyale}
  Display: mDisplayId=5
    mCurrentFocus=null
"""
        with patch("royale_ai.phone.adb.subprocess.run", side_effect=[
            self.result(b"usb-device"),self.result(b"device"),self.result(dump.encode())
        ]) as run:
            adb = AdbClient("adb")
            info = adb.foreground_info()
        self.assertEqual(info.package,"com.supercell.clashroyale")
        self.assertEqual(info.status,"focused")
        self.assertEqual(info.source,"dumpsys window displays")
        self.assertEqual(run.call_args.args[0],["adb","-s","usb-device","shell","dumpsys","window","displays"])

    def test_legacy_dump_fallback_only_for_missing_field(self):
        with patch("royale_ai.phone.adb.subprocess.run", side_effect=[
            self.result(b"usb-device"),self.result(b"device"),
            self.result(b"WINDOW MANAGER DISPLAY CONTENTS"),
            self.result(b"mCurrentFocus=Window{f u0 com.supercell.clashroyale/.Game}")
        ]) as run:
            info=AdbClient("adb").foreground_info()
        self.assertEqual(info.package,"com.supercell.clashroyale")
        self.assertEqual(info.source,"dumpsys window windows")
        self.assertEqual(run.call_count,4)

    def test_explicit_null_never_falls_back_to_game_history(self):
        with patch("royale_ai.phone.adb.subprocess.run", side_effect=[
            self.result(b"usb-device"),self.result(b"device"),
            self.result(b"mCurrentFocus=null\nmFocusedApp=ActivityRecord{ com.supercell.clashroyale/.Game}")
        ]) as run:
            adb = AdbClient("adb")
            with self.assertRaises(AdbError):
                adb.tap(1,1,width=100,height=100)
        self.assertEqual(run.call_count,3)

    def test_ambiguous_or_foreign_display_not_accepted(self):
        game = "mCurrentFocus=Window{f u0 com.supercell.clashroyale/.Game}"
        settings = "mCurrentFocus=Window{f u0 com.android.settings/.Settings}"
        self.assertEqual(parse_focus(game+"\n"+settings,"test").status,"ambiguous_focus")
        self.assertEqual(parse_focus("mTopFocusedDisplayId=5\n"+game,"test").status,"non_primary_focus")
        self.assertIsNone(parse_focus("mCurrentFocus=Window{f u0 NotificationShade}\n"
                                     "mFocusedApp=ActivityRecord{ com.supercell.clashroyale/.Game}","test").package)
        self.assertIsNone(parse_focus("WINDOW MANAGER LAST ANR\n"+game,"test").package)

    def test_nested_windows_tools_autodiscovery(self):
        from unittest.mock import patch
        import os
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)/"platform-tools-latest-windows"/"platform-tools"
            folder.mkdir(parents=True)
            adb=folder/"adb.exe"
            adb.touch()
            original=Path.cwd()
            try:
                os.chdir(work)
                with patch.dict(os.environ,{},clear=True):
                    self.assertEqual(find_adb(),str(adb.resolve()))
            finally:
                os.chdir(original)

    def test_refuses_wrong_app_and_stale_focused_app(self):
        with patch("royale_ai.phone.adb.subprocess.run", side_effect=[
            self.result(b"usb-device"),self.result(b"device"),
            self.result(b"mFocusedApp=ActivityRecord{ com.supercell.clashroyale/.Game}\n"
                        b"mCurrentFocus=Window{f u0 com.android.settings/.Settings}\n")
        ]) as run:
            adb = AdbClient("adb")
            with self.assertRaises(AdbError):
                adb.tap(1,1,width=100,height=100)
        self.assertEqual(run.call_count,3)

    def test_refuses_non_usb_or_wrong_serial(self):
        for serial in [b"emulator-5554",b"10.0.0.1:5555",b"other"]:
            with self.subTest(serial=serial), patch("royale_ai.phone.adb.subprocess.run",
                  return_value=self.result(serial)):
                with self.assertRaises(AdbError):
                    AdbClient("adb",serial="usb-device")

    def test_timeout_and_unauthorized(self):
        with patch("royale_ai.phone.adb.subprocess.run",side_effect=subprocess.TimeoutExpired("adb",1)):
            with self.assertRaises(AdbError):
                AdbClient("adb")
        with patch("royale_ai.phone.adb.subprocess.run",side_effect=[
            self.result(b"usb-device"),self.result(stderr=b"unauthorized",code=1)
        ]):
            with self.assertRaises(AdbError):
                AdbClient("adb")

    @unittest.skipIf(cv2 is None,"capture dependencies unavailable")
    def test_binary_screenshot(self):
        frame = np.ones((100,50,3),np.uint8)*42
        ok, png = cv2.imencode(".png",frame)
        self.assertTrue(ok)
        with patch("royale_ai.phone.adb.subprocess.run",side_effect=[
            self.result(b"phone"),self.result(b"device"),self.result(png.tobytes())
        ]) as run:
            adb = AdbClient("adb")
            self.assertTrue(np.array_equal(adb.screenshot(),frame))
        self.assertEqual(run.call_args.args[0],["adb","-s","phone","exec-out","screencap","-p"])


@unittest.skipIf(cv2 is None,"capture dependencies unavailable")
class PhoneVisionTests(unittest.TestCase):
    def setUp(self):
        from royale_ai.phone.profile import Profile, write_image, save_json
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root/"profile.json"
        rng = np.random.default_rng(42)
        self.assets = [rng.integers(0,255,(34,34,3),dtype=np.uint8) for _ in range(8)]
        self.anchors = [rng.integers(0,255,(25,25,3),dtype=np.uint8) for _ in range(2)]
        full = np.full((14,200,3),(200,20,180),np.uint8)
        write_image(self.root/"bar.png",full)
        data = {"schema":1,"serial":"usb-device","width":240,"height":500,
                "arena":[10,45,220,300],"deploy":[25,210,190,115],
                "slots":[[10+i*55,375,34,34] for i in range(4)],
                "elixir":[20,460,200,14],"elixir_full":"bar.png","anchors":[],"cards":[]}
        for i,anchor in enumerate(self.anchors):
            path = f"anchor{i}.png"
            write_image(self.root/path,anchor)
            data["anchors"].append({"rect":[15+i*180,8,25,25],"image":path})
        for i,card in enumerate(self.assets):
            path = f"card{i}.png"
            write_image(self.root/path,card)
            data["cards"].append({"name":f"Card {i}","cost":3 if i==0 else 5,
                                  "role":"hybrid","strength":.8 if i==0 else .5,"image":path})
        self.data = data
        save_json(self.path,data)
        self.profile = Profile.load(self.path)
        from royale_ai.phone.vision import Vision
        self.vision = Vision(self.profile)

    def frame(self, hand=(0,1,2,3), elixir=10, *, anchors=True):
        p = self.profile
        frame = np.zeros((p.height,p.width,3),np.uint8)
        if anchors:
            for (r,_),image in zip(p.anchors,self.anchors):
                r.crop(frame)[:] = image
        for r,i in zip(p.slots,hand):
            if i is not None:
                r.crop(frame)[:] = self.assets[i]
        p.elixir.crop(frame)[:,:elixir*20] = (200,20,180)
        return frame

    def test_full_frame_to_move(self):
        from royale_ai.phone.controller import plan_move
        scene = self.vision.analyse(self.frame(elixir=7))
        self.assertTrue(scene.battle)
        self.assertEqual(scene.elixir,7)
        self.assertEqual([s.card.name for s in scene.slots],["Card 0","Card 1","Card 2","Card 3"])
        move = plan_move(self.profile,scene)
        self.assertEqual(move.card,"Card 0")
        self.assertEqual(move.select,self.profile.slots[0].point())
        self.assertTrue(self.profile.deploy.x <= move.deploy[0] < self.profile.deploy.x+self.profile.deploy.w)

    def test_no_move_for_missing_anchor_unknown_cards_no_elixir_or_duplicate(self):
        from royale_ai.phone.controller import plan_move
        for frame in (self.frame(anchors=False), self.frame(hand=(None,1,2,3)),
                      self.frame(elixir=2),self.frame(hand=(0,0,2,3))):
            self.assertIsNone(plan_move(self.profile,self.vision.analyse(frame)))
        with self.assertRaises(ValueError):
            self.vision.analyse(np.zeros((500,241,3),np.uint8))

    def test_elixir_partial_and_gap(self):
        from royale_ai.phone.vision import read_elixir
        bar = self.profile.elixir.crop(self.frame(elixir=4)).copy()
        bar[:,80:88] = (200,20,180)
        self.assertEqual(read_elixir(bar,self.profile.elixir_full)[0],4)
        bar[:,100:120] = (200,20,180)
        self.assertIsNone(read_elixir(bar,self.profile.elixir_full)[0])

    def test_profile_rejects_bad_geometry_and_path_escape(self):
        from royale_ai.phone.profile import Profile,save_json
        self.data["deploy"]=[30,50,100,100]
        save_json(self.path,self.data)
        with self.assertRaises(ValueError):
            Profile.load(self.path)
        self.data["deploy"]=[25,210,190,115]
        self.data["cards"][0]["image"]="../other.png"
        save_json(self.path,self.data)
        with self.assertRaises(ValueError):
            Profile.load(self.path)

    def test_full_fake_usb_flow_confirm_and_cooldown(self):
        from royale_ai.phone.controller import Controller
        frame = self.frame()
        class Phone:
            taps = []
            def capture_game(inner):
                return frame
            def tap(inner,x,y,**kwargs):
                inner.taps.append((x,y))
        phone = Phone()
        now = [0.]
        ctrl = Controller(self.profile,clock=lambda:now[0])
        status,move = ctrl.consider(self.vision.analyse(frame))
        self.assertEqual(status,"ready")
        self.assertEqual(ctrl.dispatch(phone,self.vision,move,sleep=lambda x:None),"sent")
        self.assertEqual(phone.taps,[move.select,move.deploy])
        self.assertEqual(ctrl.consider(self.vision.analyse(frame))[0],"confirming")
        confirmed = self.vision.analyse(self.frame(hand=(4,1,2,3),elixir=7))
        self.assertEqual(ctrl.consider(confirmed)[0],"confirmed")
        self.assertEqual(ctrl.confirmed,1)
        self.assertEqual(ctrl.consider(confirmed)[0],"cooldown")
        self.assertEqual(len(phone.taps),2)

    def test_no_retry_after_confirmation_timeout_or_loss(self):
        from royale_ai.phone.controller import Controller
        frame = self.frame()
        class Phone:
            taps = []
            def capture_game(inner):
                return frame
            def tap(inner,x,y,**kwargs):
                inner.taps.append((x,y))
        phone = Phone()
        now = [0.]
        ctrl = Controller(self.profile,clock=lambda:now[0])
        _,move = ctrl.consider(self.vision.analyse(frame))
        ctrl.dispatch(phone,self.vision,move,sleep=lambda x:None)
        now[0] = 6.
        self.assertEqual(ctrl.consider(self.vision.analyse(frame))[0],"confirmation_timeout")
        self.assertTrue(ctrl.stopped)
        with self.assertRaises(RuntimeError):
            ctrl.dispatch(phone,self.vision,move,sleep=lambda x:None)
        self.assertEqual(len(phone.taps),2)

    def test_stale_move_and_changed_screen_after_first_tap(self):
        from royale_ai.phone.controller import Controller
        frames = [self.frame(elixir=1), self.frame(),self.frame(anchors=False)]
        class Phone:
            taps = []
            def capture_game(inner):
                return frames.pop(0)
            def tap(inner,x,y,**kwargs):
                inner.taps.append((x,y))
        phone = Phone()
        ctrl = Controller(self.profile)
        _,move = ctrl.consider(self.vision.analyse(self.frame()))
        self.assertEqual(ctrl.dispatch(phone,self.vision,move,sleep=lambda x:None),"stale")
        self.assertFalse(phone.taps)
        with self.assertRaises(RuntimeError):
            ctrl.dispatch(phone,self.vision,move,sleep=lambda x:None)
        self.assertEqual(phone.taps,[move.select])
        self.assertTrue(ctrl.stopped)

    def test_profile_arm_uses_shared_ready_gate(self):
        from royale_ai.phone.cli import run_loop
        from contextlib import ExitStack
        frames = iter([self.frame(anchors=False), self.frame(elixir=1),
                       self.frame(elixir=1), self.frame(elixir=1), self.frame(elixir=1)])
        keys = iter([ord("a"), ord("a"), 255, ord("a"), ord("q")])
        class Phone:
            serial = "usb-device"
            def capture_game(inner):
                return next(frames)
            def tap(inner, *a, **k):
                raise AssertionError("Unexpected tap")
        out = self.root / "manual"
        args = argparse.Namespace(execute=True, headless=False, interval=.25, max_seconds=10.,
                                   max_actions=3, record_every=0, profile=self.path, output=out)
        with ExitStack() as stack:
            for name in ("namedWindow", "imshow", "destroyAllWindows"):
                stack.enter_context(patch("cv2."+name))
            stack.enter_context(patch("cv2.waitKey", side_effect=lambda _:next(keys)))
            stack.enter_context(patch("cv2.getWindowProperty",return_value=1))
            stack.enter_context(patch("royale_ai.phone.cli._overlay",side_effect=lambda frame,*a: frame))
            self.assertEqual(run_loop(args,Phone()),0)
        events = [json.loads(row) for row in (out/"events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["frame"] for e in events if e["event"]=="armed"],[4])

    def test_observation_loop_sends_no_taps(self):
        from royale_ai.phone.cli import run_loop
        frame = self.frame()
        class Phone:
            serial = "usb-device"
            def capture_game(inner):
                return frame
            def tap(inner,*args,**kwargs):
                raise AssertionError("Observation must never tap")
        out = self.root/"run"
        args = argparse.Namespace(execute=False,headless=True,interval=.25,max_seconds=1,
                                   max_actions=3,record_every=0,profile=self.path,output=out)
        self.assertEqual(run_loop(args,Phone()),0)
        summary = json.loads((out/"summary.json").read_text())
        self.assertEqual(summary["actions_sent"],0)
        self.assertGreater(summary["frames"],0)
        self.assertEqual(summary["policy"],"baseline-v0.1")


if __name__ == "__main__":
    unittest.main()
