"""Synthetic geometry fixtures, with no copied game assets."""
import importlib.util
import tempfile
from pathlib import Path
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from royale_ai.phone.autocal import (
    LayoutError, appearance_score, appearance_signature, crop, detect_layout,
    read_visual_elixir, scan_layout,
)


def make_frame(elixir=10, *, scale=1, seed=13):
    w,h=400,900
    rng=np.random.default_rng(seed)
    f=np.full((h,w,3),(50,145,105),np.uint8)
    f[400:417,:]=(190,170,20)      # river
    f[760:,:]=(190,75,25)         # lower HUD
    f[760:770,:]=(235,120,40)
    f[770:778,:]=(160,60,15)
    for i,center in enumerate((.308,.498,.688,.878)):
        x1,x2=round((center-.085)*w),round((center+.085)*w)
        f[778:858,x1:x2]=rng.integers(30,230,(80,x2-x1,3),dtype=np.uint8)
    # Static next-card label, independent of the four art crops.
    f[825:845,12:62:3]=(245,245,245)
    x1,x2=round(.278*w),round(.962*w)
    f[872:889,x1:x2]=(70,35,20)
    f[872:889,x1:x1+round((x2-x1)*elixir/10)]=(200,25,180)
    return np.repeat(np.repeat(f,scale,axis=0),scale,axis=1)


class GeometryTests(unittest.TestCase):
    def test_find_all_regions_and_scale(self):
        for scale in (1,2,3):
            with self.subTest(scale=scale):
                f=make_frame(scale=scale)
                layout=detect_layout(f)
                self.assertEqual(len(layout.slots),4)
                self.assertEqual(len(layout.anchors),2)
                self.assertEqual(layout.arena[3],760*scale)
                self.assertGreater(layout.deploy[1],417*scale)
                self.assertLess(layout.deploy[1]+layout.deploy[3],500*scale)
                self.assertEqual(read_visual_elixir(crop(f,layout.elixir),crop(f,layout.elixir))[0],10)
                centers=[x+w/2 for x,y,w,h in layout.slots]
                self.assertEqual(centers,sorted(centers))

    def test_all_elixir_levels_calibrate_same_geometry(self):
        for scale in (1,2):
            area=detect_layout(make_frame(scale=scale)).elixir
            for n in range(11):
                with self.subTest(elixir=n,scale=scale):
                    f=make_frame(n,scale=scale)
                    layout=detect_layout(f)
                    self.assertEqual(layout.elixir,area)
                    self.assertEqual(read_visual_elixir(crop(f,area))[0],n)

    def test_nearly_full_bar_calibrates_but_does_not_report_ten(self):
        f=make_frame(9.8)
        layout=detect_layout(f)
        self.assertEqual(read_visual_elixir(crop(f,layout.elixir))[0],9)

    def test_combat_occlusion_does_not_require_clean_field(self):
        f=make_frame(4)
        # Troops obscure the middle half of the river, and most of the grass.
        f[395:424,105:295]=(45,55,180)
        f[434:485,100:270]=(48,60,180)
        # Animation obscures part of the blue separator.
        f[760:778,145:250]=(45,55,180)
        layout=detect_layout(f)
        self.assertEqual(read_visual_elixir(crop(f,layout.elixir))[0],4)

    def test_desert_trench_with_bridges_without_green_or_blue(self):
        for scale in (1,2,3):
            f=make_frame(8,scale=scale)
            f[:760*scale]=(104,182,244)
            f[370*scale:410*scale,:]=(52,82,112)
            f[366*scale:414*scale,60*scale:104*scale]=(130,190,224)
            f[366*scale:414*scale,296*scale:340*scale]=(130,190,224)
            scan=scan_layout(f)
            self.assertEqual(scan.divider_kind,"dark_trench")
            self.assertEqual(scan.divider,(370*scale,410*scale))
            self.assertIsNotNone(scan.layout)
            self.assertGreater(scan.deploy[1],410*scale)
            self.assertEqual(scan.level,8)
            self.assertTrue(all(scan.slot_visible))

    def test_dark_shadow_without_crossings_is_not_river(self):
        f=make_frame(8)
        f[:760]=(104,182,244)
        f[370:410,:]=(52,82,112)
        scan=scan_layout(f)
        self.assertIsNone(scan.deploy)
        self.assertIsNone(scan.divider_kind)
        self.assertEqual(scan.level,8)

    def test_water_and_non_green_ground(self):
        f=make_frame(6)
        f[:400]=(104,182,244)
        f[417:760]=(104,182,244)
        scan=scan_layout(f)
        self.assertEqual(scan.divider_kind,"water")
        self.assertIsNotNone(scan.layout)

    def test_invalid_bar_not_treated_as_empty(self):
        f=make_frame(0)
        layout=detect_layout(f)
        crop(f,layout.elixir)[:]=(100,190,200)
        self.assertIsNone(read_visual_elixir(crop(f,layout.elixir))[0])
        with self.assertRaisesRegex(LayoutError,"эликсира"):
            detect_layout(f)

    def test_non_game_and_missing_river_rejected(self):
        with self.assertRaises(LayoutError):
            detect_layout(np.zeros((900,400,3),np.uint8))
        f=make_frame()
        f[400:417,:]=(50,145,105)
        with self.assertRaisesRegex(LayoutError,"Река"):
            detect_layout(f)
        with self.assertRaises(LayoutError):
            detect_layout(np.zeros((400,900,3),np.uint8))

    def test_missing_card_not_a_geometry_failure(self):
        for i in range(4):
            f=make_frame(6)
            layout=detect_layout(f)
            crop(f,layout.slots[i])[:]=(190,75,25)
            scan=scan_layout(f)
            self.assertEqual(scan.layout,layout)
            self.assertEqual(scan.slot_visible,tuple(j!=i for j in range(4)))
            self.assertEqual(scan.level,6)

    def test_missing_river_or_anchor_or_bar_only_affects_that_region(self):
        f=make_frame(6)
        layout=detect_layout(f)
        f[400:417,:]=(50,145,105)
        scan=scan_layout(f)
        self.assertIsNone(scan.layout)
        self.assertIsNone(scan.deploy)
        self.assertEqual(scan.level,6)
        self.assertTrue(all(scan.slot_visible))
        f=make_frame(6)
        crop(f,layout.anchors[1])[:]=(190,75,25)
        scan=scan_layout(f)
        self.assertIsNone(scan.layout)
        self.assertEqual(len(scan.anchors),1)
        self.assertEqual(scan.level,6)
        f=make_frame(6)
        crop(f,layout.elixir)[:]=(100,190,200)
        scan=scan_layout(f)
        self.assertIsNone(scan.layout)
        self.assertIsNone(scan.level)
        self.assertTrue(all(scan.slot_visible))
        self.assertIsNotNone(scan.deploy)

    def test_training_exit_button_and_dealing_animation(self):
        # Regression based on measured geometry of the actual training HUD:
        # the exit button interrupts the left pane and two cards are not dealt.
        # This fixture uses only synthetic colors and random card textures.
        for scale in (1,2,3):
            f=make_frame(7,scale=scale)
            layout=detect_layout(f)
            f[772*scale:820*scale,8*scale:68*scale]=(135,45,165)
            for i in (2,3):
                crop(f,layout.slots[i])[:]=(190,75,25)
            left=f[760*scale:820*scale,8*scale:68*scale].astype(np.int16)
            b,g,r=left.transpose(2,0,1)
            # Old v0.5.4 continuity requirement was >=60% blue here.
            self.assertLess(float(((b>g+15)&(b>r+35)&(b>70)).mean()),.60)
            scan=scan_layout(f)
            self.assertEqual(scan.hud_y,760*scale)
            self.assertIsNotNone(scan.layout)
            self.assertEqual(scan.level,7)
            self.assertEqual(scan.slot_visible,(True,True,False,False))

    def test_partially_hidden_header_uses_left_pane_and_bar(self):
        f=make_frame(6)
        f[760:778,100:320]=(35,60,180)
        scan=scan_layout(f)
        self.assertIsNotNone(scan.layout)
        self.assertEqual(scan.level,6)

    def test_quick_chat_buttons_are_not_cards(self):
        for scale in (1,2,3):
            f=make_frame(6,scale=scale)
            layout=detect_layout(f)
            # Two rows of broad, bright, separated chat buttons.
            for y in (790,834):
                for x in (82,188,294):
                    f[y*scale:(y+28)*scale,x*scale:(x+94)*scale]=(245,245,245)
            scan=scan_layout(f)
            self.assertEqual(scan.hand_overlay,"quick_chat")
            self.assertEqual(scan.level,6)
            self.assertEqual(scan.slot_visible,(False,)*4)
            self.assertIsNone(scan.layout)
        f=make_frame(6)
        f[790:818,82:376]=(245,245,245)
        self.assertIsNone(scan_layout(f).hand_overlay)

    def test_disconnected_elixir_cells_return_unknown(self):
        f=make_frame()
        rect=detect_layout(f).elixir
        full=crop(f,rect).copy()
        bad=full.copy()
        bad[:,bad.shape[1]//3:bad.shape[1]//2]=(70,35,20)
        self.assertIsNone(read_visual_elixir(bad,full)[0])

    def test_visual_identity_distinguishes_cards_and_brightness(self):
        frame=make_frame()
        layout=detect_layout(frame)
        a=crop(frame,layout.slots[0])
        b=crop(frame,layout.slots[1])
        sig=appearance_signature(a)
        self.assertGreater(appearance_score(sig,appearance_signature((a*.7).astype(np.uint8))),.95)
        self.assertLess(appearance_score(sig,appearance_signature(b)),.55)
        self.assertIsNone(appearance_signature(np.zeros_like(a)))


class CalibrationLifecycleTests(unittest.TestCase):
    def test_first_partial_frame_is_saved_without_wait_or_touch(self):
        from royale_ai.phone.auto_profile import auto_calibrate
        for level in (0,3,6,9,10):
            with self.subTest(level=level):
                frame=make_frame(level)
                def capture():
                    client.calls+=1
                    if client.calls!=1:
                        raise AssertionError("should not wait for another frame")
                    return frame
                client=SimpleNamespace(serial="test",calls=0,capture_game=capture)
                def fail_sleep(_):
                    raise AssertionError("should not wait for full elixir")
                with patch("royale_ai.phone.auto_profile.save_auto_profile") as save:
                    save.return_value=SimpleNamespace(path=Path("auto.json"))
                    auto_calibrate(client,Path("auto.json"),sleep=fail_sleep)
                    save.assert_called_once()
                    _,serial,saved,layout=save.call_args.args
                    self.assertEqual(serial,"test")
                    self.assertIs(saved,frame)
                    self.assertEqual(read_visual_elixir(crop(saved,layout.elixir))[0],level)


class LiveLoopTests(unittest.TestCase):
    def test_lobby_missing_slot_combat_results_and_next_battle(self):
        from royale_ai.phone.live import run_live
        from royale_ai.phone.adb import AdbError
        menu=np.zeros((900,400,3),np.uint8)
        f=make_frame(6)
        layout=detect_layout(f)
        missing=f.copy()
        crop(missing,layout.slots[1])[:]=(190,75,25)
        combat=f.copy()
        combat[400:417,:]=(50,145,105)
        frames=[menu,missing,combat,menu,AdbError("foreground lost"),make_frame(4)]
        class Phone:
            serial="test-phone"
            def capture_game(self):
                frame=frames.pop(0)
                if isinstance(frame,Exception):
                    raise frame
                return frame
            def tap(self,*args,**kwargs):
                raise AssertionError("observation must never tap")
        elapsed=[0.]
        def sleep(seconds):
            elapsed[0]+=seconds
        def write_png(path,frame):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"fixture")
        with tempfile.TemporaryDirectory() as work:
            out=Path(work)/"run"
            args=SimpleNamespace(execute=False,headless=True,interval=1.,max_seconds=6.,
                                 max_actions=3,record_every=0,profile=None,output=out)
            result=run_live(args,Phone(),clock=lambda:elapsed[0],sleep=sleep,write_png=write_png)
            self.assertEqual(result,0)
            events=[json.loads(line) for line in (out/"events.jsonl").read_text().splitlines()]
            scenes=[event["scene"] for event in events if event["event"]=="frame"]
            self.assertEqual(len(scenes),6)
            self.assertFalse(scenes[0]["hud_detected"])
            self.assertEqual(scenes[1]["elixir"],6)
            self.assertEqual([x["visible"] for x in scenes[1]["slots"]],[True,False,True,True])
            self.assertFalse(scenes[2]["battle"])
            self.assertEqual(scenes[2]["elixir"],6)
            self.assertFalse(scenes[3]["hud_detected"])
            self.assertFalse(scenes[4]["hud_detected"])
            self.assertTrue(scenes[5]["battle"])
            self.assertEqual(scenes[5]["elixir"],4)
            summary=json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["actions_sent"],0)
            self.assertEqual(summary["captured_frames"],5)
            from royale_ai import __version__
            from royale_ai.phone.autocal import VISION_REVISION
            self.assertEqual(summary["software_version"],__version__)
            self.assertEqual(summary["vision_revision"],VISION_REVISION)
            self.assertEqual(events[0]["software_version"],__version__)
            self.assertEqual(summary["stop_reason"],"time_limit")
            self.assertEqual(len(list((out/"diagnostics").glob("*.png"))),4)

    def test_no_calibration_timeout_for_more_than_sixty_seconds(self):
        from royale_ai.phone.live import run_live
        menu=np.zeros((300,240,3),np.uint8)
        f=make_frame(2)
        elapsed=[0.]
        captured=[]
        def capture():
            captured.append(elapsed[0])
            return menu if elapsed[0]<61 else f
        def sleep(seconds):
            elapsed[0]+=seconds
        def write_png(path,frame):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"fixture")
        client=SimpleNamespace(serial="test",capture_game=capture)
        with tempfile.TemporaryDirectory() as work:
            args=SimpleNamespace(execute=False,headless=True,interval=1.,max_seconds=63.,
                                 max_actions=3,record_every=0,profile=None,output=Path(work)/"run")
            self.assertEqual(run_live(args,client,clock=lambda:elapsed[0],sleep=sleep,write_png=write_png),0)
            summary=json.loads((args.output/"summary.json").read_text())
            self.assertEqual(summary["captured_frames"],63)
            self.assertEqual(summary["last_scene"]["elixir"],2)
            self.assertTrue(summary["last_scene"]["battle"])
            pngs=sorted((args.output/"diagnostics").glob("*.png"))
            self.assertGreaterEqual(len(pngs),4)
            self.assertLessEqual(len(pngs),12)
            first=json.loads(pngs[0].with_suffix(".json").read_text())
            self.assertIn("resolution",first)

    def test_gui_preview_does_not_arm_when_slot_missing(self):
        import sys
        from royale_ai.phone.live import run_live
        f=make_frame()
        crop(f,detect_layout(f).slots[1])[:]=(190,75,25)
        menu=np.zeros_like(f)
        frames=[menu,f,f]
        keys=iter([ord("a"),ord("a"),ord("q")])
        displayed=[]
        fake_cv2=SimpleNamespace(WINDOW_AUTOSIZE=1,WND_PROP_VISIBLE=1,
            namedWindow=lambda *args:None,imshow=lambda name,frame:displayed.append(frame),
            waitKey=lambda _:next(keys),getWindowProperty=lambda *args:1,destroyAllWindows=lambda:None)
        def forbid(*args,**kwargs):
            raise AssertionError("incomplete frame must never arm or tap")
        client=SimpleNamespace(serial="test",capture_game=lambda:frames.pop(0),tap=forbid)
        def write_png(path,frame):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"fixture")
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules,{"cv2":fake_cv2}), \
                patch("royale_ai.phone.live._overlay",side_effect=lambda frame,*args:frame), \
                patch("royale_ai.phone.live._build_guard",side_effect=forbid):
            args=SimpleNamespace(execute=True,headless=False,interval=.6,max_seconds=60.,
                                 max_actions=3,record_every=0,profile=None,output=Path(work)/"run")
            self.assertEqual(run_live(args,client,sleep=lambda _:None,write_png=write_png),0)
            self.assertEqual(len(displayed),3)
            self.assertIs(displayed[0],menu)
            summary=json.loads((args.output/"summary.json").read_text())
            self.assertEqual(summary["actions_sent"],0)
            self.assertEqual(summary["stop_reason"],"user_stop")

    def test_auto_arm_waits_then_dispatches_and_confirms_without_keyboard(self):
        import sys
        from royale_ai.phone.live import run_live
        menu=np.zeros((900,400,3),np.uint8)
        partial=make_frame(7)
        crop(partial,detect_layout(partial).slots[1])[:]=(190,75,25)
        ready=make_frame(8)
        full=make_frame(10)
        changed=make_frame(6)
        layout=detect_layout(full)
        crop(changed,layout.slots[0])[:]=crop(make_frame(seed=999),layout.slots[0])
        # Each iteration captures one frame, dispatch captures two more.
        frames=[menu,partial,ready,full,full,full,changed,changed,menu,full]
        taps=[]
        calls=[]
        elapsed=[0.]
        def capture():
            frame=frames.pop(0)
            calls.append(frame)
            return frame
        client=SimpleNamespace(serial="test",capture_game=capture,
                               tap=lambda x,y,**kwargs:taps.append((len(calls),x,y)))
        keys=iter([255]*7+[ord("q")])
        fake_cv2=SimpleNamespace(WINDOW_AUTOSIZE=1,WND_PROP_VISIBLE=1,
            namedWindow=lambda *args:None,imshow=lambda *args:None,
            waitKey=lambda _:next(keys),getWindowProperty=lambda *args:1,destroyAllWindows=lambda:None)
        def rect(r):
            x,y,w,h=r
            return SimpleNamespace(point=lambda a=.5,b=.5:(round(x+a*(w-1)),round(y+b*(h-1))))
        def build_guard(serial,frame,geometry):
            profile=SimpleNamespace(automatic=True,width=400,height=900,
                slots=tuple(rect(r) for r in geometry.slots),deploy=rect(geometry.deploy),anchor_threshold=.9)
            def analyse(f):
                scan=scan_layout(f)
                slots=tuple(SimpleNamespace(index=i,card=None,appearance=appearance_signature(crop(f,r)) if v else None,visible=v)
                            for i,(r,v) in enumerate(zip(scan.slots,scan.slot_visible)))
                return SimpleNamespace(battle=scan.layout is not None,elixir=scan.level,slots=slots,lane=None,pressure=0.)
            return profile,SimpleNamespace(analyse=analyse,anchor_scores=lambda _:(1.,1.))
        def sleep(seconds):
            elapsed[0]+=seconds
        def write_png(path,frame):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"fixture")
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules,{"cv2":fake_cv2}), \
                patch("royale_ai.phone.live._overlay",side_effect=lambda frame,*args:frame), \
                patch("royale_ai.phone.live._build_guard",side_effect=build_guard) as build:
            args=SimpleNamespace(execute=True,auto_arm=True,headless=False,interval=.6,max_seconds=60.,
                                 max_actions=3,record_every=0,profile=None,output=Path(work)/"run")
            self.assertEqual(run_live(args,client,clock=lambda:elapsed[0],sleep=sleep,write_png=write_png),0)
            self.assertEqual(len(taps),2)
            self.assertEqual([x[0] for x in taps],[5,6])
            build.assert_called_once()
            events=[json.loads(line) for line in (args.output/"events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(e["event"]=="armed" for e in events),1)
            self.assertEqual(sum(e["event"]=="dispatch_sent" for e in events),1)
            self.assertEqual(sum(e["event"]=="placement_confirmed" for e in events),1)
            summary=json.loads((args.output/"summary.json").read_text())
            self.assertTrue(summary["auto_arm"])
            self.assertTrue(summary["armed_once"])
            self.assertTrue(summary["execution_locked"])
            self.assertEqual(summary["placements_confirmed"],1)

    def test_auto_arm_requires_explicit_execute_and_live_mode(self):
        from royale_ai.phone.cli import run_loop
        args=SimpleNamespace(execute=False,auto_arm=True,headless=False,interval=.6,max_seconds=1,
                             max_actions=1,record_every=0,profile=None,output=None)
        with self.assertRaisesRegex(ValueError,"--auto-arm"):
            run_loop(args,object())
        args.execute=True
        args.profile=Path("manual.json")
        with self.assertRaisesRegex(ValueError,"--auto-arm"):
            run_loop(args,object())

    def test_default_run_dispatches_live_without_loading_profile(self):
        from royale_ai.phone.cli import run_loop
        args=SimpleNamespace(execute=False,headless=True,interval=.6,max_seconds=1,
                             max_actions=1,record_every=0,profile=None,output=None)
        with patch("royale_ai.phone.live.run_live",return_value=0) as run:
            self.assertEqual(run_loop(args,object()),0)
            run.assert_called_once()

class AutoControllerLogicTests(unittest.TestCase):
    def setUp(self):
        from royale_ai.phone.controller import Controller
        f=make_frame()
        self.layout=detect_layout(f)
        self.signatures=[appearance_signature(crop(f,r)) for r in self.layout.slots]
        def make_rect(r):
            x,y,w,h=r
            return SimpleNamespace(point=lambda a=.5,b=.5:(round(x+a*(w-1)),round(y+b*(h-1))))
        self.profile=SimpleNamespace(automatic=True,width=f.shape[1],height=f.shape[0],
            slots=tuple(make_rect(r) for r in self.layout.slots),deploy=make_rect(self.layout.deploy),
            anchor_threshold=.9)
        self.ctrl=Controller(self.profile)
        self.taps=[]
        self.current=self.scene()

    def scene(self, *, elixir=10, change=False, visible=True):
        sigs=self.signatures.copy()
        if change:
            sigs[0]=appearance_signature(crop(make_frame(seed=71),self.layout.slots[0]))
        slots=tuple(SimpleNamespace(index=i,card=None,appearance=s if visible else None,visible=visible)
                    for i,s in enumerate(sigs))
        return SimpleNamespace(battle=True,elixir=elixir,slots=slots,lane=None)

    def test_auto_move_requires_full_elixir_and_all_four_slots(self):
        from royale_ai.phone.controller import plan_move
        self.assertIsNone(plan_move(self.profile,self.scene(elixir=9)))
        self.assertIsNone(plan_move(self.profile,self.scene(visible=False)))
        move=plan_move(self.profile,self.scene())
        self.assertIsNone(move.cost)
        self.assertEqual(move.slot,0)

    def test_slow_foreground_query_is_not_frame_age(self):
        from royale_ai.phone.controller import Controller
        now=[0.]
        ctrl=Controller(self.profile,clock=lambda:now[0],confirm_timeout=12.)
        client=SimpleNamespace(tap=lambda x,y,**kwargs:self.taps.append((x,y)))
        def capture():
            # 1.5s pre-capture window check, 1.1s actual acquisition/post-check.
            now[0]+=1.5
            client.last_frame_started=now[0]
            now[0]+=1.1
            return None
        client.capture_game=capture
        vision=SimpleNamespace(analyse=lambda _:self.current,anchor_scores=lambda _:(1.,1.))
        status,move=ctrl.consider(self.scene())
        self.assertEqual(status,"ready")
        self.assertEqual(ctrl.dispatch(client,vision,move,sleep=lambda _:None),"sent")
        self.assertEqual(len(self.taps),2)
        self.assertEqual(ctrl.hold_geometry(),"geometry_wait")
        now[0]+=13.
        self.assertEqual(ctrl.hold_geometry(),"confirmation_timeout")
        self.assertTrue(ctrl.stopped)
        self.assertEqual(len(self.taps),2)

    def test_actual_frame_age_still_blocks_stale_taps(self):
        from royale_ai.phone.controller import Controller
        now=[0.]
        ctrl=Controller(self.profile,clock=lambda:now[0])
        client=SimpleNamespace(tap=lambda x,y,**kwargs:self.taps.append((x,y)))
        def capture():
            now[0]+=1.
            client.last_frame_started=now[0]
            now[0]+=2.5
            return None
        client.capture_game=capture
        vision=SimpleNamespace(analyse=lambda _:self.current,anchor_scores=lambda _:(1.,1.))
        _,move=ctrl.consider(self.scene())
        self.assertEqual(ctrl.dispatch(client,vision,move,sleep=lambda _:None),"stale")
        self.assertFalse(self.taps)

    def test_stale_card_never_taps_and_confirmation_is_two_frames(self):
        client=SimpleNamespace(capture_game=lambda:None,tap=lambda x,y,**kwargs:self.taps.append((x,y)))
        vision=SimpleNamespace(analyse=lambda _:self.current,anchor_scores=lambda _:(1.,1.))
        status,move=self.ctrl.consider(self.scene())
        self.assertEqual(status,"ready")
        self.current=self.scene(change=True)
        self.assertEqual(self.ctrl.dispatch(client,vision,move,sleep=lambda _:None),"stale")
        self.assertFalse(self.taps)
        self.current=self.scene()
        self.assertEqual(self.ctrl.dispatch(client,vision,move,sleep=lambda _:None),"sent")
        self.assertEqual(len(self.taps),2)
        self.assertEqual(self.ctrl.consider(self.scene(elixir=6))[0],"confirming")
        changed=self.scene(elixir=6,change=True)
        self.assertEqual(self.ctrl.consider(changed)[0],"confirming")
        self.assertEqual(self.ctrl.consider(changed)[0],"confirmed")
        self.assertEqual(self.ctrl.confirmed,1)


@unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed")
class AutomaticFlowTests(unittest.TestCase):
    def test_profile_created_without_card_templates_and_old_profile_preserved(self):
        from royale_ai.phone.auto_profile import auto_calibrate
        f=make_frame()
        class Client:
            serial="test-phone"
            frames=[make_frame(6)]
            def capture_game(self):
                return self.frames.pop(0)
            def tap(self,*args,**kwargs):
                raise AssertionError("calibration must not tap")
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/"auto_profile.json"
            path.write_text("prior profile",encoding="utf-8")
            profile=auto_calibrate(Client(),path,sleep=lambda _:None)
            self.assertTrue(profile.automatic)
            self.assertFalse(profile.cards)
            from royale_ai.phone.vision import Vision
            self.assertEqual(Vision(profile).analyse(make_frame(6)).elixir,6)
            self.assertEqual(Vision(profile).analyse(make_frame(10)).elixir,10)
            backup=list(Path(work).glob("auto_profile-backup-*.json"))
            self.assertEqual(len(backup),1)
            self.assertEqual(backup[0].read_text(),"prior profile")

    def test_auto_controller_slot_confirmation_without_named_cards(self):
        from royale_ai.phone.auto_profile import save_auto_profile
        from royale_ai.phone.controller import Controller,plan_move
        from royale_ai.phone.vision import Vision
        f=make_frame()
        with tempfile.TemporaryDirectory() as work:
            partial=make_frame(3)
            profile=save_auto_profile(Path(work)/"auto.json","test",partial,detect_layout(partial))
            vision=Vision(profile)
            scene=vision.analyse(f)
            self.assertTrue(scene.battle)
            self.assertTrue(all(s.visible and s.card is None for s in scene.slots))
            move=plan_move(profile,scene)
            self.assertIsNone(move.cost)
            self.assertIsNone(plan_move(profile,vision.analyse(make_frame(6))))
            ctrl=Controller(profile)
            class Client:
                taps=[]
                def capture_game(self):
                    return f
                def tap(self,x,y,**kwargs):
                    self.taps.append((x,y))
            c=Client()
            status,planned=ctrl.consider(scene)
            self.assertEqual(status,"ready")
            self.assertEqual(ctrl.dispatch(c,vision,planned,sleep=lambda _:None),"sent")
            self.assertEqual(len(c.taps),2)
            changed=make_frame(6,seed=13)
            rect=detect_layout(f).slots[0]
            crop(changed,rect)[:]=crop(make_frame(seed=999),rect)
            after=vision.analyse(changed)
            self.assertEqual(ctrl.consider(after)[0],"confirming")
            self.assertEqual(ctrl.consider(after)[0],"confirmed")
            self.assertEqual(ctrl.confirmed,1)


if __name__=="__main__":
    unittest.main()
