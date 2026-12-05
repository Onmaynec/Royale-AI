"""Synthetic geometry fixtures, with no copied game assets."""
import importlib.util
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from royale_ai.phone.autocal import (
    LayoutError, appearance_score, appearance_signature, crop, detect_layout,
    read_visual_elixir,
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

    def test_bad_card_or_missing_static_label_rejected(self):
        f=make_frame()
        layout=detect_layout(f)
        crop(f,layout.slots[2])[:]=(190,75,25)
        with self.assertRaisesRegex(LayoutError,"слоте 3"):
            detect_layout(f)
        f=make_frame()
        crop(f,layout.anchors[1])[:]=(190,75,25)
        with self.assertRaisesRegex(LayoutError,"устойчивых"):
            detect_layout(f)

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
