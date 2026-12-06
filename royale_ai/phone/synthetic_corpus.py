"""Детерминированные искусственные сцены, без игровых изображений.

Разметка задана параметрами генератора, а не результатом детектора.
Служит регрессией геометрии, не валидацией на реальной игре.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from .corpus import validate_manifest

SCENARIOS=("water_full","water_partial","empty","near_full","trench",
           "missing_slot","missing_divider","hidden_bar","chat","shadow",
           "lobby","result","landscape","duplicate_slot")


def _frame(scenario, seed, scale):
    import cv2
    rng=np.random.default_rng(seed)
    width,height=400,900
    level={"water_full":10,"water_partial":6,"empty":0,"near_full":9.85,
           "trench":8,"missing_slot":4,"missing_divider":7,"hidden_bar":5,
           "chat":6,"shadow":8,"duplicate_slot":3}.get(scenario,5)
    background=(int(rng.integers(43,57)),int(rng.integers(132,152)),int(rng.integers(96,116)))
    frame=np.full((height,width,3),background,np.uint8)
    labels={"hud":True,"geometry":True,"screen":"battle_hud","overlay":"none",
            "divider":"water","elixir":int(level),"battle_mode":None}
    labels.update({f"slot_{i}":True for i in range(1,5)})
    arena="water"
    frame[400:417,:]=(190,170,20)
    frame[760:,:]=(190,75,25)
    frame[760:770,:]=(235,120,40)
    frame[770:778,:]=(160,60,15)
    for i,center in enumerate((.308,.498,.688,.878)):
        a,b=round((center-.085)*width),round((center+.085)*width)
        # Independent procedural texture, no card identity or price.
        frame[778:858,a:b]=rng.integers(30,230,(80,b-a,3),dtype=np.uint8)
    frame[825:845,12:62:3]=(245,245,245)
    a,b=round(.278*width),round(.962*width)
    frame[872:889,a:b]=(70,35,20)
    frame[872:889,a:a+round((b-a)*level/10)]=(200,25,180)
    if scenario in {"trench","shadow"}:
        frame[:760]=(104,182,244)
        frame[370:410,:]=(52,82,112)
        if scenario=="trench":
            frame[366:414,60:104]=(130,190,224)
            frame[366:414,296:340]=(130,190,224)
            arena=labels["divider"]="dark_trench"
        else:
            arena="shadow"
            labels.update(geometry=False,screen="partial_hud",divider=None)
    if scenario=="missing_slot":
        frame[778:858,round(.603*width):round(.773*width)]=(190,75,25)
        labels.update(slot_3=False,screen="partial_hud")
    if scenario=="duplicate_slot":
        # Identical artwork in two slots is intentionally ambiguous.
        # Identical vertical gradient extends beyond both coordinate crops,
        # so the oracle does not depend on one-pixel rounding at scale 2.
        for center in (.308,.498):
            x1,x2=round((center-.085)*width),round((center+.085)*width)
            gradient=np.linspace(30,220,80,dtype=np.uint8)
            frame[778:858,x1:x2]=gradient[:,None,None]
        labels.update(slot_1=False,slot_2=False,screen="partial_hud")
    if scenario=="missing_divider":
        frame[400:417,:]=background
        labels.update(geometry=False,screen="partial_hud",divider=None)
    if scenario=="hidden_bar":
        frame[872:889,a:b]=(100,190,200)
        labels.update(geometry=False,screen="partial_hud",elixir=None)
    if scenario=="chat":
        for y in (790,834):
            for x in (82,188,294):
                frame[y:y+28,x:x+94]=(245,245,245)
        labels.update(screen="overlay",geometry=False,overlay="quick_chat",**{f"slot_{i}":False for i in range(1,5)})
    if scenario in {"lobby","result","landscape"}:
        frame[:]=(int(rng.integers(5,25)),int(rng.integers(5,30)),int(rng.integers(5,35)))
        if scenario=="lobby":
            frame[210:300,70:330]=(50,180,90)
        elif scenario=="result":
            frame[140:250,55:345]=(200,180,60)
        else:
            frame=frame.transpose(1,0,2).copy()
        labels={"hud":False,"geometry":False,"screen":scenario if scenario!="landscape" else "unknown",
                "overlay":None,"divider":None,"elixir":None,"battle_mode":None}
        labels.update({f"slot_{i}":None for i in range(1,5)})
        arena="not_applicable"
    # Ground truth for intentionally unsupported fields: unobservable.
    for field in ("troops","tower_health","timer",*[f"card_{i}" for i in range(1,5)],*[f"cost_{i}" for i in range(1,5)]):
        labels[field]=None
    if scale!=1:
        frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    return frame,labels,arena


def build(root):
    import cv2
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for split,seed_base,scale in (("dev",101,1),("test",10001,2)):
        for scenario_idx,scenario in enumerate(SCENARIOS):
            # Two consecutive frames from each scenario form one held-out session.
            for index in range(2):
                seed=seed_base+scenario_idx*17+index
                frame,labels,arena=_frame(scenario,seed,scale)
                # Additional 400x900 test sessions are independent of dev.
                if split=="test" and scenario_idx%3==0:
                    frame,labels,arena=_frame(scenario,seed,1)
                ok,encoded=cv2.imencode(".png",frame)
                if not ok:
                    raise RuntimeError("Не удалось записать искусственный кадр.")
                raw=encoded.tobytes()
                name=f"{split}/{scenario}-{index:02}.png"
                path=root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(raw)
                rows.append(dict(file=name,session=f"{split}-{scenario}",index=index,split=split,
                    provenance="synthetic",sha256=hashlib.sha256(raw).hexdigest(),
                    scenario=scenario,arena=arena,labels=labels))
    manifest={"schema":1,"description":"Procedural synthetic HUD; no game assets or real accuracy claim.", "frames":rows}
    validate_manifest(manifest)
    path=root/"manifest.json"
    with path.open("x",encoding="utf-8") as stream:
        json.dump(manifest,stream,ensure_ascii=False,indent=2)
    return path
