"""Automatic calibration lifecycle: stable frames, validated atomic profile."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
import uuid

from .autocal import LayoutError, crop, detect_layout, read_visual_elixir
from .profile import Profile, save_json, write_image
from .vision import similarity


def stable_layout(old, new, first, second):
    if first.shape!=second.shape:
        return False
    tolerance=max(2,round(first.shape[1]*.006))
    a=(old.arena,old.deploy,*old.slots,old.elixir,*old.anchors)
    b=(new.arena,new.deploy,*new.slots,new.elixir,*new.anchors)
    if any(abs(x-y)>tolerance for ra,rb in zip(a,b) for x,y in zip(ra,rb)):
        return False
    return all(similarity(crop(first,ra),crop(second,rb))>=.85
               for ra,rb in zip(old.anchors,new.anchors))


def save_auto_profile(path, serial, frame, layout):
    path=Path(path).resolve()
    h,w=frame.shape[:2]
    path.parent.mkdir(parents=True,exist_ok=True)
    prefix="auto-assets-"+uuid.uuid4().hex
    asset_dir=path.parent/prefix
    candidate=path.parent/(".candidate-"+uuid.uuid4().hex+".json")
    data={"schema":1,"mode":"automatic","serial":serial,"width":w,"height":h,
          "arena":list(layout.arena),"deploy":list(layout.deploy),
          "slots":[list(s) for s in layout.slots],"elixir":list(layout.elixir),
          "elixir_full":f"{prefix}/elixir.png","anchors":[],"cards":[]}
    try:
        # Validate before touching an existing profile or its assets.
        bar=crop(frame,layout.elixir)
        if read_visual_elixir(bar,bar)[0]!=10:
            raise LayoutError("Эталон полной полосы эликсира не подтверждён.")
        write_image(path.parent/data["elixir_full"],crop(frame,layout.elixir))
        for i,rect in enumerate(layout.anchors):
            name=f"{prefix}/anchor-{i}.png"
            write_image(path.parent/name,crop(frame,rect))
            data["anchors"].append({"rect":list(rect),"image":name})
        save_json(candidate,data)
        Profile.load(candidate)
        if path.exists():
            backup=path.with_name(path.stem+"-backup-"+uuid.uuid4().hex+".json")
            shutil.copy2(path,backup)
            print(f"Предыдущий профиль сохранён: {backup}",flush=True)
        candidate.replace(path)
    except BaseException:
        candidate.unlink(missing_ok=True)
        if asset_dir.exists():
            shutil.rmtree(asset_dir)
        raise
    return Profile.load(path)


def auto_calibrate(client, path, *, timeout=60., clock=time.monotonic, sleep=time.sleep):
    if not math.isfinite(timeout) or not 5<=timeout<=180:
        raise ValueError("Время автокалибровки должно быть от 5 до 180 секунд.")
    print("Автокалибровка: откройте тренировочный бой и не нажимайте карты. "
          "Программа сама дождётся полного эликсира.",flush=True)
    deadline=clock()+timeout
    previous=None
    last_reason=None
    last_frame=None
    while clock()<deadline:
        frame=client.capture_game()
        last_frame=frame
        try:
            layout=detect_layout(frame)
        except LayoutError as exc:
            previous=None
            reason=str(exc)
            if reason!=last_reason:
                print(reason,flush=True)
                last_reason=reason
        else:
            if previous is not None and stable_layout(previous[0],layout,previous[1],frame):
                profile=save_auto_profile(path,client.serial,frame,layout)
                print("Готово: арена, река, зона размещения, 4 слота, эликсир и 2 якоря найдены автоматически.",flush=True)
                print(f"Профиль: {profile.path}. Режим: визуальные слоты, без названий и цен карт.",flush=True)
                return profile
            previous=(layout,frame.copy())
            if last_reason!="stable":
                print("Геометрия найдена. Проверяю следующий кадр...",flush=True)
                last_reason="stable"
        sleep(.45)
    debug=Path("reports/phone")/("autocal-"+datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    if last_frame is not None:
        write_image(debug/"frame.png",last_frame)
        save_json(debug/"summary.json",{"status":"timeout","reason":last_reason,
                  "resolution":list(last_frame.shape[:2][::-1])})
    raise ValueError("Автокалибровка не завершилась за заданное время. "
                     f"Последний статус: {last_reason or 'нет подтверждённого кадра'}. "
                     f"Диагностика автоматически сохранена: {debug}")
