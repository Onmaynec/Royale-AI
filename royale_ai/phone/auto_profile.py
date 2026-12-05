"""Automatic calibration lifecycle: single valid live frame, validated atomic profile."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
import uuid

from .autocal import LayoutError, crop, detect_layout, read_visual_elixir


def save_auto_profile(path, serial, frame, layout):
    from .profile import Profile, save_json, write_image
    path=Path(path).resolve()
    h,w=frame.shape[:2]
    path.parent.mkdir(parents=True,exist_ok=True)
    prefix="auto-assets-"+uuid.uuid4().hex
    asset_dir=path.parent/prefix
    candidate=path.parent/(".candidate-"+uuid.uuid4().hex+".json")
    data={"schema":1,"mode":"automatic","serial":serial,"width":w,"height":h,
          "arena":list(layout.arena),"deploy":list(layout.deploy),
          "slots":[list(s) for s in layout.slots],"elixir":list(layout.elixir),
          "elixir_full":f"{prefix}/elixir.png","elixir_reference_kind":"geometry_sample",
          "anchors":[],"cards":[]}
    try:
        # Validate before touching an existing profile or its assets.
        # Keep the existing profile schema; the PNG is now a geometry sample.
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
    print("Автокалибровка в текущем тренировочном бою. "
          "Останавливать бой или ждать 10/10 эликсира не нужно.",flush=True)
    deadline=clock()+timeout
    last_reason=None
    last_frame=None
    battle_candidate=None
    while clock()<deadline:
        frame=client.capture_game()
        last_frame=frame
        try:
            layout=detect_layout(frame)
        except LayoutError as exc:
            reason=str(exc)
            # Keep a more informative battle-like frame if the match ends
            # before calibration succeeds, rather than only the result screen.
            if not reason.startswith("Панель карт"):
                battle_candidate=(frame.copy(),reason)
            if reason!=last_reason:
                print(reason,flush=True)
                last_reason=reason
        else:
            profile=save_auto_profile(path,client.serial,frame,layout)
            estimate=read_visual_elixir(crop(frame,layout.elixir))[0]
            print("Готово: арена, река, зона размещения, 4 слота, полоса эликсира и 2 якоря найдены автоматически.",flush=True)
            print(f"Текущий эликсир: {estimate if estimate is not None else 'не определён'}. "
                  f"Профиль: {profile.path}.",flush=True)
            return profile
        sleep(.45)
    from .profile import save_json, write_image
    debug=Path("reports/phone")/("autocal-"+datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    if last_frame is not None:
        diagnostic,reason=battle_candidate if battle_candidate is not None else (last_frame,last_reason)
        write_image(debug/"frame.png",diagnostic)
        if battle_candidate is not None:
            write_image(debug/"last.png",last_frame)
        save_json(debug/"summary.json",{"status":"timeout","reason":reason,
                  "last_reason":last_reason,"resolution":list(diagnostic.shape[:2][::-1])})
    raise ValueError("Автокалибровка не завершилась за заданное время. "
                     f"Последний статус: {last_reason or 'нет подтверждённого кадра'}. "
                     f"Диагностика автоматически сохранена: {debug}")
