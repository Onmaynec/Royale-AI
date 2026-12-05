"""Read-only replay of saved Android diagnostics; requires no phone or ADB."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import zipfile

from royale_ai import __version__
from .autocal import scan_layout, VISION_REVISION

IMAGE_SUFFIXES={".png",".jpg",".jpeg",".webp"}
MAX_IMAGE_BYTES=32*1024*1024


def _decode(raw):
    import cv2
    import numpy as np
    frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Не удалось декодировать снимок.")
    return frame


def _logged(raw):
    try:
        result=json.loads(raw)
        return result if isinstance(result,dict) else {}
    except (ValueError,TypeError):
        return {}


def _bounded_read(path):
    if path.stat().st_size>MAX_IMAGE_BYTES:
        raise ValueError(f"Файл превышает лимит 32 МиБ: {path}")
    return path.read_bytes()


def _entries(source):
    if source.is_dir():
        # Prefer diagnostics from sessions; direct image directories also work.
        paths=sorted(p for p in source.rglob("*")
                     if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                     and ("diagnostics" in p.relative_to(source).parts or p.parent==source))
        for path in paths:
            meta=path.with_suffix(".json")
            old=_logged(_bounded_read(meta)) if meta.is_file() else {}
            yield str(path.relative_to(source)),_bounded_read(path),old
    elif source.suffix.lower()==".zip":
        # No extraction: archive paths are labels, never filesystem destinations.
        with zipfile.ZipFile(source) as archive:
            members={entry.filename:entry for entry in archive.infolist()}
            images=sorted(name for name,entry in members.items()
                          if not entry.is_dir() and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                          and ("diagnostics" in PurePosixPath(name).parts or len(PurePosixPath(name).parts)==1))
            for name in images:
                meta=str(PurePosixPath(name).with_suffix(".json"))
                entry=members[name]
                if entry.file_size>MAX_IMAGE_BYTES:
                    raise ValueError(f"Кадр превышает лимит 32 МиБ: {name}")
                old=_logged(archive.read(meta)) if meta in members and members[meta].file_size<=MAX_IMAGE_BYTES else {}
                yield name,archive.read(entry),old
    elif source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        meta=source.with_suffix(".json")
        old=_logged(_bounded_read(meta)) if meta.is_file() else {}
        yield source.name,_bounded_read(source),old
    else:
        raise ValueError(f"Укажите PNG/JPEG/WebP, ZIP или папку с диагностикой: {source}")


def replay(source,*,decoder=_decode):
    """Return one independent observation per saved frame with old/new results."""
    rows=[]
    for name,raw,old in _entries(Path(source)):
        frame=decoder(raw)
        scan=scan_layout(frame)
        rows.append({"file":name,"resolution":[int(frame.shape[1]),int(frame.shape[0])],
                     "old_hud":old.get("hud_detected"),"old_elixir":old.get("elixir"),
                     "hud":scan.hud_y is not None,"geometry_verified":scan.layout is not None,
                     "elixir":scan.level,"visible_slots":sum(scan.slot_visible),
                     "overlay":scan.hand_overlay,"divider":scan.divider_kind,
                     "deploy":scan.deploy,"issues":list(scan.issues)})
    if not rows:
        raise ValueError("Не найдено диагностических изображений. Укажите reports/phone, папку сеанса или ZIP.")
    return rows


def replay_cli(source):
    print(f"OFFLINE REPLAY | Royale AI {__version__} / {VISION_REVISION} | NO USB, NO TOUCHES",flush=True)
    rows=replay(source)
    for row in rows:
        print(f"{row['file']} | old HUD={row['old_hud']} -> HUD={row['hud']} | "
              f"elixir={row['elixir']} | slots={row['visible_slots']}/4 | "
              f"overlay={row['overlay'] or '-'} | divider={row['divider'] or '-'} | geometry={row['geometry_verified']}",flush=True)
    print(f"Кадров: {len(rows)} | HUD найден: {sum(r['hud'] for r in rows)} | "
          f"Геометрия подтверждена: {sum(r['geometry_verified'] for r in rows)}",flush=True)
    return 0
