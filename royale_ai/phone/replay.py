"""Read-only replay of saved Android diagnostics; requires no phone or ADB."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import zipfile

from royale_ai import __version__
from .autocal import VISION_REVISION
from .perception import inspect_frame
from .profiling import StageProfiler

IMAGE_SUFFIXES={".png",".jpg",".jpeg",".webp"}
from .images import MAX_IMAGE_BYTES, decode_image

MAX_REPLAY_IMAGES = 4096
MAX_ARCHIVE_MEMBERS = 16384
MAX_REPLAY_BYTES = 2 * 1024**3


def _decode(raw):
    return decode_image(raw)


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
        paths=[]
        for index, p in enumerate(source.rglob("*")):
            if index >= MAX_ARCHIVE_MEMBERS:
                raise ValueError("Превышен лимит количества файлов в папке replay.")
            if (not p.is_symlink() and p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                    and (any(part in {"diagnostics", "frames"} for part in p.relative_to(source).parts) or p.parent==source)):
                paths.append(p)
                if len(paths) > MAX_REPLAY_IMAGES:
                    raise ValueError("Превышен лимит количества кадров replay.")
        for path in sorted(paths):
            meta=path.with_suffix(".json")
            old=_logged(_bounded_read(meta)) if meta.is_file() else {}
            yield str(path.relative_to(source)),_bounded_read(path),old
    elif source.suffix.lower()==".zip":
        # No extraction: archive paths are labels, never filesystem destinations.
        if source.stat().st_size > MAX_REPLAY_BYTES:
            raise ValueError("Превышен лимит размера ZIP.")
        with zipfile.ZipFile(source) as archive:
            if len(archive.infolist()) > MAX_ARCHIVE_MEMBERS:
                raise ValueError("Слишком много файлов в ZIP.")
            members={entry.filename:entry for entry in archive.infolist()}
            images=sorted(name for name,entry in members.items()
                          if not entry.is_dir() and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                          and (any(part in {"diagnostics", "frames"} for part in PurePosixPath(name).parts) or len(PurePosixPath(name).parts)==1))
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


def replay(source,*,decoder=_decode,profiler=None):
    """Return one independent observation per saved frame with old/new results."""
    rows=[]
    profiler=profiler or StageProfiler()
    total_bytes=0
    for name,raw,old in _entries(Path(source)):
        total_bytes += len(raw)
        if len(rows) >= MAX_REPLAY_IMAGES or total_bytes > MAX_REPLAY_BYTES:
            raise ValueError("Превышен лимит объёма или количества кадров replay.")
        with profiler.measure("decode"):
            frame=decoder(raw)
        profiler.input(len(raw),frame.shape[0]*frame.shape[1])
        with profiler.measure("analysis"):
            scan,obs=inspect_frame(frame)
        rows.append({"file":name,"resolution":[int(frame.shape[1]),int(frame.shape[0])],
                     "old_hud":old.get("hud_detected"),"old_elixir":old.get("elixir"),
                     "hud":scan.hud_y is not None,"geometry_verified":scan.layout is not None,
                     "elixir":scan.level,"visible_slots":sum(scan.slot_visible),
                     "overlay":scan.hand_overlay,"divider":scan.divider_kind,
                     "deploy":scan.deploy,"issues":list(scan.issues),"perception":obs})
    if not rows:
        raise ValueError("Не найдено диагностических изображений. Укажите reports/phone, папку сеанса или ZIP.")
    return rows


def replay_cli(source,*,report=None):
    print(f"OFFLINE REPLAY | Royale AI {__version__} / {VISION_REVISION} | NO USB, NO TOUCHES",flush=True)
    profiler=StageProfiler()
    rows=replay(source,profiler=profiler)
    if report is not None:
        from .corpus import write_report
        write_report(report,{"schema":1,"vision_revision":VISION_REVISION,"rows":rows,"profiling":profiler.report()})
    for row in rows:
        print(f"{row['file']} | old HUD={row['old_hud']} -> HUD={row['hud']} | "
              f"elixir={row['elixir']} | slots={row['visible_slots']}/4 | "
              f"overlay={row['overlay'] or '-'} | divider={row['divider'] or '-'} | geometry={row['geometry_verified']}",flush=True)
    print(f"Кадров: {len(rows)} | HUD найден: {sum(r['hud'] for r in rows)} | "
          f"Геометрия подтверждена: {sum(r['geometry_verified'] for r in rows)}",flush=True)
    return 0
