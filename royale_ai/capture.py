"""Read-only frame capture and recording; no game input, memory injection, or hooks."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _capture_rect(sct: Any, window_title: str | None, monitor_id: int | None) -> dict:
    if window_title:
        from .windows import resolve_window
        w = resolve_window(window_title)
        return {"left": w.left, "top": w.top, "width": w.width, "height": w.height}
    assert monitor_id is not None
    if monitor_id <= 0 or monitor_id >= len(sct.monitors):
        raise ValueError(f"monitor id {monitor_id} invalid; valid ids: 1..{len(sct.monitors)-1}")
    return {k: int(sct.monitors[monitor_id][k]) for k in ("left", "top", "width", "height")}


def capture(*, window: str | None, monitor: int | None, fps: float, max_frames: int,
            save_every: int, out: Path, preview: bool) -> dict:
    if bool(window) == (monitor is not None):
        raise ValueError("Set exactly one of --window or --monitor")
    if not (0.2 <= fps <= 30):
        raise ValueError("fps must be 0.2..30")
    if max_frames < 0 or save_every <= 0:
        raise ValueError("max_frames must be >=0 and save_every must be >=1")

    try:
        import cv2
        import mss
        import numpy as np
    except ImportError as e:
        raise RuntimeError("Missing dependency. Run: pip install -r requirements.txt") from e

    out.mkdir(parents=True, exist_ok=True)
    frames_dir = out / "frames"
    frames_dir.mkdir(exist_ok=True)
    metadata_file = out / "frames.jsonl"
    count, saved = 0, 0
    started = time.monotonic()
    previous_rect = None
    print(f"Capturing read-only frames to: {out}")
    print("No gameplay actions are sent. Stop with Ctrl+C or press q in preview.")
    try:
        with mss.mss() as sct, metadata_file.open("w", encoding="utf-8") as meta:
            while not max_frames or count < max_frames:
                cycle_start = time.monotonic()
                rect = _capture_rect(sct, window, monitor)
                frame = np.asarray(sct.grab(rect))[:, :, :3].copy()  # BGR
                if frame.shape[0] != rect["height"] or frame.shape[1] != rect["width"]:
                    raise RuntimeError("Capture dimensions unexpectedly changed")
                count += 1
                file_name = None
                if count % save_every == 0:
                    file_name = f"frame_{count:06d}.jpg"
                    dest = frames_dir / file_name
                    if not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                        raise IOError(f"Failed to write {dest}")
                    saved += 1
                rec = {
                    "index": count,
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": round(time.monotonic() - started, 4),
                    "region": rect,
                    "image": f"frames/{file_name}" if file_name else None,
                    "vision_status": "not_implemented",
                    "game_input_enabled": False,
                }
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if count % 10 == 0:
                    meta.flush()
                if preview:
                    display = frame.copy()
                    cv2.putText(display, "CAPTURE ONLY | VISION NOT TRAINED", (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 220, 255), 2)
                    h, w = display.shape[:2]
                    cv2.line(display, (w // 2, 0), (w // 2, h), (110, 110, 110), 1)
                    cv2.imshow("Royale AI - read-only preview (q to stop)", display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if previous_rect != rect:
                    print(f"Capture rectangle: {rect}")
                    previous_rect = rect
                sleep = 1.0 / fps - (time.monotonic() - cycle_start)
                if sleep > 0:
                    time.sleep(sleep)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        if preview:
            cv2.destroyAllWindows()
    summary = {"frames": count, "saved_images": saved, "duration_s": round(time.monotonic()-started, 2), "directory": str(out)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
