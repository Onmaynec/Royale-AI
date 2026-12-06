"""Общие ограничения и завершение сеанса наблюдения."""
from __future__ import annotations

import time
import json
from datetime import datetime, timezone
from pathlib import Path
from .profiling import StageProfiler

MAX_SESSION_BYTES = 512 * 1024 * 1024
MAX_SESSION_IMAGES = 1024
MAX_SESSION_FRAMES = 10_000


class SessionStop(RuntimeError):
    """Штатная остановка без повторных команд ввода."""


class SessionRuntime:
    def __init__(self, client, cv2, window, start, duration, *, clock=time.monotonic):
        self.client, self.cv2, self.window = client, cv2, window
        self.clock, self.deadline = clock, start + duration
        self.preview_ready = False
        self.previous_ready = None
        self.previous_callback = getattr(client, "stop_check", None)
        self.profiler=StageProfiler()
        self.previous_profiler=getattr(client,"profiler",None)
        # Native ADB uses this callback while waiting for the child process.
        from .adb import AdbClient
        self.bound = isinstance(client, AdbClient)
        if self.bound:
            client.stop_check = self.check
            client.profiler = self.profiler

    def check(self, *, allow_arm=False):
        if self.clock() >= self.deadline:
            raise SessionStop("time_limit")
        if self.cv2 is not None and self.preview_ready:
            key = self.cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q"), 32, 27) or self.cv2.getWindowProperty(
                    self.window, self.cv2.WND_PROP_VISIBLE) < 1:
                raise SessionStop("user_stop")
            return allow_arm and key in (ord("a"), ord("A"), 13, 10)
        return False

    def preview(self):
        self.preview_ready = True
        return self.check(allow_arm=True)

    def confirm_arm(self, observed, *, allowed, compatible=lambda a, b: a == b):
        """Both loops require two compatible ready frames and a fresh key."""
        stable = (observed is not None and self.previous_ready is not None
                  and compatible(self.previous_ready, observed))
        self.previous_ready = observed
        return bool(self.preview() and allowed and stable)

    def pause(self, seconds, sleep=time.sleep):
        if not self.bound:
            sleep(seconds)
            return
        deadline = self.clock() + seconds
        while self.clock() < deadline:
            self.check()
            sleep(min(.1, max(0., deadline - self.clock())))

    def close(self):
        if self.bound:
            self.client.stop_check = self.previous_callback
            self.client.profiler = self.previous_profiler


def emit_event(log, frame, kind, **extra):
    log.write(json.dumps({"event": kind, "utc": datetime.now(timezone.utc).isoformat(),
                          "frame": frame, **extra}, ensure_ascii=False, allow_nan=False) + "\n")


def exit_status(controller, *, locked=False):
    """No successful exit with outstanding or blocked input."""
    return int(locked or (controller is not None and
        (controller.stopped or controller.pending is not None)))


class SessionStorage:
    def __init__(self, root: Path, *, max_bytes=MAX_SESSION_BYTES, max_images=MAX_SESSION_IMAGES):
        self.root = root
        self.max_bytes = max_bytes
        self.max_images = max_images
        self.images = 0

    def check(self, frames):
        if frames >= MAX_SESSION_FRAMES:
            raise SessionStop("frame_limit")
        # Scan the bounded number of files, rather than trusting a stale counter.
        if sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) >= self.max_bytes:
            raise SessionStop("storage_limit")

    def write(self, writer, path, frame):
        if self.images >= self.max_images:
            raise SessionStop("image_limit")
        self.check(0)
        if path.exists():
            raise FileExistsError(path)
        writer(path, frame)
        self.images += 1
        try:
            self.check(0)
        except SessionStop:
            # This file was created inside a new session, never an existing asset.
            path.unlink(missing_ok=True)
            raise
