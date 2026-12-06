"""Read-only screenshots and explicitly authorized taps over a pinned USB device."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GAME_PACKAGE = "com.supercell.clashroyale"


class AdbError(RuntimeError):
    pass


def find_adb(explicit: str | None = None) -> str:
    requested = explicit or os.environ.get("ROYALE_ADB")
    candidates = [requested] if requested else [
        str(Path("platform-tools") / ("adb.exe" if os.name == "nt" else "adb")),
        str(Path("platform-tools-latest-windows") / "platform-tools" / "adb.exe"),
        shutil.which("adb"),
    ]
    for candidate in candidates:
        if candidate:
            p = Path(candidate).expanduser()
            if p.is_file():
                return str(p.resolve())
            path = shutil.which(candidate)
            if path:
                return path
    raise AdbError("ADB не найден. Установите Android SDK Platform-Tools и добавьте adb в PATH "
                   "или положите platform-tools в корень проекта.")


@dataclass(frozen=True)
class FocusInfo:
    package: str | None
    status: str
    source: str


# Only the live mCurrentFocus field represents a focused input window.
# mFocusedApp and topResumedActivity may refer to a game behind a dialog.
_DISPLAY = re.compile(r"^\s*Display:\s*mDisplayId\s*=\s*(\d+)\b")
_TOP_DISPLAY = re.compile(r"^\s*mTopFocusedDisplayId\s*=\s*(-?\d+)\b")
_FOCUS = re.compile(r"^\s*mCurrentFocus\s*[:=]\s*(.*?)\s*$")
_WINDOW = re.compile(r"^Window\{[^\s{}]+\s+u\d+\s+([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)(?:/[A-Za-z0-9_.$]+)?\s*\}$")


def parse_focus(text: str, source: str) -> FocusInfo:
    """Parse live focus, prefer display 0; never infer focus from app history."""
    primary = []
    unscoped = []
    display = None
    has_displays = False
    has_primary = False
    top_displays = set()
    for line in text.splitlines():
        # Do not consume a historical ANR/current-focus snapshot.
        heading = line.strip()
        if heading.startswith("WINDOW MANAGER LAST ANR"):
            break
        top = _TOP_DISPLAY.match(line)
        if top:
            top_displays.add(int(top.group(1)))
        header = _DISPLAY.match(line)
        if header:
            display = int(header.group(1))
            has_displays = True
            has_primary = has_primary or display == 0
        match = _FOCUS.match(line)
        if match:
            if display == 0:
                primary.append(match.group(1))
            elif display is None:
                unscoped.append(match.group(1))
    if (top_displays and top_displays != {0}) or (has_displays and not has_primary):
        return FocusInfo(None, "non_primary_focus", source)
    values = primary if has_displays else unscoped
    if not values:
        # Primary display present but no live focus line: another live
        # WindowManager view may still expose it.
        return FocusInfo(None, "missing_focus_field", source)
    packages = set()
    for value in values:
        match = _WINDOW.fullmatch(value)
        if not match:
            return FocusInfo(None, "no_focus" if value in ("null", "None", "") else
                             "unrecognized_focus_format", source)
        packages.add(match.group(1))
    if len(packages) != 1:
        return FocusInfo(None, "ambiguous_focus", source)
    return FocusInfo(packages.pop(), "focused", source)


class AdbClient:
    def __init__(self, executable: str, *, serial: str | None = None, timeout: float = 10):
        self.executable = executable
        self.timeout = timeout
        self.last_frame_started: float | None = None
        self.stop_check: Callable[[], None] | None = None
        self.profiler = None
        # -d is ADB's physical USB selector; a TCP device or emulator must not
        # accidentally receive taps. Even when a serial is supplied, require
        # the same unique USB target and pin it for all subsequent commands.
        found = self._run(["-d", "get-serialno"]).decode(errors="replace").strip()
        if not found or found == "unknown" or "\n" in found or found.startswith("emulator-") or ":" in found:
            raise AdbError("Не найден единственный авторизованный USB-телефон.")
        if serial is not None and found != serial:
            raise AdbError("Выбранный serial не соответствует подключённому USB-телефону.")
        self.serial = found
        if self.command("get-state").strip() != b"device":
            raise AdbError("Телефон не готов. Разрешите USB-отладку на телефоне.")

    def _run(self, args: list[str]) -> bytes:
        try:
            if self.stop_check is None:
                result = subprocess.run([self.executable, *args], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, timeout=self.timeout, check=False)
            else:
                self.stop_check()
                deadline = time.monotonic() + self.timeout
                with subprocess.Popen([self.executable, *args], stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE) as process:
                    try:
                        while True:
                            self.stop_check()
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise subprocess.TimeoutExpired(args, self.timeout)
                            try:
                                stdout, stderr = process.communicate(timeout=min(.1, remaining))
                                self.stop_check()
                                result = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
                                break
                            except subprocess.TimeoutExpired:
                                if time.monotonic() >= deadline:
                                    raise
                    except BaseException:
                        process.kill()
                        process.communicate()
                        raise
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdbError(f"Ошибка ADB: {exc}") from exc
        if result.returncode:
            msg = result.stderr.decode(errors="replace").strip()
            raise AdbError(f"ADB (код {result.returncode}): {msg or 'команда не выполнена'}")
        return result.stdout

    def command(self, *args: str) -> bytes:
        return self._run(["-s", self.serial, *args])

    def foreground_info(self) -> FocusInfo:
        # Newer Android versions print focus in the display dump, while the
        # legacy windows dump may omit mCurrentFocus entirely. Only fall
        # back if a source lacks the field; explicit null/foreign focus
        # must block execution, not be overridden by another source.
        result = FocusInfo(None, "missing_focus_field", "none")
        for args in (("displays",), ("windows",), ()):
            source = "dumpsys window" + (" " + args[0] if args else "")
            text = self.command("shell", "dumpsys", "window", *args).decode(errors="replace")
            result = parse_focus(text, source)
            if result.status != "missing_focus_field":
                return result
        return result

    def foreground_package(self) -> str | None:
        return self.foreground_info().package

    def require_game(self) -> None:
        info = self.foreground_info()
        if info.package != GAME_PACKAGE:
            raise AdbError(f"Clash Royale не активна (текущее окно: {info.package or 'не определено'}, "
                           f"статус: {info.status}, источник: {info.source}). Команды заблокированы.")

    def screenshot(self):
        from .images import decode_image
        profiler=getattr(self,"profiler",None)
        with profiler.measure("adb_png") if profiler is not None else nullcontext():
            raw = self.command("exec-out", "screencap", "-p")
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise AdbError("Телефон не вернул PNG-снимок.")
        try:
            with profiler.measure("decode") if profiler is not None else nullcontext():
                frame = decode_image(raw)
            if profiler is not None:
                profiler.input(len(raw),frame.shape[0]*frame.shape[1])
        except ValueError as exc:
            raise AdbError(str(exc)) from exc
        return frame

    def capture_game(self):
        self.last_frame_started = None
        profiler=getattr(self,"profiler",None)
        with profiler.measure("focus") if profiler is not None else nullcontext():
            self.require_game()
        # The foreground query before capture does not age the actual frame.
        # Timestamp conservatively before screencap; include transfer and
        # subsequent foreground verification in the age measurement.
        started = time.monotonic()
        frame = self.screenshot()
        with profiler.measure("focus") if profiler is not None else nullcontext():
            self.require_game()
        self.last_frame_started = started
        return frame

    def tap(self, x: int, y: int, *, width: int, height: int, valid_until: float | None = None) -> None:
        if not (type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height):
            raise AdbError("Координаты касания за пределами кадра.")
        self.require_game()
        if self.stop_check is not None:
            self.stop_check()
        if valid_until is not None and time.monotonic() > valid_until:
            raise AdbError("Кадр устарел во время проверки активного окна.")
        self.command("shell", "input", "tap", str(x), str(y))
