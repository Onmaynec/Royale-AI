"""Read-only screenshots and explicitly authorized taps over a pinned USB device."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

GAME_PACKAGE = "com.supercell.clashroyale"


class AdbError(RuntimeError):
    pass


def find_adb(explicit: str | None = None) -> str:
    requested = explicit or os.environ.get("ROYALE_ADB")
    candidates = [requested] if requested else [
        str(Path("platform-tools") / ("adb.exe" if os.name == "nt" else "adb")),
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


class AdbClient:
    def __init__(self, executable: str, *, serial: str | None = None, timeout: float = 10):
        self.executable = executable
        self.timeout = timeout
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
            result = subprocess.run([self.executable, *args], stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, timeout=self.timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdbError(f"Ошибка ADB: {exc}") from exc
        if result.returncode:
            msg = result.stderr.decode(errors="replace").strip()
            raise AdbError(f"ADB (код {result.returncode}): {msg or 'команда не выполнена'}")
        return result.stdout

    def command(self, *args: str) -> bytes:
        return self._run(["-s", self.serial, *args])

    def foreground_package(self) -> str | None:
        text = self.command("shell", "dumpsys", "window", "windows").decode(errors="replace")
        # Require the CURRENT focused window, never a stale mFocusedApp.
        for line in text.splitlines():
            if "mCurrentFocus=" in line:
                match = re.search(r"\b([\w.]+)/[\w.$]+", line)
                return match.group(1) if match else None
        return None

    def require_game(self) -> None:
        package = self.foreground_package()
        if package != GAME_PACKAGE:
            raise AdbError(f"Clash Royale не активна (текущее окно: {package or 'не определено'}). "
                           "Команды заблокированы.")

    def screenshot(self):
        import cv2
        import numpy as np
        raw = self.command("exec-out", "screencap", "-p")
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise AdbError("Телефон не вернул PNG-снимок.")
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise AdbError("Невозможно декодировать снимок телефона.")
        return frame

    def capture_game(self):
        self.require_game()
        frame = self.screenshot()
        self.require_game()
        return frame

    def tap(self, x: int, y: int, *, width: int, height: int) -> None:
        if not (type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height):
            raise AdbError("Координаты касания за пределами кадра.")
        self.require_game()
        self.command("shell", "input", "tap", str(x), str(y))
