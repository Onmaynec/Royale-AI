"""Small, dependency-free Win32 window discovery adapter."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowInfo:
    handle: int
    title: str
    left: int
    top: int
    width: int
    height: int


def list_windows() -> list[WindowInfo]:
    if sys.platform != "win32":
        raise RuntimeError("Window discovery requires Windows. For other platforms use --monitor.")

    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDPIAware()
    except OSError:
        pass

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL

    windows: list[WindowInfo] = []

    @WNDENUMPROC
    def visit(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value.strip()
        if not title:
            return True

        rect = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return True
        if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return True
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w >= 80 and h >= 80:
            windows.append(WindowInfo(int(hwnd), title, int(origin.x), int(origin.y), int(w), int(h)))
        return True

    if not user32.EnumWindows(visit, 0):
        raise RuntimeError("EnumWindows failed")
    return windows


def resolve_window(partial_title: str) -> WindowInfo:
    matches = [w for w in list_windows() if partial_title.casefold() in w.title.casefold()]
    if not matches:
        raise LookupError(f"No visible window found for {partial_title!r}; run `python main.py windows`.")
    # Prefer exact name; otherwise largest matching client area.
    matches.sort(key=lambda w: (w.title.casefold() == partial_title.casefold(), w.width * w.height), reverse=True)
    return matches[0]
