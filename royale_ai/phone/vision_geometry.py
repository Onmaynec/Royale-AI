"""Общие типы и безопасная геометрия визуального контура."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class LayoutError(ValueError):
    pass


@dataclass(frozen=True)
class Layout:
    arena: tuple[int, int, int, int]
    deploy: tuple[int, int, int, int]
    slots: tuple[tuple[int, int, int, int], ...]
    elixir: tuple[int, int, int, int]
    anchors: tuple[tuple[int, int, int, int], ...]


def crop(frame, rect):
    x,y,w,h = rect
    return frame[y:y+h, x:x+w]


def _runs(values):
    indexes = np.flatnonzero(values)
    if not len(indexes):
        return []
    return [(int(a[0]), int(a[-1])+1) for a in np.split(indexes, np.flatnonzero(np.diff(indexes)>1)+1)]


def _gray(frame):
    return frame.astype(np.float32) @ np.array([.114,.587,.299],dtype=np.float32)


def _rect(x1,y1,x2,y2,w,h):
    result = (round(x1),round(y1),round(x2)-round(x1),round(y2)-round(y1))
    x,y,rw,rh = result
    if min(x,y) < 0 or min(rw,rh) < 8 or x+rw>w or y+rh>h:
        raise LayoutError("Экран не соответствует ожидаемой портретной геометрии.")
    return result
