"""Automatic battle HUD geometry from visible pixels (no game assets or OCR).

The layout prior is checked against blue UI, four textured hand crops,
the visible horizontal river, a deployment area, and the elixir bar outline.
The current amount of elixir and the presence of troops do not gate calibration.
Unsupported layouts return a readable reason instead of guessing coordinates.
"""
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


def magenta_mask(frame):
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    return (r>g+35)&(b>g+35)&(r>90)&(b>90)


def bar_surface_mask(frame):
    """Both the dark-blue empty track and the purple filled part are valid."""
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    return magenta_mask(frame) | ((b<155)&(g<105)&(r<85)&(b>r+15))


def read_visual_elixir(current, full=None):
    """Estimate filled leading cells from pixels, independent of calibration fill.

    The optional legacy reference is deliberately not used for fill measurement.
    This is a visual estimate, not OCR; inconsistent patterns return unknown.
    """
    if current.ndim!=3 or current.shape[2]!=3 or min(current.shape[:2])<8:
        return None,[]
    if full is not None and current.shape!=full.shape:
        return None,[]
    # Reject overlays or incorrectly located regions rather than calling them 0.
    if bar_surface_mask(current).mean()<.72:
        return None,[]
    a=magenta_mask(current)
    # Column occupancy tolerates separators, highlights and the number overlay.
    occupied=a.mean(axis=0)>=.45
    fractions=[float(cell.mean()) for cell in np.array_split(occupied,10)]
    count=0
    for i,portion in enumerate(fractions):
        threshold=.48 if i==0 and fractions[1]>=.86 else .86
        if i==9:
            threshold=.94
        if portion>=threshold:
            if count!=i:
                return None,fractions
            count+=1
        elif i>count and portion>.24:
            return None,fractions
    # Require the rightmost columns to be filled before reporting 10.
    if count==10 and occupied[-max(2,round(a.shape[1]*.015)):].mean()<.75:
        count=9
    return count,fractions


def detect_layout(frame) -> Layout:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise LayoutError("Некорректный формат снимка телефона.")
    h,w = frame.shape[:2]
    if w<240 or not 1.45 <= h/w <= 2.8:
        raise LayoutError("Нужен портретный кадр без полос или поворота.")
    b,g,r = frame.astype(np.int16).transpose(2,0,1)
    blue = (b>g+15)&(b>r+35)&(b>70)
    water = (b>r+40)&(g>r+20)&(g>60)&(b>65)&(b>g-20)
    grass = (g>r+5)&(g>b+20)&(g>65)
    left,right=round(.06*w),round(.94*w)
    # The upper HUD edge can be partly hidden by in-battle animations.
    # Require a matching blue left pane; never infer a battle from color alone.
    blue_rows=blue[:,left:right].mean(axis=1)
    left_rows=blue[:,round(.02*w):round(.17*w)].mean(axis=1)
    candidates=[(a,z) for a,z in _runs((blue_rows>=.52)&(left_rows>=.60))
                if .65*h<=a<=.94*h
                and max(4,round(.012*w))<=z-a<=.11*w
                and .22*w<=h-a<=.46*w
                and left_rows[a:min(h,a+round(.15*w))].mean()>=.60]
    if not candidates:
        raise LayoutError("Панель карт пока не видна. Ожидаю обычный кадр боя.")
    hud_y,header_end=candidates[0]
    arena=_rect(0,0,w,hud_y,w,h)

    # The visible river divides the arena. Require a horizontal water band,
    # not a tower or an isolated blue effect.
    wr=water[:,round(.08*w):round(.92*w)].mean(axis=1)
    rivers=[(a,z) for a,z in _runs(wr>=.22)
            if .32*hud_y<=a<=.64*hud_y and z-a>=max(3,round(.009*w))
            and z-a<=.12*w
            and water[a:z,round(.08*w):round(.5*w)].mean()>=.12
            and water[a:z,round(.5*w):round(.92*w)].mean()>=.12]
    if not rivers:
        raise LayoutError("Река временно не видна; жду следующего кадра, не нужно останавливать бой.")
    river_y,river_end=max(rivers,key=lambda pair: float(wr[pair[0]:pair[1]].mean()))
    deploy=_rect(.21*w,max(hud_y/2,river_end+.055*w),
                 .79*w,river_end+.19*w,w,h)
    if crop(grass,deploy).mean()<.15:
        raise LayoutError("Не подтверждена территория возле реки.")

    # Four known relative hand positions; derive vertical alignment from
    # the observed end of the blue separator. Crop art above the cost badge.
    art_y=max(header_end+.015*w,hud_y+.06*w)
    slots=tuple(_rect((center-.068)*w,art_y,(center+.068)*w,art_y+.138*w,w,h)
                for center in (.308,.498,.688,.878))
    for i,slot in enumerate(slots,1):
        art=crop(frame,slot)
        if _gray(art).std()<15 or crop(blue,slot).mean()>.87:
            raise LayoutError(f"Не удалось подтвердить изображение карты в слоте {i}.")

    # The inner track is at a fixed offset from the observed HUD edge.
    # Validate its surface (dark empty track OR purple fill), not its fullness.
    # The inner crop excludes most of the border and the cost badges, and
    # remains unchanged as the elixir level varies from 0 to 10.
    x1,x2=round(.278*w),round(.962*w)
    y1,y2=round(hud_y+.285*w),round(hud_y+.319*w)
    elixir=_rect(x1,y1,x2,y2,w,h)
    if y1<max(r[1]+r[3] for r in slots) or bar_surface_mask(crop(frame,elixir)).mean()<.72:
        raise LayoutError("Границы полосы эликсира временно не подтверждены.")
    # The left HUD frame and next-card label are outside the moving cards,
    # the cost bar and the battlefield. No screenshot templates are shipped.
    anchors=(_rect(.02*w,hud_y,.17*w,hud_y+.058*w,w,h),
             _rect(.025*w,hud_y+.16*w,.17*w,hud_y+.219*w,w,h))
    if any(_gray(crop(frame,a)).std()<10 for a in anchors):
        raise LayoutError("Не найдены два устойчивых элемента панели. Нужен другой кадр боя.")
    return Layout(arena,deploy,slots,elixir,anchors)


def appearance_signature(image):
    """Small normalized luminance fingerprint; no guessed name or cost."""
    gray=_gray(image)
    if min(gray.shape)<8 or gray.std()<12:
        return None
    # Sampling the central image avoids changing card borders/cost labels.
    ys=np.linspace(0,gray.shape[0]-1,16).round().astype(int)
    xs=np.linspace(0,gray.shape[1]-1,16).round().astype(int)
    sampled=gray[np.ix_(ys,xs)].reshape(-1)
    sampled=sampled-sampled.mean()
    norm=float(np.linalg.norm(sampled))
    return sampled/norm if norm>1e-6 else None


def appearance_score(a,b):
    if a is None or b is None:
        return 0.
    return float(np.clip(np.dot(a,b),0,1))
