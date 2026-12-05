"""Automatic battle HUD geometry from visible pixels (no game assets or OCR).

The layout prior is checked against blue UI, the visible horizontal river,
a deployment area, and the elixir bar outline. Card content is independent.
The current amount of elixir and the presence of troops do not gate calibration.
Unsupported layouts return a readable reason instead of guessing coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VISION_REVISION = "hud-v5-multiterrain"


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


@dataclass(frozen=True)
class LayoutScan:
    arena: tuple | None = None
    deploy: tuple | None = None
    slots: tuple = ()
    elixir: tuple | None = None
    anchors: tuple = ()
    slot_visible: tuple = ()
    level: int | None = None
    fractions: tuple = ()
    issues: tuple = ()
    hud_y: int | None = None
    hand_overlay: str | None = None
    divider_kind: str | None = None
    divider: tuple | None = None

    @property
    def layout(self):
        # Card appearance is NOT a geometric calibration requirement.
        if (self.hand_overlay is not None or self.arena is None or self.deploy is None or self.elixir is None
                or len(self.slots)!=4 or len(self.anchors)!=2):
            return None
        return Layout(self.arena,self.deploy,self.slots,self.elixir,self.anchors)

    def as_dict(self):
        return {"battle":self.layout is not None, "hud_detected":self.hud_y is not None,
                "arena":self.arena,"deploy":self.deploy,"elixir_rect":self.elixir,
                "anchors":self.anchors,"elixir":self.level,"elixir_fractions":self.fractions,
                "slots":[{"slot":i+1,"rect":rect,"visible":visible,
                          "card":None,"cost":None,"identity":"visual_only" if visible else "unknown"}
                         for i,(rect,visible) in enumerate(zip(self.slots,self.slot_visible))],
                "issues":self.issues,"hand_overlay":self.hand_overlay,
                "divider_kind":self.divider_kind,"divider":self.divider}


def slot_signature(image):
    if image.size==0:
        return None
    b,g,r=image.astype(np.int16).transpose(2,0,1)
    blue=(b>g+15)&(b>r+35)&(b>70)
    if blue.mean()>.94:
        return None
    return appearance_signature(image)


def quick_chat_open(frame,hud_y):
    """Recognize the two broad rows of white chat buttons, not card artwork."""
    h,w=frame.shape[:2]
    region=frame[round(hud_y+.035*w):min(h,round(hud_y+.26*w)),
                 round(.19*w):round(.96*w)]
    if not region.size:
        return False
    pixels=region.astype(np.int16)
    white=(pixels.min(axis=2)>215)&(pixels.max(axis=2)-pixels.min(axis=2)<30)
    rows=white.mean(axis=1)
    bands=[(a,z) for a,z in _runs(rows>=.65)
           if .025*w<=z-a<=.09*w]
    return any(.008*w<=b-a_end<=.09*w
               for (_,a_end),(b,_) in zip(bands,bands[1:]))


def _dark_divider(frame,hud_y):
    """Find a dark trench independent of arena color, using two bridge cues."""
    h,w=frame.shape[:2]
    # The separator is near the middle of the visible arena, not the HUD.
    y0,y1=round(.40*hud_y),round(.65*hud_y)
    gray=_gray(frame[y0:y1])
    center=gray[:,round(.28*w):round(.72*w)]
    rows=np.median(center,axis=1)
    reference=float(np.percentile(rows,75))
    if reference<75:
        return None
    candidates=[]
    for a,z in _runs((rows<=.72*reference)&(rows<=reference-25)):
        if not (.42*hud_y<=y0+a<=.60*hud_y and .016*w<=z-a<=.12*w):
            continue
        pad=max(5,round(.055*w))
        gap=max(2,round(.008*w))
        if a<pad+gap or z+pad+gap>len(gray):
            continue
        def med(x1,x2,ya,yb):
            return float(np.median(gray[ya:yb,round(x1*w):round(x2*w)]))
        def contrast(x1,x2):
            band=med(x1,x2,a,z)
            upper=med(x1,x2,a-pad-gap,a-gap)
            lower=med(x1,x2,z+gap,z+gap+pad)
            return min(upper,lower)-band
        central=contrast(.28,.72)
        left=contrast(.035,.13)
        right=contrast(.87,.96)
        if central<25 or min(left,right)<15:
            continue
        dark=med(.28,.72,a,z)
        bridge_l=med(.15,.26,a,z)-dark
        bridge_r=med(.74,.85,a,z)-dark
        # A plain shadow stripe is not enough: both crossing locations
        # must retain brighter structure. One can be partly covered by troops.
        if min(bridge_l,bridge_r)<12 or max(bridge_l,bridge_r)<25:
            continue
        candidates.append((central+min(left,right)+min(bridge_l,bridge_r),y0+a,y0+z,dark))
    if not candidates:
        return None
    _,a,z,dark=max(candidates)
    return a,z,dark


def _deployment(frame,hud_y,water):
    """Confirm a separator and usable own-side ground without requiring grass."""
    h,w=frame.shape[:2]
    wr=water[:,round(.08*w):round(.92*w)].mean(axis=1)
    rivers=[(a,z) for a,z in _runs(wr>=.22)
            if .32*hud_y<=a<=.64*hud_y and z-a>=max(3,round(.009*w))
            and z-a<=.12*w
            and water[a:z,round(.08*w):round(.5*w)].mean()>=.12
            and water[a:z,round(.5*w):round(.92*w)].mean()>=.12]
    modes=[]
    if rivers:
        a,z=max(rivers,key=lambda pair:float(wr[pair[0]:pair[1]].mean()))
        modes.append(("water",a,z,None))
    trench=_dark_divider(frame,hud_y)
    if trench is not None:
        a,z,dark=trench
        modes.append(("dark_trench",a,z,dark))
    for kind,a,z,dark in modes:
        try:
            candidate=_rect(.21*w,max(hud_y/2,z+.055*w),.79*w,z+.19*w,w,h)
        except LayoutError:
            continue
        if candidate[1]+candidate[3]>hud_y:
            continue
        land=crop(frame,candidate)
        light=_gray(land)
        # Terrain may be green grass, sand or stone. The target area must
        # be below the divider and not predominantly water or a dark abyss.
        if kind=="dark_trench":
            supported=(light>=dark+20).mean()>=.40
        else:
            supported=((light>=50)&~crop(water,candidate)).mean()>=.40
        if supported:
            return candidate,kind,(a,z)
    return None,None,None


def scan_layout(frame) -> LayoutScan:
    """Independent, non-blocking observations. Missing regions stay unknown."""
    if frame.ndim!=3 or frame.shape[2]!=3:
        return LayoutScan(issues=("Некорректный формат снимка телефона.",))
    h,w=frame.shape[:2]
    if w<240 or not 1.45<=h/w<=2.8:
        return LayoutScan(issues=("Нужен портретный кадр без полос или поворота.",))
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    blue=(b>g+15)&(b>r+35)&(b>70)
    water=(b>r+40)&(g>r+20)&(g>60)&(b>65)&(b>g-20)
    left,right=round(.06*w),round(.94*w)
    blue_rows=blue[:,left:right].mean(axis=1)
    left_rows=blue[:,round(.02*w):round(.17*w)].mean(axis=1)
    # Find the horizontal separator, not the contents of the left pane.
    # Training battles have a red/purple exit button interrupting that pane.
    # The user-captured battle start has only 55% blue down the left strip
    # even with a perfectly visible HUD. Never require continuous left blue.
    right_rows=blue[:,round(.965*w):round(.995*w)].mean(axis=1)
    def track_support(a):
        y1,y2=round(a+.285*w),round(a+.319*w)
        if not (0<=y1<y2<=h):
            return 0.
        return float(bar_surface_mask(frame[y1:y2,round(.278*w):round(.962*w)]).mean())
    def plausible(a):
        return .65*h<=a<=.94*h and .319*w<=h-a<=.46*w
    candidates=[]
    for a,z in _runs((blue_rows>=.52)&((left_rows>=.60)|(right_rows>=.60))):
        if not (plausible(a) and max(4,round(.012*w))<=z-a<=.11*w):
            continue
        track=track_support(a)
        # Independent support: the elixir track OR either outer pane.
        # This leaves partial observations available when the track is hidden.
        end=min(h,a+round(.15*w))
        side=max(float(left_rows[a:end].mean()),float(right_rows[a:end].mean()))
        if track>=.72 or side>=.55:
            candidates.append((a,track,float(blue_rows[a:z].mean())))
    if not candidates:
        # Animation can interrupt the separator itself; side transitions
        # are candidates only when the independently visible track agrees.
        for rows in (left_rows,right_rows):
            for a,z in _runs(rows>=.65):
                if not (plausible(a) and z-a>=.09*w):
                    continue
                track=track_support(a)
                stripe=float(blue_rows[a:a+max(4,round(.02*w))].mean())
                if track>=.72 and stripe>=.25:
                    candidates.append((a,track,stripe))
    if not candidates:
        return LayoutScan(issues=("Панель карт пока не видна.",))
    # Prefer independently supported candidates near the expected HUD height,
    # rather than any earlier blue effect in the lower battlefield.
    hud_y=max(candidates,key=lambda v:(v[1]>=.72,-abs((h-v[0])/w-.342),v[2]))[0]
    issues=[]
    try:
        arena=_rect(0,0,w,hud_y,w,h)
        # Card crop geometry is independent of the current card art.
        art_y=hud_y+.06*w
        slots=tuple(_rect((center-.068)*w,art_y,(center+.068)*w,art_y+.138*w,w,h)
                    for center in (.308,.498,.688,.878))
        elixir_candidate=_rect(.278*w,hud_y+.285*w,.962*w,hud_y+.319*w,w,h)
        anchor_candidates=(_rect(.02*w,hud_y,.17*w,hud_y+.058*w,w,h),
                           _rect(.025*w,hud_y+.16*w,.17*w,hud_y+.219*w,w,h))
    except LayoutError as exc:
        return LayoutScan(issues=(str(exc),))
    signatures=[slot_signature(crop(frame,s)) for s in slots]
    duplicate={i for i in range(4) for j in range(4)
               if i!=j and appearance_score(signatures[i],signatures[j])>.94}
    visible=tuple(sig is not None and i not in duplicate for i,sig in enumerate(signatures))
    hand_overlay="quick_chat" if quick_chat_open(frame,hud_y) else None
    if hand_overlay:
        visible=(False,)*4
        issues.append("Открыто меню эмоций/сообщений; карты закрыты.")
    elif not all(visible):
        issues.append("Не видны карты: "+", ".join(str(i+1) for i,v in enumerate(visible) if not v))
    elixir=None
    level=None
    fractions=()
    if bar_surface_mask(crop(frame,elixir_candidate)).mean()>=.72:
        elixir=elixir_candidate
        level,fractions=read_visual_elixir(crop(frame,elixir))
    else:
        issues.append("Границы полосы эликсира временно не подтверждены.")
    anchors=tuple(a for a in anchor_candidates if _gray(crop(frame,a)).std()>=10)
    if len(anchors)!=2:
        issues.append("Не подтверждены два устойчивых элемента панели.")
    deploy,divider_kind,divider=_deployment(frame,hud_y,water)
    if deploy is None:
        issues.append("Река/разделитель и территория размещения пока не подтверждены.")
    return LayoutScan(arena,deploy,slots,elixir,anchors,visible,level,tuple(fractions),
                      tuple(issues),hud_y,hand_overlay,divider_kind,divider)


def detect_layout(frame) -> Layout:
    """Explicit calibration still requires geometry, but never all card artwork."""
    scan=scan_layout(frame)
    if scan.layout is None:
        raise LayoutError("; ".join(scan.issues) or "Геометрия не подтверждена.")
    return scan.layout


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
