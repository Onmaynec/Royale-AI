"""Независимые детекторы HUD, руки, полосы эликсира и территории."""
from __future__ import annotations

import numpy as np
from .vision_geometry import LayoutError, crop, _gray, _rect, _runs
from .vision_settings import DEFAULT_SETTINGS


def magenta_mask(frame):
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    return (r>g+35)&(b>g+35)&(r>90)&(b>90)


def bar_surface_mask(frame):
    """Both the dark-blue empty track and the purple filled part are valid."""
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    return magenta_mask(frame) | ((b<155)&(g<105)&(r<85)&(b>r+15))


def read_visual_elixir(current, full=None, *, settings=DEFAULT_SETTINGS):
    """Estimate filled leading cells from pixels, independent of calibration fill.

    The optional legacy reference is deliberately not used for fill measurement.
    This is a visual estimate, not OCR; inconsistent patterns return unknown.
    """
    if current.ndim!=3 or current.shape[2]!=3 or min(current.shape[:2])<8:
        return None,[]
    if full is not None and current.shape!=full.shape:
        return None,[]
    # Reject overlays or incorrectly located regions rather than calling them 0.
    if bar_surface_mask(current).mean()<settings.track_min:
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
    if count==10 and not occupied[-max(2,round(a.shape[1]*.015)):].all():
        count=9
    return count,fractions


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
        if kind=="dark_trench" and dark is not None:
            supported=(light>=dark+20).mean()>=.40
        else:
            supported=((light>=50)&~crop(water,candidate)).mean()>=.40
        if supported:
            return candidate,kind,(a,z)
    return None,None,None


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


def color_masks(frame):
    b,g,r=frame.astype(np.int16).transpose(2,0,1)
    return ((b>g+15)&(b>r+35)&(b>70),
            (b>r+40)&(g>r+20)&(g>60)&(b>65)&(b>g-20))


def detect_hud(frame, settings=DEFAULT_SETTINGS, *, blue=None):
    """Candidate position plus raw track/stripe supports (not probabilities)."""
    h,w=frame.shape[:2]
    if blue is None:
        blue,_=color_masks(frame)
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
    for a,z in _runs((blue_rows>=settings.hud_stripe_min)&((left_rows>=.60)|(right_rows>=.60))):
        if not (plausible(a) and max(4,round(.012*w))<=z-a<=.11*w):
            continue
        track=track_support(a)
        # Independent support: the elixir track OR either outer pane.
        # This leaves partial observations available when the track is hidden.
        end=min(h,a+round(.15*w))
        side=max(float(left_rows[a:end].mean()),float(right_rows[a:end].mean()))
        if track>=settings.track_min or side>=settings.hud_side_min:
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
                if track>=settings.track_min and stripe>=.25:
                    candidates.append((a,track,stripe))
    if not candidates:
        return None, ()
    # Prefer independently supported candidates near the expected HUD height,
    # rather than any earlier blue effect in the lower battlefield.
    best=max(candidates,key=lambda v:(v[1]>=settings.track_min,-abs((h-v[0])/w-.342),v[2]))
    return best[0], tuple(best[1:])


def detect_slots(frame, slots, settings=DEFAULT_SETTINGS):
    signatures=[slot_signature(crop(frame,s)) for s in slots]
    duplicate={i for i in range(len(slots)) for j in range(len(slots))
               if i!=j and appearance_score(signatures[i],signatures[j])>settings.duplicate_max}
    return tuple(sig is not None and i not in duplicate for i,sig in enumerate(signatures))


def detect_elixir(frame, candidate, settings=DEFAULT_SETTINGS):
    if bar_surface_mask(crop(frame,candidate)).mean()<settings.track_min:
        return None,None,()
    level,fractions=read_visual_elixir(crop(frame,candidate),settings=settings)
    return candidate,level,tuple(fractions)


def detect_anchors(frame, candidates, settings=DEFAULT_SETTINGS):
    return tuple(a for a in candidates if _gray(crop(frame,a)).std()>=settings.anchor_std_min)


def detect_deployment(frame,hud_y,*,water=None):
    if water is None:
        _,water=color_masks(frame)
    return _deployment(frame,hud_y,water)
