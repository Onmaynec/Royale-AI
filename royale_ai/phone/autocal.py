"""Координатор независимых детекторов; совместимый API геометрии."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .vision_geometry import Layout, LayoutError, crop, _gray, _rect, _runs
from .detectors import (magenta_mask, bar_surface_mask, read_visual_elixir, slot_signature,
                        quick_chat_open, appearance_signature, appearance_score, detect_hud,
                        detect_slots, detect_elixir, detect_anchors, detect_deployment, color_masks)
from .vision_settings import DEFAULT_SETTINGS, VISION_REVISION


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
    hud_support: tuple = ()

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
                "divider_kind":self.divider_kind,"divider":self.divider,
                "hud_support":self.hud_support}


def scan_layout(frame, *, settings=DEFAULT_SETTINGS) -> LayoutScan:
    """Independent, non-blocking observations. Missing regions stay unknown."""
    if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8:
        return LayoutScan(issues=("Некорректный формат снимка телефона.",))
    h,w=frame.shape[:2]
    if w<240 or h*w>12_000_000 or not 1.45<=h/w<=2.8:
        return LayoutScan(issues=("Нужен портретный кадр без полос или поворота.",))
    blue,water=color_masks(frame)
    hud_y,support=detect_hud(frame,settings,blue=blue)
    if hud_y is None:
        return LayoutScan(issues=("Панель карт пока не видна.",))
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
    visible=detect_slots(frame,slots,settings)
    hand_overlay="quick_chat" if quick_chat_open(frame,hud_y) else None
    if hand_overlay:
        visible=(False,)*4
        issues.append("Открыто меню эмоций/сообщений; карты закрыты.")
    elif not all(visible):
        issues.append("Не видны карты: "+", ".join(str(i+1) for i,v in enumerate(visible) if not v))
    elixir,level,fractions=detect_elixir(frame,elixir_candidate,settings)
    if elixir is None:
        issues.append("Границы полосы эликсира временно не подтверждены.")
    elif level is None:
        issues.append("Заполнение полосы эликсира неоднозначно.")
    anchors=detect_anchors(frame,anchor_candidates,settings)
    if len(anchors)!=2:
        issues.append("Не подтверждены два устойчивых элемента панели.")
    deploy,divider_kind,divider=detect_deployment(frame,hud_y,water=water)
    if deploy is None:
        issues.append("Река/разделитель и территория размещения пока не подтверждены.")
    return LayoutScan(arena,deploy,slots,elixir,anchors,visible,level,tuple(fractions),
                      tuple(issues),hud_y,hand_overlay,divider_kind,divider,support)


def detect_layout(frame) -> Layout:
    """Explicit calibration still requires geometry, but never all card artwork."""
    scan=scan_layout(frame)
    if scan.layout is None:
        raise LayoutError("; ".join(scan.issues) or "Геометрия не подтверждена.")
    return scan.layout
