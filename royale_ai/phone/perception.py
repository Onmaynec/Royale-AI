"""Явная неопределённость, классификация и согласованность кадров.

Наличие HUD никогда не доказывает приватный тип боя. Результаты этого
модуля предназначены для наблюдения и офлайн-оценки, а не для ввода.
"""
from __future__ import annotations

from dataclasses import dataclass
from .autocal import LayoutScan, scan_layout
from .vision_settings import DEFAULT_SETTINGS, VISION_REVISION

SCREEN_KINDS = ("battle_hud", "partial_hud", "overlay", "lobby", "result", "unknown")
FIELDS = ("hud", "geometry", "screen", "overlay", "divider", "elixir",
          "slot_1", "slot_2", "slot_3", "slot_4",
          "card_1", "card_2", "card_3", "card_4",
          "cost_1", "cost_2", "cost_3", "cost_4", "troops", "tower_health", "timer", "battle_mode")


def classify_screen(scan: LayoutScan) -> str:
    if scan.hand_overlay:
        return "overlay"
    if scan.hud_y is None:
        # Without labelled reference data we cannot separate lobby/results
        # and unfamiliar screens reliably.
        return "unknown"
    if scan.layout is not None and scan.level is not None and len(scan.slot_visible)==4 and all(scan.slot_visible):
        return "battle_hud"
    return "partial_hud"


def compatible_geometry(previous, current, width, settings=DEFAULT_SETTINGS):
    if previous is None or current is None:
        return False
    tolerance=max(2,round(width*settings.geometry_tolerance))
    a=(previous.arena,previous.deploy,*previous.slots,previous.elixir,*previous.anchors)
    b=(current.arena,current.deploy,*current.slots,current.elixir,*current.anchors)
    return len(a)==len(b) and all(abs(x-y)<=tolerance for ra,rb in zip(a,b) for x,y in zip(ra,rb))


@dataclass
class TemporalTracker:
    """Стабильность только последовательных, текущих наблюдений."""
    previous: object = None
    resolution: tuple | None = None
    session: str | None = None
    index: int | None = None
    timestamp: float | None = None
    streak: int = 0

    def update(self, scan: LayoutScan, resolution, *, session, index, timestamp=None, settings=DEFAULT_SETTINGS):
        ready=classify_screen(scan)=="battle_hud"
        consecutive=(self.session==session and self.index is not None and index==self.index+1
                     and self.resolution==tuple(resolution))
        if timestamp is not None and self.timestamp is not None:
            consecutive=consecutive and 0 <= timestamp-self.timestamp <= 2.5
        stable=(ready and consecutive and compatible_geometry(self.previous,scan.layout,resolution[0],settings))
        self.streak=(self.streak+1 if stable else 1) if ready else 0
        self.previous=scan.layout if ready else None
        self.resolution=tuple(resolution)
        self.index,self.session,self.timestamp=index,session,timestamp
        return {"ready_streak":self.streak,"stable_geometry":self.streak>=2,
                "fresh_values_only":True}


def observation(scan: LayoutScan, resolution, *, temporal=None):
    """Версионированный контракт. None = данных нет, а не 0/отсутствие войск."""
    screen=classify_screen(scan)
    fields=dict.fromkeys(FIELDS)
    fields.update(hud=scan.hud_y is not None,geometry=scan.layout is not None,
                  screen=screen,overlay=(scan.hand_overlay or "none") if scan.hud_y is not None else None,
                  divider=scan.divider_kind,elixir=scan.level)
    if len(scan.slot_visible)==4:
        for i,visible in enumerate(scan.slot_visible,1):
            fields[f"slot_{i}"]=bool(visible)
    return {"schema":1,"vision_revision":VISION_REVISION,"resolution":list(resolution),
            "fields":fields,"temporal":temporal,
            "evidence":{"hud_track_support":scan.hud_support[0] if scan.hud_support else None,
                        "hud_stripe_support":scan.hud_support[1] if scan.hud_support else None,
                        "elixir_fractions":list(scan.fractions),"anchors":len(scan.anchors)},
            "uncertainty":{"kind":"heuristic_evidence_not_probability",
                           "issues":list(scan.issues),
                           "unknown_fields":[name for name,value in fields.items() if value is None]},
            "execution":{"allowed":False,"reason":"unverified_battle_mode"}}


def inspect_frame(frame, *, settings=DEFAULT_SETTINGS, tracker=None, session=None, index=None, timestamp=None):
    scan=scan_layout(frame,settings=settings)
    shape: tuple[int, ...] = getattr(frame,"shape",())
    resolution=(int(shape[1]),int(shape[0])) if len(shape)>=2 else (0,0)
    temporal=(tracker.update(scan,resolution,session=session,index=index,timestamp=timestamp,settings=settings)
              if tracker is not None else None)
    return scan,observation(scan,resolution,temporal=temporal)


def require_observation_only(execute, *, client=None):
    """Публичный CLI и физическое устройство не разрешают тестовые касания.

    In-memory unit-test doubles still exercise the legacy controller without USB.
    """
    from .adb import AdbClient
    if execute and (client is None or isinstance(client,AdbClient)):
        raise ValueError("В v0.7.0 ввод заблокирован: тип боя не подтверждён. Используйте наблюдение/replay.")
