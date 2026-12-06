"""Decision / dispatch contract for the USB prototype, independently testable."""
from __future__ import annotations

from dataclasses import dataclass
import time
import math
from typing import TYPE_CHECKING

from royale_ai.policy import decide
if TYPE_CHECKING:
    from .profile import Profile
    from .vision import Scene
from .autocal import appearance_score


@dataclass(frozen=True)
class Move:
    slot: int
    card: str
    cost: int | None
    select: tuple[int,int]
    deploy: tuple[int,int]
    reason: str

    def as_dict(self):
        return {"slot":self.slot+1,"card":self.card,"cost":self.cost,"select":list(self.select),
                "deploy":list(self.deploy),"reason":self.reason,"policy":"visual-slot-v0.2" if self.cost is None else "baseline-v0.1"}


def plan_move(profile: Profile, scene: Scene) -> Move | None:
    if not scene.battle or scene.elixir is None:
        return None
    if profile.automatic:
        # Without a named card and its cost, wait until the entire elixir
        # bar is visually full. This is a transport-test policy, not tactics.
        if scene.elixir != 10 or len(scene.slots)!=4 or not all(s.visible for s in scene.slots):
            return None
        slot=scene.slots[0]
        if slot.appearance is None:
            return None
        x,y=profile.deploy.point(.70 if scene.lane=="right" else .30,.50)
        return Move(slot.index,f"Slot {slot.index+1} (unknown card)",None,
                    profile.slots[slot.index].point(),(x,y),"full elixir; anonymous visual slot")
    # All four named slots must be recognized. Unknown templates never become moves.
    if len(scene.slots) != 4 or any(s.card is None for s in scene.slots):
        return None
    decision = decide(scene.observation())
    if decision.kind != "play" or decision.position is None:
        return None
    matches = [s for s in scene.slots if s.card and s.card.name == decision.card]
    if len(matches) != 1:
        return None
    slot = matches[0]
    if slot.card.cost > scene.elixir:
        return None
    x,y = profile.deploy.point(*decision.position)
    return Move(slot.index,slot.card.name,slot.card.cost,profile.slots[slot.index].point(),
                (x,y),decision.reason)


class Controller:
    """No more than one outstanding placement; no retry on uncertain result."""
    def __init__(self, profile: Profile, *, cooldown: float=1.5, confirm_timeout: float=5.,
                 clock=time.monotonic):
        self.profile = profile
        self.cooldown = cooldown
        self.confirm_timeout = confirm_timeout
        self.clock = clock
        self.pending = None
        self.earliest = 0.
        self.actions = 0
        self.confirmed = 0
        self.stopped = False
        self.planned_appearance = None
        self.confirm_candidate = None

    def consider(self, scene: Scene):
        if self.stopped:
            return "stopped", None
        if not scene.battle:
            self.stopped = True
            return "battle_lost", None
        now = self.clock()
        if self.pending is not None:
            move, before, deadline, before_appearance = self.pending
            if now >= deadline:
                self.stopped = True
                return "confirmation_timeout", None
            slot = scene.slots[move.slot] if len(scene.slots)==4 else None
            if self.profile.automatic:
                # A changed slot must be visible, visibly different from the
                # pre-tap card, and stable across two frames.
                appearance = slot.appearance if slot is not None else None
                changed = appearance is not None and appearance_score(appearance,before_appearance)<.55
                dropped = scene.elixir is not None and scene.elixir <= before-1
                if changed and dropped:
                    if self.confirm_candidate is None or appearance_score(appearance,self.confirm_candidate)<.85:
                        self.confirm_candidate = appearance
                        return "confirming", None
                else:
                    self.confirm_candidate = None
            else:
                changed = slot is not None and slot.card is not None and slot.card.name != move.card
                dropped = scene.elixir is not None and scene.elixir <= before-max(1,move.cost-1)
            # Require both independent signals. If the card cannot be identified
            # or regeneration masks the elixir delta then fail closed.
            if changed and dropped:
                self.pending = None
                self.confirm_candidate = None
                self.confirmed += 1
                self.earliest = now+self.cooldown
                return "confirmed", move
            return "confirming", None
        if now < self.earliest:
            return "cooldown", None
        move = plan_move(self.profile,scene)
        self.planned_appearance = scene.slots[move.slot].appearance if move else None
        return ("ready", move) if move else ("hold", None)

    def _capture(self,adb):
        started=self.clock()
        frame=adb.capture_game()
        now=self.clock()
        acquired=getattr(adb,"last_frame_started",None)
        if not isinstance(acquired,(int,float)) or not math.isfinite(acquired) or not started<=acquired<=now:
            acquired=started
        return frame,acquired

    def hold_geometry(self):
        """Temporary observation loss never permits a new action or a retry."""
        if self.pending is not None and self.clock()>=self.pending[2]:
            self.stopped=True
            return "confirmation_timeout"
        return "geometry_wait"

    def dispatch(self, adb, vision, move: Move, *, sleep=time.sleep, max_age=2.0):
        """Re-capture before any input. The plan must still be identical."""
        from .perception import require_observation_only
        require_observation_only(True,client=adb)
        if self.stopped or self.pending is not None:
            raise RuntimeError("Контроллер остановлен или ждёт подтверждения.")
        frame,acquired=self._capture(adb)
        scene=vision.analyse(frame)
        if self.clock()-acquired > max_age or plan_move(self.profile,scene) != move:
            return "stale"
        appearance = scene.slots[move.slot].appearance
        if self.profile.automatic and (self.planned_appearance is None or
                appearance_score(appearance,self.planned_appearance)<.85):
            return "stale"
        w,h = self.profile.width,self.profile.height
        # Second tap is only attempted after a fresh foreground check inside
        # adb.tap. No automatic retry if either ADB command fails.
        try:
            adb.tap(*move.select,width=w,height=h,valid_until=acquired+max_age)
            sleep(.12)
            selected_frame,acquired=self._capture(adb)
            selected_scene = vision.analyse(selected_frame)
            if (self.clock()-acquired > max_age or not selected_scene.battle or
                    len(selected_scene.slots) != 4 or selected_scene.elixir is None or
                    not all(slot.visible for slot in selected_scene.slots) or
                    (self.profile.automatic and selected_scene.elixir != 10) or
                    (not self.profile.automatic and
                     (selected_scene.slots[move.slot].card is None or
                      selected_scene.slots[move.slot].card.name != move.card)) or
                    (move.cost is not None and selected_scene.elixir < move.cost) or
                    min(vision.anchor_scores(selected_frame)) < self.profile.anchor_threshold):
                raise RuntimeError("Интерфейс боя изменился после выбора карты; размещение заблокировано.")
            adb.tap(*move.deploy,width=w,height=h,valid_until=acquired+max_age)
        except BaseException:
            self.stopped = True
            raise
        self.pending = (move,scene.elixir,self.clock()+self.confirm_timeout,appearance)
        self.confirm_candidate = None
        self.actions += 1
        return "sent"
