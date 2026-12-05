"""Decision / dispatch contract for the USB prototype, independently testable."""
from __future__ import annotations

from dataclasses import dataclass
import time

from royale_ai.policy import decide
from .profile import Profile
from .vision import Scene


@dataclass(frozen=True)
class Move:
    slot: int
    card: str
    cost: int
    select: tuple[int,int]
    deploy: tuple[int,int]
    reason: str

    def as_dict(self):
        return {"slot":self.slot+1,"card":self.card,"cost":self.cost,"select":list(self.select),
                "deploy":list(self.deploy),"reason":self.reason,"policy":"baseline-v0.1"}


def plan_move(profile: Profile, scene: Scene) -> Move | None:
    if not scene.battle or scene.elixir is None:
        return None
    # All four slots must be recognized. Unknown templates never become moves.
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

    def consider(self, scene: Scene):
        if self.stopped:
            return "stopped", None
        if not scene.battle:
            self.stopped = True
            return "battle_lost", None
        now = self.clock()
        if self.pending is not None:
            move, before, deadline = self.pending
            if now >= deadline:
                self.stopped = True
                return "confirmation_timeout", None
            slot = scene.slots[move.slot] if len(scene.slots)==4 else None
            changed = slot is not None and slot.card is not None and slot.card.name != move.card
            dropped = (scene.elixir is not None and scene.elixir <= before-max(1,move.cost-1))
            # Require both independent signals. If the card cannot be identified
            # or regeneration masks the elixir delta then fail closed.
            if changed and dropped:
                self.pending = None
                self.confirmed += 1
                self.earliest = now+self.cooldown
                return "confirmed", move
            return "confirming", None
        if now < self.earliest:
            return "cooldown", None
        move = plan_move(self.profile,scene)
        return ("ready", move) if move else ("hold", None)

    def dispatch(self, adb, vision, move: Move, *, sleep=time.sleep, max_age=2.0):
        """Re-capture before any input. The plan must still be identical."""
        if self.stopped or self.pending is not None:
            raise RuntimeError("Контроллер остановлен или ждёт подтверждения.")
        started = self.clock()
        scene = vision.analyse(adb.capture_game())
        if self.clock()-started > max_age or plan_move(self.profile,scene) != move:
            return "stale"
        w,h = self.profile.width,self.profile.height
        # Second tap is only attempted after a fresh foreground check inside
        # adb.tap. No automatic retry if either ADB command fails.
        try:
            adb.tap(*move.select,width=w,height=h)
            sleep(.12)
            selected_frame_started = self.clock()
            selected_frame = adb.capture_game()
            if (self.clock()-selected_frame_started > max_age or
                    min(vision.anchor_scores(selected_frame)) < self.profile.anchor_threshold):
                raise RuntimeError("Интерфейс боя изменился после выбора карты; размещение заблокировано.")
            adb.tap(*move.deploy,width=w,height=h)
        except BaseException:
            self.stopped = True
            raise
        self.pending = (move,scene.elixir,self.clock()+self.confirm_timeout)
        self.actions += 1
        return "sent"
