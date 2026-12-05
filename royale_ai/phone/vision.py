"""Conservative calibrated image recognition; no guessed simulator tensors."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from royale_ai.schema import Card, Observation
from .profile import Profile
from .autocal import appearance_signature, appearance_score, read_visual_elixir


def similarity(a, b) -> float:
    a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    if min(float(ga.std()), float(gb.std())) < 5:
        return 0.
    # Spatial correlation and color retention. Scores are similarity, not
    # calibrated probabilities. Do not treat unknown or near-tied cards as known.
    ga -= ga.mean()
    gb -= gb.mean()
    corr = float(np.sum(ga*gb)/(np.linalg.norm(ga)*np.linalg.norm(gb)))
    color = 1-float(np.abs(a-b).mean())/255
    return max(0., min(1., .85*corr+.15*color))


def purple(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (124, 65, 75), (179, 255, 255)) != 0


def elixir_segments(full):
    mask = purple(full)
    cells = np.array_split(mask, 10, axis=1)
    if any(int(cell.sum()) < 10 or cell.mean() < .08 for cell in cells):
        raise ValueError("Полный эликсир не распознан: выделите только фиолетовую полосу при 10/10.")
    return cells


def read_elixir(current, full):
    expected = elixir_segments(full)
    actual = np.array_split(purple(current), 10, axis=1)
    fractions = [float((a & e).sum()/e.sum()) for a,e in zip(actual,expected)]
    # Only count definitely full leading cells. A partial cell is rounded down;
    # interior gaps or disconnected purple blobs are inconsistent.
    count = 0
    tail = False
    partial = False
    for v in fractions:
        if v >= .95:
            if tail:
                return None, fractions
            count += 1
        else:
            if v >= .18:
                if tail or partial:
                    return None, fractions
                partial = True
            tail = True
    return count, fractions


@dataclass(frozen=True)
class Slot:
    index: int
    card: Card | None
    score: float
    margin: float
    appearance: np.ndarray | None = None

    @property
    def visible(self):
        return self.card is not None or self.appearance is not None

    def as_dict(self):
        return {"slot": self.index+1, "card": self.card.name if self.card else None,
                "cost": self.card.cost if self.card else None, "score": round(self.score,3),
                "margin": round(self.margin,3), "visible": self.visible,
                "identity": "named" if self.card else "visual_only" if self.appearance is not None else "unknown"}


@dataclass(frozen=True)
class Scene:
    anchor_scores: tuple[float, ...]
    battle: bool
    slots: tuple[Slot, ...]
    elixir: int | None
    elixir_fractions: tuple[float, ...]
    pressure: float | None
    lane: str | None

    def observation(self):
        known = [s for s in self.slots if s.card]
        conf = min([*self.anchor_scores, *(s.score for s in known)]) if known else 0.
        return Observation(source="phone-calibrated-template", confidence=conf if self.battle else 0.,
                           elixir=self.elixir, enemy_pressure=self.pressure,
                           threatened_lane=self.lane, hand=tuple(s.card for s in known))

    def as_dict(self):
        return {"battle": self.battle, "anchors": [round(x,3) for x in self.anchor_scores],
                "slots": [s.as_dict() for s in self.slots], "elixir": self.elixir,
                "elixir_fractions": [round(x,3) for x in self.elixir_fractions],
                "pressure": self.pressure, "lane": self.lane,
                "pressure_kind": "experimental_red_bar_proxy"}


class Vision:
    def __init__(self, profile: Profile):
        self.profile = profile
        if profile.automatic:
            if read_visual_elixir(profile.elixir_full,profile.elixir_full)[0]!=10:
                raise ValueError("Эталон автоматического эликсира не подтверждён.")
        else:
            elixir_segments(profile.elixir_full)

    def anchor_scores(self, frame):
        self.profile.check_frame(frame)
        return tuple(similarity(r.crop(frame), image) for r,image in self.profile.anchors)

    def slot(self, frame, i):
        p = self.profile
        image = p.slots[i].crop(frame)
        if p.automatic:
            signature = appearance_signature(image)
            return Slot(i,None,1. if signature is not None else 0.,0.,signature)
        by_name = {}
        for template in p.cards:
            score = similarity(image, template.image)
            if template.name not in by_name or score > by_name[template.name][0]:
                by_name[template.name] = (score, template)
        ranked = sorted(by_name.values(), key=lambda v: -v[0])
        if not ranked:
            return Slot(i,None,0.,0.)
        score, best = ranked[0]
        margin = score-ranked[1][0] if len(ranked)>1 else score
        card = None
        if score >= p.card_threshold and margin >= p.card_margin:
            card = Card(best.name,best.cost,best.role,best.strength)
        return Slot(i,card,score,margin)

    def pressure(self, frame):
        # Experimental visual cue: short horizontal red health bars within the
        # lower half. Does not distinguish troop types or guarantee their presence.
        a = self.profile.arena
        lower = a.crop(frame)[a.h//2:]
        hsv = cv2.cvtColor(lower,cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv,(0,135,125),(10,255,255)) | cv2.inRange(hsv,(170,135,125),(179,255,255))
        contours,_ = cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        count = [0,0]
        for c in contours:
            x,y,w,h = cv2.boundingRect(c)
            if (.008*a.w <= w <= .14*a.w and 1 <= h <= .025*a.h and
                    w >= 2.5*h and cv2.contourArea(c) >= .35*w*h):
                count[int(x+w/2 >= a.w/2)] += 1
        if not sum(count):
            return 0., None
        return min(1., .55+.12*(sum(count)-1)), "left" if count[0]>=count[1] else "right"

    def analyse(self, frame):
        scores = self.anchor_scores(frame)
        if min(scores) < self.profile.anchor_threshold:
            return Scene(scores,False,(),None,(),None,None)
        slots = tuple(self.slot(frame,i) for i in range(4))
        # The same card cannot normally occupy two hand slots. Reject both
        # matches instead of guessing which is correct.
        names = [s.card.name for s in slots if s.card]
        slots = tuple(Slot(s.index,None,s.score,s.margin) if s.card and names.count(s.card.name)>1 else s
                      for s in slots)
        # Identical artwork in two slots usually means a layout failure.
        if self.profile.automatic:
            invalid = {i for i in range(len(slots)) for j in range(len(slots)) if i!=j
                       and appearance_score(slots[i].appearance,slots[j].appearance)>.94}
            slots = tuple(Slot(s.index,None,0.,0.) if i in invalid else s for i,s in enumerate(slots))
        reader = read_visual_elixir if self.profile.automatic else read_elixir
        elixir, fractions = reader(self.profile.elixir.crop(frame), self.profile.elixir_full)
        pressure,lane = self.pressure(frame)
        return Scene(scores,True,slots,elixir,tuple(fractions),pressure,lane)
