"""Offline, deliberately simple baseline. NOT a trained Clash Royale model."""
from __future__ import annotations

from dataclasses import dataclass
from .schema import Observation


@dataclass(frozen=True)
class Decision:
    kind: str
    reason: str
    card: str | None = None
    lane: str | None = None
    position: tuple[float, float] | None = None  # normalized arena coordinates

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "card": self.card,
            "lane": self.lane,
            "position": self.position,
        }


def decide(obs: Observation) -> Decision:
    if obs.confidence < 0.85 or obs.elixir is None or obs.enemy_pressure is None or not obs.hand:
        return Decision(kind="hold", reason="insufficient or unreliable state")
    affordable = [c for c in obs.hand if c.cost <= obs.elixir]
    if not affordable:
        return Decision(kind="hold", reason="no affordable card")

    threatened = obs.enemy_pressure >= 0.55
    candidates = [c for c in affordable if c.role in ({"defense", "hybrid"} if threatened else {"attack", "hybrid"})]
    if not candidates:
        return Decision(kind="hold", reason="no suitable card for current situation")
    # Simple heuristic used to validate the interface, not competitive tactics.
    card = max(candidates, key=lambda c: (c.strength / c.cost, c.strength, -c.cost))
    lane = obs.threatened_lane or "left"
    x = 0.30 if lane == "left" else 0.70
    y = 0.72 if threatened else 0.52
    return Decision(
        kind="play", card=card.name, lane=lane, position=(x, y),
        reason="baseline defensive response" if threatened else "baseline attack",
    )
