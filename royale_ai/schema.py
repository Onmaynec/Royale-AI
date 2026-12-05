"""Conservative observation contract: incomplete perception => HOLD."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Card:
    name: str
    cost: int
    role: str
    strength: float

    @classmethod
    def from_mapping(cls, payload: dict) -> "Card":
        card = cls(
            name=str(payload["name"]),
            cost=int(payload["cost"]),
            role=str(payload["role"]),
            strength=float(payload["strength"]),
        )
        if not 1 <= card.cost <= 10 or card.role not in {"attack", "defense", "hybrid"}:
            raise ValueError("Invalid card cost or role")
        if not 0 <= card.strength <= 1:
            raise ValueError("Strength must be normalized to [0,1]")
        return card


@dataclass(frozen=True)
class Observation:
    source: str
    confidence: float
    elixir: int | None
    enemy_pressure: float | None
    threatened_lane: str | None
    hand: tuple[Card, ...]

    @classmethod
    def from_mapping(cls, payload: dict) -> "Observation":
        obj = cls(
            source=str(payload.get("source", "unknown")),
            confidence=float(payload.get("confidence", 0)),
            elixir=(None if payload.get("elixir") is None else int(payload["elixir"])),
            enemy_pressure=(None if payload.get("enemy_pressure") is None else float(payload["enemy_pressure"])),
            threatened_lane=payload.get("threatened_lane"),
            hand=tuple(Card.from_mapping(c) for c in payload.get("hand", [])),
        )
        if not 0 <= obj.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        if obj.elixir is not None and not 0 <= obj.elixir <= 10:
            raise ValueError("elixir must be in [0,10]")
        if obj.enemy_pressure is not None and not 0 <= obj.enemy_pressure <= 1:
            raise ValueError("enemy_pressure must be in [0,1]")
        if obj.threatened_lane not in {None, "left", "right"}:
            raise ValueError("threatened_lane must be left/right/null")
        return obj

    @classmethod
    def from_json(cls, filepath: str | Path) -> "Observation":
        return cls.from_mapping(json.loads(Path(filepath).read_text(encoding="utf-8")))
