"""Universal-deck curriculum for RoyaleGym: draw *different* decks each match.

The random branch delegates to the engine's own legal-ladder deck sampler.
The curated branch samples two decks independently. All construction/imports of
RoyaleGym types are delayed so configuration tests run without the engine.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Importing the real base class at module load gives a stable, top-level,
# Windows-spawn-compatible class when RoyaleGym is installed. Unit tests can
# still import this module when the optional research engine is unavailable.
try:
    from royalegym import StateMutator as _StateMutator
except ImportError:
    class _StateMutator:  # type: ignore[no-redef]
        pass


@dataclass(frozen=True)
class DeckSpec:
    id: str
    cards: tuple[str, ...]
    weight: float


def load_decks(path: str | Path) -> tuple[DeckSpec, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Deck configuration must be a nonempty JSON array")
    decks = []
    ids = set()
    for entry in payload:
        deck_id, cards, weight = entry["id"], entry["cards"], float(entry["weight"])
        if not isinstance(deck_id, str) or not deck_id or deck_id in ids:
            raise ValueError("Deck IDs must be unique, nonempty strings")
        if not isinstance(cards, list) or len(cards) != 8 or len(set(cards)) != 8:
            raise ValueError(f"Deck {deck_id} must have eight unique cards")
        if any(not isinstance(card, str) or not card.strip() for card in cards):
            raise ValueError(f"Deck {deck_id} contains an invalid card name")
        if not (0 < weight < float("inf")):
            raise ValueError("Deck weight must be positive and finite")
        ids.add(deck_id)
        decks.append(DeckSpec(deck_id, tuple(cards), weight))
    return tuple(decks)


def select_deck(rng: Any, decks: tuple[DeckSpec, ...]) -> DeckSpec:
    total = sum(d.weight for d in decks)
    pick = float(rng.random()) * total
    for deck in decks:
        pick -= deck.weight
        if pick < 0:
            return deck
    return decks[-1]


class UniversalDeckMutator(_StateMutator):
    """Top-level class so Python multiprocessing can pickle it on Windows."""

    def __init__(self, decks: tuple[DeckSpec, ...], random_fraction: float):
        if not 0 <= random_fraction <= 1:
            raise ValueError("random_fraction must be within [0,1]")
        if not decks and random_fraction != 1:
            raise ValueError("Curated deck pool cannot be empty unless random_fraction=1")
        self.decks = decks
        self.random_fraction = random_fraction

    def config(self) -> dict[str, object]:
        """Record all curriculum parameters for RoyaleLearn's environment audit.

        StateMutator's inherited config() returns {}, which would silently hide
        deck curriculum changes from the trainer's environment comparison.
        """
        return {
            "decks": [
                {"id": deck.id, "cards": list(deck.cards), "weight": deck.weight}
                for deck in self.decks
            ],
            "random_fraction": self.random_fraction,
        }

    def build(self, rng, cards):
        from royalegym import MatchSetup, DefaultStateMutator, deck_ids
        if float(rng.random()) < self.random_fraction:
            # Official external engine's own legal-ladder deck sampler.
            return DefaultStateMutator().build(rng, cards)
        a = select_deck(rng, self.decks)
        b = select_deck(rng, self.decks)
        try:
            return MatchSetup(decks=[deck_ids(a.cards, cards), deck_ids(b.cards, cards)])
        except Exception as exc:
            raise ValueError(
                f"Curriculum contains an unsupported name in {a.id!r} or {b.id!r}. "
                "Check configs/decks.json against the engine's card names."
            ) from exc


def make_universal_mutator(decks: tuple[DeckSpec, ...], random_fraction: float):
    return UniversalDeckMutator(decks, random_fraction)
