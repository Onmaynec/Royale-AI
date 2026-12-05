"""Read-only roster inspection and early validation of curated deck names."""
from __future__ import annotations

from .decks import load_decks


def audit(deck_file: str) -> dict:
    try:
        from royalegym import RustEngine
    except ImportError as exc:
        raise RuntimeError('Roster audit requires: pip install "royalegym[all]"') from exc
    cards = RustEngine().cards()
    names = {str(c.name): int(c.card_id) for c in cards}
    decks = load_decks(deck_file)
    missing = {d.id: [n for n in d.cards if n not in names] for d in decks}
    missing = {key: value for key, value in missing.items() if value}
    return {
        "total_engine_card_entries": len(cards),
        "unique_engine_card_names": len(names),
        "curated_decks": len(decks),
        "missing_card_names": missing,
        "all_curated_cards_supported": not missing,
        "note": "Presence in registry does not prove mechanics are fully accurate.",
    }
