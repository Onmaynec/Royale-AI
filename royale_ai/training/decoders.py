"""Experimental, offline-only decoding and paired comparisons.

The grouped decoder preserves the trained categorical distribution and legal
mask. It changes *how* its mass is summarized, not the weights or action space.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .diagnostics import RunError

MODES = ("argmax", "stochastic", "grouped")
GROUPED_REVISION = "wait-play-slot-tile-v1"


def grouped_action(logits, mask, *, hand_size: int, tile_count: int) -> int:
    """MAP of wait/play, then total slot mass, then highest legal tile.

    Ties are resolved by NOOP, lowest slot, then lowest tile respectively.
    Only the project's grid-only action layout is supported.
    """
    scores = np.asarray(logits, dtype=np.float64)
    legal = np.asarray(mask)
    if type(hand_size) is not int or type(tile_count) is not int or hand_size <= 0 or tile_count <= 0:
        raise RunError("Invalid grouped decoder grid")
    if (scores.ndim != 1 or scores.shape != legal.shape or legal.dtype != np.bool_ or
            scores.size != 1 + hand_size * tile_count or not legal[0]):
        raise RunError("Grouped decoder requires NOOP and a legal grid-only mask")
    if not np.isfinite(scores[legal]).all():
        raise RunError("Non-finite legal logits")
    weights = np.zeros_like(scores)
    weights[legal] = np.exp(scores[legal] - scores[legal].max())
    slots = weights[1:].reshape(hand_size, tile_count).sum(axis=1)
    if slots.sum() <= weights[0]:
        return 0
    slot = int(np.argmax(slots))
    start = 1 + slot * tile_count
    sl = slice(start, start + tile_count)
    return start + int(np.argmax(np.where(legal[sl], scores[sl], -np.inf)))


def paired_delta(candidate: list[float], reference: list[float]) -> dict[str, Any]:
    """Distribution-free per-matchup interval of paired mean score difference.

    Each seed is the statistical unit (both seats averaged); delta is in
    [-1,1], so Hoeffding uses range 2, not the range 1 of individual scores.
    """
    if not candidate or len(candidate) != len(reference):
        raise ValueError("Both modes must have the same nonempty seed pairs")
    if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
           for x in candidate + reference):
        raise ValueError("Invalid paired score")
    deltas = [a-b for a, b in zip(candidate, reference)]
    mean = sum(deltas) / len(deltas)
    radius = math.sqrt(2 * math.log(40) / len(deltas))
    interval = [max(-1., mean-radius), min(1., mean+radius)]
    return {"seed_pairs": len(deltas), "delta_score": round(mean, 6),
            "delta_ci95_bounded_pairs": [round(x, 6) for x in interval],
            "better_pairs": sum(d > 0 for d in deltas),
            "tied_pairs": sum(d == 0 for d in deltas), "worse_pairs": sum(d < 0 for d in deltas),
            "direction_supported": "candidate" if len(deltas) >= 20 and interval[0] > 0
            else "reference" if len(deltas) >= 20 and interval[1] < 0 else None}


def compare_decoders(results, seeds):
    """Compare modes only within the same opponent and matched seed/deck design."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    import json
    if not seeds or len(set(seeds)) != len(seeds):
        raise RunError("Invalid paired evaluation seeds")
    for result in results:
        key = result["opponent"], json.dumps(result["opponent_fingerprint"], sort_keys=True)
        mode = result["mode"]
        if mode not in MODES or mode in grouped.setdefault(key, {}):
            raise RunError("Unknown or duplicate decoder result")
        pairs = result["pairs"]
        if [p["seed"] for p in pairs] != seeds or any(
                len(p["a_scores"]) != 2 or any(type(v) not in (int, float) or v not in (0., .5, 1.)
                for v in p["a_scores"]) for p in pairs):
            raise RunError("Incomplete or invalid matched seed outcomes")
        grouped[key][mode] = result
    comparisons = []
    for (opponent, _), modes in grouped.items():
        if "grouped" not in modes:
            continue
        a = modes["grouped"]
        design = [(p["a_deck"], p["b_deck"]) for p in a["pairs"]]
        for mode in ("argmax", "stochastic"):
            if mode not in modes:
                continue
            b = modes[mode]
            if design != [(p["a_deck"], p["b_deck"]) for p in b["pairs"]]:
                raise RunError("Decoder deck design differs")
            scores = lambda r: [sum(p["a_scores"])/2 for p in r["pairs"]]
            comparisons.append({"opponent": opponent, "opponent_fingerprint": a["opponent_fingerprint"],
                                "candidate_mode": "grouped", "reference_mode": mode,
                                **paired_delta(scores(a), scores(b))})
    return comparisons
