"""Paired dynamic probes using the external simulator, not a game implementation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import TrainingConfig
from .decks import load_decks
from .diagnostics import RunError
from .engine import make_training_env
from .observations import RUNTIME, read_contract, validate, digest
from .simulator_audit import Scenario, differences


def hidden_tail(cards, *, hand_size=4):
    """Preserve opening hand and next card; only permute unrevealed tail."""
    cards = list(cards)
    if len(cards) < hand_size + 3 or len(set(cards)) != len(cards):
        raise ValueError("Expected distinct cards and at least two unrevealed cards")
    start = hand_size + 1
    return cards[:start] + list(reversed(cards[start:]))


def common_action(a, b, hand_a, hand_b, tile_count):
    """Test fixture only: select identical legal public placement in both worlds."""
    ma, mb = np.asarray(a), np.asarray(b)
    if (ma.shape != mb.shape or ma.ndim != 1 or tile_count <= 0 or
            len(hand_a) != len(hand_b) or ma.size != 1 + len(hand_a)*tile_count):
        raise RunError("Unexpected action grid")
    for action in np.flatnonzero((ma != 0) & (mb != 0)):
        if action and hand_a[(int(action)-1)//tile_count] == hand_b[(int(action)-1)//tile_count]:
            return int(action)
    return 0


def _public(env):
    # Compare same controlled engine worlds. Deliberately exclude private
    # hand/deck/next-card/elixir, pending queues and simulator RNG.
    state = env.battle_state
    return (state.tick, state.overtime, state.game_over, state.winner,
            tuple((tuple(p.tower_hp), p.crowns, p.king_active) for p in state.players),
            tuple(state.entities), tuple(state.spells), tuple(state.projectiles),
            tuple(env.last_results))


def _changed_fields(a, b, spec):
    return [name for name, offset, n in spec["vector_layout"]
            if np.any(a["vector"][offset:offset+n] != b["vector"][offset:offset+n])]


def _probe(config, blue, red, seed, changed_seat, steps, max_plays):
    cards = [list(blue.cards), list(red.cards)]
    index = 0 if changed_seat == "blue" else 1
    observer = "red" if changed_seat == "blue" else "blue"
    alternate = [c[:] for c in cards]
    alternate[index] = hidden_tail(alternate[index])
    a, b = None, None
    try:
        a = make_training_env(config, state_mutator=Scenario(*cards))
        b = make_training_env(config, state_mutator=Scenario(*alternate))
        spec = read_contract(a)
        if spec != read_contract(b):
            raise RunError("Paired contracts differ")
        x, _ = a.reset(seed=seed)
        y, _ = b.reset(seed=seed)
        pa, pb = a.battle_state.players[index], b.battle_state.players[index]
        initial_equal = (pa.hand == pb.hand and pa.next_card == pb.next_card
                         and pa.elixir_milli == pb.elixir_milli and pa.deck != pb.deck)
        first_difference = None
        first_public_difference = None
        positive_control = False
        attempted = accepted = matched_frames = 0
        deployments = []
        for step in range(steps + 1):
            for observations in (x, y):
                for seat in ("blue", "red"):
                    validate(observations[seat], spec)
            tick = int(a.battle_state.tick)
            if _public(a) != _public(b):
                first_public_difference = tick
                break
            diff = differences(x[observer], y[observer])
            if any(diff.values()) and first_difference is None:
                first_difference = {"tick": tick, "array_differences": diff,
                                    "changed_vector_fields": _changed_fields(x[observer], y[observer], spec)}
            positive_control |= any(differences(x[changed_seat], y[changed_seat]).values())
            matched_frames += 1
            if step == steps or not a.agents or not b.agents:
                break
            pa, pb = a.battle_state.players[index], b.battle_state.players[index]
            action = (common_action(x[changed_seat]["action_mask"], y[changed_seat]["action_mask"],
                                    pa.hand, pb.hand, spec["tiles"][0] * spec["tiles"][1])
                      if attempted < max_plays else 0)
            actions = {changed_seat: action, observer: 0}
            if action:
                attempted += 1
            x, _, _, _, _ = a.step(actions)
            y, _, _, _, _ = b.step(actions)
            if action:
                ra = [r for r in a.last_results if r.team == index and r.status == 0]
                rb = [r for r in b.last_results if r.team == index and r.status == 0]
                if len(ra) == len(rb) == 1 and ra == rb:
                    accepted += 1
                    deployments.append({"tick": tick, "action": action, "status": "matched_success"})
        return {"seed": seed, "blue_deck": blue.id, "red_deck": red.id,
                "changed_seat": changed_seat, "observer": observer, "initial_control": bool(initial_equal),
                "positive_control": bool(positive_control), "public_matched_frames": matched_frames,
                "attempted_placements": attempted, "matched_successful_placements": accepted,
                "deployments": deployments, "first_observation_difference": first_difference,
                "first_public_difference_tick": first_public_difference,
                "contract_sha256": digest(spec),
                "passed": bool(initial_equal and positive_control and matched_frames == steps+1
                               and attempted >= 2 and accepted == attempted
                               and first_difference is None and first_public_difference is None)}
    finally:
        if a is not None:
            a.close()
        if b is not None:
            b.close()


def audit_dynamic(config: TrainingConfig, heldout: Path, *, seeds=(42001, 42017), steps=60, max_plays=3):
    training = {frozenset(d.cards) for d in load_decks(config.curated_decks)}
    decks = load_decks(heldout)
    combos = {frozenset(d.cards) for d in decks}
    if not 2 <= len(decks) <= 16 or len(combos) != len(decks) or combos & training:
        raise ValueError("Expected distinct held-out combinations")
    if (not 1 <= len(seeds) <= 16 or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
        raise ValueError("Expected unique uint32 seeds")
    if type(steps) is not int or not 20 <= steps <= 120 or type(max_plays) is not int or not 2 <= max_plays <= 4:
        raise ValueError("Expected 20..120 steps and 2..4 placements")
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for i, deck in enumerate(decks):
            for seat in ("blue", "red"):
                results.append(_probe(config, deck, decks[(i+1) % len(decks)], seed, seat, steps, max_plays))
    return {"schema": 1, "tool": "simulator_dynamic_audit", "runtime": RUNTIME,
            "seeds": list(seeds), "steps": steps, "max_plays": max_plays,
            "passed": all(r["passed"] for r in results), "scenarios": results,
            "total_matched_frames": sum(r["public_matched_frames"] for r in results),
            "total_matched_placements": sum(r["matched_successful_placements"] for r in results),
            "limitations": ["Only hidden tail permutations with equal opening hands, next card and initial elixir.",
                            "Fixture uses private hand identity only to select identical public actions; never exposes it to the policy.",
                            "Strict matched transitions, not a proof of all hidden fields or external game fidelity.",
                            "Held-out curated deck sets are distinct; random training can still have sampled them."]}
