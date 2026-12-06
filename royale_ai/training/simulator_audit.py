"""Metamorphic probes of the installed engine, not a second game implementation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import TrainingConfig
from .decks import _StateMutator, load_decks
from .engine import make_training_env
from .observations import RUNTIME, read_contract, validate, digest


class Scenario(_StateMutator):
    def __init__(self, blue, red, elixir=(6000, 6000)):
        self.decks, self.elixir = (blue, red), elixir

    def build(self, rng, cards):
        from royalegym import MatchSetup, deck_ids
        from royalegym.protocol import ShuffleMode
        return MatchSetup(decks=[deck_ids(d, cards) for d in self.decks],
                          shuffle=ShuffleMode.NONE, elixir_milli=list(self.elixir))

    def config(self):
        return {"decks": [list(d) for d in self.decks], "elixir": list(self.elixir)}


def differences(a, b):
    return {k: int(np.count_nonzero(a[k] != b[k])) for k in a}


def audit(config: TrainingConfig, heldout: Path, *, seed=42001):
    """Report empirical invariants under controlled changes of private state."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be uint32")
    training, decks = load_decks(config.curated_decks), load_decks(heldout)
    if len(decks) < 2 or any(frozenset(d.cards) in {frozenset(t.cards) for t in training} for d in decks):
        raise ValueError("Expected independent held-out deck combinations")
    # Default production decision cadence; the test uses real environment ticks.
    cfg = replace(config, decision_ms=500)
    results, details = [], []

    def check(name, passed, **evidence):
        results.append({"name": name, "pass": bool(passed), "evidence": evidence})

    for deck_index, a in enumerate(decks):
        b = decks[(deck_index + 1) % len(decks)]
        envs = []

        def start(blue, red, elixir=(6000, 6000)):
            env = make_training_env(cfg, state_mutator=Scenario(blue, red, elixir))
            envs.append(env)
            obs, _ = env.reset(seed=seed)
            return env, obs

        def wait(env, o, steps):
            for _ in range(steps):
                o, _, _, _, _ = env.step({"blue": 0, "red": 0})
            return o

        try:
            base, x = start(a.cards, b.cards)
            spec = read_contract(base)
            x, _ = base.reset(seed=seed)
            twin, y = start(a.cards, b.cards)
            sym, sym_o = start(a.cards, a.cards)
            red_changed, red_o = start(a.cards, list(reversed(b.cards)))
            blue_changed, blue_o = start(list(reversed(a.cards)), b.cards)
            red_elixir, re_o = start(a.cards, b.cards, (6000, 3000))
            blue_elixir, be_o = start(a.cards, b.cards, (3000, 6000))
            prefix = a.id
            for stage in (0, 10):
                if stage:
                    x, y = wait(base, x, stage), wait(twin, y, stage)
                    sym_o = wait(sym, sym_o, stage)
                    red_o, blue_o = wait(red_changed, red_o, stage), wait(blue_changed, blue_o, stage)
                    re_o, be_o = wait(red_elixir, re_o, stage), wait(blue_elixir, be_o, stage)
                for obs in (x, y, red_o, blue_o, sym_o, re_o, be_o):
                    for seat in ("blue", "red"):
                        validate(obs[seat], spec)
                for observer, changed, other, variable in (("blue", red_o, "red", "deck"),
                        ("red", blue_o, "blue", "deck"), ("blue", re_o, "red", "elixir"),
                        ("red", be_o, "blue", "elixir")):
                    diff = differences(x[observer], changed[observer])
                    control = differences(x[other], changed[other])
                    fields = [name for name, offset, size in spec["vector_layout"]
                              if np.any(x[observer]["vector"][offset:offset+size] !=
                                        changed[observer]["vector"][offset:offset+size])]
                    check(f"{prefix}/tick{base.battle_state.tick}/{observer}/hidden_{variable}",
                          not any(diff.values()) and any(control.values()),
                          observer_differences=diff, changed_seat_differences=control,
                          changed_vector_fields=fields,
                          changed_values={name: [float(x[observer]["vector"][offset]), float(changed[observer]["vector"][offset])]
                                          for name, offset, size in spec["vector_layout"] if name in fields and size == 1})
                check(f"{prefix}/tick{base.battle_state.tick}/repeat",
                      all(not any(differences(x[s], y[s]).values()) for s in x))
            reveal = base.config()["reveal"]
            check(f"{prefix}/reveal", all(not value for value in reveal.values()), reveal=reveal)
            # Same private state and no public actions: one legal deploy vs NOOP.
            mask = x["blue"]["action_mask"]
            legal = np.flatnonzero(mask)[1:]
            before = base.battle_state
            check(f"{prefix}/legal_choice", len(legal) > 0, legal_non_noop=len(legal))
            if len(legal):
                action = int(legal[0])
                slot = (action - 1) // (spec["tiles"][0] * spec["tiles"][1])
                cost = int(before.players[0].hand_costs[slot])
                initial = int(before.players[0].elixir_milli)
                after_wait = wait(twin, y, 1)
                after_play, _, _, _, _ = base.step({"blue": action, "red": 0})
                for obs in (after_wait, after_play):
                    for seat in obs:
                        validate(obs[seat], spec)
                p = base.battle_state
                q = twin.battle_state
                spend = q.players[0].elixir_milli - p.players[0].elixir_milli
                successes = [r for r in base.last_results if r.team == 0 and r.status == 0]
                check(f"{prefix}/wait_and_play", len(successes) == 1 and not twin.last_results
                      and spend == cost * 1000 and q.players[0].elixir_milli >= initial
                      and q.tick == p.tick == before.tick + spec["decision_ticks"],
                      action=action, cost=cost, spent_vs_noop=spend, successful_deploys=len(successes),
                      tick_delta=p.tick-before.tick)
            # Seat equality is not asserted: arena geometry may be asymmetric.
            # Expose deviations rather than hiding them by averaging.
            details.append({"deck": a.id, "seat_difference_at_idle": differences(sym_o["blue"], sym_o["red"]),
                            "blue_legal": int(sym_o["blue"]["action_mask"].sum()),
                            "red_legal": int(sym_o["red"]["action_mask"].sum()),
                            "contract_sha256": digest(spec)})
        finally:
            for env in envs:
                env.close()
    return {"schema": 1, "tool": "simulator_audit", "runtime": RUNTIME, "seed": seed,
            "heldout_decks": [d.id for d in decks], "passed": all(item["pass"] for item in results),
            "checks": results, "seat_diagnostics": details,
            "limitations": ["Controlled initial and idle observations only; no proof of absence of all leaks.",
                            "The elixir counter is seeded from the initial state by design in RoyaleGym 0.1.35; varying the initial bar tests sensitivity, not access to the live hidden bar.",
                            "Seat differences are diagnostic, not classified as bugs without geometry ground truth.",
                            "No external real-game ground truth; mechanics fidelity and unseen dynamics remain unverified.",
                            "Held-out curated combinations are distinct from training deck lists, not necessarily random training samples."]}
