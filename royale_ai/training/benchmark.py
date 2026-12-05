"""Determinism and throughput diagnostics for the installed battle simulator."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


def run_battle(seed: int, *, detailed: bool = False) -> dict[str, Any]:
    try:
        import numpy as np
        from royalegym import ClashParallelEnv, DefaultStateMutator, RustEngine
    except ImportError as exc:
        raise RuntimeError('Benchmark requires: pip install "royalegym[all]"') from exc
    env = ClashParallelEnv(engine=RustEngine(), state_mutator=DefaultStateMutator())
    rng = np.random.default_rng(seed + 1_000_000)
    obs, _ = env.reset(seed=seed)
    digest = hashlib.sha256()
    steps = 0
    while env.agents:
        actions = {}
        for agent in sorted(env.agents):
            mask = np.asarray(obs[agent]["action_mask"], dtype=np.bool_)
            valid = np.flatnonzero(mask)
            if not len(valid):
                raise RuntimeError("Engine returned empty action mask")
            actions[agent] = int(rng.choice(valid))
        obs, rewards, terminated, truncated, _ = env.step(actions)
        steps += 1
        # For determinism, hash the *same* observable data from two replays.
        record = {"actions": actions, "rewards": {str(k): float(v) for k, v in rewards.items()},
                  "done": {str(k): bool(v) for k, v in terminated.items()},
                  "truncated": {str(k): bool(v) for k, v in truncated.items()}}
        if detailed:
            record["observations"] = {str(a): _fingerprint_observation(obs[a]) for a in obs}
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        if steps > 20_000:
            raise RuntimeError("Runaway battle: exceeded 20,000 decision steps")
    state = env.battle_state
    result = {"seed": seed, "winner": int(state.winner), "tick": int(state.tick),
              "crowns": [int(p.crowns) for p in state.players],
              "decisions": steps, "trace_sha256": digest.hexdigest()}
    if hasattr(env, "close"):
        env.close()
    return result


def _fingerprint_observation(value):
    """Stable hash of visible state, excluding implementation-specific object repr."""
    import numpy as np
    def walk(obj):
        if isinstance(obj, dict):
            return {str(k): walk(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
        if isinstance(obj, (tuple, list)):
            return [walk(v) for v in obj]
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            if arr.dtype.hasobject:
                return walk(arr.tolist())
            return {"dtype": str(arr.dtype), "shape": arr.shape,
                    "bytes": hashlib.sha256(arr.tobytes()).hexdigest()}
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        raise TypeError(f"Unsupported observation type {type(obj).__name__}")
    raw = json.dumps(walk(value), sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def benchmark(count: int, seed: int, *, output: str | Path | None = None) -> dict:
    if not 1 <= count <= 1000:
        raise ValueError("count must be 1..1000")
    start = time.perf_counter()
    matches = [run_battle(seed + i) for i in range(count)]
    elapsed = time.perf_counter() - start
    result = {"tool": "offline_simulator_throughput", "matches": count,
              "elapsed_s": round(elapsed, 3),
              "matches_per_s": round(count / max(elapsed, 1e-9), 3),
              "decision_steps_per_s": round(sum(m["decisions"] for m in matches) / max(elapsed, 1e-9), 3),
              "seed": seed,
              "details": matches}
    if output:
        dest = Path(output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def verify(seed: int, *, detailed: bool = True) -> dict:
    first, second = run_battle(seed, detailed=detailed), run_battle(seed, detailed=detailed)
    result = {"seed": seed, "deterministic": first == second,
              "trace_sha256_first": first["trace_sha256"],
              "trace_sha256_second": second["trace_sha256"],
              "engine_vs_real_game_accuracy": "not measured"}
    if not result["deterministic"]:
        raise RuntimeError(f"The simulator produced differing traces: {result}")
    return result
