"""Versioned, offline-only observations from the pinned simulator."""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .artifacts import atomic_json, load_snapshot
from .diagnostics import RunError
from .config import TrainingConfig

SCHEMA = 1
MAX_FRAMES = 64
MAX_BYTES = 48 * 1024 * 1024
KEYS = {"spatial", "vector", "action_mask", "mask_planes"}
RUNTIME = {"royalegym": "0.1.35", "royalesim": "0.1.67", "royalelearn": "0.5.27"}
SPEC_FIELDS = ("obs_space", "vector_layout", "spatial_layout", "frame_stack", "num_cards",
               "n_actions", "hand_size", "tiles", "decision_ms", "tick_ms", "decision_ticks",
               "regular_ticks", "overtime_ticks", "engine_build_digest", "obs_digest")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def contract(spec):
    import msgspec
    data = json.loads(msgspec.json.encode(spec))
    result = {key: data[key] for key in SPEC_FIELDS}
    if set(result["obs_space"]) != KEYS:
        raise RunError("Unsupported observation keys; a new contract revision is required")
    return result


def read_contract(env):
    """Use RoyaleLearn's own preflight layout reader, not guessed dimensions."""
    import msgspec
    from royalelearn.config import default_env_spec
    from royalelearn.rollout.envspec import read_env_spec
    if any(version(pkg) != expected for pkg, expected in RUNTIME.items()):
        raise RunError("Observation capture requires the pinned research runtime")
    factory = msgspec.structs.replace(default_env_spec(), decision_ms=env.decision_ms,
                                      env_fn="royale_ai.training.factory.build_env", truncation=[])
    adapter = SimpleNamespace(envs=[env], reset=env.reset,
                              single_observation_space=env.observation_space("blue"),
                              single_action_space=env.action_space("blue"))
    return contract(read_env_spec(adapter, factory, seed=0))


def validate(obs, spec, *, serialized=False):
    """Validate all inputs, including dtype, finite ranges and the legal mask."""
    if not isinstance(obs, dict) or set(obs) != KEYS or set(spec["obs_space"]) != KEYS:
        raise RunError("Unexpected or missing observation fields")
    result = {}
    for key in sorted(KEYS):
        field = spec["obs_space"][key]
        arr = np.asarray(obs[key])
        dtype = np.dtype(field["dtype"])
        if arr.shape != tuple(field["shape"]) or arr.dtype.kind not in "biuf":
            raise RunError(f"Bad shape or dtype: {key}")
        if not serialized and arr.dtype != dtype:
            raise RunError(f"Unexpected native dtype: {key}")
        low, high = np.asarray(field["low"]), np.asarray(field["high"])
        if low.size > 1:
            low = low.reshape((-1,) + (1,) * (arr.ndim - 1))
            high = high.reshape((-1,) + (1,) * (arr.ndim - 1))
        if not np.isfinite(arr).all() or np.any(arr < low) or np.any(arr > high):
            raise RunError(f"Nonfinite or out-of-range values: {key}")
        if dtype.kind in "biu" and not np.isin(arr, (0, 1)).all():
            raise RunError(f"Mask must be binary: {key}")
        result[key] = arr.astype(dtype, copy=False)
    mask = result["action_mask"]
    if len(mask) != spec["n_actions"] or not mask[0]:
        raise RunError("NOOP must be legal")
    if not np.array_equal(mask[1:], result["mask_planes"].reshape(-1)):
        raise RunError("Flat and spatial legal masks disagree")
    return result


def read_json(path: Path):
    if path.stat().st_size > MAX_BYTES:
        raise RunError("Observation file exceeds size limit")
    return json.loads(path.read_text(encoding="utf-8"))


def check_contract(spec):
    """Structural validation for standalone inspection; evaluation also checks exact model spec."""
    if not isinstance(spec, dict) or set(spec) != set(SPEC_FIELDS):
        raise RunError("Malformed contract")
    space = spec["obs_space"]
    if not isinstance(space, dict) or set(space) != KEYS:
        raise RunError("Unsupported contract keys")
    for key in KEYS:
        field = space[key]
        if (not isinstance(field, dict) or set(field) != {"shape", "dtype", "low", "high"} or
                field["dtype"] != ("int8" if key in ("action_mask", "mask_planes") else "float32") or
                not isinstance(field["shape"], list) or not field["shape"] or
                any(type(n) is not int or not 1 <= n <= 20000 for n in field["shape"]) or
                math.prod(field["shape"]) > 200000 or
                not isinstance(field["low"], list) or not isinstance(field["high"], list) or
                len(field["low"]) != len(field["high"]) or len(field["low"]) not in (1, field["shape"][0]) or
                any(type(v) not in (int, float) or not np.isfinite(v) for v in field["low"] + field["high"]) or
                any(lo > hi for lo, hi in zip(field["low"], field["high"]))):
            raise RunError("Invalid tensor specification")
    for key in ("frame_stack", "num_cards", "n_actions", "hand_size", "decision_ms", "tick_ms",
                "decision_ticks", "regular_ticks", "overtime_ticks"):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise RunError("Invalid timing or layout metadata")
    if spec["decision_ms"] != spec["tick_ms"] * spec["decision_ticks"]:
        raise RunError("Inconsistent timing metadata")
    for key in ("engine_build_digest", "obs_digest"):
        if not isinstance(spec[key], str) or not spec[key]:
            raise RunError("Missing simulator provenance")
    planes, spatial = space["mask_planes"]["shape"], space["spatial"]["shape"]
    if (len(planes) != 3 or len(spatial) != 3 or len(space["vector"]["shape"]) != 1 or
            planes[1:] != spatial[1:] or spec["tiles"] != planes[1:] or spec["hand_size"] != planes[0] or
            space["action_mask"]["shape"] != [1 + math.prod(planes)] or
            spec["n_actions"] != space["action_mask"]["shape"][0]):
        raise RunError("Inconsistent observation dimensions")


def capture(config: Path, output: Path, *, seed=42, frames=32, seat="blue", snapshot=True):
    from .engine import make_training_env
    if type(seed) is not int or not 0 <= seed < 2**32 or not 1 <= frames <= MAX_FRAMES or seat not in ("blue", "red"):
        raise ValueError("Invalid seed, seat or frame count (1..64)")
    if output.exists():
        raise RunError("Capture already exists; choose a fresh path")
    env = make_training_env(load_snapshot(config) if snapshot else TrainingConfig.load(config))
    try:
        spec = read_contract(env)
        check_contract(spec)
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        records: list[dict] = []
        while env.agents and len(records) < frames:
            actions = {}
            for agent in sorted(env.agents):
                valid = validate(obs[agent], spec)
                actions[agent] = int(rng.choice(np.flatnonzero(valid["action_mask"])))
            records.append({"index": len(records), "tick": int(env.battle_state.tick),
                            "recorded_action": actions[seat],
                            "observation": {k: v.tolist() for k, v in validate(obs[seat], spec).items()}})
            obs, _, _, _, _ = env.step(actions)
        payload = {"schema": SCHEMA, "source": "simulator", "runtime": RUNTIME,
                   "contract": spec, "seed": seed, "seat": seat, "frames": records}
        payload["sha256"] = digest(payload)
        atomic_json(output, payload)
        return summarize(payload)
    finally:
        env.close()


def load_capture(path: Path, expected=None):
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != {"schema", "source", "runtime", "contract", "seed", "seat", "frames", "sha256"}:
        raise RunError("Invalid capture envelope")
    if type(data["schema"]) is not int or data["schema"] != SCHEMA or data["source"] != "simulator" or data["runtime"] != RUNTIME:
        raise RunError("Unsupported source, schema or runtime: phone observations are not policy inputs")
    if digest({k: v for k, v in data.items() if k != "sha256"}) != data["sha256"]:
        raise RunError("Capture checksum mismatch")
    spec = data["contract"]
    check_contract(spec)
    if expected is not None and spec != expected:
        raise RunError("Observation contract differs from frozen policy")
    if type(data["seed"]) is not int or not 0 <= data["seed"] < 2**32 or data["seat"] not in ("blue", "red"):
        raise RunError("Invalid capture seed or seat")
    if not isinstance(data["frames"], list) or not 1 <= len(data["frames"]) <= MAX_FRAMES:
        raise RunError("Invalid capture length")
    observations = []
    tick = -1
    for i, record in enumerate(data["frames"]):
        if set(record) != {"index", "tick", "recorded_action", "observation"} or record["index"] != i or type(record["tick"]) is not int or record["tick"] <= tick or (i and record["tick"] != tick + spec["decision_ticks"]):
            raise RunError("Frames must be consecutive and ordered")
        tick = record["tick"]
        obs = validate(record["observation"], spec, serialized=True)
        a = record["recorded_action"]
        if type(a) is not int or not 0 <= a < len(obs["action_mask"]) or not obs["action_mask"][a]:
            raise RunError("Recorded action is illegal")
        observations.append(obs)
    return data, observations


def summarize(data):
    return {"schema": SCHEMA, "source": data["source"], "sha256": data["sha256"],
            "frames": len(data["frames"]), "seat": data["seat"], "seed": data["seed"],
            "contract_sha256": digest(data["contract"]),
            "shapes": {k: v["shape"] for k, v in data["contract"]["obs_space"].items()},
            "device_input": False}


def evaluate(path: Path, candidate: Path, config: Path, *, mode="argmax", seed=0):
    from .research import _prepare, DistributionTrace
    from .decoders import GROUPED_REVISION
    if mode not in ("argmax", "stochastic", "grouped") or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid decoder or seed")
    if any(version(pkg) != expected for pkg, expected in RUNTIME.items()):
        raise RunError("Evaluation requires the pinned research runtime")
    with TemporaryDirectory(prefix="royale-observation-") as tmp:
        actor, fp, _ = _prepare(candidate, config, Path(tmp), "candidate")
        if actor.spec.env_factory.env_fn != "royale_ai.training.factory.build_env":
            raise RunError("Only policies from the supported Royale AI training factory are accepted")
        data, frames = load_capture(path, contract(actor.spec))
        trace = DistributionTrace()
        player = actor.player(mode, seed, trace)
        actions = [player(obs) for obs in frames]
        return {**summarize(data), "candidate_fingerprint": fp, "mode": mode, "decoder_revision": GROUPED_REVISION if mode == "grouped" else None, "decoder_seed": seed,
                "legal_decisions": len(actions), "actions": actions,
                "recorded_action_matches": sum(a == f["recorded_action"] for a, f in zip(actions, data["frames"])),
                "distribution": trace.snapshot(),
                "limitations": ["Fixed recorded trajectory; actions are not executed.",
                                "No counterfactual reward or real-game strength can be inferred."]}


def vision_gap(perception):
    from royale_ai.phone.perception import FIELDS
    if not isinstance(perception, dict) or perception.get("schema") != 1 or not isinstance(perception.get("fields"), dict):
        raise RunError("Expected perception schema 1 with fields")
    fields = perception["fields"]
    if set(fields) != set(FIELDS):
        raise RunError("Unexpected perception fields")
    return {"schema": SCHEMA, "source": "phone", "policy_ready": False,
            "known_fields": [k for k in FIELDS if fields[k] is not None],
            "unknown_fields": [k for k in FIELDS if fields[k] is None],
            "missing_policy_inputs": {
                "spatial": "Verified troop identities, positions, health, spells and deployment zones",
                "vector": "Own deck/cycle, identity and costs, tower health, time, play history",
                "action_mask": "Verified legality of every action",
                "mask_planes": "Legal per-card tile grid"},
            "device_input": False, "reason": "No validated perception-to-policy encoder; no imputed features"}
