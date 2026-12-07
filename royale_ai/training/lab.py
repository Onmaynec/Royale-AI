"""Read-only, metadata-driven experiment catalogue and offline dashboard."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4
from typing import Any

from .artifacts import atomic_json
from .diagnostics import RunError, validate_checkpoint, _rows

MAX_FILES = 10000
MAX_JSON = 32 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}")


def read_json(path: Path):
    if path.is_symlink() or path.stat().st_size > MAX_JSON:
        raise RunError("Unsafe or oversized metadata file")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise RunError("Expected metadata object")
    return data


def _walk(root: Path):
    """Bounded traversal; never follow links or inspect checkpoint internals."""
    if not root.exists():
        return
    if not root.is_dir() or root.is_symlink():
        raise RunError("Catalogue root must be a real directory")
    count = 0
    for folder, dirs, files in os.walk(root, followlinks=False):
        path = Path(folder)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and
                         d not in ("checkpoints", "ladder", "snapshots", "final_model", "__pycache__") and
                         not (path / d).is_symlink())
        count += len(dirs) + len(files)
        if count > MAX_FILES:
            raise RunError("Catalogue limit exceeded; choose a narrower root")
        if "manifest.json" in files:
            dirs[:] = []
        yield path, sorted(files)


def _checkpoint(path: Path, entry=None, *, verify=False):
    item: dict[str, Any] = {"name": path.name, "status": "invalid", "steps": None, "iteration": None}
    try:
        if path.is_symlink() or not path.is_dir() or not path.name.isascii() or not path.name.isdigit():
            raise RunError("Invalid checkpoint directory")
        m = read_json(path / "manifest.json")
        steps, iteration = m["cumulative_env_steps"], m["iteration"]
        if (type(steps) is not int or steps < 0 or type(iteration) is not int or iteration < 0 or type(m.get("format_version")) is not int or m["format_version"] != 1 or
                type(m.get("cumulative_timesteps")) is not int or m["cumulative_timesteps"] < 0 or
                not isinstance(m.get("state_digest"), str) or not m["state_digest"]):
            raise RunError("Invalid checkpoint counters")
        if entry is not None and (entry["cumulative_env_steps"] != steps or entry["iteration"] != iteration):
            raise RunError("Index and manifest disagree")
        files = m["files"]
        from .diagnostics import REQUIRED_CHECKPOINT_FILES
        if not isinstance(files, dict) or not REQUIRED_CHECKPOINT_FILES.issubset(files):
            raise RunError("Incomplete checkpoint inventory")
        for relative, checksum in files.items():
            target = path / relative
            if (not isinstance(checksum, str) or not HEX.fullmatch(checksum) or
                    not target.resolve().is_relative_to(path.resolve()) or
                    any(p.is_symlink() for p in (target, *target.parents) if p != path.parent and p.is_relative_to(path))
                    or not target.is_file() or target.stat().st_size == 0):
                raise RunError("Missing or unsafe inventory entry")
        if verify and validate_checkpoint(path, m):
            raise RunError("Checkpoint SHA-256 verification failed")
        item.update(status="verified" if verify else "metadata-only", steps=steps, iteration=iteration,
                    timesteps=m.get("cumulative_timesteps"), actor_sha256=files["actor_critic/actor.safetensors"])
    except (OSError, ValueError, TypeError, KeyError, RunError) as exc:
        # No raw absolute paths in reports.
        item["error"] = type(exc).__name__ + ": checkpoint rejected"
    return item


def _run(path: Path, label: str, *, verify=False):
    result: dict[str, Any] = {"id": label, "kind": "run", "status": "invalid", "checkpoints": [], "latest": None}
    try:
        idx = path / "checkpoints"
        if idx.is_symlink():
            raise RunError("Linked checkpoint directory")
        index = read_json(idx / "index.json")
        entries = index["entries"]
        if index.get("format_version") != 1 or not isinstance(entries, list):
            raise RunError("Invalid index")
        names = [e["name"] for e in entries]
        if len(set(names)) != len(names) or any(not isinstance(n, str) or not n.isascii() or not n.isdigit() for n in names):
            raise RunError("Unsafe or duplicate index entry")
        cps = [_checkpoint(idx / e["name"], e, verify=verify) for e in entries]
        cps.sort(key=lambda c: (c["steps"] if c["steps"] is not None else -1, c["name"]))
        valid = [c for c in cps if c["status"] != "invalid"]
        result.update(status="partial" if len(valid) != len(cps) else "ready" if valid else "empty",
                      checkpoints=cps, latest=valid[-1]["name"] if valid else None)
        metrics = path / "metrics.jsonl"
        if metrics.is_file() and not metrics.is_symlink() and metrics.stat().st_size <= MAX_JSON:
            rows = _rows(metrics)
            if rows:
                result["metrics"] = {k: v for k, v in rows[-1].items()
                                     if k in ("run/cumulative_env_steps", "ppo/kl", "ppo/entropy",
                                              "policy/forced_noop_frac", "throughput/overall_steps_per_second")
                                     and type(v) in (float, int) and math.isfinite(v)}
        history = path / "research" / "history"
        if history.is_dir() and not history.is_symlink() and not history.parent.is_symlink():
            result["history"] = {"started": len(list(history.glob("*.started.json"))),
                                 "finished": len(list(history.glob("*.finished.json")))}
    except (OSError, ValueError, TypeError, KeyError, RunError, AttributeError):
        result["status"] = "invalid"
        result["error"] = "Index or metrics rejected"
    return result


def catalogue(roots, *, verify=False):
    items = []
    for i, root in enumerate(roots):
        root = Path(root)
        for path, files in _walk(root):
            label = f"{i+1}:{path.relative_to(root).as_posix()}"
            if (path / "checkpoints" / "index.json").is_file() or "identity.json" in files:
                items.append(_run(path, label, verify=verify))
            elif "manifest.json" in files and path.name.isdigit():
                cp = _checkpoint(path, verify=verify)
                items.append({"id": label, "kind": "archive", "status": cp["status"],
                              "checkpoints": [cp], "latest": cp["name"] if cp["status"] != "invalid" else None})
    return {"schema": 1, "roots": [{"number": i+1, "name": Path(r).name or "."} for i, r in enumerate(roots)],
            "verified_hashes": verify, "experiments": items}


def select(roots, run_id, checkpoint="latest"):
    result = catalogue(roots)
    item = next((r for r in result["experiments"] if r["id"] == run_id), None)
    if not item or item["status"] == "invalid":
        raise RunError("Unknown or invalid experiment ID")
    number, relative = run_id.split(":", 1)
    directory = Path(roots[int(number)-1]) / relative
    name = item["latest"] if checkpoint == "latest" else checkpoint
    listed = next((c for c in item["checkpoints"] if c["name"] == name), None)
    if not listed or listed["status"] == "invalid":
        raise RunError("Checkpoint not listed or invalid")
    path = directory / "checkpoints" / name if item["kind"] == "run" else directory
    cp = _checkpoint(path, verify=True)
    if cp["status"] != "verified":
        raise RunError("Checkpoint failed verification")
    return path, cp


def _league(path):
    report = read_json(path)
    if report.get("schema") != 1 or not isinstance(report.get("results"), list):
        raise RunError("Expected v0.8+ independent league report")
    for field in ("suite_sha256", "factory_config_sha256", "heldout_decks_sha256"):
        if not isinstance(report.get(field), str) or not HEX.fullmatch(report[field]):
            raise RunError("Missing league provenance")
    if (not isinstance(report.get("seeds"), list) or not report["seeds"] or
            any(type(s) is not int or not 0 <= s < 2**32 for s in report["seeds"]) or
            len(set(report["seeds"])) != len(report["seeds"])):
        raise RunError("Invalid seed set")
    fp = report.get("candidate_fingerprint")
    if not isinstance(fp, dict) or set(fp) != {"policy.json", "actor.safetensors"} or any(
        not isinstance(v, str) or not HEX.fullmatch(v) for v in fp.values()
    ):
        raise RunError("Invalid policy fingerprint")
    matchups = {}
    for result in report["results"]:
        key = (result["mode"], result["opponent"], json.dumps(result["opponent_fingerprint"], sort_keys=True))
        score = result["evaluation"]["a_score"]
        if key[0] == "grouped":
            from .decoders import GROUPED_REVISION
            if report.get("decoder_revision") != GROUPED_REVISION:
                raise RunError("Unknown grouped decoder revision")
        pairs = result["pairs"]
        if ([p["seed"] for p in pairs] != report["seeds"] or any(
                not isinstance(p["a_deck"], str) or not isinstance(p["b_deck"], str) or
                len(p["a_scores"]) != 2 or any(type(v) not in (int, float) or v not in (0., .5, 1.) for v in p["a_scores"])
                for p in pairs)):
            raise RunError("Invalid pair traces")
        if not isinstance(score, (float, int)) or not math.isclose(score, sum(sum(p["a_scores"]) for p in pairs) / (2 * len(pairs)), abs_tol=1e-6):
            raise RunError("Score and pair traces disagree")
        # Older schema-1 reports may not contain the conservative interval.
        delta = math.sqrt(math.log(40) / (2 * len(pairs)))
        ci = [round(max(0., score - delta), 6), round(min(1., score + delta), 6)]
        if "a_score_ci95_bounded_pairs" in result["evaluation"] and result["evaluation"]["a_score_ci95_bounded_pairs"] != ci:
            raise RunError("Invalid bounded interval")
        if (key in matchups or key[0] not in ("argmax", "stochastic", "grouped") or
                result["evaluation"]["games"] != 2 * len(report["seeds"]) or
                type(score) not in (int, float) or not 0 <= score <= 1 or not isinstance(ci, list) or
                len(ci) != 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in ci) or
                not 0 <= ci[0] <= score <= ci[1] <= 1):
            raise RunError("Malformed or duplicate league matchup")
        matchups[key] = {"mode": key[0], "opponent": key[1], "score": score, "ci95": ci,
                         "deck_pairs": [[p["a_deck"], p["b_deck"]] for p in pairs],
                         "pair_scores": [sum(p["a_scores"])/2 for p in pairs]}
    if not isinstance(report.get("runtime"), dict) or not report["runtime"]:
        raise RunError("Missing runtime provenance")
    if not matchups:
        raise RunError("Empty league")
    from .decoders import compare_decoders
    derived = compare_decoders(report["results"], report["seeds"])
    if "decoder_comparisons" in report and report["decoder_comparisons"] != derived:
        raise RunError("Decoder comparison does not match pair traces")
    return report, matchups


def compare(a: Path, b: Path):
    ra, ma = _league(a)
    rb, mb = _league(b)
    environment_field = "evaluation_environment_sha256" if all(
        isinstance(r.get("evaluation_environment_sha256"), str) and HEX.fullmatch(r["evaluation_environment_sha256"])
        for r in (ra, rb)) else "factory_config_sha256"
    for field in ("suite_sha256", environment_field, "heldout_decks_sha256", "seeds", "runtime"):
        if ra[field] != rb[field]:
            raise RunError(f"Different evaluation design: {field}")
    if ma.keys() != mb.keys() or any(ma[k]["deck_pairs"] != mb[k]["deck_pairs"] for k in ma.keys() & mb.keys()):
        raise RunError("Different modes, opponents or frozen reference identities")
    from .decoders import paired_delta
    return {"schema": 1, "a": ra["candidate_fingerprint"], "b": rb["candidate_fingerprint"],
            "seed_pairs": len(ra["seeds"]), "suite_sha256": ra["suite_sha256"],
            "environment_match": environment_field,
            "matchups": [{"mode": key[0], "opponent": key[1], "a": ma[key]["score"], "b": mb[key]["score"],
                          "delta": round(ma[key]["score"] - mb[key]["score"], 8),
                          "a_ci95": ma[key]["ci95"], "b_ci95": mb[key]["ci95"],
                          **paired_delta(ma[key]["pair_scores"], mb[key]["pair_scores"])} for key in sorted(ma)],
            "limitations": ["Paired deltas and bounded intervals use the seed pair as unit, not individual games.",
                            "Training progress is not evidence of strength."]}


def report_catalogue(roots):
    reports = []
    for i, root in enumerate(roots):
        root = Path(root)
        for path, files in _walk(root):
            for name in files:
                if not name.endswith(".json") or name in ("manifest.json", "policy.json", "environment.json", "config.json"):
                    continue
                try:
                    data = read_json(path / name)
                    if "candidate_fingerprint" in data and "suite_sha256" in data:
                        record, matchups = _league(path / name)
                        reports.append({"id": f"{i+1}:{(path/name).relative_to(root).as_posix()}",
                                        "kind": "league", "seed_pairs": len(record["seeds"]),
                                        "actor_sha256": record["candidate_fingerprint"]["actor.safetensors"],
                                        "matchups": list(matchups.values()),
                                        "decoder_comparisons": record.get("decoder_comparisons", [])})
                except (OSError, ValueError, KeyError, TypeError, RunError, AttributeError):
                    continue
    return reports


def dashboard(roots, reports, output: Path, *, verify=False):
    if output.suffix.lower() != ".html":
        raise RunError("Dashboard output must be HTML")
    data = catalogue(roots, verify=verify)
    data["reports"] = report_catalogue(reports)
    def cell(value):
        return "<td>" + escape(str(value)) + "</td>"
    rows = []
    for item in data["experiments"]:
        for cp in item["checkpoints"] or [{}]:
            rows.append("<tr>" + "".join(cell(value) for value in (item["id"], item["kind"], item["status"],
                        cp.get("name", "—"), cp.get("steps", "—"), cp.get("status", "—"),
                        item.get("metrics", {}), item.get("history", {}))) + "</tr>")
    evaluations = []
    for report in data["reports"]:
        for match in report["matchups"]:
            evaluations.append("<tr>" + "".join(cell(value) for value in (report["id"],
                report["actor_sha256"][:12], report["seed_pairs"], match["mode"], match["opponent"],
                match["score"], match["ci95"])) + "</tr>")
    def table(headers, rows):
        return "<table><thead><tr>" + "".join("<th>" + escape(h) + "</th>" for h in headers) + "</tr></thead><tbody>" + (
            "".join(rows) if rows else '<tr><td colspan="20">Нет данных в выбранных каталогах</td></tr>') + "</tbody></table>"
    html = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Royale AI — Research Lab</title><style>body{font:15px system-ui;background:#101827;color:#e5eaf4;padding:24px}
h1,h2{color:#8edaf5}table{width:100%;border-collapse:collapse;display:block;overflow:auto}td,th{padding:10px;text-align:left;border-bottom:1px solid #36445a}
th{background:#25354b}small{color:#b0c1db}p{max-width:85ch}</style><h1>Royale AI · Research Lab</h1>
<p>Локальный каталог, без загрузки весов. Статус metadata-only не подтверждает SHA-256. Шаги обучения не означают силу.</p>"""
    html += "<p>" + escape(f"Эксперименты: {len(data['experiments'])} · Независимые отчёты: {len(data['reports'])}") + "</p>"
    html += "<h2>Эксперименты и сохранения</h2>" + table(["ID", "Тип", "Запуск", "Checkpoint", "Шаги среды", "Проверка", "Метрики", "История"], rows)
    html += "<h2>Независимая лига</h2>" + table(["Отчёт", "Actor SHA", "Seed-пары", "Режим", "Противник", "Score", "CI95"], evaluations)
    decoder_rows = []
    for report in data["reports"]:
        for entry in report["decoder_comparisons"]:
            decoder_rows.append("<tr>" + "".join(cell(v) for v in (report["id"], entry["opponent"],
                entry["reference_mode"], entry["seed_pairs"], entry["delta_score"],
                entry["delta_ci95_bounded_pairs"], entry["direction_supported"])) + "</tr>")
    html += "<h2>Парное сравнение grouped</h2>" + table(["Отчёт", "Противник", "Режим сравнения",
        "Seed-пары", "Δ score", "CI95 разности", "Поддержанное направление"], decoder_rows)
    html += "<p><small>Сравнение допускается только при одинаковом дизайне оценки; используйте lab compare. Без доступа к телефону.</small></p></html>"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name("." + output.name + "." + uuid4().hex)
    try:
        temp.write_text(html, encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return data


def journal(directory: Path, operation, details):
    """Independent, unique immutable event file (no rewrite or shared append)."""
    event_id = uuid4().hex
    event = {"schema": 1, "id": event_id, "utc": datetime.now(timezone.utc).isoformat(),
             "operation": operation, "details": details}
    atomic_json(directory / (event_id + ".json"), event)
    return event_id
