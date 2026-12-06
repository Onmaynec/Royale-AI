"""Offline, dependency-free analysis of existing RoyaleLearn runs.

Never executes or deserializes checkpoint .pt files (pickle). Checkpoint
integrity is checked using SHA-256 from the manifest, when requested.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import statistics
import re


class RunError(RuntimeError):
    pass


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    result = []
    with path.open('r', encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RunError(f'{path.name} line {number}: invalid JSON ({exc.msg})') from exc
            if not isinstance(data, dict):
                raise RunError(f'{path.name} line {number}: expected JSON object')
            result.append(data)
    return result


def latest_checkpoint(run: Path) -> tuple[Path, dict] | None:
    index = run / 'checkpoints' / 'index.json'
    if not index.is_file():
        return None
    data = _json(index)
    entries = data.get('entries', [])
    if not isinstance(entries, list) or not entries:
        return None
    # Index order is not assumed. All paths must stay under the run directory.
    latest = max(entries, key=lambda e: int(e['cumulative_env_steps']))
    name = str(latest['name'])
    if not name.isdigit():
        raise RunError('Unsafe checkpoint name in index')
    path = run / 'checkpoints' / name
    if not path.is_dir() or not (path / 'manifest.json').is_file():
        raise RunError(f'Indexed checkpoint missing or incomplete: {path}')
    return path, _json(path / 'manifest.json')


# Core files required by the supported RoyaleLearn full checkpoint layout.
REQUIRED_CHECKPOINT_FILES = frozenset({
    "actor_critic/actor.safetensors", "actor_critic/critic.safetensors",
    "actor_critic/arch.json", "optimizers/actor_adam.pt", "optimizers/critic_adam.pt",
    "optimizers/misc.json", "rng/rng.json", "rollout/state.json", "schedules/state.json",
    "advantage/return_scaler.json", "ladder/champion.json", "ladder/pool.json",
    "ladder/ratings.json", "matchmaker/matchmaker.json", "rating/elo.json",
    "rating/ratings.json",
})


def validate_checkpoint(path: Path, manifest: dict) -> list[str]:
    if not isinstance(manifest, dict):
        return ["Invalid checkpoint manifest"]
    errors = []
    if type(manifest.get("format_version")) is not int or manifest["format_version"] != 1:
        errors.append("Unsupported checkpoint format_version")
    for key in ("iteration", "cumulative_env_steps", "cumulative_timesteps"):
        if type(manifest.get(key)) is not int or manifest[key] < 0:
            errors.append(f"Invalid manifest field: {key}")
    if not isinstance(manifest.get("state_digest"), str) or not manifest["state_digest"]:
        errors.append("Invalid manifest state_digest")
    inventory = manifest.get("files")
    if not isinstance(inventory, dict) or not inventory:
        return errors + ["Missing or empty checkpoint inventory"]
    errors.extend(f"Missing mandatory inventory entry: {name}"
                  for name in sorted(REQUIRED_CHECKPOINT_FILES - inventory.keys()))
    for relative, expected in inventory.items():
        if not isinstance(relative, str) or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            errors.append(f"Invalid checksum entry: {relative}")
            continue
        target = (path / relative).resolve()
        if not target.is_relative_to(path.resolve()):
            errors.append(f'Unsafe path: {relative}')
            continue
        if not target.is_file() or target.stat().st_size == 0:
            errors.append(f'Missing or empty file: {relative}')
            continue
        h = sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != expected:
            errors.append(f'Checksum mismatch: {relative}')
    return errors


def _num(row, key):
    value = row.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _summarise_episodes(episodes: list[dict]):
    learner = [e for e in episodes if e.get('policy_id') == 'learner']
    groups = defaultdict(list)
    for ep in learner:
        groups[str(ep.get('opponent_id', 'unknown'))].append(ep)
    outcome_stats = []
    for opponent, data in sorted(groups.items()):
        outcomes = [int(x['outcome']) for x in data if x.get('outcome') in (-1, 0, 1)]
        wins = sum(x == 1 for x in outcomes)
        draws = sum(x == 0 for x in outcomes)
        losses = sum(x == -1 for x in outcomes)
        outcome_stats.append({
            'opponent': opponent,
            'learner_seat_records': len(data),
            'wins': wins, 'draws': draws, 'losses': losses,
            'win_rate': round(wins / len(outcomes), 4) if outcomes else None,
            'note': 'Self-play mirror outcomes are not an independent skill test.' if opponent == 'learner' else None,
        })
    return outcome_stats


def analyse(run_dir: Path, verify_hashes: bool = False) -> dict:
    run = Path(run_dir).resolve()
    if not run.is_dir():
        raise RunError(f'Run folder does not exist: {run}')
    metrics = _rows(run / 'metrics.jsonl')
    if not metrics:
        raise RunError(f'No metrics.jsonl training data in {run}')
    alarms = _rows(run / 'alarms.jsonl')
    episodes = _rows(run / 'episodes.jsonl')
    latest = latest_checkpoint(run)
    last = metrics[-1]
    first = metrics[0]
    warnings = []
    checkpoint_data = None
    if latest:
        path, manifest = latest
        checkpoint_data = {
            'name': path.name,
            'iteration': manifest.get('iteration'),
            'cumulative_timesteps': manifest.get('cumulative_timesteps'),
            'cumulative_env_steps': manifest.get('cumulative_env_steps'),
            'state_digest': manifest.get('state_digest'),
        }
        matching = [r for r in metrics if r.get('run/iteration') == manifest.get('iteration')]
        if matching and all(r.get('run/state_digest') != manifest.get('state_digest') for r in matching):
            warnings.append('Checkpoint state digest does not match the metrics row at the same iteration.')
        if verify_hashes:
            errors = validate_checkpoint(path, manifest)
            checkpoint_data['hashes_verified'] = not errors
            warnings.extend(errors)
    else:
        warnings.append('No indexed full checkpoint; final_model weights are not sufficient for full resume.')
    alarm_counts = Counter(a.get('name', 'unknown') for a in alarms if a.get('fired', True))
    for name in ('ppo/kl', 'ppo/explained_variance', 'policy/forced_noop_frac'):
        if _num(last, name) is None:
            warnings.append(f'Metric {name} absent from last iteration.')
    ppo_kl = _num(last, 'ppo/kl')
    if ppo_kl is not None and ppo_kl < 1e-5:
        warnings.append('PPO KL below 1e-5: investigate the small policy updates; this does not prove a broken optimizer.')
    forced = _num(last, 'policy/forced_noop_frac')
    if forced is not None and forced > 0.85:
        warnings.append('Over 85% forced-noop at decision boundaries: inspect masks and decision interval before changing rewards.')
    keys = (
        'run/cumulative_timesteps', 'run/cumulative_env_steps', 'run/wall_seconds',
        'throughput/overall_steps_per_second', 'throughput/collected_steps_per_second',
        'ppo/kl', 'ppo/clip_fraction', 'ppo/entropy', 'ppo/explained_variance',
        'ppo/value_loss', 'policy/forced_noop_frac', 'policy/cards_per_match',
        'policy/rollout_hold_rate', 'throughput/rollout_capacity_ratio',
    )
    def sample(row):
        return {key: float(f"{_num(row, key):.8g}") if _num(row, key) is not None else None for key in keys}
    series_keys = (
        'ppo/kl', 'ppo/explained_variance', 'ppo/entropy_normalised',
        'ppo/grad_norm_actor', 'ppo/update_magnitude_actor',
        'policy/rollout_choice_frac', 'policy/forced_noop_frac',
        'throughput/rollout_capacity_ratio', 'throughput/discarded_rows_frac',
        'throughput/overall_steps_per_second',
    )
    series = {k: [[r.get('run/iteration'), _num(r, k)] for r in metrics if _num(r, k) is not None] for k in series_keys}
    return {
        'run': str(run),
        'analysed_utc': datetime.now(timezone.utc).isoformat(),
        'iterations': len(metrics),
        'first': sample(first),
        'last': sample(last),
        'checkpoint': checkpoint_data,
        'alarm_counts': dict(sorted(alarm_counts.items())),
        'episode_outcomes': _summarise_episodes(episodes),
        'total_episode_records': len(episodes),
        'total_learner_seat_records': sum(e.get('policy_id') == 'learner' for e in episodes),
        'warnings': warnings,
        'series': series,
    }


def _spark_svg(points: list[list], width=740, height=135) -> str:
    values = [(int(x), float(y)) for x, y in points if x is not None and y is not None]
    if not values:
        return '<p>No data</p>'
    lo = min(v for _, v in values)
    hi = max(v for _, v in values)
    span = max(hi - lo, 1e-12)
    xs = [x for x, _ in values]
    xmin = min(xs)
    xmax = max(xs)
    xspan = max(xmax - xmin, 1)
    poly = ' '.join(f'{24 + (x-xmin)/xspan*(width-48):.1f},{height-25-(v-lo)/span*(height-52):.1f}' for x,v in values)
    return (f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Line plot" '
            'style="max-width:100%;height:auto">'
            f'<path d="M24 12 V{height-25} H{width-24}" fill="none" stroke="#475569" />'
            f'<polyline points="{poly}" fill="none" stroke="#38bdf8" stroke-width="2.5" />'
            f'<text x="25" y="17" fill="#94a3b8" font-size="12">max {hi:.4g}</text>'
            f'<text x="25" y="{height-8}" fill="#94a3b8" font-size="12">min {lo:.4g} · iterations {xmin}–{xmax}</text></svg>')


def write_report(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == '.json':
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return
    if path.suffix.lower() != '.html':
        raise RunError('Report output must have .html or .json extension')
    last = report['last']
    items = [
        ('Total timesteps', last['run/cumulative_timesteps']),
        ('Iterations', report['iterations']),
        ('Overall steps/sec', last['throughput/overall_steps_per_second']),
        ('PPO KL', last['ppo/kl']),
        ('Forced NOOP', last['policy/forced_noop_frac']),
        ('Explained variance', last['ppo/explained_variance']),
    ]
    cards = ''.join(f'<div class="card"><small>{escape(k)}</small><strong>{v if v is not None else "—"}</strong></div>' for k, v in items)
    warning_html = ''.join(f'<li>{escape(s)}</li>' for s in report['warnings']) or '<li>None from configured checks</li>'
    alarms_html = ''.join(f'<li>{escape(k)}: {v}</li>' for k, v in report['alarm_counts'].items()) or '<li>None logged</li>'
    episode_html = ''.join(f'<tr><td>{escape(x["opponent"])}</td><td>{x["wins"]}/{x["draws"]}/{x["losses"]}</td><td>{x["win_rate"] if x["win_rate"] is not None else "—"}</td></tr>' for x in report['episode_outcomes'])
    graphs = ''.join(f'<section><h2>{escape(k)}</h2>{_spark_svg(v)}</section>' for k, v in report['series'].items())
    intelligence = report.get('intelligence', {})
    findings = intelligence.get('findings', [])
    findings_html = ''.join('<li><strong>' + escape(f['code']) + ':</strong> ' +
                            escape(f['evidence']) + ' — ' + escape(f['action']) + '</li>'
                            for f in findings) or '<li>No configured signals fired.</li>'
    ladder = intelligence.get('ladder')
    ladder_html = (escape(json.dumps(ladder, indent=2)) if ladder else 'No ladder config found')
    html = f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Royale AI — Training Diagnostics</title>
<style>body{{font:15px system-ui;background:#0b0b0b;color:#ededed;max-width:1030px;margin:auto;padding:28px}}h1{{font-size:27px}}.sub,small{{color:#aaa}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px}}.card,section{{background:#181818;border:1px solid #333;border-radius:12px;padding:16px}}.card small,.card strong{{display:block}}.card strong{{font-size:23px;margin-top:8px}}section{{margin-top:18px}}h2{{font-size:17px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:8px;border-bottom:1px solid #333;text-align:left}}li{{margin:7px 0}}</style></head><body>
<h1>Royale AI · Training Diagnostics</h1><p class="sub">Offline report · {escape(report['run'])}</p><div class="cards">{cards}</div>
<section><h2>Warnings</h2><ul>{warning_html}</ul><h2>Alarms</h2><ul>{alarms_html}</ul></section>
<section><h2>Episode outcomes (learner perspective)</h2><p class="sub">Self-play mirror 50% is not an independent strength estimate. Scripted opponents are weak baselines.</p><table><tr><th>Opponent</th><th>Win / Draw / Loss</th><th>Win rate</th></tr>{episode_html}</table></section>
<section><h2>Intelligence Recovery: PPO interpretation</h2><ul>{findings_html}</ul>
<h2>League schedule</h2><pre style="white-space:pre-wrap">{ladder_html}</pre></section>
{graphs}<section><h2>Checkpoint</h2><pre>{escape(json.dumps(report['checkpoint'],indent=2))}</pre></section>
</body></html>'''
    path.write_text(html, encoding='utf-8')
