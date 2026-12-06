"""Evidence-only greedy/stochastic policy health report; never alters weights.

All four traces are from the same checkpoint in an offline simulated arena.
This cannot prove the reason for NOOP preference or strength on live servers.
"""
from __future__ import annotations

import json
from pathlib import Path

FILES = {
    'greedy_noop': 'trace_greedy_noop.json',
    'stochastic_noop': 'trace_stochastic_noop.json',
    'greedy_random': 'trace_greedy_random.json',
    'stochastic_random': 'trace_stochastic_random.json',
}


class TraceDataError(ValueError):
    pass


def inspect_trace(path: Path, *, expected_greedy: bool, expected_opponent: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise TraceDataError(f'Missing trace: {path}')
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if raw.get('greedy') is not expected_greedy or raw.get('reference_b') != expected_opponent:
        raise TraceDataError(f'Trace has unexpected mode or opponent: {path}')
    evaluation = raw.get('evaluation', {})
    summary = evaluation.get('diagnostics', {}).get('action_totals', {}).get('a')
    if not isinstance(summary, dict):
        raise TraceDataError(f'Trace does not contain candidate action counters: {path}')
    values = [int(summary.get(k, -1)) for k in ('calls', 'noop', 'non_noop', 'unclassified')]
    if any(v < 0 for v in values) or values[0] != sum(values[1:]):
        raise TraceDataError(f'Invalid action totals in {path}')
    games = int(evaluation.get('games', -1))
    wins = int(evaluation.get('a_wins', -1))
    draws = int(evaluation.get('draws', -1))
    losses = int(evaluation.get('a_losses', -1))
    if games < 1 or wins < 0 or draws < 0 or losses < 0 or wins + draws + losses != games:
        raise TraceDataError(f'Invalid match totals in {path}')
    return {'file': str(path), 'model': raw.get('candidate_a'),
            'greedy': expected_greedy, 'opponent': expected_opponent,
            'games': games, 'wins': wins, 'draws': draws, 'losses': losses,
            'calls': values[0], 'noop': values[1], 'plays': values[2],
            'unclassified': values[3],
            'play_fraction': round(values[2] / values[0], 6) if values[0] else None}


def diagnose_policy_from_traces(report_dir: Path) -> dict:
    report_dir = Path(report_dir)
    traces = {}
    for key, filename in FILES.items():
        greedy, opponent = key.split('_', 1)
        traces[key] = inspect_trace(report_dir / filename,
                                    expected_greedy=(greedy == 'greedy'),
                                    expected_opponent=opponent)
    models = {v['model'] for v in traces.values()}
    if len(models) != 1:
        raise TraceDataError('Four traces must refer to the same candidate checkpoint')
    greedy_calls = sum(traces[k]['calls'] for k in traces if k.startswith('greedy_'))
    greedy_plays = sum(traces[k]['plays'] for k in traces if k.startswith('greedy_'))
    stochastic_plays = sum(traces[k]['plays'] for k in traces if k.startswith('stochastic_'))
    collapse = bool(greedy_calls >= 100 and greedy_plays == 0 and stochastic_plays > 0)
    return {
        'schema': 1, 'candidate': next(iter(models)), 'traces': traces,
        'greedy_total_calls': greedy_calls, 'greedy_total_plays': greedy_plays,
        'stochastic_total_plays': stochastic_plays,
        'greedy_noop_collapse_observed': collapse,
        'diagnosis': (
            'In the supplied arena experiments, argmax selected only NOOP while '
            'the stochastic decoder did place cards. This establishes the observed decoding-mode '
            'difference for this checkpoint; it does not prove an optimizer bug.'
            if collapse else 'Available traces do not establish greedy NOOP collapse.'),
        'next_experiment': (
            'Evaluate stochastic policies on frozen checkpoints, then test a single '
            'entropy-coefficient ablation; preserve original full checkpoints.'
        ),
        'limitations': [
            'These are small offline samples, not real-game win rates.',
            'Existing trace files do not expose action masks/logits or distinguish forced from voluntary NOOP.',
            'Sampling makes evaluation noisy: compare many seeds and both seats.',
            'An entropy ablation is a hypothesis, not a proven repair.',
        ],
    }


def write_policy_health(report_dir: Path, output: Path) -> dict:
    summary = diagnose_policy_from_traces(report_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary
