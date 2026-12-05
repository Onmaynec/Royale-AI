"""Evidence-based PPO and rollout triage, independent of RoyaleLearn runtime."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .diagnostics import RunError, _rows


METRICS = (
    'ppo/kl', 'ppo/clip_fraction', 'ppo/entropy_normalised',
    'ppo/grad_norm_actor', 'ppo/update_magnitude_actor',
    'ppo/advantage_std_choice_pre_norm', 'ppo/actor_rows',
    'ppo/n_optimizer_steps', 'policy/forced_noop_frac', 'policy/rollout_choice_frac',
    'policy/legal_actions_mean', 'policy/cards_per_match',
    'throughput/rollout_capacity_ratio', 'throughput/discarded_rows_frac',
)


def diagnose(run: Path, *, window: int = 10) -> dict:
    if window < 1:
        raise ValueError('window must be >=1')
    path = Path(run).resolve()
    data = _rows(path / 'metrics.jsonl')
    if not data:
        raise RunError('No PPO metrics available for diagnosis')
    recent = data[-window:]
    stats = {}
    for k in METRICS:
        values = [float(r[k]) for r in recent
                  if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        stats[k] = {'last': values[-1], 'mean_recent': statistics.mean(values),
                    'samples': len(values)} if values else None
    def last(k):
        item = stats[k]
        return item['last'] if item else None
    findings = []
    if last('ppo/kl') is not None and last('ppo/kl') < 1e-5:
        findings.append({'code': 'tiny_kl', 'severity': 'warning',
                         'evidence': 'Last PPO KL below 1e-5',
                         'action': 'Check actor gradients, update magnitude, actor-choice rows and epoch KL. '
                                   'A small KL alone does not prove the optimizer is broken.'})
    if last('policy/forced_noop_frac') is not None and last('policy/forced_noop_frac') > .85:
        findings.append({'code': 'mask_dominates', 'severity': 'information',
                         'evidence': 'Most decisions have only the forced waiting action',
                         'action': 'Separate forced waiting from voluntary waiting; verify 500 ms timing '
                                   'and legal action masks with test scenarios, not by disabling the masks.'})
    if last('ppo/entropy_normalised') is not None and last('ppo/entropy_normalised') > .99:
        findings.append({'code': 'high_entropy', 'severity': 'warning',
                         'evidence': 'Choice entropy remains near maximum',
                         'action': 'Evaluate greedy and stochastic policies separately. '
                                   'Run a one-variable PPO ablation, not arbitrary reward hacks.'})
    if last('throughput/rollout_capacity_ratio') is not None and last('throughput/rollout_capacity_ratio') < 1.5:
        findings.append({'code': 'rollout_capacity', 'severity': 'warning',
                         'evidence': 'Rollout generation is slower than preferred update capacity',
                         'action': 'Profile collection and worker counts before increasing environments.'})
    if last('throughput/discarded_rows_frac') is not None and last('throughput/discarded_rows_frac') > .05:
        findings.append({'code': 'discarded_rows', 'severity': 'warning',
                         'evidence': 'Experience collection discards a nontrivial fraction of rows',
                         'action': 'Inspect buffer/learner batch accounting and PPO forced-rows semantics.'})
    environment = path / 'config.json'
    ladder = None
    if environment.is_file():
        c = json.loads(environment.read_text(encoding='utf-8-sig'))
        env_steps = int(data[-1].get('run/cumulative_env_steps', 0))
        lead = c.get('ladder', {})
        candidate_every = int(lead.get('candidate_every_env_steps', 0))
        ladder = {
            'env_steps': env_steps, 'candidate_every_env_steps': candidate_every,
            'next_candidate_in_env_steps': max(0, candidate_every - env_steps) if candidate_every else None,
            'note': 'No historical league opponents are expected before the first candidate gate'
                    if candidate_every and env_steps < candidate_every else
                    'Inspect ladder pool and snapshots; schedule alone does not prove opponents exist',
        }
    return {'run': str(path), 'window': len(recent), 'total_updates': len(data),
            'statistics': stats, 'findings': findings, 'ladder': ladder,
            'recommendation': 'Archive checkpoints and run paired evaluations before any experimental PPO changes. '
                              'No upstream optimizer defect has been proven by these metrics.'}


def save_diagnosis(report: dict, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
