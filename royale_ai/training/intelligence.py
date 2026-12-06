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
    'ppo/samples_unused_frac', 'ppo/logit_std', 'ppo/noop_entropy',
    'policy/rollout_hold_rate', 'policy/rollout_hold_lift', 'policy/rollout_hold_gap',
    'throughput/overall_steps_per_second', 'throughput/collected_steps_per_second',
    'throughput/parent_wait_frac', 'throughput/worker_busy_frac', 'throughput/inference_ms_per_round',
    'time/collection', 'time/update', 'time/inference', 'time/env', 'time/ipc', 'time/checkpoint',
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
    epochs = sorted({k for r in recent for k in r if k.startswith('ppo/kl_epoch')
                     and k.removeprefix('ppo/kl_epoch').isdigit()},
                    key=lambda k: int(k.removeprefix('ppo/kl_epoch')))
    env_config = path / 'config.json'
    c = json.loads(env_config.read_text(encoding='utf-8-sig')) if env_config.is_file() else {}
    for k in (*METRICS, *epochs):
        values = [float(r[k]) for r in recent
                  if type(r.get(k)) in (int, float) and math.isfinite(r[k])]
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
                                   'Epoch-zero KL before optimizer steps can be near zero even with nonzero weight updates.'})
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
    # Frozen opponent rows are normally excluded by PPO (not dropped learner
    # experience). Use the recorded ladder mix rather than a universal warning.
    lead = c.get('ladder', {})
    mix = lead.get('mix')
    expected = None
    if isinstance(mix, list) and len(mix) == 3 and all(type(x) in (float, int) and 0 <= x <= 1 for x in mix) and abs(sum(mix)-1) < 1e-6:
        expected = (1 - mix[0]) / 2
    discard = last('throughput/discarded_rows_frac')
    unused = last('ppo/samples_unused_frac')
    accounting = {'discarded_rows_observed': discard, 'expected_frozen_share_nominal': expected,
                  'unused_optimization_samples': unused,
                  'note': 'Frozen opponent seats are excluded by design; finite battle-slot rounding can alter the nominal share. Unused learner samples are a separate metric.'}
    if discard is not None and discard > .05:
        if expected is not None and abs(discard - expected) <= .05:
            findings.append({'code': 'frozen_opponent_rows', 'severity': 'information',
                             'evidence': 'Discarded-row fraction is consistent with nominal frozen seats',
                             'action': 'Do not interpret these rows as lost learner experience.'})
        else:
            findings.append({'code': 'discarded_rows', 'severity': 'warning' if expected is not None else 'information',
                             'evidence': 'Discarded-row fraction differs from nominal mixture or mixture is unknown',
                             'action': 'Check actual battle-slot counts and PPO unused learner samples before drawing a conclusion.'})
    if unused is not None and unused > .05:
        findings.append({'code': 'unused_learner_samples', 'severity': 'warning',
                         'evidence': 'Optimizer did not use all expected learner samples',
                         'action': 'Examine learner batch and epoch accounting separately from frozen opponents.'})
    ladder = None
    if env_config.is_file():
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
            'statistics': stats, 'findings': findings, 'ladder': ladder, 'row_accounting': accounting,
            'recommendation': 'Archive checkpoints and run paired evaluations before any experimental PPO changes. '
                              'No upstream optimizer defect has been proven by these metrics.'}


def save_diagnosis(report: dict, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
