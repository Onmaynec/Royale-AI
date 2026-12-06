"""One-factor fresh-run experiment plan, with no silent tuning or resume."""
from __future__ import annotations

import math
from dataclasses import replace, asdict
from typing import Any
from pathlib import Path

from .artifacts import atomic_json, sha_file, versions
from .diagnostics import RunError
from .run import plan_training, run_lock, train
from .intelligence import diagnose

# Deliberately only one variable at a time; no changing masks or rewards.
FACTORS = ('ppo_ent_coef', 'n_envs', 'ppo_epochs', 'steps_per_update', 'policy_lr')


def ablation(config: Path, root: Path, factor: str, value: float, seeds: list[int], *,
             execute: bool = False, evaluation_suite: Path | None = None):
    cfg = plan_training(config)
    if factor not in FACTORS:
        raise ValueError('Unsupported ablation factor')
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('At least two independent unique uint32 seeds are required')
    if not math.isfinite(value):
        raise ValueError('Non-finite ablation value')
    if factor in ('n_envs', 'ppo_epochs', 'steps_per_update'):
        if value != int(value):
            raise ValueError('Integer factor required')
        value = int(value)
    if value == getattr(cfg, factor):
        raise ValueError('Control and variant must differ')
    change: dict[str, Any] = {factor: value}
    variant = replace(cfg, **change)  # validate all config invariants before writing
    root = Path(root).resolve()
    records = []
    for i, seed in enumerate(seeds):
        cases = (('control', cfg), ('variant', variant))
        for label, base in (cases if i % 2 == 0 else cases[::-1]):
            planned = replace(base, seed=seed, save_dir=str(root / f'{seed}-{label}'),
                              curated_decks=str(Path(cfg.curated_decks).resolve()))
            records.append((label, planned))
    summary = {'schema': 1, 'factor': factor, 'control': getattr(cfg, factor),
               'variant': value, 'seeds': seeds, 'config_sha256': sha_file(config),
               'decks_sha256': sha_file(Path(cfg.curated_decks)), 'versions': versions(),
               'trials': [{'label': label, 'configuration': {**asdict(c), 'save_dir': Path(c.save_dir).name,
                           'curated_decks': 'decks.json'}} for label, c in records],
               'limitation': 'Fresh runs only; trial order alternates to reduce warm-up bias. Telemetry is descriptive; independent league evaluation is required.'}
    if evaluation_suite is not None:
        from .research import load_suite
        import json
        evaluation_suite = Path(evaluation_suite).resolve()
        eval_seeds, _, _, eval_decks_hash = load_suite(evaluation_suite, Path(cfg.curated_decks), cfg.seed)
        if set(eval_seeds) & set(seeds):
            raise ValueError('Training and evaluation seed sets overlap')
        suite_data = json.loads(evaluation_suite.read_text(encoding='utf-8'))
        heldout_path = evaluation_suite.parent / suite_data['heldout_decks']
        summary['evaluation'] = {'suite_sha256': sha_file(evaluation_suite),
                                 'decks_sha256': eval_decks_hash, 'seeds': eval_seeds,
                                 'mode': 'stochastic'}
    if not execute:
        return summary
    import shutil
    with run_lock(root):
        if root.exists():
            raise RunError('Ablation root exists; use a new experiment')
        root.mkdir()
        shutil.copyfile(cfg.curated_decks, root / 'decks.json')
        if sha_file(root / 'decks.json') != summary['decks_sha256']:
            raise RunError('Deck input changed while copying')
        frozen_suite = None
        if evaluation_suite is not None:
            evaluation_dir = root / 'evaluation'
            evaluation_dir.mkdir()
            frozen_suite = evaluation_dir / evaluation_suite.name
            shutil.copyfile(evaluation_suite, frozen_suite)
            shutil.copyfile(heldout_path, evaluation_dir / heldout_path.name)
            if (sha_file(frozen_suite) != summary['evaluation']['suite_sha256'] or
                    sha_file(evaluation_dir / heldout_path.name) != summary['evaluation']['decks_sha256']):
                raise RunError('Evaluation suite changed while freezing')
        atomic_json(root / 'plan.json', summary)
        results = []
        import time
        for label, trial in records:
            trial = replace(trial, curated_decks=str(root / 'decks.json'))
            start = time.perf_counter()
            train(trial)
            diag = diagnose(Path(trial.save_dir))
            diag.pop('run', None)
            results.append({'label': label, 'seed': trial.seed, 'run': Path(trial.save_dir).name,
                            'elapsed_seconds': time.perf_counter() - start, 'diagnostics': diag})
            # Persist training result even if independent evaluation is interrupted.
            result_file = root / f'{trial.seed}-{label}.json'
            atomic_json(result_file, results[-1])
            if frozen_suite is not None:
                from .research import evaluate_league
                run = Path(trial.save_dir)
                evaluation_file = root / f'{trial.seed}-{label}.league.json'
                league = evaluate_league(run, run / 'environment_factory_config.json',
                                         frozen_suite, evaluation_file, modes=('stochastic',))
                results[-1]['league'] = {'file': evaluation_file.name,
                                         'sha256': sha_file(evaluation_file),
                                         'results': [{'opponent': x['opponent'],
                                                      'score': x['evaluation']['a_score'],
                                                      'ci95': x['evaluation']['a_score_ci95_bootstrap_pairs']}
                                                     for x in league['results']]}
                atomic_json(result_file, results[-1])
        summary['results'] = results
        atomic_json(root / 'results.json', summary)
    return summary
