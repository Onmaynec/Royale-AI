"""Refuse ambiguous training restarts or incompatible resumes before writing files."""
from __future__ import annotations

import json
from pathlib import Path

from .config import TrainingConfig
from .decks import load_decks
from .diagnostics import RunError, latest_checkpoint, validate_checkpoint, _rows

# Changing these settings can alter the observations, policy or opponent league.
# RoyaleLearn has stronger identity validation at actual checkpoint load.
IDENTITY_FIELDS = (
    'random_deck_fraction', 'n_envs', 'opponent', 'trunk_channels',
    'trunk_blocks', 'decision_ms', 'seed',
)


def _prior_configuration(save: Path) -> dict | None:
    experiment = save / 'experiment.json'
    snapshot = save / 'environment_factory_config.json'
    for source in (experiment, snapshot):
        if source.is_file():
            data = json.loads(source.read_text(encoding='utf-8-sig'))
            config = data.get('configuration') if source.name == 'experiment.json' else data
            if isinstance(config, dict):
                return config
    return None


def preflight(cfg: TrainingConfig, resume: bool, verify_hashes: bool = True) -> dict:
    save = Path(cfg.save_dir).resolve()
    existing = save.is_dir() and any(save.iterdir())
    last = latest_checkpoint(save) if existing else None
    if not resume:
        if existing:
            raise RunError(
                f'Run folder already contains data: {save}. To continue explicitly, '
                'use --resume --steps TOTAL (for example 100000). '
                'For a new experiment, choose another save_dir. No files were changed.'
            )
        return {'mode': 'new', 'checkpoint': None}
    if last is None:
        raise RunError(f'No full checkpoint found for --resume in {save}. No files were changed.')
    path, manifest = last
    old = _prior_configuration(save)
    if old:
        changed = {name: (old.get(name), getattr(cfg, name)) for name in IDENTITY_FIELDS
                   if name in old and old.get(name) != getattr(cfg, name)}
        if changed:
            raise RunError(f'Unsafe resume: environment/model settings changed: {changed}')
    if verify_hashes:
        corrupt = validate_checkpoint(path, manifest)
        if corrupt:
            raise RunError('Checkpoint integrity failed: ' + '; '.join(corrupt))
    previous_total = int(manifest['cumulative_timesteps'])
    if cfg.timestep_limit <= previous_total:
        raise RunError(
            f'Checkpoint already has {previous_total} timesteps. '
            f'--steps is the new CUMULATIVE target, not additional steps. '
            f'Choose --steps higher than {previous_total}, e.g. --steps 100000.'
        )
    previous_rows = [r for r in _rows(save / 'metrics.jsonl')
                     if r.get('run/iteration') == manifest.get('iteration')]
    if previous_rows and not any(r.get('run/state_digest') == manifest.get('state_digest')
                                 for r in previous_rows):
        raise RunError('Checkpoint state digest differs from the matching metrics iteration. Refusing resume.')
    # Prevent the custom deck curriculum from silently changing under the old policy.
    old_env = save / 'environment.json'
    if old_env.is_file():
        env = json.loads(old_env.read_text(encoding='utf-8-sig'))
        params = env.get('state_mutator', {}).get('params', {})
        expected = params.get('decks')
        if expected is not None:
            decks = [dict(id=x.id, cards=list(x.cards), weight=x.weight) for x in load_decks(cfg.curated_decks)]
            if decks != expected:
                raise RunError('Curated deck definitions have changed since the original run. Use a new save_dir.')
        fraction = params.get('random_fraction')
        if fraction is not None and fraction != cfg.random_deck_fraction:
            raise RunError('Random deck fraction has changed. Use a new save_dir.')
    return {
        'mode': 'resume',
        'checkpoint': str(path),
        'previous_timesteps': previous_total,
        'target_timesteps': cfg.timestep_limit,
        'previous_env_steps': manifest['cumulative_env_steps'],
        'iteration': manifest['iteration'],
        'state_digest': manifest['state_digest'],
        'hashes_verified': verify_hashes,
        'effective_seed': (manifest.get('identity') or {}).get('master_seed', cfg.seed),
    }
