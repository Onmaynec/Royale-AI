"""Copy full, verified checkpoints outside the rolling trainer directory.

Archiving is immutable: never removes the source, never overwrites an existing
archive, and verifies every file against its original manifest.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .diagnostics import RunError, validate_checkpoint


def preserve_checkpoints(run: Path, destination_root: Path, *, all_checkpoints: bool = True) -> dict:
    run, destination_root = Path(run).resolve(), Path(destination_root).resolve()
    index = run / 'checkpoints' / 'index.json'
    if not index.is_file():
        raise RunError(f'No indexed checkpoints at {run}')
    data = json.loads(index.read_text(encoding='utf-8'))
    entries = data.get('entries', [])
    if not entries:
        raise RunError('No checkpoints to archive')
    if not all_checkpoints:
        entries = [max(entries, key=lambda e: int(e['cumulative_env_steps']))]
    # Avoid recursively copying into the run directory. Archive outside runs/.
    if destination_root == run or destination_root.is_relative_to(run):
        raise RunError('Archive must be outside the training run directory')
    # Verify every source and every already present destination before writing.
    inventory = []
    for entry in entries:
        name = str(entry['name'])
        if not name.isdigit():
            raise RunError('Unsafe checkpoint name')
        source, target = run / 'checkpoints' / name, destination_root / name
        if not (source / 'manifest.json').is_file():
            raise RunError(f'Missing manifest: {source}')
        manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        if issues := validate_checkpoint(source, manifest):
            raise RunError(f'Bad source checkpoint {name}: {issues}')
        if target.exists():
            if not (target / 'manifest.json').is_file():
                raise RunError(f'Archive exists but is incomplete: {target}')
            existing_manifest = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
            if existing_manifest != manifest or validate_checkpoint(target, existing_manifest):
                raise RunError(f'Archived checkpoint differs or is corrupt: {target}; refusing overwrite')
        inventory.append((source, target, manifest))
    copied = []
    for source, target, manifest in inventory:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # A temporary sibling guards against interrupted copies.
            temp = target.parent / ('.' + target.name + '.copying')
            if temp.exists():
                raise RunError(f'Interrupted archive detected: {temp}; remove manually after inspection')
            try:
                shutil.copytree(source, temp)
                if validate_checkpoint(temp, manifest):
                    raise RunError(f'Post-copy hashes do not match: {temp}')
                temp.rename(target)
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        copied.append({'checkpoint': source.name, 'archive': str(target),
                       'cumulative_timesteps': manifest.get('cumulative_timesteps')})
    return {'source_run': str(run), 'preserved': copied, 'source_untouched': True}
