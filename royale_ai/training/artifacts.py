"""Portable snapshots and immutable, verifiable experiment bundles."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath

from royale_ai import __version__
from .config import TrainingConfig
from .diagnostics import RunError, validate_checkpoint, latest_checkpoint

SNAPSHOT = 'environment_factory_config.json'
DECKS = 'research/decks.json'
BUNDLE = 'bundle.json'


def sha_file(path: Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path: Path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_snapshot(path: Path) -> TrainingConfig:
    path = Path(path).resolve()
    cfg = TrainingConfig.load(path)
    return replace(cfg, save_dir=str((path.parent / cfg.save_dir).resolve()),
                   curated_decks=str((path.parent / cfg.curated_decks).resolve()))


def portable_config(cfg: TrainingConfig) -> dict:
    return {**asdict(cfg), 'save_dir': '.', 'curated_decks': DECKS}


def pin_decks(cfg: TrainingConfig, save: Path):
    """Snapshot exact deck bytes; refuse drift rather than overwrite."""
    source = Path(cfg.curated_decks).resolve()
    target = save / DECKS
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha_file(target) != sha_file(source):
            raise RunError('Deck snapshot bytes changed; use a new experiment')
    else:
        with target.open('xb') as f:
            f.write(source.read_bytes())
    return target


def versions():
    result: dict[str, str | None] = {'royale-ai': __version__}
    for p in ('royalegym', 'royalesim', 'royalelearn', 'torch', 'numpy'):
        try:
            result[p] = version(p)
        except PackageNotFoundError:
            result[p] = None
    return result


def start_history(save: Path, cfg: TrainingConfig, preflight: dict) -> Path:
    folder = save / 'research' / 'history'
    folder.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    file = folder / (uid + '.started.json')
    atomic_json(file, {'schema': 1, 'invocation': uid, 'started_utc': datetime.now(timezone.utc).isoformat(),
                       'configuration': portable_config(cfg),
                       'configuration_sha256': hashlib.sha256(json.dumps(portable_config(cfg), sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                       'decks_sha256': sha_file(save / DECKS),
                       'versions': versions(), 'resume': preflight['mode'] == 'resume',
                       'previous_timesteps': preflight.get('previous_timesteps'),
                       'effective_seed': preflight.get('effective_seed', cfg.seed),
                       'previous_state_digest': preflight.get('state_digest')})
    return file


def finish_history(started: Path, state: str, save: Path):
    latest = latest_checkpoint(save)
    detail = {'schema': 1, 'invocation': started.name.split('.')[0],
              'ended_utc': datetime.now(timezone.utc).isoformat(), 'status': state,
              'checkpoint_timesteps': latest[1]['cumulative_timesteps'] if latest else None,
              'state_digest': latest[1]['state_digest'] if latest else None}
    atomic_json(started.with_name(started.name.replace('.started.', '.finished.')), detail)


def _path(root: Path, name: str):
    p = PurePosixPath(name)
    if not name or '\\' in name or ':' in name or p.is_absolute() or '..' in p.parts or p.as_posix() != name:
        raise RunError(f'Unsafe archive name: {name}')
    target = root.joinpath(*p.parts)
    if any((root.joinpath(*p.parts[:n])).is_symlink() for n in range(1, len(p.parts)+1)):
        raise RunError(f'Symlink in archive: {name}')
    if not target.resolve().is_relative_to(root.resolve()):
        raise RunError(f'Unsafe archive name: {name}')
    return target


def _inventory(root: Path):
    result = {}
    for item in sorted(root.rglob('*')):
        name = item.relative_to(root).as_posix()
        if item.is_symlink():
            raise RunError(f'Symlink in bundle: {name}')
        if item.is_dir():
            continue
        if not item.is_file():
            raise RunError(f'Unexpected file type: {name}')
        if name != BUNDLE:
            result[name] = sha_file(_path(root, name))
    return result


def _verify_run(root: Path):
    for name in ('config.json', 'policy.json', 'environment.json', 'identity.json', SNAPSHOT, 'experiment.json'):
        if not _path(root, name).is_file():
            raise RunError(f'Missing run metadata: {name}')
    latest = latest_checkpoint(root)
    if not latest:
        raise RunError('No indexed checkpoint')
    entries = json.loads((root / 'checkpoints/index.json').read_text(encoding='utf-8'))['entries']
    names = set()
    for entry in entries:
        name = entry['name']
        if not isinstance(name, str) or not name.isascii() or not name.isdigit() or name in names:
            raise RunError('Invalid checkpoint index')
        names.add(name)
        cp = _path(root, f'checkpoints/{name}')
        manifest = json.loads(_path(cp, 'manifest.json').read_text(encoding='utf-8'))
        if (entry['iteration'] != manifest['iteration'] or
                entry['cumulative_env_steps'] != manifest['cumulative_env_steps']):
            raise RunError(f'Index mismatch: {name}')
        if issues := validate_checkpoint(cp, manifest):
            raise RunError(f'Corrupt checkpoint {name}: {issues}')
    return latest


def build_bundle(run: Path, dest: Path):
    """Copy the stopped run in full, preserve original checkpoint bytes, normalize own paths."""
    from .run import run_lock
    run, dest = Path(run).resolve(), Path(dest).resolve()
    if dest == run or dest.is_relative_to(run) or run.is_relative_to(dest):
        raise RunError('Bundle must be separate from source run')
    with run_lock(run), run_lock(dest):
        if dest.exists():
            raise RunError('Bundle already exists; choose a fresh path')
        if (run / BUNDLE).exists():
            raise RunError('Restore a bundle into a working directory before archiving it again')
        original = _inventory(run)
        latest = _verify_run(run)
        cfg = load_snapshot(run / SNAPSHOT)
        # Reconstruct the deck list from the engine's recorded environment if
        # older absolute paths no longer exist. Refuse an inconsistent source.
        env = json.loads((run / 'environment.json').read_text(encoding='utf-8'))
        recorded = env.get('state_mutator', {}).get('params', {}).get('decks')
        if not recorded:
            raise RunError('Missing recorded deck curriculum')
        from .decks import load_decks
        if Path(cfg.curated_decks).is_file():
            current = [dict(id=d.id, cards=list(d.cards), weight=d.weight) for d in load_decks(cfg.curated_decks)]
            if current != recorded:
                raise RunError('Source decks differ from recorded curriculum')
        with tempfile.TemporaryDirectory(prefix='.bundle-', dir=dest.parent) as temp:
            stage = Path(temp) / 'run'
            shutil.copytree(run, stage)
            if original != _inventory(stage) or original != _inventory(run):
                raise RunError('Source changed during archive')
            if not (stage / DECKS).exists():
                atomic_json(stage / DECKS, recorded)
            atomic_json(stage / SNAPSHOT, portable_config(cfg))
            exp = json.loads((stage / 'experiment.json').read_text(encoding='utf-8'))
            if isinstance(exp.get('configuration'), dict):
                exp['configuration'].update(save_dir='.', curated_decks=DECKS)
                atomic_json(stage / 'experiment.json', exp)
            # Do not edit upstream checkpoint manifests or identity metadata:
            # internal config hashes would become invalid. Those upstream
            # records may contain historical paths and are not for publication.
            manifest = {'schema': 1, 'kind': 'royale-ai-run', 'files': _inventory(stage),
                        'latest_state_digest': latest[1]['state_digest'],
                        'latest_timesteps': latest[1]['cumulative_timesteps'],
                        'created_utc': datetime.now(timezone.utc).isoformat(),
                        'archiver_versions': versions()}
            atomic_json(stage / BUNDLE, manifest)
            verify_bundle(stage)
            stage.rename(dest)
        return manifest


def verify_bundle(root: Path):
    root = Path(root).resolve()
    raw = json.loads(_path(root, BUNDLE).read_text(encoding='utf-8'))
    if raw.get('schema') != 1 or raw.get('kind') != 'royale-ai-run' or raw.get('files') != _inventory(root):
        raise RunError('Unsupported bundle or inventory mismatch')
    latest = _verify_run(root)
    if (raw.get('latest_state_digest'), raw.get('latest_timesteps')) != (
            latest[1]['state_digest'], latest[1]['cumulative_timesteps']):
        raise RunError('Bundle checkpoint identity mismatch')
    cfg = load_snapshot(root / SNAPSHOT)
    if Path(cfg.save_dir) != root or Path(cfg.curated_decks) != root / DECKS:
        raise RunError('Bundle snapshot is not portable')
    from .decks import load_decks
    actual = [dict(id=d.id, cards=list(d.cards), weight=d.weight) for d in load_decks(cfg.curated_decks)]
    environment = json.loads((root / 'environment.json').read_text(encoding='utf-8'))
    if actual != environment.get('state_mutator', {}).get('params', {}).get('decks'):
        raise RunError('Bundle deck curriculum mismatch')
    return raw


def restore_bundle(bundle: Path, dest: Path):
    from .run import run_lock
    bundle, dest = Path(bundle).resolve(), Path(dest).resolve()
    if dest == bundle or dest.is_relative_to(bundle) or bundle.is_relative_to(dest):
        raise RunError('Restore target must be separate')
    with run_lock(bundle), run_lock(dest):
        manifest = verify_bundle(bundle)
        if dest.exists():
            raise RunError('Restore destination already exists')
        with tempfile.TemporaryDirectory(prefix='.restore-', dir=dest.parent) as temp:
            stage = Path(temp) / 'run'
            shutil.copytree(bundle, stage)
            if verify_bundle(stage) != manifest:
                raise RunError('Bundle changed while restoring')
            (stage / BUNDLE).unlink()
            stage.rename(dest)
    return {'state_digest': manifest['latest_state_digest'], 'timesteps': manifest['latest_timesteps']}
