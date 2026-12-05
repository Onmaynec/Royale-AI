"""Isolated diagnostic for a slow/hung RoyaleLearn bot load.

Does not run matches, train, edit checkpoints or mutate run metadata.
Runs in a disposable process with a hard deadline, and records stack dumps
from faulthandler (including during native extension calls when possible).
"""
from __future__ import annotations

import argparse
import faulthandler
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not installed'


def _child(model: Path, factory_config: Path, stack_log: Path, stack_after: int) -> int:
    stack_log.parent.mkdir(parents=True, exist_ok=True)
    with stack_log.open('w', encoding='utf-8', buffering=1) as target:
        faulthandler.enable(file=target, all_threads=True)
        faulthandler.dump_traceback_later(stack_after, repeat=True, file=target)
        try:
            from .arena import resolve_policy, policy_for_arena
            print('[probe] 1/4 Checking checkpoint and SHA-256...', flush=True)
            cp = resolve_policy(model)
            if not factory_config.is_file():
                raise FileNotFoundError(f'Missing factory snapshot: {factory_config}')
            print('[probe] 2/4 Exporting inference-only copy...', flush=True)
            with tempfile.TemporaryDirectory(prefix='royale-ai-load-probe-') as tmp:
                path = policy_for_arena(cp, factory_config.parent, Path(tmp), 'candidate')
                print('[probe] 3/4 Loading RoyaleLearn library...', flush=True)
                from royalelearn import Learner
                print('[probe] 4/4 Learner.load_policy started (watchdog enabled).', flush=True)
                start = time.monotonic()
                bot = Learner.load_policy(str(path), greedy=True)
                print(f'[probe] Policy load FINISHED in {time.monotonic()-start:.2f}s; '
                      f'callable={callable(bot)}, type={type(bot).__name__}', flush=True)
                if not callable(bot):
                    raise TypeError(f'Loaded bot is not callable: {type(bot).__name__}')
            return 0
        except BaseException as exc:
            print(f'[probe] ERROR: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc(file=target)
            return 1
        finally:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.disable()


def run_probe(model: Path, factory_config: Path, *, seconds: int, stack_after: int,
              output: Path) -> dict:
    """Run child; hard stop after deadline and leave the source model untouched."""
    model = model.resolve()
    factory_config = factory_config.resolve()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stack_log = output.with_name('model_load_stack.txt')
    console_log = output.with_name('model_load_console.txt')
    info = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': str(model), 'factory_config': str(factory_config),
        'python': sys.version, 'platform': platform.platform(),
        'package_versions': {x: _version(x) for x in ('royalelearn', 'royalegym', 'royalesim', 'torch')},
        'timeout_seconds': seconds, 'stack_after_seconds': stack_after,
        'stack_file': str(stack_log), 'console_file': str(console_log),
    }
    command = [sys.executable, '-u', '-m', 'royale_ai.training.load_probe',
               '--child', '--model', str(model), '--factory-config', str(factory_config),
               '--stack-file', str(stack_log), '--stack-after', str(stack_after)]
    print('[probe] Starting isolated model load. No training or game execution.', flush=True)
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace', bufsize=1)
    started = time.monotonic()
    with console_log.open('w', encoding='utf-8', buffering=1) as saved:
        def forward():
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end='', flush=True)
                saved.write(line)
        thread = threading.Thread(target=forward, daemon=True)
        thread.start()
        next_notice = 15.0
        timed_out = False
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed >= seconds:
                    timed_out = True
                    print(f'[probe] TIMEOUT at {elapsed:.1f}s. Stopping diagnostic child.', flush=True)
                    proc.kill()
                    break
                if elapsed >= next_notice:
                    print(f'[probe] Still loading after {elapsed:.0f}s; stack in {stack_log}', flush=True)
                    next_notice += 15.0
                time.sleep(.25)
            proc.wait(timeout=5)
        except KeyboardInterrupt:
            proc.kill()
            proc.wait(timeout=5)
            timed_out = False
            info['interrupted'] = True
        finally:
            thread.join(timeout=5)
    info['exit_code'] = proc.returncode
    info['elapsed_seconds'] = round(time.monotonic() - started, 3)
    info['timed_out'] = timed_out
    info['status'] = ('interrupted' if info.get('interrupted') else
                      'timeout' if timed_out else 'ok' if proc.returncode == 0 else 'error')
    output.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[probe] Result: {info["status"]}. Files: {output}, {console_log}, {stack_log}', flush=True)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description='Debug a slow policy load without training.')
    parser.add_argument('--model', type=Path,
                        default=Path('archive_models/universal_v020/000000067032'))
    parser.add_argument('--factory-config', type=Path,
                        default=Path('runs/universal_v020/environment_factory_config.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/model_load_diagnostic.json'))
    parser.add_argument('--stack-file', type=Path, default=Path('reports/model_load_stack.txt'))
    parser.add_argument('--seconds', type=int, default=90)
    parser.add_argument('--stack-after', type=int, default=15)
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    if not 5 <= args.stack_after < args.seconds:
        parser.error('Need 5 <= --stack-after < --seconds')
    if args.child:
        return _child(args.model, args.factory_config, args.stack_file, args.stack_after)
    report = run_probe(args.model, args.factory_config, seconds=args.seconds,
                       stack_after=args.stack_after, output=args.output)
    return 0 if report['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
