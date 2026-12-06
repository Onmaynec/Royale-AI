"""Paired, seeded checkpoint evaluation in *offline* RoyaleGym.

No account/BlueStacks automation; the external engine is required to execute.
Each seed is played twice with seats reversed. A bootstrap resamples whole
seed pairs, not individual games. Winning in the simulator != real-game skill.
"""
from __future__ import annotations

import json
import uuid
import numbers
import random
import shutil
import statistics
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Callable, Any
from datetime import datetime, timezone
from pathlib import Path

from .diagnostics import RunError, latest_checkpoint, validate_checkpoint

SCRIPTED_OPPONENTS = frozenset({'random', 'noop', 'defend', 'push', 'patient', 'first-affordable'})


def _count_legal_actions(args, kwargs):
    """Best-effort read-only action-mask count from one RoyaleGym observation.

    Never changes a move or guesses the mask if an unexpected observation
    structure is received. A mask has one entry per flat discrete action.
    """
    obs = args[0] if args else kwargs.get('obs')
    mask = None
    if isinstance(obs, dict):
        mask = obs.get('action_mask')
        if mask is None:
            mask = obs.get('mask')
    elif obs is not None:
        mask = getattr(obs, 'action_mask', None)
        if mask is None:
            mask = getattr(obs, 'mask', None)
    if mask is None:
        return None
    try:
        if getattr(mask, 'ndim', 1) != 1 or len(mask) < 1:
            return None
        if hasattr(mask, 'sum'):
            result = mask.sum()
            count = int(result.item() if hasattr(result, 'item') else result)
        else:
            count = sum(bool(bit) for bit in mask)
        return count if 1 <= count <= len(mask) else None
    except (ValueError, TypeError, AttributeError, RuntimeError):
        return None


class ActionTracePolicy:
    """Transparent callable adapter for RoyaleGym's per-seat bot interface.

    Counts observed action IDs without changing actions, observation, or policy
    probabilities. Index zero is NOOP in RoyaleGym's TileActionParser.
    The adapter intentionally does NOT wrap built-in named scripted opponents.
    """

    def __init__(self, policy):
        if not callable(policy):
            raise TypeError('ActionTracePolicy needs a callable model')
        self.policy = policy
        self.total = 0
        self.noop = 0
        self.play = 0
        self.unclassified = 0
        self.action_counts = {}
        self.unclassified_types = {}
        self.mask_samples = 0
        self.mask_legal_total = 0
        self.forced_noop = 0
        self.voluntary_noop = 0
        self.play_when_legal = 0

    def __call__(self, *args, **kwargs):
        legal_count = _count_legal_actions(args, kwargs)
        action = self.policy(*args, **kwargs)
        self.total += 1
        value = None
        if isinstance(action, numbers.Integral):
            value = int(action)
        elif hasattr(action, 'ndim') and getattr(action, 'ndim') == 0 and hasattr(action, 'item'):
            scalar = action.item()
            if isinstance(scalar, numbers.Integral):
                value = int(scalar)
        if legal_count is not None:
            self.mask_samples += 1
            self.mask_legal_total += legal_count
            if value == 0 and legal_count == 1:
                self.forced_noop += 1
            elif value == 0 and legal_count > 1:
                self.voluntary_noop += 1
            elif value is not None and value != 0 and legal_count > 1:
                self.play_when_legal += 1
        if value is None:
            self.unclassified += 1
            t = type(action).__name__
            self.unclassified_types[t] = self.unclassified_types.get(t, 0) + 1
        else:
            if value == 0:
                self.noop += 1
            else:
                self.play += 1
            self.action_counts[value] = self.action_counts.get(value, 0) + 1
        return action

    def snapshot(self) -> dict:
        return {
            'calls': self.total, 'noop': self.noop, 'non_noop': self.play,
            'unclassified': self.unclassified,
            'noop_ratio_of_classified': round(self.noop / (self.noop + self.play), 6)
                                        if self.noop + self.play else None,
            'top_action_ids': [[key, count] for key, count in
                               sorted(self.action_counts.items(), key=lambda x: (-x[1], x[0]))[:8]],
            'unclassified_types': dict(self.unclassified_types),
            'mask_samples': self.mask_samples,
            'forced_noop_observed': self.forced_noop,
            'voluntary_noop_when_card_legal': self.voluntary_noop,
            'play_when_card_legal': self.play_when_legal,
            'mean_legal_actions_when_observed': round(self.mask_legal_total / self.mask_samples, 3)
                                                if self.mask_samples else None,
        }


def maybe_trace(policy):
    """Do not wrap RoyaleGym scripted-opponent name strings."""
    return ActionTracePolicy(policy) if callable(policy) else policy


def resolve_policy(path: str | Path, *, verify_hashes: bool = True) -> Path:
    """Resolve an indexed run to its latest complete checkpoint, or an archive."""
    folder = Path(path).resolve()
    if not folder.is_dir():
        raise RunError(f'Policy folder does not exist: {folder}')
    if (folder / 'checkpoints' / 'index.json').is_file():
        found = latest_checkpoint(folder)
        if not found:
            raise RunError(f'No complete indexed checkpoint in: {folder}')
        folder, manifest = found
    elif (folder / 'manifest.json').is_file():
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    elif (folder / 'actor.safetensors').is_file() and (folder / 'policy.json').is_file():
        # A save() output without checkpoint does not include optimizer state;
        # valid for inference, but not eligible for full resume.
        return folder
    else:
        raise RunError(f'Expected run, checkpoint or exported policy folder: {folder}')
    if verify_hashes:
        issues = validate_checkpoint(folder, manifest)
        if issues:
            raise RunError('Checkpoint corrupt: ' + '; '.join(issues))
    return folder



def export_checkpoint_policy(checkpoint: Path, run: Path, dest: Path) -> Path:
    """Convert a verified FULL checkpoint into a temporary RoyaleLearn *bot* folder.

    RoyaleLearn 0.5.x resolves a checkpoint's policy.json at cp.parent.parent,
    assuming a layout run/checkpoints/<name>. Our immutable archive is instead
    archive_models/<run>/<name>, so it is not directly loadable. A saved bot
    needs policy.json plus actor.safetensors *beside one another*.

    This export never alters source checkpoints or the run. Optimizer states
    remain in the full original checkpoint, which is still used for resume.
    """
    checkpoint, run, dest = Path(checkpoint).resolve(), Path(run).resolve(), Path(dest)
    weight = checkpoint / 'actor_critic' / 'actor.safetensors'
    record = run / 'policy.json'
    environment = run / 'environment.json'
    if not weight.is_file():
        raise RunError(f'Missing actor weights in checkpoint: {weight}')
    if not record.is_file() or not environment.is_file():
        raise RunError(f'Training run must contain policy.json and environment.json: {run}')
    manifest_file = checkpoint / 'manifest.json'
    if not manifest_file.is_file():
        raise RunError(f'Checkpoint has no manifest: {checkpoint}')
    manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
    if problems := validate_checkpoint(checkpoint, manifest):
        raise RunError('Checkpoint integrity failed: ' + '; '.join(problems))

    # Do not load old actor weights using another run's observation/action space.
    identity_file = run / 'identity.json'
    saved_identity = manifest.get('identity') or {}
    if identity_file.is_file() and saved_identity:
        active_identity = json.loads(identity_file.read_text(encoding='utf-8'))
        keys = ('arch_digest', 'env_spec_digest', 'obs_digest', 'action_digest', 'codec_table_digest')
        wrong = [k for k in keys if k in saved_identity and k in active_identity
                 and saved_identity[k] != active_identity[k]]
        if wrong:
            raise RunError('Checkpoint is incompatible with this run metadata: ' + ', '.join(wrong))

    try:
        policy = json.loads(record.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise RunError('Run policy.json is invalid') from exc
    if not isinstance(policy, dict) or 'env_spec' not in policy or 'net' not in policy:
        raise RunError('Run policy.json is missing env_spec/net')

    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(record, dest / 'policy.json')
    shutil.copyfile(environment, dest / 'environment.json')
    shutil.copyfile(weight, dest / 'actor.safetensors')
    return dest


def policy_for_arena(checkpoint_or_bot: Path, run: Path, scratch: Path, label: str) -> Path:
    """Return a self-contained loadable bot without changing archived data."""
    folder = Path(checkpoint_or_bot).resolve()
    if (folder / 'actor.safetensors').is_file() and (folder / 'policy.json').is_file():
        return folder
    return export_checkpoint_policy(folder, run, scratch / label)


def _normalise_outcome(result) -> dict:
    """Retain the official match winner, which may differ from crown comparison.

    The public RoyaleGym play_battle result exposes *both* winner and crowns.
    Accept bare crown pairs only for backwards-compatible mocks; these cannot
    distinguish a 0-0 tiebreak win from a real draw.
    """
    if isinstance(result, dict):
        crowns = result.get('crowns')
        raw_winner = result.get('winner')
        tick = result.get('tick')
        game_over = result.get('game_over')
        tower_hp = result.get('tower_hp')
        action_trace = result.get('action_trace')
    elif hasattr(result, 'crowns'):
        crowns = result.crowns
        raw_winner = getattr(result, 'winner', None)
        tick = getattr(result, 'tick', None)
        game_over = getattr(result, 'game_over', None)
        tower_hp = getattr(result, 'tower_hp', None)
        action_trace = getattr(result, 'action_trace', None)
    else:
        crowns = result
        raw_winner = tick = game_over = tower_hp = action_trace = None
    if crowns is None or len(crowns) != 2:
        raise RunError(f'Expected two crown totals, got {crowns!r}')
    crowns = (int(crowns[0]), int(crowns[1]))
    if any(v < 0 for v in crowns):
        raise RunError(f'Negative crown count: {crowns!r}')
    winner = None if raw_winner is None else int(raw_winner)
    if winner not in (None, 0, 1, 2):
        raise RunError(f'Battle has no valid final winner (winner={winner}). '
                       'Check for premature truncation / invalid match termination.')
    if game_over is False:
        raise RunError('Simulator returned an unfinished match. Check termination and truncation.')
    return {'crowns': crowns, 'winner': winner, 'tick': tick,
            'game_over': game_over, 'tower_hp': tower_hp, 'action_trace': action_trace}


def _score(crowns, seat: int, winner: int | None = None) -> float:
    if winner is not None:
        if winner not in (0, 1, 2):
            raise RunError(f'Invalid winner {winner!r}')
        return 0.5 if winner == 2 else (1.0 if winner == seat else 0.0)
    if len(crowns) != 2:
        raise RunError(f'Expected two crown totals, got {crowns!r}')
    a, b = int(crowns[seat]), int(crowns[1 - seat])
    return 1.0 if a > b else 0.0 if a < b else 0.5


def paired_summary(pair_scores: list[list[float]], *, bootstrap_seed: int = 1234,
                   resamples: int = 3000) -> dict:
    if not pair_scores or any(len(p) != 2 for p in pair_scores):
        raise ValueError('Expected at least one pair of two A-seat scores')
    flat = [v for pair in pair_scores for v in pair]
    pair_means = [statistics.mean(pair) for pair in pair_scores]
    avg = statistics.mean(flat)
    rng = random.Random(bootstrap_seed)
    samples = sorted(statistics.mean(rng.choices(pair_means, k=len(pair_means)))
                     for _ in range(resamples))
    lo, hi = samples[int(0.025 * resamples)], samples[min(resamples - 1, int(0.975 * resamples))]
    return {
        'pairs': len(pair_scores), 'games': len(flat), 'a_wins': flat.count(1.0),
        'draws': flat.count(0.5), 'a_losses': flat.count(0.0),
        'a_score': round(avg, 6), 'a_score_ci95_bootstrap_pairs': [round(lo, 6), round(hi, 6)],
        'a_demonstrably_better': bool(lo > 0.5),
        'notes': ['Score counts draws as half a point.',
                  'Bootstrap resamples pairs; interval is approximate and simulator-only.',
                  'Same seed is used for both seat assignments; seat swap may change deck assignment.'],
    }


@contextmanager
def _heartbeat(task: str, seconds: float = 15.0):
    """Periodic feedback while a synchronous external battle is in progress.

    A heartbeat is evidence that the Python process is alive, NOT proof that
    the simulator is advancing. Ctrl+C remains the safe way to stop it.
    """
    if seconds <= 0:
        yield
        return
    stopped = threading.Event()

    def report():
        began = time.monotonic()
        while not stopped.wait(seconds):
            print(f'[arena] Still waiting on {task} ({time.monotonic()-began:.0f}s). '
                  'If it stays here unusually long, press Ctrl+C and send the progress log.',
                  flush=True)

    worker = threading.Thread(target=report, daemon=True, name='arena-heartbeat')
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join(timeout=1.0)


def evaluate_with_runner(a, b, play, *, pairs: int, seed: int,
                         on_progress: Callable[[dict], None] | None = None,
                         heartbeat_seconds: float = 15.0) -> dict:
    """Deterministic seat-swapped matches with observable per-game progress.

    The optional callback receives start/end records. It may persist progress
    before each blocking external call, so a partial log survives Ctrl+C.
    """
    if not 1 <= pairs <= 10000:
        raise ValueError('pairs must be 1..10000')
    pair_scores = []
    games = []
    total = pairs * 2
    flat_outcomes = []
    for index in range(pairs):
        game_seed = seed + index
        pair: list[float] = []
        crowns = []
        winners = []
        traces = []
        for seat, blue, red in [('blue', a, b), ('red', b, a)]:
            game_no = index * 2 + len(pair) + 1
            if on_progress:
                on_progress({'event': 'battle_start', 'game': game_no, 'total': total,
                             'pair': index+1, 'seed': game_seed, 'a_seat': seat})
            begun = time.perf_counter()
            with _heartbeat(f'game {game_no}/{total}', heartbeat_seconds if on_progress else 0):
                battle_result = _normalise_outcome(play(blue, red, game_seed))
            elapsed = round(time.perf_counter() - begun, 3)
            score = _score(battle_result['crowns'], 0 if seat == 'blue' else 1,
                           winner=battle_result['winner'])
            pair.append(score)
            crowns.append(list(battle_result['crowns']))
            winners.append(battle_result['winner'])
            trace = battle_result['action_trace'] or {}
            traces.append(trace)
            flat_outcomes.append(battle_result)
            if on_progress:
                on_progress({'event': 'battle_end', 'game': game_no, 'total': total,
                             'pair': index+1, 'seed': game_seed, 'a_seat': seat,
                             'crowns': list(battle_result['crowns']),
                             'winner': battle_result['winner'],
                             'tick': battle_result['tick'],
                             'game_over': battle_result['game_over'],
                             'tower_hp': battle_result['tower_hp'],
                             'action_trace': trace,
                             'scoring_basis': 'winner' if battle_result['winner'] is not None else 'crowns_only',
                             'a_score': score, 'elapsed_seconds': elapsed})
        pair_scores.append(pair)
        games.append({'seed': game_seed, 'a_blue_crowns': crowns[0],
                      'a_red_crowns': crowns[1], 'a_blue_winner': winners[0],
                      'a_red_winner': winners[1], 'a_scores': pair,
                      'action_traces': traces})
    summary = paired_summary(pair_scores, bootstrap_seed=seed)
    zero_crown = sum(v['crowns'] == (0, 0) for v in flat_outcomes)
    tied_crowns_winner = sum(v['crowns'][0] == v['crowns'][1]
                            and v['winner'] in (0, 1) for v in flat_outcomes)
    no_winner = sum(v['winner'] is None for v in flat_outcomes)
    warnings = []
    if zero_crown == total:
        warnings.append('Every battle reported zero crowns. Check greedy policy '
                        'against random/noop and stochastic mode before trusting model comparisons.')
    if summary['draws'] == total:
        warnings.append('All games were draws; this evaluation cannot discriminate model strength.')
    if no_winner:
        warnings.append(f'{no_winner} games had no engine winner; crown-only fallback was used.')
    # A is blue in the first game of each pair, red in the second.
    # Only count model actions for which RoyaleGym called a traced callable.
    action_totals: dict[str, dict[str, Any]] = {'a': {'calls': 0, 'noop': 0, 'non_noop': 0, 'unclassified': 0},
                     'b': {'calls': 0, 'noop': 0, 'non_noop': 0, 'unclassified': 0}}
    available_action_traces = 0
    for pair_game in games:
        for seat_name, trace in zip(('blue', 'red'), pair_game['action_traces']):
            if not isinstance(trace, dict):
                continue
            for group, side in (('a', seat_name), ('b', 'red' if seat_name == 'blue' else 'blue')):
                item = trace.get(side)
                if not isinstance(item, dict):
                    continue
                available_action_traces += 1
                for name in ('calls', 'noop', 'non_noop', 'unclassified'):
                    action_totals[group][name] += int(item.get(name, 0))
    # These counts are only available in NEW v0.4.6 traces where an observation
    # mask could be inspected; do not treat missing masks as forced waits.
    mask_totals = {'a': {'mask_samples': 0, 'forced_noop_observed': 0,
                         'voluntary_noop_when_card_legal': 0, 'play_when_card_legal': 0},
                   'b': {'mask_samples': 0, 'forced_noop_observed': 0,
                         'voluntary_noop_when_card_legal': 0, 'play_when_card_legal': 0}}
    for pair_game in games:
        for seat_name, trace in zip(('blue', 'red'), pair_game['action_traces']):
            if not isinstance(trace, dict):
                continue
            for group, side in (('a', seat_name), ('b', 'red' if seat_name == 'blue' else 'blue')):
                item = trace.get(side)
                if isinstance(item, dict):
                    for name in mask_totals[group]:
                        mask_totals[group][name] += int(item.get(name, 0))
    for item in action_totals.values():
        denom = item['noop'] + item['non_noop']
        item['noop_ratio_of_classified'] = round(item['noop'] / denom, 6) if denom else None
    if action_totals['a']['calls'] >= 100 and action_totals['a']['non_noop'] == 0 and not action_totals['a']['unclassified']:
        warnings.append('Candidate never issued a card-placement action during tracked battles; investigate greedy NOOP collapse.')
    elif action_totals['a']['unclassified']:
        warnings.append('Some candidate actions were not scalar IDs; action tracing is incomplete. Check bot action format.')
    summary['diagnostics'] = {
        'zero_zero_crown_games': zero_crown,
        'tied_crowns_but_winner_decided': tied_crowns_winner,
        'games_without_engine_winner': no_winner,
        'warnings': warnings,
        'action_traces_available': available_action_traces,
        'action_totals': action_totals,
        'action_mask_totals': mask_totals,
    }
    return {**summary, 'games_detail': games}


def evaluate(a: str | Path, b: str | Path, *, pairs: int = 20, seed: int = 42001,
             greedy: bool = True, factory_config: str | Path,
             output: str | Path = 'reports/arena.json') -> dict:
    from .run import run_lock
    destination = Path(output).resolve()
    with run_lock(destination):
        # Preserve old completed reports under a distinct name before starting.
        # A failed run cannot masquerade as the previous result.
        suffix = uuid.uuid4().hex
        for path in (destination, destination.with_suffix(".progress.jsonl")):
            if path.exists():
                path.rename(path.with_name(path.name + ".previous-" + suffix))
        return _evaluate(a, b, pairs=pairs, seed=seed, greedy=greedy,
                         factory_config=factory_config, output=destination)


def _evaluate(a: str | Path, b: str | Path, *, pairs: int, seed: int,
              greedy: bool, factory_config: str | Path, output: str | Path) -> dict:
    if pairs < 1:
        raise ValueError('pairs must be positive')
    a_cp = resolve_policy(a)
    b_is_scripted = str(b) in SCRIPTED_OPPONENTS
    b_cp = str(b) if b_is_scripted else resolve_policy(b)
    if a_cp == b_cp:
        raise RunError('A and B point to the same checkpoint; choose two different policies')
    print('[arena] Checking model paths and loading external libraries...', flush=True)
    try:
        from royalelearn import Learner
        from royalegym import play_battle
    except ImportError as exc:
        raise RunError('Install the matching RoyaleGym/RoyaleLearn environment to run arena evaluation') from exc
    from .config import TrainingConfig
    from .engine import make_training_env
    config_path = Path(factory_config).resolve()
    if not config_path.is_file():
        raise RunError(f'Environment factory snapshot not found: {config_path}')
    from .artifacts import load_snapshot
    cfg = load_snapshot(config_path)
    if not Path(cfg.curated_decks).is_file():
        raise RunError('Curated deck path in factory snapshot does not exist on this machine; '
                       'evaluate on the original installation or repair the path explicitly')
    # Checkpoint archives are *not* self-contained RoyaleLearn bot exports.
    # Stage exact actor bytes alongside the run's policy record in a disposable
    # folder. Even the current run's checkpoint is staged for consistency.
    # Keep the temporary files alive through policy construction only; loaded
    # Bot instances keep their weights in memory for all evaluation matches.
    print('[arena] Validating environment configuration and exporting models...', flush=True)
    with tempfile.TemporaryDirectory(prefix='royale-ai-arena-') as tmp:
        scratch = Path(tmp)
        a_load = policy_for_arena(a_cp, config_path.parent, scratch, 'candidate')
        b_load = (str(b_cp) if b_is_scripted else
                  policy_for_arena(Path(b_cp), config_path.parent, scratch, 'reference'))
        print('[arena] Loading candidate network...', flush=True)
        policy_a = Learner.load_policy(str(a_load), greedy=greedy)
        print('[arena] Loading reference network...', flush=True)
        policy_b = b_load if b_is_scripted else Learner.load_policy(str(b_load), greedy=greedy)

    def battle(blue, red, game_seed):
        env = make_training_env(cfg)
        try:
            traced_blue, traced_red = maybe_trace(blue), maybe_trace(red)
            result = play_battle(env, blue=traced_blue, red=traced_red, seed=game_seed)
            # Winners matter: a 0-0 crown score can conceal a tiebreak outcome.
            state = getattr(env, 'battle_state', None)
            winner = getattr(result, 'winner', None)
            if winner is None and state is not None:
                winner = getattr(state, 'winner', None)
            tick = getattr(state, 'tick', None) if state is not None else None
            game_over = getattr(state, 'game_over', None) if state is not None else None
            players = getattr(state, 'players', ()) if state is not None else ()
            tower_hp = None
            if players and len(players) == 2:
                try:
                    tower_hp = [[int(x) for x in player.tower_hp] for player in players]
                except (AttributeError, ValueError, TypeError):
                    pass
            return {'crowns': tuple(result.crowns), 'winner': winner,
                    'tick': tick, 'game_over': game_over, 'tower_hp': tower_hp,
                    'action_trace': {
                        'blue': traced_blue.snapshot() if isinstance(traced_blue, ActionTracePolicy) else None,
                        'red': traced_red.snapshot() if isinstance(traced_red, ActionTracePolicy) else None,
                    }}
        finally:
            close = getattr(env, 'close', None)
            if callable(close):
                close()

    # Keep a crash/interrupt-safe log distinct from the final result. A partially
    # complete evaluation is not reported as a final statistical result.
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    progress_file = destination.with_suffix('.progress.jsonl')
    with progress_file.open('w', encoding='utf-8', buffering=1) as log:
        def emit(event: dict):
            log.write(json.dumps(event, ensure_ascii=False) + '\n')
            log.flush()
            if event['event'] == 'battle_start':
                print(f"[arena] START game {event['game']}/{event['total']} "
                      f"(pair {event['pair']}, seed {event['seed']}, A={event['a_seat']})",
                      flush=True)
            elif event['event'] == 'battle_end':
                print(f"[arena] DONE  game {event['game']}/{event['total']}: "
                      f"crowns {event['crowns']} | winner {event['winner']} "
                      f"| A score {event['a_score']} | "
                      f"{event['elapsed_seconds']:.1f}s", flush=True)
                traces = event.get('action_trace') or {}
                for team in ('blue', 'red'):
                    t = traces.get(team)
                    if isinstance(t, dict):
                        print(f"[arena]     {team} actions: calls={t['calls']} wait={t['noop']} "
                              f"play={t['non_noop']} unknown={t['unclassified']}", flush=True)
            elif event['event'] == 'error':
                print(f"[arena] ERROR: {event['reason']}", flush=True)

        emit({'event': 'evaluation_start', 'pairs': pairs, 'games': pairs*2,
              'candidate': str(a_cp), 'reference': str(b_cp), 'seed_start': seed})
        print(f'[arena] Running {pairs*2} battles. Partial log: {progress_file}', flush=True)
        try:
            scores = evaluate_with_runner(policy_a, policy_b, battle, pairs=pairs,
                                          seed=seed, on_progress=emit)
        except BaseException as exc:
            emit({'event': 'error', 'reason': f'{type(exc).__name__}: {exc}'})
            raise
        emit({'event': 'evaluation_end', 'games': scores['games'],
              'a_score': scores['a_score'], 'diagnostics': scores['diagnostics']})
    report = {
        'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'candidate_a': str(a_cp), 'reference_b': str(b_cp),
        'seed_start': seed, 'greedy': greedy, 'factory_config': str(config_path),
        'opponent_kind': 'scripted' if b_is_scripted else 'checkpoint',
        'evaluation': scores,
        'claim': 'Only a paired evaluation in the offline simulator; not a real-match win rate.',
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    for warning in scores['diagnostics']['warnings']:
        print(f'[arena] WARNING: {warning}', flush=True)
    print(f'[arena] Finished {scores["games"]} battles. Report: {destination}', flush=True)
    return report
