"""Reproducible, mask-preserving evaluation of frozen offline actors.

The decoder and observation stacking are provided by the pinned RoyaleLearn
runtime. This module never sends commands to any device or changes weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version

import numpy as np

from .arena import SCRIPTED_OPPONENTS, evaluate_with_runner, resolve_policy, policy_for_arena
from .decks import load_decks, DeckSpec, _StateMutator
from .diagnostics import RunError
from .run import run_lock
from .artifacts import sha_file, atomic_json, load_snapshot
from .decoders import MODES, GROUPED_REVISION, grouped_action, compare_decoders


def policy_fingerprint(path: Path) -> dict:
    return {name: sha_file(path / name) for name in ('policy.json', 'actor.safetensors')}


class DistributionTrace:
    """Compare two decoders on each *same* legal distribution, not two trajectories."""
    def __init__(self):
        self.calls = 0
        self.forced = 0
        self.choice = 0
        self.greedy_wait = 0
        self.sample_wait = 0
        self.actual_wait = 0
        self.sums = {k: 0.0 for k in ('legal_actions', 'p_noop', 'p_play',
                                     'normalized_entropy', 'noop_logit_margin', 'legal_logit_std')}

    def observe(self, logits, mask, greedy: int, sampled: int, actual: int):
        logits, mask = np.asarray(logits, dtype=np.float64), np.asarray(mask)
        if logits.ndim != 1 or mask.shape != logits.shape or mask.dtype != np.bool_ or not len(mask) or not mask[0]:
            raise RunError('Invalid policy mask: NOOP must be legal')
        for action in (greedy, sampled, actual):
            if not 0 <= action < len(mask) or not mask[action]:
                raise RunError('Decoder selected illegal action; refusing to score this battle')
        legal = logits[mask]
        if not np.isfinite(legal).all():
            raise RunError('Non-finite legal logits')
        self.calls += 1
        if len(legal) == 1:
            self.forced += 1
            return
        self.choice += 1
        self.greedy_wait += greedy == 0
        self.sample_wait += sampled == 0
        self.actual_wait += actual == 0
        shifted = legal - legal.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        nonzero = probs > 0
        entropy = -float(np.sum(probs[nonzero] * np.log(probs[nonzero]))) / math.log(len(legal))
        for key, value in {
            'legal_actions': len(legal), 'p_noop': probs[0], 'p_play': probs[1:].sum(),
            'normalized_entropy': entropy, 'noop_logit_margin': legal[0] - legal[1:].max(),
            'legal_logit_std': legal.std(),
        }.items():
            self.sums[key] += float(value)

    def snapshot(self):
        return {'calls': self.calls, 'forced_noop': self.forced, 'choice_rows': self.choice,
                'greedy_wait_on_choice': self.greedy_wait, 'sample_wait_on_choice': self.sample_wait,
                'actual_wait_on_choice': self.actual_wait, 'choice_sums': dict(self.sums),
                'greedy_wait_choice_fraction': self.greedy_wait / self.choice if self.choice else None,
                'sample_wait_choice_fraction': self.sample_wait / self.choice if self.choice else None,
                'actual_wait_choice_fraction': self.actual_wait / self.choice if self.choice else None,
                'forced_wait_fraction': self.forced / self.calls if self.calls else None,
                'choice_means': {k: v / self.choice if self.choice else None for k, v in self.sums.items()}}


class FrozenActor:
    """Read only safetensors, use the same actor builder/decoder as Bot.load."""
    def __init__(self, path: Path):
        if version("royalelearn") != "0.5.27":
            raise RunError("Research decoder adapter requires RoyaleLearn 0.5.27; install pinned dependencies")
        import msgspec
        from royalelearn.api.rollout import EnvSpec
        from royalelearn import config as cfg
        from royalelearn.learn.nets import build_actor
        from safetensors.torch import load_file
        record = msgspec.json.decode((path / 'policy.json').read_bytes())
        self.spec = msgspec.convert(record['env_spec'], EnvSpec)
        self.net = msgspec.convert(record['net'], cfg.NetConfig)
        self.actor = build_actor(self.spec, self.net)
        state = load_file(str(path / 'actor.safetensors'), device='cpu')
        if state and all(name.startswith('actor.') for name in state):
            state = {name.removeprefix('actor.'): tensor for name, tensor in state.items()}
        self.actor.load_state_dict(state)
        self.actor.eval()

    def player(self, mode: str, seed: int, trace: DistributionTrace):
        import torch
        from royalelearn.ladder.actors import EvalActors
        from royalelearn.learn.distribution import MaskedCategorical
        from royalelearn.learn.decode import decode_actions
        if mode not in MODES:
            raise RunError("Unknown decoder")
        resolver = EvalActors(self.spec, self.net, None, release_mode="argmax" if mode == "grouped" else mode)
        # One independent history and PRNG per seat and per battle.
        history: list[dict[str, np.ndarray]] = []
        rng = np.random.default_rng(seed)
        def act(obs):
            batch = resolver.obs_batch(obs, history)
            with torch.inference_mode():
                logits = self.actor.logits(batch).float()
                dist = MaskedCategorical(logits, batch.mask)
                draw = torch.tensor([float(rng.random())], dtype=torch.float32, device=batch.mask.device)
                greedy = int(decode_actions(dist, 'argmax', draw, vector=batch.vector)[0].item())
                sampled = int(decode_actions(dist, 'stochastic', draw, vector=batch.vector)[0].item())
                if mode == 'grouped':
                    actual = grouped_action(logits[0].cpu().numpy(), batch.mask[0].cpu().numpy(),
                                            hand_size=self.spec.hand_size,
                                            tile_count=math.prod(self.spec.tiles))
                else:
                    actual = greedy if mode == 'argmax' else sampled
                trace.observe(logits[0].cpu().numpy(), batch.mask[0].cpu().numpy(), greedy, sampled, actual)
            return actual
        return act


def load_suite(path: Path, train_decks: Path, train_seed: int):
    raw = json.loads(path.read_text(encoding='utf-8'))
    if type(raw.get('schema')) is not int or raw['schema'] != 1 or not isinstance(raw.get('seeds'), list) or not isinstance(raw.get('opponents'), list):
        raise ValueError('Invalid research suite')
    seeds = raw['seeds']
    if not 1 <= len(seeds) <= 1000 or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Expected unique uint32 evaluation seeds')
    if train_seed in seeds:
        raise ValueError('Training seed is not allowed in evaluation seeds')
    opponents = raw['opponents']
    if (not opponents or any(not isinstance(s, str) or s not in SCRIPTED_OPPONENTS for s in opponents)
            or len(set(opponents)) != len(opponents)):
        raise ValueError('Invalid or duplicate baseline opponent')
    name = raw['heldout_decks']
    if not isinstance(name, str) or name in ('.', '..') or Path(name).name != name or '\\' in name:
        raise ValueError('Suite deck file must be a sibling filename')
    path_decks = path.parent / name
    held = load_decks(path_decks)
    train = {frozenset(x.cards) for x in load_decks(train_decks)}
    if len(held) < 2 or len({frozenset(d.cards) for d in held}) != len(held) or any(frozenset(d.cards) in train for d in held):
        raise ValueError('Held-out deck combinations must be unique and separate from curated training decks')
    return seeds, tuple(opponents), held, sha_file(path_decks)


class FixedDecks(_StateMutator):
    def __init__(self, blue: DeckSpec, red: DeckSpec):
        self.blue, self.red = blue, red

    def build(self, rng, cards):
        from royalegym import MatchSetup, deck_ids
        return MatchSetup(decks=[deck_ids(self.blue.cards, cards), deck_ids(self.red.cards, cards)])

    def config(self):
        return {'blue': self.blue.id, 'red': self.red.id}


def _seed_for(seed, label):
    return int.from_bytes(hashlib.sha256(f'{seed}:{label}'.encode()).digest()[:4], 'big')


def _prepare(path, config_path, scratch, name):
    cp = resolve_policy(path)
    # A run bundle or a separate run owns its *own* policy metadata, never borrow
    # another candidate's metadata unless the explicit config names that run.
    if cp.parent.name == 'checkpoints':
        parent = cp.parent.parent
    elif (cp.parent / 'identity.json').is_file():  # run/final_model
        parent = cp.parent
    else:
        parent = config_path.parent
        if name != 'candidate' and not (cp / 'policy.json').is_file():
            raise RunError('Frozen reference must be an indexed run, direct indexed checkpoint, or exported actor')
    folder = policy_for_arena(cp, parent, scratch, name)
    dest = scratch / (name + '-frozen')
    dest.mkdir()
    import shutil
    for name in ('policy.json', 'actor.safetensors'):
        shutil.copyfile(folder / name, dest / name)
    fingerprint = policy_fingerprint(dest)
    if fingerprint != policy_fingerprint(folder):
        raise RunError('Policy changed while freezing')
    return FrozenActor(dest), fingerprint, parent


def _check_training_separation(run: Path, seeds, decks):
    identity = run / 'identity.json'
    if identity.is_file():
        record = json.loads(identity.read_text(encoding='utf-8'))
        if record.get('master_seed') in seeds:
            raise RunError('Effective training seed appears in evaluation suite')
    environment = run / 'environment.json'
    if environment.is_file():
        record = json.loads(environment.read_text(encoding='utf-8'))
        curated = record.get('state_mutator', {}).get('params', {}).get('decks', [])
        seen = {frozenset(d['cards']) for d in curated}
        if any(frozenset(d.cards) in seen for d in decks):
            raise RunError('Evaluation deck overlaps recorded training curriculum')


def evaluate_league(candidate: Path, config_path: Path, suite: Path, output: Path, *,
                    references: tuple[Path, ...] = (), modes=('argmax', 'stochastic')) -> dict:
    from royalegym import play_battle
    from .engine import make_training_env
    from .observations import read_contract, contract
    cfg = load_snapshot(config_path)
    seeds, baselines, decks, deck_hash = load_suite(suite, Path(cfg.curated_decks), cfg.seed)
    if len(references) > 16:
        raise ValueError('At most 16 frozen references per league')
    if not modes or any(m not in MODES for m in modes) or len(set(modes)) != len(modes):
        raise ValueError('Unknown or repeated decoder')
    output = Path(output).resolve()
    suite_hash = sha_file(suite)
    config_hash = sha_file(config_path)
    # Evaluation environment identity is independent of the run directory and
    # learner hyperparameters. Held-out deck identities are bound separately.
    probe = make_training_env(cfg, state_mutator=FixedDecks(decks[0], decks[1]))
    try:
        live_contract = read_contract(probe)
        probe.reset(seed=seeds[0])
        environment = probe.config()
        environment.pop("state_mutator", None)
        environment_hash = hashlib.sha256(json.dumps(environment, sort_keys=True,
                                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    finally:
        probe.close()
    with run_lock(output), TemporaryDirectory(prefix='royale-league-') as tmp:
        if output.exists():
            raise RunError('League output exists; choose a new report')
        scratch = Path(tmp)
        actor, fingerprint, candidate_run = _prepare(candidate, config_path, scratch, 'candidate')
        if contract(actor.spec) != live_contract:
            raise RunError("Candidate observation contract differs from evaluation environment")
        _check_training_separation(candidate_run, seeds, decks)
        opponents = [(name, name, None) for name in baselines]
        for i, reference in enumerate(references):
            ref, digest, ref_run = _prepare(reference, config_path, scratch, f'reference-{i}')
            _check_training_separation(ref_run, seeds, decks)
            if contract(ref.spec) != live_contract:
                raise RunError('Frozen actors have different observation/action specs')
            if digest == fingerprint or any(digest == item[2] for item in opponents):
                raise RunError('Duplicate frozen policy')
            opponents.append((f'frozen-{i + 1}', ref, digest))
        reports = []
        begin = time.perf_counter()
        progress = output.with_suffix('.progress.jsonl')
        if progress.exists():
            raise RunError('Previous partial league report exists; choose a new path')
        output.parent.mkdir(parents=True, exist_ok=True)
        with progress.open('x', encoding='utf-8', buffering=1) as stream:
            for mode in modes:
                for label, opponent, digest in opponents:
                    trace = DistributionTrace()
                    pair_results = []
                    # explicit non-consecutive seeds and fixed deck assignment per pair
                    for index, seed in enumerate(seeds):
                        a_deck, b_deck = decks[index % len(decks)], decks[(index + 1) % len(decks)]
                        seat = 0
                        def battle(blue, red, ignored):
                            nonlocal seat
                            is_blue = seat == 0
                            seat += 1
                            env = make_training_env(cfg, state_mutator=FixedDecks(
                                a_deck if is_blue else b_deck, b_deck if is_blue else a_deck))
                            try:
                                a_player = actor.player(mode, _seed_for(seed, 'candidate'), trace)
                                b_player = (opponent if isinstance(opponent, str) else
                                            opponent.player('stochastic', _seed_for(seed, 'reference'), DistributionTrace()))
                                result = play_battle(env, blue=a_player if is_blue else b_player,
                                                     red=b_player if is_blue else a_player, seed=seed)
                                return {'crowns': result.crowns, 'winner': result.winner,
                                        'game_over': env.battle_state.game_over}
                            finally:
                                env.close()
                        result = evaluate_with_runner(actor, opponent, battle, pairs=1, seed=seed)
                        details = result['games_detail'][0]
                        details.update({'a_deck': a_deck.id, 'b_deck': b_deck.id})
                        pair_results.append(details)
                        stream.write(json.dumps({'mode': mode, 'opponent': label, **details}, allow_nan=False) + '\n')
                    from .arena import paired_summary
                    scores = paired_summary([p['a_scores'] for p in pair_results])
                    # One or two seeds are diagnostics, not meaningful strength evidence.
                    # Bootstrap can degenerate to [1,1] when every pair wins.
                    # A second distribution-free bound on bounded pair means
                    # remains conservative (assuming independent seed pairs).
                    delta = math.sqrt(math.log(40) / (2 * len(seeds)))
                    low = max(0.0, scores['a_score'] - delta)
                    high = min(1.0, scores['a_score'] + delta)
                    scores['a_score_ci95_bounded_pairs'] = [round(low, 6), round(high, 6)]
                    scores['a_demonstrably_better'] = bool(len(seeds) >= 20 and low > .5)
                    reports.append({'mode': mode, 'opponent': label, 'opponent_fingerprint': digest,
                                    'evaluation': scores, 'pairs': pair_results, 'distribution': trace.snapshot()})
        report = {'schema': 1, 'candidate_fingerprint': fingerprint, 'suite_sha256': suite_hash,
                  'factory_config_sha256': config_hash, 'evaluation_environment_sha256': environment_hash,
                  'heldout_decks_sha256': deck_hash,
                  'seeds': seeds, 'runtime': {p: version(p) for p in ('royalegym','royalelearn','royalesim','torch')},
                  'results': reports, 'decoder_revision': GROUPED_REVISION if 'grouped' in modes else None,
                  'decoder_comparisons': compare_decoders(reports, seeds), 'elapsed_seconds': time.perf_counter() - begin,
                  'limitations': ['Offline simulator only; curated combinations are isolated, but random training may have sampled them.',
                                  'Fewer than 20 independent seed pairs is an exploratory sample, not a strength claim.',
                                  'Native argmax/stochastic are traced on each observed distribution; only the selected decoder affects the trajectory. Choice means exclude forced NOOPs. Grouped is experimental and favors larger action groups.',
                                  'Reference frozen actors always use stochastic decoding.',
                                  'Intervals are per matchup and not corrected for multiple comparisons; external exports may lack training provenance.',
                                  'Paired decoder deltas use both seats per seed; different decoders change the trajectory. No improvement claim without supported intervals.']}
        atomic_json(output, report)
        return report
