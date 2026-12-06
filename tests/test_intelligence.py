"""Recovery, model comparisons and evidence tests, no simulator import required."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

from royale_ai.training.arena import (
    _score, paired_summary, evaluate_with_runner, evaluate, resolve_policy,
    export_checkpoint_policy, policy_for_arena, ActionTracePolicy, maybe_trace
)
from royale_ai.training.intelligence import diagnose, save_diagnosis
from royale_ai.training.preserve import preserve_checkpoints
from royale_ai.training.diagnostics import RunError
from test_recovery import mock_run

ROOT = Path(__file__).resolve().parents[1]


class IntelligenceTest(unittest.TestCase):
    def test_pair_evaluation_reproducible_and_seat_swapped(self):
        history = []
        def play(blue, red, seed):
            history.append((blue, red, seed))
            return (3, 0) if blue == 'model_a' else (0, 3)
        result = evaluate_with_runner('model_a', 'model_b', play, pairs=8, seed=70)
        self.assertEqual(result['a_wins'], 16)
        self.assertEqual(result['a_score'], 1.0)
        self.assertEqual(result['a_score_ci95_bootstrap_pairs'], [1.0, 1.0])
        self.assertEqual(history[:2], [('model_a', 'model_b', 70), ('model_b', 'model_a', 70)])
        self.assertEqual(len(history), 16)
        self.assertEqual(_score((1, 1), 0), .5)
        self.assertEqual(paired_summary([[.5,.5]])['a_score'], .5)
        with self.assertRaises(ValueError):
            evaluate_with_runner('a','b',play,pairs=0,seed=0)

    def test_action_trace_wrapper_does_not_modify_actions(self):
        calls=[]
        def raw(obs):
            calls.append(obs)
            return 0 if obs == 'wait' else 17
        traced=ActionTracePolicy(raw)
        self.assertEqual(traced('wait'), 0)
        self.assertEqual(traced('attack'), 17)
        self.assertEqual(traced('attack'), 17)
        self.assertEqual(calls, ['wait','attack','attack'])
        self.assertEqual(traced.snapshot()['noop'], 1)
        self.assertEqual(traced.snapshot()['non_noop'], 2)
        self.assertEqual(traced.snapshot()['calls'], 3)
        self.assertEqual(traced.snapshot()['top_action_ids'], [[17,2],[0,1]])
        self.assertEqual(maybe_trace('random'),'random')

    def test_action_trace_in_outcomes_and_report(self):
        def play(blue, red, seed):
            # A always issues a NOOP; B is scripted and not observable.
            return {'crowns':[0,0], 'winner':2,
                    'action_trace':{'blue':{'calls':100,'noop':100,'non_noop':0,'unclassified':0}
                                    if blue=='A' else None,
                                    'red':{'calls':100,'noop':100,'non_noop':0,'unclassified':0}
                                    if red=='A' else None}}
        out=evaluate_with_runner('A','noop',play,pairs=1,seed=1,heartbeat_seconds=0)
        self.assertEqual(out['diagnostics']['action_totals']['a']['calls'],200)
        self.assertEqual(out['diagnostics']['action_totals']['a']['non_noop'],0)
        self.assertTrue(any('never issued a card-placement' in x
                            for x in out['diagnostics']['warnings']))
        self.assertEqual(out['games_detail'][0]['action_traces'][0]['blue']['noop'],100)

    def test_battle_winner_overrides_same_crowns(self):
        # 0-0 on crowns does not necessarily mean a draw if the engine chose
        # a winner by the official game result / tiebreak.
        def play(blue, red, seed):
            return {'crowns': (0, 0), 'winner': 0 if blue == 'A' else 1,
                    'game_over': True, 'tick': 6100}
        result = evaluate_with_runner('A', 'B', play, pairs=3, seed=50,
                                      heartbeat_seconds=0)
        self.assertEqual(result['a_wins'], 6)
        self.assertEqual(result['draws'], 0)
        self.assertEqual(result['diagnostics']['zero_zero_crown_games'], 6)
        self.assertEqual(result['diagnostics']['tied_crowns_but_winner_decided'], 6)
        self.assertEqual(result['diagnostics']['games_without_engine_winner'], 0)

    def test_all_zero_zero_draws_are_flagged_as_uninformative(self):
        def play(blue, red, seed):
            return {'crowns': [0, 0], 'winner': 2, 'game_over': True}
        result = evaluate_with_runner('A','B',play,pairs=2,seed=42,heartbeat_seconds=0)
        self.assertEqual(result['draws'],4)
        self.assertTrue(result['diagnostics']['warnings'])
        self.assertEqual(result['a_score'],.5)

    def test_unfinished_battle_never_passes_as_draw(self):
        for payload in ({'crowns':[0,0], 'winner':-1},
                        {'crowns':[0,0], 'winner':2, 'game_over':False}):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(RunError, 'unfinished|final winner'):
                    evaluate_with_runner('A','B',lambda *args: payload,
                                         pairs=1,seed=1,heartbeat_seconds=0)

    def test_arena_progress_before_and_after_each_game(self):
        events = []
        history = []
        def play(blue, red, seed):
            # start event must already be observable while the blocking play begins
            self.assertEqual(events[-1]['event'], 'battle_start')
            history.append((blue, red, seed))
            return (1, 0)
        scores = evaluate_with_runner('A', 'B', play, pairs=2, seed=123,
                                      on_progress=events.append, heartbeat_seconds=0)
        self.assertEqual(scores['games'], 4)
        self.assertEqual([e['event'] for e in events],
                         ['battle_start','battle_end']*4)
        self.assertEqual([e['game'] for e in events if e['event']=='battle_start'],
                         [1,2,3,4])
        self.assertEqual(events[0]['seed'], events[2]['seed'])
        self.assertEqual(events[0]['a_seat'], 'blue')
        self.assertEqual(events[2]['a_seat'], 'red')

    def test_arena_logs_each_game_even_if_interrupted(self):
        events = []
        n = 0
        def play(blue, red, seed):
            nonlocal n
            n += 1
            if n == 2:
                raise KeyboardInterrupt()
            return (1, 0)
        with self.assertRaises(KeyboardInterrupt):
            evaluate_with_runner('A','B',play,pairs=5,seed=1,
                                 on_progress=events.append,heartbeat_seconds=0)
        self.assertEqual([e['event'] for e in events],
                         ['battle_start','battle_end','battle_start'])

    def test_preserve_checkpoint_hashes_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            run = mock_run(base)
            target = base / 'archive' / 'run'
            result = preserve_checkpoints(run,target)
            self.assertEqual(len(result['preserved']), 1)
            archive = target / '000000002000'
            self.assertEqual(resolve_policy(archive), archive.resolve())
            preserve_checkpoints(run,target) # idempotent
            (archive / 'model.bin').write_bytes(b'break the archived copy')
            with self.assertRaisesRegex(RunError, 'corrupt'):
                preserve_checkpoints(run,target)
            self.assertEqual((run/'checkpoints/000000002000/model.bin').read_bytes(),
                             b'fake non-executable weights for hash test')
            with self.assertRaisesRegex(RunError,'outside'):
                preserve_checkpoints(run, run/'foo')

    def test_diagnosis_is_evidence_based(self):
        with tempfile.TemporaryDirectory() as d:
            run = mock_run(Path(d))
            lines=[]
            for i in range(3):
                lines.append({'run/iteration':i+1, 'run/cumulative_env_steps': 4000 + 100*i,
                              'ppo/kl':1e-8, 'ppo/entropy_normalised': 1.0,
                              'policy/forced_noop_frac': .91,
                              'throughput/rollout_capacity_ratio': .27,
                              'throughput/discarded_rows_frac': .25})
            (run/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in lines))
            (run/'config.json').write_text(json.dumps({'ladder': {'candidate_every_env_steps':1000000}}))
            report=diagnose(run,window=2)
            self.assertEqual(report['window'],2)
            self.assertEqual(report['ladder']['next_candidate_in_env_steps'],995800)
            self.assertIn('tiny_kl',[f['code'] for f in report['findings']])
            out=Path(d)/'evidence.json'
            save_diagnosis(report,out)
            self.assertEqual(json.loads(out.read_text())['total_updates'],3)

    def test_full_arena_entrypoint_with_mocked_external_packages(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            run=mock_run(root)
            cp=run/'checkpoints/000000002000'
            # A real RoyaleLearn 0.5.x checkpoint has actor_critic/actor.safetensors,
            # and run/policy.json supplies the observation/network metadata.
            from hashlib import sha256
            model = cp/'actor_critic'/'actor.safetensors'
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(b'mock actor weights checkpoint A')
            manifest=json.loads((cp/'manifest.json').read_text())
            manifest['files']['actor_critic/actor.safetensors']=sha256(model.read_bytes()).hexdigest()
            manifest['identity']={'arch_digest':'a','obs_digest':'b'}
            (cp/'manifest.json').write_text(json.dumps(manifest))
            (run/'policy.json').write_text(json.dumps({'env_spec':{}, 'net':{}}))
            (run/'environment.json').write_text('{}')
            (run/'identity.json').write_text(json.dumps({'arch_digest':'a','obs_digest':'b'}))
            alt=root/'archive_models'/'run'/'000000002000'
            import shutil
            shutil.copytree(cp,alt)
            # A different actor lets us prove the correct archived model is used.
            alt_actor=alt/'actor_critic'/'actor.safetensors'
            alt_actor.write_bytes(b'mock actor weights checkpoint B')
            alt_m=json.loads((alt/'manifest.json').read_text())
            alt_m['files']['actor_critic/actor.safetensors']=sha256(alt_actor.read_bytes()).hexdigest()
            (alt/'manifest.json').write_text(json.dumps(alt_m))
            cfg = run/'environment_factory_config.json'
            from royale_ai.training.config import TrainingConfig
            cfg.write_text(json.dumps(vars(TrainingConfig(curated_decks=str(ROOT/'configs/decks.json')))))
            fake=types.ModuleType('royalelearn')
            class Learner:
                @staticmethod
                def load_policy(cp,greedy=True):
                    folder=Path(cp)
                    # This mirrors the RoyaleLearn Bot.load failure in the user log.
                    if not (folder/'policy.json').is_file() or not (folder/'actor.safetensors').is_file():
                        raise RuntimeError(f'Not a saved bot: {folder}')
                    return (folder/'actor.safetensors').read_bytes()
            fake.Learner=Learner
            fakegym=types.ModuleType('royalegym')
            calls=[]
            class Battle:
                crowns=(1,0)
            def play_battle(env,blue,red,seed):
                calls.append((blue,red,seed)); return Battle()
            fakegym.play_battle=play_battle
            class Env:
                def close(self): pass
            with patch.dict(sys.modules,{'royalelearn':fake,'royalegym':fakegym}):
                with patch('royale_ai.training.engine.make_training_env',return_value=Env()):
                    output=root/'report.json'
                    result=evaluate(cp,alt,pairs=3,seed=50,factory_config=cfg,output=output)
            self.assertEqual(result['evaluation']['games'],6)
            self.assertEqual(result['evaluation']['a_score'],.5)
            self.assertEqual(len(calls),6)
            self.assertEqual(calls[0][0], b'mock actor weights checkpoint A')
            self.assertEqual(calls[0][1], b'mock actor weights checkpoint B')
            self.assertEqual(json.loads(output.read_text())['seed_start'],50)
            # The archived checkpoint remains byte-identical, no metadata injected.
            self.assertFalse((alt/'policy.json').exists())
            calls.clear()
            with patch.dict(sys.modules, {'royalelearn':fake,'royalegym':fakegym}):
                with patch('royale_ai.training.engine.make_training_env',return_value=Env()):
                    scripted = evaluate(cp,'random',pairs=2,seed=90,factory_config=cfg,output=output)
            self.assertEqual(scripted['opponent_kind'],'scripted')
            self.assertIn('random',calls[0])

    def test_export_rejects_mixed_or_corrupted_archives(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = mock_run(root)
            cp = run/'checkpoints'/'000000002000'
            from hashlib import sha256
            actor = cp/'actor_critic'/'actor.safetensors'
            actor.parent.mkdir(exist_ok=True)
            actor.write_bytes(b'weights')
            manifest = json.loads((cp/'manifest.json').read_text())
            manifest['files']['actor_critic/actor.safetensors'] = sha256(b'weights').hexdigest()
            manifest['identity'] = {'arch_digest':'correct','obs_digest':'same'}
            (cp/'manifest.json').write_text(json.dumps(manifest))
            (run/'identity.json').write_text(json.dumps({'arch_digest':'correct','obs_digest':'same'}))
            (run/'policy.json').write_text(json.dumps({'env_spec':{'test':True},'net':{}}))
            (run/'environment.json').write_text('{}')
            archive = root/'archive_models'/'universal_v020'/'000000002000'
            import shutil
            shutil.copytree(cp,archive)
            policy_dir=export_checkpoint_policy(archive, run, root/'bot_export')
            self.assertEqual((policy_dir/'actor.safetensors').read_bytes(),b'weights')
            self.assertFalse((archive/'policy.json').exists())
            (run/'identity.json').write_text(json.dumps({'arch_digest':'different','obs_digest':'same'}))
            with self.assertRaisesRegex(RunError,'incompatible'):
                export_checkpoint_policy(archive, run, root/'should_not_exist')
            self.assertFalse((root/'should_not_exist').exists())
            (run/'identity.json').write_text(json.dumps({'arch_digest':'correct','obs_digest':'same'}))
            (archive/'actor_critic'/'actor.safetensors').write_bytes(b'corrupt')
            with self.assertRaisesRegex(RunError,'integrity'):
                export_checkpoint_policy(archive, run, root/'bad')
            self.assertFalse((root/'bad').exists())

if __name__ == '__main__':
    unittest.main()
