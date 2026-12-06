"""Contract regressions for research tooling; no RoyaleLearn/GPU required."""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict, replace
from unittest.mock import patch
import numpy as np

from royale_ai.training.artifacts import (build_bundle, load_snapshot, restore_bundle,
                                         verify_bundle, sha_file, pin_decks, start_history,
                                         finish_history)
from royale_ai.training.config import TrainingConfig
from royale_ai.training.diagnostics import RunError, latest_checkpoint
from royale_ai.training.intelligence import diagnose
from royale_ai.training.research import DistributionTrace, load_suite, _check_training_separation
from royale_ai.training.ablation import ablation
from royale_ai.training.decks import load_decks
from test_recovery import mock_run

ROOT = Path(__file__).resolve().parents[1]


def fixture_run(root):
    run = mock_run(root)
    cfg = TrainingConfig(save_dir=str(run), curated_decks=str(ROOT / 'configs/decks.json'))
    (run / 'environment_factory_config.json').write_text(json.dumps(asdict(cfg)), encoding='utf-8')
    decks = [dict(id=d.id, cards=list(d.cards), weight=d.weight) for d in load_decks(cfg.curated_decks)]
    (run / 'environment.json').write_text(json.dumps({'state_mutator': {'params': {'decks': decks}}}))
    for name in ('config.json', 'policy.json', 'identity.json'):
        (run / name).write_text('{}')
    return run, cfg


class TraceTest(unittest.TestCase):
    def test_argmax_wait_vs_aggregate_play_probability(self):
        trace = DistributionTrace()
        trace.observe([3., 99.], [True, False], 0, 0, 0)
        trace.observe([0.01, 0., 0., 1000.], [True, True, True, False], 0, 1, 0)
        snap = trace.snapshot()
        self.assertEqual((snap['calls'], snap['forced_noop'], snap['choice_rows']), (2,1,1))
        self.assertEqual(snap['greedy_wait_on_choice'], 1)
        self.assertEqual(snap['sample_wait_on_choice'], 0)
        self.assertGreater(snap['choice_means']['p_play'], .6)
        self.assertAlmostEqual(snap['choice_means']['noop_logit_margin'], .01)
        self.assertAlmostEqual(snap['choice_means']['normalized_entropy'], 1, places=4)

    def test_illegal_actions_and_nonfinite_logits_refused(self):
        for logits, mask, action in [([0,1],[True,False],1), ([0,1],[False,True],1),
                                      ([0,float('nan')],[True,True],1), ([0,1],[1,1],1)]:
            with self.subTest(logits=logits, mask=mask), self.assertRaises(RunError):
                DistributionTrace().observe(logits, mask, action, action, action)

    def test_no_choice_never_reported_as_voluntary(self):
        trace = DistributionTrace()
        trace.observe([1,0], [True,False], 0,0,0)
        self.assertIsNone(trace.snapshot()['choice_means']['p_play'])
        self.assertIsNone(trace.snapshot()['greedy_wait_choice_fraction'])


class SuiteTest(unittest.TestCase):
    def test_committed_heldout_suite(self):
        seeds, opponents, decks, digest = load_suite(ROOT/'configs/evaluation.json', ROOT/'configs/decks.json', 42)
        self.assertEqual(len(seeds), 20)
        self.assertIn('defend', opponents)
        self.assertEqual(len(decks), 3)
        self.assertEqual(len(digest), 64)

    def test_seed_leak_and_overlapping_decks_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            original = json.loads((ROOT/'configs/evaluation.json').read_text())
            suite = root/'suite.json'
            deckfile = root/'held.json'
            deckfile.write_bytes((ROOT/'configs/evaluation_decks.json').read_bytes())
            original['heldout_decks'] = deckfile.name
            for seeds in ([42,43], [43,43], [True], [-1]):
                suite.write_text(json.dumps({**original, 'seeds':seeds}))
                with self.assertRaises(ValueError):
                    load_suite(suite, ROOT/'configs/decks.json', 42)
            suite.write_text(json.dumps(original))
            deckfile.write_bytes((ROOT/'configs/decks.json').read_bytes())
            with self.assertRaisesRegex(ValueError,'separate'):
                load_suite(suite, ROOT/'configs/decks.json', 42)

    def test_actual_seed_from_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'identity.json').write_text('{"master_seed":123}')
            with self.assertRaisesRegex(RunError,'Effective training seed'):
                _check_training_separation(p, [123], [])


class BundleTest(unittest.TestCase):
    def test_forward_compatible_portable_snapshot_and_restore(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, cfg = fixture_run(root)
            before = sha_file(run/'environment_factory_config.json')
            cp, old = latest_checkpoint(run)
            old_hash = sha_file(cp/'manifest.json')
            bundle = root/'archive'
            original = build_bundle(run, bundle)
            self.assertEqual(verify_bundle(bundle), original)
            self.assertEqual(sha_file(run/'environment_factory_config.json'), before)
            self.assertEqual(sha_file(bundle/cp.relative_to(run)/'manifest.json'), old_hash)
            dest = root/'other machine'/'new run'
            self.assertEqual(restore_bundle(bundle, dest)['state_digest'], old['state_digest'])
            restored = load_snapshot(dest/'environment_factory_config.json')
            self.assertTrue(Path(restored.save_dir).samefile(dest))
            self.assertTrue(Path(restored.curated_decks).samefile(dest/'research/decks.json'))
            self.assertFalse((dest/'bundle.json').exists())
            with self.assertRaisesRegex(RunError,'exists'):
                restore_bundle(bundle, dest)
            self.assertEqual(verify_bundle(bundle), original)
            (bundle/'policy.json').write_text('corruption')
            with self.assertRaisesRegex(RunError,'inventory mismatch'):
                verify_bundle(bundle)

    def test_reconstruct_decks_from_recorded_environment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, cfg = fixture_run(root)
            (run/'environment_factory_config.json').write_text(json.dumps(asdict(replace(cfg,curated_decks='missing.json'))))
            out = root/'backup'
            build_bundle(run, out)
            self.assertTrue((out/'research/decks.json').is_file())

    def test_copy_refuses_conflicting_source_decks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, cfg = fixture_run(root)
            (run/'environment_factory_config.json').write_text(json.dumps(asdict(replace(cfg,curated_decks=str(ROOT/'configs/evaluation_decks.json')))))
            with self.assertRaisesRegex(RunError,'differ'):
                build_bundle(run, root/'backup')

    def test_history_preserves_prior_invocation_and_path_privacy(self):
        with tempfile.TemporaryDirectory() as d:
            run,cfg = fixture_run(Path(d))
            pin_decks(cfg,run)
            first = start_history(run,cfg,{'mode':'new'})
            old = first.read_bytes()
            finish_history(first,'completed',run)
            second = start_history(run,replace(cfg,timestep_limit=100000),{'mode':'resume','previous_timesteps':3000})
            self.assertNotEqual(first,second)
            self.assertEqual(first.read_bytes(),old)
            self.assertNotIn(str(Path(d)), second.read_text())
            self.assertEqual(json.loads(second.read_text())['previous_timesteps'],3000)


class AblationTest(unittest.TestCase):
    def test_dry_run_is_one_factor_counterbalanced(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'not-created'
            cfg = ROOT/'configs/train.json'
            with patch('royale_ai.training.ablation.plan_training',return_value=TrainingConfig(curated_decks=str(ROOT/'configs/decks.json'))):
                plan = ablation(cfg,target,'ppo_ent_coef',.001,[17,23])
            self.assertFalse(target.exists())
            self.assertEqual([x['label'] for x in plan['trials']],['control','variant','variant','control'])
            for a,b in (plan['trials'][:2],plan['trials'][2:]):
                ac,bc=a['configuration'],b['configuration']
                self.assertEqual({k for k in ac if ac[k]!=bc[k]},{'save_dir','ppo_ent_coef'})

    def test_frozen_rows_not_mislabeled_as_lost_experience(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'config.json').write_text(json.dumps({'ladder':{'mix':[.5,.333,.167]}}))
            (root/'metrics.jsonl').write_text(json.dumps({'throughput/discarded_rows_frac':.25,'ppo/samples_unused_frac':0,'ppo/kl_epoch0':0,'ppo/kl_epoch1':.0001})+'\n')
            summary=diagnose(root)
            self.assertEqual(summary['row_accounting']['expected_frozen_share_nominal'],.25)
            codes=[x['code'] for x in summary['findings']]
            self.assertIn('frozen_opponent_rows',codes)
            self.assertNotIn('discarded_rows',codes)
            self.assertEqual(summary['statistics']['ppo/kl_epoch1']['last'],.0001)

if __name__ == '__main__':
    unittest.main()
