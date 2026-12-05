"""Behavioural evidence and mask visibility tests; no GPU or RoyaleGym needed."""
import json
import tempfile
import unittest
from pathlib import Path

from royale_ai.training.arena import ActionTracePolicy
from royale_ai.training.policy_health import FILES, TraceDataError, diagnose_policy_from_traces


class PolicyHealthTest(unittest.TestCase):
    def test_action_mask_distinguishes_forced_and_voluntary_wait(self):
        import numpy as np
        actions = iter([0, 0, 2])
        seen = []
        def model(obs):
            seen.append(obs)
            return next(actions)
        wrapped = ActionTracePolicy(model)
        x = {'action_mask': np.asarray([True, False, False])}
        y = {'action_mask': np.asarray([True, True, True])}
        z = {'action_mask': np.asarray([True, False, True])}
        self.assertEqual([wrapped(x), wrapped(y), wrapped(z)], [0, 0, 2])
        self.assertEqual(seen, [x,y,z])
        snap = wrapped.snapshot()
        self.assertEqual(snap['mask_samples'], 3)
        self.assertEqual(snap['forced_noop_observed'], 1)
        self.assertEqual(snap['voluntary_noop_when_card_legal'], 1)
        self.assertEqual(snap['play_when_card_legal'], 1)
        self.assertEqual(snap['mean_legal_actions_when_observed'], 2.0)

    def test_missing_mask_does_not_invent_forced_actions(self):
        t = ActionTracePolicy(lambda obs: 0)
        self.assertEqual(t({'other': 'value'}), 0)
        self.assertEqual(t.snapshot()['mask_samples'],0)
        self.assertEqual(t.snapshot()['forced_noop_observed'],0)

    def test_all_four_traces_yield_evidence_only_diagnosis(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for key, name in FILES.items():
                greedy, opponent = key.split('_',1)
                random_mode = greedy == 'stochastic'
                payload = {'greedy': not random_mode, 'reference_b': opponent,
                           'candidate_a': 'frozen',
                           'evaluation': {'games':4, 'a_wins': 4 if random_mode else 0,
                                          'draws':0 if random_mode else 4,
                                          'a_losses':0,
                                          'diagnostics': {'action_totals': {'a': {
                                              'calls':200, 'noop':180 if random_mode else 200,
                                              'non_noop':20 if random_mode else 0,
                                              'unclassified':0}}}}}
                (folder / name).write_text(json.dumps(payload))
            result = diagnose_policy_from_traces(folder)
            self.assertTrue(result['greedy_noop_collapse_observed'])
            self.assertEqual(result['greedy_total_calls'],400)
            self.assertEqual(result['stochastic_total_plays'],40)
            data = json.loads((folder / FILES['greedy_random']).read_text())
            data['candidate_a'] = 'other'
            (folder / FILES['greedy_random']).write_text(json.dumps(data))
            with self.assertRaisesRegex(TraceDataError,'same candidate'):
                diagnose_policy_from_traces(folder)

    def test_bad_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            payload = {'greedy': True, 'reference_b':'noop', 'candidate_a':'x',
                       'evaluation': {'games':1,'a_wins':0,'draws':1,'a_losses':0,
                                      'diagnostics': {'action_totals': {'a': {
                                          'calls':3,'noop':5,'non_noop':0,'unclassified':0}}}}}
            (folder / FILES['greedy_noop']).write_text(json.dumps(payload))
            with self.assertRaisesRegex(TraceDataError, 'Invalid action totals'):
                diagnose_policy_from_traces(folder)

if __name__ == '__main__':
    unittest.main()
