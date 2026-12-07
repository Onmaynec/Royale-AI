"""Offline regression tests of grouped decoding, paired statistics and audit fixtures."""
import copy
import math
import unittest

import numpy as np

from royale_ai.training.decoders import grouped_action, paired_delta, compare_decoders
from royale_ai.training.dynamic_audit import hidden_tail, common_action
from royale_ai.training.diagnostics import RunError


class GroupedDecoderTest(unittest.TestCase):
    def action(self, scores, legal=(True, True, True, True, True)):
        return grouped_action(scores, np.asarray(legal), hand_size=2, tile_count=2)

    def test_group_mass_not_single_largest_logit(self):
        # Wait is best individually; slot 0's mass beats slot 1's.
        self.assertEqual(self.action([.1, 0, 0, .05, -10]), 1)

    def test_wait_tie_and_forced_wait(self):
        self.assertEqual(self.action([100, 0, 0, 0, 0]), 0)
        self.assertEqual(self.action([0, 0, -1000, -1000, -1000]), 0)
        self.assertEqual(self.action([0, 10, 10, 10, 10], (True, False, False, False, False)), 0)

    def test_ignores_illegal_logits_and_preserves_input(self):
        scores = np.array([0., np.nan, 2., np.inf, -1.])
        mask = np.array([True, False, True, False, True])
        before = mask.copy()
        self.assertEqual(grouped_action(scores, mask, hand_size=2, tile_count=2), 2)
        np.testing.assert_array_equal(mask, before)
        self.assertTrue(np.isnan(scores[1]))

    def test_slot_tie_and_offset_invariant(self):
        scores = np.array([-10., 4., 5., 5., 4.])
        self.assertEqual(self.action(scores), 2)
        self.assertEqual(self.action(scores + 1e4), 2)

    def test_bad_mask_and_grid_rejected(self):
        for scores, mask in (([0.]*5, [False, True, True, True, True]),
                             ([0.]*5, [1, 1, 1, 1, 1]),
                             ([0., float("nan"), 0, 0, 0], [True]*5),
                             ([0.]*6, [True]*6)):
            with self.subTest(scores=scores), self.assertRaises(RunError):
                self.action(scores, mask)

    def test_random_masks_never_select_illegal(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            mask = rng.random(25) > .6
            mask[0] = True
            action = grouped_action(rng.normal(size=25), mask, hand_size=4, tile_count=6)
            self.assertTrue(mask[action])


def matchup(mode, scores, opponent="defend", fingerprint=None):
    return {"mode": mode, "opponent": opponent, "opponent_fingerprint": fingerprint,
            "pairs": [{"seed": i+10, "a_deck": "deckA", "b_deck": "deckB", "a_scores": values}
                      for i, values in enumerate(scores)]}


class PairedTest(unittest.TestCase):
    def test_interval_uses_range_two_and_seed_pairs(self):
        result = paired_delta([1.]*20, [0.]*20)
        self.assertEqual(result["seed_pairs"], 20)
        self.assertEqual(result["delta_score"], 1.)
        self.assertAlmostEqual(result["delta_ci95_bounded_pairs"][0], 1-math.sqrt(2*math.log(40)/20), places=6)
        self.assertEqual(result["direction_supported"], "candidate")
        self.assertIsNone(paired_delta([1.], [0.])["direction_supported"])

    def test_signed_delta_and_ties(self):
        result = paired_delta([0., .5, 1.], [1., .5, 0.])
        self.assertEqual(result["delta_score"], 0.)
        self.assertEqual((result["better_pairs"], result["tied_pairs"], result["worse_pairs"]), (1,1,1))

    def test_invalid_scores(self):
        for a,b in (([], []),([1.], []),([float("nan")], [0.]),([True],[0.]),([2.],[0.])):
            with self.assertRaises(ValueError):
                paired_delta(a,b)

    def test_match_by_seed_and_deck(self):
        a = matchup("argmax", [[0.,0.],[.5,1.]])
        g = matchup("grouped", [[.5,1.],[0.,0.]])
        s = matchup("stochastic", [[1.,1.],[.5,1.]])
        result = compare_decoders([a,g,s], [10,11])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["delta_score"], 0.)
        self.assertEqual(result[1]["delta_score"], -.5)

    def test_mismatch_and_duplicate_rejected(self):
        a = matchup("argmax", [[0.,0.],[.5,1.]])
        g = matchup("grouped", [[.5,1.],[0.,0.]])
        bad = copy.deepcopy(g)
        bad["pairs"][0]["a_deck"] = "other"
        with self.assertRaises(RunError):
            compare_decoders([a,bad], [10,11])
        with self.assertRaises(RunError):
            compare_decoders([a,g], [11,10])
        with self.assertRaises(RunError):
            compare_decoders([a,a,g], [10,11])

    def test_never_compare_different_frozen_opponent(self):
        a = matchup("argmax", [[0.,0.]], fingerprint="hash1")
        g = matchup("grouped", [[1.,1.]], fingerprint="hash2")
        self.assertEqual(compare_decoders([a,g], [10]), [])


class DynamicFixtureTest(unittest.TestCase):
    def test_only_hidden_tail_is_permuted(self):
        deck = list(range(8))
        altered = hidden_tail(deck)
        self.assertEqual(deck[:5], altered[:5])
        self.assertEqual(set(deck), set(altered))
        self.assertNotEqual(deck, altered)

    def test_reject_duplicate_and_short_decks(self):
        with self.assertRaises(ValueError):
            hidden_tail([1, 2, 3])
        with self.assertRaises(ValueError):
            hidden_tail([1]*8)

    def test_common_action_uses_same_card_and_both_masks(self):
        a = [1,1,1,1,1]
        b = [1,1,1,0,1]
        self.assertEqual(common_action(a,b,[10,20],[99,20],2), 4)
        self.assertEqual(common_action(a,b,[10,20],[99,98],2), 0)

    def test_cli_arguments(self):
        from main import build_parser
        # The parser is deliberately independent of the simulator runtime.
        parser = build_parser()
        args = parser.parse_args(["simulator-dynamic-audit", "--output", "audit.json", "--seeds", "1", "2"])
        self.assertEqual(args.seeds, [1,2])
        args = parser.parse_args(["league", "--candidate", "foo", "--factory-config", "bar",
                                  "--output", "out", "--mode", "all"])
        self.assertEqual(args.mode, "all")


if __name__ == "__main__":
    unittest.main()
