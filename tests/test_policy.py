import unittest
from royale_ai.policy import decide
from royale_ai.schema import Observation


def state(**changes):
    payload = {
        "source": "test",
        "confidence": 1.0,
        "elixir": 6,
        "enemy_pressure": 0.8,
        "threatened_lane": "right",
        "hand": [
            {"name": "Defender", "cost": 3, "role": "defense", "strength": 0.8},
            {"name": "Attacker", "cost": 4, "role": "attack", "strength": 0.9},
        ],
    }
    payload.update(changes)
    return Observation.from_mapping(payload)


class PolicyTest(unittest.TestCase):
    def test_defend(self):
        answer = decide(state())
        self.assertEqual(answer.kind, "play")
        self.assertEqual(answer.card, "Defender")
        self.assertEqual(answer.lane, "right")

    def test_attack(self):
        answer = decide(state(enemy_pressure=0.1))
        self.assertEqual(answer.card, "Attacker")

    def test_unknown_does_not_guess(self):
        for item in (state(confidence=0.2), state(elixir=None), state(hand=[])):
            self.assertEqual(decide(item).kind, "hold")

    def test_no_elixir(self):
        self.assertEqual(decide(state(elixir=0)).kind, "hold")

    def test_invalid_lane(self):
        with self.assertRaises(ValueError):
            state(threatened_lane="middle")

    def test_invalid_strength(self):
        with self.assertRaises(ValueError):
            state(hand=[{"name":"x", "cost":1, "role":"attack", "strength":12}])


if __name__ == "__main__":
    unittest.main()
