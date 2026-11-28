import pickle
import unittest
from random import Random

import numpy as np

from combat_rl.environment import game_data
from constrained_rl.environment import Run
from constrained_rl.features import DIMENSION
from constrained_rl.replay import Replay, pack
from constrained_rl.schedule import phase
from constrained_rl.shop import configure, minimum_mana_bound, minimum_uses


class MillionTests(unittest.TestCase):
    def test_production_tail(self):
        cfg = (5000, 1_000_000, 10_000)
        self.assertEqual([phase(n, *cfg) for n in (0, 5000, 980000, 985000, 990000, 995000)],
                         ['warmup', 'explore', 'exploit', 'explore', 'exploit', 'exploit'])

    def test_mana_is_feasible_and_reserved_before_both_policies_score(self):
        data = game_data()
        self.assertEqual(minimum_mana_bound(data), 133)
        self.assertEqual([minimum_uses(c) for c in (3, 5, 7, 10, 15)], [5, 3, 3, 2, 1])
        for random in (True, False):
            run = Run(4, 9, 10000, 'warmup')
            game = run.game
            game.phase = 'shop'
            game.floor = 10
            run.state = game.get_state()
            original = run.observe_value
            decisions = []

            def observe(head, x, action, pred):
                if head == 'mana':
                    p = game.player
                    decisions.append(tuple(p.memorized_skills.values()))
                    for key, n in p.memorized_skills.items():
                        self.assertGreaterEqual(n * p.skill_costs[key], 15)
                original(head, x, action, pred)

            run.observe_value = observe
            row = configure(run, lambda _, x, choices: np.zeros(len(choices)), random)
            self.assertTrue(decisions)
            self.assertEqual(row['minimum_mana_violations'], 0)
            self.assertLess(row['remaining_mana'], min(s['mana_cost'] for s in row['slots']))

    def test_archive_retains_surprise_in_both_directions_and_restores(self):
        replay = Replay(16)
        zero = np.zeros(DIMENSION, dtype=np.float16)
        for n in range(32):
            target = 20 if n in (0, 1) else 0
            replay.add(pack(zero, 0, target, n, target+1, 'game_over', 0))
        replay.archive_evicted(lambda items: [20 if e.episode == 2 else 0 for e in items])
        self.assertEqual(len(replay.recent), 12)
        self.assertEqual(len(replay.information), 4)
        self.assertTrue({0, 1, 2} <= {entry[2].episode for entry in replay.information})
        reloaded = pickle.loads(pickle.dumps(replay))
        batches = next(reloaded.batches(Random(2), 8, 1))
        self.assertEqual(len({e.episode for e, _ in batches}), 8)
        self.assertEqual(sum(weight == .5 for _, weight in batches), 2)
        self.assertEqual(reloaded.recent, replay.recent)
        self.assertEqual(reloaded.information, replay.information)

    def test_impossible_budget_never_commits_shop_exit(self):
        run = Run(4, 9, 10000, 'warmup')
        game = run.game
        game.phase = 'shop'
        game.floor = 10
        game.player.max_mana = 1
        run.state = game.get_state()
        with self.assertRaisesRegex(ValueError, 'needs .* minimum mana, but has 1'):
            configure(run, lambda _, x, choices: np.zeros(len(choices)), True)
        self.assertEqual(game.phase, 'shop')
        self.assertEqual(game.floor, 10)
