"""Tests for seed-matched analysis using small synthetic evaluation panels."""

import json
import sqlite3
import unittest

try:
    from analysis.final_analysis import compare, describe, holm, panel, policy_details, update_metrics, np
except ModuleNotFoundError as exc:
    if exc.name not in {"matplotlib", "numpy", "pandas", "scipy"}:
        raise
    raise unittest.SkipTest("Install analysis/requirements.txt to test the analysis tools") from exc


class FinalAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE episodes(split, step, game_seed, policy_seed, floor, outcome);
            INSERT INTO episodes VALUES
                ('ref', 0, '10', '123', 3, 'game_over'),
                ('ref', 0, '20', '456', 6, 'game_over'),
                ('ref', 0, '30', '789', 5, 'game_over'),
                ('candidate', 0, '30', '789', 5, 'game_over'),
                ('candidate', 0, '10', '123', 8, 'timeout'),
                ('candidate', 0, '20', '456', 4, 'game_over');
        """)

    def test_paired_statistics_and_timeout_denominator(self):
        reference = panel(self.db, "ref", 0, 3)
        candidate = panel(self.db, "candidate", 0, 3)
        paired = compare(candidate, reference, 200, np.random.default_rng(10))
        self.assertEqual((paired["win"], paired["tie"], paired["loss"]), (1, 1, 1))
        self.assertEqual(paired["delta"], 1)
        self.assertAlmostEqual(paired["relative_gain"], 3/14)
        results = describe(candidate)
        self.assertEqual(results["clears"], 0)
        self.assertGreater(results["clear_ci_high"], 0)
        self.assertAlmostEqual(results["timeout_rate"], 1/3)

    def test_panels_reject_missing_duplicate_and_different_seeds(self):
        with self.assertRaisesRegex(ValueError, "Expected 4"):
            panel(self.db, "candidate", 0, 4)
        self.db.execute("UPDATE episodes SET policy_seed='999' WHERE split='candidate' AND game_seed='10'")
        with self.assertRaisesRegex(ValueError, "seed panels differ"):
            compare(panel(self.db, "candidate", 0, 3), panel(self.db, "ref", 0, 3),
                    10, np.random.default_rng(10))
        self.db.execute("UPDATE episodes SET game_seed='20' WHERE split='candidate' AND game_seed='10'")
        with self.assertRaisesRegex(ValueError, "distinct game seeds"):
            panel(self.db, "candidate", 0, 3)

    def test_policy_details_keep_exposure_denominators(self):
        self.db.execute("ALTER TABLE episodes ADD COLUMN payload")
        row = dict(floor=13, outcome="game_over", reward_context=[
            ("joint", "hp=9;gold=250;drift=same;distance=1", "Gold", {"greedy": 2}),
            ("joint", "hp=9;gold=250;drift=same;distance=1", "Potion", {"random": 1}),
        ], q_bands={"reward": {"2": 3}}, shop_exits=[dict(
            floor=10, slots=[dict(skill="claw", uses=3, mana_cost=5)], learned=["claw", "fire"],
            entry_gold=250, exit_gold=50, gold_spent=200, unused_stat_points=0,
            max_mana=20, remaining_mana=5, purchases={"discount claw": 1}, minimum_mana_violations=0,
            stats={"attack": 100, "defense": 95, "hp": 110, "speed": 90},
        )])
        self.db.execute("INSERT INTO episodes VALUES ('eval', 1, '40', '5', 13, 'game_over', ?)",
                        (json.dumps(row),))
        detail = policy_details(self.db, 1)
        skills = detail["shop_skills"].set_index("skill")
        self.assertEqual(skills.p_equipped_given_learned.to_dict(), {"claw": 1, "fire": 0})
        self.assertAlmostEqual(detail["reward_context"].selection_rate.iloc[0], 2/3)
        self.assertEqual(detail["q_outcomes"].mean_episode_final_floor.iloc[0], 13)
        self.assertEqual(detail["shop_visits"].used_mana.iloc[0], 15)
        self.assertAlmostEqual(detail["shop_visits"].gold_spend_rate.iloc[0], .8)

    def test_replay_diagnostics_preserve_sample_counts(self):
        self.db.execute("CREATE TABLE updates(step, payload)")
        snapshot = dict(kind="boundary", replay_diagnostics={"reward": {"recent": dict(
            count=4, capacity=8, compressed_bytes=32, outcomes={"game_over": 4},
            absolute_error_sample={"0": 2, "1": 1},
        )}})
        self.db.execute("INSERT INTO updates VALUES (5, ?)", (json.dumps(snapshot),))
        replay, losses = update_metrics(self.db, 5)
        self.assertEqual(replay[replay.dimension.eq("absolute_error_sample")]["count"].sum(), 3)
        self.assertEqual(replay[replay.dimension.eq("count")]["count"].iloc[0], 4)
        self.assertTrue(losses.empty)

    def test_holm_preserves_original_order(self):
        np.testing.assert_allclose(holm([.03, .01, .04, .009]), [.06, .036, .06, .036])


if __name__ == "__main__":
    unittest.main()
