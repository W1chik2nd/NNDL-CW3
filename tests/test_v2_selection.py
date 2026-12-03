"""Offline tests for the NB2 §12 learning-rate rule (hypotheses_v2.md, Change 2); no training."""
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C

CELLS = {cell["id"]: "".join(cell["source"])
         for cell in json.loads((ROOT / "nb2_experiment.ipynb").read_text())["cells"]}
NS = {"C": C, "np": np, "QUICK": True}
exec(compile(CELLS["nb2-16"], "NB2 §4", "exec"), NS)      # _lr_key, _final_loss, extension constants
exec(compile(CELLS["v2-code"], "NB2 §12", "exec"), NS)
REAL_SCORE = NS["v2_score"]          # the tests below swap NS["v2_score"] for synthetic scores


def bowl(minimum, fail_above=float("inf"), fail_below=0.0):
    """Fake two-seed score: a parabola in log10(lr), failing outside (fail_below, fail_above)."""
    def score(depth, alpha, lr):
        if lr > fail_above or lr < fail_below:
            return float("inf")
        return 0.15 + 0.02 * (math.log10(lr) - math.log10(minimum)) ** 2
    return score


def select(score, tau=0.2):
    NS["v2_score"] = score
    return NS["v2_select"](32, 0.5, tau)


class SelectionTest(unittest.TestCase):
    def test_midpoint_can_win(self):
        selected, grid, candidates = select(bowl(0.0042, fail_above=0.05))
        self.assertEqual(selected, 0.00387)          # sqrt(0.003 * 0.005), 3 significant digits
        self.assertEqual(set(candidates), {0.005, 0.00387, 0.00707})
        self.assertEqual(selected, min(candidates, key=candidates.get))

    def test_no_preference_for_the_smaller_rate(self):
        # 0.005 and 0.01 are within 5% of each other; the preliminary rule would take 0.005.
        scores = {0.005: 0.1500, 0.01: 0.1499}
        def score(depth, alpha, lr):
            if lr in scores:
                return scores[lr]
            return 0.18 if 1e-3 <= lr <= 0.03 else float("inf")
        selected, _, candidates = select(score)
        self.assertEqual(selected, min(candidates, key=candidates.get))
        self.assertGreater(selected, 0.005)

    def test_grid_extends_until_both_ends_fail(self):
        _, grid, _ = select(bowl(0.03, fail_above=0.5), tau=0.3)
        self.assertIn(0.09, grid)                     # best on the top edge: extend upward
        top = max(grid)
        self.assertTrue(math.isinf(grid[top]) or grid[top] > 0.3)
        bottom = min(grid)
        self.assertTrue(math.isinf(grid[bottom]) or grid[bottom] > 0.3)

    def test_every_rate_failing_raises(self):
        with self.assertRaises(RuntimeError):
            select(lambda depth, alpha, lr: float("inf"))

    def test_score_fails_when_one_seed_diverges(self):
        runs = {0: {"diverged": False, "final_train_loss": 0.2},
                6: {"diverged": True, "final_train_loss": None}}
        original_run = NS["v2_run"]
        NS["v2_run"] = lambda depth, alpha, lr, seed, tag, with_test=False: runs[seed]
        try:
            self.assertTrue(math.isinf(REAL_SCORE(32, 0.5, 0.003)))
            runs[6] = {"diverged": False, "final_train_loss": 0.4}
            self.assertAlmostEqual(REAL_SCORE(32, 0.5, 0.003), 0.3)
        finally:
            NS["v2_run"] = original_run

    def test_quick_mode_never_trains(self):
        NS["QUICK"] = True
        with self.assertRaises(RuntimeError):
            NS["v2_run"](32, 0.5, 0.123456, 99, "v2_test_missing")


if __name__ == "__main__":
    unittest.main()
