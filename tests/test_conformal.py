import random
import unittest

from _path import ENGINE  # noqa: F401

from flagcap.conformal import benjamini_hochberg, bh_qvalues, conformal_pvalues, harmonic


class PValueValidity(unittest.TestCase):
    def test_uniform_under_null_with_exchangeable_scores(self):
        """With every calibration point null and exchangeable, P(p <= t) <= t."""
        rng = random.Random(1)
        ts = [0.05, 0.1, 0.2, 0.5]
        hits = {t: 0 for t in ts}
        trials = 4000
        for _ in range(trials):
            cal = [rng.random() for _ in range(99)]
            p = conformal_pvalues(cal, [True] * 99, [rng.random()])[0]
            for t in ts:
                hits[t] += p <= t
        for t in ts:
            rate = hits[t] / trials
            self.assertLessEqual(rate, t + 0.015, f"P(p<={t}) = {rate}")
            self.assertGreaterEqual(rate, t - 0.03, "p-values should not be needlessly conservative")

    def test_true_issues_in_calibration_do_not_count(self):
        p = conformal_pvalues([0.9, 0.8, 0.7], [False, False, True], [0.75])
        self.assertAlmostEqual(p[0], (1 + 0) / 4)
        p = conformal_pvalues([0.9, 0.8, 0.7], [True, False, True], [0.75])
        self.assertAlmostEqual(p[0], (1 + 1) / 4)

    def test_ties_count_against_the_finding(self):
        p = conformal_pvalues([0.5, 0.5], [True, True], [0.5])
        self.assertAlmostEqual(p[0], 1.0)

    def test_groups_are_calibrated_separately(self):
        p = conformal_pvalues(
            [0.9, 0.1], [True, True], [0.5, 0.5], cal_groups=["a", "b"], test_groups=["a", "b"]
        )
        self.assertAlmostEqual(p[0], 1.0)  # one null above it out of n=1 in group a
        self.assertAlmostEqual(p[1], 0.5)  # no null above it in group b

    def test_unknown_group_gets_p_one(self):
        self.assertEqual(conformal_pvalues([0.5], [True], [0.9], ["a"], ["z"]), [1.0])


class BenjaminiHochberg(unittest.TestCase):
    # Hand-computed: m = 6, alpha = 0.10, thresholds k*alpha/m = .0167 .0333 .05 .0667 .0833 .1
    P = [0.010, 0.040, 0.030, 0.200, 0.060, 0.900]

    def test_hand_example(self):
        # sorted: .010 (<= .0167), .030 (<= .0333), .040 (<= .05), .060 (<= .0667), .200 (> .0833)
        self.assertEqual(benjamini_hochberg(self.P, 0.10), [0, 1, 2, 4])

    def test_step_up_not_step_down(self):
        # second smallest fails its own threshold but a later one passes: BH still selects both
        self.assertEqual(benjamini_hochberg([0.01, 0.04, 0.045], 0.06), [0, 1, 2])

    def test_by_is_more_conservative(self):
        by = benjamini_hochberg(self.P, 0.10, dependence="arbitrary")
        # BY level = 0.10 / H(6) = 0.0408; thresholds .0068 .0136 ... -> nothing passes
        self.assertAlmostEqual(harmonic(6), 2.45, places=2)
        self.assertEqual(by, [])

    def test_qvalues_agree_with_bh_at_every_alpha(self):
        rng = random.Random(3)
        p = [rng.random() ** 3 for _ in range(200)]
        q = bh_qvalues(p)
        for a in (0.01, 0.05, 0.1, 0.2, 0.5):
            self.assertEqual(benjamini_hochberg(p, a), sorted(i for i, qi in enumerate(q) if qi <= a))

    def test_empty(self):
        self.assertEqual(benjamini_hochberg([], 0.1), [])


class EndToEndFDR(unittest.TestCase):
    def test_conformal_bh_controls_fdr_on_synthetic_findings(self):
        """Mixture of true and false findings with an informative score: mean FDP <= alpha."""
        rng = random.Random(7)

        def draw(n):
            out = []
            for _ in range(n):
                true_issue = rng.random() < 0.3
                score = rng.gauss(1.5 if true_issue else 0.0, 1.0)
                out.append((score, not true_issue))
            return out

        alpha = 0.1
        fdps, powers = [], []
        for _ in range(300):
            cal, test = draw(300), draw(300)
            p = conformal_pvalues([s for s, _ in cal], [n for _, n in cal], [s for s, _ in test])
            sel = benjamini_hochberg(p, alpha)
            false = sum(1 for i in sel if test[i][1])
            fdps.append(false / len(sel) if sel else 0.0)
            powers.append(len(sel) - false)
        self.assertLessEqual(sum(fdps) / len(fdps), alpha + 0.01)
        self.assertGreater(sum(powers) / len(powers), 5, "selection should not be empty")


if __name__ == "__main__":
    unittest.main()
