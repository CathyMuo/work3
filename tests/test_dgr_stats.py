"""DGR-P1-v1 statistics (sections 1.5-1.7, 2, 3.2-3.6, 5.3) against hand-computed examples."""

import math
import unittest

from work3 import dgr_stats as st

AB = ("a", "b")
PANEL_AB = {"a": [0, 1], "b": [2, 3]}


class ChiSquare(unittest.TestCase):
    def test_two_degrees_closed_form(self):
        # chi-square(2) has CDF 1 - exp(-x / 2), so its 20% quantile is -2 ln 0.8.
        self.assertAlmostEqual(st.chi2_ppf(0.2, 2), -2.0 * math.log(0.8), places=12)
        for x in (0.1, 1.0, 4.0):
            self.assertAlmostEqual(st.chi2_cdf(x, 2), 1.0 - math.exp(-x / 2.0), places=12)

    def test_one_degree_matches_erf(self):
        # chi-square(1) has CDF erf(sqrt(x / 2)).
        q = st.chi2_ppf(0.2, 1)
        self.assertAlmostEqual(math.erf(math.sqrt(q / 2.0)), 0.2, places=10)

    def test_f_factors_of_the_protocol(self):
        self.assertEqual([round(st.f_factor(s), 3) for s in (3, 5, 8)], [2.117, 1.558, 1.353])
        self.assertAlmostEqual(st.f_factor(3), math.sqrt(2.0 / (-2.0 * math.log(0.8))), places=10)
        with self.assertRaises(st.StatsError):
            st.f_factor(1)


class Scores(unittest.TestCase):
    def test_equal_weight_and_summary(self):
        em = [1, 0, 1, 1]
        self.assertEqual(st.source_rates(em, PANEL_AB, AB), {"a": 50.0, "b": 100.0})
        self.assertEqual(st.equal_weight(em, PANEL_AB, AB), 75.0)

    def test_m6_m7_mh3(self):
        panel, em = {}, []
        for k, source in enumerate(st.SOURCES7):
            panel[source] = [2 * k, 2 * k + 1]
            em += [1, 1] if k % 2 == 0 else [1, 0]  # 100 for even k, 50 for odd k
        rates = [100.0 if k % 2 == 0 else 50.0 for k in range(7)]
        self.assertAlmostEqual(st.m6(em, panel), sum(rates[:6]) / 6)
        self.assertAlmostEqual(st.m7(em, panel), sum(rates) / 7)
        self.assertAlmostEqual(st.mh3(em, panel), (rates[3] + rates[4] + rates[5]) / 3)
        summary = st.summary(em, panel)
        self.assertEqual(set(summary), {"rates", "M6", "M7", "MH3"})

    def test_summary_of_a_partial_panel(self):
        self.assertEqual(st.summary([1, 0], {"nq": [0, 1]}), {"rates": {"nq": 50.0}})

    def test_bad_em_values(self):
        with self.assertRaises(st.StatsError):
            st.source_rates([2, 0], {"a": [0, 1]}, ("a",))
        with self.assertRaises(st.StatsError):
            st.source_rates([1], {"a": [0, 1]}, ("a",))


class Compare(unittest.TestCase):
    X = [[1, 1, 0, 1], [1, 0, 1, 1]]  # scores 75, 75
    Y = [[0, 1, 0, 0], [1, 0, 0, 1]]  # scores 25, 50

    def test_se_items_by_hand(self):
        # delta = (0.5, 0, 0.5, 0.5): Var_a = 0.125 (n - 1), Var_b = 0; sqrt(0.125 / 2 + 0) / 2 * 100 = 12.5
        self.assertAlmostEqual(st.se_items([0.5, 0.0, 0.5, 0.5], PANEL_AB, AB), 12.5, places=12)

    def test_paired(self):
        out = st.compare(self.X, self.Y, PANEL_AB, sources=AB)
        self.assertEqual(out["kind"], "paired")
        self.assertAlmostEqual(out["dbar"], 37.5)
        self.assertAlmostEqual(out["se_items"], 12.5)
        self.assertEqual(out["differences"], [50.0, 25.0])
        sigma_hat = math.sqrt(312.5)
        self.assertAlmostEqual(out["sigma_hat"], sigma_hat)
        self.assertAlmostEqual(out["sigma_u"], st.f_factor(2) * sigma_hat)
        self.assertAlmostEqual(out["se_u"], math.sqrt(12.5 ** 2 + (st.f_factor(2) * sigma_hat) ** 2 / 2))

    def test_floor_of_the_paired_sigma(self):
        out = st.compare([[1, 0, 1, 1], [1, 0, 1, 1]], [[0, 0, 1, 0], [0, 0, 1, 0]], PANEL_AB, sources=AB)
        self.assertEqual(out["sigma_hat"], 0.0)
        self.assertEqual(out["sigma_u"], 0.30)
        self.assertAlmostEqual(out["se_u"], math.sqrt(out["se_items"] ** 2 + 0.09 / 2))

    def test_unpaired(self):
        out = st.compare(self.X, self.Y, PANEL_AB, paired=False, sources=AB)
        self.assertEqual(out["kind"], "unpaired")
        self.assertEqual(out["sigma_x_u"], 0.21)  # sd of (75, 75) is 0: the arm floor
        sigma_y = st.f_factor(2) * math.sqrt(312.5)
        self.assertAlmostEqual(out["sigma_y_u"], sigma_y)
        self.assertAlmostEqual(out["se_u"], math.sqrt(12.5 ** 2 + 0.21 ** 2 / 2 + sigma_y ** 2 / 2))

    def test_deterministic_pair(self):
        out = st.compare([[1, 0, 1, 1]], [[0, 0, 1, 0]], PANEL_AB, sources=AB)
        self.assertEqual(out["kind"], "deterministic_pair")
        self.assertAlmostEqual(out["dbar"], 50.0)
        # delta = (1, 0, 0, 1): each source variance 0.5, sqrt(0.25 + 0.25) / 2 * 100
        self.assertAlmostEqual(out["se_items"], 100.0 * math.sqrt(0.5) / 2)
        self.assertEqual(out["se_u"], out["se_items"])

    def test_deterministic_reference(self):
        runs = [[1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 1]]  # 75, 75, 100
        out = st.compare(runs, [[0, 1, 0, 0]], PANEL_AB, sources=AB)
        self.assertEqual(out["kind"], "deterministic_reference")
        sd = math.sqrt(((75 - 250 / 3) ** 2 * 2 + (100 - 250 / 3) ** 2) / 2)
        self.assertAlmostEqual(out["sigma_hat"], sd)
        self.assertAlmostEqual(out["sigma_u"], st.f_factor(3) * sd)
        self.assertAlmostEqual(out["se_u"], math.sqrt(out["se_items"] ** 2 + (st.f_factor(3) * sd) ** 2 / 3))

    def test_paired_needs_equal_counts(self):
        with self.assertRaises(st.StatsError):
            st.compare(self.X, self.Y[:1] + self.Y[:1] + self.Y[:1], PANEL_AB, sources=AB)

    def test_se_items_needs_two_rows(self):
        with self.assertRaises(st.StatsError):
            st.se_items([1.0], {"a": [0]}, ("a",))


class Rules(unittest.TestCase):
    def test_screen(self):
        self.assertEqual(st.screen(0.5, 0.3)["verdict"], "pass")       # line max(0.4, 0.384)
        self.assertEqual(st.screen(0.45, 0.377)["verdict"], "no_pass")  # line 0.483
        self.assertAlmostEqual(st.screen(0.45, 0.377)["line"], 1.2816 * 0.377)
        self.assertEqual(st.screen(-0.6, 0.3)["verdict"], "harmful")    # -0.6 + 0.4935 < 0
        self.assertEqual(st.screen(-0.6, 0.4)["verdict"], "no_pass")    # -0.6 + 0.658 > 0
        self.assertEqual(st.screen(-0.4, 0.01)["verdict"], "no_pass")   # above -0.5

    def test_screen_deterministic(self):
        self.assertEqual(st.screen_deterministic(0.5, 0.1, 1.2816)["verdict"], "pass")
        self.assertEqual(st.screen_deterministic(0.49, 0.1, 1.2816)["verdict"], "no_pass")
        self.assertAlmostEqual(st.screen_deterministic(1.0, 0.5, 2.394)["line"], 1.197)

    def test_holm_two_tests(self):
        out = st.holm([("M6", 2.3, 1.0), ("MH3", 2.0, 1.0)])
        self.assertAlmostEqual(out["M6"]["critical"], 2.2414, places=4)
        self.assertAlmostEqual(out["MH3"]["critical"], 1.96, places=2)
        self.assertTrue(out["M6"]["significant"] and out["MH3"]["significant"])
        out = st.holm([("M6", 2.2, 1.0), ("MH3", 2.1, 1.0)])
        self.assertFalse(out["M6"]["significant"] or out["MH3"]["significant"])

    def test_step_rule(self):
        self.assertEqual(st.step_rule(100.0)["steps"], 200)  # 22.2 GPU-hours
        self.assertEqual(st.step_rule(110.0)["steps"], 150)  # 24.4 at 200, 18.3 at 150
        self.assertEqual(st.step_rule(150.0)["steps"], 100)  # 25.0 at 150
        out = st.step_rule(300.0)
        self.assertEqual((out["steps"], out["fits"]), (100, False))
        self.assertTrue(st.step_rule(108.0)["fits"] and st.step_rule(108.0)["steps"] == 200)  # exactly 24.0
        with self.assertRaises(st.StatsError):
            st.step_rule(0)

    def test_collapse(self):
        flat = [0.4] * 40
        self.assertFalse(st.collapsed(40.0, 40.0, flat)["collapsed"])
        self.assertTrue(st.collapsed(36.9, 40.0, flat)["by_score"])
        self.assertFalse(st.collapsed(37.0, 40.0, flat)["collapsed"])
        self.assertTrue(st.collapsed(40.0, 40.0, [0.4] * 20 + [0.19] * 20)["by_reward"])
        self.assertFalse(st.collapsed(40.0, 40.0, [0.4] * 20 + [0.2] * 20)["by_reward"])
        with self.assertRaises(st.StatsError):
            st.collapsed(40.0, 40.0, [0.4] * 39)

    def test_strong_baseline(self):
        self.assertEqual(st.strong_baseline([40, 41, 42], [41.5, 41.5])["choice"], "B1")
        self.assertEqual(st.strong_baseline([40, 41, 42], [41.4, 41.5])["choice"], "B0")

    def test_seed_count(self):
        bstar = [40.0, 40.1, 40.2]  # sd 0.1: sqrt(2) f_3 0.1 = 0.299 -> floor 0.30
        out = st.seed_count(0.30, bstar)
        self.assertEqual(out["sigma_plan"], 0.30)
        self.assertEqual(out["seeds"], 3)       # sqrt(0.09 + 0.03) = 0.346
        self.assertEqual(st.seed_count(0.35, bstar)["seeds"], 5)  # 0.390 at 3, 0.375 at 5
        out = st.seed_count(0.38, bstar)
        self.assertTrue(out["underpowered"])
        self.assertIsNone(out["seeds"])
        wide = st.seed_count(0.1, [40.0, 41.0, 42.0])
        self.assertAlmostEqual(wide["sigma_plan"], math.sqrt(2) * st.f_factor(3) * 1.0)


class SectionTwo(unittest.TestCase):
    def full(self, flips):
        panel, a, b = {}, [], []
        for k, source in enumerate(st.SOURCES7):
            rows = list(range(100 * k, 100 * k + 100))
            panel[source] = rows
            a += [1] * 50 + [0] * 50
            b += [1] * 50 + [0] * 50
        for row in flips:
            b[row] = 1 - b[row]
        return panel, a, b

    def test_consistency(self):
        panel, a, b = self.full([])
        self.assertTrue(st.eval_consistency(a, b, panel)["fast_ok"])
        panel, a, b = self.full([50, 150, 250, 350, 450, 550, 650, 49])  # 8 of 700 = 1.14%
        out = st.eval_consistency(a, b, panel)
        self.assertAlmostEqual(out["phi"], 8 / 700)
        self.assertFalse(out["fast_ok"])
        panel, a, b = self.full([50, 150, 250, 350, 450, 550, 650])  # 1.0%, M6 +1.0
        out = st.eval_consistency(a, b, panel)
        self.assertAlmostEqual(out["m6_difference"], 1.0)
        self.assertFalse(out["fast_ok"])
        panel, a, b = self.full([50, 49, 150, 149])  # flips cancel, phi 0.57%
        self.assertTrue(st.eval_consistency(a, b, panel)["fast_ok"])
        self.assertTrue(st.repeat_consistent(a, b, panel)["ok"])

    def test_against_published(self):
        for row in ("A", "B"):
            exact = dict(st.PUBLISHED_ROWS[row]["rates"])
            mean7 = st.PUBLISHED_ROWS[row]["mean7"]
            self.assertAlmostEqual(sum(exact.values()) / 7, mean7, delta=0.05)  # the paper rounds its means
            self.assertEqual(st.against_published(exact, row)["class"], "reproduced")
            out = st.against_published(dict(exact, nq=exact["nq"] + 4.0), row)  # dM7 = 0.571, NQ outside +-3
            self.assertEqual((out["class"], out["gap_case"]), ("measured", True))
            out = st.against_published({key: value + 2.0 for key, value in exact.items()}, row)
            self.assertEqual((out["class"], out["gap_case"]), ("measured", False))
            self.assertAlmostEqual(out["delta_m7"], 2.0 + (sum(exact.values()) / 7 - mean7))
            low = {key: value - 3.5 for key, value in exact.items()}
            self.assertEqual(st.against_published(low, row)["class"], "deviates")
            bamboogle = dict(exact, bamboogle=exact["bamboogle"] + 6.0)  # not one of the six sets
            self.assertEqual(st.against_published(bamboogle, row)["class"], "reproduced")

    def test_thresholds_and_rows_of_section_2(self):
        self.assertEqual((st.REPRO_MEAN, st.REPRO_SET, st.REPRO_STOP), (1.5, 3.0, 3.0))  # unchanged from v1
        self.assertEqual(st.PUBLISHED_MAIN, "A")
        self.assertIs(st.PUBLISHED, st.PUBLISHED_ROWS["A"]["rates"])
        self.assertEqual(st.PUBLISHED_ROWS["B"]["rates"], {"nq": 39.7, "triviaqa": 56.5, "popqa": 39.1,
                                                          "hotpotqa": 33.1, "2wikimultihopqa": 31.0,
                                                          "musique": 12.4, "bamboogle": 23.2})  # the row v1 cited
        self.assertEqual(st.PUBLISHED_ROWS["B"]["mean7"], 33.6)

    def test_reproduction_is_a_posthoc_record(self):
        # the rates of the factory's R0 (return #97): row B deviates by 3.72 as v1 found, row A is within its bounds
        r0 = {"nq": 41.4958, "triviaqa": 55.0477, "popqa": 41.5901, "hotpotqa": 34.5577, "2wikimultihopqa": 37.3569,
              "musique": 15.1741, "bamboogle": 36.0}
        out = st.reproduction(r0)
        self.assertEqual((out["verdict"], out["main_row"]), ("posthoc", "A"))
        self.assertEqual({key: row["class"] for key, row in out["rows"].items()},
                         {"A": "reproduced", "B": "deviates"})
        self.assertAlmostEqual(out["rows"]["B"]["delta_m7"], 3.7175, places=3)
        self.assertAlmostEqual(out["rows"]["A"]["delta_m7"], 0.8175, places=3)
        self.assertAlmostEqual(out["delta_m7"], out["rows"]["A"]["delta_m7"])
        self.assertAlmostEqual(max(abs(out["per_set"][source]) for source in st.SOURCES6), 1.0901, places=3)
        self.assertAlmostEqual(out["rows"]["B"]["per_set"]["2wikimultihopqa"], 6.3569, places=3)
        for rates in (r0, st.PUBLISHED_ROWS["B"]["rates"], {key: 0.0 for key in r0}):
            self.assertEqual(st.reproduction(rates)["verdict"], "posthoc")  # never a stop, never a pass


class F3Decision(unittest.TestCase):
    def setUp(self):
        self.panel, self.r0 = {}, []
        for k, source in enumerate(st.SOURCES6):
            self.panel[source] = list(range(100 * k, 100 * k + 100))
            self.r0 += [1] * 40 + [0] * 60

    def gain(self, extra):
        run = list(self.r0)
        for k in range(6):
            for row in range(40, 40 + extra):
                run[100 * k + row] = 1
        return run

    def test_pass_with_tie_to_smaller_alpha(self):
        out = st.f3_decision({1.15: self.gain(2), 1.30: self.gain(2), 1.50: self.gain(1)}, self.r0, self.panel)
        self.assertEqual(out["alpha_star"], 1.15)
        best = out["alphas"]["1.15"]
        self.assertAlmostEqual(best["d"], 2.0)
        # per source: two rows of delta 1 in 100, sample variance 1.96 / 99; sqrt(6 v / 100) / 6 * 100
        expected = 100.0 * math.sqrt(6 * (1.96 / 99) / 100) / 6
        self.assertAlmostEqual(best["se_items"], expected, places=10)
        self.assertEqual(out["verdict"], "pass")
        self.assertAlmostEqual(out["screen"]["line"], max(0.5, 2.394 * expected))

    def test_no_pass(self):
        swap = list(self.r0)
        for k in range(6):
            swap[100 * k + 40], swap[100 * k + 0] = 1, 0
        out = st.f3_decision({1.15: swap, 1.30: list(self.r0), 1.50: swap}, self.r0, self.panel)
        self.assertEqual(out["verdict"], "no_pass")
        self.assertEqual(out["alpha_star"], 1.15)


if __name__ == "__main__":
    unittest.main()
