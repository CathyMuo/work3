"""rspo_diag_v1: the Gumbel map, pools, standardisation, perturbed selection and the sigma_0 calibration."""

import decimal
import math
import random
import unittest
from unittest import mock

from work3 import rspo_noise as n

ITEM = "nq:c6e6747373d81b71"
VECTORS = (("s2", ITEM, 0, 0, "-1.3973254581789978"),
           ("s2", ITEM, 0, 21015323, "0.04606464707016941"),
           ("s2", "hotpotqa:fedcba9876543210", 4, 1234567, "-1.1457120891866026"),
           ("cal", ITEM + "|2|1", 15, 42, "-0.3140258927955922"),
           ("a4s17", "hotpotqa:fedcba9876543210", 3, 9999999, "-0.1497915242568387"))
EXAMPLE_POOL = [(101, 0.8612), (205, 0.8590), (330, 0.8571), (47, 0.8569), (512, 0.8402), (999, 0.8333)]


def synthetic_instances(count, width=12, seed=7):
    rng = random.Random(seed)
    instances = []
    for index in range(count):
        scores = sorted((0.80 + rng.random() * 0.1 for _ in range(width)), reverse=True)
        instances.append((f"nq:{index:016x}|0|1", [(1000 * index + j, score) for j, score in enumerate(scores)]))
    return instances


class GumbelTest(unittest.TestCase):
    def test_vectors(self):
        for tag, key, rollout, doc, expected in VECTORS:
            self.assertEqual(repr(n.gumbel(tag, key, rollout, doc)), expected)

    def test_the_default_decimal_context_is_never_used(self):
        with decimal.localcontext() as context:
            context.prec, context.rounding = 5, decimal.ROUND_UP
            self.assertEqual(repr(n.gumbel("s2", ITEM, 0, 0)), "-1.3973254581789978")
            self.assertEqual(repr(n.log_grid(100)), "0.05623413251903491")

    def test_repeats_and_world_cache(self):
        self.assertEqual(n.gumbel("s2", ITEM, 1, 5), n.gumbel("s2", ITEM, 1, 5))
        world = n.World("s2", ITEM, 1)
        first, again = world.g(5), world.g(5)
        self.assertEqual(first, again)
        self.assertEqual(first, n.gumbel("s2", ITEM, 1, 5))
        self.assertEqual(len(world._cache), 1)

    def test_non_ascii_key_is_rejected(self):
        with self.assertRaises(UnicodeError):
            n.gumbel("s2", "nq:café", 0, 1)

    def test_extreme_hashes_give_finite_values(self):
        for byte in (b"\x00", b"\xff"):
            fake = mock.Mock()
            fake.return_value.digest.return_value = byte * 32
            with mock.patch.object(n.hashlib, "sha256", fake):
                value = n.gumbel("s2", ITEM, 0, 0)
            self.assertTrue(math.isfinite(value), byte)
        self.assertLess(value, 40.0)

    def test_moments(self):
        values = [n.gumbel("moments", ITEM, 0, doc) for doc in range(20000)]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        self.assertAlmostEqual(mean, 0.5772, delta=0.03)
        self.assertAlmostEqual(variance, 1.645, delta=0.08)


class PoolTest(unittest.TestCase):
    def test_standardise_vector(self):
        z, mu, nu, degenerate = n.standardise([0.8612, 0.8590, 0.8571, 0.8569, 0.8402])
        self.assertEqual((repr(mu), repr(nu)), ("0.85488", "0.007502372957938054"))
        self.assertEqual([repr(v) for v in z], ["0.842287866460625", "0.549086393958511", "0.29586694043395406",
                                                "0.2692122611155827", "-1.9564534619686729"])
        self.assertFalse(degenerate)

    def test_degenerate_pool(self):
        z, _, nu, degenerate = n.standardise([0.5] * 50)
        self.assertEqual(z, [0.0] * 50)
        self.assertLessEqual(nu, n.NU_MIN)
        self.assertTrue(degenerate)

    def test_make_pool_order_and_tie(self):
        cands = [(7, 0.5), (3, 0.9), (5, 0.9)] + [(100 + i, 0.4) for i in range(60)]
        pool, tie = n.make_pool(cands)
        self.assertEqual(len(pool), 50)
        self.assertEqual([doc for doc, _ in pool[:3]], [3, 5, 7])
        self.assertTrue(tie)  # ranks 50 and 51 both score 0.4
        cands = [(i, 1.0 - i / 100) for i in range(64)]
        self.assertFalse(n.make_pool(cands)[1])
        self.assertFalse(n.make_pool(cands[:50])[1])

    def test_make_pool_rejects_negative_ids(self):
        with self.assertRaises(ValueError):
            n.make_pool([(1, 0.5), (-1, 0.4)])

    def test_selection_vector(self):
        world = n.World("s2", ITEM, 1)
        self.assertEqual(n.select(EXAMPLE_POOL, 0.5, world), [101, 205, 47])
        self.assertEqual(n.select(EXAMPLE_POOL, 2.0, world), [101, 205, 512])

    def test_sigma_zero_and_tiny_sigma(self):
        self.assertEqual(n.select(EXAMPLE_POOL, 0.0, None), [101, 205, 330])
        self.assertEqual(n.select(EXAMPLE_POOL, 1e-9, n.World("s2", ITEM, 1)), [101, 205, 330])

    def test_selection_is_reproducible_and_in_pool_order(self):
        order = [doc for doc, _ in EXAMPLE_POOL]
        for rollout in range(5):
            shown = n.select(EXAMPLE_POOL, 3.0, n.World("s2", ITEM, rollout))
            self.assertEqual(shown, n.select(EXAMPLE_POOL, 3.0, n.World("s2", ITEM, rollout)))
            self.assertEqual(shown, sorted(shown, key=order.index))
            self.assertEqual(len(set(shown)), 3)


class CalibrationTest(unittest.TestCase):
    def test_instances_are_capped_by_hash_and_order_independent(self):
        records = []
        for item in range(30):
            records.append({"item": f"nq:{item:016x}", "rollout": 0, "turns": [
                {"t": 1, "action": "search", "pool": [[j, 1.0 - j / 100] for j in range(50)]},
                {"t": 2, "action": "answer", "pool": None},
                {"t": 3, "action": "search", "pool": [[j, 0.5] for j in range(49)]}]})
        full = n.calibration_instances(records)
        self.assertEqual(len(full), 30)
        self.assertEqual([key for key, _ in full], sorted((key for key, _ in full),
                                                          key=lambda key: n.key_hash("cal", key)))
        random.Random(1).shuffle(records)
        capped = n.calibration_instances(records, cap=7)
        self.assertEqual(capped, full[:7])
        self.assertTrue(all(key.endswith("|0|1") for key, _ in capped))

    def test_calibration_converges_on_synthetic_pools(self):
        items = n.build_cal_items(synthetic_instances(200), replicates=4, processes=1)
        result = n.calibrate(lambda sigma: n.overlap_count(items, sigma), len(items), 4)
        self.assertTrue(result["ok"], result["reason"])
        self.assertEqual(result["method"], "bisection")
        self.assertEqual(len(result["trace"]), n.BISECT_ITERS)
        self.assertAlmostEqual(result["O_cnt"] / (3 * 200 * 4), 0.60, delta=0.01)
        self.assertEqual(result["O_cnt"], n.overlap_count(items, result["sigma0"]))
        shares = n.inclusion_by_rank(items, result["sigma0"])
        self.assertEqual(len(shares), 12)
        self.assertAlmostEqual(sum(shares), 3.0, delta=1e-9)
        self.assertAlmostEqual(sum(shares[:3]) / 3, result["O_cnt"] / (3 * 200 * 4), delta=1e-9)

    def test_overlap_count_matches_select(self):
        items = n.build_cal_items(synthetic_instances(10), replicates=3, processes=1)
        for sigma in (0.05, 0.7, 4.0):
            expected = 0
            for (key, pool), item in zip(synthetic_instances(10), items):
                for r in range(3):
                    shown = n.select(pool, sigma, n.World("cal", key, r))
                    expected += len(set(shown) & set(n.det_top(pool)))
            self.assertEqual(n.overlap_count(items, sigma), expected, sigma)

    def test_overlap_ties_go_to_the_smaller_document(self):
        item = n.CalItem([0.0] * 5, [9, 8, 7, 6, 5], [[0.0] * 5])  # all keys equal: documents 5, 6, 7 win
        self.assertEqual(n.overlap_count([item], 1.0), 1)  # only position 2 (document 7) is in the first three

    def test_bracket_check_uses_integer_bounds(self):
        # Q * R = 100: the bracket needs O(0.01) >= 183 and O(10) <= 177
        def counts(low, high):
            return lambda sigma: low if sigma == n.SIGMA_MIN else high if sigma == n.SIGMA_MAX else 180

        self.assertTrue(n.calibrate(counts(183, 177), 25, 4)["ok"])
        self.assertEqual(n.calibrate(counts(182, 177), 25, 4)["reason"], "bracket check failed")
        self.assertEqual(n.calibrate(counts(183, 178), 25, 4)["reason"], "bracket check failed")

    def test_tolerance_boundary(self):
        # |100 O - 180 Q R| <= 3 Q R with Q R = 100 accepts 177 to 183
        for inside, outside in ((183, 184), (177, 176)):
            for value, expected in ((inside, True), (outside, False)):
                def counts(sigma, value=value):
                    return 250 if sigma == n.SIGMA_MIN else 100 if sigma == n.SIGMA_MAX else value

                result = n.calibrate(counts, 25, 4)
                self.assertEqual(result["ok"], expected, value)

    def test_no_instances_fails(self):
        result = n.calibrate(lambda sigma: 0, 0, 16)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["sigma0"])

    def test_equal_scores_fail_the_bracket(self):
        pools = [(f"nq:{i:016x}|0|1", [(1000 * i + j, 0.5) for j in range(12)]) for i in range(40)]
        items = n.build_cal_items(pools, replicates=4, processes=1)
        result = n.calibrate(lambda sigma: n.overlap_count(items, sigma), len(items), 4)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "bracket check failed")

    def test_grid_fallback_takes_the_first_best_point(self):
        chosen, also = n.log_grid(123), n.log_grid(200)

        def counts(sigma):
            if sigma == n.SIGMA_MIN:
                return 290
            if sigma == n.SIGMA_MAX:
                return 20
            if sigma in (chosen, also):
                return 181
            return 250 if sigma < 5 else 100  # bisection ends near 5, far from the target

        result = n.calibrate(counts, 25, 4)
        self.assertTrue(result["ok"])
        self.assertEqual((result["method"], result["sigma0"], result["O_cnt"]), ("grid", chosen, 181))

    def test_grid_fallback_can_fail(self):
        result = n.calibrate(lambda s: 290 if s == n.SIGMA_MIN else 20 if s == n.SIGMA_MAX else 250 if s < 5 else 100,
                             25, 4)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["sigma0"])
        self.assertEqual(result["reason"], "grid fallback outside the tolerance")

    def test_log_grid_vectors(self):
        expected = {0: "0.01", 1: "0.010174193661806049", 100: "0.05623413251903491", 200: "0.31622776601683794",
                    300: "1.7782794100389228", 399: "9.828788730000321", 400: "10.0"}
        for j, value in expected.items():
            self.assertEqual(repr(n.log_grid(j)), value, j)

    def test_processes_agree_with_one_process(self):
        instances = synthetic_instances(24)
        items = n.build_cal_items(instances, replicates=2, processes=1)
        self.assertEqual(n.build_cal_items(instances, replicates=2, processes=2), items)
        with n.CalEvaluator(items, processes=3) as evaluator:
            for sigma in (0.01, 0.1, 0.5, 1.0, 10.0):
                self.assertEqual(evaluator.count(sigma), n.overlap_count(items, sigma), sigma)


if __name__ == "__main__":
    unittest.main()
