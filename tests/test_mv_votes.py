"""mv_diag_v1: plurality credit with ties, Pass@k, Maj@k, kappa, the bootstrap positions and the pairwise AUC."""

import math
import random
import unittest
from fractions import Fraction
from itertools import combinations

from work3 import mv_votes as v


def brute_maj(keys, correct, k):
    subsets = list(combinations(range(len(keys)), k))
    return sum((v.credit([keys[i] for i in subset], correct) for subset in subsets), Fraction(0)) / len(subsets)


def brute_pass(keys, correct, k):
    subsets = list(combinations(range(len(keys)), k))
    return Fraction(sum(any(keys[i] in correct for i in subset) for subset in subsets), len(subsets))


class Credit(unittest.TestCase):
    def test_plurality_and_ties(self):
        self.assertEqual(v.credit(["a", "a", "b"], {"a"}), 1)
        self.assertEqual(v.credit(["a", "b", "b"], {"a"}), 0)
        self.assertEqual(v.credit(["a", "b"], {"a"}), Fraction(1, 2))
        self.assertEqual(v.credit(["a", "b", "c"], {"a"}), Fraction(1, 3))

    def test_none_never_votes(self):
        self.assertEqual(v.credit([None, None, "a"], {"a"}), 1)
        self.assertEqual(v.credit([None, None], {"a"}), 0)
        self.assertEqual(v.credit([None, "b", None, "a"], {"a"}), Fraction(1, 2))

    def test_two_correct_keys_tied(self):
        # ties split evenly: each tied key wins with probability 1/t, so two correct keys of three tied give 2/3
        self.assertEqual(v.credit(["usa", "united states", "canada"], {"usa", "united states"}), Fraction(2, 3))

    def test_counts(self):
        keys = ["a", "b", "b", None, "c", "b", "a"]
        self.assertEqual(v.n_correct(keys, {"a"}), 2)
        self.assertEqual(v.top_wrong(keys, {"a"}), 3)
        self.assertEqual(v.top_wrong(["a", None], {"a"}), 0)


class PassAndMaj(unittest.TestCase):
    def test_pass_formula_matches_enumeration(self):
        generator = random.Random(1)
        for _ in range(50):
            n = generator.randint(3, 8)
            keys = [generator.choice(["a", "b", "c", None]) for _ in range(n)]
            c = v.n_correct(keys, {"a"})
            for k in range(1, n + 1):
                self.assertEqual(v.pass_at_k(n, c, k), brute_pass(keys, {"a"}, k))

    def test_exact_maj_matches_enumeration(self):
        generator = random.Random(2)
        for _ in range(40):
            n = generator.randint(3, 7)
            keys = [generator.choice(["a", "b", "c", None]) for _ in range(n)]
            for k in range(1, n + 1):
                self.assertEqual(v.maj_exact(keys, {"a"}, k), brute_maj(keys, {"a"}, k))

    def test_monte_carlo_close_and_deterministic(self):
        keys = ["a"] * 5 + ["b"] * 7 + ["c"] * 4
        exact = float(brute_maj(keys, {"a"}, 5))
        first = v.maj_monte_carlo(keys, {"a"}, 5, 123, 4000)
        self.assertEqual(first, v.maj_monte_carlo(keys, {"a"}, 5, 123, 4000))
        self.assertLess(abs(float(first) - exact), 0.03)
        self.assertEqual(v.maj_monte_carlo(keys, {"a"}, len(keys), 9), v.credit(keys, {"a"}))
        self.assertIsInstance(first, Fraction)

    def test_mc_seed_follows_section_1_3(self):
        self.assertEqual(v.mc_seed("v384", "rl", "q1", 16), int(v.mv_key("maj", "v384", "rl", "q1", 16)[:16], 16))
        self.assertEqual(v.mv_key("a", 1), __import__("hashlib").sha256(b"mv_diag_v1|a|1").hexdigest())
        self.assertEqual(v.mv_seed("t1", "base", "q"), int(v.mv_key("t1", "base", "q")[:8], 16))

    def test_bad_k(self):
        with self.assertRaises(ValueError):
            v.pass_at_k(4, 1, 5)
        with self.assertRaises(ValueError):
            v.maj_exact(["a"], {"a"}, 2)


class Others(unittest.TestCase):
    def test_kappa(self):
        self.assertEqual(v.kappa(64, 10, 20), Fraction(20, 54))
        self.assertIsNone(v.kappa(5, 4, 1))

    def test_median(self):
        self.assertEqual(v.median([3, 1, 2]), 2)
        self.assertEqual(v.median([Fraction(1), Fraction(2)]), Fraction(3, 2))
        self.assertIsNone(v.median([]))

    def test_bootstrap_positions(self):
        counts = v.bootstrap_counts([1, 0, 0, 1, 0], replicates=10000, seed=5)
        self.assertEqual(len(counts), 10000)
        self.assertEqual(counts, sorted(counts))
        low, high = v.bootstrap_interval([1, 0, 0, 1, 0], replicates=10000, seed=5)
        self.assertEqual((low, high), (counts[250], counts[9749]))
        self.assertEqual(v.bootstrap_interval([1] * 7), (7, 7))

    def test_pairwise_auc(self):
        self.assertEqual(v.pairwise_auc([0.9, 0.8], [0.1, 0.2]), 1)
        self.assertEqual(v.pairwise_auc([0.5], [0.5]), Fraction(1, 2))
        self.assertEqual(v.pairwise_auc([0.2, 0.6], [0.4]), Fraction(1, 2))
        self.assertIsNone(v.pairwise_auc([], [0.3]))
        generator = random.Random(3)
        good = [generator.random() for _ in range(9)]
        bad = [generator.random() for _ in range(7)]
        brute = sum(Fraction(1) if g > b else Fraction(1, 2) if g == b else Fraction(0) for g in good for b in bad)
        self.assertEqual(v.pairwise_auc(good, bad), brute / 63)

    def test_number(self):
        self.assertEqual(v.number(Fraction(1, 3)), {"value": round(1 / 3, 6), "exact": "1/3"})
        self.assertEqual(v.number(3), 3)
        self.assertTrue(math.isclose(v.number(0.1234567), 0.123457))


if __name__ == "__main__":
    unittest.main()
