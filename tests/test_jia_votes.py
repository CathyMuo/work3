"""jia_test_v1 section 2.6: the majority-vote credit. The core check is exact unbiasedness: for a categorical policy
over a few answers (one right, two wrong, and no answer) with rational probabilities and a group of G = 6 samples,
E[c_i^(k) grad log pi(a_i)] computed by enumerating all G-tuples equals grad Phi_k computed by enumerating all
k-tuples, component by component, as fractions."""

import math
import unittest
from fractions import Fraction
from itertools import product

from work3 import jia_votes
from work3.jia_votes import (credit_table, credits, grpo_advantages, high_share, jia_key, jia_seed, mixed_credits,
                             normalise, signal, vote_key)
from work3.mv_votes import credit

OUTCOMES = ("a", "b", "c", None)  # "a" is right, None is no answer
CORRECT = {"a"}


def tuple_probability(values, pi):
    result = Fraction(1)
    for value in values:
        result *= pi[value]
    return result


def score(value, outcome, pi):
    """d log pi(value) / d theta_outcome for softmax logits theta."""
    return (1 if value == outcome else 0) - pi[outcome]


def grad_phi(k, pi):
    """grad of Phi_k = E[W(a_1..a_k)] over i.i.d. draws, by enumerating every k-tuple."""
    gradient = {outcome: Fraction(0) for outcome in OUTCOMES}
    for values in product(OUTCOMES, repeat=k):
        weight = tuple_probability(values, pi) * credit(list(values), CORRECT)
        if weight:
            for outcome in OUTCOMES:
                gradient[outcome] += weight * sum(score(value, outcome, pi) for value in values)
    return gradient


def expected_credit_scores(k, pi, group, samples):
    """{sample: E[c_sample^(k) grad log pi(a_sample)]} over every G-tuple."""
    expectation = {sample: {outcome: Fraction(0) for outcome in OUTCOMES} for sample in samples}
    for values in product(OUTCOMES, repeat=group):
        probability = tuple_probability(values, pi)
        found = credits(list(values), CORRECT, k)
        for sample in samples:
            if found[sample]:
                for outcome in OUTCOMES:
                    expectation[sample][outcome] += probability * found[sample] * score(values[sample], outcome, pi)
    return expectation


class Unbiased(unittest.TestCase):
    def test_exact_unbiasedness_g6(self):
        for pi in ({"a": Fraction(1, 3), "b": Fraction(1, 3), "c": Fraction(1, 6), None: Fraction(1, 6)},
                   {"a": Fraction(1, 5), "b": Fraction(1, 2), "c": Fraction(1, 5), None: Fraction(1, 10)}):
            for k in (1, 3, 5):
                target = grad_phi(k, pi)
                for sample, found in expected_credit_scores(k, pi, 6, (0, 5)).items():
                    self.assertEqual(found, target, (k, sample))

    def test_mixture_is_unbiased_for_the_mixed_objective(self):
        pi = {"a": Fraction(1, 4), "b": Fraction(1, 2), "c": Fraction(1, 8), None: Fraction(1, 8)}
        target = {outcome: Fraction(0) for outcome in OUTCOMES}
        for k, weight in jia_votes.WEIGHTS:
            for outcome, value in grad_phi(k, pi).items():
                target[outcome] += weight * value
        found = {outcome: Fraction(0) for outcome in OUTCOMES}
        for values in product(OUTCOMES, repeat=6):
            probability = tuple_probability(values, pi)
            value = mixed_credits(list(values), CORRECT)[2]
            for outcome in OUTCOMES:
                found[outcome] += probability * value * score(values[2], outcome, pi)
        self.assertEqual(found, target)


class Credits(unittest.TestCase):
    def test_k1_is_the_leave_one_out_baseline(self):
        keys = ["a", "b", None, "a", "c", "a", "b", "b"]
        rewards = [1 if key in CORRECT else 0 for key in keys]
        found = credits(keys, CORRECT, 1)
        for index, value in enumerate(found):
            others = [rewards[j] for j in range(len(keys)) if j != index]
            self.assertEqual(value, rewards[index] - Fraction(sum(others), len(others)))

    def test_degenerate_groups_are_zero(self):
        for keys in (["a"] * 8, ["b"] * 8, [None] * 8, ["b", "c", "b", None, "c", "b", "c", None]):
            for k in (1, 3, 5):
                self.assertTrue(all(value == 0 for value in credits(keys, CORRECT, k)), (keys, k))
            self.assertEqual(normalise(mixed_credits(keys, CORRECT)), [0.0] * 8)

    def test_credits_sum_to_zero(self):
        keys = ["a", "a", "a", "b", "b", "b", "b", "c"]
        for k in (1, 3, 5):
            self.assertEqual(sum(credits(keys, CORRECT, k)), 0)

    def test_concentrated_wrong_answer_is_penalised_more_at_k5(self):
        keys = ["a", "a", "a", "b", "b", "b", "b", "c"]
        table = credit_table(keys, CORRECT)
        self.assertGreater(table[5][0], 0)
        self.assertLess(table[5][3], table[5][7])  # the concentrated wrong answer gets the lower credit

    def test_k_range(self):
        with self.assertRaises(ValueError):
            credits(["a", "b"], CORRECT, 2)

    def test_k1_normalised_equals_grpo(self):
        keys = ["a", "b", "a", None, "c", "a", "b", "b"]
        rewards = [1 if key in CORRECT else 0 for key in keys]
        mine = normalise(credits(keys, CORRECT, 1), unbiased=True, epsilon=0.0)
        reference = grpo_advantages(rewards, unbiased=True, epsilon=0.0)
        for left, right in zip(mine, reference):
            self.assertAlmostEqual(left, right, places=12)
        mine = normalise(credits(keys, CORRECT, 1), unbiased=False, epsilon=1e-6)
        reference = grpo_advantages(rewards, unbiased=False, epsilon=1e-6)
        for left, right in zip(mine, reference):
            self.assertAlmostEqual(left, right, places=5)  # only the epsilon term differs

    def test_grpo_single_sample_group_follows_verl(self):
        self.assertEqual(grpo_advantages([1.0], epsilon=1e-6), [1.0 / (1.0 + 1e-6)])
        self.assertEqual(normalise([Fraction(0)]), [0.0])

    def test_normalise_std(self):
        values = [Fraction(3), Fraction(-1), Fraction(-1), Fraction(-1)]
        std = math.sqrt(sum((float(v)) ** 2 for v in values) / 3)
        self.assertAlmostEqual(normalise(values, epsilon=0.0)[0], 3 / std)


class Signal(unittest.TestCase):
    def test_signal_counts(self):
        nonzero, mixed, sums = signal(["a", "a", "a", "b", "b", "b", "b", "c"], CORRECT)
        self.assertTrue(nonzero and mixed)
        self.assertEqual(set(sums), {1, 3, 5})
        nonzero, mixed, _ = signal(["a"] * 8, CORRECT)
        self.assertFalse(nonzero or mixed)
        # right answer far ahead: every group of 3 or 5 is won by it whichever sample is swapped
        nonzero, mixed, _ = signal(["a"] * 7 + ["b"], CORRECT)
        self.assertTrue(mixed)
        self.assertFalse(nonzero)

    def test_high_share_weights(self):
        sums = [{1: Fraction(2), 3: Fraction(1), 5: Fraction(1)}]
        weighted, unweighted = high_share(sums)
        self.assertEqual(weighted, Fraction(3, 7))  # (0.3 + 0.3) / (0.4 * 2 + 0.3 + 0.3)
        self.assertEqual(unweighted, Fraction(2, 4))
        self.assertEqual(high_share([]), (None, None))


class Keys(unittest.TestCase):
    def test_vote_key(self):
        self.assertIsNone(vote_key(None))
        self.assertIsNone(vote_key(""))
        self.assertIsNone(vote_key(" the ... "))
        self.assertEqual(vote_key("The Beatles!"), "beatles")

    def test_seeds(self):
        self.assertEqual(len(jia_key("g0", "nq:abc", 0, 1)), 64)
        self.assertEqual(jia_seed("g1"), int(jia_key("g1")[:8], 16))
        self.assertEqual(jia_votes.mc_seed("r", "m", "q", 5), int(jia_key("maj", "r", "m", "q", 5)[:16], 16))
        self.assertEqual(jia_votes.BOOTSTRAP_SEED, 20261209)

    def test_v2_prefix_and_v1_key(self):
        import hashlib

        self.assertEqual(jia_votes.PROTOCOL, "jia_test_v2")
        self.assertEqual(jia_key("x", 1), hashlib.sha256(b"jia_test_v2|x|1").hexdigest())
        self.assertEqual(jia_votes.jia_key_v1("x", 1), hashlib.sha256(b"jia_test_v1|x|1").hexdigest())


if __name__ == "__main__":
    unittest.main()
