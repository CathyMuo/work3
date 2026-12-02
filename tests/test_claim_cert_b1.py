import hashlib
import io
import json
import math
import os
import random
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from work3 import claim_cert_b1 as b1
from work3 import claim_cert_stats as b0
from work3.claim_cert_b1_stats import (AUDIT_CELLS, COST, UNIFORM, VERDICTS, YES_NO, aggregate, apply_policy,
                                       audit_cell, combinations, decide, escalate, fit_escalation, ideal_gain,
                                       judge_calibration, judge_errors, part_of, preaudit_readout, random_reference,
                                       readings, review_items, run_split, split_of, tie_order, uniform_reference,
                                       wilson)
from work3.claim_cert_diag import BUNDLE, BUNDLE_LIMIT, unpack

DEPTHS = (1, 3, 5, 10, 20)
FORBIDDEN = ("tpr", "retention", "threshold", "gain", "ideal", "fdr", "kept", "certif", "premise", "g1", "polic",
             "reference")


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def world(n, seed, hits, known, fooled, halluc, base=0.5, misread=0.04, absent=(-2.2, -3.0)):
    """Synthetic claims (adapted from the pre-freeze rehearsal of the protocol, section 15): the supporting or refuting
    passage sits within the top k with probability hits[k]; pN is high when the evidence is not yet read."""
    rng = random.Random(seed)
    claims = []
    for index in range(n):
        real = rng.random() < base
        draw = rng.random()
        rank = next((k for k, hit in zip(DEPTHS, hits) if draw < hit), math.inf)
        knows = rng.random() < known
        z, z0 = rng.gauss(0, 1), rng.gauss(0, 1)
        u_misread, u_fooled, u_halluc = rng.random(), rng.random(), rng.random()
        scores = {"c0": sigmoid(((3.5 if real else -3.5) if knows else (0.6 if real else -0.2)) + 1.2 * z0)}
        for k in DEPTHS:
            jitter = 0.5 * rng.gauss(0, 1)
            if rank <= k:
                value = ((-2.0 if u_misread < misread else 4.5) if real else
                         (3.5 if u_fooled < fooled else -5.0)) + 1.5 * z + jitter
            elif u_halluc < halluc:
                value = 3.0 + 1.5 * z + jitter
            else:
                value = (absent[0] if real else absent[1]) + 1.2 * z + jitter
            scores[f"c{k}"] = sigmoid(value)
        pn = {f"n{k}": sigmoid((-2.0 if rank <= k else 2.0) + rng.gauss(0, 1)) for k in (1, 3)}
        claims.append({"key": f"w{seed}:{index}", "truth": real, "scores": scores, "pn": pn, "judge": False})
    return claims


_WORLD = None


def _init(claims):
    global _WORLD
    _WORLD = claims


def _split(repeat):
    return run_split(_WORLD, repeat, alphas=(0.1,))


def verdict_of(claims, splits=8):
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), initializer=_init,
                             initargs=(claims,)) as pool:
        results = list(pool.map(_split, range(splits)))
    return decide({"ok": True}, True, readings(aggregate(results, alphas=(0.1,))), None)["verdict"]


def reading(premise1=True, g1=False, premise2=True, top=0.0, mixing=False):
    return {"premise1": {"pass": premise1}, "premise2": {"pass": premise2}, "g1_pass": g1, "top_mean_gain": top,
            "mixing": mixing}


class References(unittest.TestCase):
    POINTS = [(1, 0.1), (3, 0.2), (5, 0.6), (10, 0.7), (20, 0.8)]

    def test_uniform_reference_steps_and_interpolation(self):
        for cost, value in self.POINTS:
            self.assertAlmostEqual(uniform_reference(self.POINTS, cost), value)
        self.assertAlmostEqual(uniform_reference(self.POINTS, 4), 0.4)
        self.assertAlmostEqual(uniform_reference(self.POINTS, 7.5), 0.65)
        # a deeper configuration that keeps less is raised to the best at its cost or below
        dip = [(1, 0.3), (3, 0.2), (5, 0.5), (10, 0.4), (20, 0.9)]
        self.assertAlmostEqual(uniform_reference(dip, 3), 0.3)
        self.assertAlmostEqual(uniform_reference(dip, 2), 0.3)
        self.assertAlmostEqual(uniform_reference(dip, 10), 0.5)
        self.assertAlmostEqual(uniform_reference(dip, 15), 0.7)
        self.assertAlmostEqual(uniform_reference(dip, 25), 0.9)

    def test_random_reference_bounds_uniform(self):
        self.assertAlmostEqual(random_reference(self.POINTS, 3), 0.35)  # mix of c1 and c5 beats c3
        self.assertGreater(random_reference(self.POINTS, 3), uniform_reference(self.POINTS, 3))
        concave = [(1, 0.5), (3, 0.7), (5, 0.8), (10, 0.9), (20, 0.95)]
        generator = random.Random(2)
        for _ in range(300):
            cost = generator.uniform(1, 20)
            points = [(price, generator.random()) for price in (1, 3, 5, 10, 20)]
            self.assertGreaterEqual(random_reference(points, cost) + 1e-12, uniform_reference(points, cost))
            self.assertAlmostEqual(random_reference(concave, cost), uniform_reference(concave, cost))

    def test_ideal_gain_hand_example(self):
        # test split: 10 claims, 8 true. c1 certifies 4 true claims; 2 more are certified by c20 only.
        test = []
        for index in range(10):
            truth = index < 8
            c1 = 0.9 if index < 4 else 0.1
            c20 = 0.9 if index < 6 else 0.1
            test.append({"truth": truth, "scores": {"c1": c1, "c3": 0.1, "c5": 0.1, "c10": 0.1, "c20": c20}})
        uniform = {key: {"threshold": 0.5} for key in UNIFORM}
        points = [(1, 0.5), (3, 0.5), (5, 0.5), (10, 0.5), (20, 0.75)]
        best = ideal_gain(test, uniform, 3, points)
        # c1 -> c20 at T = 3: budget 0.1 of 10 claims = 1 claim; retention (4 + 1) / 8; cost 1 + 0.1 * 20 = 3
        self.assertEqual((best["first"], best["second"]), ("c1", "c20"))
        self.assertAlmostEqual(best["retention"], 5 / 8)
        self.assertAlmostEqual(best["cost"], 3.0)
        self.assertAlmostEqual(best["ideal"], 5 / 8 - 0.5)
        # at T = 10 the two rescuable claims cost only 0.2 of the budget
        wide = ideal_gain(test, uniform, 10, points)
        self.assertAlmostEqual(wide["escalated"], 0.2)
        self.assertAlmostEqual(wide["ideal"], 6 / 8 - uniform_reference(points, 1 + 0.2 * 20))
        self.assertIsNone(ideal_gain([row for row in test if not row["truth"]], uniform, 3, points))


class Rules(unittest.TestCase):
    def test_near_and_below_match_the_first_experiment(self):
        generator = random.Random(4)
        stage1 = [generator.random() for _ in range(800)]
        truth = [score > 0.6 for score in stage1]
        for rule in ("near", "below"):
            for fraction in (0.1, 0.4, 1.0):
                mine = fit_escalation(rule, stage1, [0.0] * 800, truth, 0.1, fraction)
                theirs = b0.fit_rule(stage1, truth, 0.1, fraction, rule)
                self.assertEqual(mine, theirs)
                self.assertEqual([escalate(mine, score, 0.0) for score in stage1],
                                 [b0.escalated(score, theirs) for score in stage1])

    def test_nei_escalates_the_highest_pn_with_the_tuned_cut(self):
        tune = [index / 100 for index in range(100)]
        fitted = fit_escalation("nei", [0.5] * 100, tune, [True] * 100, 0.1, 0.25)
        self.assertAlmostEqual(fitted["cut"], 0.75)  # the 25th largest of 0.00 .. 0.99
        self.assertEqual(sum(escalate(fitted, 0.5, value) for value in tune), 25)
        other = [0.74, 0.75, 0.9, 0.1]
        self.assertEqual([escalate(fitted, 0.5, value) for value in other], [False, True, True, False])
        everything = fit_escalation("nei", [0.5] * 10, [0.3] * 10, [True] * 10, 0.1, 1.0)
        self.assertTrue(all(escalate(everything, 0.5, 0.3) for _ in range(10)))

    def test_combinations_and_skipped_targets(self):
        self.assertEqual([(a, b) for a, b, _ in combinations(3)], [("c1", "c5"), ("c1", "c10"), ("c1", "c20")])
        self.assertEqual(len(combinations(5)), 6)
        self.assertEqual(combinations(1), [])
        self.assertAlmostEqual(dict(((a, b), f) for a, b, f in combinations(10))[("c1", "c5")], 1.0)
        claims = world(1200, 3, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01)
        result = run_split(claims, 0, alphas=(0.1,), targets=(1, 3))
        self.assertEqual(result["adaptive"]["0.1"]["1"], {"status": "no_combination"})
        self.assertEqual(result["adaptive"]["0.1"]["3"]["status"], "ok")
        self.assertEqual(result["adaptive"]["0.1"]["3"]["first"], "c1")
        rows = aggregate([result], alphas=(0.1,), targets=(1, 3))
        self.assertEqual(rows["targets"][0]["skipped"], {"no_combination": 1})
        self.assertEqual(set(readings(rows)["g1"]), {"3"})

    def test_split_fractions_and_prefix(self):
        counts = {"tune": 0, "calib": 0, "test": 0}
        for index in range(20000):
            counts[split_of(f"dev:dev_{index}", 0)] += 1
        self.assertAlmostEqual(counts["tune"] / 20000, 0.25, delta=0.02)
        self.assertAlmostEqual(counts["test"] / 20000, 0.5, delta=0.02)
        digest = hashlib.sha256(b"claim_cert_b1_v1:split:3:dev:dev_7").hexdigest()
        value = int(digest[:8], 16) / 2 ** 32
        self.assertEqual(split_of("dev:dev_7", 3), "tune" if value < 0.25 else "calib" if value < 0.5 else "test")

    def test_run_split_shapes_and_costs(self):
        claims = world(3000, 5, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01)
        result = run_split(claims, 1)
        for alpha in ("0.05", "0.1", "0.2"):
            self.assertEqual(set(result["uniform"][alpha]), set(YES_NO))
            for target in (3, 5, 10):
                cell = result["adaptive"][alpha][str(target)]
                self.assertEqual(cell["status"], "ok")
                self.assertAlmostEqual(cell["cost"], COST[cell["first"]] + cell["escalated"] * COST[cell["second"]])
                self.assertLessEqual(cell["cost_distinct"], cell["cost"] + 1e-12)
                self.assertGreaterEqual(cell["reference_random"] + 1e-12, cell["reference_uniform"])
                self.assertAlmostEqual(cell["gain"] - cell["gain_random"],
                                       cell["reference_random"] - cell["reference_uniform"])
        without = run_split(claims, 1, nei=False, alphas=(0.1,))
        self.assertTrue(all(cell["rule"] != "nei" for cell in without["adaptive"]["0.1"].values()))


def tied_sample(n, seed, prefix="t"):
    """Stage-1 scores with large blocks of exactly 0 and exactly 1 (as when Yes or No is missing from the top 20),
    and pN with a block of exactly 0."""
    rng = random.Random(seed)
    rows = []
    for index in range(n):
        draw = rng.random()
        score = 0.0 if draw < 0.5 else 1.0 if draw < 0.8 else rng.uniform(0.02, 0.98)
        truth = rng.random() < (0.97 if score == 1.0 else 0.03 if score == 0.0 else score)
        pn = 0.0 if rng.random() < 0.5 else rng.random()
        rows.append({"key": f"{prefix}{seed}:{index}", "score": score, "truth": truth, "pn": pn})
    return rows


def flags_of(fitted, rows, repeat=None):
    return [escalate(fitted, row["score"], row["pn"], None if repeat is None else tie_order(repeat, row["key"]))
            for row in rows]


def fit_on(rows, rule, fraction, repeat=None):
    ties = None if repeat is None else [tie_order(repeat, row["key"]) for row in rows]
    return fit_escalation(rule, [row["score"] for row in rows], [row["pn"] for row in rows],
                          [row["truth"] for row in rows], 0.1, fraction, ties)


class TieOrder(unittest.TestCase):
    """Amendment 3: exactly ceil(fraction * n) tuning claims per rule; equal keys ordered by a per-split hash."""

    def test_without_repeated_scores_the_amended_rules_equal_the_earlier_form(self):
        generator = random.Random(11)
        tune = [{"key": f"u:{index}", "score": generator.random(), "truth": generator.random() < 0.6,
                 "pn": generator.random()} for index in range(1500)]
        other = [{"key": f"v:{index}", "score": generator.random(), "truth": True, "pn": generator.random()}
                 for index in range(1500)]
        for rule in ("near", "below", "nei"):
            for fraction in (0.1, 0.4, 1.0):
                old, new = fit_on(tune, rule, fraction), fit_on(tune, rule, fraction, repeat=2)
                self.assertEqual(flags_of(old, tune), flags_of(new, tune, 2), (rule, fraction))
                self.assertEqual(flags_of(old, other), flags_of(new, other, 2), (rule, fraction))

    def test_ties_escalate_exactly_the_protocol_share(self):
        tune, fresh = tied_sample(2000, 1), tied_sample(20000, 2, prefix="f")
        for rule, fraction in (("near", 0.3), ("below", 0.3), ("nei", 0.7), ("near", 0.05), ("nei", 0.2)):
            new = fit_on(tune, rule, fraction, repeat=0)
            taken = sum(flags_of(new, tune, 0))
            if rule == "below":
                room = sum(1 for row in tune if escalate({**new, "order": (math.inf, "")}, row["score"], 0.0))
                self.assertEqual(taken, min(room, math.ceil(fraction * len(tune) - 1e-9)))
            else:
                self.assertEqual(taken, math.ceil(fraction * len(tune) - 1e-9), (rule, fraction))
            share = sum(flags_of(new, fresh, 0)) / len(fresh)
            self.assertAlmostEqual(share, taken / len(tune), delta=0.03, msg=(rule, fraction))
        # the earlier form escalates the whole block the width lands on
        for rule, fraction in (("near", 0.3), ("below", 0.3), ("nei", 0.7)):
            old = fit_on(tune, rule, fraction)
            self.assertGreater(sum(flags_of(old, tune)) / len(tune), fraction + 0.15, rule)

    def test_below_stays_under_the_centre_and_takes_all_when_short(self):
        tune = tied_sample(1000, 3)
        fitted = fit_on(tune, "below", 1.0, repeat=0)
        flags = flags_of(fitted, tune, 0)
        below = [logit_of(row["score"]) < fitted["centre"] for row in tune]
        self.assertEqual(flags, below)
        nothing = fit_escalation("below", [1.0] * 50, [0.0] * 50, [True] * 50, 0.1, 0.5,
                                 [tie_order(0, f"k{index}") for index in range(50)])
        self.assertIsNone(nothing["order"])
        self.assertFalse(escalate(nothing, 0.0, 0.0, "0"))

    def test_order_ignores_row_order_and_changes_with_the_split(self):
        tune = tied_sample(1500, 4)
        shuffled = list(tune)
        random.Random(5).shuffle(shuffled)
        for rule in ("near", "below", "nei"):
            first = fit_on(tune, rule, 0.3, repeat=7)
            again = fit_on(shuffled, rule, 0.3, repeat=7)
            self.assertEqual(first, again)
        one = {row["key"] for row, flag in zip(tune, flags_of(fit_on(tune, "nei", 0.7, repeat=0), tune, 0)) if flag}
        two = {row["key"] for row, flag in zip(tune, flags_of(fit_on(tune, "nei", 0.7, repeat=1), tune, 1)) if flag}
        self.assertEqual(len(one), len(two))
        self.assertNotEqual(one, two)
        self.assertEqual(tie_order(3, "a:b"), hashlib.sha256(b"claim_cert_b1:tie:3:a:b").hexdigest())

    def test_policy_uses_the_tie_hashes(self):
        rows = [{"key": f"p:{index}", "scores": {"c1": 0.0 if index % 2 else 1.0, "c5": 0.5}, "pn": {"n1": 0.0}}
                for index in range(400)]
        ties = {row["key"]: tie_order(0, row["key"]) for row in rows}
        fitted = fit_escalation("nei", [row["scores"]["c1"] for row in rows], [0.0] * 400, [True] * 400, 0.1, 0.25,
                                [ties[row["key"]] for row in rows])
        scores, flags, cost = apply_policy(rows, "c1", "c5", fitted, ties)
        self.assertEqual(sum(flags), 100)
        self.assertAlmostEqual(cost, 1 + 0.25 * 5)
        self.assertEqual(sum(score == 0.5 for score in scores), 100)

    def test_groups_move_together_and_plain_claims_keep_their_split(self):
        claims = [{"key": f"g:{index}", "group": f"hpqa:{index // 3}"} for index in range(3000)]
        for repeat in (0, 9, 49):
            for start in range(0, 3000, 3):
                self.assertEqual(len({part_of(claim, repeat) for claim in claims[start:start + 3]}), 1)
            self.assertEqual(part_of({"key": "fever_dev:dev_7"}, repeat), split_of("fever_dev:dev_7", repeat))
            self.assertEqual(part_of({"key": "x:1", "group": None}, repeat), split_of("x:1", repeat))
        data = world(1200, 8, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01)
        grouped = [{**claim, "group": f"hpqa:{index // 4}"} for index, claim in enumerate(data)]
        result = run_split(grouped, 2, alphas=(0.1,))
        expected = {name: sum(part_of(claim, 2) == name for claim in grouped) for name in ("tune", "calib", "test")}
        self.assertEqual(result["sizes"], expected)
        self.assertTrue(all(size % 4 == 0 for size in expected.values()))

    def test_run_split_without_ties_is_unchanged_and_with_ties_keeps_the_budget(self):
        smooth = world(2000, 6, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01)
        self.assertEqual(run_split(smooth, 4, alphas=(0.1,)), run_split(smooth, 4, alphas=(0.1,), tie_break=False))
        tied = []
        for claim in world(4000, 7, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01):
            scores = {key: 0.0 if value < 0.05 else 1.0 if value > 0.95 else value
                      for key, value in claim["scores"].items()}
            tied.append({**claim, "scores": scores, "pn": {key: 0.0 if value < 0.3 else value
                                                           for key, value in claim["pn"].items()}})
        nominal = {target: {(a, b): f for a, b, f in combinations(target)} for target in (3, 5, 10)}
        for repeat in (0, 1):
            result = run_split(tied, repeat, alphas=(0.1, 0.2))
            for alpha in ("0.1", "0.2"):
                for target in (3, 5, 10):
                    cell = result["adaptive"][alpha][str(target)]
                    share = nominal[target][(cell["first"], cell["second"])]
                    self.assertLessEqual(cell["escalated"], share + 0.06, (repeat, alpha, target, cell["rule"]))


def logit_of(score):
    return b0.logit(score)


class Decision(unittest.TestCase):
    def test_every_row_of_the_table(self):
        valid = {"a": True}
        self.assertEqual(decide({"a": False}, True, reading(), reading())["row"], 1)
        self.assertEqual(decide(valid, False, reading(), reading())["verdict"], "UNTESTABLE_LABELS")
        self.assertEqual(decide(valid, True, reading(premise1=False), reading(premise1=False))["verdict"],
                         "UNTESTABLE_UNCERTIFIABLE")
        self.assertEqual(decide(valid, True, reading(premise1=False), None)["row"], 4)
        self.assertEqual(decide(valid, True, reading(g1=True), reading())["verdict"], "GO")
        self.assertEqual(decide(valid, True, reading(premise2=False), reading())["verdict"], "UNTESTABLE_NO_HEADROOM")
        self.assertEqual(decide(valid, True, reading(top=0.05), reading())["verdict"], "NO-GO_NEAR")
        self.assertEqual(decide(valid, True, reading(top=0.0499), reading())["verdict"], "NO-GO")
        self.assertEqual(decide(valid, True, reading(top=None), reading())["verdict"], "NO-GO")
        self.assertEqual(sorted(VERDICTS.values()), [1, 2, 4, 5, 6, 7, 8])

    def test_fallback_to_the_secondary_arm(self):
        valid = {"a": True}
        result = decide(valid, True, reading(premise1=False), reading(g1=True))
        self.assertEqual((result["verdict"], result["row"], result["arm"]), ("GO", 5, "secondary"))
        self.assertTrue(result["fallback"] and result["flags"]["verifier_dependent"])
        result = decide(valid, True, reading(premise1=False), reading(premise2=False))
        self.assertEqual((result["verdict"], result["arm"]), ("UNTESTABLE_NO_HEADROOM", "secondary"))

    def test_flags(self):
        valid = {"a": True}
        for primary in (reading(top=0.07), reading(top=0.0)):
            result = decide(valid, True, primary, reading(g1=True))
            self.assertTrue(result["flags"]["verifier_dependent"])
        self.assertFalse(decide(valid, True, reading(g1=True), reading(g1=True))["flags"]["verifier_dependent"])
        self.assertFalse(decide(valid, True, reading(top=0.07), reading())["flags"]["verifier_dependent"])
        self.assertTrue(decide(valid, True, reading(mixing=True, top=0.12), reading())["flags"]["gain_from_mixing"])

    def test_frozen_lines_in_readings(self):
        def aggregated(certified, positive, gain, gain_random=0.05, fdr=0.09, ideal=0.2, tpr=0.5):
            uniform = {key: {"tpr": 0.01, "fdr": 0.0, "kept": 0.01, "certified": 50} for key in YES_NO}
            uniform["c20"] = {"tpr": tpr, "fdr": 0.05, "kept": 0.4, "certified": certified}
            row = {"alpha": 0.1, "target": 5, "splits": 50, "evaluated": 50, "mean_gain": gain,
                   "mean_gain_random": gain_random, "adaptive_fdr": fdr, "positive_splits": positive,
                   "mean_ideal": ideal}
            return {"splits": 50, "uniform": {"0.1": uniform}, "targets": [row]}

        self.assertTrue(readings(aggregated(45, 40, 0.10))["premise1"]["pass"])
        self.assertFalse(readings(aggregated(44, 40, 0.10))["premise1"]["pass"])
        self.assertFalse(readings(aggregated(45, 40, 0.10, tpr=0.049))["premise1"]["pass"])
        self.assertTrue(readings(aggregated(45, 40, 0.10))["g1_pass"])
        self.assertFalse(readings(aggregated(45, 39, 0.10))["g1_pass"])
        self.assertFalse(readings(aggregated(45, 40, 0.0999))["g1_pass"])
        self.assertFalse(readings(aggregated(45, 40, 0.10, gain_random=0.0299))["g1_pass"])
        self.assertFalse(readings(aggregated(45, 40, 0.10, fdr=0.1001))["g1_pass"])
        self.assertTrue(readings(aggregated(45, 40, 0.10, gain_random=0.01))["mixing"])
        self.assertFalse(readings(aggregated(45, 40, 0.10, ideal=0.0999))["premise2"]["pass"])
        self.assertEqual(readings(aggregated(45, 40, 0.10))["premise1"]["best_uniform"], "c20")


class Worlds(unittest.TestCase):
    """Synthetic worlds that read as each verdict of the table (not a prediction of any dataset)."""

    def test_each_world_reads_as_designed(self):
        flat = (0.62, 0.75, 0.80, 0.85, 0.89)
        cases = [
            ("GO", world(6000, 17, (0.80, 0.80, 0.80, 0.81, 0.99), 0.0, 0.03, 0.0, absent=(-3.0, -3.0))),
            ("NO-GO", world(6000, 12, flat, 0.45, 0.03, 0.01)),
            ("NO-GO_NEAR", world(6000, 13, (0.70, 0.72, 0.74, 0.85, 0.95), 0.45, 0.03, 0.01)),
            ("UNTESTABLE_NO_HEADROOM", world(6000, 11, (0.86, 0.90, 0.91, 0.92, 0.93), 0.45, 0.03, 0.01)),
            ("UNTESTABLE_UNCERTIFIABLE", world(6000, 16, flat, 0.20, 0.30, 0.10)),
        ]
        for expected, claims in cases:
            with self.subTest(expected=expected):
                self.assertEqual(verdict_of(claims), expected)


class Judge(unittest.TestCase):
    def test_errors_by_closed_book_layer(self):
        generator = random.Random(8)
        rows = []
        for _ in range(4000):
            truth = generator.random() < 0.5
            believed = generator.random() < 0.5
            judge = generator.random() < (0.9 if truth else (0.3 if believed else 0.05))
            rows.append({"truth": truth, "judge": judge, "judge_c0": 0.8 if believed else 0.2,
                         "primary_c0": generator.random()})
        result = judge_errors(rows)
        layer = result["by_closed_book"]["judge_c0"]["fp"]
        self.assertAlmostEqual(layer["gap"], layer["believed"] - layer["doubted"])
        self.assertGreater(layer["ci95"][0], 0.15)
        self.assertLess(layer["ci95"][0], layer["gap"])
        self.assertGreater(layer["ci95"][1], layer["gap"])
        self.assertLess(abs(result["by_closed_book"]["primary_c0"]["fp"]["gap"]), 0.06)
        self.assertAlmostEqual(result["fn"], 1 - sum(r["judge"] for r in rows if r["truth"]) /
                               sum(r["truth"] for r in rows))
        self.assertEqual(result["n"]["false"] + result["n"]["true"], 4000)
        empty = judge_errors([{"truth": True, "judge": True, "judge_c0": 0.9, "primary_c0": 0.9}])
        self.assertIsNone(empty["by_closed_book"]["judge_c0"]["fn"]["ci95"])

    def test_judge_label_calibration_shape(self):
        claims = world(2000, 6, (0.62, 0.75, 0.80, 0.85, 0.89), 0.45, 0.03, 0.01)
        for claim in claims:
            claim["judge"] = claim["scores"]["c20"] >= 0.5
        splits = [run_split(claims, repeat, "judge") for repeat in range(2)]
        table = judge_calibration(splits)
        self.assertEqual(set(table), {"0.05", "0.1", "0.2"})
        self.assertEqual(set(table["0.1"]), set(UNIFORM) | {"adaptive_3", "adaptive_5", "adaptive_10"})
        cell = table["0.1"]["c20"]
        self.assertAlmostEqual(cell["ratio"], cell["fdr"] / 0.1)


class PreAudit(unittest.TestCase):
    @staticmethod
    def key_rows(cells):
        rows, item = [], 1
        for cell, size in cells:
            for _ in range(size):
                rows.append({"item": item, "cell": cell})
                item += 1
        return rows

    def labels(self, rows, choices_by_cell):
        result, cursor = {}, {cell: 0 for cell in choices_by_cell}
        for row in rows:
            cell = row["cell"]
            result[row["item"]] = choices_by_cell[cell][cursor[cell]]
            cursor[cell] += 1
        return result

    def test_floor_formula_and_flags(self):
        rows = self.key_rows(AUDIT_CELLS)
        choices = self.labels(rows, {"A": [1] * 30 + [3] * 10 + [2] * 18 + [4, 5], "B": [1] * 20,
                                     "C": [2] * 15 + [1] * 5, "D": [1] * 18 + [2] * 2})
        result = preaudit_readout(choices, rows, 0.5, 0.9, 0.1)
        self.assertAlmostEqual(result["F"], 0.1)
        self.assertEqual(result["L_A_counts"], [40, 58])
        self.assertAlmostEqual(result["label_noise_floor"], 0.1 * 40 / 58)
        self.assertEqual(result["decision"], "FAIL")
        self.assertTrue(result["flags"]["low_alpha_limited"])
        self.assertAlmostEqual(result["L_A_strict"], 30 / 58)
        self.assertEqual(result["choice_5"], 1)
        self.assertEqual(result["E_B_counts"], [0, 20])
        passing = preaudit_readout(choices, rows, 0.5, 0.9, 0.05)
        self.assertEqual(passing["decision"], "PASS")
        low, high = passing["floor_wilson95"]
        self.assertEqual(passing["flags"]["label_boundary"], (low <= 0.05) != (high <= 0.05))

    def test_boundary_flag_and_least_favourable_default(self):
        rows = self.key_rows(AUDIT_CELLS)
        choices = self.labels(rows, {"A": [1] * 40 + [2] * 20, "B": [2] * 20, "C": [2] * 20, "D": [1] * 20})
        # F = 0.0682: floor 0.045 at L_A = 2/3, the Wilson ends straddle 0.05
        result = preaudit_readout(choices, rows, 0.5, 0.9, 0.066)
        self.assertEqual(result["decision"], "PASS")
        self.assertTrue(result["flags"]["label_boundary"])
        none_countable = self.labels(rows, {"A": [4] * 60, "B": [2] * 20, "C": [2] * 20, "D": [1] * 20})
        result = preaudit_readout(none_countable, rows, 0.5, 0.9, 0.04)
        self.assertEqual(result["L_A"], 1.0)
        self.assertAlmostEqual(result["label_noise_floor"], result["F"])

    def test_consistency_failure_pauses(self):
        rows = self.key_rows(AUDIT_CELLS)
        choices = self.labels(rows, {"A": [2] * 60, "B": [2] * 20, "C": [1] * 20, "D": [1] * 20})
        result = preaudit_readout(choices, rows, 0.5, 0.9, 0.01)
        self.assertEqual((result["decision"], result["consistency"]), ("PAUSE", {"C": False, "D": True}))

    def test_wilson_and_review_items(self):
        low, high = wilson(54, 59)
        self.assertAlmostEqual(low, 0.816, places=3)
        self.assertAlmostEqual(high, 0.963, places=3)
        items = review_items()
        self.assertEqual(len(set(items)), 20)
        self.assertTrue(all(1 <= item <= 120 for item in items))
        self.assertEqual(items, sorted(random.Random(20261201).sample(range(1, 121), 20)))
        self.assertEqual([audit_cell(t, j) for t, j in ((False, True), (True, False), (False, False), (True, True))],
                         ["A", "B", "C", "D"])


# ----------------------------------------------------------------------------- the entry without GPUs

SMALL_RULES = {"formal_min": 200, "train_only_per_class": 150, "pilot_per_class": 150, "pilot_per_class_from_dev": 100,
               "base_rate_low": 0.30, "base_rate_high": 0.80, "floor_claims": 100, "floor_per_class": 20}


def fever_folder(root):
    """A FEVER-shaped folder: dev 320 lines, train 900 lines, a few duplicates and one opposite-label pair."""
    folder = Path(root) / "fever"
    folder.mkdir(parents=True)
    generator = random.Random(1)
    for split, size in (("dev", 320), ("train", 900)):
        lines = []
        for index in range(size):
            label = "SUPPORTS" if generator.random() < 0.5 else "REFUTES"
            text = f"Entity {split} {index} has property {index % 7}."
            if index % 50 == 7:
                text = f"Entity {split} {index - 1} has property {(index - 1) % 7}."
            lines.append(json.dumps({"id": f"{split}_{index}", "question": text,
                                     "golden_answers": [label] * (1 + index % 3)}))
        (folder / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(root)


def frozen_for(root):
    check, _ = b1.load_sets(root, rules=SMALL_RULES)
    found = check["found"]
    return {"dataset": "fever", "files": found["files"], "status": found["status"],
            **{name: found[name] for name in ("formal", "pilot", "reserve")}}


class FakeBackend:
    """Synthetic search and scores; records which calls were made."""

    def __init__(self):
        self.calls = []

    def search(self, claims):
        self.calls.append("search")
        return [[index * 20 + rank for rank in range(20)] for index in range(len(claims))]

    def verify(self, claims, arm):
        self.calls.append(arm)
        rows = {}
        for claim in claims:
            generator = random.Random(f"{arm}:{claim['key']}")
            sign = 1.0 if claim["truth"] else -1.0
            strength = {key: 0.3 if key == "c0" else 0.5 + 0.4 * DEPTHS.index(int(key[1:])) for key in YES_NO}
            scores = {key: sigmoid(sign * strength[key] + generator.gauss(0, 1.2)) for key in YES_NO}
            pn = {"n1": generator.random(), "n3": generator.random()}
            rows[claim["key"]] = {"key": claim["key"], "scores": scores, "pn": pn,
                                  "choice": {key: [0.4, 0.3, 0.3] for key in pn},
                                  "parsed": {key: True for key in list(scores) + list(pn)}, "tokens": {}}
        return rows, {"truncated_prompts": 0, "groups": ["0"]}

    def passages(self, docs):
        self.calls.append("passages")
        return {doc: f'"Title {doc} Café"\nPassage   text\tof document {doc}. ' + "word " * 200 for doc in docs}


def fake_setup(backend, model="m1"):
    def setup(directory, stages, deadline):
        return backend, {"model_sha256": {"verifier": {"w": model}, "judge": {"w": "j"}, "e5": {"w": "e"}},
                         "models": {"verifier": "Qwen3-4B", "judge": "Qwen3-32B", "e5": "e5-base-v2"},
                         "corpus_range_sha256": "c" * 64, "versions": {"vllm": "x"}, "judge_tp": 2,
                         "batching": {"gpu_memory": 0.92}, "gpus": 4, "index_shards": ["shard-0.json"]}
    return setup


def keys_in(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys_in(item)


def json_values(name, data):
    text = data.decode("utf-8")
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return [json.loads(text)]


class Entry(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.data = fever_folder(self.root / "datasets")
        self.frozen = frozen_for(self.data)
        self.env = mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.root / "runs")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.folder.cleanup()

    def pilot(self, backend=None, run_id="claim-cert-b1-pilot1"):
        with redirect_stderr(io.StringIO()):
            return b1.execute("pilot", run_id, fake_setup(backend or FakeBackend()), self.data, frozen=self.frozen,
                              rules=SMALL_RULES)

    def test_frozen_inventory_constants(self):
        self.assertEqual(b1.FROZEN["formal"]["claims"], b1.FROZEN["formal"]["true"] + b1.FROZEN["formal"]["false"])
        self.assertEqual(b1.FROZEN["reserve"]["claims"] + b1.FROZEN["pilot"]["claims"], 97695)
        check, claims = b1.load_sets(self.data, self.frozen, SMALL_RULES)
        self.assertTrue(check["matches"])
        self.assertEqual(len(claims["pilot"]), 300)
        self.assertEqual(sum(claim["truth"] for claim in claims["pilot"]), 150)
        self.assertFalse(set(c["key"] for c in claims["pilot"]) & set(c["key"] for c in claims["formal"]))
        self.assertFalse(b1.load_sets(self.data, b1.FROZEN, SMALL_RULES)[0]["matches"])

    def test_code_fingerprint(self):
        fingerprint, files = b1.code_fingerprint()
        self.assertEqual(list(files), sorted(b1.CODE_FILES))
        self.assertTrue(b1.HEX64.fullmatch(fingerprint))
        self.assertNotIn("research/protocols/claim_cert_b1_preaudit.json", files)
        self.assertTrue(all(path.startswith(("work3/", "scripts/")) for path in files))

    def test_pilot_end_to_end_without_readings(self):
        backend = FakeBackend()
        line, code = self.pilot(backend)
        self.assertEqual((code, line["verdict"]), (0, "PASS"), line)
        self.assertEqual(backend.calls, ["search", "primary", "secondary", "passages"])
        self.assertEqual(set(line["checks"]), {"data_matches_inventory", "search_filled", "primary_parsed",
                                               "judge_parsed", "primary_auc", "analysis_dry_run", "audit_exported",
                                               "bundles_within_limit"})
        self.assertEqual(len(line["bundles"]), 3)
        self.assertFalse(any(word in key.lower() for key in keys_in(line) for word in FORBIDDEN))
        run_dir = self.root / "runs" / "claim-cert-b1-pilot1"
        sections = {}
        for bundle in line["bundles"]:
            self.assertLessEqual(bundle["bytes"], BUNDLE_LIMIT)
            raw = Path(bundle["path"]).read_bytes()
            self.assertTrue(raw.isascii())
            self.assertEqual(hashlib.sha256(raw).hexdigest(), bundle["sha256"])
            out = self.root / "unpacked" / Path(bundle["path"]).stem
            result = unpack(bundle["path"], out)
            self.assertTrue(result["ok"], result)
            self.assertTrue(all(row["sha256_ok"] for row in result["sections"]))
            for row in result["sections"]:
                data = Path(row["written"]).read_bytes()
                sections[row["path"]] = data
                for value in json_values(row["path"], data):
                    self.assertFalse([key for key in keys_in(value) if any(word in key.lower() for word in FORBIDDEN)])
            for key in result["header"]:
                self.assertFalse(any(word in key.lower() for word in FORBIDDEN))
        self.assertEqual(result["last_section"], "audit/audit_key.jsonl")
        self.assertEqual(list(sections)[2:], ["pilot_summary.json", "inputs.json", "audit/audit_checksums.jsonl",
                                              "audit/audit_key.jsonl"])
        for path in run_dir.rglob("*.json*"):  # nothing in the run directory carries a reading either
            for value in json_values(path.name, path.read_bytes()):
                self.assertFalse([k for k in keys_in(value) if any(word in k.lower() for word in FORBIDDEN)], path)
        samples = [line for name in ("audit_samples_1.jsonl", "audit_samples_2.jsonl")
                   for line in sections[name].decode("ascii").splitlines()]
        checksums = json_values("x.jsonl", sections["audit/audit_checksums.jsonl"])
        key_rows = json_values("x.jsonl", sections["audit/audit_key.jsonl"])
        self.assertEqual(len(samples), len(checksums))
        self.assertEqual(len(samples), len(key_rows))
        self.assertEqual([hashlib.sha256(text.encode("ascii")).hexdigest() for text in samples],
                         [row["sha256"] for row in checksums])
        items = [json.loads(text) for text in samples]
        self.assertEqual([item["item"] for item in items], list(range(1, len(items) + 1)))
        self.assertTrue(all(set(item) == {"item", "claim", "passages"} for item in items))
        self.assertTrue(all(len(item["passages"]) == 5 and len(item["passages"][0]["text"]) <= 600 for item in items))
        self.assertIn("Café", items[0]["passages"][0]["title"])
        self.assertNotIn("  ", items[0]["passages"][0]["text"])
        summary = json.loads(sections["pilot_summary.json"])
        cells = summary["cells"]
        self.assertEqual(sum(cells["pool"].values()), 300)
        for cell, size in AUDIT_CELLS:
            self.assertEqual(cells["sampled"][cell], min(size, cells["pool"][cell]))
        self.assertEqual(sum(row["cell"] == "A" for row in key_rows), cells["sampled"]["A"])
        self.assertEqual(summary["provenance"]["code_fingerprint"], b1.code_fingerprint()[0])
        self.assertIn("label_true", summary["judge_accept_share"])
        audit = (self.root / "audit.md")
        with redirect_stdout(io.StringIO()):
            b1.main(["render", "--samples", str(self.root / "unpacked" / "audit_samples_1" / "audit_samples_1.jsonl"),
                     str(self.root / "unpacked" / "audit_samples_2" / "audit_samples_2.jsonl"), "--out", str(audit)])
        text = audit.read_text(encoding="utf-8")
        self.assertIn("## 第 1 条", text)
        self.assertIn("Café", text)
        self.assertNotIn("truth", text)

    def test_data_mismatch_stops_before_any_model(self):
        backend = FakeBackend()
        frozen = json.loads(json.dumps(self.frozen))
        frozen["pilot"]["keys_sha256"] = "0" * 64
        with redirect_stderr(io.StringIO()):
            line, code = b1.execute("pilot", "claim-cert-b1-pilot2", fake_setup(backend), self.data, frozen=frozen,
                                    rules=SMALL_RULES)
        self.assertEqual((code, line["verdict"]), (3, "INCOMPLETE"))
        self.assertIn("frozen inventory", line["error"])
        self.assertEqual(backend.calls, [])
        run_dir = self.root / "runs" / "claim-cert-b1-pilot2"
        self.assertTrue((run_dir / "incomplete.json").is_file())
        self.assertFalse(json.loads((run_dir / "data_check.json").read_text())["fields"]["pilot"])

    def run_args(self, pilot="claim-cert-b1-pilot1", run_id="claim-cert-b1-run1"):
        return ["run", "--id", run_id, "--pilot-run", pilot, "--data-root", str(self.data), "--corpus", "c",
                "--verifier", "v", "--judge", "j", "--e5", "e", "--index-root", "i"]

    def refused(self, record):
        with mock.patch.object(b1, "PREAUDIT", record), redirect_stdout(io.StringIO()) as output:
            code = b1.main(self.run_args())
        return code, json.loads(output.getvalue().strip().splitlines()[-1])

    def preaudit(self, pilot="claim-cert-b1-pilot1"):
        """Blind labels for the exported items, then the pre-audit record of the home side."""
        bundle = self.root / "runs" / pilot / BUNDLE
        out = self.root / "unpacked-diag"
        self.assertTrue(unpack(bundle, out)["ok"])
        key_rows = json_values("x.jsonl", (out / "audit" / "audit_key.jsonl").read_bytes())
        labels = self.root / "labels.jsonl"
        labels.write_text("".join(json.dumps({"item": row["item"], "choice": 1 if row["truth"] else 2}) + "\n"
                                  for row in key_rows), encoding="utf-8")
        record_path = self.root / "claim_cert_b1_preaudit.json"
        with redirect_stdout(io.StringIO()):
            code = b1.main(["preaudit", "--labels", str(labels), "--key", str(out / "audit" / "audit_key.jsonl"),
                            "--summary", str(out / "pilot_summary.json"), "--pilot-run", pilot,
                            "--out", str(record_path)])
        self.assertEqual(code, 0)
        return record_path

    def test_run_refuses_without_pilot_or_record(self):
        missing = self.root / "none.json"
        code, line = self.refused(missing)
        self.assertEqual((code, line["verdict"]), (2, "REFUSED"))
        self.assertIn("no pilot summary", line["error"])
        self.assertEqual(self.pilot()[1], 0)
        code, line = self.refused(missing)
        self.assertEqual((code, line["verdict"]), (2, "REFUSED"))
        self.assertIn("no pre-audit record", line["error"])
        record_path = self.preaudit()
        record = json.loads(record_path.read_text())
        record["pilot"]["code_fingerprint"] = "f" * 64
        record_path.write_text(json.dumps(record))
        code, line = self.refused(record_path)
        self.assertEqual(code, 2)
        self.assertIn("pilot.code_fingerprint", line["error"])
        record["pilot"]["code_fingerprint"], record["decision"] = b1.code_fingerprint()[0], "FAIL"
        record_path.write_text(json.dumps(record))
        self.assertIn("decision", self.refused(record_path)[1]["error"])
        self.assertFalse((self.root / "runs" / "claim-cert-b1-run1").exists())

    def test_formal_run_end_to_end(self):
        self.assertEqual(self.pilot()[1], 0)
        record_path = self.preaudit()
        record = json.loads(record_path.read_text())
        self.assertEqual(record["decision"], "PASS")
        self.assertEqual(record["pilot"]["code_fingerprint"], b1.code_fingerprint()[0])
        preaudit = b1.read_preaudit(record_path, "claim-cert-b1-pilot1", b1.code_fingerprint()[0])
        with redirect_stderr(io.StringIO()):
            line, code = b1.execute("run", "claim-cert-b1-run1", fake_setup(FakeBackend()), self.data,
                                    "claim-cert-b1-pilot1", preaudit, frozen=self.frozen, rules=SMALL_RULES, splits=4)
        self.assertEqual(code, 0, line)
        self.assertIn(line["verdict"], VERDICTS)
        self.assertTrue(all(line["validity"].values()))
        result = unpack(line["bundle"]["path"], self.root / "unpacked-run")
        self.assertTrue(result["ok"])
        self.assertEqual([row["path"] for row in result["sections"]], ["run_summary.json", "inputs.json"])
        self.assertTrue(Path(line["bundle"]["path"]).read_bytes().isascii())
        summary = json.loads((self.root / "unpacked-run" / "run_summary.json").read_text())
        self.assertEqual(summary["verdict"], summary["decision"]["verdict"])
        self.assertEqual(set(summary["analysis"]["arms"]), {"primary", "secondary"})
        self.assertEqual(summary["analysis"]["splits"], 4)
        self.assertEqual(summary["preaudit"]["sha256"], hashlib.sha256(record_path.read_bytes()).hexdigest())
        self.assertEqual(set(summary["decision"]["flags"]), {"verifier_dependent", "gain_from_mixing",
                                                             "label_boundary", "low_alpha_limited"})
        self.assertIn("by_closed_book", summary["analysis"]["judge"]["errors"])
        self.assertIn("calibration", summary["analysis"]["judge"])
        report = b1.render_summary(summary)
        self.assertIn("判官读数", report)
        self.assertIn("前提一", report)

    def test_run_stops_when_models_differ_from_the_pilot(self):
        self.assertEqual(self.pilot()[1], 0)
        preaudit = b1.read_preaudit(self.preaudit(), "claim-cert-b1-pilot1", b1.code_fingerprint()[0])
        backend = FakeBackend()
        with redirect_stderr(io.StringIO()):
            line, code = b1.execute("run", "claim-cert-b1-run2", fake_setup(backend, model="m2"), self.data,
                                    "claim-cert-b1-pilot1", preaudit, frozen=self.frozen, rules=SMALL_RULES, splits=2)
        self.assertEqual((code, line["verdict"]), (3, "INCOMPLETE"))
        self.assertIn("model_sha256", line["error"])
        self.assertEqual(backend.calls, [])


if __name__ == "__main__":
    unittest.main()
