"""jia_test_v1 sections 2.3 to 2.5: the three question sets, the episode loop and its seeds, the per-question readings
and the integer forms of the G0 and G1 gates (with the c = 6 and 7 boundary of the flippable set)."""

import unittest
from fractions import Fraction

from work3 import jia_g0
from work3.jia_g0 import (Sizes, build_sets, g0_gates, g0_verdict, g1_gates, g1_verdict, group_records,
                          paired_low, parse_holds, question_readings, set_sha256)
from work3.jia_votes import jia_key, jia_seed
from work3.mv_core import StageFailed
from work3.rspo_text import INVALID_MESSAGE


def rows(name, kind, count, start=0):
    return [{"question": f"q {name} {kind} {index}", "golden": [f"Gold {index}"],
             "qkey": jia_key("t", name, kind, index)} for index in range(start, start + count)]


class Sets(unittest.TestCase):
    def setUp(self):
        self.sizes = Sizes(per_set=20)
        self.eval_rows = {name: rows(name, "eval", 60) for name, _, _ in jia_g0.DATASETS}
        self.train_rows = {name: rows(name, "train", 30) for name, _, _ in jia_g0.DATASETS}

    def test_sizes_order_and_disjointness(self):
        sets, counts = build_sets(self.eval_rows, self.train_rows, self.sizes)
        self.assertEqual({label: len(entries) for label, entries in sets.items()}, {"e0": 40, "t0": 40, "v1": 40})
        for name, _, _ in jia_g0.DATASETS:
            e0 = [entry for entry in sets["e0"] if entry["dataset"] == name]
            v1 = [entry for entry in sets["v1"] if entry["dataset"] == name]
            self.assertFalse({entry["qkey"] for entry in e0} & {entry["qkey"] for entry in v1})
            expected = sorted(self.eval_rows[name], key=lambda row: jia_key("g0", name, row["qkey"]))[:20]
            self.assertEqual([entry["qkey"] for entry in e0], [row["qkey"] for row in expected])
            self.assertEqual(counts[name]["v1"], 20)
        self.assertTrue(all(entry["question"].endswith("?") for entry in sets["e0"]))

    def test_hash_depends_on_order(self):
        sets, _ = build_sets(self.eval_rows, self.train_rows, self.sizes)
        again, _ = build_sets(self.eval_rows, self.train_rows, self.sizes)
        self.assertEqual(set_sha256("v1", sets["v1"]), set_sha256("v1", again["v1"]))
        self.assertNotEqual(set_sha256("v1", sets["v1"]), set_sha256("v1", list(reversed(sets["v1"]))))

    def test_short_set_raises(self):
        short = {name: rows(name, "train", 5) for name, _, _ in jia_g0.DATASETS}
        with self.assertRaises(ValueError):
            build_sets(self.eval_rows, short, self.sizes)


class Backend:
    """A scripted backend: an invalid turn, a search, then an answer (or never an answer)."""

    def __init__(self, never_answer=False):
        self.never_answer = never_answer
        self.seen = []

    def encode(self, text):
        return [ord(character) % 250 + 1 for character in text]

    def encode_prompt(self, content):
        return self.encode(content)

    def generate(self, active, t, seeds, limits):
        self.seen += [(traj.item, traj.rollout, t, seed) for traj, seed in zip(active, seeds)]
        if t == 1:
            return [("thinking only", 3, "stop", None)] * len(active)
        if t == 2:
            return [("<search> who </search>", 5, "stop", "</search>")] * len(active)
        if self.never_answer:
            return [("<search> again </search>", 5, "length" if t == 5 else "stop", None)] * len(active)
        return [("<answer> The Gold 1 </answer>", 6, "stop", "</answer>")] * len(active)

    def retrieve(self, queries):
        return {query: ([(7, 0.9), (8, 0.8), (9, 0.7), (10, 0.6)], False) for query in queries}

    def contents_of(self, doc):
        return f'"T{doc}"\ntext {doc}'


class Episodes(unittest.TestCase):
    entry = {"item": "nq:00000000000000aa", "dataset": "nq", "question": "q?", "golden": ["Gold 1"], "qkey": "aa"}

    def test_contract_seeds_and_record(self):
        backend = Backend()
        records = jia_g0.process_unit("g1eval", [self.entry], 2, True, backend)
        self.assertEqual(len(records), 3)
        greedy = [row for row in records if row["greedy"]]
        self.assertEqual([row["rollout"] for row in greedy], [-1])
        for item, rollout, turn, seed in backend.seen:
            self.assertEqual(seed, None if rollout == -1 else jia_seed("g1eval", item, rollout, turn))
        row = records[0]
        self.assertEqual((row["key"], row["em"], row["n_search"], row["n_invalid"]), ("gold 1", 1, 1, 1))
        self.assertTrue(row["finished"] and row["done"])
        self.assertNotIn("text", row["turns"][0])

    def test_turn_limit_without_answer(self):
        backend = Backend(never_answer=True)
        records = jia_g0.process_unit("g0", [self.entry], 1, False, backend)
        row = records[0]
        self.assertEqual(len(row["turns"]), jia_g0.LAST_TURN)
        self.assertEqual((row["answer"], row["key"], row["em"]), (None, None, 0))
        self.assertFalse(row["finished"])  # the last generation hit the token cap
        self.assertEqual((row["n_invalid"], row["n_search"]), (1, 3))  # the fifth turn is never executed
        self.assertTrue(INVALID_MESSAGE.strip().startswith("My previous action is invalid"))


class Readings(unittest.TestCase):
    entry = {"item": "nq:1", "dataset": "nq", "golden": ["Right"]}

    def keys(self, right, top, scatter):
        return ["right"] * right + ["wrong"] * top + [f"w{index}" for index in range(scatter)]

    def test_flippable_boundary_c6_c7(self):
        def flippable(right, top):
            keys = self.keys(right, top, 64 - right - top)
            return question_readings(self.entry, keys, (1,), "run", "m", 10)["flippable"]

        self.assertFalse(flippable(6, 7))  # 10 * 6 = 60 < 64
        self.assertTrue(flippable(7, 8))
        self.assertFalse(flippable(7, 7))  # c < m fails
        self.assertFalse(flippable(30, 20))

    def test_exact_and_monte_carlo_maj(self):
        keys = self.keys(7, 8, 49)
        row = question_readings(self.entry, keys, (1, 4, 16, 64), "run", "m", 200)
        self.assertEqual(row["maj"][1], Fraction(7, 64))
        self.assertEqual(row["maj"][64], 0)
        self.assertEqual(row["pass"][64], 1)
        self.assertTrue(0 <= row["maj"][16] <= 1)
        self.assertEqual(row["kappa"], Fraction(8, 57))

    def test_group_records_requires_every_trajectory(self):
        entries = [{"item": "a"}, {"item": "b"}]
        records = [{"item": item, "rollout": rollout, "key": "x"} for item in "ab" for rollout in range(2)]
        self.assertEqual(group_records(entries, records, 2)["a"]["keys"], ["x", "x"])
        with self.assertRaises(StageFailed):
            group_records(entries, records[:-1], 2)
        with self.assertRaises(StageFailed):
            group_records(entries, records + records[:1], 2)
        with self.assertRaises(StageFailed):
            group_records(entries, records, 2, greedy=True)


class Gates(unittest.TestCase):
    def test_g0_integer_forms(self):
        n = 2000
        good = g0_gates(120, 80, n, Fraction(30, 100), Fraction(22, 100), 200, 2000)
        self.assertTrue(all(gate["holds"] for gate in good.values()))
        self.assertFalse(g0_gates(119, 80, n, Fraction(30, 100), Fraction(22, 100), 200, 2000)["i_flippable"]["holds"])
        self.assertFalse(g0_gates(120, 79, n, Fraction(30, 100), Fraction(22, 100), 200, 2000)["i_flippable"]["holds"])
        self.assertFalse(g0_gates(120, 80, n, Fraction(30, 100), Fraction(2201, 10000), 200,
                                  2000)["ii_selection_gap"]["holds"])
        self.assertFalse(g0_gates(120, 80, n, Fraction(30, 100), Fraction(22, 100), 199,
                                  2000)["iii_signal_density"]["holds"])

    def test_g0_verdict_rows(self):
        good = g0_gates(120, 80, 2000, Fraction(1, 2), Fraction(0), 200, 2000)
        bad = g0_gates(10, 5, 2000, Fraction(1, 2), Fraction(0), 200, 2000)
        self.assertEqual(g0_verdict(True, good)[0], "PASS_G0")
        self.assertEqual(g0_verdict(True, bad)[0], "FAIL_G0")
        self.assertEqual(g0_verdict(False, good)[0], "UNTESTABLE_G0")
        self.assertTrue(parse_holds(98, 100))
        self.assertFalse(parse_holds(97, 100))
        self.assertFalse(parse_holds(0, 0))

    def test_g1_integer_forms_and_rows(self):
        n = 2000
        exact = Fraction(30)  # 0.015 * 2000
        gates = g1_gates(exact, Fraction(1, 10**6), 1000, 980, n)
        self.assertTrue(gates["i_maj"]["holds"] and gates["ii_greedy"]["holds"])
        self.assertEqual(g1_verdict(True, gates, exact, n)[0], "PASS_G1")
        self.assertFalse(g1_gates(exact, Fraction(0), 1000, 1000, n)["i_maj"]["holds"])
        self.assertFalse(g1_gates(exact - Fraction(1, 10**6), Fraction(1), 1000, 1000, n)["i_maj"]["holds"])
        self.assertFalse(g1_gates(exact, Fraction(1), 1000, 979, n)["ii_greedy"]["holds"])
        weak = Fraction(10)  # 0.5 * 2000 / 100
        self.assertEqual(g1_verdict(True, g1_gates(weak, Fraction(1), 1000, 1000, n), weak, n)[0], "WEAK_G1")
        below = weak - Fraction(1, 10**6)
        self.assertEqual(g1_verdict(True, g1_gates(below, Fraction(1), 1000, 1000, n), below, n)[0], "FAIL_G1")
        self.assertEqual(g1_verdict(True, g1_gates(weak, Fraction(1), 1000, 979, n), weak, n)[0], "FAIL_G1")
        self.assertEqual(g1_verdict(True, g1_gates(exact, Fraction(0), 1000, 1000, n), exact, n)[0], "FAIL_G1")
        self.assertEqual(g1_verdict(False, gates, exact, n)[0], "INVALID_G1")

    def test_paired_low(self):
        self.assertEqual(paired_low([Fraction(1, 3)] * 10, 200), Fraction(1, 3))
        low = paired_low([Fraction(1, 60), Fraction(-1, 4000), Fraction(0)] * 30, 500)
        self.assertIsInstance(low, Fraction)
        self.assertLess(low, Fraction(1, 60))


if __name__ == "__main__":
    unittest.main()
