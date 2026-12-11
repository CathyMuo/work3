"""sel_diag_v1: keys, sets, the pool, the vote readers, the bootstraps and every gate and verdict (sel_core)."""

import unittest
from fractions import Fraction

from work3 import sel_core
from work3.sel_core import (candidates, choose_lambda, decide, egs_choice, gate_chs_train, gate_g2, gate_main,
                            gate_sa_train, is_triggered, j2_share, j4, mean_and_low, rgv_weight, scaled, select,
                            sel_key, vote_of, weighted_credit)


def rec(rollout, answer, closing=False):
    key = sel_core.normalize_answer(answer) if answer else None
    return {"item": "nq:x", "rollout": rollout, "answer": answer, "key": key or None, "closing_answer": closing}


class KeysAndSets(unittest.TestCase):
    def test_key_prefix_and_seed(self):
        self.assertEqual(sel_key("a", 1), sel_key("a", "1"))
        self.assertNotEqual(sel_key("a"), sel_key("b"))
        self.assertLess(sel_core.sel_seed("x"), 2 ** 32)
        self.assertLess(sel_core.trainer_seed("chs", "chsrl", 1), 2 ** 31)

    def test_select_excludes_dedupes_and_orders(self):
        rows = [{"qkey": f"k{i}", "question": f"q{i}", "golden": ["g"]} for i in range(10)]
        rows.append(dict(rows[0]))
        entries, available = select("t0pp", "nq", rows, {"k1"}, 3)
        self.assertEqual(available, 9)
        order = sorted((row for row in rows[:10] if row["qkey"] != "k1"), key=lambda row: sel_key("t0pp", "nq",
                                                                                                    row["qkey"]))
        self.assertEqual([entry["qkey"] for entry in entries], [row["qkey"] for row in order[:3]])
        with self.assertRaises(sel_core.SetShort):
            select("t0pp", "nq", rows, set(), 20)
        capped, _ = select("mt", "nq", rows, set(), None, 4)
        self.assertEqual(len(capped), 4)


class Pool(unittest.TestCase):
    def test_bottom_rules(self):
        self.assertIsNone(vote_of(rec(0, "Paris", closing=True)))
        self.assertIsNone(vote_of(rec(0, None)))
        self.assertEqual(vote_of(rec(0, "The Paris")), "paris")

    def test_candidates_ties_and_surfaces(self):
        pool = [rec(0, "beta"), rec(1, "Alpha"), rec(2, "alpha"), rec(3, "beta"), rec(4, "gamma"), rec(5, None),
                rec(6, "alpha"), rec(7, "delta")]
        found = candidates(pool)
        self.assertEqual([cand["key"] for cand in found], ["alpha", "beta", "gamma"])
        self.assertEqual(found[0]["surface"], "alpha")  # "alpha" twice beats "Alpha" once
        self.assertIsNone(vote_of(rec(0, "a")))  # an article only: empty after normalisation
        self.assertEqual([cand["rank"] for cand in found], [0, 1, 2])
        tie = [rec(0, "x"), rec(1, "y"), rec(2, "y"), rec(3, "x")] + [rec(i, None) for i in range(4, 8)]
        self.assertEqual([cand["key"] for cand in candidates(tie)], ["x", "y"])

    def test_trigger_boundary(self):
        seven = [rec(i, "alpha") for i in range(7)] + [rec(7, "beta")]
        six = [rec(i, "alpha") for i in range(6)] + [rec(6, "beta"), rec(7, None)]
        self.assertFalse(is_triggered(seven))
        self.assertTrue(is_triggered(six))
        self.assertTrue(is_triggered([rec(i, None) for i in range(8)]))
        self.assertEqual(candidates([rec(i, None) for i in range(8)]), [])


class Votes(unittest.TestCase):
    def test_rgv_weight(self):
        self.assertEqual(rgv_weight("New York City", ["Title\nnew york is big"]), Fraction(2, 3))
        self.assertEqual(rgv_weight("x", []), 0)

    def test_weighted_credit(self):
        self.assertEqual(weighted_credit(["a", "b", None], [1, 1, 5], {"a"}), Fraction(1, 2))
        self.assertIsNone(weighted_credit(["a"], [0], {"a"}))

    def test_scaled_and_mean(self):
        self.assertEqual(scaled(Fraction(1, 8)), 105)
        with self.assertRaises(ValueError):
            scaled(Fraction(1, 11))
        mean, low = mean_and_low([Fraction(1, 2)] * 10, reps=50)
        self.assertEqual(mean, Fraction(1, 2))
        self.assertEqual(low, Fraction(1, 2))


def gate_rows(n_up, n, cells=("v1-nq", "v1-hotpotqa", "v2-nq", "v2-hotpotqa"), pool_same=False):
    rows = []
    for index in range(n):
        up = index < n_up
        rows.append({"cell": cells[index % len(cells)], "maj8": Fraction(7, 8) if up else Fraction(0),
                     "em": {"BOTH": 1 if up else 0, "POOL": (1 if up else 0) if pool_same else 0}})
    return rows


class Gates(unittest.TestCase):
    def test_g2_mean_boundary(self):
        at = gate_g2(gate_rows(24, 100), reps=2000)  # 24 x 1/8 / 100 = 3/100 exactly
        self.assertEqual(at["mean_both_minus_maj8"], Fraction(3, 100))
        self.assertTrue(at["a"])
        below = gate_g2(gate_rows(23, 100), reps=2000)
        self.assertFalse(below["a"])
        self.assertFalse(gate_g2(gate_rows(24, 100, pool_same=True), reps=2000)["b"])

    def test_decision_table(self):
        yes = {"a": True, "b": True, "c": True, "all": True}
        no = {"a": False, "b": False, "c": False, "all": False}
        no_b = {"a": True, "b": False, "c": True, "all": False}
        self.assertEqual(decide(no, yes, no), ("CHS_GO", "G2_ALL"))
        self.assertEqual(decide(no, no_b, yes), ("SA_GO", "POOL_SUFFICES"))
        self.assertEqual(decide(no, no_b, no), ("CHS_GO_NOMECH", "G2_NO_MECHANISM"))
        self.assertEqual(decide(no, no, yes), ("SA_GO", "G3_ALL"))
        self.assertEqual(decide(yes, no, no), ("EGS_GO", "G1_ALL"))
        self.assertEqual(decide(no, no, no), ("SEL_STOP", "NO_GATE"))

    def test_main_gate(self):
        rows = []
        for name in [dataset for dataset, _ in sel_core.MT_DATASETS]:
            for index in range(20):
                rows.append({"dataset": name, "em": {"BOTH": int(index < 8)},
                             "maj8": Fraction(1) if index < 4 else Fraction(0), "rgv8": Fraction(0)})
        gate = gate_main(rows, "BOTH", reps=300)
        self.assertTrue(gate["all"])
        self.assertEqual(gate["macro_minus_maj8"], Fraction(1, 5))
        self.assertEqual(sel_core.main_verdict("chs", True, gate), ("CHS_MAIN_PASS", "M_ALL"))
        self.assertEqual(sel_core.main_verdict("sa", False, None)[0], "UNTESTABLE_MAIN")

    def test_training_gates(self):
        def rows(chsrl, nosearch):
            return [{"dataset": "nq", "em": {"BOTH": 0, **{f"chsrl-{s}": chsrl for s in sel_core.SEEDS},
                                             **{f"nosearch-{s}": nosearch for s in sel_core.SEEDS}}}]
        self.assertEqual(gate_chs_train(rows(1, 0))[1], "CHS_TRAIN_GO")
        self.assertEqual(gate_chs_train(rows(1, 1))[1], "CHS_TRAIN_NOSEARCH")
        self.assertEqual(gate_chs_train(rows(0, 0))[1], "CHS_TRAIN_FAIL")

        def sa_rows(sa, ttrl, init):
            return [{"dataset": "nq", "em": {"init": init, **{f"sa-{s}": sa for s in sel_core.SEEDS},
                                             **{f"ttrl-{s}": ttrl for s in sel_core.SEEDS}}}]
        self.assertEqual(gate_sa_train(sa_rows(1, 0, 0))[1], "SA_TRAIN_GO")
        self.assertEqual(gate_sa_train(sa_rows(1, 1, 0))[1], "SA_TRAIN_NOADV")
        self.assertEqual(gate_sa_train(sa_rows(0, 0, 0))[1], "SA_TRAIN_FAIL")


class Readings(unittest.TestCase):
    def test_j2_and_j4(self):
        keys = ["w"] * 20 + ["g"] * 8 + [None] * 4 + ["w"] * 20 + ["g"] * 8 + [None] * 4
        found = j2_share({"i": keys}, {"i": ["g"]})
        self.assertEqual((found["flippable"], found["same"]), (1, 1))
        self.assertFalse(found["overturned"])
        self.assertTrue(j4({"U": 5, "I": 5})["overturned"])
        self.assertFalse(j4({"U": 4, "I": 5})["overturned"])

    def test_egs_choice_and_lambda(self):
        cands = [{"key": "a", "votes": 4}, {"key": "b", "votes": 2}]
        self.assertEqual(egs_choice(cands, {"a": [-3.0], "b": [3.0]}, 1)["key"], "b")
        self.assertEqual(egs_choice(cands, {}, 1)["key"], "a")
        self.assertEqual(choose_lambda({Fraction(1, 2): Fraction(1, 3), Fraction(1): Fraction(1, 3),
                                        Fraction(2): Fraction(1, 4)}), Fraction(1, 2))


if __name__ == "__main__":
    unittest.main()
