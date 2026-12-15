"""reach_diag_v1: keys, sets, counts, every integer gate, the states and the decision table (reach_core)."""

import unittest
from dataclasses import replace

from work3 import reach_core as rc
from work3 import sel_core
from work3.reach_diag import Sizes

SIZES = Sizes()


def counts(**values):
    base = {"n_ME": 1000, "n1": 200, "Q1": 100, "A": 70, "n_p": 30, "A_p": 30, "B_p": 0, "Q_E": 160, "n0": 100,
            "V": 60}
    base.update(values)
    return base


def rows(dataset, count, prefix="q"):
    return [{"qkey": f"{prefix}{dataset}{index:05d}", "question": f"Q {index}", "golden": [f"g {index}"]}
            for index in range(count)]


class Keys(unittest.TestCase):
    def test_key_and_seed(self):
        self.assertEqual(rc.reach_key("a", 1), rc.reach_key("a", "1"))
        self.assertNotEqual(rc.reach_key("a"), rc.reach_key("b"))
        self.assertEqual(rc.reach_seed("x"), int(rc.reach_key("x")[:8], 16))
        self.assertEqual(rc.GPU_SEED, 20261215)
        self.assertEqual(rc.sample_id("d1", "nq:x", 3), "d1|nq:x|3")


class Sets(unittest.TestCase):
    def test_new_sets_disjoint_and_excluding(self):
        train = {"nq": rows("nq", 300), "hotpotqa": rows("hotpotqa", 300)}
        p_rows = {"hotpotqa": rows("hotpotqa", 60, "dev"), "2wikimultihopqa": rows("2wiki", 60, "dev")}
        x_train = {row["qkey"] for row in train["nq"][:50]}
        eval_exclude = {p_rows["hotpotqa"][0]["qkey"]}
        sizes = replace(SIZES, d1_per_set=20, d3_per_set=30, d2_per_set=40, p_per_set=20)
        sets, found = rc.new_sets(train, p_rows, x_train, eval_exclude, set(), sizes)
        keys = {label: {entry["qkey"] for entry in entries} for label, entries in sets.items()}
        self.assertEqual({label: len(entries) for label, entries in sets.items()}, {"d1": 40, "d3": 60, "d2": 80,
                                                                                   "p": 40})
        for one, two in (("d1", "d3"), ("d1", "d2"), ("d3", "d2")):
            self.assertFalse(keys[one] & keys[two])
        self.assertFalse(keys["d1"] & x_train)
        self.assertNotIn(p_rows["hotpotqa"][0]["qkey"], keys["p"])
        self.assertEqual([entry["dataset"] for entry in sets["d1"]][:20], ["nq"] * 20)
        self.assertEqual(found["d1"]["nq"]["available"], 250)
        with self.assertRaises(rc.SetShort):
            rc.new_sets(train, p_rows, x_train, eval_exclude, set(), replace(sizes, d2_per_set=400))
        # P never holds a question of the training files
        _, _ = rc.new_sets(train, p_rows, x_train, eval_exclude, {p_rows["hotpotqa"][1]["qkey"]}, sizes)
        sets, _ = rc.new_sets(train, p_rows, x_train, eval_exclude, {p_rows["hotpotqa"][1]["qkey"]}, sizes)
        self.assertNotIn(p_rows["hotpotqa"][1]["qkey"], {entry["qkey"] for entry in sets["p"]})

    def test_select_orders_by_key(self):
        found, available = rc.select("d1", "nq", rows("nq", 10) + rows("nq", 1), {"qnq00001"}, 3)
        self.assertEqual(available, 9)
        order = sorted((f"qnq{index:05d}" for index in range(10) if index != 1),
                       key=lambda qkey: rc.reach_key("d1", "nq", qkey))
        self.assertEqual([entry["qkey"] for entry in found], order[:3])

    def test_d1m(self):
        found, record = rc.d1m_set(rows("musique", 20), {"qmusique00000"}, [{"qkey": "qmusique00001"}], 5)
        self.assertEqual(len(found), 5)
        self.assertFalse({"qmusique00000", "qmusique00001"} & {entry["qkey"] for entry in found})
        self.assertEqual(record["musique"]["available"], 18)


class StageOneGates(unittest.TestCase):
    def states(self, **values):
        return rc.stage1_states(rc.stage1_gates(counts(**values), SIZES))

    def test_boundaries(self):
        self.assertEqual(self.states(), ("H_S1_PASS", "E_S1_PASS"))  # every gate exactly at its threshold
        self.assertEqual(self.states(n1=199)[0], "H_FAIL_P1")  # 5*199 < 1000
        self.assertEqual(self.states(Q1=99)[0], "H_FAIL_P1")
        self.assertEqual(self.states(A=69)[0], "H_UNREAD")  # 20*69 < 7*200
        self.assertEqual(self.states(n_p=29, A_p=29)[0], "H_UNREAD")  # n_p >= 30
        self.assertEqual(self.states(n_p=40, A_p=6, B_p=0)[0], "H_S1_PASS")  # 20*6 >= 3*40
        self.assertEqual(self.states(n_p=40, A_p=5, B_p=0)[0], "H_UNREAD")
        self.assertEqual(self.states(Q_E=159)[1], "E_FAIL_P1")
        self.assertEqual(self.states(V=59)[1], "E_FAIL_P2")  # 5*59 < 3*100
        self.assertEqual(self.states(Q1=99, A=0)[0], "H_FAIL_P1")  # H-P1 decides before H-P2

    def test_conclusion(self):
        self.assertEqual(rc.stage1_conclusion("H_S1_PASS", "E_FAIL_P1"), (rc.STAGE1_PASS, ["HQR"]))
        self.assertEqual(rc.stage1_conclusion("H_UNREAD", "E_FAIL_P2"), ("REACH_STOP", []))

    def test_descriptive_eligible(self):
        self.assertTrue(rc.descriptive_eligible(counts(Q1=50), SIZES))
        self.assertFalse(rc.descriptive_eligible(counts(Q1=49), SIZES))

    def test_counts_on_d1(self):
        entries = [{"item": "nq:a", "dataset": "nq", "question": "q", "golden": ["Paris"]}]
        hit = {"t": 1, "action": "search", "shown": [1], "hit": True, "hit_strict": True, "text": ""}
        miss = {"t": 1, "action": "search", "shown": [1], "hit": False, "hit_strict": False, "text": ""}
        records = [{"item": "nq:a", "rollout": r, "answer": "Lyon", "em": 0, "turns": [miss]} for r in range(3)]
        records += [{"item": "nq:a", "rollout": 3, "answer": "Lyon", "em": 0, "turns": [hit]},
                    {"item": "nq:a", "rollout": 4, "answer": None, "em": 0, "turns": [miss]}]
        verify = {("nq:a", 0): {"r1": True}, ("nq:a", 1): {"r1": True}, ("nq:a", 2): {"r1": False}}
        cont = {"d1|nq:a|0|hqr": {"em": [0, 1]}, "d1|nq:a|0|pla": {"em": [0, 0]}, "d1|nq:a|1|hqr": {"em": [0, 0]},
                "d1|nq:a|3|r0": {"outs": [{"passed": False}, {"passed": True}]}}
        found = rc.stage1_counts(entries, records, verify, cont, SIZES)
        self.assertEqual({key: found[key] for key in ("n_ME", "n1", "Q1", "A", "n_p", "A_p", "B_p", "Q_E", "n0",
                                                      "V")},
                         {"n_ME": 3, "n1": 2, "Q1": 1, "A": 1, "n_p": 1, "A_p": 1, "B_p": 0, "Q_E": 1, "n0": 1,
                          "V": 1})


class Candidates(unittest.TestCase):
    ROW = {"star": {"e": "A", "q": "A", "template": 2, "source": "think"},
           "cands": [{"e": "A", "source": "think", "q1": "A", "q2": "A r", "r1": True, "r2": True, "len1": 5,
                      "len2": 6},
                     {"e": "B", "source": "title", "q1": "B", "q2": "B r", "r1": False, "r2": False, "len1": 5,
                      "len2": 6},
                     {"e": "C", "source": "think", "q1": "C", "q2": None, "r1": False, "r2": None, "len1": 5,
                      "len2": None},
                     {"e": "D", "source": "think", "q1": None, "q2": None, "r1": None, "r2": None, "len1": None,
                      "len2": None}]}

    def test_placebo_same_source_first_and_template_fallback(self):
        found = rc.placebo_of(self.ROW)
        self.assertEqual((found["e"], found["q"], found["template"]), ("C", "C", 1))
        other = {"star": self.ROW["star"], "cands": self.ROW["cands"][:2]}
        found = rc.placebo_of(other)
        self.assertEqual((found["e"], found["q"], found["template"], found["tokens"]), ("B", "B r", 2, 6))
        self.assertIsNone(rc.placebo_of({"star": self.ROW["star"], "cands": self.ROW["cands"][:1]}))

    def test_pla_is_reproducible_and_skips_unusable(self):
        first = rc.pla_of(self.ROW, "nq:x", 0)
        self.assertEqual(first, rc.pla_of(self.ROW, "nq:x", 0))
        index = rc.reach_seed("pla", "nq:x", 0) % 4
        expected = index if index != 3 else 0
        self.assertEqual(first["index"], expected)


class StageTwo(unittest.TestCase):
    def setUp(self):
        self.p = [{"item": f"p:{i}", "golden": ["Paris"] if i < 90 else ["yes"]} for i in range(100)]

    def e2e(self, hits, ems):
        return {model: {f"p:{i}": {"hit": i < hits[model], "em": i < ems[model]} for i in range(100)}
                for model in hits}

    def test_hqr_boundaries_and_mechanism(self):
        sizes = replace(SIZES, reps=200)
        ems = {"HQR": 20, "RET": 20, "BASE": 20, "PLA": 20}
        n_pe = 90
        need = -(-3 * n_pe // 100)  # the smallest lift with 100*lift >= 3*N_Pe
        gates = rc.stage2_gates(self.p, self.e2e({"HQR": 40 + need, "RET": 40, "BASE": 38, "PLA": 40}, ems), 0,
                                {}, sizes, ["HQR"])
        self.assertTrue(rc.passed(gates["H-P3"]))
        self.assertEqual(gates["H-M"][0]["sum"], need)
        clear = rc.stage2_gates(self.p, self.e2e({"HQR": 60, "RET": 40, "BASE": 38, "PLA": 40}, ems), 0, {}, sizes,
                                ["HQR"])
        self.assertTrue(rc.passed(clear["H-M"]))  # 20 more hits than PLA: the lower bound is above 0
        gates = rc.stage2_gates(self.p, self.e2e({"HQR": 40 + need - 1, "RET": 40, "BASE": 38, "PLA": 40}, ems), 0,
                                {}, sizes, ["HQR"])
        self.assertFalse(rc.passed(gates["H-P3"]))
        guard = {"HQR": 20, "RET": 21, "BASE": 20, "PLA": 20}  # 200*(-1) < -100
        gates = rc.stage2_gates(self.p, self.e2e({"HQR": 50, "RET": 40, "BASE": 38, "PLA": 40}, guard), 0, {},
                                sizes, ["HQR"])
        self.assertFalse(gates["H-P3"][1]["pass"])
        self.assertEqual((gates["H-P3"][1]["left"], gates["H-P3"][1]["right"]), (-200, -100))
        same = rc.stage2_gates(self.p, self.e2e({"HQR": 50, "RET": 40, "BASE": 38, "PLA": 50}, ems), 0, {}, sizes,
                               ["HQR"])
        self.assertFalse(rc.passed(same["H-M"]))

    def test_egr_boundaries(self):
        ems = {"EGR": 20, "RET": 20, "BASE": 20}
        hits = {"EGR": 0, "RET": 0, "BASE": 0}
        found = rc.stage2_gates(self.p, self.e2e(hits, ems), 100, {"EGR": 18, "RET": 10, "BASE": 9}, SIZES,
                                ["EGR"])
        self.assertTrue(rc.passed(found["E-P3"]))  # 25*8 >= 2*100
        found = rc.stage2_gates(self.p, self.e2e(hits, ems), 100, {"EGR": 17, "RET": 10, "BASE": 9}, SIZES,
                                ["EGR"])
        self.assertFalse(rc.passed(found["E-P3"]))

    def test_bootstrap_is_sel_core(self):
        values = [1, 0, -1, 1, 1, 0, 0, 1]
        self.assertEqual(rc.bootstrap_low_sum(values, reps=500), sel_core.bootstrap_low_sum(values, reps=500,
                                                                                            seed=20261215))

    def test_yield_floor(self):
        sizes = replace(SIZES, yield_min=300, ns_min=200)
        self.assertEqual(rc.yield_states(300, 300, 200, sizes, ["HQR", "EGR"]), {"HQR": True, "EGR": True})
        self.assertEqual(rc.yield_states(299, 300, 199, sizes, ["HQR", "EGR"]), {"HQR": False, "EGR": False})
        self.assertEqual(rc.yield_states(0, 0, 0, sizes, ["EGR"]), {"EGR": False})


class Decision(unittest.TestCase):
    def test_states_after_the_probe(self):
        h = {"H-P3": [{"pass": True}], "H-M": [{"pass": True}], "E-P3": [{"pass": True}]}
        both = {"HQR": True, "EGR": True}
        self.assertEqual(rc.stage2_states(h, both, ("H_S1_PASS", "E_S1_PASS")), ("H_PASS", "E_PASS"))
        self.assertEqual(rc.stage2_states({**h, "H-M": [{"pass": False}]}, both, ("H_S1_PASS", "E_FAIL_P1")),
                         ("H_FAIL_MECH", "E_FAIL_P1"))
        self.assertEqual(rc.stage2_states({**h, "H-P3": [{"pass": False}], "E-P3": [{"pass": False}]}, both,
                                          ("H_S1_PASS", "E_S1_PASS")), ("H_FAIL_P3", "E_FAIL_P3"))
        self.assertEqual(rc.stage2_states(h, {"HQR": False, "EGR": True}, ("H_S1_PASS", "E_S1_PASS")),
                         ("H_FAIL_YIELD", "E_PASS"))

    def test_rows_three_to_seven(self):
        self.assertEqual(rc.decision(("H_FAIL_P1", "E_FAIL_P2"), ("H_FAIL_P1", "E_FAIL_P2")), ("REACH_STOP", 3))
        self.assertEqual(rc.decision(("H_S1_PASS", "E_S1_PASS"), ("H_PASS", "E_PASS")), ("REACH_GO", 4))
        self.assertEqual(rc.decision(("H_S1_PASS", "E_S1_PASS"), ("H_PASS", "E_FAIL_P3")), ("HQR_GO", 5))
        self.assertEqual(rc.decision(("H_S1_PASS", "E_FAIL_P1"), ("H_PASS", "E_FAIL_P1")), ("HQR_GO", 5))
        self.assertEqual(rc.decision(("H_S1_PASS", "E_S1_PASS"), ("H_FAIL_MECH", "E_PASS")), ("EGR_GO", 6))
        self.assertEqual(rc.decision(("H_S1_PASS", "E_S1_PASS"), ("H_FAIL_YIELD", "E_FAIL_YIELD")),
                         ("REACH_STOP", 7))
        self.assertEqual(rc.decision(("H_UNREAD", "E_S1_PASS"), ("H_UNREAD", "E_FAIL_P3")), ("REACH_STOP", 7))


class Readings(unittest.TestCase):
    def test_intervals(self):
        low, high = rc.ratio_interval([(1, 2), (2, 2), (0, 2), (1, 2)], "x", 200)
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)
        self.assertIsNone(rc.ratio_interval([], "x", 200))
        self.assertEqual(rc.diff_interval([(1, 0)] * 5, "y", 200), [1.0, 1.0])

    def test_shares(self):
        entries = [{"item": "nq:a", "dataset": "nq"}, {"item": "hotpotqa:b", "dataset": "hotpotqa"}]
        found = rc.class_shares(entries, {("nq:a", 0): "R1", ("nq:a", 1): "R2", ("hotpotqa:b", 0): "R1"})
        self.assertEqual(found["nq"]["R1"], [1, 2])
        self.assertEqual(found["all"]["R1"], [2, 3])
        self.assertIsNone(rc.frac(1, 0))


if __name__ == "__main__":
    unittest.main()
