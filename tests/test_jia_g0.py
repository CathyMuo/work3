"""jia_test_v2 (on top of v1 sections 2.3 to 2.5): the question sets E0' and T0' (disjoint from v1's E0 and T0 and
from every training question, SET_SHORT and the v1-hash check), the episode loop and its seeds, the closing answer
turn of G0a (only when unanswered, the first five turns unchanged, no retrieval), the unanswered breakdown, the
sensitivity reading kept out of the verdict, the per-question readings and the integer forms of the G0 and G1 gates."""

import hashlib
import unittest
from fractions import Fraction
from unittest import mock

from work3 import jia_g0
from work3.jia_g0 import (CLOSING_MESSAGE, CLOSING_TURN, SetError, Sizes, build_sets, g0_gates, g0_verdict,
                          g1_gates, g1_verdict, group_records, paired_low, parse_holds, question_readings,
                          set_sha256, set_sha256_v1, unanswered_breakdown, unanswered_class, v1_sets)
from work3.jia_votes import jia_key, jia_key_v1, jia_seed
from work3.mv_core import StageFailed
from work3.rspo_text import INVALID_MESSAGE


def rows(name, kind, count, start=0):
    return [{"question": f"q {name} {kind} {index}", "golden": [f"Gold {index}"],
             "qkey": jia_key("t", name, kind, index)} for index in range(start, start + count)]


def v1_formula(*parts):
    """v1's key written out from the v1 protocol, independently of the code under test."""
    return hashlib.sha256(("jia_test_v1|" + "|".join(map(str, parts))).encode("utf-8")).hexdigest()


class Sets(unittest.TestCase):
    def setUp(self):
        self.sizes = Sizes(per_set=20)
        self.eval_rows = {name: rows(name, "eval", 60) for name, _, _ in jia_g0.DATASETS}
        self.train_rows = {name: rows(name, "train", 50) for name, _, _ in jia_g0.DATASETS}
        # every fifth evaluation question also occurs in a training file (where de-duplication dropped it)
        self.train_qkeys = {row["qkey"] for found in self.train_rows.values() for row in found} | \
            {row["qkey"] for found in self.eval_rows.values() for row in found[::5]}
        old = v1_sets(self.eval_rows, self.train_rows, 20)
        self.expected = {label: set_sha256_v1(label, entries) for label, entries in old.items()}

    def test_v1_sets_follow_the_v1_formula(self):
        old = v1_sets(self.eval_rows, self.train_rows, 20)
        for name, _, _ in jia_g0.DATASETS:
            expected = sorted(self.eval_rows[name], key=lambda row: v1_formula("g0", name, row["qkey"]))[:20]
            self.assertEqual([entry["qkey"] for entry in old["e0"] if entry["dataset"] == name],
                             [row["qkey"] for row in expected])
            expected = sorted(self.train_rows[name], key=lambda row: v1_formula("g0train", name, row["qkey"]))[:20]
            self.assertEqual([entry["qkey"] for entry in old["t0"] if entry["dataset"] == name],
                             [row["qkey"] for row in expected])
        self.assertEqual(set_sha256_v1("e0", old["e0"]),
                         v1_formula("set", "e0", *[entry["item"] + "=" + entry["qkey"] for entry in old["e0"]]))
        self.assertEqual(jia_key_v1("x"), v1_formula("x"))

    def test_disjoint_ordered_and_counted(self):
        sets, counts = build_sets(self.eval_rows, self.train_rows, self.train_qkeys, self.sizes, self.expected)
        self.assertEqual({label: len(entries) for label, entries in sets.items()}, {"e0": 40, "t0": 40})
        old = v1_sets(self.eval_rows, self.train_rows, 20)
        e0 = {entry["qkey"] for entry in sets["e0"]}
        self.assertFalse(e0 & {entry["qkey"] for entry in old["e0"]})
        self.assertFalse(e0 & self.train_qkeys)
        self.assertFalse({entry["qkey"] for entry in sets["t0"]} & {entry["qkey"] for entry in old["t0"]})
        for name, _, _ in jia_g0.DATASETS:
            taken = {entry["qkey"] for entry in old["e0"]}
            pool = [row for row in self.eval_rows[name] if row["qkey"] not in taken and
                    row["qkey"] not in self.train_qkeys]
            expected = sorted(pool, key=lambda row: jia_key("g0", name, row["qkey"]))[:20]
            self.assertEqual([entry["qkey"] for entry in sets["e0"] if entry["dataset"] == name],
                             [row["qkey"] for row in expected])
            self.assertNotEqual(expected, sorted(pool, key=lambda row: v1_formula("g0", name, row["qkey"]))[:20])
            self.assertEqual((counts[name]["v1_e0"], counts[name]["e0_pool"]), (20, len(pool)))
            self.assertEqual(counts[name]["train_overlap"], 40 - len(pool))
        self.assertTrue(all(entry["question"].endswith("?") for entry in sets["e0"]))

    def test_set_short_at_the_exact_boundary(self):
        train_qkeys = {row["qkey"] for found in self.train_rows.values() for row in found}
        exact = {name: rows(name, "eval", 40) for name, _, _ in jia_g0.DATASETS}  # 20 for v1's E0, 20 left
        sets, counts = build_sets(exact, self.train_rows, train_qkeys, self.sizes, None)
        self.assertEqual(counts["nq"]["e0_pool"], 20)
        short = {name: rows(name, "eval", 39) for name, _, _ in jia_g0.DATASETS}
        with self.assertRaises(SetError) as caught:
            build_sets(short, self.train_rows, train_qkeys, self.sizes, None)
        self.assertEqual(caught.exception.code, "SET_SHORT")

    def test_v1_hash_mismatch_and_skip(self):
        wrong = dict(self.expected, e0="0" * 64)
        with self.assertRaises(SetError) as caught:
            build_sets(self.eval_rows, self.train_rows, self.train_qkeys, self.sizes, wrong)
        self.assertEqual(caught.exception.code, "V1_SET_MISMATCH")
        build_sets(self.eval_rows, self.train_rows, self.train_qkeys, self.sizes, None)

    def test_hash_prefix_and_order(self):
        sets, _ = build_sets(self.eval_rows, self.train_rows, self.train_qkeys, self.sizes, self.expected)
        self.assertNotEqual(set_sha256("e0", sets["e0"]), set_sha256("e0", list(reversed(sets["e0"]))))
        self.assertNotEqual(set_sha256("e0", sets["e0"]), set_sha256_v1("e0", sets["e0"]))

    def test_frozen_constants(self):
        self.assertEqual(jia_g0.V1_SET_SHA256["e0"], "63d1120b65f5baee41c915fc01a8456eb268c11987ce90f7716bfede812cc931")
        self.assertEqual(jia_g0.V1_SET_SHA256["t0"], "5972d8368428bbb57352239e5829ad787ac8bd4d0a33997cc6e25696d7cac55d")
        self.assertEqual(jia_g0.V1_DATA_SHA256["hotpotqa/train"],
                         "a81274abafa899ec0ee073102edbe6bb694a8a1174201b4e43e2bc6c98964d1a")
        self.assertEqual(CLOSING_MESSAGE, "\nI have used up my searches. I should now give the final answer between "
                                          "<answer> and </answer>.\n")
        self.assertTrue(CLOSING_MESSAGE.isascii())
        self.assertEqual(CLOSING_TURN, 6)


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


class ClosingBackend:
    """One behaviour per rollout: 0 answers at turn 2; 1 searches through turn 5 and answers in the closing turn;
    2 gives an empty answer; 3 answers "the" (non-empty, normalises to nothing); 4 emits no action tag through turn 5
    and answers in the closing turn; 5 searches through turn 5 and again in the closing turn; 6 like 1 but the closing
    turn hits the cap."""

    def __init__(self):
        self.seen, self.retrieved_at, self.contexts = [], [], {}
        self.t = 0

    def encode(self, text):
        return [ord(character) % 250 + 1 for character in text]

    def encode_prompt(self, content):
        return self.encode(content)

    def generate(self, active, t, seeds, limits):
        self.t = t
        out = []
        for traj, seed in zip(active, seeds):
            self.seen.append((traj.rollout, t, seed))
            self.contexts[(traj.rollout, t)] = list(traj.context)
            r = traj.rollout
            if t == CLOSING_TURN:
                if r == 5:
                    out.append(("<search> again </search>", 4, "stop", "</search>"))
                elif r == 6:
                    out.append(("<answer> Gold 1", 500, "length", None))
                else:
                    out.append(("<answer> Gold 1 </answer>", 6, "stop", "</answer>"))
            elif t == 1 or r in (1, 5, 6):
                out.append(("<search> who </search>", 5, "stop", "</search>"))
            elif r == 0:
                out.append(("<answer> Gold 1 </answer>", 6, "stop", "</answer>"))
            elif r == 2:
                out.append(("<answer> </answer>", 3, "stop", "</answer>"))
            elif r == 3:
                out.append(("<answer> the </answer>", 4, "stop", "</answer>"))
            else:
                out.append(("just thinking", 3, "stop", None))
        return out

    def retrieve(self, queries):
        self.retrieved_at.append(self.t)
        return {query: ([(7, 0.9), (8, 0.8), (9, 0.7)], False) for query in queries}

    def contents_of(self, doc):
        return f'"T{doc}"\ntext {doc}'


class Closing(unittest.TestCase):
    entry = {"item": "nq:00000000000000aa", "dataset": "nq", "question": "q?", "golden": ["Gold 1"], "qkey": "aa"}

    def run_unit(self, closing, tag="g0"):
        backend = ClosingBackend()
        records = jia_g0.process_unit(tag, [self.entry], 7, False, backend, closing)
        return backend, {row["rollout"]: row for row in records}

    def test_closing_turn_only_when_unanswered(self):
        _, rec = self.run_unit(True)
        self.assertEqual({r: rec[r]["closed"] for r in rec}, {0: False, 1: True, 2: True, 3: False, 4: True, 5: True,
                                                             6: True})
        self.assertEqual((rec[1]["answer"], rec[1]["closing_answer"], rec[1]["em"]), ("Gold 1", True, 1))
        self.assertEqual((rec[2]["answer"], rec[2]["closing_answer"]), ("Gold 1", True))
        self.assertEqual((rec[3]["answer"], rec[3]["key"], rec[3]["closed"]), ("the", None, False))
        self.assertEqual((rec[5]["answer"], rec[5]["closing_answer"]), (None, False))
        self.assertFalse(rec[6]["finished"])  # the closing turn is the last generation
        self.assertTrue(all(row["turns"][-1].get("closing") for row in rec.values() if row["closed"]))

    def test_seed_prompt_and_no_retrieval_in_the_closing_turn(self):
        backend, _ = self.run_unit(True)
        closing = [(r, seed) for r, t, seed in backend.seen if t == CLOSING_TURN]
        self.assertEqual(sorted(r for r, _ in closing), [1, 2, 4, 5, 6])
        for r, seed in closing:
            self.assertEqual(seed, jia_seed("g0", self.entry["item"], r, CLOSING_TURN))
            prompt = backend.encode(CLOSING_MESSAGE)
            self.assertEqual(backend.contexts[(r, CLOSING_TURN)][-len(prompt):], prompt)
        self.assertNotIn(CLOSING_TURN, backend.retrieved_at)
        self.assertEqual(max(backend.retrieved_at), 4)  # the fifth turn's search is never executed either

    def test_first_five_turns_unchanged(self):
        without, plain = self.run_unit(False)
        with_closing, closed = self.run_unit(True)
        self.assertEqual([item for item in without.seen], [item for item in with_closing.seen if item[1] <= 5])
        for r in plain:
            self.assertEqual(plain[r]["turns"], closed[r]["turns"][:len(plain[r]["turns"])])
            if not closed[r]["closed"]:
                self.assertEqual(plain[r], closed[r])
        self.assertTrue(all(not row["closed"] for row in plain.values()))

    def test_g0b_never_closes(self):
        backend, rec = self.run_unit(False, tag="g0train")
        self.assertFalse(any(row["closed"] for row in rec.values()))
        self.assertNotIn(CLOSING_TURN, [t for _, t, _ in backend.seen])


class Breakdown(unittest.TestCase):
    def test_classes(self):
        turn = lambda action, finish="stop", tokens=10: {"action": action, "finish": finish, "gen_tokens": tokens}
        self.assertIsNone(unanswered_class([turn("answer")], "Paris"))
        self.assertEqual(unanswered_class([turn("search"), turn("invalid", "length")], None), "last_truncated")
        self.assertEqual(unanswered_class([turn("search")] * 5, None), "search_budget")
        self.assertEqual(unanswered_class([turn("search"), turn("answer")], ""), "empty_answer")
        self.assertEqual(unanswered_class([turn("invalid")], None), "format")

    def test_breakdown_of_a_closing_unit(self):
        _, rec = Closing().run_unit(True)
        found = unanswered_breakdown(list(rec.values()))
        whole = found["all"]
        self.assertEqual(whole["trajectories"], 7)
        self.assertEqual({k: v["count"] for k, v in whole["final"].items()},
                         {"last_truncated": 1, "search_budget": 1, "format": 0, "empty_answer": 0})
        self.assertEqual(whole["unanswered_share"]["exact"], "2/7")
        self.assertEqual(whole["closing"]["closed"], 5)
        self.assertEqual(whole["closing"]["answered_in_closing_turn"], 3)
        self.assertEqual(whole["closing"]["before_closing"],
                         {"last_truncated": 0, "search_budget": 3, "format": 1, "empty_answer": 1})
        self.assertEqual(whole["turns"]["6"]["cap_hits"], 1)
        self.assertEqual(whole["turns"]["6"]["gen_tokens"]["max"], 500)
        self.assertEqual(found["hotpotqa"]["trajectories"], 0)

    def test_v1_records_without_closing_fields(self):
        rows = [{"dataset": "nq", "answer": None, "turns": [{"action": "invalid", "finish": "length", "gen_tokens": 500},
                                                             {"action": "search", "finish": "stop", "gen_tokens": 9}]}]
        whole = unanswered_breakdown(rows)["all"]
        self.assertEqual(whole["final"]["search_budget"]["count"], 1)
        self.assertEqual(whole["unanswered_with_earlier_cap_hit"], 1)
        self.assertEqual(whole["closing"]["closed"], 0)


class Sensitivity(unittest.TestCase):
    """The sensitivity reading counts closing-turn answers as no vote and never changes the verdict."""

    def setUp(self):
        self.sizes = Sizes(per_set=5, samples=16, train_samples=8, ks=(1, 4, 16), gate_k=16, mc_subsets=50,
                           replicates=200)
        self.e0 = [{"item": f"{name}:{i}", "dataset": name, "question": "q?", "golden": ["gold"], "qkey": str(i)}
                   for name, _, _ in jia_g0.DATASETS for i in range(5)]
        self.t0 = [dict(entry, item=entry["item"] + "t") for entry in self.e0]
        keys = ["gold"] * 3 + ["w"] * 6 + [f"u{j}" for j in range(7)]
        self.records_a = [{"item": entry["item"], "dataset": entry["dataset"], "rollout": r, "key": keys[r],
                           "answer": keys[r], "finished": True, "n_search": 1, "turns": [],
                           "closing_answer": r < 3} for entry in self.e0 for r in range(16)]
        group = ["gold", "gold", "gold", "W", "W", "W", "W", "X"]
        self.records_b = [{"item": entry["item"], "dataset": entry["dataset"], "rollout": r, "key": group[r],
                           "answer": group[r], "finished": True, "n_search": 1, "turns": []}
                          for entry in self.t0 for r in range(8)]

    def test_reported_apart_from_the_verdict(self):
        summary, verdict, _ = jia_g0.analyse_g0({"e0": self.e0, "t0": self.t0}, self.records_a, self.records_b, "r",
                                                self.sizes)
        self.assertEqual(verdict, "PASS_G0")
        sensitivity = summary["sensitivity_closing_as_bottom"]
        self.assertTrue(sensitivity["descriptive_only"])
        self.assertEqual(sensitivity["closing_answers"], 30)
        self.assertFalse(sensitivity["readings"]["i_flippable"]["holds"])  # no right vote left
        self.assertTrue(summary["gates"]["i_flippable"]["holds"])
        failing = {"descriptive_only": True, "closing_answers": 30,
                   "readings": {name: {"holds": False} for name in summary["gates"]}}
        with mock.patch.object(jia_g0, "sensitivity_closing_as_bottom", return_value=failing):
            _, again, _ = jia_g0.analyse_g0({"e0": self.e0, "t0": self.t0}, self.records_a, self.records_b, "r",
                                            self.sizes)
        self.assertEqual(again, "PASS_G0")


if __name__ == "__main__":
    unittest.main()
