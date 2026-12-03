"""rspo_diag_v1: categories, integer gates, the verdict table, self-checks, validity, bootstrap and examples."""

import random
import unittest

from work3 import rspo_analysis as a
from work3.rspo_noise import World, select
from work3.rspo_text import request_seed

ANSWER_DOC = 100
DOCS = {doc: f"Filler {doc}\nnothing to see" for doc in range(200)}
DOCS[ANSWER_DOC] = '"Pablo Picasso"\nPicasso was a painter born in Málaga, Spain.'


def pool_with(rank=None):
    docs = list(range(50))
    if rank is not None:
        docs[rank - 1] = ANSWER_DOC
    return [[doc, 1.0 - position / 100] for position, doc in enumerate(docs)]


def record(item, rollout, em=0, world="det", stage="s1", searches=(), done=True, prompt=10):
    """`searches` holds (query, answer rank or None) or (query, rank, shown) triples."""
    turns, t = [], 0
    for spec in searches:
        t += 1
        query, rank = spec[0], spec[1]
        pool = pool_with(rank)
        shown = spec[2] if len(spec) > 2 else [doc for doc, _ in pool[:3]]
        turns.append({"t": t, "seed": request_seed(stage, item, rollout, t), "prompt_tokens": prompt,
                      "gen_tokens": 5, "finish": "stop", "stop_str": "</search>", "action": "search", "query": query,
                      "pool": pool, "tie": False, "shown": shown, "obs_tokens": 50, "obs_truncated": False,
                      "text": f"<search>{query}</search>"})
    t += 1
    turns.append({"t": t, "seed": request_seed(stage, item, rollout, t), "prompt_tokens": prompt + 60,
                  "gen_tokens": 3, "finish": "stop", "stop_str": "</answer>", "action": "answer", "query": None,
                  "pool": None, "tie": None, "shown": None, "obs_tokens": None, "obs_truncated": None,
                  "text": "<answer>x</answer>"})
    return {"stage": stage, "world": world, "item": item, "dataset": item.split(":")[0], "rollout": rollout,
            "turns": turns, "answer": "x", "em": em, "done": done, "n_search": len(searches), "n_invalid": 0,
            "context_tokens": 100}


def group(item, ems, world="det", stage="s2", searches=()):
    return [record(item, r, em, world, stage, searches) for r, em in enumerate(ems)]


def entry(item, golden=("Picasso",)):
    return {"item": item, "dataset": item.split(":")[0], "question": f"who painted {item}?", "golden": list(golden)}


class GateTest(unittest.TestCase):
    def test_a1(self):
        self.assertTrue(a.gates(600, 2000, 0, 0)["A1"]["pass"])
        self.assertFalse(a.gates(599, 2000, 0, 0)["A1"]["pass"])

    def test_a2(self):
        self.assertTrue(a.gates(600, 2000, 25, 100)["A2"]["pass"])
        self.assertFalse(a.gates(600, 2000, 24, 100)["A2"]["pass"])
        self.assertTrue(a.gates(600, 2000, 30, 30)["A2"]["pass"])
        self.assertFalse(a.gates(600, 2000, 29, 29)["A2"]["pass"])  # fewer than 30 matchable all-wrong groups
        self.assertFalse(a.gates(600, 2000, 0, 0)["A2"]["pass"])
        self.assertEqual(a.gates(600, 2000, 25, 100)["A2"]["min_den"], 30)

    def test_a3a(self):
        self.assertTrue(a.gates(40, 100, 10, 40, n_sig=5, n_det=3, S=0, N=10)["A3a"]["pass"])
        self.assertFalse(a.gates(40, 100, 10, 40, n_sig=4, n_det=3, S=0, N=10)["A3a"]["pass"])
        self.assertFalse(a.gates(40, 100, 10, 40, n_sig=1, n_det=9, S=0, N=10)["A3a"]["pass"])
        self.assertFalse(a.gates(0, 100, 0, 0, n_sig=0, n_det=0, S=0, N=10)["A3a"]["pass"])
        self.assertEqual(a.A3A_MIN, 0.05)

    def test_a3b(self):
        self.assertTrue(a.gates(40, 100, 10, 40, n_sig=9, n_det=0, S=10, N=20)["A3b"]["pass"])  # D = 0.10
        self.assertFalse(a.gates(40, 100, 10, 40, n_sig=9, n_det=0, S=11, N=20)["A3b"]["pass"])
        self.assertTrue(a.gates(40, 100, 10, 40, n_sig=9, n_det=0, S=-7, N=20)["A3b"]["pass"])
        self.assertEqual(a.A3B_MAX, 0.10)

    def test_gates_without_s2(self):
        table = a.gates(40, 100, 10, 40)
        self.assertFalse(table["A3a"]["pass"] or table["A3b"]["pass"])
        self.assertIsNone(table["A3a"]["num"])

    def test_literal_readings_use_the_draft_numbers(self):
        found = a.literal_readings(n_sig=15, n_det=0, F=100, S=3, N=20)
        self.assertEqual(found, {"C_sig_ge_0_15": True, "delta_C_ge_0_15": True, "D_le_0_03": True})
        found = a.literal_readings(n_sig=15, n_det=1, F=100, S=4, N=20)
        self.assertEqual(found, {"C_sig_ge_0_15": True, "delta_C_ge_0_15": False, "D_le_0_03": False})
        self.assertEqual(a.literal_readings(None, None, 100, None, 20),
                         {"C_sig_ge_0_15": False, "delta_C_ge_0_15": False, "D_le_0_03": False})


class VerdictTest(unittest.TestCase):
    @staticmethod
    def table(a1=True, a2=True, a3a=True, a3b=True):
        return {"A1": {"pass": a1}, "A2": {"pass": a2}, "A3a": {"pass": a3a}, "A3b": {"pass": a3b}}

    def test_every_row(self):
        valid, invalid = {"x": True}, {"x": True, "y": False}
        self.assertEqual(a.decide(False, valid, self.table()), ("INCOMPLETE", 4))
        self.assertEqual(a.decide(True, invalid, self.table()), ("INCOMPLETE", 1))
        self.assertEqual(a.decide(True, valid, self.table(a1=False)), ("UNTESTABLE_NO_PLATEAU", 0))
        self.assertEqual(a.decide(True, valid, self.table(a1=False, a2=False, a3a=False)),
                         ("UNTESTABLE_NO_PLATEAU", 0))
        self.assertEqual(a.decide(True, valid, self.table(a2=False)), ("UNTESTABLE_NO_NEARMISS", 0))
        self.assertEqual(a.decide(True, valid, self.table(a3a=False)), ("NO-GO", 0))
        self.assertEqual(a.decide(True, valid, self.table(a3b=False)), ("NO-GO", 0))
        self.assertEqual(a.decide(True, valid, self.table()), ("PASS_TO_A4", 0))


class CategoryTest(unittest.TestCase):
    def setUp(self):
        self.items = [entry(f"nq:{name}") for name in "abcdf"] + [entry("nq:e", ["yes"])]
        self.records = []
        # a: another rollout reads the answer, so the group is a read failure even though one pool has it at 20
        self.records += [record("nq:a", 0, searches=[("q1", 20)]), record("nq:a", 1, searches=[("q2", 2)])]
        # b: only deep ranks; the best one counts
        self.records += [record("nq:b", 0, searches=[("q1", 30), ("q2", 45)]),
                         record("nq:b", 1, searches=[("q3", 12)])]
        self.records += [record("nq:c", 0, searches=[("q1", None)])]
        self.records += [record("nq:d", 0)]  # no retrieval at all
        self.records += [record("nq:e", 0, searches=[("q1", 5)])]
        self.records += [record("nq:f", 0, searches=[("q1", 7)])]

    def test_categories(self):
        wrong = {"nq:a", "nq:b", "nq:c", "nq:d", "nq:e"}
        found = a.categorize(wrong, self.items, self.records, DOCS.__getitem__)
        self.assertEqual(found["nq:a"], {"cat": "READ", "noquery": False, "best_rank": None})
        self.assertEqual(found["nq:b"], {"cat": "NEAR", "noquery": False, "best_rank": 12})
        self.assertEqual(found["nq:c"], {"cat": "MISS", "noquery": False, "best_rank": None})
        self.assertEqual(found["nq:d"], {"cat": "MISS", "noquery": True, "best_rank": None})
        self.assertNotIn("nq:e", found)  # a yes / no question is not matchable and leaves the A2 denominator
        self.assertNotIn("nq:f", found)  # not an all-wrong group

    def test_strict_kind_needs_a_strict_alias(self):
        items = [entry("nq:b", ["Jay"])]
        self.assertEqual(a.categorize({"nq:b"}, items, self.records, DOCS.__getitem__, kind="strict"), {})

    def test_bucket_boundaries(self):
        self.assertEqual([a.bucket_of(r) for r in (4, 10, 11, 25, 26, 50)],
                         ["4-10", "4-10", "11-25", "11-25", "26-50", "26-50"])


class S2Test(unittest.TestCase):
    def setUp(self):
        self.records = []
        values = {"f1": ([0] * 5, [1, 0, 0, 0, 0]), "f2": ([0] * 5, [1] * 5), "n1": ([1] * 5, [1, 0, 1, 1, 1]),
                  "n2": ([1, 0, 0, 0, 0], [0] * 5), "n3": ([1, 1, 0, 0, 0], [1] * 5)}
        for name, (det, sig) in values.items():
            self.records += group(f"nq:{name}", det, "det") + group(f"nq:{name}", sig, "sig")

    def test_readings(self):
        found = a.s2_readings(["nq:f1", "nq:f2"], ["nq:n1", "nq:n2", "nq:n3"], self.records)
        self.assertEqual((found["n_det"], found["n_sig"]), (0, 1))  # f2 is all correct, not mixed
        self.assertEqual((found["C_sig"], found["delta_C"]), (0.5, 0.5))
        self.assertEqual(found["C_ge1"], {"det": 0.0, "sig": 1.0})
        self.assertEqual(found["S"], (5 - 4) + (1 - 0) + (2 - 5))
        self.assertAlmostEqual(found["D"], -1 / 15)
        self.assertEqual(found["N_mixed"], {"det": 2, "sig": 1})
        transitions = found["transitions_N"]
        self.assertEqual((transitions["all_correct->mixed"], transitions["mixed->all_wrong"],
                          transitions["mixed->all_correct"]), (1, 1, 1))

    def test_group_rewards_needs_exactly_five_rollouts(self):
        with self.assertRaises(ValueError):
            a.group_rewards(self.records[:4], "det")
        with self.assertRaises(ValueError):
            a.group_rewards(self.records)  # both worlds give each rollout twice
        self.assertEqual(a.split_groups({"x": [0] * 5, "y": [1] * 5, "z": [1, 0, 0, 0, 0]}),
                         ({"x"}, {"y"}, {"z"}))

    def test_psig(self):
        self.assertAlmostEqual(a.psig(0.4, 0.5, 0.25), 0.35)
        self.assertAlmostEqual(a.psig(0.0, None, 0.25), 0.25)
        self.assertAlmostEqual(a.psig(1.0, 0.5, None), 0.5)
        self.assertIsNone(a.psig(0.5, None, 0.25))

    def test_s2_groups_take_all_wrong_and_a_hashed_sample_of_the_rest(self):
        items = [entry(f"nq:{i}") for i in range(20)]
        rewards = {x["item"]: [0] * 5 if i < 6 else [1, 0, 0, 0, 0] for i, x in enumerate(items)}
        wrong, others = a.s2_groups(items, rewards, 4)
        self.assertEqual([x["item"] for x in wrong], [f"nq:{i}" for i in range(6)])
        chosen = sorted((f"nq:{i}" for i in range(6, 20)), key=lambda key: a.key_hash("s2n", key))[:4]
        self.assertEqual([x["item"] for x in others], sorted(chosen, key=lambda key: int(key.split(":")[1])))


class SelfCheckTest(unittest.TestCase):
    def test_repeat_rates(self):
        rows = [record("nq:x", 0, searches=[("Who is it", None), ("  who  is IT ", None), ("other", None)])]
        self.assertEqual(a.repeat_rates(rows), {"searches": 3, "repeats": 1, "rate": 1 / 3})

    def test_clean_records_pass(self):
        world = World("s2", "nq:x", 0)
        shown = select([(d, s) for d, s in pool_with()], 3.0, world)
        sig = record("nq:x", 0, world="sig", stage="s2", searches=[("q", None, shown), ("q", None, shown)])
        det = record("nq:x", 0, world="det", stage="s2", searches=[("q", None)])
        found = a.retrieval_selfchecks([record("nq:x", 0, searches=[("q", None)])], [det, sig], 3.0)
        self.assertTrue(found["ok"], found)
        self.assertEqual(found["det_top3"]["checked"], 2)
        self.assertEqual(found["repeated_query"], {"checked": 1, "failed": 0})
        self.assertEqual(found["recompute"], {"checked": 2, "failed": 0, "available": 2})

    def test_violations_are_reported(self):
        bad_det = record("nq:x", 0, searches=[("q", None, [0, 1, 3])])
        found = a.retrieval_selfchecks([bad_det], [], None)
        self.assertEqual((found["det_top3"]["failed"], found["ok"]), (1, False))
        shown = select([(d, s) for d, s in pool_with()], 3.0, World("s2", "nq:x", 0))
        other = [0, 1, 2] if shown != [0, 1, 2] else [0, 1, 3]
        repeated = record("nq:x", 0, world="sig", stage="s2", searches=[("q", None, shown), ("q", None, other)])
        found = a.retrieval_selfchecks([], [repeated], 3.0)
        self.assertEqual(found["repeated_query"]["failed"], 1)
        self.assertEqual(found["recompute"]["failed"], 1)

    def test_recompute_takes_the_first_by_hash(self):
        rows = []
        for r in range(5):
            shown = select([(d, s) for d, s in pool_with()], 2.0, World("s2", "nq:x", r))
            rows.append(record("nq:x", r, world="sig", stage="s2", searches=[("q", None, shown)]))
        found = a.retrieval_selfchecks([], rows, 2.0, sample=3)
        self.assertEqual(found["recompute"], {"checked": 3, "failed": 0, "available": 5})

    def test_validity(self):
        items = [entry("nq:x")]
        shown = [select([(d, s) for d, s in pool_with()], 2.0, World("s2", "nq:x", r)) for r in range(5)]
        s1 = [record("nq:x", r, searches=[("q", None)]) for r in range(5)]
        s2 = [record("nq:x", r, world="det", stage="s2", searches=[("q", None)]) for r in range(5)]
        s2 += [record("nq:x", r, world="sig", stage="s2", searches=[("q", None, shown[r])]) for r in range(5)]
        options = dict(s0_passed=True, data_unchanged=True, fingerprint_stable=True, items=items, s2_items=items,
                       sigma0=2.0, calibration_ok=True, within_time=True)
        validity, _ = a.validity_checks(s1_records=s1, s2_records=s2, **options)
        self.assertTrue(all(validity.values()), validity)
        self.assertEqual(len(validity), 11)

        def flags(s1_records=s1, s2_records=s2, **changes):
            found = a.validity_checks(s1_records=s1_records, s2_records=s2_records, **{**options, **changes})[0]
            return {name for name, ok in found.items() if not ok}

        self.assertEqual(flags(s1_records=s1[:4]), {"trajectories_complete"})
        self.assertEqual(flags(s2_records=s2[:-1]), {"trajectories_complete"})
        short = [dict(s1[0])] + s1[1:]
        short[0]["turns"] = [dict(short[0]["turns"][0], pool=pool_with()[:49]), short[0]["turns"][1]]
        self.assertIn("pools_full", flags(s1_records=short))
        broken = [dict(s1[0], turns=[dict(s1[0]["turns"][0], prompt_tokens=3000), s1[0]["turns"][1]])] + s1[1:]
        self.assertEqual(flags(s1_records=broken), {"prompt_lengths_ok"})
        unpaired = [dict(x) for x in s2]
        unpaired[0]["turns"] = [dict(unpaired[0]["turns"][0], seed=1), unpaired[0]["turns"][1]]
        self.assertEqual(flags(s2_records=unpaired), {"s2_seeds_paired"})
        self.assertEqual(flags(calibration_ok=False, within_time=False, data_unchanged=False,
                               fingerprint_stable=False, s0_passed=False, bundle_ok=False),
                         {"calibration_ok", "within_time", "data_unchanged", "fingerprint_stable", "s0_passed",
                          "bundle_ascii_within_limit"})


class BootstrapTest(unittest.TestCase):
    def test_deterministic_and_positions(self):
        flags = [1] * 30 + [0] * 70
        one = a.bootstrap(flags, [1, 0, 1], [1, 0, -1, 1], [(2, 0), (0, 1), (-1, -1)])
        self.assertEqual(one, a.bootstrap(flags, [1, 0, 1], [1, 0, -1, 1], [(2, 0), (0, 1), (-1, -1)]))
        self.assertEqual(one["positions"], [50, 1949])
        self.assertEqual(one["replicates"], 2000)
        rng = random.Random(20261203)
        series = sorted(sum(rng.choices(flags, k=100)) / 100 for _ in range(2000))
        alone = a.bootstrap(flags, [], [], [])
        self.assertEqual(alone["a1"], [series[50], series[1949]])
        self.assertIsNone(alone["a2"])
        self.assertIsNone(alone["delta_C"])
        self.assertIsNone(alone["D"])
        for name in ("a1", "a2", "delta_C", "D", "delta_P_sig"):
            self.assertLessEqual(one[name][0], one[name][1])


class ExampleTest(unittest.TestCase):
    def test_selection_is_deterministic_ascii_and_clipped(self):
        items = [entry(f"nq:{name}", ["Picasso", "Pablo Picasso", "Ruiz", "x" * 90]) for name in "abcdefgh"]
        for x in items:
            x["question"] = "who painted " + "z" * 300 + "?"
        records = []
        for position, x in enumerate(items):
            rank = 2 if position % 3 == 0 else 9 if position % 3 == 1 else None
            records.append(record(x["item"], 0, searches=[("query " + "q" * 200, rank)]))
        categories = a.categorize({x["item"] for x in items}, items, records, DOCS.__getitem__)
        picks = a.pick_examples(categories, items, records, DOCS.__getitem__, counts=(("NEAR", 2), ("READ", 2),
                                                                                      ("MISS", 2)))
        self.assertEqual(picks, a.pick_examples(categories, items, records, DOCS.__getitem__,
                                                counts=(("NEAR", 2), ("READ", 2), ("MISS", 2))))
        self.assertEqual([p["cat"] for p in picks], ["NEAR", "NEAR", "READ", "READ", "MISS", "MISS"])
        near = [p["item"] for p in picks[:2]]
        ranked = sorted((item for item, info in categories.items() if info["cat"] == "NEAR"),
                        key=lambda item: a.key_hash("ex", "NEAR", item))
        self.assertEqual(near, ranked[:2])
        for pick in picks:
            self.assertTrue(all(str(value).isascii() for value in pick.values()))
            self.assertLessEqual(len(pick["question"]), 200)
            self.assertLessEqual(len(pick["query"]), 150)
            self.assertLessEqual(len(pick["golden"]), 3)
        self.assertEqual(picks[0]["rank"], 9)
        self.assertIn("Picasso", picks[0]["snippet"])
        self.assertEqual(picks[0]["title"], '\\"Pablo Picasso\\"')
        self.assertEqual(picks[2]["rank"], 2)
        self.assertEqual((picks[4]["rank"], picks[4]["snippet"]), (None, ""))

    def test_snippet_surrounds_the_first_hit(self):
        contents = "Title\n" + "filler " * 100 + "the Málaga painter " + "more " * 100
        start, end = a.hit_span(contents, [" malaga "])
        self.assertEqual(contents[start:end], "Málaga")
        self.assertIsNone(a.hit_span(contents, [" madrid "]))


class OptionalArmTest(unittest.TestCase):
    def test_readings(self):
        items = [entry("nq:a"), entry("nq:b")]
        records = [record("nq:a", r, searches=[("q", 9)]) for r in range(5)]
        records += [record("nq:b", r, 1, searches=[("q", None)]) for r in range(5)]
        found = a.optional_readings(items, records, DOCS.__getitem__)
        self.assertEqual(found["a1"], {"num": 1, "den": 2, "value": 0.5})
        self.assertEqual(found["a2"], {"num": 1, "den": 1, "value": 1.0})
        self.assertEqual(found["categories"]["NEAR"]["num"], 1)
        self.assertEqual(found["pools"]["queries"], 1)


if __name__ == "__main__":
    unittest.main()
