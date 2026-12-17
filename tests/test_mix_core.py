"""mixread_v2: keys, sets, pair mining, packs, data order, losses, statistics, gates and the full-load readings
(mix_core) against the frozen protocol research/protocols/mixread_v2.md."""

import hashlib
import math
import random
import unittest
from dataclasses import asdict
from fractions import Fraction

from work3 import mix_core, reach_diag, sel_core
from work3.mix_core import Sizes
from work3.rspo_text import question_key

SMALL = Sizes(devn=3, u=4, ptrain=4, pdiag=2, pfall=2, pilot_pairs=2, pilot_u=4, th=3, th_min=2, tw=3, tt=3,
              pairs_per_update=2, u_per_update=4, reps=200, check_hashes=False)


def rows_of(label, count):
    out = []
    for i in range(count):
        question = f"{label} question {i}?"
        out.append({"qkey": question_key(question), "question": question, "golden": [f"answer {label} {i}"]})
    return out


class Frozen(unittest.TestCase):
    def test_sizes_and_constants(self):
        sizes = Sizes()
        self.assertEqual((sizes.devn, sizes.u, sizes.ptrain, sizes.pdiag, sizes.pfall), (2000, 6000, 3000, 500, 500))
        self.assertEqual((sizes.pilot_pairs, sizes.pilot_u, sizes.th, sizes.th_min, sizes.tw, sizes.tt),
                         (1000, 2000, 1500, 1200, 3000, 3000))
        self.assertEqual((sizes.neighbors, sizes.top, sizes.pack, sizes.fill_tries), (32, 12, 6, 64))
        self.assertEqual((sizes.pairs_per_update, sizes.u_per_update, sizes.main_epochs), (8, 16, 2))
        self.assertEqual((sizes.reps, sizes.v5, sizes.v5_agree, sizes.v5_tolerance), (10000, 200, 198, 0.02))
        self.assertEqual((sizes.v6_window, sizes.v6_check, sizes.audit, sizes.gpus), (50, 20, 100, 4))
        self.assertEqual((sizes.pool_min, sizes.pairs_min), (8000, 4000))
        self.assertEqual((mix_core.PILOT_SEED, mix_core.MAIN_SEEDS, mix_core.BOOT_SEED), (1216, (17, 29, 43), 121600))
        self.assertEqual((mix_core.LORA_RANK, mix_core.LORA_ALPHA), (32, 64))
        self.assertEqual(mix_core.LORA_TARGETS, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                 "down_proj"))
        self.assertEqual((mix_core.TERM_WEIGHT, mix_core.MARGIN, mix_core.FIX_TARGET, mix_core.TARGET_HIGH),
                         (0.5, 0.1, 0.5, 2.0))
        self.assertEqual([cap // 1024 for cap in mix_core.TRAIN_CAPS],
                         [8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96])
        self.assertEqual([cap / 1024 ** 2 for cap in mix_core.EVAL_CAPS], [0.125, 0.25, 0.5, 0.75, 1, 1.5, 2])
        self.assertEqual(mix_core.MEMORY_SHARE, Fraction(92, 100))

    def test_reach_sizes_are_reach_diag_defaults(self):
        found = reach_diag.Sizes()
        for name in ("d1_per_set", "d3_per_set", "d2_per_set", "p_per_set"):
            self.assertEqual(getattr(mix_core.REACH_SIZES, name), getattr(found, name), name)

    def test_keys(self):
        digest = hashlib.sha256("mixread_v1|pair|nq|a|b".encode()).hexdigest()
        self.assertEqual(mix_core.mix_key("pair", "nq", "a", "b"), digest)
        self.assertEqual(mix_core.mix_seed("pair", "nq", "a", "b"), int(digest[:8], 16))
        self.assertEqual(mix_core.pair_id_of("nq", "a", "b"), digest[:16])


class Sets(unittest.TestCase):
    def setUp(self):
        self.rows = {"nq/train": rows_of("nqt", 20), "hotpotqa/train": rows_of("hqt", 20), "nq/test": rows_of("nqe", 6),
                     "hotpotqa/dev": rows_of("hqd", 8), "2wikimultihopqa/dev": rows_of("wd", 6),
                     "triviaqa/test": rows_of("td", 6)}
        self.qkeys = {label: {row["qkey"] for row in rows} for label, rows in self.rows.items()}
        keys = lambda label, a, b: {row["qkey"] for row in self.rows[label][a:b]}
        self.old = {"x_train": keys("nq/train", 0, 2), "d1": keys("hotpotqa/train", 0, 1),
                    "e0": keys("hotpotqa/dev", 0, 2), "p": keys("hotpotqa/dev", 2, 3) | keys("2wikimultihopqa/dev", 0, 1),
                    "mt": keys("hotpotqa/dev", 3, 4) | keys("2wikimultihopqa/dev", 1, 2) | keys("triviaqa/test", 0, 1)}

    def test_sets_are_disjoint_ordered_and_exclude(self):
        sets, counts, premises, keys = mix_core.build_sets(self.rows, self.qkeys, self.old, SMALL)
        again = mix_core.build_sets(self.rows, self.qkeys, self.old, SMALL)[0]
        self.assertEqual(sets, again)
        for dataset in ("nq", "hotpotqa"):
            groups = [{entry["qkey"] for entry in sets[f"{name}/{dataset}"]} for name in ("devn", "u", "pairpool")]
            self.assertEqual((len(groups[0]), len(groups[1])), (3, 4))
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            for group in groups:
                self.assertFalse(group & (self.old["x_train"] | self.old["d1"]))
            pool = [row for row in self.rows[f"{dataset}/train"]
                    if row["qkey"] not in self.old["x_train"] | self.old["d1"]]
            expected = sorted(pool, key=lambda row: mix_core.mix_key("devn", dataset, row["qkey"]))[:3]
            self.assertEqual([entry["qkey"] for entry in sets[f"devn/{dataset}"]], [row["qkey"] for row in expected])
        th = {entry["qkey"] for entry in sets["th"]}
        self.assertFalse(th & (self.old["e0"] | self.old["p"] | self.old["mt"]))
        tw = {entry["qkey"] for entry in sets["tw"]}
        self.assertFalse(tw & (self.old["p"] | self.old["mt"]))
        self.assertEqual(len(sets["nqr"]), 6)
        self.assertEqual(premises["P3"]["th"], {"available": 4, "min": 2, "pass": True})
        self.assertTrue(mix_core.premise_pass(premises, "P1"))
        self.assertTrue(all(value == 0 for found in mix_core.intersections(sets, self.old, keys).values()
                            for name, value in found.items() if name != "e0_e0p"))
        self.assertTrue(mix_core.v1_sets(sets, {}, keys, True)["pass"])

    def test_p1_fails_and_the_set_is_not_built(self):
        rows = dict(self.rows, **{"nq/train": rows_of("nqt", 8)})
        qkeys = dict(self.qkeys, **{"nq/train": {row["qkey"] for row in rows["nq/train"]}})
        sets, _counts, premises, _keys = mix_core.build_sets(rows, qkeys, self.old, SMALL)
        self.assertEqual(premises["P1"]["nq"], {"pool": 6, "min": 7, "pass": False})
        self.assertNotIn("devn/nq", sets)
        self.assertFalse(mix_core.premise_pass(premises, "P1"))

    def test_v1_finds_overlaps(self):
        sets, _counts, _premises, keys = mix_core.build_sets(self.rows, self.qkeys, self.old, SMALL)
        broken = dict(sets, **{"u/nq": sets["u/nq"] + sets["devn/nq"][:1]})
        self.assertFalse(mix_core.v1_sets(broken, {}, keys, True)["pass"])
        self.assertFalse(mix_core.v1_sets(sets, {}, keys, False)["pass"])
        pairs = {"nq": {"ptrain": [{"q1": "a", "q2": "b"}], "pdiag": [{"q1": "b", "q2": "c"}], "pfall": []}}
        self.assertFalse(mix_core.v1_sets(sets, pairs, keys, True)["pass"])


def text_of_factory(texts):
    return lambda doc: texts[doc]


class Mining(unittest.TestCase):
    def test_neighbors_exact_ties_by_key(self):
        keys = ["c", "a", "b", "d"]
        vectors = [[1, 0], [1, 0], [1, 0], [0, 1]]
        found = mix_core.neighbors_exact(keys, vectors, 2)
        self.assertEqual(found["c"], ["a", "b"])
        self.assertEqual(found["d"], ["a", "b"])

    def test_mine_greedy_by_pair_order(self):
        group = {key: {"golden": [f"Name {key}"], "type": "other", "top3": ["nothing"]} for key in "abcd"}
        group["d"]["type"] = "date"
        neighbors = {"a": ["b", "c", "d"], "b": ["a", "c", "d"], "c": ["a", "b", "d"], "d": ["a", "b", "c"]}
        pairs, reasons = mix_core.mine("nq", group, neighbors)
        order = sorted(group, key=lambda key: mix_core.mix_key("pairorder", "nq", key))
        first = order[0]
        partner = next(other for other in neighbors[first] if group[other]["type"] == group[first]["type"])
        self.assertIn(tuple(sorted((first, partner))), pairs)
        self.assertTrue(all(one < two for one, two in pairs))
        self.assertTrue(all(len(set(pair)) == 2 for pair in pairs))
        self.assertEqual(len({key for pair in pairs for key in pair}), 2 * len(pairs))
        self.assertIn("no_partner", reasons)


class Packs(unittest.TestCase):
    def setUp(self):
        self.texts = {doc: f"plain passage {doc}" for doc in range(200)}
        self.texts[0] = "Kavor Ilin was here"
        self.texts[12] = "Zelin Doran was here"
        self.one = {"golden": ["Kavor Ilin"], "top3_ids": [0, 1, 2], "top12_ids": list(range(0, 12)), "qkey": "a",
                    "target": "Kavor Ilin", "type": "other"}
        self.two = {"golden": ["Zelin Doran"], "top3_ids": [12, 1, 13], "top12_ids": [12, 1] + list(range(13, 23)),
                    "qkey": "b", "target": "Zelin Doran", "type": "other"}
        self.pool = sorted(set(range(0, 3)) | set(range(12, 14)) | set(range(100, 160)))

    def test_mixed_and_solo_packs(self):
        pid = mix_core.pair_id_of("nq", "a", "b")
        packs, reason = mix_core.build_packs(pid, self.one, self.two, self.pool, text_of_factory(self.texts))
        self.assertIsNone(reason)
        self.assertEqual(packs["m0"][:5], [0, 1, 2, 12, 13])  # A, then B without what A holds
        self.assertEqual(len(set(packs["m0"])), 6)
        order = sorted(range(6), key=lambda k: mix_core.mix_key("slot", pid, k))
        self.assertEqual(packs["order"], order)
        self.assertEqual(packs["mix"], [packs["m0"][k] for k in order])
        fill = packs["fills"]["mix:5"]
        self.assertNotIn(fill, set(self.one["top12_ids"]) | set(self.two["top12_ids"]))
        expected = next(self.pool[mix_core.mix_seed("fill", pid, "mix", 5, t) % len(self.pool)] for t in range(64)
                        if self.pool[mix_core.mix_seed("fill", pid, "mix", 5, t) % len(self.pool)] not in
                        set(self.one["top12_ids"]) | set(self.two["top12_ids"]))
        self.assertEqual(fill, expected)
        # solo1 replaces B-only passages (12, 13), keeps the shared one (1); solo2 replaces A-only (0, 2)
        for kind, foreign in (("solo1", {12, 13}), ("solo2", {0, 2})):
            for position, (doc_mix, doc_solo) in enumerate(zip(packs["mix"], packs[kind])):
                if doc_mix in foreign:
                    self.assertNotEqual(doc_mix, doc_solo)
                else:
                    self.assertEqual(doc_mix, doc_solo)
        pair = {"pair_id": pid, "dataset": "nq", **packs}
        self.assertEqual(mix_core.check_pair(pair, self.one, self.two, text_of_factory(self.texts)), [])

    def test_check_pair_catches_a_bad_fill_and_no_fill(self):
        pid = mix_core.pair_id_of("nq", "a", "b")
        packs, _ = mix_core.build_packs(pid, self.one, self.two, self.pool, text_of_factory(self.texts))
        bad = dict(packs, fills=dict(packs["fills"], **{"mix:5": 3}))
        problems = mix_core.check_pair({"pair_id": pid, "dataset": "nq", **bad}, self.one, self.two,
                                       text_of_factory(self.texts))
        self.assertTrue(any("first-12" in problem for problem in problems))
        texts = dict(self.texts)
        for doc in range(100, 160):
            texts[doc] = "Kavor Ilin again"
        found, reason = mix_core.build_packs(pid, self.one, self.two, self.pool, text_of_factory(texts))
        self.assertEqual((found, reason), (None, "fill_mix"))

    def test_raft_pack(self):
        texts = {doc: ("Kavor Ilin" if doc in (0, 3) else f"passage {doc}") for doc in range(12)}
        chosen = [qkey for qkey in (f"k{i}" for i in range(50)) if mix_core.mix_seed("raft", "nq", qkey) % 5 == 0]
        other = next(qkey for qkey in (f"k{i}" for i in range(50)) if mix_core.mix_seed("raft", "nq", qkey) % 5)
        top12 = list(range(12))
        self.assertEqual(mix_core.raft_pack("nq", chosen[0], ["Kavor Ilin"], top12, text_of_factory(texts)),
                         [1, 2, 4, 5, 6, 7])
        self.assertIsNone(mix_core.raft_pack("nq", other, ["Kavor Ilin"], top12, text_of_factory(texts)))
        self.assertIsNone(mix_core.raft_pack("nq", chosen[0], ["yes"], top12, text_of_factory(texts)))
        many = {doc: "Kavor Ilin" for doc in range(12)}
        self.assertIsNone(mix_core.raft_pack("nq", chosen[0], ["Kavor Ilin"], top12, text_of_factory(many)))


class Updates(unittest.TestCase):
    def test_counts_of_the_protocol(self):
        sizes = Sizes()
        self.assertEqual(mix_core.updates_per_epoch("main", sizes), 375)
        self.assertEqual(mix_core.updates_per_epoch("pilot", sizes), 125)
        counts = {arm: (mix_core.update_count(arm, "main", sizes), mix_core.update_count(arm, "pilot", sizes))
                  for arm in mix_core.ARMS}
        self.assertEqual(counts["NAT"], (750, 125))
        self.assertEqual(counts["NATX"], (1875, 313))
        self.assertTrue(all(counts[arm] == (750, 125) for arm in mix_core.ARMS if arm != "NATX"))
        sequences = {arm: mix_core.sequences_per_update(arm, sizes) for arm in mix_core.ARMS}
        self.assertEqual(sequences, {"NAT": 64, "NATX": 64, "RAFT": 64, "MIX": 128, "BUN": 160, "FIX": 160,
                                     "ISO": 160, "SHUF": 160, "AVG": 160})
        pilot = sum(counts[arm][1] for arm in mix_core.ARMS)
        main = 3 * sum(counts[arm][0] for arm in mix_core.ARMS)
        self.assertEqual((pilot, main), (1313, 23625))
        self.assertEqual(sum(counts[arm][1] * sequences[arm] for arm in mix_core.ARMS), 152032)
        self.assertEqual(3 * sum(counts[arm][0] * sequences[arm] for arm in mix_core.ARMS), 2736000)

    def test_learning_rate(self):
        self.assertEqual(mix_core.warmup_updates(750), 38)
        self.assertEqual(mix_core.warmup_updates(125), 7)
        self.assertAlmostEqual(mix_core.lr_at(1, 750), 1e-4 / 38)
        self.assertAlmostEqual(mix_core.lr_at(38, 750), 1e-4)
        self.assertAlmostEqual(mix_core.lr_at(750, 750), 0.0)
        middle = 38 + (750 - 38) / 2
        self.assertAlmostEqual(mix_core.lr_at(int(middle), 750), 0.5e-4)
        values = [mix_core.lr_at(step, 750) for step in range(38, 751)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def data(self):
        pairs = {dataset: [{"pair_id": f"{dataset}{i:02d}", "q1": f"{dataset}:a{i}", "q2": f"{dataset}:b{i}"}
                           for i in range(4)] for dataset in ("nq", "hotpotqa")}
        us = {dataset: [{"item": f"{dataset}:u{i}", "qkey": f"u{i}"} for i in range(8)] for dataset in ("nq", "hotpotqa")}
        targets = {item: 0.25 * i for dataset in pairs for i, pair in enumerate(pairs[dataset])
                   for item in (pair["q1"], pair["q2"])}
        return pairs, us, targets

    def test_epoch_order_and_slices(self):
        pairs, us, targets = self.data()
        order = mix_core.epoch_order(17, 0, pairs, us)
        self.assertEqual([pair["pair_id"] for pair in order[0]["nq"]],
                         sorted([pair["pair_id"] for pair in pairs["nq"]],
                                key=lambda pid: mix_core.mix_key("order", 17, 0, "pair", "nq", pid)))
        self.assertNotEqual(mix_core.epoch_order(17, 1, pairs, us), order)
        sizes = Sizes(ptrain=4, u=8, pairs_per_update=2, u_per_update=4, main_epochs=2)
        updates = list(mix_core.job_updates("ISO", 17, "main", pairs, us, set(), targets, sizes))
        self.assertEqual(len(updates), 4)
        first = updates[0]
        expected_pairs = [pair["pair_id"] for pair in order[0]["nq"][:2]] + \
            [pair["pair_id"] for pair in order[0]["hotpotqa"][:2]]
        self.assertEqual([group["pair"] for group in first["groups"]], expected_pairs)
        self.assertEqual(first["n_groups"], 4)
        self.assertEqual(first["n_ce"], 2 * (4 + 2 * 2) + 4 * 2 + 4 * 2)
        self.assertEqual(mix_core.spec_tokens(first, lambda p, t: 1)[0], 2 * (4 + 2 * 2) + 4 * 2 + 4 * 4)

    def test_update_specs_per_arm(self):
        pairs, us, targets = self.data()
        p = {dataset: pairs[dataset][:2] for dataset in pairs}
        q = {dataset: us[dataset][:4] for dataset in us}
        shuf = mix_core.shuffled_targets(pairs, targets)
        nat = mix_core.update_spec("NAT", p, q, set(), targets, shuf, lambda item: True)
        self.assertEqual((len(nat["single"]), nat["groups"]), (16, []))
        self.assertTrue(all(prompt.startswith("nat|") for prompt, _ in nat["single"]))
        raft = mix_core.update_spec("RAFT", p, q, {"nq:u0"}, targets, shuf, lambda item: True)
        self.assertIn(("raft|nq:u0", "tgt|nq:u0"), raft["single"])
        mix = mix_core.update_spec("MIX", p, q, set(), targets, shuf, lambda item: True)
        self.assertEqual((len(mix["single"]), mix["n_ce"]), (32, 32))
        iso = mix_core.update_spec("ISO", p, q, set(), targets, shuf, lambda item: True)
        group = iso["groups"][0]
        pid, one, two = pairs["nq"][0]["pair_id"], pairs["nq"][0]["q1"], pairs["nq"][0]["q2"]
        self.assertEqual(group["S"], [[(f"mix|{pid}|1", f"tgt|{one}"), (f"mix|{pid}|1", f"tgt|{two}")],
                                      [(f"mix|{pid}|2", f"tgt|{one}"), (f"mix|{pid}|2", f"tgt|{two}")]])
        self.assertEqual(group["t"], (targets[one], targets[two]))
        shuffled = mix_core.update_spec("SHUF", p, q, set(), targets, shuf, lambda item: True)
        nxt = pairs["nq"][1]
        self.assertEqual(shuffled["groups"][0]["t"], (targets[nxt["q1"]], targets[nxt["q2"]]))
        last = pairs["nq"][-1]["pair_id"]
        self.assertEqual(shuf[last], (targets[pairs["nq"][0]["q1"]], targets[pairs["nq"][0]["q2"]]))
        self.assertIsNone(mix_core.update_spec("FIX", p, q, set(), targets, shuf, lambda item: True)["groups"][0]["t"])
        fewer = mix_core.update_spec("NAT", p, q, set(), targets, shuf, lambda item: not item.endswith("u0"))
        self.assertEqual(len(fewer["single"]), 14)

    def test_passes_keep_a_group_together(self):
        units = [([10], "a"), ([30, 30, 30, 30], "g"), ([20], "b"), ([5], "c")]
        passes = mix_core.plan_passes(units, 60)
        self.assertEqual(passes, [["c", "a", "b"], ["g"]])
        self.assertEqual(mix_core.plan_passes(units, 10), [["c"], ["a"], ["b"], ["g"]])


class Losses(unittest.TestCase):
    S = [[-1.0, -2.0], [-1.5, -0.5]]

    def test_margins_and_terms(self):
        ops = mix_core.FloatOps
        self.assertEqual(mix_core.margins(self.S), (1.0, 1.0))
        s = [[-1.0, -1.2], [-1.4, -1.1]]  # m1 = 0.2, m2 = 0.3
        self.assertAlmostEqual(mix_core.pair_term("FIX", s, None, ops), 0.5 - 0.2 - 0.1)
        self.assertAlmostEqual(mix_core.pair_term("ISO", s, (1.0, 0.2), ops), 1.0 - 0.2 - 0.1)
        self.assertAlmostEqual(mix_core.pair_term("ISO", s, (0.2, 0.0), ops), 0.0)
        self.assertAlmostEqual(mix_core.pair_term("AVG", s, (1.0, 1.5), ops), 0.5 * ((1.0 - 0.3) + (1.5 - 0.4)))
        self.assertAlmostEqual(mix_core.pair_term("SHUF", s, (1.0, 0.2), ops), 0.7)
        row = lambda i: -math.log(math.exp(s[i][i]) / (math.exp(s[i][0]) + math.exp(s[i][1])))
        col = lambda j: -math.log(math.exp(s[j][j]) / (math.exp(s[0][j]) + math.exp(s[1][j])))
        self.assertAlmostEqual(mix_core.pair_term("BUN", s, None, ops), (row(0) + row(1) + col(0) + col(1)) / 4)
        with self.assertRaises(ValueError):
            mix_core.pair_term("NAT", s, None, ops)

    def test_total_loss(self):
        s = [[-1.0, -1.2], [-1.4, -1.1]]
        ce = [-0.5, -0.7]
        expected_ce = (0.5 + 0.7 + 1.0 + 1.1) / 4
        self.assertAlmostEqual(mix_core.total_loss("MIX", ce, [(s, None)]), expected_ce)
        self.assertAlmostEqual(mix_core.total_loss("ISO", ce, [(s, (1.0, 0.2))]), expected_ce + 0.5 * 0.7)
        self.assertAlmostEqual(mix_core.total_loss("NAT", ce, []), 0.6)

    def test_isolation_target_clips(self):
        self.assertEqual([mix_core.isolation_target(value) for value in (-1.0, 0.7, 3.0)], [0.0, 0.7, 2.0])


def bits_for(arms, seeds, sets, rule):
    return {(arm, seed): {name: [rule(arm, seed, name, i) for i in range(n)] for name, n in sets.items()}
            for arm in arms for seed in seeds}


class Statistics(unittest.TestCase):
    def test_em_table_and_best_external(self):
        sets = {"th": 4, "tw": 4, "tt": 4}
        bits = bits_for(mix_core.ARMS, mix_core.MAIN_SEEDS, sets, lambda arm, seed, name, i: int(i < 2))
        table = mix_core.em_table(bits, mix_core.ARMS, mix_core.MAIN_SEEDS, mix_core.MAIN_SETS)
        self.assertEqual(table["arm"]["NAT"], 50)
        self.assertEqual(mix_core.best_external(table["arm"]), "NAT")  # ties: NAT, NATX, RAFT
        arm_mean = dict(table["arm"], RAFT=Fraction(51))
        self.assertEqual(mix_core.best_external(arm_mean), "RAFT")

    def test_bootstrap_is_sel_core_with_the_frozen_seed(self):
        generator = random.Random(5)
        groups = {"th": [Fraction(generator.randrange(-3, 4), 3) for _ in range(30)],
                  "tw": [Fraction(generator.randrange(-3, 4), 3) for _ in range(20)]}
        self.assertEqual(mix_core.stratified_low(groups, 400), sel_core.stratified_low(groups, reps=400, seed=121600))

    def test_paired_comparison(self):
        sets = {"th": 6, "tw": 6, "tt": 6}
        bits = bits_for(("ISO", "NAT"), mix_core.MAIN_SEEDS, sets,
                        lambda arm, seed, name, i: int(i < (4 if arm == "ISO" else 2)))
        found = mix_core.comparison(bits, "ISO", "NAT", mix_core.MAIN_SEEDS, mix_core.MAIN_SETS, 200)
        self.assertEqual(found["diff"], Fraction(100, 3))
        self.assertGreater(found["low"], 0)
        needed = mix_core.comparisons_needed()
        self.assertEqual(len(needed), 22)  # ISO against 8 arms and MIX against Ext, natural and pairs
        self.assertEqual(len(set(needed)), 22)

    def test_bc_table(self):
        pair_bits = {(arm, seed): {"nq": [1, 0, 0, 0], "hotpotqa": [1, 1, 0, 0]} for arm in ("ISO",)
                     for seed in mix_core.MAIN_SEEDS}
        self.assertEqual(mix_core.bc_table(pair_bits, ("ISO",), mix_core.MAIN_SEEDS)["ISO"], Fraction(75, 2))


class StopLines(unittest.TestCase):
    def test_full_size_thresholds(self):
        n, answers = 4000, 2000
        self.assertTrue(mix_core.stop_lines(119, n, 50, 0, answers, 0, 0)["S1"]["stop"])
        self.assertFalse(mix_core.stop_lines(120, n, 50, 0, answers, 0, 0)["S1"]["stop"])
        self.assertTrue(mix_core.stop_lines(200, n, 139, 100, answers, 0, 0)["S2"]["stop"])
        self.assertFalse(mix_core.stop_lines(200, n, 140, 100, answers, 0, 0)["S2"]["stop"])
        self.assertTrue(mix_core.stop_lines(200, n, 140, 100, answers, 959, 1000)["S3"]["stop"])
        self.assertFalse(mix_core.stop_lines(200, n, 140, 100, answers, 960, 1000)["S3"]["stop"])


class Gates(unittest.TestCase):
    def table(self, iso_extra, sizes=None):
        sets = sizes or {"th": 20, "tw": 20, "tt": 20}

        def rule(arm, seed, name, i):
            base = 8
            return int(i < base + (iso_extra if arm == "ISO" else 0))

        bits = bits_for(mix_core.ARMS, mix_core.MAIN_SEEDS, sets, rule)
        table = mix_core.em_table(bits, mix_core.ARMS, mix_core.MAIN_SEEDS, mix_core.MAIN_SETS)
        pair_bits = {(arm, seed): {"nq": [int(i < (6 if arm == "ISO" else 2)) for i in range(10)],
                                   "hotpotqa": [int(i < (6 if arm == "ISO" else 2)) for i in range(10)]}
                     for arm in mix_core.ARMS for seed in mix_core.MAIN_SEEDS}
        comps = {}
        for kind, a, b in mix_core.comparisons_needed():
            source, strata = (bits, mix_core.MAIN_SETS) if kind == "natural" else (pair_bits, ("nq", "hotpotqa"))
            comps[(kind, a, b)] = mix_core.comparison(source, a, b, mix_core.MAIN_SEEDS, strata, 200)
        return table, mix_core.bc_table(pair_bits, mix_core.ARMS, mix_core.MAIN_SEEDS), comps

    def test_main_minor_narrow_and_attribution(self):
        table, bc, comps = self.table(2)
        main = mix_core.main_gates(table, comps, 1)
        self.assertTrue(main["pass"], main)
        self.assertEqual(main["delta_ext"], 10)
        self.assertTrue(mix_core.narrow_gates(table, bc, comps)["pass"])
        attribution = mix_core.attribution(table, bc, comps)
        self.assertTrue(attribution["AT1"]["pass"] and attribution["AT2"]["pass"])
        self.assertTrue(attribution["AT3"]["report_only"])
        table, bc, comps = self.table(0)
        self.assertFalse(mix_core.main_gates(table, comps, 1)["pass"])
        self.assertFalse(mix_core.main_gates(table, comps, Fraction(1, 2))["pass"])
        narrow = mix_core.narrow_gates(table, bc, comps)
        self.assertTrue(narrow["pass"], narrow)  # equal natural EM, far better on pairs

    def test_minor_gate_threshold(self):
        table, _bc, comps = self.table(2, {"th": 300, "tw": 300, "tt": 300})
        self.assertEqual(mix_core.main_gates(table, comps, 1)["delta_ext"], Fraction(2, 3))
        self.assertFalse(mix_core.main_gates(table, comps, 1)["pass"])
        self.assertTrue(mix_core.main_gates(table, comps, Fraction(1, 2))["pass"])

    def test_decision_table_rows(self):
        decide = mix_core.decide
        self.assertEqual(decide({"inputs_ok": False, "premises_ok": False}), ("INFEASIBLE", 1))
        self.assertEqual(decide({"premises_ok": False, "valid": False}), ("MIX_UNTESTABLE", 2))
        self.assertEqual(decide({"valid": False, "pilot_stop": True}), ("INVALID", 3))
        self.assertEqual(decide({"pilot_stop": True, "full_load_ok": False}), ("MIX_PILOT_STOP", 4))
        self.assertEqual(decide({"full_load_ok": False, "main": True}), ("FULL_LOAD_FAIL", 5))
        self.assertEqual(decide({"main": True, "minor": True}), ("MIX_MAIN", 6))
        self.assertEqual(decide({"minor": True, "narrow": True}), ("MIX_MINOR", 7))
        self.assertEqual(decide({"narrow": True}), ("MIX_NARROW", 8))
        self.assertEqual(decide({}), ("MIX_STOP", 9))


class FullLoad(unittest.TestCase):
    def test_choose_train(self):
        measured = {1: {8192: {"tps": 100, "overflow": False}, 16384: {"tps": 120, "overflow": True}},
                    2: {8192: {"tps": 150, "overflow": False}, 16384: {"tps": 146, "overflow": False},
                        24576: {"tps": 140, "overflow": False}, 32768: {"tps": None, "overflow": True}},
                    3: {8192: {"tps": 150, "overflow": False}},
                    4: {8192: {"tps": None, "overflow": True}}}
        self.assertEqual(mix_core.choose_train(measured), (2, 16384, 150))  # ties: smaller k; 95% rule
        self.assertEqual(mix_core.choose_train({1: {8192: {"tps": None, "overflow": True}}}), (None, None, None))

    def test_k_tolerance_cap_at_and_phase_k(self):
        row = lambda tps: {"tps": tps, "overflow": tps is None}
        measured = {1: {8192: row(99.0)}, 2: {8192: row(100.0)}, 3: {8192: row(101.0), 16384: row(None)}}
        self.assertEqual(mix_core.choose_train(measured)[0], 1)  # 99 >= 98% of 101: the smallest such k
        measured[1][8192] = row(98.9)
        self.assertEqual(mix_core.choose_train(measured)[0], 2)
        measured = {2: {8192: row(90.0), 16384: row(96.0), 24576: row(100.0), 32768: row(None)}}
        self.assertEqual(mix_core.cap_at(measured, 2), (24576, 100.0))
        measured[2][24576] = row(97.0)
        self.assertEqual(mix_core.cap_at(measured, 2), (24576, 97.0))
        self.assertEqual(mix_core.cap_at(measured, 3), (None, None))
        self.assertEqual([mix_core.phase_k(k, 9) for k in (1, 2, 3, 4)], [1, 2, 2, 2])
        self.assertEqual([mix_core.phase_k(k, 27) for k in (1, 2, 3, 4)], [1, 2, 3, 4])
        self.assertEqual(mix_core.phase_k(3, 2), 1)
        self.assertEqual(mix_core.K_TOLERANCE, Fraction(98, 100))

    def test_refine_and_eval(self):
        self.assertEqual(mix_core.refine_caps({40960: False, 49152: True}), [43008, 45056, 47104])
        self.assertEqual(mix_core.refine_caps({8192: False}), [])
        measured = {1: {131072: {"tps": 10, "overflow": False}}, 2: {131072: {"tps": 12, "overflow": False},
                                                                     262144: {"tps": 12, "overflow": False}},
                    3: {131072: {"tps": 12, "overflow": False}}}
        self.assertEqual(mix_core.choose_eval(measured), (2, 131072, 12))

    def test_queue_and_slots(self):
        jobs = [{"id": "b", "tokens": 5}, {"id": "a", "tokens": 5}, {"id": "c", "tokens": 9}]
        self.assertEqual([job["id"] for job in mix_core.lpt_queue(jobs)], ["c", "a", "b"])
        self.assertEqual(mix_core.slot_list(["0", "1"], 2), [("0", 0), ("1", 0), ("0", 1), ("1", 1)])
        placed, makespan = mix_core.simulate_slots(jobs, ["0"], 2)
        self.assertEqual((placed["c"][:2], makespan), (("0", 0), 10))

    def samples(self, seconds, util=95.0, start=0.0):
        return [(start + t, util, 900.0, 1000.0, 600.0, 700.0) for t in range(int(seconds))]

    def test_window_rules(self):
        kept, enough = mix_core.window(self.samples(400), 0, 400)
        self.assertTrue(enough)
        self.assertEqual((kept[0][0], kept[-1][0]), (60, 399))
        kept, enough = mix_core.window(self.samples(200), 0, 200)
        self.assertFalse(enough)
        self.assertEqual(len(kept), 200)  # below 180 s: the whole segment
        kept, _ = mix_core.window(self.samples(4000), 0, 4000)  # above 30 minutes: the middle 80%
        span = 3999 - 60
        self.assertGreaterEqual(kept[0][0], 60 + 0.1 * span - 1)
        self.assertLessEqual(kept[-1][0], 3999 - 0.1 * span + 1)

    def test_steady_and_underslot(self):
        samples = self.samples(600)
        tokens = [(t, 100) for t in range(600)]
        found = mix_core.steady(samples, tokens, 0, 600)
        self.assertEqual(found["window"], "steady")
        self.assertAlmostEqual(found["tps"], 100, delta=1)
        self.assertAlmostEqual(found["mem_median_share"], 0.9)
        self.assertAlmostEqual(found["power_share_of_limit"], 600 / 700)
        cut = mix_core.steady(samples, tokens, 0, 600, underslot=300)
        self.assertLessEqual(cut["t1"], 300)
        short = mix_core.steady(samples, tokens, 0, 600, underslot=200)
        self.assertEqual((short["window"], short["samples"]), ("segment", 600))

    def test_f2_and_f3(self):
        good = {"util_mean": 95, "mem_median_share": 0.9, "power_mean_w": 600, "tps": 100}
        reference = {"power": {"0": 620, "1": 620}, "tps": {"0": 105, "1": 105}}
        ok, cards = mix_core.f2({"0": good, "1": dict(good)}, "train", reference)
        self.assertTrue(ok, cards)
        self.assertTrue(cards["0"]["lines_met"] and "pass" not in cards["0"])
        ok, cards = mix_core.f2({"0": good, "1": dict(good, mem_median_share=0.8)}, "train", reference)
        self.assertFalse(ok)
        ok, _ = mix_core.f2({"0": good, "1": dict(good, mem_median_share=0.8)}, "eval", reference)
        self.assertTrue(ok)  # memory is reported only for evaluation
        ok, cards = mix_core.f2({"0": good, "1": dict(good, tps=80)}, "train", reference)
        self.assertFalse(ok)
        self.assertFalse(cards["1"]["checks"]["tps_vs_mean"] and cards["1"]["checks"]["tps_vs_capacity"])
        self.assertFalse(mix_core.f2({"0": good, "1": None}, "train", reference)[0])
        self.assertTrue(mix_core.f3({"0": [95] * 85 + [0] * 15, "1": [95] * 100})[0])
        self.assertFalse(mix_core.f3({"0": [95] * 70 + [0] * 30, "1": [95] * 100})[0])
        self.assertFalse(mix_core.f3({"0": [95] * 80 + [0] * 20, "1": [95] * 80 + [0] * 20})[0])


class BatchLayouts(unittest.TestCase):
    """2.8, 2.10, V5: the layouts the GPU code builds its batches from."""

    def test_score_layout(self):
        tokens, picks, counts = mix_core.score_layout([([7, 8, 9, 4], 2), ([3, 4], 1)], 0)
        self.assertEqual(tokens, [[7, 8, 9, 4], [3, 4, 0, 0]])
        self.assertEqual(picks, [(0, 2), (0, 3), (1, 1)])
        self.assertEqual(counts, [2, 1])
        alone, picks_alone, _ = mix_core.score_layout([([3, 4], 1)], 0)
        self.assertEqual((alone, picks_alone), ([[3, 4]], [(0, 1)]))

    def test_decode_layout(self):
        tokens, mask, positions = mix_core.decode_layout([[5, 6, 7], [8]], 0)
        self.assertEqual(tokens, [[5, 6, 7], [0, 0, 8]])
        self.assertEqual(mask, [[1, 1, 1], [0, 0, 1]])
        self.assertEqual(positions, [[0, 1, 2], [0, 0, 0]])
        alone = mix_core.decode_layout([[8]], 0)
        self.assertEqual(alone, ([[8]], [[1]], [[0]]))
        for row, ids in enumerate([[5, 6, 7], [8]]):
            real = [position for position, flag in zip(positions[row], mask[row]) if flag]
            self.assertEqual(real, list(range(len(ids))))

    def test_greedy_collect(self):
        generated = [[], [1], []]
        kept = mix_core.greedy_collect([4, 9, 2], [False, True, False], 4, generated)
        self.assertEqual((kept, generated), (1, [[], [1], [2]]))


class Validity(unittest.TestCase):
    def test_v6(self):
        good = {"updates": 4, "losses": [3.0, 2.0, 1.5, 1.0], "v6_window": 2}
        self.assertEqual(mix_core.v6_job(good, 4, True), [])
        self.assertTrue(mix_core.v6_job(dict(good, updates=3), 4, True))
        self.assertTrue(mix_core.v6_job(dict(good, losses=[1.0, 2.0, 3.0, 4.0]), 4, True))
        self.assertTrue(mix_core.v6_job(dict(good, losses=[3.0, float("nan"), 1.5, 1.0]), 4, True))
        self.assertTrue(mix_core.v6_job(good, 4, False))

    def test_plain_and_bits(self):
        self.assertEqual(mix_core.plain({"a": Fraction(1, 3), "b": (1, 2)}),
                         {"a": {"exact": [1, 3], "value": 1 / 3}, "b": [1, 2]})
        self.assertEqual(mix_core.bits_hex([1, 0, 1, 1, 1]), "b8")
        self.assertEqual(asdict(Sizes())["devn"], 2000)


if __name__ == "__main__":
    unittest.main()
