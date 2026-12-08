"""mv_diag_v1 trial 1: the reserve question set, sample views and vote keys, confidence, LoRA key mapping, V-merge
and the gates of section 3.7."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from work3 import mv_t1
from work3.continual_rlvr_data import SIZES, canonical, digest, split_rows
from work3.mv_core import Infeasible
from work3.mv_t1_merge import base_key, expected_modules, pair_keys


class FakeTokenizer:
    """Short prompts, except the ones whose id is listed as long (900 tokens)."""

    def __init__(self, long_ids=()):
        self.long_ids = set(long_ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        content = messages[0]["content"]
        return list(range(900 if digest(canonical(content)) in self.long_ids else 10 + len(content) // 4))


def math_rows(count):
    return [{"messages": [{"role": "user", "content": f"Question: What is {index} plus one?"}],
             "ground_truth": str(index + 1)} for index in range(count)]


def setting(count=2600):
    rows = math_rows(count)
    pool = mv_t1.build_pool(rows)
    long_ids = {pool[position]["id"] for position in (200, 300, 2000, 2180)}  # three train, one reserve
    tokenizer = FakeTokenizer(long_ids)
    return rows, pool, tokenizer, long_ids


class Questions(unittest.TestCase):
    def test_pool_matches_split_rows(self):
        rows, pool, tokenizer, _ = setting()
        rebuilt, _, replacements = split_rows(list(rows), "a", tokenizer)
        self.assertEqual([case["id"] for case in rebuilt["a_dev"]], [case["id"] for case in pool[:SIZES["a_dev"]]])
        self.assertEqual(pool, sorted(pool, key=lambda case: digest("work3-c-v1:" + case["id"])))
        self.assertEqual(len(replacements), 3)

    def test_eval_set_skips_reserved_bundle_and_long(self):
        rows, pool, tokenizer, long_ids = setting()
        rebuilt, _, replacements = split_rows(list(rows), "a", tokenizer)
        bundle = {"splits": rebuilt}
        count = lambda case: len(tokenizer.apply_chat_template([{"content": case["prompt"]}]))
        cases = mv_t1.eval_set(pool, bundle, count, 100)
        taken = {case["id"] for split in rebuilt.values() for case in split}
        reserved = {case["id"] for case in pool[:mv_t1.RESERVED]}
        chosen = {case["id"] for case in cases}
        self.assertEqual(len(cases), 100)
        self.assertFalse(chosen & (taken | reserved | long_ids))
        self.assertTrue({row["replacement_id"] for row in replacements} <= taken)
        order = [case["id"] for case in pool]
        positions = [order.index(case["id"]) for case in cases]
        self.assertEqual(positions, sorted(positions))
        self.assertGreater(positions[0], mv_t1.RESERVED - 1)
        with self.assertRaises(Infeasible) as caught:
            mv_t1.eval_set(pool, bundle, count, 10 ** 6)
        self.assertEqual(caught.exception.code, "EVAL_SHORT")

    def test_check_bundle(self):
        rows, _, tokenizer, _ = setting(2300)
        rebuilt, _, _ = split_rows(list(rows), "a", tokenizer)
        mv_t1.check_bundle(rows, {"splits": rebuilt}, tokenizer)
        broken = {"splits": {**rebuilt, "a_dev": list(reversed(rebuilt["a_dev"]))}}
        with self.assertRaises(Infeasible):
            mv_t1.check_bundle(rows, broken, tokenizer)

    def test_reserved_positions(self):
        self.assertEqual(mv_t1.RESERVED, 2176)


class Views(unittest.TestCase):
    case = {"id": "q", "target": "3/4", "prompt": "p", "task": "a"}

    def sample(self, text, n=10, stop=True):
        return {"text": text, "n": n, "stop": stop}

    def test_keys(self):
        self.assertEqual(mv_t1.view(self.sample("x \\boxed{\\frac{3}{4}}"), self.case, 384)[:3], ("q:3/4", True, True))
        self.assertEqual(mv_t1.view(self.sample("x \\boxed{0.75}"), self.case, 384)[0], "q:3/4")
        self.assertEqual(mv_t1.view(self.sample("x \\boxed{\\sqrt{2} }"), self.case, 384)[:2], ("s:\\sqrt{2}", False))
        self.assertEqual(mv_t1.view(self.sample("no box"), self.case, 384), (None, False, True, False))
        self.assertEqual(mv_t1.view(self.sample("x \\boxed{1/2"), self.case, 384)[0], None)

    def test_caps(self):
        long = self.sample("x \\boxed{3/4}", n=385)
        self.assertEqual(mv_t1.view(long, self.case, 384), (None, False, False, False))
        self.assertEqual(mv_t1.view(long, self.case, 1024)[0], "q:3/4")
        self.assertEqual(mv_t1.view(self.sample("x \\boxed{3/4}", n=384), self.case, 384)[0], "q:3/4")
        self.assertEqual(mv_t1.view(self.sample("x", n=1024, stop=False), self.case, 1024)[0], None)

    def test_generated_length(self):
        self.assertEqual(mv_t1.generated_length([5, 6, 7], "stop", {7}), 3)
        self.assertEqual(mv_t1.generated_length([5, 6], "stop", {7}), 3)
        self.assertEqual(mv_t1.generated_length([5, 6], "length", {7}), 2)

    def test_confidence(self):
        import math

        top = {10: math.log(0.5), 19: math.log(0.3), 99: math.log(0.2)}
        value, mass = mv_t1.digit_confidence(top, {digit: 10 + digit for digit in range(10)})
        self.assertAlmostEqual(mass, 0.8)
        self.assertAlmostEqual(value, (0 * 0.5 + 9 * 0.3) / (9 * 0.8))
        self.assertIsNone(mv_t1.confidence({"conf": 0.4, "mass": 0.49}))
        self.assertEqual(mv_t1.confidence({"conf": 0.4, "mass": 0.5}), 0.4)
        self.assertEqual(mv_t1.digit_confidence({}, {0: 1}), (None, 0.0))


def model_records(cases, pattern):
    return {case["id"]: [{"text": f"\\boxed{{{answer}}}", "n": 10, "stop": True, "conf": 0.9 if answer == case["target"]
                          else 0.1, "mass": 1.0} for answer in pattern(case)] for case in cases}


class Gates(unittest.TestCase):
    sizes = mv_t1.Sizes(n_eval=50, samples=20, ks=(1, 4, 20), gate_k=4, subsets=300, replicates=400)

    def cases(self):
        return [{"id": f"q{index}", "target": str(index + 1), "prompt": "p", "task": "a"} for index in range(50)]

    def test_flip_threshold_is_ten_percent(self):
        cases = self.cases()[:1]
        sizes = mv_t1.Sizes(n_eval=1, samples=20, ks=(1, 4, 20), gate_k=4, subsets=50, replicates=50)
        for correct, flip in ((1, 0), (2, 1)):
            records = model_records(cases, lambda case: [case["target"]] * correct + ["0"] * 6 + ["5"] * (14 - correct))
            rows, _ = mv_t1.model_readings(cases, records, "v384", "rl", sizes)
            self.assertEqual(rows["q0"]["flip"], flip)  # 10 * c >= samples

    def test_pass_and_fail(self):
        cases = self.cases()
        base = model_records(cases, lambda case: [case["target"]] * 10 + [str(500 + j) for j in range(10)])
        flipping = lambda case: ([case["target"]] * 3 + ["0"] * 10 + [str(600 + j) for j in range(7)]
                                 if int(case["id"][1:]) % 3 == 0 else [case["target"]] * 18 + ["7", "8"])
        summary, verdict, _ = mv_t1.analyse(cases, {"base": base, "rl": model_records(cases, flipping)}, self.sizes)
        self.assertEqual(verdict, "PASS_T1")
        self.assertEqual(summary["gates"]["i_flip"]["count"], 17)
        solid = model_records(cases, lambda case: [case["target"]] * 18 + ["7", "8"])
        _, verdict, _ = mv_t1.analyse(cases, {"base": base, "rl": solid}, self.sizes)
        self.assertEqual(verdict, "FAIL_T1")

    def test_p5_untestable(self):
        cases = self.cases()
        base = model_records(cases, lambda case: [case["target"]] * 20)
        rl = model_records(cases, lambda case: [case["target"]] * 20)
        for case in cases:
            rl[case["id"]][0]["text"] = "plain"
        _, verdict, _ = mv_t1.analyse(cases, {"base": base, "rl": rl}, self.sizes)
        self.assertEqual(verdict, "UNTESTABLE_T1")  # 49 of 50 boxed would pass; 19/20 does not

    def test_won_share_and_tier(self):
        cases = self.cases()
        base = model_records(cases, lambda case: [case["target"]] * 10 + [str(500 + j) for j in range(10)])
        rl = model_records(cases, lambda case: [case["target"]] * 16 + [str(500 + j) for j in range(4)])
        summary, _, _ = mv_t1.analyse(cases, {"base": base, "rl": rl}, self.sizes)
        won = summary["gates"]["iii_won_share"]
        self.assertEqual((won["won_questions"], won["won_gain"], won["total_gain"], won["holds"]), (50, 300, 300, True))
        self.assertEqual(summary["slot2_tier"], "DOWNGRADE")

    def test_vmerge(self):
        cases = self.cases()[:8]
        sizes = mv_t1.Sizes(vmerge_samples=4)
        base = model_records(cases, lambda case: [case["target"], "0", "0", "0"])
        good = model_records(cases, lambda case: [case["target"], case["target"], "0", "0"])
        self.assertTrue(mv_t1.vmerge(cases, {"base": base, "rl": good}, sizes)["holds"])
        self.assertFalse(mv_t1.vmerge(cases, {"base": base, "rl": base}, sizes)["holds"])


class Adapter(unittest.TestCase):
    def test_key_mapping(self):
        self.assertEqual(base_key("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"),
                         ("model.layers.0.self_attn.q_proj.weight", "A"))
        self.assertEqual(base_key("base_model.model.model.layers.3.mlp.down_proj.lora_B.default.weight"),
                         ("model.layers.3.mlp.down_proj.weight", "B"))
        with self.assertRaises(ValueError):
            base_key("model.layers.0.self_attn.q_proj.weight")

    def test_pairs_cover_252_modules(self):
        keys = []
        for name in expected_modules():
            module = name[:-len(".weight")]
            keys += [f"base_model.model.{module}.lora_A.weight", f"base_model.model.{module}.lora_B.weight"]
        pairs = pair_keys(keys)
        self.assertEqual(len(pairs), 252)
        self.assertEqual(set(pairs), expected_modules())
        with self.assertRaises(ValueError):
            pair_keys(keys[:-1])

    def test_adapter_ok_and_find(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / mv_t1.C1_RUN / mv_t1.C1_ADAPTER
            directory.mkdir(parents=True)
            self.assertEqual(mv_t1.find_adapter(tmp)["source"], "retrain")
            config = {"r": 16, "lora_alpha": 32, "target_modules": list(reversed(mv_t1.TARGET_MODULES))}
            (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            (directory / "adapter_model.safetensors").write_bytes(b"x")
            self.assertEqual(mv_t1.find_adapter(tmp)["source"], "reuse")
            (directory / "adapter_config.json").write_text(json.dumps({**config, "use_dora": True}), encoding="utf-8")
            self.assertEqual(mv_t1.find_adapter(tmp)["source"], "retrain")

    def test_stop_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}),
                                                              encoding="utf-8")
            self.assertEqual(mv_t1.stop_ids(tmp), [151643, 151645])


if __name__ == "__main__":
    unittest.main()
