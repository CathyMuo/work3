"""reach_diag_v1 section 2.11: the training side without torch (reach_train)."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from work3 import reach_core, reach_diag, reach_gpu, reach_train
from work3 import reach_selftest as st
from work3.reach_selftest import FakeBackend, World

SIZES = reach_diag.Sizes()
REPO = Path(__file__).resolve().parents[1]


def example(item, rollout, length=100):
    return {"item": item, "rollout": rollout, "length": length}


class Choose(unittest.TestCase):
    def test_too_long_first_then_two_per_question_then_cap(self):
        cands = [example(f"q{i // 3}", i % 3, 5000 if i == 0 else 100) for i in range(30)]
        kept, counts = reach_train.choose(cands, reach_train.sft_key("hqr"), replace(SIZES, arm_cap=6))
        self.assertEqual(counts["too_long"], 1)
        self.assertEqual(len(kept), 6)
        per = {}
        for item in kept:
            per[item["item"]] = per.get(item["item"], 0) + 1
        self.assertLessEqual(max(per.values()), 2)
        self.assertNotIn(("q0", 0), [(item["item"], item["rollout"]) for item in kept])
        ordered = sorted((c for c in cands if c["length"] <= SIZES.max_len), key=reach_train.sft_key("hqr"))
        self.assertEqual(kept[0], ordered[0])

    def test_boundary_length_kept_and_cap_4000(self):
        kept, _ = reach_train.choose([example("a", 0, 4096), example("b", 0, 4097)], reach_train.retain_key, SIZES)
        self.assertEqual([item["item"] for item in kept], ["a"])
        many = [example(f"q{i}", 0) for i in range(4100)]
        kept, counts = reach_train.choose(many, reach_train.sft_key("egr"), SIZES)
        self.assertEqual((len(kept), counts["kept"]), (4000, 4000))

    def test_families_order_differently(self):
        cands = [example(f"q{i}", 0) for i in range(50)]
        hqr, _ = reach_train.choose(cands, reach_train.sft_key("hqr"), SIZES)
        egr, _ = reach_train.choose(cands, reach_train.sft_key("egr"), SIZES)
        self.assertNotEqual([item["item"] for item in hqr], [item["item"] for item in egr])
        self.assertEqual(reach_core.FAMILY["PLA"], reach_core.FAMILY["HQR"])


class Steps(unittest.TestCase):
    def test_eight_plus_eight_cycled(self):
        retain, target = list(range(20)), list(range(100, 110))
        self.assertEqual(reach_train.step_items(retain, target, 0), (list(range(8)), list(range(100, 108))))
        self.assertEqual(reach_train.step_items(retain, target, 2), ([16, 17, 18, 19, 0, 1, 2, 3],
                                                                     [106, 107, 108, 109, 100, 101, 102, 103]))
        self.assertEqual(reach_train.step_items(retain, [], 1)[1], [])

    def test_same_retain_sequence_and_same_hqr_pla_states(self):
        retain = [example(f"r{i}", 0) for i in range(30)]
        hqr = [dict(example(f"h{i}", i % 2), arm="HQR", target=f"relabel {i}") for i in range(12)]
        pla = [dict(item, arm="PLA", target="other") for item in hqr]
        first = reach_train.shuffled(retain, "retain")
        self.assertEqual(first, reach_train.shuffled(retain, "retain"))
        a = reach_train.shuffled(hqr, reach_core.FAMILY["HQR"])
        b = reach_train.shuffled(pla, reach_core.FAMILY["PLA"])
        self.assertEqual([(x["item"], x["rollout"]) for x in a], [(x["item"], x["rollout"]) for x in b])
        self.assertNotEqual([x["target"] for x in a], [x["target"] for x in b])

    def test_learning_rate(self):
        self.assertAlmostEqual(reach_train.lr_at(1), 1e-4 / 30)
        self.assertAlmostEqual(reach_train.lr_at(30), 1e-4)
        self.assertAlmostEqual(reach_train.lr_at(31), 1e-4 * 569 / 570)
        self.assertEqual(reach_train.lr_at(600), 0.0)

    def test_frozen_settings(self):
        self.assertEqual((reach_train.RANK, reach_train.ALPHA, reach_train.STEPS, reach_train.WARMUP,
                          reach_train.PEAK_LR, reach_train.HALF_BATCH, reach_train.CLIP),
                         (16, 32, 600, 30, 1e-4, 8, 1.0))
        self.assertEqual(reach_train.TARGETS, ("q_proj", "k_proj", "v_proj", "o_proj"))


class Passes(unittest.TestCase):
    """O6: a step is cut into passes by padded tokens; the token weights keep 2.11's objective."""

    def test_weights_are_the_two_group_means(self):
        take = [([1] * 10, 6), ([1] * 8, 2)]
        more = [([1] * 20, 15), ([1] * 5, 1), ([1] * 7, 4)]
        found = reach_train.step_sequences(take, more)
        self.assertEqual([label for *_, label in found], ["retain"] * 2 + ["target"] * 3)
        for label, group in (("retain", take), ("target", more)):
            total = sum((len(ids) - prefix) * weight for ids, prefix, weight, name in found if name == label)
            self.assertAlmostEqual(total, 1.0)
        self.assertEqual(reach_train.step_sequences(take, []), reach_train.step_sequences(take, [])[:2])
        self.assertEqual(len(reach_train.step_sequences([], more)), 3)

    def test_passes_cover_the_step_within_the_budget(self):
        items = [([0] * length, 1) for length in (4096, 300, 1200, 2500, 800, 4096, 60, 3000, 1500, 200, 900, 2200,
                                                  1000, 3900, 100, 700)]
        for budget in (reach_train.TOKEN_BUDGET, 8192, 4096, 1):
            passes = reach_train.micro_batches(items, budget)
            self.assertEqual(sorted(len(ids) for part in passes for ids, _ in part),
                             sorted(len(ids) for ids, _ in items))
            for part in passes:
                self.assertTrue(len(part) == 1 or len(part) * max(len(ids) for ids, _ in part) <= budget)
        self.assertEqual(len(reach_train.micro_batches(items, 1)), len(items))
        self.assertLessEqual(len(reach_train.micro_batches(items, reach_train.TOKEN_BUDGET)), 4)
        self.assertEqual(reach_train.micro_batches([], 10), [])

    def test_protocol_batch_unchanged(self):
        self.assertEqual((reach_train.HALF_BATCH, reach_train.STEPS, reach_train.TOKEN_BUDGET), (8, 600, 32768))
        self.assertFalse(hasattr(reach_train, "MICRO"))


class Examples(unittest.TestCase):
    def test_retain_turn_is_reproducible(self):
        record = {"item": "nq:a", "rollout": 3, "turns": [{"t": 1, "action": "search"}, {"t": 2, "action": "invalid"},
                                                          {"t": 3, "action": "answer"}]}
        index = reach_core.reach_seed("ret", "nq:a", 3) % 2
        self.assertEqual(reach_train.retain_turn(record)["t"], [1, 3][index])
        self.assertIsNone(reach_train.retain_turn({"item": "x", "rollout": 0, "turns": [{"action": "invalid"}]}))

    def test_tokenized_checks_the_prefix_length(self):
        rows = st.fake_rows("nq", "train", 200)
        row = next(r for r in rows if st.kind_of(st.item_key("nq", r["qkey"])) == "CORRECT")
        item = st.item_key("nq", row["qkey"])
        backend = FakeBackend(World(), "/fake/policy", "train")
        job = {"id": item, "item": item, "dataset": "nq", "question": row["question"], "golden": row["golden"]}
        record = reach_gpu.task_rsample([job], backend, {"label": "d2", "samples": 1})[0]
        turn = record["turns"][1]
        good = reach_train.example("RET", "d2", job, record, turn["t"], turn["text"], turn["text_tokens"],
                                   turn["ctx_before"])
        (ids, prefix), = reach_train.tokenized([good], backend)
        self.assertEqual(prefix, turn["ctx_before"])
        self.assertEqual(len(ids), good["length"])
        with self.assertRaises(ValueError):
            reach_train.tokenized([dict(good, prefix_len=good["prefix_len"] + 1)], backend)


class NoTorch(unittest.TestCase):
    def test_import_does_not_load_torch(self):
        code = ("import sys; import work3.reach_train, work3.reach_gpu, work3.reach_diag, work3.reach_selftest; "
                "print(json.dumps([m for m in ('torch', 'transformers', 'vllm', 'safetensors') if m in sys.modules]))")
        done = subprocess.run([sys.executable, "-c", "import json; " + code], cwd=REPO, capture_output=True,
                              text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout.strip().splitlines()[-1]), [])

    def test_weight_files_and_stored_dtype(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            header = json.dumps({"__metadata__": {"format": "pt"},
                                 "model.embed_tokens.weight": {"dtype": "F32", "shape": [2, 2],
                                                               "data_offsets": [0, 16]}}).encode()
            for name in ("model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"):
                (root / name).write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
            (root / "config.json").write_text('{"torch_dtype": "bfloat16"}', encoding="utf-8")
            self.assertEqual([path.name for path in reach_train.weight_files(root)],
                             ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
            self.assertEqual(reach_diag.stored_dtype(root), "F32")
            for path in root.glob("*.safetensors"):
                path.unlink()
            self.assertEqual(reach_diag.stored_dtype(root), "bfloat16")


if __name__ == "__main__":
    unittest.main()
