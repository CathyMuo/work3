import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_vocab  # noqa: E402

from work3 import kr_data as kd  # noqa: E402
from work3.kr_lens import Lens, key_hash  # noqa: E402
from work3.rspo_text import question_key  # noqa: E402

VOCAB = make_vocab()[0]


def rows(name, n):
    return [{"question": f"{name} question {i} about Smith", "golden": [f"Answer {i}"],
             "qkey": question_key(f"{name} question {i} about Smith")} for i in range(n)]


TEMPLATE = {"data_source": "nq", "prompt": [{"role": "user", "content": "Answer the question. Question: Who is Ada?\n"}],
            "ability": "fact-reasoning", "reward_model": {"style": "rule", "ground_truth": {"target": ["Lovelace"]}},
            "extra_info": {"split": "test", "index": 0, "tools_kwargs": {"search": {"create_kwargs": {"x": 1}}}}}


class SamplingTest(unittest.TestCase):
    def test_g1_sample_is_500_per_set_by_the_hash_and_independent_of_input_order(self):
        sets = [(name, rows(name, 700)) for name, _ in kd.G1_SETS]
        first = kd.sample_g1(sets)
        self.assertEqual(len(first), 3000)
        self.assertEqual([e["order"] for e in first], list(range(3000)))
        reversed_sets = [(name, list(reversed(r))) for name, r in sets]
        self.assertEqual([e["item"] for e in kd.sample_g1(reversed_sets)], [e["item"] for e in first])
        nq = [e for e in first if e["dataset"] == "nq"]
        keys = [key_hash("g1", "nq", e["qkey"]) for e in nq]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(e["question"].endswith("?") for e in first))
        self.assertEqual(kd.keys_sha256(first), kd.keys_sha256(kd.sample_g1(reversed_sets)))

    def test_dev_set_skips_g1_questions_and_adds_all_of_bamboogle(self):
        sets = [(name, rows(name, 1200)) for name, _ in kd.G1_SETS]
        g1 = kd.sample_g1(sets)
        dev = kd.sample_dev(sets, rows("bamboogle", 125), g1)
        self.assertEqual(len(dev), 3125)
        self.assertFalse({e["item"] for e in dev} & {e["item"] for e in g1})
        self.assertEqual(sum(e["dataset"] == "bamboogle" for e in dev), 125)
        self.assertEqual(sum(e["dataset"] == "nq" for e in dev), 500)

    def test_name_answer_flag(self):
        items = kd.mark_name_answers([{"golden": ["Henderson", "x"]}, {"golden": ["yes"]}, {"golden": ["1999"]}],
                                     VOCAB)
        self.assertEqual([e["name_answer"] for e in items], [True, False, False])

    def test_item_files_round_trip_in_ascii(self):
        with tempfile.TemporaryDirectory() as root:
            items = [{"item": "nq:1", "question": "café?", "golden": ["é"], "order": 0}]
            kd.write_items(Path(root) / "i.jsonl", items)
            self.assertTrue((Path(root) / "i.jsonl").read_bytes().isascii())
            self.assertEqual(kd.read_items(Path(root) / "i.jsonl"), items)


class TrainTest(unittest.TestCase):
    def test_train_selection_size_and_order(self):
        pool = {"nq": rows("nq", 3000), "hotpotqa": rows("hotpotqa", 3000)}
        chosen = kd.select_train(pool, 10)
        self.assertEqual(len(chosen), 100 * 10 + 2000)
        self.assertEqual([r["rank"] for r in chosen], list(range(3000)))
        keys = [key_hash("train", r["dataset"], r["qkey"]) for r in chosen]
        self.assertEqual(keys, sorted(keys))
        with self.assertRaises(kd.DataError):
            kd.select_train({"nq": rows("nq", 5), "hotpotqa": []}, 10)

    def test_kr_table_renames_exactly_the_even_ranks_and_grpo_none(self):
        pool = {"nq": rows("nq", 1600), "hotpotqa": rows("hotpotqa", 1600)}
        chosen = kd.select_train(pool, 10)
        grpo, kr = kd.grpo_assignment(chosen), kd.kr_assignment(chosen, "fic", VOCAB)
        self.assertTrue(all(r["kr_lens"] == "none" and r["kr_seed"] == "" for r in grpo))
        renamed = [r for r in kr if r["kr_lens"] != "none"]
        self.assertEqual(len(renamed), len(chosen) // 2)
        self.assertEqual([r["rank"] for r in renamed], list(range(0, len(chosen), 2)))
        for plain, row in zip(chosen, kr):
            self.assertEqual(plain["item"], row["item"])
            if row["kr_lens"] == "none":
                self.assertEqual((row["question"], row["golden"]), (plain["question"], plain["golden"]))
            else:
                lens = Lens(VOCAB, "fic", row["kr_seed"])
                self.assertEqual(row["question"], lens.rename(plain["question"]))
                self.assertNotIn("smith", row["question"].casefold())
        self.assertEqual(kr[0]["kr_seed"], kd.world_seed("train", chosen[0]["item"], 0))

    def test_closed_book_filter_keeps_order_and_reports(self):
        table = [{"item": f"i{n}"} for n in range(6)]
        kept, report = kd.ra_filter(table, {"i1": 1, "i4": 1}, limit=3)
        self.assertEqual([r["item"] for r in kept], ["i0", "i2", "i3"])
        self.assertEqual((report["removed"], report["kept"]), (2, 3))
        kept, report = kd.ra_filter(table, {"i1": 1}, limit=10)
        self.assertEqual(len(kept), 5)
        self.assertEqual(report["short_of_target"], 5)
        self.assertEqual(kd.n_train(256), 27600)


class RowsTest(unittest.TestCase):
    def test_build_row_replaces_question_and_answers_and_adds_the_lens_fields(self):
        row = kd.build_row(TEMPLATE, "Who is Bob?", ["Marley", "Bob"], "fic", "0123", index=7)
        self.assertEqual(row["prompt"][0]["content"], "Answer the question. Question: Who is Bob?\n")
        self.assertEqual(row["reward_model"]["ground_truth"]["target"], ["Marley", "Bob"])
        self.assertEqual(row["extra_info"]["index"], 7)
        kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
        self.assertEqual((kwargs["x"], kwargs["kr_lens"], kwargs["kr_seed"]), (1, "fic", "0123"))
        self.assertEqual(TEMPLATE["prompt"][0]["content"].count("Ada"), 1)  # the template is not modified

    def test_template_parity_detects_a_structural_difference(self):
        other = kd.build_row(TEMPLATE, "Who is Bob?", ["Marley"])
        other = kd.strip_lens_fields(other)
        other["extra_info"]["index"] = 99
        self.assertEqual(kd.template_parity([other], {"nq": TEMPLATE}), [])
        other["ability"] = "different"
        self.assertEqual(kd.template_parity([other], {"nq": TEMPLATE}), [0])
        self.assertEqual(kd.template_parity([other], {}), [0])

    def test_unreadable_rows_raise_a_reason_code(self):
        with self.assertRaises(kd.DataError) as raised:
            kd.find_question_answers({"prompt": [], "reward_model": {}})
        self.assertEqual(raised.exception.code, "TEMPLATE_PARITY_FAIL")


SCRIPT = """#!/usr/bin/env bash
batch=256
data.train_batch_size=$batch \\
data.train_files=./data/train.parquet \\
data.val_files=./data/test.parquet \\
trainer.total_training_steps=50 \\
trainer.save_freq=10 \\
trainer.max_actor_ckpt_to_keep=2 \\
actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \\
"""


class TemplateTest(unittest.TestCase):
    def test_integers_follow_one_level_of_variables(self):
        self.assertEqual(kd.extract_int(SCRIPT.replace("$batch", "$batch"), "data.train_batch_size"), 256)
        self.assertEqual(kd.extract_int("data.train_batch_size=128 \\\n", "data.train_batch_size"), 128)
        with self.assertRaises(kd.DataError):
            kd.extract_int("nothing here", "data.train_batch_size")

    def test_every_replacement_hits_once_or_becomes_an_override(self):
        text, extra = kd.apply_settings(SCRIPT, {"data.train_files": "/x/a.parquet", "trainer.save_freq": "10",
                                                 "trainer.default_local_dir": "/ck", "trainer.experiment_name": "e"})
        self.assertIn("data.train_files=/x/a.parquet", text)
        self.assertNotIn("./data/train.parquet", text)
        self.assertEqual(extra, ["trainer.default_local_dir=/ck", "trainer.experiment_name=e"])
        self.assertEqual(text.count("data.train_files="), 1)
        with self.assertRaises(kd.DataError) as raised:
            kd.apply_settings(SCRIPT + "data.train_files=other \\\n", {"data.train_files": "/x"})
        self.assertEqual(raised.exception.code, "CONFIG_DIFF_FAIL")

    def test_config_comparison_allows_only_the_listed_differences(self):
        wanted = {"data.train_files": "/x/grpo.parquet", "trainer.experiment_name": "g", "trainer.default_local_dir": "/g"}
        a = kd.apply_settings(SCRIPT, wanted)
        b = kd.apply_settings(SCRIPT, {**wanted, "data.train_files": "/x/kr.parquet", "trainer.experiment_name": "k"})
        self.assertEqual(kd.config_diff(a, b, ("data.train_files", "trainer.experiment_name")), [])
        c = kd.apply_settings(SCRIPT.replace("0.8", "0.7"), wanted)
        self.assertEqual(kd.config_diff(a, c, ("data.train_files",)), ["actor_rollout_ref.rollout.gpu_memory_utilization"])
        self.assertEqual(kd.setting_values(SCRIPT)["trainer.total_training_steps"], "50")


if __name__ == "__main__":
    unittest.main()
