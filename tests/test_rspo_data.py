"""rspo_diag_v1: training rows, de-duplication, the source rule R1 and the S1 sample."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from work3 import rspo_data as d
from work3.rspo_text import key_hash, question_key


def rows(name, count, prefix="question"):
    return [{"id": f"{name}_{i}", "question": f"{prefix} {name} number {i}", "golden_answers": [f"answer {i}"]}
            for i in range(count)]


def write(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(item) + "\n" for item in items).encode("utf-8"))


class ValidRowTest(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(d.valid_row(" q ", [" a ", "", 3, None, "b"]), (" q ", ["a", "b"]))
        for question, answers in (("", ["a"]), ("   ", ["a"]), (None, ["a"]), (5, ["a"]), ("q", []), ("q", None),
                                  ("q", "a"), ("q", ["", "  "]), ("q", [1, 2])):
            self.assertIsNone(d.valid_row(question, answers), (question, answers))


class DedupeTest(unittest.TestCase):
    def test_every_copy_is_dropped(self):
        entries = [{"qkey": key} for key in ("a", "b", "a", "c", "a", "d", "d")]
        unique, dropped = d.dedupe(entries)
        self.assertEqual([row["qkey"] for row in unique], ["b", "c"])
        self.assertEqual(dropped, 5)

    def test_read_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            items = rows("nq", 4) + [{"question": "Question  NQ Number 1??", "golden_answers": ["x"]},
                                     {"question": "empty", "golden_answers": []},
                                     {"question": "q" * 500, "golden_answers": ["y"], "metadata": {"k": "v"}}]
            write(path, items)
            path.write_bytes(path.read_bytes() + b"not json\n[1]\n")
            found = d.read_flashrag(path)
        stats = found["stats"]
        self.assertEqual(stats["lines"], 9)
        self.assertEqual(stats["parse_errors"], 2)
        self.assertEqual(stats["valid"], 6)
        self.assertEqual(stats["dup_rows_dropped"], 2)  # "nq number 1" appears twice
        self.assertEqual(stats["unique_valid"], 4)
        self.assertEqual(stats["fields"], {"id": 4, "question": 7, "golden_answers": 7, "metadata": 1})
        self.assertEqual(len(stats["samples"]), 3)
        self.assertEqual(found["rows"][0]["qkey"], question_key("question nq number 0"))

    def test_samples_are_clipped_and_ascii(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            write(path, [{"question": "é" * 500, "golden_answers": ["z" * 500]}])
            sample = d.read_flashrag(path)["stats"]["samples"][0]
        self.assertTrue(all(value.isascii() for value in sample.values()))
        self.assertEqual(sample["question"], "\\u00e9" * 200)
        self.assertTrue(sample["golden_answers"].startswith('[\\"zzz'))


class SampleTest(unittest.TestCase):
    def test_order_independent_and_sample_order(self):
        data = {name: [{"question": r["question"], "golden": r["golden_answers"],
                        "qkey": question_key(r["question"])} for r in rows(name, 30)] for name in d.DATASETS}
        first = d.sample_s1(data, 10)
        shuffled = {name: random.Random(3).sample(data[name], len(data[name])) for name in data}
        self.assertEqual(d.sample_s1(shuffled, 10), first)
        self.assertEqual([x["dataset"] for x in first], ["nq"] * 10 + ["hotpotqa"] * 10)
        self.assertEqual([x["order"] for x in first], list(range(20)))
        self.assertEqual([x["item"] for x in first[:10]],
                         [x["item"] for x in sorted(first[:10], key=lambda x: key_hash("s1", "nq", x["qkey"]))])
        self.assertTrue(all(x["question"].endswith("?") for x in first))

    def test_flashrag_and_parquet_shapes_give_the_same_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            jsonl = {}
            for name in d.DATASETS:
                write(Path(folder) / name / "train.jsonl", rows(name, 20))
                jsonl[name] = d.read_flashrag(Path(folder) / name / "train.jsonl")["rows"]
            parquet_rows = [{"data_source": name, "prompt": [{"role": "user", "content":
                             "Answer the given question. Question: " + r["question"] + "?\n"}],
                             "reward_model": {"ground_truth": {"target": r["golden_answers"]}}}
                            for name in d.DATASETS for r in rows(name, 20)] + [{"data_source": "other"}]
            found = d.read_parquet_train(Path(folder) / "train.parquet", rows=parquet_rows)
        self.assertEqual(found["other_data_source_rows"], 1)
        sample = found["nq"]["stats"]["samples"][0]
        self.assertTrue(sample["question"].startswith("question nq number"))
        self.assertTrue(sample["golden_answers"].startswith('[\\"answer'))
        from_parquet = {name: found[name]["rows"] for name in d.DATASETS}
        self.assertEqual([x["item"] for x in d.sample_s1(jsonl, 5)], [x["item"] for x in d.sample_s1(from_parquet, 5)])
        self.assertEqual([x["golden"] for x in d.sample_s1(jsonl, 5)],
                         [x["golden"] for x in d.sample_s1(from_parquet, 5)])

    def test_parquet_columns_take_precedence(self):
        row = {"data_source": "nq", "question": "from the column", "golden_answers": ["yes"],
               "prompt": [{"content": "Question: from the prompt"}]}
        found = d.read_parquet_train("missing.parquet", rows=[row])
        self.assertEqual(found["nq"]["rows"][0]["question"], "from the column")
        self.assertEqual(found["nq"]["rows"][0]["golden"], ["yes"])

    def test_parquet_prompt_takes_the_last_marker(self):
        row = {"data_source": "nq", "prompt": [{"content": "Question: first. Question: second one?\n"}],
               "golden_answers": ["a"]}
        found = d.read_parquet_train("missing.parquet", rows=[row, {"data_source": "nq", "prompt": [{}]}])
        self.assertEqual([r["question"] for r in found["nq"]["rows"]], ["second one?"])
        self.assertEqual(found["nq"]["stats"]["lines"], 2)

    def test_keys_hash_depends_on_order(self):
        items = [{"item": "nq:1"}, {"item": "nq:2"}]
        self.assertNotEqual(d.sample_keys_sha256(items), d.sample_keys_sha256(items[::-1]))
        self.assertEqual(len(d.sample_keys_sha256(items)), 64)


class ResolveTest(unittest.TestCase):
    def test_three_branches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in d.DATASETS:
                write(root / name / "train.jsonl", rows(name, 12))
            found = d.resolve_train(root, [], min_unique=10)
            self.assertEqual(found["source"], "flashrag")
            self.assertEqual(len(found["rows"]["nq"]), 12)
            self.assertIsNone(found["other"])
            parquet = root / "train.parquet"
            parquet.write_bytes(b"stand-in")
            stand_in = [{"data_source": name, "question": f"parquet {name} {i}", "golden_answers": ["x"]}
                        for name in d.DATASETS for i in range(40)]
            with mock.patch.object(d, "_parquet_rows", lambda path: iter(stand_in)):
                both = d.resolve_train(root, [str(parquet)], min_unique=10)
                self.assertEqual(both["source"], "flashrag")
                self.assertEqual(len(both["other"]["nq"]), 40)
                fallback = d.resolve_train(root, [str(root / "absent.parquet"), str(parquet)], min_unique=30)
                self.assertEqual(fallback["source"], "parquet")
                self.assertEqual(len(fallback["rows"]["hotpotqa"]), 40)
                self.assertIsNotNone(fallback["stats"]["parquet"]["nq"]["sha256"])
                neither = d.resolve_train(root, [str(parquet)], min_unique=100)
                self.assertIsNone(neither["source"])
                self.assertEqual(neither["rows"], {"nq": [], "hotpotqa": []})

    def test_missing_files_and_unreadable_parquet(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root / "nq" / "train.jsonl", rows("nq", 5))
            broken = root / "train.parquet"
            broken.write_bytes(b"not a parquet file")
            found = d.resolve_train(root, [str(broken)], min_unique=3)
        self.assertIsNone(found["source"])
        self.assertTrue(found["stats"]["flashrag"]["hotpotqa"]["missing"])
        self.assertIn("error", found["stats"]["parquet"])

    def test_eval_sets_are_only_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root / "nq" / "test.jsonl", rows("nq", 3))
            found = d.inventory_eval_sets(root)
        self.assertEqual(len(found), 7)
        self.assertEqual(found["nq/test"]["unique_valid"], 3)
        self.assertFalse(found["bamboogle/test"]["present"])
        self.assertNotIn("rows", found["nq/test"])


if __name__ == "__main__":
    unittest.main()
