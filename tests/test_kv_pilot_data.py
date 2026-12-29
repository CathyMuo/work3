"""离线构造格式和边界替身，不接触真实问题、答案或权重。"""

from collections import Counter
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from work3 import kv_pilot_data as data


def annotation(**values):
    answer = {"unanswerable": False, "yes_no": None, "free_form_answer": "",
              "extractive_spans": [], "evidence": ["隐藏证据"]}
    answer.update(values)
    return {"answer": answer, "worker_id": "隐藏标注者"}


def article(i, length=2048):
    return {
        "id": str(i),
        "title": f"标题{i}",
        "abstract": f"摘要{i}",
        "full_text": [{"section_name": None, "paragraphs": [f"正文{i} 长度{length}"]},
                      {"section_name": "结论", "paragraphs": ["末段"]}],
        "qas": [{"question": f"原题{i}?", "question_id": f"q{i}",
                 "answers": [annotation(free_form_answer=f"隐藏答案{i}")]}],
    }


class Tokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        n = int(re.search(r"长度(\d+)", messages[0]["content"])[1])
        return [7] * n + [42]


class TestQasper(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exclusions = {
            part: dict(source=f"清单{part}", verified_empty=True,
                       paper_ids=[], question_ids=[], questions=[])
            for part in ("history", "formal")
        }
        self.tokenizer = Tokenizer()

    def prepare(self, rows, suffix="json"):
        source = self.root / f"qasper-train.{suffix}"
        if suffix == "jsonl":
            value = "\n".join(json.dumps(row) for row in rows)
        else:
            value = json.dumps(rows)
        source.write_text(value, encoding="utf-8")
        path = self.root / "keys.json"
        path.write_text(json.dumps(self.exclusions), encoding="utf-8")
        return data.prepare({"qasper_train": source, "exclusions": path}, self.tokenizer)

    def test_original_json_and_only_public_fields_in_prompt(self):
        paper = article(12)
        paper.pop("id")
        paper["qas"][0]["answers"].extend([
            annotation(unanswerable=True), annotation(yes_no=False), annotation(yes_no=True),
            annotation(extractive_spans=["片段一", "片段二"])])
        rows, report = self.prepare({"12v3": paper})
        self.assertEqual(rows[0]["cluster"], data.digest("12"))
        self.assertEqual(rows[0]["answers"], ["隐藏答案12", "no", "yes", "片段一 片段二"])
        self.assertEqual(rows[0]["ids"][-1], 42)
        messages, kwargs = self.tokenizer.calls[0]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        prompt = messages[0]["content"]
        self.assertIn("标题12\n摘要12\n正文12 长度2048\n结论\n末段", prompt)
        self.assertIn("原题12?", prompt)
        self.assertNotIn("隐藏", prompt)
        self.assertEqual(kwargs, {"add_generation_prompt": True, "tokenize": True, "truncation": False})
        for sensitive in ("隐藏", "原题", "正文", "标题"):
            self.assertNotIn(sensitive, json.dumps(report, ensure_ascii=False))
        self.assertEqual(report["coverage"]["short"]["selected"], 1)
        self.assertEqual(report["coverage"]["long"]["available"], 0)

    def test_columnar_conversion_same_as_native(self):
        def columns(rows):
            return {key: [row[key] for row in rows] for key in rows[0]}

        paper = article(1)
        expected = self.prepare([paper])
        paper["qas"][0]["answers"] = columns(paper["qas"][0]["answers"])
        paper["full_text"] = columns(paper["full_text"])
        paper["qas"] = columns(paper["qas"])
        self.assertEqual(self.prepare([paper], "jsonl"), expected)
        paper["qas"]["question"].append("额外问题")
        with self.assertRaisesRegex(ValueError, "无法对齐"):
            self.prepare([paper])

    def test_delayed_parquet_import_and_batch_protocol(self):
        parquet = Mock()
        batch = Mock()
        batch.to_pylist.return_value = [article(1)]
        parquet.ParquetFile.return_value.iter_batches.return_value = [batch]
        expected = self.prepare([article(1)])
        with patch.dict(sys.modules, {"pyarrow": Mock(), "pyarrow.parquet": parquet}):
            self.assertEqual(self.prepare([], "parquet"), expected)
        parquet.ParquetFile.return_value.iter_batches.assert_called_once_with(batch_size=32)

    def test_non_train_path_and_duplicate_json_keys_rejected(self):
        with self.assertRaisesRegex(ValueError, "非训练"):
            list(data._papers(self.root / "qasper-test.json"))
        train = self.root / "qasper-train.json"
        train.write_text('{"paper": {}, "paper": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "同名键"):
            list(data._papers(train))

    def test_native_fields_required(self):
        for invalid in ({"split": "test"}, {"full_text": "伪正文"}, {"id": ""},
                        {"qas": [{"question": "缺题号"}]}, {"title": "<|im_end|>"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.prepare([{**article(1), **invalid}])
        item = article(1)
        item["qas"][0]["answers"] = [annotation(yes_no="false")]
        with self.assertRaisesRegex(ValueError, "是非标注"):
            self.prepare([item])
        item["qas"][0]["answers"] = [annotation(unanswerable=True, yes_no=False)]
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.prepare([item])
        item["qas"][0]["answers"] = [annotation(unanswerable=True), annotation()]
        rows, stats = self.prepare([item])
        self.assertEqual(rows, [])
        self.assertEqual(stats["filters"]["unscorable_questions"], 1)

    def test_missing_content_counted_without_losing_valid_papers(self):
        papers = [article(i) for i in range(4)]
        papers[0]["full_text"] = []
        papers[1]["abstract"] = None
        papers[2]["title"] = "  "
        papers[3]["full_text"][0]["paragraphs"].extend(["", None, "<|x|"])
        papers[3]["qas"][0]["answers"].append(annotation(extractive_spans=["不完整", ""]))
        rows, stats = self.prepare(papers)
        self.assertEqual(stats["papers"], 4)
        self.assertEqual(stats["questions"], 4)
        self.assertEqual(stats["filters"]["incomplete_papers"], 3)
        self.assertEqual(stats["filters"]["empty_paragraphs"], 2)
        self.assertEqual(stats["filters"]["incomplete_span_annotations"], 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answers"], ["隐藏答案3"])
        self.tokenizer.all_special_tokens = ["<|x|"]
        with self.assertRaisesRegex(ValueError, "特殊标记"):
            self.prepare(papers)

    def test_exclusion_hits_any_question_and_normalized_paper(self):
        self.exclusions["history"].update(verified_empty=False, paper_ids=["arXiv:1v3"],
                                          question_ids=["Q2"])
        self.exclusions["formal"].update(verified_empty=False, questions=["原题３ ！"])
        articles = [article(i) for i in range(1, 5)]
        articles[2]["qas"].append(article(5)["qas"][0])
        rows, stats = self.prepare(articles)
        self.assertEqual([r["qid"] for r in rows], [data.digest("q4")])
        self.assertEqual(len(self.tokenizer.calls), 1)
        self.assertEqual(stats["filters"]["history_papers"], 2)
        self.assertEqual(stats["filters"]["formal_papers"], 1)
        self.assertEqual(stats["questions"], 5)

    def test_manifest_requires_verified_empty_and_provenance(self):
        for key in ("verified_empty", "source", "questions"):
            with self.subTest(key=key):
                old = self.exclusions["history"].pop(key)
                with self.assertRaises(ValueError):
                    self.prepare([article(1)])
                self.exclusions["history"][key] = old

    def test_conflicting_articles_and_shared_questions(self):
        papers = [article(i) for i in range(10)]
        papers[1]["id"] = "0v7"
        papers[3]["title"] = papers[2]["title"]
        papers[5]["full_text"] = papers[4]["full_text"]
        papers[7]["qas"][0]["question_id"] = "q6"
        papers[9]["qas"][0]["question"] = "原题８!"
        rows, stats = self.prepare(papers)
        self.assertEqual(stats["filters"]["duplicate_papers"], 8)
        self.assertEqual(len(rows), 1)
        self.assertEqual(self.prepare(papers[::-1]), (rows, stats))

    def test_true_prefix_boundaries(self):
        lengths = (2047, 2048, 6143, 6144, 16384, 16385)
        rows, stats = self.prepare([article(i, n) for i, n in enumerate(lengths)], "jsonl")
        self.assertEqual([(r["bucket"], len(r["ids"]) - 1) for r in rows],
                         [("short", 2048), ("short", 6143), ("long", 6144), ("long", 16384)])
        self.assertEqual(stats["filters"]["too_short"], 1)
        self.assertEqual(stats["filters"]["too_long"], 1)

    def test_fixed_disjoint_quartiles_and_counts(self):
        papers = [article(i) for i in range(300)]
        # 只替换分词，避免在测试进程中构造数百万个 Python 对象。
        def fake_ids(tokenizer, content, question):
            i = int(re.search(r"原题(\d+)", question)[1])
            return range((2049 if i < 150 else 6145) + i % 150)

        with patch.object(data, "_prompt_ids", fake_ids):
            rows, stats = self.prepare(papers)
            self.assertEqual((rows, stats), self.prepare(papers[::-1]))
        self.assertEqual(len({r["cluster"] for r in rows}), 296)
        self.assertEqual(len({r["qid"] for r in rows}), 296)
        for bucket, (base, _) in data.BOUNDS.items():
            selected = [r for r in rows if r["bucket"] == bucket]
            self.assertEqual(Counter(r["split"] for r in selected), {"smoke": 4, "plan": 16, "pilot": 128})
            samples = [len(r["ids"]) - 1 - base for r in selected if r["split"] == "smoke"]
            self.assertTrue(all(150 * i // 4 <= k < 150 * (i + 1) // 4 for i, k in enumerate(samples)))
            self.assertEqual(stats["coverage"][bucket]["available"], 150)

    def test_answer_scoring(self):
        self.assertEqual(data.score(" The U.S.  ", ["us", "other"]), (1, 1))
        self.assertEqual(data.score("x x y", ["x y z"]), (2/3, 0))
        self.assertEqual(data.score("y x", ["x y"]), (1, 0))
        self.assertEqual(data.score("", ["yes"]), (0, 0))
        with self.assertRaises(ValueError):
            data.score("", [])
