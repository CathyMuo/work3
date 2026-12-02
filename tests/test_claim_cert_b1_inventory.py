import hashlib
import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from work3 import claim_cert_b1_inventory as inventory
from work3.claim_cert_diag import unpack

# the protocol's sizes scaled down by 100 so that the rules can be exercised on a few hundred rows
SMALL = {"formal_min": 80, "train_only_per_class": 60, "pilot_per_class": 20, "pilot_per_class_from_dev": 15,
         "base_rate_low": 0.30, "base_rate_high": 0.80, "floor_claims": 40, "floor_per_class": 10}


def rows_of(split, count, true_every=2, start=0):
    """FlashRAG-style rows: id, question, golden_answers, metadata."""
    return [{"id": f"c{start + index}", "question": f"The {split} statement number {start + index} holds.",
             "golden_answers": ["SUPPORTS" if (start + index) % true_every == 0 else "REFUTES"], "metadata": {}}
            for index in range(count)]


def records_of(split, rows):
    """The records scan_file hands to resolve()."""
    return [{"split": split, "key": f"{split}:{row['id']}", "text": row["question"],
             "labels": row["golden_answers"]} for row in rows]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def audit_text(items=120, changed=None, padded=None):
    """An audit.md in the layout of the first experiment's export."""
    lines = ["# 论断标签盲审", "", "判断选项：", "", "1. 正确", ""]
    for number in range(1, items + 1):
        answer = "Paris" if number != changed else "Lyon"
        tail = "   " if number == padded else ""
        lines += [f"## 第 {number} 条", "- 关系：capital", f"- 问题：What is the capital of country {number}?",
                  f"- 模型答案：{answer}{tail}", "- 判断：", ""]
    return "\n".join(lines) + "\n"


class Scan(unittest.TestCase):
    def test_scan_file_reports_fields_labels_and_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dev.jsonl"
            write_jsonl(path, rows_of("dev", 6))
            stats, records = inventory.scan_file(path)
            self.assertEqual((stats["file"], stats["split"], stats["rows"], stats["parse_errors"]),
                             ("dev.jsonl", "dev", 6, 0))
            self.assertEqual(stats["bytes"], path.stat().st_size)
            self.assertEqual(stats["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(sorted(stats["fields"]), ["golden_answers", "id", "metadata", "question"])
            self.assertEqual(stats["fields"]["golden_answers"], {"rows": 6, "types": {"list[str]": 6}})
            self.assertEqual((stats["id_field"], stats["text_field"], stats["label_field"]),
                             ("id", "question", "golden_answers"))
            self.assertEqual(stats["ids"], {"unique": 6, "missing": 0, "key_source": "id"})
            self.assertEqual(stats["labels"]["per_row"], {"1": 6})
            self.assertEqual(sorted(stats["labels"]["top_first"]), [["REFUTES", 3], ["SUPPORTS", 3]])
            self.assertEqual(stats["text"]["ends_with_question_mark"], 0.0)
            self.assertEqual(len(stats["samples"]), inventory.SAMPLES)
            self.assertTrue(all(len(sample) <= inventory.SAMPLE_CHARS for sample in stats["samples"]))
            self.assertEqual([record["key"] for record in records][:2], ["dev:c0", "dev:c1"])
            self.assertEqual(records[0]["labels"], ["SUPPORTS"])
            self.assertEqual({record["split"] for record in records}, {"dev"})
            json.dumps(stats)  # everything in the statistics is plain JSON

    def test_fields_are_found_in_other_layouts(self):
        self.assertEqual(inventory.label_values({"output": [{"answer": "SUPPORTS", "provenance": []}]}),
                         ("output", ["SUPPORTS"]))
        self.assertEqual(inventory.label_values({"label": " REFUTES "}), ("label", ["REFUTES"]))
        self.assertEqual(inventory.label_values({"golden_answers": [True]}), ("golden_answers", ["true"]))
        self.assertEqual(inventory.label_values({"answer": 3}), ("answer", ["3"]))
        self.assertEqual(inventory.label_values({"golden_answers": []}), ("golden_answers", []))
        self.assertEqual(inventory.label_values({"question": "x"}), (None, []))
        self.assertEqual(inventory.text_value({"claim": "Water is wet."}), ("claim", "Water is wet."))
        self.assertEqual(inventory.text_value({"question": "  ", "text": "kept"}), ("text", "kept"))
        self.assertEqual(inventory.id_value({"qid": 7}), ("qid", "7"))
        self.assertEqual(inventory.id_value({"id": True}), (None, None))
        self.assertEqual(inventory.kind([{"a": 1}, "b"]), "list[dict|str]")

    def test_split_names(self):
        self.assertEqual([inventory.split_name(stem) for stem in
                          ("train", "dev", "validation", "fever_test", "Train-00000", "notes")],
                         ["train", "dev", "dev", "test", "train", "notes"])

    def test_bad_lines_and_repeated_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            rows = rows_of("train", 4)
            rows[3]["id"] = rows[0]["id"]
            text = "".join(json.dumps(row) + "\n" for row in rows)
            path.write_text(text.replace("\n", "\nnot json\n", 1) + "\n[1, 2]\n", encoding="utf-8")
            stats, records = inventory.scan_file(path)
            self.assertEqual((stats["rows"], stats["parse_errors"], stats["first_error_line"]), (4, 2, 2))
            self.assertEqual(stats["ids"]["key_source"], "line")  # an id repeats, so keys fall back to line numbers
            self.assertEqual([record["key"] for record in records], ["train:#1", "train:#3", "train:#4", "train:#5"])

    def test_json_array_files(self):
        with tempfile.TemporaryDirectory() as folder:
            array, other = Path(folder) / "hover_dev.json", Path(folder) / "info.json"
            array.write_text(json.dumps([{"uid": "a", "claim": "X is Y.", "label": "SUPPORTED"},
                                         {"uid": "b", "claim": "X is Z.", "label": "NOT_SUPPORTED"}]),
                             encoding="utf-8")
            other.write_text(json.dumps({"version": 1}), encoding="utf-8")
            stats, records = inventory.scan_file(array)
            self.assertEqual((stats["rows"], stats["id_field"], stats["text_field"], stats["label_field"]),
                             (2, "uid", "claim", "label"))
            self.assertEqual([record["key"] for record in records], ["hover_dev:a", "hover_dev:b"])
            stats, records = inventory.scan_file(other)
            self.assertEqual((stats["rows"], records, stats["note"]), (0, [], "顶层不是数组，未解析"))


class Rules(unittest.TestCase):
    def test_frozen_values(self):
        self.assertEqual(inventory.RULES, {"formal_min": 8000, "train_only_per_class": 6000, "pilot_per_class": 2000,
                                           "pilot_per_class_from_dev": 1500, "base_rate_low": 0.30,
                                           "base_rate_high": 0.80, "floor_claims": 4000, "floor_per_class": 1000})
        self.assertEqual(inventory.PROTOCOL, "claim_cert_b1_v1")
        self.assertEqual(inventory.order("pilot", "train:17"),
                         hashlib.sha256(b"claim_cert_b1:pilot:train:17").hexdigest())
        self.assertEqual(inventory.normalise("  The  Sky\tIS blue.\n"), "the sky is blue.")

    def test_label_mapping(self):
        truth = inventory.truth_of
        self.assertEqual([truth([value]) for value in ("SUPPORTS", " supported ", "REFUTES", "Refuted")],
                         ["true", "true", "false", "false"])
        self.assertEqual([truth([value]) for value in ("NOT ENOUGH INFO", "not_enough_info", "NEI")], ["dropped"] * 3)
        self.assertEqual(truth([]), "unlabelled")
        self.assertEqual(truth(["MAYBE"]), "unknown")
        self.assertEqual(truth(["SUPPORTS", "REFUTES"]), "unknown")
        self.assertEqual(truth(["SUPPORTS", "supports"]), "true")
        self.assertEqual((truth(["NOT_SUPPORTED"]), truth(["NOT_SUPPORTED"], backup=True)), ("unknown", "false"))

    def test_unregistered_label_is_reported_and_nei_is_dropped(self):
        dev, train = rows_of("dev", 100), rows_of("train", 200)
        dev[0]["golden_answers"], dev[1]["golden_answers"] = ["NOT ENOUGH INFO"], ["MAYBE"]
        result = inventory.resolve(records_of("dev", dev) + records_of("train", train), SMALL)
        self.assertEqual(result["status"], "mismatch")
        self.assertTrue(any(issue.startswith("R1") and "MAYBE" in issue for issue in result["issues"]))
        self.assertEqual(result["label_status_by_split"]["dev"], {"dropped": 1, "false": 49, "true": 49, "unknown": 1})
        self.assertEqual(result["formal"]["claims"], 98)

    def test_duplicates_and_opposite_labels(self):
        dev, train = rows_of("dev", 100), rows_of("train", 200)
        dev[10]["question"] = dev[12]["question"].upper() + "  "      # same text, same label: one of them is kept
        dev[20]["question"] = dev[21]["question"]                      # same text, opposite labels: both go
        train[30]["question"] = dev[40]["question"]                    # also in dev: stays out of every set
        train[50]["question"] = train[51]["question"]                  # opposite labels inside train
        result = inventory.resolve(records_of("dev", dev) + records_of("train", train), SMALL, with_keys=True)
        self.assertEqual(result["r2"], {"texts_with_opposite_labels": 2, "rows_dropped_for_opposite_labels": 4,
                                        "duplicate_rows_dropped": 1, "train_rows_sharing_text_with_dev": 1,
                                        "rows_without_text": 0})
        formal, everything = result["keys"]["formal"], sum(result["keys"].values(), [])
        self.assertIn("dev:c10", formal)     # of the two copies, the smaller key stays
        self.assertNotIn("dev:c12", formal)
        self.assertFalse({"dev:c20", "dev:c21", "train:c30", "train:c50", "train:c51"} & set(everything))
        self.assertEqual(result["formal"]["claims"], 97)

    def test_dev_is_the_formal_set_and_the_pool_comes_from_train(self):
        result = inventory.resolve(records_of("dev", rows_of("dev", 100)) + records_of("train", rows_of("train", 200)),
                                   SMALL, with_keys=True)
        self.assertEqual((result["status"], result["issues"]), ("resolved", []))
        self.assertEqual(result["r3"], {"branch": "dev", "from_dev": 100, "from_train": 0})
        self.assertEqual((result["formal"]["claims"], result["formal"]["true"], result["formal"]["true_share"]),
                         (100, 50, 0.5))
        pilot, reserve = result["r4"]["pilot"], result["r5"]["reserve"]
        self.assertEqual((result["r4"]["branch"], pilot["true"], pilot["false"], reserve["claims"]),
                         ("train", 20, 20, 160))
        keys = result["keys"]
        self.assertTrue(all(key.startswith("dev:") for key in keys["formal"]))
        self.assertTrue(all(key.startswith("train:") for key in keys["pilot"] + keys["reserve"]))
        self.assertFalse(set(keys["pilot"]) & set(keys["reserve"]))
        expected = sorted(sorted((f"train:c{index}" for index in range(0, 200, 2)),
                                 key=lambda key: inventory.order("pilot", key))[:20])
        self.assertEqual(sorted(key for key in keys["pilot"] if int(key.split(":c")[1]) % 2 == 0), expected)
        self.assertEqual((result["r6"], result["r7"]),
                         ({"true_share_before": 0.5, "balanced": False, "rows_removed": 0}, {"size_ok": True}))

    def test_short_dev_is_topped_up_from_train(self):
        result = inventory.resolve(records_of("dev", rows_of("dev", 50)) + records_of("train", rows_of("train", 200)),
                                   SMALL, with_keys=True)
        self.assertEqual(result["r3"], {"branch": "dev+train", "from_dev": 50, "from_train": 30})
        self.assertEqual((result["formal"]["claims"], result["r4"]["pilot"]["claims"],
                          result["r5"]["reserve"]["claims"]), (80, 40, 130))
        sets = [set(result["keys"][name]) for name in ("formal", "pilot", "reserve")]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.assertEqual(result["status"], "resolved")

    def test_without_a_labelled_dev_everything_comes_from_train(self):
        dev = [{**row, "golden_answers": []} for row in rows_of("dev", 100)]  # a blind split
        result = inventory.resolve(records_of("dev", dev) + records_of("train", rows_of("train", 300)), SMALL)
        self.assertEqual(result["label_status_by_split"]["dev"], {"unlabelled": 100})
        self.assertEqual(result["r3"], {"branch": "train", "from_dev": 0, "from_train": 120})
        self.assertEqual((result["formal"]["true"], result["formal"]["false"], result["r4"]["pilot"]["claims"],
                          result["r5"]["reserve"]["claims"]), (60, 60, 40, 140))

    def test_without_train_the_pool_comes_from_dev(self):
        result = inventory.resolve(records_of("dev", rows_of("dev", 200)), SMALL)
        self.assertEqual((result["r3"]["branch"], result["r4"]["branch"]), ("dev-minus-pilot", "dev"))
        self.assertEqual((result["r4"]["pilot"]["true"], result["r4"]["pilot"]["false"], result["formal"]["claims"],
                          result["r5"]["reserve"]["claims"]), (15, 15, 170, 0))
        empty = inventory.resolve(records_of("test", rows_of("test", 50)), SMALL)
        self.assertEqual((empty["status"], empty["formal"]["claims"], empty["r3"]["branch"]), ("mismatch", 0, None))

    def test_selection_is_stable_and_follows_the_data(self):
        records = records_of("dev", rows_of("dev", 100)) + records_of("train", rows_of("train", 200))
        first = inventory.resolve(records, SMALL)
        shuffled = list(records)
        random.Random(3).shuffle(shuffled)
        second = inventory.resolve(shuffled, SMALL)
        self.assertEqual(first, second)
        smaller = inventory.resolve(records[:-1], SMALL)
        self.assertNotEqual((first["r4"]["pilot"]["keys_sha256"], first["r5"]["reserve"]["keys_sha256"]),
                            (smaller["r4"]["pilot"]["keys_sha256"], smaller["r5"]["reserve"]["keys_sha256"]))
        self.assertEqual(first["formal"]["keys_sha256"], smaller["formal"]["keys_sha256"])

    def test_base_rate_outside_the_range_is_balanced(self):
        dev = rows_of("dev", 200, true_every=1)
        for row in dev[:20]:
            row["golden_answers"] = ["REFUTES"]
        result = inventory.resolve(records_of("dev", dev) + records_of("train", rows_of("train", 200)), SMALL,
                                   with_keys=True)
        self.assertEqual(result["r6"], {"true_share_before": 0.9, "balanced": True, "rows_removed": 160})
        self.assertEqual((result["formal"]["claims"], result["formal"]["true"], result["formal"]["true_share"]),
                         (40, 20, 0.5))
        kept = sorted(sorted((f"dev:c{index}" for index in range(20, 200)),
                             key=lambda key: inventory.order("balance", key))[:20])
        self.assertEqual(sorted(key for key in result["keys"]["formal"] if int(key.split(":c")[1]) >= 20), kept)
        self.assertEqual(result["status"], "resolved")

    def test_size_floor_and_short_pool(self):
        result = inventory.resolve(records_of("dev", rows_of("dev", 20)) + records_of("train", rows_of("train", 10)),
                                   SMALL)
        self.assertEqual(result["r3"], {"branch": "dev+train", "from_dev": 20, "from_train": 10})
        self.assertEqual((result["r7"], result["status"]), ({"size_ok": False}, "mismatch"))
        self.assertTrue(any(issue.startswith("R7") for issue in result["issues"]))
        self.assertTrue(any(issue.startswith("R4") for issue in result["issues"]))

    def test_backup_testbed_labels(self):
        dev = [{**row, "golden_answers": ["SUPPORTED" if index % 2 == 0 else "NOT_SUPPORTED"]}
               for index, row in enumerate(rows_of("dev", 100))]
        records = records_of("dev", dev) + records_of("train", rows_of("train", 200))
        self.assertEqual(inventory.resolve(records, SMALL)["status"], "mismatch")
        result = inventory.resolve(records, SMALL, backup=True)
        self.assertEqual((result["status"], result["backup_labels"], result["formal"]["false"]),
                         ("resolved", True, 50))


class AuditItems(unittest.TestCase):
    def test_blocks_cover_the_file_and_locate_a_change(self):
        original = audit_text().encode("utf-8")
        rows = inventory.audit_items(original)
        self.assertEqual(rows[0], {"item": "file", "bytes": len(original), "lines": original.count(b"\n"),
                                   "sha256": hashlib.sha256(original).hexdigest(),
                                   "canonical_sha256": rows[0]["canonical_sha256"]})
        self.assertEqual([row["item"] for row in rows[1:]], list(range(121)))  # item 0 is the text before item 1
        self.assertEqual(sum(row["bytes"] for row in rows[1:]), len(original))
        self.assertEqual(sum(row["lines"] for row in rows[1:]), original.count(b"\n"))
        changed = inventory.audit_items(audit_text(changed=37).encode("utf-8"))
        self.assertEqual([row["item"] for row, other in zip(rows[1:], changed[1:]) if row != other], [37])
        padded = inventory.audit_items(audit_text(padded=58).encode("utf-8"))
        differing = [(row["item"], row["sha256_16"] != other["sha256_16"], row["canonical_16"] != other["canonical_16"])
                     for row, other in zip(rows[1:], padded[1:]) if row != other]
        self.assertEqual(differing, [(58, True, False)])  # trailing spaces change the raw checksum only
        self.assertEqual(rows[0]["canonical_sha256"], padded[0]["canonical_sha256"])


class Run(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.root, self.out = self.base / "FlashRAG_datasets", self.base / "progress" / inventory.RUN_NAME
        write_jsonl(self.root / "fever" / "train.jsonl", rows_of("train", 200))
        write_jsonl(self.root / "fever" / "dev.jsonl", rows_of("dev", 100))
        write_jsonl(self.root / "fever" / "test.jsonl", [{**row, "golden_answers": []} for row in rows_of("test", 20)])
        write_jsonl(self.root / "boolq" / "dev.jsonl",
                    [{"id": "0", "question": "is the sky blue?", "golden_answers": [True]}])
        write_jsonl(self.root / "popqa" / "test.jsonl", [{"id": "0", "question": "q", "golden_answers": ["a"]}])
        (self.root / "README.txt").write_text("notes\n", encoding="utf-8")
        patcher = mock.patch.dict(inventory.RULES, SMALL)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_run_writes_the_bundle_and_passes(self):
        line, code = inventory.run_inventory(self.root, self.out)
        self.assertEqual((code, line["verdict"], line["resolution"]), (0, "PASS", "resolved"))
        self.assertEqual(line["checks"], {"root_listed": True, "resolve_dataset_found": True, "files_parsed": True,
                                          "bundle_within_limit": True})
        self.assertEqual(sorted(path.name for path in self.out.iterdir()),
                         ["inventory.json", "inventory.md", "return_bundle.txt"])
        bundle = (self.out / "return_bundle.txt").read_bytes()
        self.assertEqual((line["bundle_bytes"], line["bundle_sha256"]),
                         (len(bundle), hashlib.sha256(bundle).hexdigest()))
        self.assertNotIn(str(self.base), bundle.decode("utf-8"))  # no absolute path leaves the machine
        result = json.loads((self.out / "inventory.json").read_text(encoding="utf-8"))
        self.assertEqual([entry["name"] for entry in result["root"]], ["README.txt", "boolq", "fever", "popqa"])
        self.assertEqual(result["root"][2]["data_files"], ["dev.jsonl", "test.jsonl", "train.jsonl"])
        self.assertEqual(result["meta"]["root_name"], "FlashRAG_datasets")
        present = {entry["name"]: entry["present"] for entry in result["datasets"]}
        self.assertEqual(present, {**{name: False for name in inventory.DEFAULT_DATASETS}, "fever": True,
                                   "boolq": True})
        fever = next(entry for entry in result["datasets"] if entry["name"] == "fever")
        self.assertEqual([(stats["split"], stats["rows"]) for stats in fever["files"]],
                         [("dev", 100), ("test", 20), ("train", 200)])
        self.assertEqual(result["resolution"]["label_status_by_split"]["test"], {"unlabelled": 20})
        self.assertEqual(result["resolution"]["formal"]["claims"], 100)
        self.assertNotIn("keys", result["resolution"])
        text = (self.out / "inventory.md").read_text(encoding="utf-8")
        self.assertIn("## fever", text)
        self.assertIn("按协议 R1–R7 取值", text)
        report = unpack(self.out / "return_bundle.txt", self.base / "unpacked")
        self.assertTrue(report["ok"])
        # amendment 1 (transfer): every bundled section is ASCII; the readable report stays local
        self.assertEqual(([row["path"] for row in report["sections"]], report["verdict"]),
                         (["inventory.json"], "PASS"))
        self.assertTrue(bundle.isascii())
        self.assertEqual((self.base / "unpacked" / "inventory.json").read_bytes(),
                         (self.out / "inventory.json").read_bytes())
        again, _ = inventory.run_inventory(self.root, self.out)  # a rerun overwrites its own files
        self.assertEqual(again["verdict"], "PASS")

    def test_missing_dataset_fails_but_the_bundle_is_written(self):
        line, code = inventory.run_inventory(self.root, self.out, datasets=("boolq",), resolve_name="hover")
        self.assertEqual((code, line["verdict"], line["resolution"]), (1, "FAIL", None))
        self.assertFalse(line["checks"]["resolve_dataset_found"])
        self.assertIn("verdict: FAIL", (self.out / "return_bundle.txt").read_text(encoding="utf-8"))

    def test_unreadable_line_fails_the_parse_check(self):
        with (self.root / "fever" / "dev.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("{broken\n")
        line, code = inventory.run_inventory(self.root, self.out)
        self.assertEqual((code, line["checks"]["files_parsed"], line["resolution"]), (1, False, "resolved"))

    def test_bundle_limit(self):
        with mock.patch.object(inventory, "BUNDLE_LIMIT", 2000):
            line, code = inventory.run_inventory(self.root, self.out)
        self.assertEqual((code, line["verdict"], line["checks"]["bundle_within_limit"]), (1, "FAIL", False))

    def test_audit_export_gets_item_checksums(self):
        progress = self.base / "progress"
        audit = progress / "claim-cert-run-j1" / "audit" / "audit.md"
        audit.parent.mkdir(parents=True)
        audit.write_text(audit_text(), encoding="utf-8")
        before = sorted(str(path) for path in (progress / "claim-cert-run-j1").rglob("*"))
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(progress)}), redirect_stdout(stdout):
            code = inventory.main(["--root", str(self.root)])
        line = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, line["verdict"]), (0, "PASS"))
        self.assertEqual(Path(line["bundle"]), self.out / "return_bundle.txt")
        rows = [json.loads(row) for row in (self.out / "audit_items.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual((len(rows), rows[0]["item"], rows[-1]["item"]), (122, "file", 120))
        result = json.loads((self.out / "inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(result["audit"], {"run": "claim-cert-run-j1", "present": True, "items": 120})
        report = unpack(self.out / "return_bundle.txt", self.base / "unpacked")
        self.assertEqual((report["ok"], report["last_section"]), (True, "audit_items.jsonl"))
        self.assertEqual(before, sorted(str(path) for path in (progress / "claim-cert-run-j1").rglob("*")))

    def test_command_line(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.base / "progress")}), redirect_stdout(stdout), \
                redirect_stderr(stderr):
            code = inventory.main(["--root", str(self.root), "--datasets", "fever", "--out", str(self.base / "o")])
            missing = inventory.main(["--root", str(self.base / "nowhere")])
            with self.assertRaises(SystemExit) as bad_name:
                inventory.main(["--root", str(self.root), "--datasets", "../etc"])
            with self.assertRaises(SystemExit) as bad_run:
                inventory.main(["--root", str(self.root), "--audit-run", "other-run"])
        line = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, line["verdict"], Path(line["bundle"]).parent), (0, "PASS", self.base / "o"))
        result = json.loads((self.base / "o" / "inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(result["audit"], {"run": "claim-cert-run-j1", "present": False, "items": 0})
        self.assertFalse((self.base / "o" / "audit_items.jsonl").exists())
        self.assertEqual((missing, bad_name.exception.code, bad_run.exception.code), (2, 2, 2))
        self.assertIn("is not a directory", stderr.getvalue())


# The two release files committed under datasets/hover (official repository, commit 39b84697), byte for byte.
HOVER_RELEASE = {"hover_train_release_v1.1.json": "1f1cd57abd616fa00c70bdc575ce77c16fc6cf1a6cffd5ff87c208030a336bb6",
                 "hover_dev_release_v1.1.json": "67c14858f2d7fcdb96b6fe3d538ffcd6f76e3ba594aa2c0cd4359f601101e89d"}


def hover_rows(split, count, start=0, group_size=3, labelled=True):
    """HoVer-style release rows: uid, claim, supporting_facts, label, num_hops, hpqa_id (no id field)."""
    rows = []
    for index in range(start, start + count):
        row = {"uid": f"{split}-{index:05d}", "claim": f"Claim {index} about the {split} pages is a statement.",
               "supporting_facts": [[f"Page {index}", 0], [f"Page {index + 1}", 2], [f"Page {index}", 1]],
               "num_hops": 2 + index % 3, "hpqa_id": f"q{split}{index // group_size}"}
        if labelled:
            row["label"] = "SUPPORTED" if index % 5 < 3 else "NOT_SUPPORTED"
        rows.append(row)
    return rows


class Hover(unittest.TestCase):
    """Amendment 3: the backup testbed given by path, as JSON arrays in the official release layout."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.hover = self.base / "somewhere" / "hover"
        self.hover.mkdir(parents=True)
        self.write("hover_train_release_v1.1.json", hover_rows("train", 300))
        self.write("hover_dev_release_v1.1.json", hover_rows("dev", 60))
        self.write("hover_test_release_v1.1.json", hover_rows("test", 40, labelled=False))
        (self.base / "somewhere" / "unrelated.txt").write_text("x\n", encoding="utf-8")
        patcher = mock.patch.dict(inventory.RULES, SMALL)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, name, rows):
        (self.hover / name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    def run_main(self, *extra):
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.base / "progress")}), redirect_stdout(stdout):
            code = inventory.main(["--dataset-dir", str(self.hover), "--backup-labels", *extra])
        return code, json.loads(stdout.getvalue().strip().splitlines()[-1])

    def test_given_folder_is_resolved_with_groups_and_hops(self):
        code, line = self.run_main()
        out = self.base / "progress" / "claim-cert-b1-inventory-hover"
        self.assertEqual((code, line["verdict"], line["resolution"], Path(line["bundle"]).parent),
                         (0, "PASS", "resolved", out))
        self.assertFalse((self.base / "progress" / inventory.RUN_NAME).exists())  # FEVER's inventory is untouched
        result = json.loads((out / "inventory.json").read_text(encoding="ascii"))
        self.assertEqual(result["meta"]["run"], "claim-cert-b1-inventory-hover")
        self.assertEqual([entry["name"] for entry in result["root"]],
                         ["hover_dev_release_v1.1.json", "hover_test_release_v1.1.json",
                          "hover_train_release_v1.1.json"])  # only the given folder is listed
        self.assertEqual([entry["name"] for entry in result["datasets"]], ["hover"])
        self.assertNotIn("audit", result)
        files = {stats["split"]: stats for stats in result["datasets"][0]["files"]}
        self.assertEqual({split: (stats["rows"], stats["id_field"], stats["text_field"], stats["label_field"])
                          for split, stats in files.items()},
                         {"train": (300, "uid", "claim", "label"), "dev": (60, "uid", "claim", "label"),
                          "test": (40, "uid", "claim", None)})
        self.assertEqual(files["dev"]["groups"], {"field": "hpqa_id", "rows": 60, "distinct": 20,
                                                  "sizes": {"1": 0, "2": 0, "3": 20, "4": 0, "5+": 0}})
        self.assertEqual(files["dev"]["hops"]["2"], {"NOT_SUPPORTED": 8, "SUPPORTED": 12})
        self.assertEqual(files["dev"]["supporting_titles"], {"2": 60})
        resolution = result["resolution"]
        self.assertEqual((resolution["backup_labels"], resolution["r3"]),
                         (True, {"branch": "dev+train", "from_dev": 60, "from_train": 20}))
        self.assertEqual(resolution["label_status_by_split"]["test"], {"unlabelled": 40})
        facts = result["testbed"]
        self.assertEqual(facts["overlap_between_splits"]["dev|train"], {"ids": 0, "groups": 0})
        formal = facts["formal"]
        self.assertEqual((formal["claims"], formal["claims_with_group"]), (80, 80))
        self.assertEqual(sum(int(size.rstrip("+")) * count for size, count in formal["unit_sizes"].items()), 80)
        self.assertEqual(sum(value["true"] + value["false"] for value in formal["hops_by_truth"].values()), 80)
        self.assertGreater(facts["groups_shared"]["formal|pilot"] + facts["groups_shared"]["formal|reserve"], 0)
        bundle = (out / "return_bundle.txt").read_bytes()
        self.assertTrue(bundle.isascii())
        self.assertNotIn(str(self.base), bundle.decode("ascii"))
        report = unpack(out / "return_bundle.txt", self.base / "unpacked")
        self.assertEqual(([row["path"] for row in report["sections"]], report["ok"]), (["inventory.json"], True))
        rendered = self.base / "rendered.md"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(inventory.main(["--render", str(self.base / "unpacked" / "inventory.json"),
                                             "--out", str(rendered)]), 0)
        self.assertEqual(rendered.read_bytes(), (out / "inventory.md").read_bytes())
        self.assertIn("组与跳数（修订 3）", rendered.read_text(encoding="utf-8"))

    def test_backup_file_checks(self):
        self.write("hover_dev_extra.json", hover_rows("dev", 10, start=500))
        code, line = self.run_main()
        self.assertEqual((code, line["verdict"], line["resolution"]), (0, "PASS", "mismatch"))
        out = self.base / "progress" / "claim-cert-b1-inventory-hover"
        issues = json.loads((out / "inventory.json").read_text(encoding="ascii"))["resolution"]["issues"]
        self.assertTrue(any("dev 文件有 2 个" in issue for issue in issues))
        (self.hover / "hover_dev_extra.json").unlink()
        renamed = [{("statement" if key == "claim" else key): value for key, value in row.items()}
                   for row in hover_rows("dev", 60)]
        self.write("hover_dev_release_v1.1.json", renamed)
        code, line = self.run_main()
        issues = json.loads((out / "inventory.json").read_text(encoding="ascii"))["resolution"]["issues"]
        self.assertEqual(line["resolution"], "mismatch")
        self.assertTrue(any("应为 claim、uid、label" in issue for issue in issues))

    def test_missing_uid_falls_back_to_positions(self):
        rows = hover_rows("dev", 60)
        del rows[5]["uid"]
        self.write("hover_dev_release_v1.1.json", rows)
        stats, records = inventory.scan_file(self.hover / "hover_dev_release_v1.1.json")
        self.assertEqual(stats["ids"]["key_source"], "line")
        self.assertEqual(records[0]["key"], "hover_dev_release_v1.1:#1")
        self.assertEqual((records[0]["group"], records[0]["hops"]), ("hpqa:qdev0", 2))

    def test_dataset_dir_without_a_path_reads_the_repository_copy(self):
        self.assertEqual(inventory.HOVER_DIR, inventory.REPO / "datasets" / "hover")
        with mock.patch.object(inventory, "HOVER_DIR", self.hover):
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.base / "progress")}), redirect_stdout(stdout):
                code = inventory.main(["--dataset-dir", "--backup-labels"])
        line = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, line["verdict"], line["resolution"], Path(line["bundle"]).parent.name),
                         (0, "PASS", "resolved", "claim-cert-b1-inventory-hover"))

    def test_repository_copy_matches_its_notice(self):
        folder = inventory.REPO / "datasets" / "hover"
        if not folder.is_dir():
            self.skipTest("datasets/hover is not in this checkout")
        notice = (folder / "README.md").read_text(encoding="utf-8")
        for name, digest in HOVER_RELEASE.items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest, name)
            self.assertIn(digest, notice)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), sorted([*HOVER_RELEASE, "README.md"]))

    def test_without_the_backup_flag_not_supported_is_unregistered(self):
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.base / "progress")}), redirect_stdout(stdout):
            code = inventory.main(["--dataset-dir", str(self.hover)])
        line = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertEqual((code, line["resolution"]), (0, "mismatch"))
        with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.base / "progress")}), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(inventory.main(["--dataset-dir", str(self.base / "absent")]), 2)
            with self.assertRaises(SystemExit):
                inventory.main(["--dataset-dir", str(self.hover), "--root", str(self.base)])


if __name__ == "__main__":
    unittest.main()
