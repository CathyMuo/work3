"""Read-only export of the Search-R1 differences: redaction, sensitive names, the overlay walk, file comparison
against the repository, the upstream classification, and the whole export on synthetic trees (with and without
git)."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from work3 import sr1_diff as sd
from work3.dgr_train import blob_sha1
from work3.rspo_bundle import parse

SECRET = "sk-" + "Q9w8E7r6T5y4U3i2O1p0Z"


class Redaction(unittest.TestCase):
    def test_assignments_and_tokens(self):
        text = (f"export OPENAI_API_KEY={SECRET}\npassword: hunter2hunter2\nmax_turns=4\n"
                f"url=https://user:pw@example.org/x\n")
        out = sd.redact_text(text)
        self.assertNotIn(SECRET, out)
        self.assertNotIn("hunter2hunter2", out)
        self.assertIn("max_turns=4", out)
        self.assertNotIn("user:pw@", out)

    def test_ascii(self):
        self.assertEqual(sd.ascii_text("caf\u00e9"), "caf\\xe9")

    def test_sensitive_names(self):
        for name in (".env", ".env.local", "hf_token.txt", "token", "access-tokens.txt", "id_rsa", "server.pem",
                     "credentials.json", "my.key", "client_secret.json"):
            self.assertTrue(sd.SENSITIVE.search(name), name)
        for name in ("train_grpo.sh", "retrieval_server.py", "tokenizer_config.json", "tokenizer.json",
                     "tensor_helper.py"):
            self.assertIsNone(sd.SENSITIVE.search(name), name)


class Walk(unittest.TestCase):
    def test_skips_and_links(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "overlay"
            (root / "verl").mkdir(parents=True)
            (root / "verl" / "a.py").write_text("x\n")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "a.pyc").write_bytes(b"\0")
            (root / "data").mkdir()
            (root / "data" / "big.parquet").write_bytes(b"\0")
            outside = Path(scratch) / "outside"
            outside.mkdir()
            (outside / "secret.py").write_text("x\n")
            try:
                (root / "linked").symlink_to(outside, target_is_directory=True)
                linked = True
            except OSError:
                linked = False
            entries, skipped, cut = sd.walk(root)
        paths = {relative: kind for relative, kind, _ in entries}
        self.assertEqual(paths.get("verl/a.py"), "file")
        self.assertEqual(sorted(skipped), ["__pycache__", "data"])
        self.assertFalse(cut)
        if linked:
            self.assertEqual(paths.get("linked"), "dir_link")
            self.assertNotIn("linked/secret.py", paths)

    def test_compare_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            a, b, c = (Path(scratch) / name for name in ("a", "b", "c"))
            a.write_text("same\n")
            b.write_text("same\n")
            self.assertEqual(sd.compare_file(a, b)["status"], "same")
            b.write_text("other\n")
            self.assertEqual(sd.compare_file(a, b)["status"], "differs")
            self.assertEqual(sd.compare_file(a, c)["status"], "overlay_only")
            self.assertEqual(sd.compare_file(a, b)["blob"], blob_sha1(b"same\n"))

    def test_classify(self):
        reference = {"a": {"blob": "1"}, "b": {"blob": "2"}, "c": {"blob": "3"}}
        out = sd.classify_blobs({"a": "1", "b": "9", "d": "4"}, reference)
        self.assertEqual(out, {"same": 1, "modified": ["b"], "missing": ["c"], "added": ["d"]})


class Export(unittest.TestCase):
    def test_selftest(self):
        passed, checks = sd.selftest()
        self.assertTrue(passed, checks)

    def test_without_git_and_without_overlay(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            repo = root / "repo"
            (repo / "verl").mkdir(parents=True)
            (repo / "verl" / "a.py").write_text("x = 1\n")
            reference = root / "reference.json"
            reference.write_text(json.dumps({"commit": "0" * 40, "key_files": ["verl/a.py"],
                                             "files": {"verl/a.py": {"blob": blob_sha1(b"x = 1\n"), "size": 6}}}))
            out = root / "out"
            code, line = sd.run_export(repo, root / "no-overlay", out, reference)
            summary = json.loads((out / "sr1_diff.json").read_text(encoding="ascii"))
            header, sections = parse((out / "return_bundle.txt").read_text(encoding="ascii"))
        self.assertEqual(code, sd.EXIT_PASS)
        self.assertFalse(summary["overlay"]["exists"])
        self.assertEqual(summary["upstream"]["working_tree"]["modified"], [])
        self.assertEqual(header["experiment"], "sr1_diff")
        self.assertTrue(all(section["ok"] for section in sections))

    def test_refuses_foreign_output(self):
        with tempfile.TemporaryDirectory() as scratch:
            Path(scratch, "notes.txt").write_text("x")
            Path(scratch, "sr1_diff.json").write_text("{}")
            self.assertEqual(sd.foreign_entries(scratch), ["notes.txt"])
            with tempfile.TemporaryDirectory() as other:
                code = sd.main(["run", "--repo", other, "--overlay", other, "--out", scratch])
        self.assertEqual(code, sd.EXIT_USAGE)

    def test_code_files_exist(self):
        for path in sd.CODE_FILES:
            self.assertTrue((sd.Path(__file__).resolve().parents[1] / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
