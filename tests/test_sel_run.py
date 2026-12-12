"""sel_diag_v1: the orchestrator with the self-test's fake world (sel_diag, sel_selftest)."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from work3 import sel_diag, sel_selftest
from work3.mv_core import Refused
from work3.sel_selftest import FAKE_SIZES, FakeEnv, World

CHS = World(judge_correct={"BOTH", "HYP"}, main_correct={"BOTH"})


class Run(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name)

    def tearDown(self):
        self.scratch.cleanup()

    def execute(self, name, world=CHS, sizes=FAKE_SIZES, **args):
        return sel_diag.execute(name, {"settings": {}, **args}, env=FakeEnv(world), sizes=sizes, root=self.root)

    def test_diag_writes_the_bundle(self):
        line, code = self.execute("sel-diag-run1")
        self.assertEqual((line["verdict"], code), ("CHS_GO", 0))
        self.assertTrue(line["bundle_ascii_within_limit"])
        summary = json.loads((self.root / "sel-diag-run1" / "diag" / "summary.json").read_text())
        self.assertEqual(summary["lambda"], "1/2")
        self.assertIn("J4", summary["readings"])
        self.assertTrue(all(part["name"].startswith("return_bundle") for part in line["parts"]))

    def test_refusals_write_nothing(self):
        with self.assertRaises(Refused):
            self.execute("sel-diag-RUN1")
        self.execute("sel-diag-run1")
        with self.assertRaises(Refused):
            self.execute("sel-sa-main-run1", diag_run="sel-diag-run1")
        self.assertFalse((self.root / "sel-sa-main-run1").exists())
        with self.assertRaises(Refused):
            self.execute("sel-egs-train-run1", main_run="x")
        with self.assertRaises(Refused):
            self.execute("sel-diag-run1")  # exists already

    def test_untestable_writes_no_reading(self):
        line, code = self.execute("sel-diag-run1", World(judge_correct={"BOTH"}, empty_arms={"POOL"}))
        self.assertEqual((line["verdict"], code), ("UNTESTABLE_DIAG", 1))
        summary = json.loads((self.root / "sel-diag-run1" / "diag" / "summary.json").read_text())
        self.assertNotIn("gates", summary)
        self.assertEqual((self.root / "sel-diag-run1" / "diag" / "examples.jsonl").read_bytes(), b"")

    def test_main_then_training(self):
        world = replace(CHS, main_correct=set(), main_half={"BOTH"}, chsrl_correct=True)
        self.execute("sel-diag-run1", world)
        line, _ = self.execute("sel-chs-main-run1", world, diag_run="sel-diag-run1")
        self.assertEqual(line["verdict"], "CHS_MAIN_PASS")
        line, code = self.execute("sel-chs-train-run1", world, main_run="sel-chs-main-run1")
        self.assertEqual((line["verdict"], code), ("CHS_TRAIN_GO", 0))
        smoke = json.loads((self.root / "sel-chs-train-run1" / "train" / "smoke.json").read_text())
        self.assertEqual(smoke["stub_level"], 1)
        names = {part["name"] for part in line["parts"]}
        self.assertTrue(names)


class Resume(unittest.TestCase):
    def test_resource_overrides_only(self):
        with tempfile.TemporaryDirectory() as scratch:
            recorded = {"args": {"settings": {"gpu_memory": 0.65, "max_num_seqs": 1024}, "data_root": "/d"}}

            class Namespace:
                gpu_memory, max_num_seqs, max_batched_tokens, search_doc_block, search_query_block = \
                    0.55, None, None, None, None

            args = sel_diag.resume_args(recorded, Namespace(), scratch)
            self.assertEqual(args["settings"], {"gpu_memory": 0.55, "max_num_seqs": 1024})
            self.assertEqual(args["data_root"], "/d")
            self.assertEqual(recorded["args"]["settings"]["gpu_memory"], 0.65)
            line = json.loads((Path(scratch) / "resume_overrides.jsonl").read_text())
            self.assertEqual(line["overrides"], {"gpu_memory": 0.55})

    def test_protocol_arguments_are_refused(self):
        """resume takes the recorded arguments; a path, a protocol value or a run choice cannot be passed."""
        for extra in (["--policy", "/other"], ["--data-root", "/other"], ["--diag-run", "sel-diag-run9"],
                      ["--approve-nomech"], ["--jia-runs", "/other"], ["--soft"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    sel_diag.main(["resume", "--id", "sel-diag-run2", *extra])
                self.assertEqual(raised.exception.code, 2)

    def test_non_resource_attributes_are_ignored(self):
        with tempfile.TemporaryDirectory() as scratch:
            recorded = {"args": {"settings": {"gpu_memory": 0.65}, "policy": "/p", "data_root": "/d"}}

            class Namespace:
                gpu_memory = max_num_seqs = max_batched_tokens = search_doc_block = search_query_block = None
                policy, data_root, id = "/other", "/other", "sel-diag-run2"

            args = sel_diag.resume_args(recorded, Namespace(), scratch)
            self.assertEqual(args, recorded["args"])
            self.assertFalse((Path(scratch) / "resume_overrides.jsonl").exists())
        self.assertEqual(set(sel_diag.RESOURCE_KEYS), {"gpu_memory", "max_num_seqs", "max_batched_tokens",
                                                       "search_doc_block", "search_query_block"})

    def test_limits(self):
        self.assertEqual(sel_diag.LIMITS, {"diag": 16 * 3600, "main": 24 * 3600, "train": 7 * 24 * 3600})


class Stages(unittest.TestCase):
    def test_stage_lists(self):
        self.assertEqual(sel_diag.stages_for("diag", {})[-1], "D_READ")
        self.assertEqual(sel_diag.stages_for("diag", {"backbone2": "/x"})[-1], "D_B2")
        chs = sel_diag.train_stages("chs")
        self.assertEqual(len([stage for stage in chs if "_TRAIN_" in stage]), 6)
        self.assertEqual(len([stage for stage in sel_diag.train_stages("sa") if "_TRAIN_" in stage]), 7)

    def test_code_files_cover_the_new_modules(self):
        for path in sel_diag.SEL_FILES:
            self.assertIn(path, sel_diag.CODE_FILES)
            self.assertTrue((sel_diag.jia_diag.REPO / path).is_file())


if __name__ == "__main__":
    unittest.main()
