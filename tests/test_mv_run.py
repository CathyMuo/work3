"""mv_diag_v1 run machinery: chunk footers, stage markers and resume, refusals, exit codes, the ASCII bundle and the
self-test."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from work3 import mv_core, mv_diag
from work3.mv_selftest import T1_SIZES, FakeEnv, selftest
from work3.rspo_bundle import PART_MAX, parse


class Chunks(unittest.TestCase):
    def test_round_trip_and_damage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a" / "chunk-000.jsonl"
            mv_core.write_chunk(path, [{"x": 1}, {"y": "é"}])
            self.assertEqual(mv_core.read_chunk(path), [{"x": 1}, {"y": "é"}])
            data = path.read_bytes()
            path.write_bytes(data[:-5])
            self.assertIsNone(mv_core.read_chunk(path))
            path.write_bytes(data.replace(b'"x": 1', b'"x": 2'))
            self.assertIsNone(mv_core.read_chunk(path))
            self.assertIsNone(mv_core.read_chunk(Path(tmp) / "missing.jsonl"))
            mv_core.write_chunk(path, [])
            self.assertEqual(mv_core.read_chunk(path), [])


class Markers(unittest.TestCase):
    def test_done_requires_outputs_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            stages = mv_core.Stages(tmp, "fp", "head")
            calls = []

            def work():
                calls.append(1)
                (Path(tmp) / "out.txt").write_text("a", encoding="ascii")
                return ["out.txt"], "note"

            self.assertTrue(stages.run("S", work))
            self.assertFalse(stages.run("S", work))
            (Path(tmp) / "out.txt").write_text("b", encoding="ascii")
            self.assertFalse(stages.done("S"))
            self.assertTrue(stages.run("S", work))
            self.assertFalse(mv_core.Stages(tmp, "other", "head").done("S"))
            self.assertEqual(len(calls), 2)

    def test_failure_file_is_ascii(self):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                raise RuntimeError("bad é thing")
            except RuntimeError as error:
                mv_core.write_failure(tmp, "T1_GEN", "WORKER_CRASH", error)
            text = (Path(tmp) / "FAILED_T1_GEN.txt").read_bytes()
            self.assertTrue(text.isascii())
            self.assertEqual(text.splitlines()[0], b"WORKER_CRASH")


class Runs(unittest.TestCase):
    def args(self):
        return {"settings": {"gpu_memory": 0.5, "max_num_seqs": 8, "max_batched_tokens": 1024,
                             "search_doc_block": 16, "search_query_block": 4}}

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv("pass", tmp)
            with self.assertRaises(mv_core.Refused):
                mv_diag.execute("t1", "mv-t3-wrong-kind", self.args(), env, T1_SIZES, root=tmp)
            with self.assertRaises(mv_core.Refused):
                mv_diag.execute("t1", "mv-t1-Bad_Name", self.args(), env, T1_SIZES, root=tmp)
            line, code = mv_diag.execute("t1", "mv-t1-one", self.args(), env, T1_SIZES, root=tmp)
            self.assertEqual((line["verdict"], code), ("PASS_T1", 0))
            with self.assertRaises(mv_core.Refused):
                mv_diag.execute("t1", "mv-t1-one", self.args(), env, T1_SIZES, root=tmp)
            with self.assertRaises(mv_core.Refused):
                mv_diag.execute("t1", "mv-t1-none", self.args(), env, T1_SIZES, resume=True, root=tmp)

    def test_busy_gpus_refuse_before_writing(self):
        class Busy(FakeEnv):
            def gpu_refusals(self):
                return ["GPU 0 busy"]

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(mv_core.Refused):
                mv_diag.execute("t1", "mv-t1-busy", self.args(), Busy("pass", tmp), T1_SIZES, root=tmp)
            self.assertFalse((Path(tmp) / "mv-t1-busy").exists())

    def test_resume_after_crash_reuses_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, code = mv_diag.execute("t1", "mv-t1-crash", self.args(), FakeEnv("pass", tmp, crash_after=3),
                                          T1_SIZES, root=tmp)
            self.assertEqual((first["verdict"], code), ("INCOMPLETE", mv_core.EXIT_STOPPED))
            directory = Path(tmp) / "mv-t1-crash"
            self.assertTrue((directory / "FAILED_T1_GEN.txt").is_file())
            self.assertTrue((directory / "incomplete.json").is_file())
            self.assertTrue((directory / "return_bundle.txt").is_file())
            env = FakeEnv("pass", tmp)
            second, code = mv_diag.execute("t1", "mv-t1-crash", self.args(), env, T1_SIZES, resume=True, root=tmp)
            self.assertEqual((second["verdict"], code), ("PASS_T1", 0))
            self.assertEqual(env.generated, 1)
            self.assertFalse((directory / "FAILED_T1_GEN.txt").exists())

    def test_resume_refuses_changed_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            mv_diag.execute("t1", "mv-t1-fp", self.args(), FakeEnv("pass", tmp), T1_SIZES, root=tmp)
            inputs = Path(tmp) / "mv-t1-fp" / "inputs.json"
            data = json.loads(inputs.read_text(encoding="utf-8"))
            data["fingerprint"] = "0" * 64
            inputs.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(mv_core.Refused) as caught:
                mv_diag.execute("t1", "mv-t1-fp", self.args(), FakeEnv("pass", tmp), T1_SIZES, resume=True,
                                root=tmp)
            self.assertIn("CODE_CHANGED", str(caught.exception))

    def test_bundle_ascii_and_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            line, _ = mv_diag.execute("t1", "mv-t1-bundle", self.args(), FakeEnv("pass", tmp), T1_SIZES, root=tmp)
            self.assertTrue(line["bundle_ascii_within_limit"])
            part = Path(tmp) / "mv-t1-bundle" / line["parts"][0]["name"]
            data = part.read_bytes()
            self.assertTrue(data.isascii() and len(data) <= PART_MAX)
            header, sections = parse(data.decode("ascii"))
            self.assertEqual(header["verdict"], "PASS_T1")
            names = [item["path"] for item in sections]
            self.assertIn("t1_summary.json", names)
            self.assertTrue(all(item["ok"] for item in sections))

    def test_exit_codes(self):
        self.assertEqual(mv_diag.exit_for("PASS_T3"), 0)
        self.assertEqual(mv_diag.exit_for("STOP_PROMPT_T3"), 0)
        self.assertEqual(mv_diag.exit_for("UNTESTABLE_T3"), 1)
        self.assertEqual(mv_diag.exit_for("INFEASIBLE_T0"), 1)

    def test_code_files_exist(self):
        root = Path(mv_core.REPO)
        self.assertTrue(all((root / path).is_file() for path in mv_core.CODE_FILES))
        fingerprint, files = mv_core.code_fingerprint()
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(set(files), set(mv_core.CODE_FILES))

    def test_limits(self):
        self.assertEqual(mv_core.LIMITS, {"t0": 1800, "t1": 14400, "t3": 28800})


class SelfTest(unittest.TestCase):
    def test_selftest_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, code = selftest(tmp)
            self.assertEqual(code, 0, json.dumps(result)[:2000])
            self.assertEqual(result["selftest"], "PASS")
            self.assertEqual(len(result["scenarios"]), 15)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    unittest.main()
