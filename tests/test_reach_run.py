"""reach_diag_v1: the orchestrator end to end against the fake environment (reach_diag)."""

import argparse
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from work3 import jia_diag, reach_core, reach_diag
from work3 import reach_selftest as st
from work3.mv_core import StageFailed, read_json, write_chunk
from work3.reach_selftest import FakeEnv, World

SIZES = st.SIZES


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="reach-run-"))
        self.log = open(self.root / "log.txt", "w", encoding="utf-8")
        self.previous, reach_diag.LOG = reach_diag.LOG, self.log

    def tearDown(self):
        reach_diag.LOG = self.previous
        self.log.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def go(self, world, run_id, extra=None, **options):
        return st.go(self.root, world, run_id, extra, **options)


class EndToEnd(Base):
    def test_chain_reach_go_and_bundle(self):
        line, code = st.chain_of(self.root, World())
        self.assertEqual(([item["verdict"] for item in line["chain"]], code), ([reach_core.STAGE1_PASS, "REACH_GO"],
                                                                               0))
        run = self.root / "reach-probe-run1"
        stage2 = read_json(run / "probe" / "stage2.json")
        self.assertEqual((stage2["decision_row"], stage2["states"]), (4, {"HQR": "H_PASS", "EGR": "E_PASS"}))
        for name in ("H-P3", "H-M", "E-P3"):
            self.assertTrue(all("left" in part and "right" in part for part in stage2["gates"][name]))
        self.assertFalse((run / "probe" / "models").exists() and any((run / "probe" / "models").iterdir()))
        bundle = sorted(run.glob("return_bundle*.txt"))
        self.assertTrue(bundle and all(path.read_bytes().isascii() for path in bundle))
        out = self.root / "unpacked"
        report, code = jia_diag.command_unpack(argparse.Namespace(bundle=[str(path) for path in bundle], out=str(out)))
        self.assertTrue(report["all_ok"])
        names = {item["path"] for item in report["sections"]}
        for name in ("inputs.json", "probe_inputs.json", "smoke.json", "sft_counts.json", "train.json", "eval.json",
                     "stage2.json", "verdict.json", "timings.json"):
            self.assertIn(name, names)
        diag = sorted((self.root / "reach-diag-run1").glob("return_bundle*.txt"))
        report, _ = jia_diag.command_unpack(argparse.Namespace(bundle=[str(path) for path in diag],
                                                               out=str(self.root / "unpacked-diag")))
        for name in ("validity.json", "stage1.json", "examples.jsonl", "smoke.json", "verdict.json"):
            self.assertIn(name, {item["path"] for item in report["sections"]})

    def test_stop_and_refusals(self):
        line, code = st.chain_of(self.root, World(r1_off=True, r0e_off=True))
        self.assertEqual(([item["verdict"] for item in line["chain"]], code), (["REACH_STOP"], 0))
        line, code = self.go(World(), "reach-diag-run1")
        self.assertEqual((line["verdict"], code), ("REFUSED", 2))  # the same name
        line, code = self.go(World(), "reach-diag-run9")
        self.assertEqual((line["verdict"], code), ("REFUSED", 2))  # a new name after a research verdict
        line, code = self.go(World(), "reach-probe-run1", {"diag_run": "reach-diag-run1"})
        self.assertIn("NOT_PASSED", line["reason"])
        line, code = self.go(World(), "bad-name")
        self.assertEqual(code, 2)

    def test_crash_resume_same_reading(self):
        world = World(crash_phase="d1-verify")
        env = FakeEnv(world)
        line, code = self.go(world, "reach-diag-run1", env=env)
        self.assertEqual((line["verdict"], code), ("INCOMPLETE", 3))
        status, _ = reach_diag.command_status(argparse.Namespace(id="reach-diag-run1"), root=self.root)
        self.assertIn("R_SAMPLE", status["stages_done"])
        self.assertNotIn("R_VERIFY", status["stages_done"])
        self.assertTrue(status["failed"])
        line, code = self.go(world, "reach-diag-run1", env=env, resume=True)
        self.assertEqual((line["verdict"], code), (reach_core.STAGE1_PASS, 0))
        clean = self.root / "clean"
        clean.mkdir()
        st.go(clean, World(), "reach-diag-run1")
        self.assertEqual(st.stripped(self.root / "reach-diag-run1" / "diag" / "stage1.json"),
                         st.stripped(clean / "reach-diag-run1" / "diag" / "stage1.json"))

    def test_validity_writes_no_reading(self):
        line, code = self.go(World(v3_break=True), "reach-diag-run1")
        self.assertEqual((line["verdict"], code), ("INVALID", 1))
        work = self.root / "reach-diag-run1" / "diag"
        self.assertFalse(read_json(work / "validity.json")["V3"]["pass"])
        self.assertFalse((work / "stage1.json").exists())

    def test_descriptive_never_writes_a_research_verdict(self):
        (self.root / "data" / "musique").mkdir(parents=True)
        (self.root / "data" / "musique" / "train.jsonl").write_text("{}\n", encoding="utf-8")
        line, code = self.go(World(), "reach-desc-musique-run1", {"label": "musique"})
        self.assertEqual((line["verdict"], code), ("DESCRIPTIVE", 0))
        line, code = self.go(World(), "reach-desc-base3b-run1", {"label": "q4b"})
        self.assertEqual(code, 2)  # the label differs from the run name
        line, code = self.go(World(), "reach-desc-other-run1", {"label": "other"})
        self.assertEqual(code, 2)


class Units(unittest.TestCase):
    def test_collect_and_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            units = reach_diag.plan_units(folder, [{"id": "a"}, {"id": "b"}, {"id": "c"}], 2)
            self.assertEqual([unit["ids"] for unit in units], [["a", "b"], ["c"]])
            with self.assertRaises(StageFailed) as caught:
                reach_diag.collect(units, "verify", {})
            self.assertEqual(caught.exception.code, "UNIT_MISSING")
            write_chunk(Path(units[0]["path"]), [{"id": "a"}, {"id": "x"}])
            write_chunk(Path(units[1]["path"]), [{"id": "c"}])
            with self.assertRaises(StageFailed) as caught:
                reach_diag.collect(units, "verify", {})
            self.assertEqual(caught.exception.code, "UNIT_MISMATCH")
            self.assertTrue(Path(units[0]["path"] + ".rejected").is_file())
        jobs = [{"id": "nq:a"}, {"id": "nq:b"}]
        rows = [{"item": "nq:a", "rollout": r} for r in range(2)] + [{"item": "nq:b", "rollout": 0}] * 2
        with self.assertRaises(StageFailed) as caught:
            reach_diag.checked("rsample", jobs, rows, {"samples": 2})
        self.assertEqual(caught.exception.code, "ROWS_MISMATCH")
        rows = [{"item": item, "rollout": r} for item in ("nq:a", "nq:b") for r in (0, 1, -1)]
        self.assertEqual(len(reach_diag.checked("rsample", jobs, rows, {"samples": 2, "greedy": True})), 6)


class CommandLine(Base):
    def test_preflight(self):
        namespace = argparse.Namespace(out=self.root / "preflight.json", desc_policy=None, alt_train=None)
        result, code = reach_diag.preflight(namespace, env=FakeEnv(World()), sizes=SIZES, root=self.root)
        self.assertEqual((result["ok"], code), (True, 0), json.dumps(result)[:2000])
        self.assertEqual({label: value["questions"] for label, value in result["sets"]["sets"].items()},
                         {"d1": 60, "d3": 60, "d2": 80, "p": 60})
        self.assertEqual(result["optional"]["desc_policies"], "not given")
        self.assertFalse(list(self.root.glob("reach-*")))  # no run directory
        result, code = reach_diag.preflight(namespace, env=FakeEnv(World(missing_file=True)), sizes=SIZES,
                                            root=self.root)
        self.assertEqual((result["ok"], code), (False, 4))

    def test_parser(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reach_diag.main(["resume", "--id", "reach-diag-run1", "--data-root", "x"])  # paths cannot change
            with self.assertRaises(SystemExit):
                reach_diag.main(["describe", "--id", "reach-desc-q4b-run1", "--label", "nolabel"])

    def test_resume_takes_resources_only(self):
        from work3 import sel_diag

        directory = self.root / "reach-diag-run1"
        directory.mkdir()
        recorded = {"args": {"settings": {"gpu_memory": 0.65}, "data_root": "/data"}}
        namespace = argparse.Namespace(id="reach-diag-run1", gpu_memory=0.55, max_num_seqs=None,
                                       max_batched_tokens=None, search_doc_block=None, search_query_block=None)
        args = sel_diag.resume_args(recorded, namespace, directory)
        self.assertEqual((args["settings"]["gpu_memory"], args["data_root"]), (0.55, "/data"))
        self.assertTrue((directory / "resume_overrides.jsonl").is_file())

    def test_build_args(self):
        namespace = argparse.Namespace(searchr1_ckpt=None, policy=None, alt_train=None, desc_policy=["q4b=/m"],
                                       chat_kwargs='{"enable_thinking": false}', label="q4b")
        args = reach_diag.build_args(namespace)
        self.assertEqual((args["chat_kwargs"], args["desc_policy"], args["label"]),
                         ({"enable_thinking": False}, {"q4b": "/m"}, "q4b"))
        self.assertEqual(args["settings"]["gpu_memory"], jia_diag.GPU_MEMORY)

    def test_code_files_cover_the_new_modules(self):
        for path in reach_diag.REACH_FILES:
            self.assertIn(path, reach_diag.CODE_FILES)
        self.assertIn(reach_diag.TEXT_FILE, reach_diag.CODE_FILES)
        self.assertEqual(len(set(reach_diag.CODE_FILES)), len(reach_diag.CODE_FILES))


if __name__ == "__main__":
    unittest.main()
