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


class Placement(Base):
    def test_unit_size(self):
        """O5: at most the cap, equal units, a multiple of the four GPUs; smokegen and replaycheck not cut."""
        size = reach_diag.unit_size
        self.assertEqual([size(n, "eval") for n in (8000, 4000, 3, 0)], [2000, 1000, 1, 2500])
        self.assertEqual([size(n, "rsample") for n in (2000, 20000, 4000, 30)], [500, 500, 500, 8])
        self.assertEqual(size(1500, "cont"), 375)
        self.assertEqual([size(n, "verify") for n in (2742, 3000, 3100, 50000)], [686, 750, 775, 2500])  # O8
        self.assertEqual((size(8, "smokegen"), size(200, "replaycheck")), (8, 200))
        for task in reach_diag.BALANCED:
            for n in (1, 5, 999, 2501, 12345, 100000):
                cut = size(n, task)
                units = -(-n // cut)
                self.assertLessEqual(cut, reach_diag.UNIT_CAP[task])
                self.assertTrue(units % reach_diag.GPUS == 0 or n < reach_diag.GPUS * cut, (task, n, cut))

    def test_plans_place_the_searcher(self):
        """With the engine: the small blocks and encoder batch; without it (verify, replaycheck): 4,096 x 2M."""
        from unittest import mock

        from work3 import reach_gpu

        settings = dict(reach_diag.DEFAULT_SETTINGS)
        ctx = reach_diag.Context("diag", "reach-diag-run9", self.root / "run", {"settings": settings}, SIZES, "f",
                                 None, {})
        (ctx.directory / "plans").mkdir(parents=True)
        ctx.cache.update(backend={"policy": "/p", "e5": "/e", "shards": [], "expected_manifest": {}, "corpus": "/c",
                                  "offsets": "/o"})
        env = reach_diag.RealEnv()
        with mock.patch.object(reach_diag.RealEnv, "devices", return_value=["0", "1", "2", "3"]), \
                mock.patch.object(reach_diag, "spawn", return_value=None), \
                mock.patch.object(reach_diag, "wait_all", return_value=None), \
                mock.patch.object(reach_diag, "collect", return_value=[]):
            for task in ("eval", "verify"):
                env.run_gpu(ctx, f"p-{task}", task, [{"id": str(i)} for i in range(10)], {}, "/p", {})
        found = {task: read_json(ctx.directory / "plans" / f"p-{task}-0.json") for task in ("eval", "verify")}
        self.assertEqual(found["eval"]["vllm"]["gpu_memory_utilization"], 0.92)
        self.assertEqual({key: found["eval"]["search"][key] for key in ("placement", "doc_block", "query_block",
                                                                        "encode_budget")},
                         {"placement": "coresident", "doc_block": 131072, "query_block": 1024,
                          "encode_budget": reach_gpu.ENCODE_BUDGET["coresident"]})
        self.assertEqual({key: found["verify"]["search"][key] for key in ("placement", "doc_block", "query_block",
                                                                          "encode_budget")},
                         {"placement": "solo", "doc_block": 2097152, "query_block": 4096, "encode_budget": 262144})
        self.assertEqual(len(found["eval"]["units"]), 4)
        self.assertTrue(all(isinstance(plan["spawned_at"], float) for plan in found.values()))  # O9

    def test_usage_summaries(self):
        """O7: nvidia-smi samples and per-unit timings become gpu_usage.json and throughput.json."""
        run = self.root / "reach-diag-run9"
        (run / "logs").mkdir(parents=True)
        (run / "status").mkdir()
        (run / "logs" / "gpu-r_sample.csv").write_text(
            "2026/12/15 10:00:00.000, 0, 100, 76000, 81559, 600.5, 700.00, 1980\n"
            "2026/12/15 10:00:01.000, 0, 80, 76100, 81559, [N/A], 700.00, 1980\n"
            "2026/12/15 10:00:01.000, 1, 95, 70000, 81559, 500.0, 700.00, 1900\nbroken line\n", encoding="ascii")
        rows = [{"unit": "u0", "wall_s": 100.0, "gen_s": 80.0, "search_s": 20.0, "gen_tokens": 40000, "sequences": 2500,
                 "queries": 1000, "jobs": 500, "search": {"query_block": 1024}, "oom_fallbacks": [{"to": 1}],
                 "startup_s": 90.0, "search_encode_s": 1.0, "search_stage_s": 12.0, "search_upload_s": 3.0,
                 "gen_log": [[100, 2.0, 5000, 500], [50, 1.0, 1000, 100]]},
                {"unit": "u1", "wall_s": 50.0, "gen_s": 40.0, "search_s": 10.0, "gen_tokens": 20000,
                 "search": {"query_block": 1024}, "search_stage_s": 6.0},
                {"unit": "u2", "wall_s": 0.0, "startup_s": 110.0}]
        (run / "status" / "r_sample-0.timing.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows) + "{partial", encoding="ascii")
        reach_diag.write_usage(run)
        usage = read_json(run / "gpu_usage.json")["phases"]["r_sample"]
        self.assertEqual((usage["0"]["samples"], usage["0"]["util_mean"], usage["0"]["power_mean_w"],
                          usage["0"]["mem_used_max_mib"], usage["1"]["util_ge90_share"]), (2, 90.0, 600.5, 76100.0, 1.0))
        phase = read_json(run / "throughput.json")["phases"]["r_sample"]
        self.assertEqual((phase["units"], phase["gen_s"], phase["gen_tokens_per_gen_s"], phase["search_share_of_wall"],
                          phase["oom_fallbacks"], phase["search_settings"]), (3, 120.0, 500.0, 0.2, 1,
                                                                             [{"query_block": 1024}]))
        self.assertEqual((phase["workers"], phase["startup_s_mean"], phase["startup_s_max"], phase["search_stage_s"],
                          phase["search_upload_s"], phase["search_encode_s"]), (2, 100.0, 110.0, 18.0, 3.0, 1.0))
        self.assertEqual((phase["gen_fill"], len(phase["gen_log"])), (round(6000 / 55000, 3), 2))
        empty = self.root / "reach-diag-run8"
        empty.mkdir()
        reach_diag.write_usage(empty)
        self.assertEqual(sorted(path.name for path in empty.iterdir()), [])


class CommandLine(Base):
    def test_preflight(self):
        namespace = argparse.Namespace(out=self.root / "preflight.json", desc_policy=None, alt_train=None)
        result, code = reach_diag.preflight(namespace, env=FakeEnv(World()), sizes=SIZES, root=self.root)
        self.assertEqual((result["ok"], code), (True, 0), json.dumps(result)[:2000])
        self.assertEqual({label: value["questions"] for label, value in result["sets"]["sets"].items()},
                         {"d1": 60, "d3": 60, "d2": 80, "p": 60})
        self.assertEqual({value["golden_not_nfc"] for value in result["sets"]["sets"].values()}, {0})
        self.assertEqual(reach_diag.not_nfc([{"golden": ["Go\u0301mez", "Gomez"]}, {"golden": ["G\u00f3mez"]},
                                             {"golden": ["Troms\u00f8"]}, {}]), 1)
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
        directory = self.root / "reach-diag-run1"
        directory.mkdir()
        recorded = {"args": {"settings": dict(reach_diag.DEFAULT_SETTINGS), "data_root": "/data"}}
        namespace = argparse.Namespace(id="reach-diag-run1", gpu_memory=0.88, max_num_seqs=None,
                                       max_batched_tokens=None, search_doc_block=None, search_query_block=512,
                                       search_only_doc_block=None, search_only_query_block=2048, data_root="/other")
        args = reach_diag.resume_args(recorded, namespace, directory)
        self.assertEqual((args["settings"]["gpu_memory"], args["settings"]["search_query_block"],
                          args["settings"]["search_only_query_block"], args["data_root"]), (0.88, 512, 2048, "/data"))
        self.assertEqual(args["settings"]["search_doc_block"], 1 << 17)
        logged = json.loads((directory / "resume_overrides.jsonl").read_text(encoding="ascii"))
        self.assertEqual(logged["overrides"], {"gpu_memory": 0.88, "search_query_block": 512,
                                               "search_only_query_block": 2048})

    def test_resource_defaults(self):
        """O1, O2: the generation engine at 0.92; retrieval next to it 1,024 x 128K, without it 4,096 x 2M."""
        parser = argparse.ArgumentParser()
        reach_diag.add_paths(parser)
        namespace = parser.parse_args([])
        self.assertEqual(reach_diag.build_args(namespace)["settings"],
                         {"gpu_memory": 0.92, "max_num_seqs": 1024, "max_batched_tokens": 131072,
                          "search_doc_block": 131072, "search_query_block": 1024,
                          "search_only_doc_block": 2097152, "search_only_query_block": 4096})
        namespace = parser.parse_args(["--gpu-memory", "0.9", "--search-only-query-block", "2048"])
        settings = reach_diag.build_args(namespace)["settings"]
        self.assertEqual((settings["gpu_memory"], settings["search_only_query_block"]), (0.9, 2048))
        self.assertEqual(reach_diag.RESOURCE_KEYS, tuple(reach_diag.DEFAULT_SETTINGS))

    def test_build_args(self):
        namespace = argparse.Namespace(searchr1_ckpt=None, policy=None, alt_train=None, desc_policy=["q4b=/m"],
                                       chat_kwargs='{"enable_thinking": false}', label="q4b")
        args = reach_diag.build_args(namespace)
        self.assertEqual((args["chat_kwargs"], args["desc_policy"], args["label"]),
                         ({"enable_thinking": False}, {"q4b": "/m"}, "q4b"))
        self.assertEqual(args["settings"], reach_diag.DEFAULT_SETTINGS)
        self.assertNotEqual(args["settings"]["gpu_memory"], jia_diag.GPU_MEMORY)

    def test_code_files_cover_the_new_modules(self):
        for path in reach_diag.REACH_FILES:
            self.assertIn(path, reach_diag.CODE_FILES)
        self.assertIn(reach_diag.TEXT_FILE, reach_diag.CODE_FILES)
        self.assertEqual(len(set(reach_diag.CODE_FILES)), len(reach_diag.CODE_FILES))


if __name__ == "__main__":
    unittest.main()
