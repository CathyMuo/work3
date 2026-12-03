"""rspo_diag_v1: the whole flow on the synthetic stand-in (no GPU), for every row of the verdict table."""

import functools
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from work3 import rspo_diag as diag
from work3 import rspo_noise
from work3.rspo_bundle import PART_MAX
from work3.rspo_diag import Sizes

SMALL = Sizes(n_per_dataset=16, min_unique=16, cal_max=40, cal_replicates=4, n_nonfail=6, a2_min_denom=3,
              replicates=100)
# The scenarios share most of their (world, document) pairs and the Gumbel map is a pure function, so this module
# caches it: same results, much less time spent in the decimal logarithms (tested for itself in test_rspo_noise).
CACHED_GUMBEL = mock.patch.object(rspo_noise, "gumbel", functools.lru_cache(maxsize=None)(rspo_noise.gumbel))


def setUpModule():
    CACHED_GUMBEL.start()


def tearDownModule():
    CACHED_GUMBEL.stop()


def quiet(function, *args, **kwargs):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def summary_without_times(line, run_id):
    directory = Path(line["bundle"][0]["path"]).parent
    summary = json.loads((directory / "rspo_summary.json").read_text(encoding="utf-8"))
    summary.pop("seconds")
    return json.dumps(summary, sort_keys=True), summary


class ScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.runs = {name: quiet(diag.run_scenario, name, cls.root / name) for name in diag.SCENARIOS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_verdict_of_every_scenario(self):
        for name, (verdict, code) in diag.SCENARIOS.items():
            line, found, _ = self.runs[name]
            self.assertEqual((line["verdict"], found), (verdict, code), name)

    def test_bundles_are_ascii_small_and_unpack(self):
        for name, (line, code, backend) in self.runs.items():
            checks = diag.check_scenario(name, line, code, backend, self.root / name / "unpacked")
            self.assertTrue(all(checks.values()), (name, checks))
            for part in line["bundle"]:
                data = Path(part["path"]).read_bytes()
                self.assertTrue(data.isascii() and len(data) <= PART_MAX, name)
                self.assertEqual((part["bytes"], part["sha256"]), (len(data), diag.sha256(data)))

    def test_last_line_matches_the_summary(self):
        line = self.runs["pass"][0]
        _, summary = summary_without_times(line, "pass")
        self.assertEqual(line["gates"], {name: {key: row[key] for key in ("num", "den", "pass")}
                                         for name, row in summary["gates"].items()})
        self.assertEqual(line["sigma0"], summary["sigma0"]["repr"])
        self.assertEqual(line["validity"], summary["validity"])
        self.assertEqual(len(line["validity"]), 11)
        self.assertEqual(float(line["sigma0"]), summary["sigma0"]["value"])
        self.assertTrue(all(line["validity"].values()))
        self.assertTrue(all(row["pass"] for row in line["gates"].values()))

    def test_pass_runs_every_stage_and_writes_the_optional_arm(self):
        line, _, backend = self.runs["pass"]
        self.assertEqual(backend.calls, ["s1", "s2", "s1opt"])
        report = quiet(diag.unpack, [Path(p["path"]) for p in line["bundle"]], self.root / "pass-opened")
        self.assertEqual([row["path"] for row in report["sections"]],
                         ["rspo_summary.json", "inputs.json", "examples.jsonl", "s1opt_summary.json"])
        examples = (self.root / "pass-opened" / "examples.jsonl").read_text(encoding="ascii").splitlines()
        self.assertTrue(examples)
        self.assertEqual(json.loads(examples[0])["cat"], "NEAR")
        _, summary = summary_without_times(line, "pass")
        self.assertEqual(summary["readings"]["optional_arm"],
                         {"ran": True, "checkpoint": "stand-in-checkpoint"})
        for key in ("by_dataset", "categories", "near_miss_buckets", "strict_alias_a2", "eligible_only",
                    "repeat_rates", "psig", "transitions_N", "C_ge1", "literal_C_sig_vs_0_15", "calibration",
                    "behavior", "bootstrap_ci", "optional_arm", "tie_at_boundary", "degenerate_pools"):
            self.assertIn(key, summary["readings"], key)
        calibration = summary["readings"]["calibration"]
        self.assertEqual((calibration["Q"], calibration["R"], calibration["method"]), (120, 4, "bisection"))
        self.assertEqual(len(calibration["trace"]), 50)
        self.assertEqual(len(calibration["inclusion_by_rank"]), 50)
        self.assertEqual(summary["counts"]["trajectories"]["s2/sig"], summary["counts"]["trajectories"]["s2/det"])
        self.assertEqual(summary["validity_details"]["selfchecks"]["det_top3"]["failed"], 0)

    def test_s0_failure_uses_no_backend(self):
        line, code, backend = self.runs["s0fail"]
        self.assertEqual((code, backend.calls), (4, []))
        self.assertFalse(line["passed"])
        self.assertTrue(any(reason.startswith("R1") for reason in line["reasons"]))

    def test_invalid_pool_is_the_failed_validity_item(self):
        line = self.runs["invalid"][0]
        self.assertEqual([name for name, ok in line["validity"].items() if not ok], ["pools_full"])

    def test_progress_file_records_the_stages(self):
        line = self.runs["pass"][0]
        directory = Path(line["bundle"][0]["path"]).parent
        progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
        stages = progress["phases"]["rspo_diag"]["stages"]
        self.assertEqual([row["key"] for row in stages],
                         ["s0", "s1", "calibrate", "s2", "s1opt", "analysis", "bundle"])
        self.assertTrue(all(row["state"] == "done" for row in stages))
        self.assertEqual(progress["phases"]["rspo_diag"]["state"], "done")

    def test_same_scenario_twice_gives_the_same_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            line, _, _ = quiet(diag.run_scenario, "pass", Path(folder))
            again, _ = summary_without_times(line, "pass")
        first, _ = summary_without_times(self.runs["pass"][0], "pass")
        self.assertEqual(again, first)

    def test_render_report(self):
        _, summary = summary_without_times(self.runs["pass"][0], "pass")
        summary["seconds"] = {}
        text = diag.render(summary)
        self.assertIn("**PASS_TO_A4**", text)
        self.assertIn("| A3b |", text)
        source = self.root / "summary.json"
        source.write_text(json.dumps(summary), encoding="utf-8")
        self.assertEqual(quiet(diag.main, ["render", "--summary", str(source), "--out",
                                           str(self.root / "report.md")]), 0)
        self.assertTrue((self.root / "report.md").read_text(encoding="utf-8").startswith("# "))


class WorkerTest(unittest.TestCase):
    """The GPU worker and GpuBackend with stand-in vLLM, tokenizer, corpus and searcher, run in this process."""

    def test_worker_files_flow_through_the_backend(self):
        world = diag.FakeWorld("pass")
        order, seen = [], {"params": []}

        class Tokenizer:
            eos_token_id = 7

            @classmethod
            def from_pretrained(cls, path, local_files_only, use_fast):
                return cls()

            def __call__(self, text, add_special_tokens):
                return {"input_ids": world.encode(text)}

            def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
                seen["chat_kwargs"] = kwargs
                return messages[0]["content"]

            def convert_tokens_to_ids(self, token):
                return {"<|im_end|>": 5, "<|endoftext|>": 7}[token]

        class Engine:
            def __init__(self, **kwargs):
                order.append("engine")
                seen["engine"] = kwargs

            def generate(self, prompts, sampling_params, use_tqdm):
                self.test.assertEqual(len(prompts), len(sampling_params))
                seen["params"] += sampling_params
                outputs = []
                for prompt, params in zip(prompts, sampling_params):
                    self.test.assertIsInstance(prompt["prompt_token_ids"], list)
                    choice = mock.Mock(token_ids=[1] * 4, finish_reason="stop", stop_reason=151,
                                       text="<answer> x </answer>" if params["seed"] % 2 else "<search> "
                                       + seen["query"] + " </search>")
                    outputs.append(mock.Mock(outputs=[choice]))
                return outputs

        Engine.test = self

        class Searcher:
            def __init__(self, *args, **kwargs):
                order.append("searcher")
                seen["search"] = (args, kwargs)

            def pools(self, queries):
                return world.pools(queries)

        class Corpus:
            def __init__(self, path, offsets):
                pass

            def get(self, doc):
                return world.contents_of(doc)

            def close(self):
                pass

        modules = {"transformers": mock.Mock(AutoTokenizer=Tokenizer),
                   "vllm": mock.Mock(LLM=Engine, SamplingParams=lambda **kwargs: kwargs),
                   "work3.answer_prior_corpus": mock.Mock(Corpus=Corpus)}

        class Done:
            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        def in_process(stage, plan, rank, device, directory):
            diag.main(["worker", "--plan", str(plan), "--rank", str(rank)])
            return Done()

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            keys = list(world.info)[:6]
            items = [{"item": key, "dataset": key.split(":")[0], "question": world.info[key]["question"],
                      "golden": world.info[key]["golden"], "order": position} for position, key in enumerate(keys)]
            seen["query"] = items[0]["question"]
            progress = diag.Progress(directory, diag.PHASE)
            backend = diag.GpuBackend({
                "directory": directory, "stages": diag.Stages(progress, diag.STAGE_PLAN), "deadline": 1e12,
                "policies": {"primary": ("/stand-in/policy", {"enable_thinking": False})}, "gpus": list("0123"),
                "e5": "/stand-in/e5", "shards": [], "expected_manifest": {}, "corpus": "c", "offsets": "o",
                "vllm": {"gpu_memory_utilization": 0.72, "max_num_seqs": 1024, "max_num_batched_tokens": 131072},
                "search": {"doc_block": 1 << 20, "query_block": 2048, "cand": 64}})
            with mock.patch.dict("sys.modules", modules), mock.patch.object(diag, "spawn", in_process), \
                    mock.patch("work3.rspo_workers.Searcher", Searcher):
                records = backend.run("s2", items, ("det", "sig"), 0.5, "primary")
            self.assertEqual(sorted(path.name for path in directory.glob("traj-s2-*.jsonl")),
                             [f"traj-s2-{rank}.jsonl" for rank in range(4)])
        self.assertEqual(len(records), 6 * 2 * 5)
        self.assertEqual([(r["item"], r["world"], r["rollout"]) for r in records[:6]],
                         [(keys[0], "det", r) for r in range(5)] + [(keys[0], "sig", 0)])
        self.assertTrue(all(r["done"] for r in records))
        self.assertEqual(order[:2], ["engine", "searcher"])  # the engine is created first
        engine = seen["engine"]
        self.assertEqual((engine["gpu_memory_utilization"], engine["max_num_seqs"], engine["max_num_batched_tokens"],
                          engine["generation_config"], engine["max_model_len"], engine["dtype"]),
                         (0.72, 1024, 131072, "vllm", 8192, "bfloat16"))
        self.assertEqual(engine["seed"], 20261203 + 3)  # global seed plus the rank of the last card
        self.assertEqual(seen["chat_kwargs"], {"enable_thinking": False})
        params = seen["params"][0]
        self.assertEqual((params["temperature"], params["top_p"], params["top_k"], params["max_tokens"]),
                         (1.0, 1.0, -1, 500))
        self.assertEqual((params["stop"], params["include_stop_str_in_output"], params["stop_token_ids"]),
                         (["</search>", "</answer>"], True, [5, 7]))
        self.assertTrue(all(turn["stop_str"] is None for r in records for turn in r["turns"]))  # token-id stops
        sig = [r for r in records if r["world"] == "sig" and r["turns"][0]["action"] == "search"]
        self.assertTrue(sig)


class FailureTest(unittest.TestCase):
    def run_with(self, backend_class, folder):
        world = diag.FakeWorld("pass")
        data = world.write_data(Path(folder) / "data")
        args = diag.argparse.Namespace(
            id="rspo-diag-test", data_root=data, corpus=Path(folder) / "c", index_root=Path(folder) / "i",
            policy=Path(folder) / "p", e5=Path(folder) / "e", searchr1_train=Path(folder) / "none.parquet",
            searchr1_dir=None, searchr1_ckpt=None, chain_python=[], models_root=None, gpu_memory=0.72,
            max_num_seqs=1024, max_batched_tokens=131072, search_doc_block=1 << 20, search_query_block=2048,
            cal_processes=1)
        backend = self.backend = backend_class(world)
        checks = diag._stand_in_checks(world, folder)
        line, code = quiet(diag.execute, args.id, Path(folder) / args.id, args, lambda *_: backend, SMALL, checks, 1)
        return line, code, Path(folder) / args.id

    def test_error_mid_run_writes_incomplete_and_a_partial_bundle(self):
        class Breaking(diag.FakeBackend):
            def run(self, stage, *args, **kwargs):
                if stage == "s2":
                    raise RuntimeError("worker died")
                return super().run(stage, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            line, code, directory = self.run_with(Breaking, folder)
            self.assertEqual((line["verdict"], code), ("INCOMPLETE", 3))
            report = json.loads((directory / "incomplete.json").read_text(encoding="utf-8"))
            self.assertEqual(report["error_type"], "RuntimeError")
            self.assertEqual(report["stages_done"], ["s0", "s1", "calibrate"])
            opened = quiet(diag.unpack, [Path(p["path"]) for p in line["bundle"]], directory / "opened")
            self.assertTrue(opened["ok"])
            self.assertEqual([row["path"] for row in opened["sections"]],
                             ["s0_inventory.json", "calibration.json", "incomplete.json"])
            progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(progress["phases"]["rspo_diag"]["state"], "failed")

    def test_optional_arm_failure_does_not_change_the_verdict(self):
        class NoOptional(diag.FakeBackend):
            def run(self, stage, *args, **kwargs):
                if stage == "s1opt":
                    raise RuntimeError("no such checkpoint")
                return super().run(stage, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            line, code, directory = self.run_with(NoOptional, folder)
            self.assertNotEqual(line["verdict"], "INCOMPLETE")
            self.assertEqual(code, 0)
            summary = json.loads((directory / "rspo_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["readings"]["optional_arm"]["ran"])
            self.assertIn("no such checkpoint", summary["readings"]["optional_arm"]["reason"])
            self.assertFalse((directory / "s1opt_summary.json").exists())

    def test_failed_calibration_skips_s2_and_the_optional_arm(self):
        def failing(count_fn, Q, R):
            return {"ok": False, "sigma0": None, "method": None, "bracket": None, "trace": [], "O_cnt": None, "Q": Q,
                    "R": R, "reason": "bracket check failed"}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(diag, "calibrate", failing):
            line, code, directory = self.run_with(diag.FakeBackend, folder)
            self.assertEqual((line["verdict"], code, line["sigma0"]), ("INCOMPLETE", 1, None))
            self.assertEqual(self.backend.calls, ["s1"])
            self.assertFalse(line["validity"]["calibration_ok"])
            self.assertIsNone(line["gates"]["A3a"]["num"])
            summary = json.loads((directory / "rspo_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["readings"]["optional_arm"], {"ran": False, "reason": "calibration failed"})
            progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
            states = {row["key"]: row["state"] for row in progress["phases"]["rspo_diag"]["stages"]}
            self.assertEqual((states["calibrate"], states["s2"], states["s1opt"]), ("failed", "skipped", "skipped"))

    def test_data_changed_after_the_inventory_is_invalid(self):
        original = diag.resolve_train

        def changed(*args, **kwargs):
            train = original(*args, **kwargs)
            train["rows"]["nq"] = train["rows"]["nq"][1:]
            train["stats"]["flashrag"]["nq"] = {**train["stats"]["flashrag"]["nq"], "sha256": "0" * 64}
            return train

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(diag, "resolve_train", changed):
            line, code, _ = self.run_with(diag.FakeBackend, folder)
        self.assertEqual((line["verdict"], code), ("INCOMPLETE", 1))
        self.assertEqual([name for name, ok in line["validity"].items() if not ok], ["data_unchanged"])

    def test_inventory_only_run_stops_after_s0(self):
        with tempfile.TemporaryDirectory() as folder:
            world = diag.FakeWorld("pass")
            data = world.write_data(Path(folder) / "data")
            args = diag.build_parser().parse_args(["s0", "--id", "rspo-diag-s0-1", "--data-root", str(data),
                                                   "--policy", folder, "--e5", folder,
                                                   "--searchr1-train", str(Path(folder) / "none.parquet")])
            used = []
            line, code = quiet(diag.execute, args.id, Path(folder) / args.id, args, lambda *_: used.append(1), SMALL,
                               diag._stand_in_checks(world, folder), 1, True)
            self.assertEqual((line["verdict"], code, line["passed"], used), ("S0_PASS", 0, True, []))
            opened = quiet(diag.unpack, [Path(p["path"]) for p in line["bundle"]], Path(folder) / "opened")
            self.assertEqual([row["path"] for row in opened["sections"]], ["s0_inventory.json"])
            inventory = json.loads((Path(folder) / "opened" / "s0_inventory.json").read_text(encoding="ascii"))
            self.assertEqual((inventory["stage"], inventory["passed"], inventory["sample"]["counts"]),
                             ("S0", True, {"nq": 16, "hotpotqa": 16}))
            self.assertEqual(len(inventory["code_files"]), len(diag.RSPO_CODE_FILES))

    def test_orchestration_imports_no_heavy_library(self):
        code = ("import sys\n"
                "class Block:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name.split('.')[0] in ('numpy', 'torch', 'vllm', 'transformers', 'pyarrow'):\n"
                "            raise AssertionError('imported ' + name)\n"
                "sys.meta_path.insert(0, Block())\n"
                "import work3.rspo_diag, work3.rspo_workers, work3.rspo_inventory, work3.rspo_analysis\n")
        subprocess.run([sys.executable, "-c", code], cwd=diag.REPO, check=True, capture_output=True, timeout=120)

    def test_refusal_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            arguments = ["run", "--id", "rspo-diag-x", "--data-root", folder, "--policy", folder, "--e5", folder]
            with mock.patch.dict("os.environ", {"WIKI_RSI_ROOT": folder}), \
                    mock.patch.object(diag, "pre_start_refusals", return_value=["the GPUs are busy"]):
                output = io.StringIO()
                with redirect_stdout(output):
                    code = diag.main(arguments)
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(output.getvalue().splitlines()[-1]),
                             {"verdict": "REFUSED", "reasons": ["the GPUs are busy"]})
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_bad_arguments_are_refused(self):
        arguments = diag.build_parser().parse_args(["run", "--id", "rspo-diag-x", "--data-root", "d", "--policy",
                                                    "p", "--e5", "e", "--gpu-memory", "1.5",
                                                    "--search-query-block", "0"])
        self.assertEqual(len(diag.argument_refusals(arguments)), 2)
        self.assertEqual(diag.build_parser().parse_args(["s0", "--id", "rspo-diag-x", "--data-root", "d",
                                                         "--policy", "p", "--e5", "e"]).gpu_memory, 0.72)

    def test_selftest_command(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(quiet(diag.main, ["selftest", "--scenario", "s0fail", "--out", folder]), 0)
            self.assertEqual(quiet(diag.main, ["selftest", "--scenario", "s0fail", "--out", folder]), 2)

    def test_code_fingerprint_covers_the_listed_files(self):
        combined, digests = diag.code_fingerprint()
        self.assertEqual(sorted(digests), sorted(diag.RSPO_CODE_FILES))
        self.assertEqual(len(combined), 64)
        self.assertTrue(all(len(value) == 64 for value in digests.values()))


if __name__ == "__main__":
    unittest.main()
