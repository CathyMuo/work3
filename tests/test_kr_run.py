import argparse
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from work3 import kr_run, kr_stages  # noqa: E402
from work3.rspo_bundle import join, parse  # noqa: E402


class Impl:
    """Stage functions by name; `behaviour[name]` is a list of exceptions to raise before succeeding."""

    def __init__(self, behaviour=None, side=None):
        def passing(ctx):
            kr_run.write_atomic(ctx.path("g1", "verdict.json"), json.dumps({"verdict": "G1_PASS_STUDENT"}))

        self.behaviour, self.calls, self.side = dict(behaviour or {}), [], {"J1": passing, **(side or {})}

    def stage(self, name):
        def run(ctx, spec):
            self.calls.append(name)
            queue = self.behaviour.get(name, [])
            if queue:
                raise queue.pop(0)
            if name in self.side:
                self.side[name](ctx)
            for rel in self.outputs(ctx, name):
                kr_run.write_atomic(ctx.path(rel), json.dumps({"stage": name}))
            if name == "BUNDLE":
                ctx.note["bundle"] = kr_run.write_bundle(ctx)
            return {"outputs": self.outputs(ctx, name)}

        return run

    def outputs(self, ctx, name):
        return [] if name == "BUNDLE" else [f"out/{name}.json"]


def make_ctx(root, clock=time.time):
    root = Path(root)
    for sub in ("stages", "logs", "g1", "g2"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    kr_run.write_atomic(root / "inputs.json", json.dumps({"run": "kr-h1-t", "head": "abc", "fingerprint": "f" * 64}))
    return kr_run.Ctx(root, argparse.Namespace(), clock=clock)


def retry(code="STAGE_ERROR"):
    return kr_run.StageError(code, "boom", retry=True, exit_code=3)


class OrchestratorTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "kr-h1-t"

    def tearDown(self):
        self.directory.cleanup()

    def test_stage_order_markers_status_and_bundle(self):
        ctx, impl = make_ctx(self.root), Impl()
        code, stopped = kr_run.execute(ctx, impl)
        self.assertEqual(impl.calls, list(kr_run.NAMES))
        self.assertEqual(len(kr_run.NAMES), 21)
        self.assertEqual(kr_run.NAMES[0], "S0")
        self.assertEqual(kr_run.NAMES[-1], "BUNDLE")
        self.assertEqual((code, stopped), (kr_run.EXIT_INVALID, None))  # no decision file: not finished
        for name in kr_run.NAMES:
            self.assertEqual(kr_run.read_marker(ctx, name)["status"], "DONE")
        status = (self.root / "STATUS.txt").read_bytes()
        self.assertTrue(status.isascii())
        lines = status.decode().splitlines()
        self.assertTrue(lines[0].startswith("kr-h1-t HEAD=abc fingerprint="))
        self.assertEqual([line.split(":")[0] for line in lines[1:4]], ["DECISION", "G1", "G2"])
        self.assertEqual(sum(1 for line in lines if line.startswith("  ")), 21)
        self.assertTrue(lines[-2].startswith("FAILURES:"))
        self.assertTrue(lines[-1].startswith("NEXT:"))
        self.assertTrue((self.root / "progress.json").is_file())

    def test_resume_skips_finished_stages_but_redoes_a_changed_one_and_always_bundles(self):
        ctx = make_ctx(self.root)
        kr_run.execute(ctx, Impl())
        impl = Impl()
        kr_run.execute(make_ctx(self.root), impl)
        self.assertEqual(impl.calls, ["BUNDLE"])
        (self.root / "out" / "J1A.json").write_text("changed")
        impl = Impl()
        kr_run.execute(make_ctx(self.root), impl)
        self.assertEqual(impl.calls, ["J1A", "BUNDLE"])
        (self.root / "out" / "VOCAB.json").unlink()
        impl = Impl()
        kr_run.execute(make_ctx(self.root), impl)
        self.assertEqual(impl.calls, ["VOCAB", "BUNDLE"])

    def test_a_running_marker_is_redone(self):
        ctx = make_ctx(self.root)
        kr_run.execute(ctx, Impl())
        marker = kr_run.read_marker(ctx, "PREP")
        marker["status"] = "RUNNING"
        kr_run.write_marker(ctx, marker)
        impl = Impl()
        kr_run.execute(make_ctx(self.root), impl)
        self.assertEqual(impl.calls, ["PREP", "BUNDLE"])

    def test_runtime_errors_retry_twice_then_fail_the_critical_stage(self):
        ctx = make_ctx(self.root)
        impl = Impl({"G1_MAIN": [retry(), retry()]})
        code, _ = kr_run.execute(ctx, impl)
        self.assertEqual(kr_run.read_marker(ctx, "G1_MAIN")["attempts"], 3)
        self.assertEqual(kr_run.read_marker(ctx, "G1_MAIN")["status"], "DONE")
        self.assertEqual(impl.calls.count("G1_MAIN"), 3)
        shutil_target = Path(self.directory.name) / "second" / "kr-h1-t"
        ctx = make_ctx(shutil_target)
        impl = Impl({"G1_MAIN": [retry(), retry(), retry("HANG_TIMEOUT")]})
        code, stopped = kr_run.execute(ctx, impl)
        self.assertEqual((code, stopped), (kr_run.EXIT_STOPPED, "G1_MAIN"))
        self.assertEqual(impl.calls.count("G1_MAIN"), 3)
        self.assertNotIn("J1A", impl.calls)
        self.assertEqual(impl.calls[-1], "BUNDLE")  # the bundle is written whatever happened
        failed = (shutil_target / "FAILED_G1_MAIN.txt").read_text().splitlines()
        self.assertEqual(failed[0], "HANG_TIMEOUT")
        self.assertIn("attempts: 3", failed)
        self.assertTrue((shutil_target / "FAILED_G1_MAIN.txt").read_bytes().isascii())

    def test_a_failed_self_check_is_not_retried(self):
        ctx = make_ctx(self.root)
        impl = Impl({"LENSCHECK": [kr_run.StageError("LENS_ROUNDTRIP_FAIL", "x", retry=True, selfcheck=True)]})
        code, stopped = kr_run.execute(ctx, impl)
        self.assertEqual((code, stopped), (kr_run.EXIT_STOPPED, "LENSCHECK"))
        self.assertEqual(impl.calls.count("LENSCHECK"), 1)
        self.assertEqual((self.root / "FAILED_LENSCHECK.txt").read_text().splitlines()[0], "LENS_ROUNDTRIP_FAIL")

    def test_s0_failure_exits_with_four(self):
        ctx = make_ctx(self.root)
        code, stopped = kr_run.execute(ctx, Impl({"S0": [kr_run.StageError("MISSING", "gone", selfcheck=True)]}))
        self.assertEqual((code, stopped), (kr_run.EXIT_S0, "S0"))

    def test_memory_fallback_steps_and_the_end_of_the_ladder(self):
        ctx = make_ctx(self.root)
        oom = lambda: kr_run.StageError("OOM", "memory", retry=True, exit_code=137)  # noqa: E731
        impl = Impl({"G1_MAIN": [oom(), oom()]})
        kr_run.execute(ctx, impl)
        self.assertEqual(ctx.memory_level["G1_MAIN"], 2)
        self.assertEqual(len(ctx.inputs["fallbacks"]), 2)
        self.assertEqual(kr_run.read_marker(ctx, "G1_MAIN")["status"], "DONE")
        other = make_ctx(Path(self.directory.name) / "b" / "kr-h1-t")
        kr_run.execute(other, Impl({"G1_MAIN": [oom(), oom(), oom()]}))
        self.assertEqual(kr_run.read_marker(other, "G1_MAIN")["status"], "FAILED")
        self.assertTrue((Path(self.directory.name) / "b" / "kr-h1-t" / "FAILED_G1_MAIN.txt").read_text().startswith(
            "OOM_AFTER_FALLBACK"))
        self.assertEqual(kr_run.INFERENCE_MEMORY, (0.72, 0.65, 0.60))
        self.assertEqual(kr_run.INFERENCE_QUERY_BLOCK, (2048, 1024, 1024))

    def test_a_non_critical_failure_does_not_stop_the_run(self):
        ctx = make_ctx(self.root)
        impl = Impl({"G1_SCORE": [retry()] * 3})
        code, stopped = kr_run.execute(ctx, impl)
        self.assertEqual(kr_run.read_marker(ctx, "G1_SCORE")["status"], "FAILED")
        self.assertIsNone(stopped)
        self.assertIn("J2", impl.calls)
        self.assertEqual(kr_run.NAMES.index("G1_SCORE"), 6)

    def test_optional_stages_always_run_whatever_the_clock_says(self):
        for clock, name in ((1_000_000.0, "near"), (4_000_000_000.0, "far")):
            ctx = make_ctx(Path(self.directory.name) / name / "kr-h1-t", clock=lambda clock=clock: clock)
            impl = Impl()
            kr_run.execute(ctx, impl)
            for stage in ("TRAIN_RA", "G1_OPTIONAL"):
                self.assertIn(stage, impl.calls)
            self.assertEqual({kr_run.read_marker(ctx, stage)["status"] for stage in kr_run.NAMES}, {"DONE"})
        self.assertEqual(kr_run.STAGE_SKIPPED, ("SKIPPED_PROTOCOL",))

    def test_a_failed_side_stage_is_recorded_as_failed_and_the_run_goes_on_to_the_bundle(self):
        for name in ("TRAIN_RA", "G1_OPTIONAL", "G1_SCORE", "J2_INTERIM"):
            ctx = make_ctx(Path(self.directory.name) / name / "kr-h1-t")
            impl = Impl({name: [kr_run.StageError("SMOKE_FAIL", "x", selfcheck=True)]})
            code, stopped = kr_run.execute(ctx, impl)
            self.assertEqual(kr_run.read_marker(ctx, name)["status"], "FAILED", name)
            self.assertTrue((Path(self.directory.name) / name / "kr-h1-t" / f"FAILED_{name}.txt").is_file())
            self.assertIsNone(stopped)
            self.assertNotEqual(code, kr_run.EXIT_STOPPED)
            self.assertIn("BUNDLE", impl.calls)
            self.assertEqual(impl.calls[-1], "BUNDLE")

    def test_no_stage_status_comes_from_the_clock(self):
        source = {name: Path(kr_run.__file__).with_name(name).read_text(encoding="utf-8")
                  for name in ("kr_run.py", "kr_stages.py")}
        for name, text in source.items():
            self.assertNotIn("SKIPPED_DEADLINE", text, name)
        for forbidden in ("parse_deadline", "past_deadline", "stage_estimate", "DEFAULT_SOFT_DEADLINE"):
            self.assertFalse(hasattr(kr_run, forbidden), forbidden)
        spec = kr_run.SPECS["TRAIN_RA"]
        for forbidden in ("optional", "est", "blocks"):
            self.assertFalse(hasattr(spec, forbidden), forbidden)
        self.assertFalse(spec.critical)
        self.assertFalse(kr_run.SPECS["G1_OPTIONAL"].critical)

    def test_stop_after_runs_to_that_stage_then_bundles(self):
        ctx = make_ctx(self.root)
        impl = Impl()
        code, stopped = kr_run.execute(ctx, impl, "J1")
        self.assertEqual((code, stopped), (kr_run.EXIT_OK, "J1"))
        self.assertEqual(impl.calls, list(kr_run.NAMES[:kr_run.NAMES.index("J1") + 1]) + ["BUNDLE"])
        self.assertEqual(kr_run.read_marker(ctx, "PREP")["status"], "PENDING")
        impl = Impl()
        kr_run.execute(make_ctx(self.root), impl)
        self.assertEqual(impl.calls[0], "PREP")  # resume continues with the first unfinished stage

    def test_protocol_skip_follows_the_g1_verdict(self):
        def lens_fail(ctx):
            kr_run.write_atomic(ctx.path("g1", "verdict.json"), json.dumps({"verdict": "G1_LENS_FAIL"}))

        ctx, impl = make_ctx(self.root), Impl(side={"J1": lens_fail})
        kr_run.execute(ctx, impl)
        for name in kr_run.NAMES[kr_run.NAMES.index("PREP"):kr_run.NAMES.index("TRAIN_RA") + 1]:
            self.assertEqual(kr_run.read_marker(ctx, name)["status"], "SKIPPED_PROTOCOL", name)
        self.assertIn("G1_OPTIONAL", impl.calls)

    def test_exit_code_is_zero_only_with_a_research_decision(self):
        def decide(ctx):
            kr_run.write_atomic(ctx.path("decision.json"), json.dumps({"decision": "H1_GO_RL", "next": "x"}))

        self.assertEqual(kr_run.execute(make_ctx(self.root), Impl(side={"J2": decide}))[0], kr_run.EXIT_OK)

        def pending(ctx):
            kr_run.write_atomic(ctx.path("decision.json"), json.dumps({"decision": "PENDING", "next": "x"}))

        other = Path(self.directory.name) / "p" / "kr-h1-t"
        self.assertEqual(kr_run.execute(make_ctx(other), Impl(side={"J2": pending}))[0], kr_run.EXIT_INVALID)

    def test_failure_file_escapes_non_ascii_and_keeps_the_last_200_log_lines(self):
        ctx = make_ctx(self.root)
        (self.root / "logs" / "VOCAB.log").write_text("".join(f"line {i} é\n" for i in range(500)),
                                                      encoding="utf-8")
        kr_run.write_failure(ctx, "VOCAB", "ENV_X", "café failed", 2, [3, 3])
        data = (self.root / "FAILED_VOCAB.txt").read_bytes()
        self.assertTrue(data.isascii())
        text = data.decode().splitlines()
        self.assertEqual(text[0], "ENV_X")
        self.assertIn("line 499 \\xe9", text[-1])
        self.assertEqual(sum(1 for line in text if line.startswith("line ")), 200)

    def test_run_names(self):
        for good in ("kr-h1-run1", "kr-h1-0", "kr-h1-a-b-c"):
            self.assertTrue(kr_run.RUN_ID.fullmatch(good))
        for bad in ("run1", "kr-h1-", "kr-h1-A", "kr-h1-a b", "kr-h1-" + "a" * 42, "../kr-h1-a"):
            self.assertFalse(kr_run.RUN_ID.fullmatch(bad), bad)


class ExecutorTest(unittest.TestCase):
    def test_exit_codes_logs_and_hang_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "x.log"
            executor = kr_run.Executor(poll=0.1)
            self.assertEqual(executor.run("t", [sys.executable, "-c", "print('hi'); raise SystemExit(3)"],
                                          dict(os.environ), directory, log), 3)
            self.assertIn("hi", log.read_text())
            started = time.time()
            code = executor.run("t", [sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ),
                                directory, Path(directory) / "h.log", hang=0.5)
            self.assertEqual(code, -9)
            self.assertLess(time.time() - started, 15)
            # a process that keeps writing is not hung
            code = executor.run("t", [sys.executable, "-c", "import time\nfor i in range(8):\n print(i, flush=True)\n"
                                      "time.sleep(0.2)"], dict(os.environ), directory, Path(directory) / "g.log",
                                hang=1.0)
            self.assertEqual(code, 0)

    def test_the_process_group_is_killed_with_the_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "child.pid"
            script = ("import subprocess, sys, time\n"
                      f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                      f"open({str(marker)!r}, 'w').write(str(p.pid))\ntime.sleep(60)\n")
            kr_run.Executor(poll=0.1).run("t", [sys.executable, "-c", script], dict(os.environ), directory,
                                          Path(directory) / "k.log", hang=1.5)
            pid = int(marker.read_text())
            time.sleep(0.5)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


class BundleTest(unittest.TestCase):
    def test_sections_split_into_ascii_parts_of_at_most_90000_bytes_and_rejoin(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(Path(directory) / "kr-h1-t")
            big = {"rows": [{"text": "café " * 20, "n": i} for i in range(1500)]}
            kr_run.write_atomic(ctx.path("g1", "readouts.json"), json.dumps(big))
            files = kr_run.write_bundle(ctx)
            self.assertGreater(len(files), 1)
            parts = []
            for entry in files:
                data = (ctx.root / entry["file"]).read_bytes()
                self.assertTrue(data.isascii())
                self.assertLessEqual(len(data), 90000)
                self.assertTrue(entry["ok"])
                parts.append(data.decode())
            self.assertTrue(entry["file"].startswith("return_bundle.part"))
            header, sections = parse(join(parts).decode())
            names = [section["path"] for section in sections]
            self.assertEqual(names[0], "inputs.json")
            self.assertEqual(len(names), len(kr_run.BUNDLE_SECTIONS))
            self.assertTrue(all(section["ok"] for section in sections))
            self.assertEqual(header["protocol"], "kr_h1_v2.2")

    def test_a_small_bundle_is_one_file_and_a_missing_file_gives_a_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(Path(directory) / "kr-h1-t")
            files = kr_run.write_bundle(ctx)
            self.assertEqual([entry["file"] for entry in files], ["return_bundle.txt"])
            header, sections = parse((ctx.root / "return_bundle.txt").read_text())
            by_name = {section["path"]: section["content"] for section in sections}
            self.assertEqual(by_name["g2_verdict.json"].strip(), b"{}")


class PreflightBundleTest(unittest.TestCase):
    def test_a_failed_vocab_stage_still_puts_its_inventory_into_the_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(Path(directory) / "kr-h1-t")
            kr_run.write_atomic(ctx.path("vocab", "vocab.json"), json.dumps(
                {"ok": False, "code": "FIC_SPACE_SHORT", "n_keys": 123, "w7": 4, "distinct_words": 99}))
            kr_run.write_bundle(ctx)
            _, sections = parse((ctx.root / "return_bundle.txt").read_text())
            by_name = {section["path"]: section["content"] for section in sections}
            self.assertEqual(json.loads(by_name["vocab.json"])["n_keys"], 123)

    def test_the_preflight_stops_after_lenscheck_and_a_resume_continues_with_g1_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(Path(directory) / "kr-h1-t")
            impl = Impl()
            code, stopped = kr_run.execute(ctx, impl, "LENSCHECK")
            self.assertEqual((code, stopped), (kr_run.EXIT_OK, "LENSCHECK"))
            self.assertEqual(impl.calls, ["S0", "VOCAB", "LENSCHECK", "BUNDLE"])
            impl = Impl()
            kr_run.execute(make_ctx(ctx.root), impl)
            self.assertEqual(impl.calls[0], "G1_SMOKE")


class StartTest(unittest.TestCase):
    def args(self, **kw):
        base = dict(command="run", id="kr-h1-run1", retriever_port=8200, retriever_port_2=8201)
        return argparse.Namespace(**{**base, **kw})

    def gpus(self, used=0, count=4, apps=""):
        rows = "".join(f"{i}, NVIDIA H800, 81559, {used}\n" for i in range(count))
        uuids = "".join(f"{i}, GPU-{i}\n" for i in range(count))
        return lambda: {"gpus": rows, "apps": apps, "uuids": uuids, "visible": None}

    def refusals(self, args=None, root="/nonexistent/kr-h1-run1", gpus=None, environment=None):
        env = {"AP_PYTHON": "/x/python", "DRZERO_PY": "/y/python", "DRZERO_DIR": "/z", "KR_CKPT_ROOT": "/c"}
        env.update(environment or {})
        with mock.patch.dict(os.environ, env), mock.patch.object(kr_stages, "git_porcelain", return_value=""):
            return kr_stages.pre_start_refusals(args or self.args(), root, gpus or self.gpus())

    def test_a_clean_start_is_accepted(self):
        self.assertEqual(self.refusals(), [])

    def test_refusals(self):
        self.assertTrue(any("run name" in r for r in self.refusals(self.args(id="run1"))))
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(any("already exists" in r for r in self.refusals(root=directory)))
        self.assertTrue(any("GPU_BUSY" in r for r in self.refusals(gpus=self.gpus(used=2000))))
        self.assertTrue(any("GPU_BUSY" in r for r in self.refusals(gpus=self.gpus(count=3))))
        self.assertTrue(any("GPU_BUSY" in r for r in self.refusals(gpus=self.gpus(apps="1, 500, GPU-0\n"))))
        self.assertTrue(any("AP_PYTHON" in r for r in self.refusals(environment={"AP_PYTHON": ""})))
        with mock.patch.object(kr_stages, "port_free", return_value=False):
            self.assertTrue(any("port 8200" in r for r in self.refusals()))
        with mock.patch.dict(os.environ, {"AP_PYTHON": "a", "DRZERO_PY": "b", "DRZERO_DIR": "c", "KR_CKPT_ROOT": "d"}), \
                mock.patch.object(kr_stages, "git_porcelain", return_value=" M file\n"):
            reasons = kr_stages.pre_start_refusals(self.args(), "/nonexistent/x", self.gpus())
            self.assertIn("git status --porcelain is not empty", reasons)

    def test_s0_does_not_look_at_the_gpus(self):
        def broken():
            raise AssertionError("the S0 command must not query the GPUs")

        self.assertEqual(self.refusals(self.args(command="s0"), gpus=broken), [])

    def test_preflight_is_cpu_only_but_still_needs_the_checkpoint_root_and_a_clean_tree(self):
        def broken():
            raise AssertionError("preflight must not query the GPUs")

        args = self.args(command="preflight")
        self.assertEqual(self.refusals(args, gpus=broken), [])
        with mock.patch.object(kr_stages, "port_free", return_value=False):  # busy ports do not matter either
            self.assertEqual(self.refusals(args, gpus=broken), [])
        self.assertTrue(any("KR_CKPT_ROOT" in r for r in self.refusals(args, gpus=broken,
                                                                       environment={"KR_CKPT_ROOT": ""})))
        self.assertTrue(any("run name" in r for r in self.refusals(self.args(command="preflight", id="x"), gpus=broken)))
        self.assertTrue(kr_run.build_parser().parse_args(["preflight", "--id", "kr-h1-v2-run1"]).command == "preflight")

    def test_gpu_refusals_are_the_ones_of_a_full_run(self):
        self.assertEqual(kr_stages.gpu_refusals(self.args(), self.gpus()), [])
        self.assertTrue(any("GPU_BUSY" in r for r in kr_stages.gpu_refusals(self.args(), self.gpus(used=3000))))

    def test_resume_after_a_preflight_refuses_busy_gpus_but_not_a_cpu_only_resume(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"KR_ROOT": directory}):
            ctx = make_ctx(Path(directory) / "kr-h1-t")
            for name in ("S0", "VOCAB", "LENSCHECK"):
                marker = kr_run.read_marker(ctx, name)
                marker.update(status="DONE")
                kr_run.write_marker(ctx, marker)
            busy = mock.patch.object(kr_stages, "gpu_refusals", return_value=["GPU_BUSY: stand-in"])
            same_code = mock.patch.object(kr_stages, "code_fingerprint", return_value=("f" * 64, {}))
            out = io.StringIO()
            with busy, same_code, redirect_stdout(out):
                code = kr_run.main(["resume", "--id", "kr-h1-t"])
            self.assertEqual(code, kr_run.EXIT_REFUSED)
            self.assertIn("GPU_BUSY", out.getvalue())
            [stream.close() for stream in kr_stages._LOCKS]; kr_stages._LOCKS.clear()  # release the run lock
            with busy as patched, same_code, mock.patch.object(kr_run, "execute", return_value=(0, "LENSCHECK")), \
                    redirect_stdout(io.StringIO()):
                code = kr_run.main(["resume", "--id", "kr-h1-t", "--stop-after", "LENSCHECK"])
            self.assertEqual(code, 0)
            patched.assert_not_called()
            [stream.close() for stream in kr_stages._LOCKS]; kr_stages._LOCKS.clear()

    def test_the_command_line_has_no_soft_deadline_and_stops_only_after_cpu_stages(self):
        parser = kr_run.build_parser()
        for command in ("run", "resume", "s0", "preflight"):
            with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as raised:
                parser.parse_args([command, "--id", "kr-h1-x", "--soft-deadline", "2026-12-07T08:00+08:00"])
            self.assertEqual(raised.exception.code, 2, command)
        for stage in ("J1", "G1_MAIN", "BUNDLE"):
            with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as raised:
                parser.parse_args(["resume", "--id", "kr-h1-x", "--stop-after", stage])
            self.assertEqual(raised.exception.code, 2, stage)
        for stage in kr_run.CPU_STAGES:
            self.assertEqual(parser.parse_args(["resume", "--id", "kr-h1-x", "--stop-after", stage]).stop_after, stage)
        self.assertEqual(kr_run.CPU_STAGES, ("S0", "VOCAB", "LENSCHECK"))

    def test_initialise_writes_no_deadline_and_the_new_protocol_name(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"AP_PYTHON": "a"}):
            root = Path(directory) / "kr-h1-x"
            args = argparse.Namespace(command="run", id="kr-h1-x", stop_after=None, gpu_memory=0.72,
                                      retriever_port=8200, retriever_port_2=8201)
            kr_stages.initialise(args, root)
            inputs = json.loads((root / "inputs.json").read_text())
        self.assertEqual(inputs["protocol"], "kr_h1_v2.2")
        self.assertFalse([key for key in inputs if "deadline" in key.lower()])

    def test_resume_refuses_other_code_than_the_one_that_started_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "kr-h1-t"
            self.assertTrue(kr_stages.resume_refusals(root))  # no inputs.json
            make_ctx(root)
            self.assertEqual(kr_stages.resume_refusals(root, "f" * 64), [])
            reasons = kr_stages.resume_refusals(root, "e" * 64)
            self.assertEqual(len(reasons), 1)
            self.assertIn("RESUME_CODE_MISMATCH", reasons[0])
            with mock.patch.dict(os.environ, {"KR_ROOT": directory}), redirect_stdout(io.StringIO()) as out:
                code = kr_run.main(["resume", "--id", "kr-h1-t"])
            self.assertEqual(code, kr_run.EXIT_REFUSED)
            self.assertIn("RESUME_CODE_MISMATCH", out.getvalue())

    def test_the_run_lock_admits_one_orchestrator(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(kr_stages.acquire_lock(directory))
            code = ("import sys; sys.path.insert(0, %r); from work3 import kr_stages; "
                    "print(kr_stages.acquire_lock(%r))" % (str(Path(__file__).resolve().parents[1]), directory))
            import subprocess
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertEqual(out.stdout.strip(), "False")


class SelfTestTest(unittest.TestCase):
    def test_every_verdict_branch_runs_on_stand_in_stages(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = kr_stages.selftest()
        result = json.loads(stream.getvalue().strip().splitlines()[-1])
        self.assertEqual(code, 0)
        self.assertTrue(result["selftest"])
        self.assertEqual({row["decision"] for row in result["scenarios"]},
                         {"INCOMPLETE", "H1_STOP_LENS", "H1_GO_RL", "H1_GO_RL_AND_OPD", "H1_WEAK_RL", "H1_OPD_ONLY",
                          "H1_STOP_TRAINING", "H1_STOP_NO_PHENOMENON", "PENDING"})
        self.assertEqual({row["g1"] for row in result["scenarios"]},
                         {"G1_INCOMPLETE", "G1_LENS_FAIL", "G1_PASS_STUDENT", "G1_PASS_BOTH", "G1_PASS_TEACHER",
                          "G1_NO_PHENOMENON"})
        self.assertEqual({row["g2"] for row in result["scenarios"]},
                         {"G2_NOT_RUN", "G2_FULL_PASS", "G2_WEAK_PASS", "G2_FAIL", "G2_INCOMPLETE"})


if __name__ == "__main__":
    unittest.main()
