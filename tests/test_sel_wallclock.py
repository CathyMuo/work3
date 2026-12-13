"""sel_diag_v1.1 (operational): no wall-clock limit ends a run; a stall is only reported (sel_diag)."""

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from work3 import sel_core, sel_diag, sel_gpu, sel_prompts, sel_train
from work3.mv_core import EXIT_STOPPED, StageFailed, read_chunk, write_chunk
from work3.sel_selftest import FAKE_SIZES, FakeEnv, World

FORMER_LIMITS = {"diag": 16 * 3600, "main": 24 * 3600, "train": 7 * 24 * 3600, "prepare": 3600, "merge": 7200}
SETTINGS = {"gpu_memory": 0.65, "max_num_seqs": 1024, "max_batched_tokens": 131072, "search_doc_block": 1 << 20,
            "search_query_block": 2048}
HOUR = 3600


class Clock:
    """Fake time: every sleep moves the clock by `step` seconds."""

    def __init__(self, step=HOUR, real=0.0):
        self.start = self.now = 1_000_000.0
        self.step, self.real, self.sleeps = step, real, 0

    def time(self):
        return self.now

    def sleep(self, _seconds):
        self.sleeps += 1
        self.now += self.step
        if self.real:
            time.sleep(self.real)

    @property
    def elapsed(self):
        return self.now - self.start


class FakeProcess:
    """Finishes with `code` at its `finish_after`-th poll; hooks run at given poll numbers."""

    def __init__(self, finish_after, code=0, hooks=None):
        self.finish_after, self.code, self.hooks = finish_after, code, dict(hooks or {})
        self.polls, self.returncode, self.pid = 0, None, None

    def poll(self):
        if self.returncode is None:
            self.polls += 1
            if self.polls in self.hooks:
                self.hooks[self.polls]()
            if self.polls >= self.finish_after:
                self.returncode = self.code
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


@contextlib.contextmanager
def fake_time(clock, killed):
    def stop(processes):
        killed.extend(process for process in processes if process.returncode is None)

    with mock.patch.object(sel_diag, "CLOCK", clock.time), mock.patch.object(sel_diag, "SLEEP", clock.sleep), \
            mock.patch.object(sel_diag, "stop_processes", stop), contextlib.redirect_stderr(io.StringIO()) as err:
        yield err


class NoLimit(unittest.TestCase):
    def test_waits_past_every_former_limit(self):
        clock, killed = Clock(), []
        processes = [FakeProcess(200), FakeProcess(150)]
        with fake_time(clock, killed):
            self.assertIsNone(sel_diag.wait_all(processes, "T0PP-SCORE"))
        self.assertEqual(clock.sleeps, 199)
        self.assertGreater(clock.elapsed, max(FORMER_LIMITS.values()))  # 199 h > 7 days
        self.assertEqual(killed, [])
        self.assertEqual([process.returncode for process in processes], [0, 0])

    def test_a_crash_still_stops_the_stage(self):
        clock, killed = Clock(), []
        processes = [FakeProcess(5, code=1), FakeProcess(100)]
        with fake_time(clock, killed), self.assertRaises(StageFailed) as raised:
            sel_diag.wait_all(processes, "T0PP-SCORE")
        self.assertEqual(raised.exception.code, "WORKER_CRASH")
        self.assertEqual(killed, [processes[1]])

    def test_a_command_has_no_limit(self):
        clock = Clock(real=0.005)
        script = "import sys, time; time.sleep(0.4); print('ok'); print('e', file=sys.stderr); sys.exit(3)"
        with fake_time(clock, []):
            done = sel_diag.run_untimed([sys.executable, "-c", script], "PREPARE")
        self.assertEqual((done.returncode, done.stdout.strip(), done.stderr.strip()), (3, "ok", "e"))
        self.assertGreater(clock.elapsed, FORMER_LIMITS["merge"])

    def test_no_time_limit_is_left(self):
        self.assertFalse(hasattr(sel_diag, "LIMITS"))
        self.assertNotIn("deadline", [item.name for item in dataclasses.fields(sel_diag.Context)])
        for name in ("gpu_refusals", "devices", "probe", "_server_imports", "_train_rows", "ensure_retriever",
                     "ensure_stub", "prepare", "train", "export"):
            self.assertIn(name, vars(sel_diag.RealEnv), name)  # the inherited versions carry time limits
        for module in (sel_diag, sel_gpu, sel_train, sel_core, sel_prompts):
            for number, line in enumerate(Path(module.__file__).read_text(encoding="utf-8").splitlines(), 1):
                if "timeout=" in line or "deadline" in line or "wait_processes(" in line or "git_head(" in line:
                    # allowed: one readiness request inside a retry loop (a slow answer is simply retried)
                    self.assertIn("retriever_ready(", line, f"{module.__name__}:{number}: {line.strip()}")


class Stall(unittest.TestCase):
    def test_a_stall_is_only_reported(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, watched = Path(scratch) / "run", Path(scratch) / "units"
            watched.mkdir()
            clock, killed = Clock(), []
            process = FakeProcess(40, hooks={30: lambda: (watched / "chunk-0000.jsonl").write_text("x")})
            with fake_time(clock, killed) as err:
                watch = sel_diag.StallWatch("T0PP-SCORE", [watched], run)
                self.assertIsNone(sel_diag.wait_all([process], "T0PP-SCORE", watch))
            self.assertEqual((process.returncode, killed), (0, []))
            lines = (run / "logs" / "stall.log").read_text(encoding="ascii").splitlines()
            self.assertEqual([line.split()[1] for line in lines], ["STALL", "STALL", "RESUMED"])
            self.assertIn("nothing is stopped", lines[0])
            state = json.loads((run / "stall.json").read_text())["labels"]["T0PP-SCORE"]
            self.assertEqual((state["state"], state["stalled"], state["warnings_total"]), ("RESUMED", False, 2))
            self.assertEqual(state["threshold_seconds"], sel_diag.STALL_AFTER)
            self.assertEqual(err.getvalue().count("STALL T0PP-SCORE"), 2)

    def test_threshold(self):
        self.assertEqual(sel_diag.STALL_AFTER, 12 * HOUR)

    def test_a_gpu_stage_runs_past_the_former_limit(self):
        """RealEnv.run_gpu with fake workers: 40 h, a stall warning, the same rows as without one."""
        with tempfile.TemporaryDirectory() as scratch:
            run = Path(scratch) / "sel-diag-run3"
            ctx = sel_diag.Context("diag", "sel-diag-run3", run, {"settings": SETTINGS}, None, "f", "h")
            ctx.files["backend"] = {"e5": "/e5", "shards": [], "expected_manifest": {}, "corpus": "/c",
                                    "offsets": "/o"}
            jobs = [{"id": f"j{index}"} for index in range(250)]

            def spawn(module, plan_path, rank, device, log):
                plan = json.loads(Path(plan_path).read_text())

                def finish():
                    for unit in plan["units"][rank::2]:
                        write_chunk(Path(unit["path"]), [{"id": job_id} for job_id in unit["ids"]])

                return FakeProcess(20 * (rank + 1), hooks={20 * (rank + 1): finish})

            class Env(sel_diag.RealEnv):
                def devices(self):
                    return ["0", "1"]

            clock, killed = Clock(), []
            with fake_time(clock, killed), mock.patch.object(sel_diag, "spawn", spawn):
                rows = Env().run_gpu(ctx, "t0pp-score", "score", jobs, {}, "/policy")
            self.assertEqual([row["id"] for row in rows], [job["id"] for job in jobs])
            self.assertGreater(clock.elapsed, FORMER_LIMITS["diag"])
            self.assertEqual(killed, [])
            state = json.loads((run / "stall.json").read_text())["labels"]["T0PP-SCORE"]
            self.assertEqual(state["warnings_total"], 2)  # at 12 h, and 12 h after the first chunks at 20 h


class Incomplete(unittest.TestCase):
    def test_a_missing_chunk_gives_only_incomplete(self):
        world = World(judge_correct={"BOTH", "HYP"}, main_correct={"BOTH"})

        class Missing(FakeEnv):
            def run_gpu(self, ctx, phase, task, jobs, extra, policy):
                if phase != "judge-adjudicate":
                    return super().run_gpu(ctx, phase, task, jobs, extra, policy)
                units = sel_diag.plan_units(ctx.work / "units" / phase, jobs, sel_diag.UNIT[task])
                for unit in units[:-1]:
                    write_chunk(Path(unit["path"]), [])
                return sel_diag.collect(units)  # the last chunk is missing

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            line, code = sel_diag.execute("sel-diag-run3", {"settings": {}}, env=Missing(world), sizes=FAKE_SIZES,
                                          root=root)
            self.assertEqual((line["verdict"], code), ("INCOMPLETE", EXIT_STOPPED))
            run = root / "sel-diag-run3"
            self.assertFalse((run / "diag" / "summary.json").exists())  # no reading, no decision
            incomplete = json.loads((run / "incomplete.json").read_text())
            self.assertEqual(incomplete["verdict"], "INCOMPLETE")
            self.assertIn("UNIT_MISSING", incomplete["reason"])
            line, code = sel_diag.execute("sel-diag-run3", {"settings": {}}, env=FakeEnv(world), sizes=FAKE_SIZES,
                                          root=root, resume=True)
            self.assertEqual((line["verdict"], code), ("CHS_GO", 0))

    def test_collect_needs_every_chunk(self):
        with tempfile.TemporaryDirectory() as scratch:
            units = sel_diag.plan_units(Path(scratch), [{"id": str(index)} for index in range(250)], 100)
            for unit in units[:2]:
                write_chunk(Path(unit["path"]), [{"id": job_id} for job_id in unit["ids"]])
            with self.assertRaises(StageFailed) as raised:
                sel_diag.collect(units)
            self.assertEqual(raised.exception.code, "UNIT_MISSING")
            self.assertIsNone(read_chunk(units[2]["path"]))


if __name__ == "__main__":
    unittest.main()
