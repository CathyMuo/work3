"""G0-B section 3.4: a non-finite STOP and a separate, single fallback. No model, GPU or service."""

import contextlib
import fcntl
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_dgr_run import actor_line, config
from work3 import dgr_panels, dgr_run as dr, dgr_stats


class Fallback(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.cfg = config(self.out, resume_b0_fallback=True)
        self.run = self.out / "runs" / "train-b0-s2"
        self.old = self.out / "dgr_g0b.json"
        self.tool = {"tool": "sampler", "decided": True, "r0_run": "eval-init-sampler",
                     "identity": dr.evaluation_identity(self.cfg, "sampler")}
        self.panel = {s: list(range(100*i, 100*i+100)) for i, s in enumerate(dgr_stats.SOURCES6)}
        self.base = ([1]*40 + [0]*60)*6
        dr.write_json(self.out / dr.TOOL_FILE, self.tool)
        dr.write_json(self.out / "dryrun.json", {"steps_rule": {"steps": 200}, "weights_equal_init": True})
        dr.write_json(self.out / "g0r.json", {"verdict": "DONE", "r0_run": self.tool["r0_run"], "val_batch": 256,
                                              "r0": {"S": {"M6": 40.0}}, "tool": self.tool})
        dr.write_json(self.out / "runs" / self.tool["r0_run"] / "run.json",
                      {"run": self.tool["r0_run"], "rows": len(self.base), "em_bitmap": dgr_panels.pack_bits(self.base),
                       "S": {"M6": 40.0}, "order_check": True, "metric_check": True})
        fingerprint, _ = dr.code_fingerprint(dr.REPO, dr.CODE_FILES)
        dr.write_json(self.out / "selftest.json", {"verdict": "PASS", "fingerprint": fingerprint, "census": True})
        self.complete("dryrun-init", 16)
        first = self.complete("train-b0-s1", 200)
        dr.write_json(first / "timing.json", {"padding": ["x" * 100] * 500})  # split original return
        settings = dr.run_settings(self.cfg, self.run.name, "train", self.cfg.models["INIT"], self.cfg.test_files,
                                   256, seed=2, lr=1e-6, steps=200, skip_validation=True)
        dr.write_json(self.run / "settings.json", dr.leveled(settings, "resident"))
        reason = self.nonfinite(self.run)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(dr, "git_head", return_value="0"*40))
        self.env = stack.enter_context(mock.patch.object(dr, "check_environment"))
        stack.enter_context(mock.patch.object(dr, "build_panels", return_value=({}, {"S": self.panel}, {})))
        self.training = stack.enter_context(mock.patch.object(dr, "train_runs", side_effect=self.train))
        with contextlib.redirect_stdout(io.StringIO()):
            dr.finish(self.out, "dgr_g0b", "STOP", reason, {}, [dr.TOOL_FILE], ("train-",))
        self.original = self.snapshot()
        self.collapse, self.strong, self.scatter = False, False, False

    def complete(self, name, steps):
        run = self.out / "runs" / name
        dr.write_json(run / "fit_done.json", {"global_steps": steps+1})
        (run / "train.log").write_text("".join(actor_line(i) for i in range(1, steps+1)))
        (run / "steps.jsonl").write_text("".join(json.dumps({"step": i})+"\n" for i in range(1, steps+1)))
        return run

    def nonfinite(self, run):
        run.mkdir(parents=True, exist_ok=True)
        (run / "train.log").write_text(actor_line(99, actor__grad_norm="nan") + "[dp_actor] non-finite grad_norm\n")
        with self.assertRaises(dr.Stop) as error:
            dr.refuse_nonfinite(run, dr.scan_run(run, 200))
        return str(error.exception)

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.out.rglob("*") if p.is_file()}

    def invoke(self, expected="STOP"):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = dr.run_g0b(self.cfg)
        last = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual((status, last["verdict"]), (0 if expected == "PASS" else 1, expected), last)
        return last

    def train(self, cfg, out, specs, steps, batch, test, panels):
        self.assertEqual((steps, batch), (200, 256))
        found = {}
        for name, lr, kl, seed in specs:
            b1 = name.startswith("train-b1f-")
            self.assertEqual((lr, kl), (1e-6 if b1 else 5e-7, 0.005))
            gain = int(self.strong and b1) + (seed * 3 if self.scatter else 0)
            reward = 0.1 if self.collapse and seed == 2 else 0.45
            found[name] = {"run": name, "em": self.base, "S": {"M6": 40.0+gain},
                           "train_em": [0.4]*180 + [reward]*20, "pairing": [str(seed)]*20}
        return found

    def test_read_only_check_and_no_implicit_fallback(self):
        self.assertGreater(len(list((self.out / "bundle_dgr_g0b").glob("*.txt"))), 1)
        self.cfg.resume_b0_fallback = False
        self.cfg.check_b0_fallback = True
        check = self.invoke("PASS")
        self.assertEqual(check["source"]["run"], self.run.name)
        self.assertEqual(check["diagnostics_90_100"][self.run.name]["99"]["actor/grad_norm"], "nan")
        self.assertNotIn("score_mean", json.dumps(check))
        self.cfg.check_b0_fallback = False
        self.assertIn("do not restart", self.invoke()["reason"])
        self.assertEqual(self.original, self.snapshot())
        self.env.assert_not_called()

    def test_previous_selftest_return_and_sampler_precondition(self):
        old = self.out / "dgr_g0a_selftest.json"
        old.write_text("{}")
        self.env.side_effect = dr.Stop("smoke not available")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dr.run_g0a_selftest(self.cfg), dr.EXIT_STOP)
        self.assertEqual(old.read_text(), "{}")
        self.assertTrue((self.out / "bundle_dgr_g0a_selftest_fallback").is_dir())
        path = self.out / "selftest.json"
        dr.write_json(path, dict(dr.read_json(path), census=False))
        self.assertIn("sample", self.invoke()["reason"])
        self.training.assert_not_called()

    def test_cli_flags_are_explicit(self):
        with mock.patch.object(dr, "run_g0b", return_value=0) as entry:
            for flag in ("--check-b0-fallback", "--resume-b0-fallback"):
                dr.main(["g0b", flag, "--out", str(self.out), "--sr1-root", str(self.out)])
                conf = entry.call_args.args[0]
                self.assertEqual((conf.check_b0_fallback, conf.resume_b0_fallback),
                                 (flag.startswith("--check"), flag.startswith("--resume")))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            dr.main(["g0b", "--resume-b0-fallback", "--check-b0-fallback"])

    def test_concurrent_fallback_stops_before_touching_runs(self):
        with (self.out / ".g0b_fallback.lock").open("a", encoding="ascii") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(dr, "run_g0b") as entry, contextlib.redirect_stdout(io.StringIO()) as output:
                result = dr.main(["g0b", "--resume-b0-fallback", "--out", str(self.out), "--sr1-root", str(self.out)])
        self.assertEqual(result, dr.EXIT_STOP)
        self.assertEqual(json.loads(output.getvalue())["verdict"], "STOP")
        entry.assert_not_called()

    def test_stale_or_unrelated_stop_and_invalid_evidence(self):
        for path, replacements in (
                (self.old, [{"verdict": "PASS"}, {"reason": "train-b1-s2: non-finite updates were skipped x"},
                            {"reason": "train-b0-s2: out of memory"}, {"protocol": "old"}, {"stages": {"g0b": "DONE"}}]),
                (self.run / "settings.json", [{"lr": 5e-7}, {"seed": 1}, {"kl_coef": 0.005}, {"model": "other"}]),
                (self.run / "log_scan.json", [{"nonfinite": False}, {"metric_hit_count": 0}]),
                (self.out / "dryrun.json", [{"steps_rule": {"steps": 150}}, {"weights_equal_init": False}]),
                (self.out / "g0r.json", [{"r0_run": "other"}, {"val_batch": 128}, {"tool": {}}])):
            original = dr.read_json(path)
            for changes in replacements:
                with self.subTest(path=path.name, changes=changes):
                    dr.write_json(path, dict(original, **changes))
                    self.assertIn("admission", self.invoke()["reason"])
            dr.write_json(path, original)
        self.env.assert_not_called()
        self.training.assert_not_called()

    def test_missing_files_and_unconfirmed_log(self):
        for p in (self.run / "train.log", self.run / "log_scan.json", self.run / "settings.json",
                  self.old, next((self.out / "bundle_dgr_g0b").glob("*.txt"))):
            data = p.read_bytes()
            p.unlink()
            self.invoke()
            p.write_bytes(data)
        (self.run / "train.log").write_text(actor_line(99))
        self.assertIn("does not confirm", self.invoke()["reason"])
        self.env.assert_not_called()

    def test_fallback_only_and_old_files_untouched(self):
        self.strong = True
        result = self.invoke("PASS")
        self.assertEqual(result["experiment"], "dgr_g0b_fallback")
        self.assertEqual(result["stages"]["bstar"]["config"], "fallback")
        self.assertEqual(result["stages"]["bstar"]["arm"], "B1")
        names = [s[0] for call in self.training.call_args_list for s in call.args[2]]
        self.assertEqual(names, [f"train-b{arm}f-s{seed}" for arm in (0, 1) for seed in (1, 2, 3)])
        after = self.snapshot()
        self.assertEqual({p: after[p] for p in self.original}, self.original)
        self.assertFalse((self.out / "g0b.json").exists())
        self.assertEqual(len(dr.read_json(self.out / "g0b_fallback.json")["configs"]), 1)
        self.assertTrue(all(Path(f).parent.name == "bundle_dgr_g0b_fallback" for f in result["bundle"]))
        self.assertNotIn("train-b0-s1_", "".join(Path(f).read_text() for f in result["bundle"]))

    def test_underpowered_is_a_result(self):
        self.scatter = True
        status = self.invoke("PASS")["stages"]
        self.assertEqual((status["g0b"], status["seeds"]), ("UNDERPOWERED", None))
        self.assertEqual(self.training.call_count, 2)

    def test_fallback_collapse_is_final(self):
        self.collapse = True
        self.assertIn("collapsed", self.invoke()["reason"])
        self.assertEqual(dr.read_json(self.out / "g0b_fallback.json")["verdict"], "STOP")
        after = self.snapshot()
        self.assertIn("terminal", self.invoke()["reason"])
        self.assertEqual(after, self.snapshot())
        self.assertEqual(self.training.call_count, 1)

    def test_b1_nonfinite_cannot_select_b0_or_rerun(self):
        def failure(*args):
            if args[2][0][0].startswith("train-b1f-"):
                raise dr.Stop(self.nonfinite(self.out / "runs" / "train-b1f-s1"))
            return self.train(*args)
        self.training.side_effect = failure
        self.assertIn("train-b1f-s1", self.invoke()["reason"])
        self.assertFalse((self.out / "g0b_fallback.json").exists())
        after = self.snapshot()
        self.assertIn("terminal", self.invoke()["reason"])
        self.assertEqual(after, self.snapshot())
        self.assertEqual(self.training.call_count, 2)

    def test_resume_checkpoint_and_refuse_changed_source(self):
        dr.write_json(self.out / dr.FALLBACK_SOURCE, dr.fallback_evidence(self.cfg))
        run = self.complete("train-b0f-s1", 200)
        settings = dr.run_settings(self.cfg, run.name, "train", self.cfg.models["INIT"], self.cfg.test_files,
                                   256, steps=200, lr=5e-7, kl=0.005, skip_validation=True)
        dr.write_json(run / "run_done.json", {"settings": dr.leveled(settings, "resident")})
        checkpoint = run / "ckpt" / "actor" / "global_step_200"
        checkpoint.mkdir(parents=True)
        with mock.patch.object(dr, "require_reviewed_tree", side_effect=AssertionError("reran training")):
            self.assertEqual(dr.train_checkpoint(self.cfg, run.name, 5e-7, 0.005, 1, 200, 256), (run, checkpoint))
        with (self.run / "train.log").open("a") as log:
            log.write("changed\n")
        self.assertIn("source changed", self.invoke()["reason"])
        self.training.assert_not_called()

    def test_old_entry_without_a_nonfinite_stop_is_unchanged(self):
        self.old.unlink()
        self.cfg.resume_b0_fallback = False
        with mock.patch.object(dr, "stage_g0b", return_value={"verdict": "DONE", "bstar": {},
                                                               "seed_count": {"seeds": 3}}) as stage:
            self.assertEqual(self.invoke("PASS")["experiment"], "dgr_g0b")
            self.assertIsNone(stage.call_args.kwargs["fallback_source"])
