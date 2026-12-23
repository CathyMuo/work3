"""DGR orchestrator: the offline selftest, the protocol hash, retriever and GPU checks, the per-question record checks,
the audit for non-finite updates, the guards around a run (reviewed tree, disk, keep-alive, trainer process), and the
stage logic of G0-R (section 2), the dry run (4.6), G0-B (section 3) and the run-A order (section 8) with the GPU runs
replaced by stand-ins."""

import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from work3 import dgr_panels, dgr_run as dr, dgr_stats
from work3.rspo_bundle import parse

SOURCES7 = dgr_stats.SOURCES7


def published_panel(per_source=1000):
    """A full panel whose EM vector reproduces the published rates exactly."""
    panel, em = {}, []
    for k, source in enumerate(SOURCES7):
        panel[source] = list(range(per_source * k, per_source * (k + 1)))
        ones = round(dgr_stats.PUBLISHED[source] * per_source / 100)
        em += [1] * ones + [0] * (per_source - ones)
    return panel, em


def flip(em, rows):
    em = list(em)
    for row in rows:
        em[row] = 1 - em[row]
    return em


def actor_line(step, prefix="", **changes):
    """One console line of verl with the actor metrics the audit reads."""
    values = {"actor/grad_norm": "0.310", "actor/pg_loss": "0.001", "actor/kl_loss": "0.000",
              "actor/entropy_loss": "0.420", "actor/skipped_micro_batch": "0.000", "timing_s/step": "100.000"}
    values.update({key.replace("__", "/"): value for key, value in changes.items()})
    return f"{prefix}step:{step} - " + " - ".join(f"{k}:{v}" for k, v in values.items() if v is not None) + "\n"


def config(out, **changes):
    values = {"models": {key: f"/models/{key}" for key in dr.MODELS}, "val_batch_fast": 1024, "out": Path(out),
              "n_gpus": 4, "train_files": "/data/train.parquet", "test_files": "/data/test.parquet",
              "retriever_url": "http://127.0.0.1:8000/retrieve", "engineering": {}, "gpu_wait": False,
              "python": "python3", "sr1_root": "/sr1", "profiles": [], "train_level": "resident",
              "lane_failures": 0, "lane_ready_seconds": 5.0, "lane_stall_seconds": 5.0}
    values.update(changes)
    return types.SimpleNamespace(**values)


class Offline(unittest.TestCase):
    def test_selftest(self):
        passed, checks = dr.selftest()
        self.assertTrue(passed, {key: value for key, value in checks.items() if not value})

    def test_protocol_and_code_files(self):
        self.assertEqual(dr.protocol_digest(), dr.PROTOCOL_SHA256)
        for path in dr.CODE_FILES:
            self.assertTrue((dr.REPO / path).is_file(), path)
            if path == "work3/answer_prior_text.py":  # an older module with combining marks in one pattern
                continue
            if path.endswith((".py", ".sh", ".json")):
                (dr.REPO / path).read_bytes().decode("ascii")

    def test_step_log(self):
        text = "noise\nstep:1 - timing_s/step:100.000 - actor/kl_loss:0.001 - bad:x\nstep:2 - timing_s/step:98.5\n"
        steps = dr.parse_step_log(text)
        self.assertEqual(steps[1], {"timing_s/step": 100.0, "actor/kl_loss": 0.001})
        self.assertEqual(steps[2]["timing_s/step"], 98.5)


class Retriever(unittest.TestCase):
    def test_health(self):
        good = {"result": [[{"document": {"contents": f"Title {k}\ntext"}, "score": 0.9} for k in range(3)]]}
        self.assertTrue(dr.retriever_health("u", post=lambda url, payload: good)["ok"])
        short = {"result": [[{"document": {"contents": "t"}}]]}
        self.assertFalse(dr.retriever_health("u", post=lambda url, payload: short)["ok"])

        def refuse(url, payload):
            raise OSError("connection refused")

        self.assertFalse(dr.retriever_health("u", post=refuse)["ok"])

    def test_processes(self):
        args = ["python", "search_r1/search/retrieval_server.py", "--index_path", "/m/wiki-18/e5_Flat.index",
                "--corpus_path", "/m/wiki-18/wiki-18.jsonl", "--topk", "3", "--retriever_name", "e5",
                "--retriever_model", "/m/e5-base-v2", "--faiss_gpu"]
        rows = dr.retriever_processes([{"pid": 1, "args": args, "cwd": "/r"}])
        self.assertTrue(rows[0]["matches"])
        other = [a.replace("e5_Flat.index", "bm25.index") for a in args]
        self.assertFalse(dr.retriever_processes([{"pid": 1, "args": other, "cwd": "/r"}])[0]["matches"])
        self.assertEqual(dr.retriever_processes([{"pid": 2, "args": ["python", "x.py"], "cwd": "/r"}]), [])

    def test_busy_gpus(self):
        table = [{"pid": 1, "args": ["python", "retrieval_server.py"]}, {"pid": 2, "args": ["python", "train.py"]}]
        facts = {"gpus": [{"index": 0, "processes": [{"pid": 1}, {"pid": 2, "name": "python"}]},
                          {"index": 1, "processes": [{"pid": 3}]}]}
        self.assertEqual([row["pid"] for row in dr.busy_gpus(facts, table)], [2, 3])


class Records(unittest.TestCase):
    def write_run(self, run_dir, records, means, metrics):
        val = run_dir / "val"
        val.mkdir(parents=True)
        (val / "val_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="ascii")
        (val / "val_1.summary.json").write_text(json.dumps({"consistent": means == metrics, "mismatch": []}),
                                                encoding="ascii")

    def records(self, em, rows):
        return [{"pos": p, "source": s, "index": i, "em": e, "answer": "a" if e else None, "searches": 1,
                 "response_tokens": 10} for p, ((s, _, i), e) in enumerate(zip(rows, em))]

    def test_summarise_and_order_checks(self):
        rows = [("nq", "q", 0), ("nq", "q", 1), ("popqa", "q", 0), ("popqa", "q", 1)]
        order = dgr_panels.order_digest(rows)
        panel = {"nq": [0, 1], "popqa": [2, 3]}
        with tempfile.TemporaryDirectory() as scratch:
            run_dir = Path(scratch) / "run"
            records = self.records([1, 0, 1, 1], rows)
            self.write_run(run_dir, list(reversed(records)), 1, 1)  # positions restore the order
            out = dr.summarise_validation(run_dir, "x", 4, order, {"S": panel}, ("S",))
            self.assertEqual(out["em"], [1, 0, 1, 1])
            self.assertEqual(out["S"]["rates"], {"nq": 50.0, "popqa": 100.0})
            self.assertEqual(dgr_panels.unpack_bits(out["em_bitmap"], 4), [1, 0, 1, 1])
            self.assertEqual(json.loads((run_dir / "run.json").read_text())["no_answer"], 1)
            with self.assertRaises(dr.Stop):
                dr.summarise_validation(run_dir, "x", 5, order, {"S": panel}, ())
            swapped = dgr_panels.order_digest([rows[1], rows[0]] + rows[2:])
            with self.assertRaises(dr.Stop):
                dr.summarise_validation(run_dir, "x", 4, swapped, {"S": panel}, ())

    def test_inconsistent_metrics_stop(self):
        rows = [("nq", "q", 0), ("nq", "q", 1)]
        with tempfile.TemporaryDirectory() as scratch:
            run_dir = Path(scratch) / "run"
            self.write_run(run_dir, self.records([1, 0], rows), 1, 2)
            with self.assertRaises(dr.Stop):
                dr.summarise_validation(run_dir, "x", 2, dgr_panels.order_digest(rows), {}, ())


class G0R(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.panel, self.em = published_panel()
        self.panels = {"ALL": self.panel, "S": self.panel}
        self.calls = []

    def tearDown(self):
        self.scratch.cleanup()

    def run_g0r(self, tool="sampler", p0=None, stop=None, **state):
        """stage_g0r of protocol v1.2 with its parts replaced: P0 (the official validation as released), the choice of
        the tool (which leaves R0 behind) and the profile search of the official greedy path."""
        out = Path(self.scratch.name)
        chosen = dict({"decided": True, "tool": tool, "r0_run": dr.R0_RUNS[tool]}, **state)

        def official_script(cfg, test, panels, halves):
            self.calls.append("p0")
            em = self.em if p0 is None else p0
            return dict({half: dgr_stats.summary(em, panels[half]) for half in halves}, run=dr.P0_RUN, em=em)

        def stage_tool(cfg, directory, test, panels):
            self.calls.append("tool")
            if stop:
                dr.write_json(directory / dr.TOOL_FILE, {"decided": False, "tool": None})
                raise dr.Stop(stop)
            dr.write_json(directory / dr.TOOL_FILE, chosen)
            dr.write_json(directory / "runs" / chosen["r0_run"] / "run.json", {
                half: dgr_stats.summary(self.greedy, panels[half]) for half in ("ALL", "S")})
            return chosen

        def stage_profile(cfg, directory, test, official):
            self.calls.append(("profile", official["run"]))
            return {"accepted": None, "probes": [], "checks": [], "decided": True}

        def decoding(cfg, directory, run_name, test):
            return {"run": run_name, "same_response_pct": 40.0 if run_name == dr.P0_RUN else 99.0}

        self.greedy = flip(self.em, range(0, 7000, 70))  # greedy decoding answers a hundred questions otherwise
        with mock.patch.object(dr, "official_script", official_script), \
                mock.patch.object(dr, "stage_tool", stage_tool), \
                mock.patch.object(dr, "stage_profile", stage_profile), \
                mock.patch.object(dr, "decoding_facts", decoding), contextlib.redirect_stdout(io.StringIO()):
            return dr.stage_g0r(config(out), out, {}, self.panels)

    def test_sampling_module_as_the_tool(self):
        out = self.run_g0r(path={"phi": 0.01, "consistent": True}, repeat={"phi": 0.0, "ok": True})
        self.assertEqual((out["verdict"], out["val_batch"], out["r0_run"], out["p0_run"]),
                         ("DONE", 256, "eval-init-sampler", "eval-init-b256"))
        self.assertEqual(self.calls, ["p0", "tool"])
        self.assertEqual(out["reproduction"]["verdict"], "posthoc")  # P0 was read under v1: a record, not a verdict
        self.assertEqual(out["reproduction"]["rows"]["A"]["class"], "reproduced")
        self.assertEqual(out["p0"]["ALL"], dgr_stats.summary(self.em, self.panel))  # the comparison reads P0
        self.assertEqual(out["r0"]["S"], dgr_stats.summary(self.greedy, self.panel))  # and never R0
        self.assertNotEqual(out["r0"]["S"]["M7"], out["p0"]["S"]["M7"])
        self.assertNotIn("em", out["p0"])
        self.assertNotIn("profile", out)  # equivalent profiles belong to the official greedy path
        self.assertEqual(out["decoding"], {"p0": {"run": "eval-init-b256", "same_response_pct": 40.0},
                                           "r0": {"run": "eval-init-sampler", "same_response_pct": 99.0}})
        self.assertEqual((out["tool"]["tool"], out["tool"]["path"]["consistent"]), ("sampler", True))
        self.assertIsInstance(out["references"], str)  # the reference checkpoints come last in run A
        self.assertEqual(json.loads((Path(self.scratch.name) / "g0r.json").read_text())["verdict"], "DONE")

    def test_official_greedy_path_as_the_tool(self):
        out = self.run_g0r("verl", sampler_rejected="4.2 does not hold on S-sub")
        self.assertEqual((out["verdict"], out["r0_run"], out["val_batch"]), ("DONE", "eval-init-verl", 256))
        self.assertEqual(self.calls, ["p0", "tool", ("profile", "eval-init-verl")])
        self.assertEqual((out["profile"]["accepted"], out["profile"]["probes"], out["profile"]["checks"]),
                         (None, [], []))
        self.assertEqual(out["tool"]["sampler_rejected"], "4.2 does not hold on S-sub")

    def test_reference_checkpoints(self):
        """Section 2: one evaluation each by the standard tool, reported only; under the official greedy path the 7B
        one never runs under an equivalent profile."""
        def evaluations(cfg, specs, val_batch, test, panels, halves=("S",), fillers=(), equivalent=True, tool=None):
            self.calls.append((specs, val_batch, halves, equivalent, tool))
            return {name: {"run": name, "rows": len(self.em), "em": self.em, "ALL": {"M7": 30.0}, "S": {"M7": 31.0}}
                    for name, _ in specs}

        out = Path(self.scratch.name)
        dr.write_json(out / dr.TOOL_FILE, {"decided": True, "tool": "verl", "r0_run": "eval-init-verl"})
        with mock.patch.object(dr, "evaluations", evaluations):
            refs = dr.stage_refs(config(out), out, {}, self.panels, 256)
        self.assertEqual(self.calls, [
            ([("eval-ref1", "/models/REF1"), ("eval-ref2", "/models/REF2")], 256, ("ALL", "S"), True, None),
            ([("eval-ref3", "/models/REF3")], 256, ("ALL", "S"), False, None)])
        self.assertEqual((refs["verdict"], refs["tool"], sorted(refs["references"])),
                         ("DONE", "verl", ["REF1", "REF2", "REF3"]))
        self.assertNotIn("em", refs["references"]["REF1"])
        self.assertEqual(json.loads((out / "refs.json").read_text())["verdict"], "DONE")

    def test_a_stop_in_the_choice(self):
        with self.assertRaisesRegex(dr.Stop, "not reproducible"):
            self.run_g0r(stop="evaluation is not reproducible (phi > 1.0%)")
        left = json.loads((Path(self.scratch.name) / "g0r.json").read_text())
        self.assertEqual((left["verdict"], left["tool"]["decided"], left["p0_run"]), ("STOP", False, "eval-init-b256"))
        self.assertNotIn("r0", left)

    def test_far_from_published_is_recorded_and_does_not_stop(self):
        """Section 2: P0 was read under v1; its distance from the published rows is a post-hoc record."""
        low = list(self.em)
        for k in range(7):
            ones = [row for row in self.panel[SOURCES7[k]] if low[row]]
            for row in ones[:40]:  # -4.0 points on every set
                low[row] = 0
        out = self.run_g0r(p0=low)
        self.assertEqual((out["verdict"], out["reproduction"]["verdict"]), ("DONE", "posthoc"))
        self.assertEqual(out["reproduction"]["rows"]["A"]["class"], "deviates")
        self.assertAlmostEqual(out["reproduction"]["delta_m7"], -4.0 + (sum(dgr_stats.PUBLISHED.values()) / 7 - 36.5))
        self.assertEqual(json.loads((Path(self.scratch.name) / "g0r.json").read_text())["verdict"], "DONE")

    def test_p0_is_the_finished_run_of_the_first_release(self):
        """The official validation as released: the settings carry no greedy switch, so the evaluation read under v1
        is reused as it is."""
        out, seen = Path(self.scratch.name), []
        cfg = config(out)

        def launch(found_cfg, settings):
            seen.append(settings)
            return Path(settings["run_dir"])

        def summarise(run_dir, name, rows, order, panels, halves):
            return {"run": name}

        with mock.patch.object(dr, "launch", launch), mock.patch.object(dr, "summarise_validation", summarise):
            found = dr.official_script(cfg, {"rows": 7000, "order_sha256": "x"}, self.panels, ("ALL", "S"))
        self.assertEqual(found, {"run": "eval-init-b256"})
        self.assertEqual(seen, [dr.run_settings(cfg, "eval-init-b256", "eval", "/models/INIT", cfg.test_files, 256)])
        self.assertNotIn("greedy", seen[0])


class DryRun(unittest.TestCase):
    def make_run(self, run_dir, equal=True, tau=(100.0,) * 16):
        run_dir.mkdir(parents=True)
        lines = [{"step": s, "groups": 128, "dead_groups": 32 if s % 2 else 24, "odd_size_groups": 0,
                  "logprob_absdiff_mean": 0.0, "questions": 128, "score_mean": 0.4, "dead_fraction": 0.25,
                  "cycle_seconds": None} for s in range(1, 17)]
        (run_dir / "steps.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")
        log = "".join(actor_line(s, timing_s__step=f"{tau[s - 1]:.3f}") for s in range(1, 17))
        (run_dir / "train.log").write_text(log, encoding="ascii")
        (run_dir / "fit_done.json").write_text(json.dumps({"global_steps": 17}), encoding="ascii")
        (run_dir / "weights_vs_init.json").write_text(json.dumps({"equal": equal, "tensors": 434, "dtype": []}),
                                                      encoding="ascii")

    def test_result(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            taus = [200.0] * 5 + [90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0]
            self.make_run(out / "runs" / "dryrun-init", tau=taus)
            with mock.patch.object(dr, "launch", lambda cfg, settings: Path(settings["run_dir"])):
                result = dr.stage_dryrun(config(out), out, 1024)
        self.assertEqual(result["tau"], 115.0)  # median of steps 6..16
        self.assertEqual(result["steps_rule"]["steps"], 150)
        self.assertAlmostEqual(result["pi_dead_train"], (8 * 32 + 8 * 24) / (16 * 128))
        self.assertTrue(result["premise_pi_dead"])
        self.assertEqual(result["questions"], 2048)

    def test_weights_changed_stop(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            self.make_run(out / "runs" / "dryrun-init", equal=False)
            with mock.patch.object(dr, "launch", lambda cfg, settings: Path(settings["run_dir"])):
                with self.assertRaisesRegex(dr.Stop, "changed the weights"):
                    dr.stage_dryrun(config(out), out, 1024)

    def test_failed_comparison_is_done_again(self):
        """A comparison that stopped the command leaves the checkpoint in place; the next call (with corrected
        code) compares again instead of reading the old result. Without the checkpoint the old result stands."""
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            run_dir = out / "runs" / "dryrun-init"
            self.make_run(run_dir, equal=False)
            checkpoint = run_dir / "ckpt" / "actor" / "global_step_16"
            checkpoint.mkdir(parents=True)
            commands = []

            def compare(command, **options):
                commands.append(command)
                Path(command[command.index("--result") + 1]).write_text(
                    json.dumps({"equal": len(commands) > 1, "tensors": 435, "dtype": []}), encoding="ascii")

            with mock.patch.object(dr, "launch", lambda cfg, settings: Path(settings["run_dir"])), \
                    mock.patch.object(dr.subprocess, "run", compare):
                with self.assertRaisesRegex(dr.Stop, "changed the weights"):
                    dr.stage_dryrun(config(out), out, 1024)
                self.assertTrue(checkpoint.is_dir())
                result = dr.stage_dryrun(config(out), out, 1024)
            self.assertEqual(len(commands), 2)
            self.assertEqual(commands[0][commands[0].index("--b") + 1], str(checkpoint))
            self.assertEqual((result["weights_equal_init"], result["weights_compare"]["tensors"]), (True, 435))
            self.assertFalse(checkpoint.exists())
            self.assertTrue((out / "dryrun.json").is_file())

    def test_nonfinite_update_stops_before_any_reading(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            run_dir = out / "runs" / "dryrun-init"
            self.make_run(run_dir)
            with open(run_dir / "train.log", "a", encoding="ascii") as stream:
                stream.write("(WorkerDict pid=9) [dp_actor] non-finite grad_norm (inf), skipping optimizer step\n")
            with mock.patch.object(dr, "launch", lambda cfg, settings: Path(settings["run_dir"])):
                with self.assertRaisesRegex(dr.Stop, "non-finite updates"):
                    dr.stage_dryrun(config(out), out, 1024)
            self.assertFalse((out / "dryrun.json").exists())

    def test_tau_is_read_once(self):
        """A second pass over the same finished run (run A again after G0-C) keeps tau and T; another execution of
        the dry run is read afresh."""
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            cfg = config(out)
            run_dir = out / "runs" / "dryrun-init"
            self.make_run(run_dir)
            settings = dr.run_settings(cfg, "dryrun-init", "dryrun", cfg.models["INIT"], cfg.test_files, 1024, seed=1,
                                       steps=16, lr=0.0, skip_validation=True)
            dr.write_json(run_dir / "run_done.json", {"settings": settings, "finished_utc": "t1"})
            # as the first release wrote it: read from the hook's cycle times, without run_finished_utc
            dr.write_json(out / "dryrun.json", {"tau": 121.0, "tau_source": "hook_cycle_seconds"})
            with mock.patch.object(dr, "launch", lambda c, s: Path(s["run_dir"])):
                kept = dr.stage_dryrun(cfg, out, 1024)
                again = dr.stage_dryrun(cfg, out, 1024)
                dr.write_json(run_dir / "run_done.json", {"settings": settings, "finished_utc": "t2"})
                fresh = dr.stage_dryrun(cfg, out, 1024)
        self.assertEqual((kept["tau"], kept["tau_source"], kept["steps_rule"]["steps"]),
                         (121.0, "hook_cycle_seconds", 150))
        self.assertEqual((again["tau"], again["run_finished_utc"]), (121.0, "t1"))
        self.assertEqual((fresh["tau"], fresh["tau_source"], fresh["steps_rule"]["steps"]),
                         (100.0, "timing_s/step", 200))

    def test_dry_run_settings(self):
        settings = dr.run_settings(config("/o"), "dryrun-init", "dryrun", "/m", "/t", 1024, steps=16,
                                   skip_validation=True)
        self.assertEqual((settings["lr"], settings["steps"], settings["skip_validation"]), (0.0, 16, True))


RAY = "\x1b[36m(dgr_task pid=4121)\x1b[0m "
RAY_IP = "(dgr_task pid=4121, ip=10.0.0.7) "


class Audit(unittest.TestCase):
    """The audit for non-finite updates that the factory trainer's guards skip."""

    def test_step_lines_as_ray_forwards_them(self):
        for prefix in ("", RAY, RAY_IP):
            step, metrics = dr.parse_step_line(actor_line(7, prefix))
            self.assertEqual((step, metrics["actor/grad_norm"], metrics["timing_s/step"]), (7, 0.31, 100.0), prefix)
        self.assertIsNone(dr.parse_step_line("(dgr_task pid=4121) epoch 0, step 7"))
        self.assertIsNone(dr.parse_step_line("text step:7 - a:1.0"))

    def test_clean_logs(self):
        ours = [actor_line(s, RAY) for s in (1, 2, 3)] + [f"{RAY}step:4 - val/test_score/nq:0.400\n"]
        upstream = [actor_line(s, RAY, actor__skipped_micro_batch=None) for s in (1, 2, 3)]
        for log in (ours, upstream):
            scan = dr.scan_updates(log, 3)
            self.assertEqual((scan["nonfinite"], scan["steps_missing"], scan["metric_hits"]), (False, [], []))

    def test_guard_line_of_another_worker(self):
        """Worker 0's metrics are clean; only another worker's print shows the skipped update."""
        line = "\x1b[36m(WorkerDict pid=77)\x1b[0m [dp_actor] non-finite loss (pg nan, kl 0.1), skipping micro-batch"
        scan = dr.scan_updates([actor_line(1, RAY), line + " backward\n", actor_line(2, RAY)], 2)
        self.assertTrue(scan["nonfinite"])
        self.assertEqual((scan["guard_lines"]["[dp_actor] non-finite"], scan["metric_hit_count"]), (1, 0))
        self.assertTrue(scan["guard_samples"][0].startswith("(WorkerDict pid=77) [dp_actor]"))

    def test_lines_merged_by_ray(self):
        merged = ("(WorkerDict pid=78) [dp_actor] non-finite grad_norm (nan), skipping optimizer step and zeroing "
                  "grads\x1b[32m [repeated 3x across cluster]\x1b[0m\n")
        self.assertTrue(dr.scan_updates([actor_line(1), merged], 1)["nonfinite"])

    def test_dead_policy_guard(self):
        line = RAY + "'[dead-policy-guard] step 12: non-finite actor metrics (1/5)'\n"
        self.assertEqual(dr.scan_updates([line], 0)["guard_lines"]["[dead-policy-guard]"], 1)

    def test_metrics(self):
        for change, metric in (({"actor__grad_norm": "nan"}, "actor/grad_norm"),
                               ({"actor__pg_loss": "-inf"}, "actor/pg_loss"),
                               ({"actor__kl_loss": "inf"}, "actor/kl_loss"),
                               ({"actor__entropy_loss": "nan"}, "actor/entropy_loss"),
                               ({"actor__skipped_micro_batch": "0.006"}, "actor/skipped_micro_batch")):
            scan = dr.scan_updates([actor_line(1, RAY), actor_line(2, RAY, **change)], 2)
            self.assertTrue(scan["nonfinite"], metric)
            self.assertEqual([(hit["step"], hit["metric"]) for hit in scan["metric_hits"]], [(2, metric)])

    def audit(self, log, global_steps, steps):
        with tempfile.TemporaryDirectory() as scratch:
            run = Path(scratch) / "train-b0-s1"
            run.mkdir()
            (run / "train.log").write_text("".join(log), encoding="utf-8")
            if global_steps is not None:
                (run / "fit_done.json").write_text(json.dumps({"global_steps": global_steps}), encoding="ascii")
            try:
                dr.audit_updates(run, steps)
                reason = None
            except dr.Stop as error:
                reason = str(error)
            path = run / "log_scan.json"
            return reason, json.loads(path.read_text(encoding="ascii")) if path.is_file() else None

    def test_audit_outcomes(self):
        log = [actor_line(s, RAY) for s in (1, 2, 3)]
        reason, scan = self.audit(log, 4, 3)
        self.assertIsNone(reason)
        self.assertEqual((scan["global_steps"], scan["global_steps_expected"]), (4, 4))
        reason, scan = self.audit(log[:2] + [actor_line(3, RAY, actor__grad_norm="nan")], 4, 3)
        self.assertIn("No reading is taken", reason)
        self.assertEqual(scan["metric_hits"], [{"step": 3, "metric": "actor/grad_norm", "value": "nan"}])
        self.assertIn("ended at global step 3", self.audit(log, 3, 3)[0])
        self.assertIn("cannot be ruled out", self.audit(log[:2], 4, 3)[0])
        self.assertIn("ended at global step None", self.audit(log, None, 3)[0])

    def test_training_run_is_not_read_after_a_hit(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)

            def launch(cfg, settings):
                run = Path(settings["run_dir"])
                run.mkdir(parents=True)
                (run / "train.log").write_text(actor_line(1) + actor_line(2, actor__skipped_micro_batch="0.100"))
                (run / "fit_done.json").write_text('{"global_steps": 3}')
                return run

            def forbidden(*args):
                raise AssertionError("the validation of a run with non-finite updates was read")

            with mock.patch.object(dr, "launch", launch), mock.patch.object(dr, "summarise_validation", forbidden):
                with self.assertRaisesRegex(dr.Stop, "train-b0-s1: non-finite updates"):
                    dr.train_runs(config(out), out, [("train-b0-s1", 1e-6, 0.001, 1)], 2, 1024, {}, {})
            self.assertTrue((out / "runs" / "train-b0-s1" / "log_scan.json").is_file())

    def test_run_b_audits_the_finished_dry_run_first(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            fingerprint, _ = dr.code_fingerprint(dr.REPO, dr.CODE_FILES)
            (out / "selftest.json").write_text(json.dumps({"verdict": "PASS", "fingerprint": fingerprint}))
            (out / "g0r.json").write_text('{"verdict": "STOP"}')  # a G0-R that stopped is not a finished one
            (out / "dryrun.json").write_text("{}")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(dr.run_g0b(config(out)), 1)
            self.assertIn("not a finished G0-R", json.loads((out / "dgr_g0b.json").read_text())["reason"])
            (out / "g0r.json").write_text('{"verdict": "DONE"}')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(dr.run_g0b(config(out)), 1)
            self.assertIn("no evaluation tool is chosen yet", json.loads((out / "dgr_g0b.json").read_text())["reason"])
            dr.write_json(out / dr.TOOL_FILE, {"decided": True, "tool": "sampler", "r0_run": "eval-init-sampler"})
            run = out / "runs" / "dryrun-init"
            run.mkdir(parents=True)
            (run / "fit_done.json").write_text('{"global_steps": 17}')
            (run / "train.log").write_text("".join(actor_line(s, RAY) for s in range(1, 17)) +
                                           "(WorkerDict pid=5) [dp_actor] non-finite grad_norm (nan), skipping\n")
            called = []
            with mock.patch.object(dr, "check_environment", lambda *a: called.append("env")), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = dr.run_g0b(config(out))
            summary = json.loads((out / "dgr_g0b.json").read_text())
            header, sections = parse("".join(path.read_text(encoding="ascii") for path in
                                             (out / "bundle_dgr_g0b").glob("*.txt")))
        self.assertEqual((code, called, summary["verdict"], header["verdict"]), (1, [], "STOP", "STOP"))
        self.assertIn("dryrun-init: non-finite updates", summary["reason"])
        self.assertIn("runs_dryrun-init_log_scan.json", [section["path"] for section in sections])


class Launch(unittest.TestCase):
    """The guards around one run, with the trainer subprocess replaced by a stand-in that writes its files."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name) / "sr1"
        (self.root / "verl").mkdir(parents=True)
        self.config = config(Path(self.scratch.name) / "out", sr1_root=str(self.root))
        self.verl_file = str(self.root / "verl" / "__init__.py")
        self.runs, self.table, self.free, self.log, self.returncode = [], [], 10 ** 13, "", 0

    def tearDown(self):
        self.scratch.cleanup()

    def settings(self, mode="dryrun", name="dryrun-init"):
        return dr.run_settings(self.config, name, mode, "/m", "/t", 1024, steps=16)

    def launch(self, settings, tree=True):
        def run(command, cwd, env, **options):
            run_dir = Path(settings["run_dir"])
            self.runs.append(env)
            options["stdout"].write(self.log)
            if self.returncode:
                return types.SimpleNamespace(returncode=self.returncode)
            (run_dir / "fit_done.json").write_text('{"global_steps": 17}')
            if self.verl_file:
                event = {"event": "process", "verl_file": self.verl_file}
                (run_dir / "events.jsonl").write_text(json.dumps(event) + "\n")
            return types.SimpleNamespace(returncode=0)

        sampler = dr.ResourceSampler
        with contextlib.ExitStack() as stack:
            for patch in (mock.patch.object(dr.subprocess, "run", run),
                          mock.patch.object(dr, "ResourceSampler", lambda: sampler(table=lambda: self.table)),
                          mock.patch.object(dr, "compare_blobs", lambda root: {
                              "reviewed": tree, "unreviewed": [] if tree else ["verl/x.py"], "missing": []}),
                          mock.patch.object(dr.shutil, "disk_usage", lambda path: types.SimpleNamespace(
                              free=self.free, total=10 ** 13))):
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            return dr.launch(self.config, settings)

    def test_finished_run_is_reused(self):
        run_dir = self.launch(self.settings())
        done = json.loads((run_dir / "run_done.json").read_text())
        self.assertEqual(done["keepalive"]["hits"], 0)
        self.assertGreaterEqual(done["keepalive"]["checks"], 1)
        self.launch(self.settings(), tree=False)  # reused: nothing starts, so nothing is checked
        self.assertEqual(len(self.runs), 1)

    def test_run_finished_by_the_first_release_is_reused(self):
        settings = self.settings()
        run_dir = Path(settings["run_dir"])
        run_dir.mkdir(parents=True)
        dr.write_json(run_dir / "run_done.json", {"settings": settings, "seconds": 1.0})
        (run_dir / "events.jsonl").write_text('{"event": "seed"}\n')
        self.launch(settings)
        self.assertEqual(self.runs, [])

    def test_keepalive_invalidates_the_dry_run_only(self):
        self.table = [{"pid": 31, "args": ["/e/bin/python3", "-m", "verl.trainer.main_ppo", "max_turns=2"]}]
        with self.assertRaisesRegex(dr.Stop, "keep-alive training ran"):
            self.launch(self.settings())
        run_dir = Path(self.settings()["run_dir"])
        self.assertFalse((run_dir / "run_done.json").exists())
        self.assertEqual(json.loads((run_dir / "keepalive.json").read_text())["pids"], [31])
        trained = self.launch(self.settings("train", "train-b0-s1"))
        self.assertGreaterEqual(json.loads((trained / "run_done.json").read_text())["keepalive"]["hits"], 1)
        self.table = []
        self.launch(self.settings())  # the same command again reruns it
        self.assertTrue((run_dir / "run_done.json").exists())

    def test_trainer_process_outside_the_chosen_directory(self):
        self.verl_file = str(Path(self.scratch.name) / "sr1-other" / "verl" / "__init__.py")
        with self.assertRaisesRegex(dr.Stop, "expected under"):
            self.launch(self.settings())
        self.verl_file = None
        with self.assertRaisesRegex(dr.Stop, "unrecorded"):
            self.launch(self.settings())

    def test_unreviewed_tree_and_full_disk_start_nothing(self):
        with self.assertRaisesRegex(dr.Stop, "verl/x.py"):
            self.launch(self.settings(), tree=False)
        self.free = dr.DISK_MIN_BYTES - 1
        for mode, name in (("dryrun", "dryrun-init"), ("train", "train-b0-s1")):
            with self.assertRaisesRegex(dr.Stop, "40 GB needed"):
                self.launch(self.settings(mode, name))
        self.assertEqual(self.runs, [])
        self.launch(self.settings("eval", "eval-init-fast"))  # evaluations write no checkpoint
        self.assertEqual(len(self.runs), 1)

    def test_broken_off_attempt(self):
        """A crash or kill is resumed by running again, unless the attempt had a non-finite update."""
        settings = self.settings("train", "train-b0-s1")
        self.returncode, self.log = 1, "Traceback: out of memory\n"
        with self.assertRaisesRegex(dr.Stop, "failed .exit 1.*out of memory"):
            self.launch(settings)
        self.log = "(WorkerDict pid=6) [dp_actor] non-finite loss (pg nan, kl 0.0), skipping micro-batch backward\n"
        with self.assertRaisesRegex(dr.Stop, "non-finite updates"):
            self.launch(settings)
        self.returncode, self.log = 0, ""
        with self.assertRaisesRegex(dr.Stop, "do not rerun"):
            self.launch(settings)
        self.assertEqual(len(self.runs), 2)
        names = sorted(path.name for path in (self.config.out / "runs").iterdir())
        self.assertEqual(len(names), 2)  # the attempt that ran out of memory was set aside, the other one stays
        self.assertEqual(names[0], "train-b0-s1")
        self.assertTrue((self.config.out / "runs" / "train-b0-s1" / "log_scan.json").is_file())

    def test_child_environment(self):
        with mock.patch.dict(os.environ, {"INIT_GLOBAL_STEP": "250"}):
            self.launch(self.settings())
        self.assertNotIn("INIT_GLOBAL_STEP", self.runs[0])
        self.assertEqual(self.runs[0]["DGR_SR1_ROOT"], str(self.root))

    def test_run_settings_unchanged(self):
        """Runs finished by the first release are reused only while the settings keep exactly these keys."""
        self.assertEqual(sorted(self.settings()), sorted([
            "run", "mode", "run_dir", "model", "train_files", "val_files", "val_batch_size", "seed", "steps", "lr",
            "kl_coef", "n_agent", "n_gpus", "retriever_url", "method", "skip_validation", "val_keep_last",
            "engineering"]))
        cfg = config(self.root)  # v1.2: an evaluation by the official greedy path differs by one key
        plain, greedy = (dr.run_settings(cfg, "x", "eval", "/m", "/v", 256, greedy=flag) for flag in (False, True))
        self.assertEqual(greedy, dict(plain, greedy=True))
        self.assertNotIn("greedy", plain)


class Environment(unittest.TestCase):
    """The technical stops of check_environment, with the probe and the machine replaced by stand-ins."""

    def check(self, **changes):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "sr1"
            root.mkdir()
            probe = {"verdict": "PASS", "checks": {"a": True}, "verl_file": str(root / "verl" / "__init__.py"),
                     "sr1_root": str(root), "python": "3.9", "blobs": {"differ": [], "missing": [], "unreviewed": []}}
            probe.update(changes)

            def run(command, **options):
                Path(command[command.index("--out") + 1]).write_text(json.dumps(probe))
                return types.SimpleNamespace(returncode=0, stderr="")

            server = {"matches": True}
            cfg = config(Path(scratch) / "out", sr1_root=str(root), models={key: scratch for key in dr.MODELS})
            digests = iter([value for _, value in dr.MODELS.values()])
            patches = [mock.patch.object(dr.subprocess, "run", run),
                       mock.patch.object(dr, "summarize_model", lambda path: {
                           "digest16": next(digests), "dtype": "F32", "params": 1}),
                       mock.patch.object(dr, "retriever_processes", lambda: [server]),
                       mock.patch.object(dr, "retriever_health", lambda url: {"ok": True}),
                       mock.patch.object(dr, "gpu_facts", lambda: {"ok": True, "gpus": []})]
            with contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                return dr.check_environment(cfg, cfg.out, "test")

    def test_pass_records_disk(self):
        facts = self.check()
        self.assertEqual(sorted(facts["disk"]), ["out", "tmp"])
        self.assertGreater(facts["disk"]["out"]["free_gb"], 0)

    def test_stops(self):
        with self.assertRaisesRegex(dr.Stop, "interface probe failed: .'b'"):
            self.check(verdict="FAIL", checks={"a": True, "b": False})
        with self.assertRaisesRegex(dr.Stop, "verl is imported from /elsewhere"):
            self.check(sr1_root="/elsewhere")
        with self.assertRaisesRegex(dr.Stop, "without reviewed content.*core_algos"):
            self.check(verdict="FAIL", blobs={"differ": ["verl/trainer/ppo/core_algos.py"], "missing": [],
                                              "unreviewed": ["verl/trainer/ppo/core_algos.py"]})


class G0B(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.out = Path(self.scratch.name)
        self.panel = {source: list(range(100 * k, 100 * k + 100)) for k, source in enumerate(dgr_stats.SOURCES6)}
        base = ([1] * 40 + [0] * 60) * 6
        (self.out / "dryrun.json").write_text(json.dumps({"steps_rule": {"steps": 100}}), encoding="ascii")
        (self.out / "g0r.json").write_text(json.dumps({"val_batch": 256, "r0_run": "eval-init-sampler"}),
                                           encoding="ascii")
        r0 = self.out / "runs" / "eval-init-sampler"
        r0.mkdir(parents=True)
        (r0 / "run.json").write_text(json.dumps({"S": {"M6": 40.0}, "rows": 600,
                                                 "em_bitmap": dgr_panels.pack_bits(base)}), encoding="ascii")
        self.base = base
        self.calls = []

    def tearDown(self):
        self.scratch.cleanup()

    def run_g0b(self, m6, collapse=()):
        def one(name, lr, kl, seed, steps, val_batch):
            self.calls.append((name, lr, kl, seed, steps, val_batch))
            gain = m6(name)
            em = list(self.base)
            for k in range(6):
                for row in range(40, 40 + int(round(gain)) if gain > 0 else 40):
                    em[100 * k + row] = 1
            train_em = [0.4] * 50 + ([0.1] * 50 if name in collapse else [0.45] * 50)
            return {"run": name, "em": em, "S": {"M6": 40.0 + gain}, "train_em": train_em,
                    "pairing": [f"seed{seed}"] * 20}

        def train_runs(cfg, out, specs, steps, val_batch, test, panels):
            self.batches.append([name for name, *_ in specs])
            return {spec[0]: one(*spec, steps, val_batch) for spec in specs}

        self.batches = []
        with mock.patch.object(dr, "train_runs", train_runs):
            return dr.stage_g0b(config(self.out), self.out, {}, {"S": self.panel})

    def test_b0_kept(self):
        out = self.run_g0b(lambda name: {"s1": 1.0, "s2": 2.0, "s3": 3.0}[name[-2:]])
        self.assertEqual(out["bstar"]["arm"], "B0")
        self.assertEqual([c[0] for c in self.calls], ["train-b0-s1", "train-b0-s2", "train-b0-s3", "train-b1-s1",
                                                      "train-b1-s2"])
        self.assertEqual([len(batch) for batch in self.batches], [3, 2])  # the runs of an arm are evaluated together
        self.assertEqual(self.calls[3][1:3], (2e-6, 0.001))
        self.assertEqual(self.calls[0][4:], (100, 256))
        self.assertIn(out["verdict"], ("DONE", "UNDERPOWERED"))
        self.assertTrue(out["pairing"]["B0-B1-s1"] and out["pairing"]["B0-s1-vs-s2-differ"])

    def test_b1_chosen_gets_seed_three(self):
        out = self.run_g0b(lambda name: 3.0 if "-b1" in name else 2.0)
        self.assertEqual(out["bstar"]["arm"], "B1")
        self.assertEqual(self.calls[-1][0], "train-b1-s3")
        self.assertEqual(out["bstar"]["runs"], ["B1-s1", "B1-s2", "B1-s3"])

    def test_fallback_after_b0_collapse(self):
        """3.4: one collapse of B0 sends the whole configuration down, so B1 is not trained under it any more."""
        out = self.run_g0b(lambda name: 2.0, collapse={"train-b0-s2"})
        self.assertEqual(out["bstar"]["config"], "fallback")
        names = [c[0] for c in self.calls]
        self.assertEqual(names[3:], ["train-b0f-s1", "train-b0f-s2", "train-b0f-s3", "train-b1f-s1", "train-b1f-s2"])
        self.assertEqual(self.calls[3][1:3], (5e-7, 0.005))
        self.assertEqual(self.calls[6][1:3], (1e-6, 0.005))
        self.assertEqual([entry["skipped"] for entry in out["configs"]], [["B1-s1", "B1-s2"], []])

    def test_collapse_of_b1_changes_nothing(self):
        """3.4 reads B0 only: a collapsed B1 run is recorded, the configuration stays."""
        out = self.run_g0b(lambda name: 2.0, collapse={"train-b1-s1"})
        self.assertEqual((out["bstar"]["config"], len(out["configs"])), ("normal", 1))
        self.assertTrue(out["configs"][0]["collapse"]["B1-s1"]["collapsed"])

    def test_collapse_twice_stops(self):
        with self.assertRaises(dr.Stop):
            self.run_g0b(lambda name: 2.0, collapse={"train-b0-s1", "train-b0f-s1"})
        self.assertEqual(json.loads((self.out / "g0b.json").read_text())["verdict"], "STOP")


class Order(unittest.TestCase):
    """Run A keeps the order of section 8: G0-R, dry run, G0-C, F3; F3 runs whatever the premises say, and not after
    a technical stop of G0-C."""

    CENSUS = {"route": "sampler", "path": {"phi": 0.01}, "premises": {"F1": False, "F2": False},
              "bounds": {"U_QTA": 0.5, "U_DGA": 0.4}, "teacher": {"auc": 0.7, "read_dead_negative": 0.6}}

    def run_a(self, out, census, skip=(), sample=True):
        fingerprint, _ = dr.code_fingerprint(dr.REPO, dr.CODE_FILES)
        (out / "selftest.json").write_text(json.dumps({"verdict": "PASS", "fingerprint": fingerprint,
                                                       "census": sample}))
        r0 = out / "runs" / "eval-init-sampler"
        r0.mkdir(parents=True)
        (r0 / "run.json").write_text(json.dumps({"rows": 8, "em_bitmap": dgr_panels.pack_bits([1] * 8)}))
        calls = []
        g0r = {"reproduction": {"verdict": "posthoc", "rows": {"A": {"class": "reproduced", "delta_m7": 0.8175}}},
               "val_batch": 256, "r0_run": "eval-init-sampler", "r0": {"ALL": {"M7": 36.0}, "S": {"M6": 36.5}},
               "tool": {"decided": True, "tool": "sampler", "r0_run": "eval-init-sampler",
                        "path": {"phi": 0.012, "em_difference": -0.1, "consistent": True, "flips": 25},
                        "repeat": {"phi": 0.0, "ok": True}},
               "decoding": {"p0": {"same_response_pct": 40.0}, "r0": {"error": "no pyarrow"}}}
        dry = {"tau": 100.0, "level": "resident", "steps_rule": {"steps": 200}, "pi_dead_train": 0.3, "premise_pi_dead": True}

        def stage_g0c(cfg, directory, test, found_g0r, found_dry):
            self.assertEqual((found_g0r, found_dry), (g0r, dry))
            calls.append("g0c")
            return census()

        patches = [mock.patch.object(dr, "check_environment", lambda *a: calls.append("env")),
                   mock.patch.object(dr, "build_panels", lambda *a: ({}, {}, {})),
                   mock.patch.object(dr, "stage_g0r", lambda *a: calls.append("g0r") or g0r),
                   mock.patch.object(dr, "stage_dryrun", lambda *a: calls.append("dryrun") or dry),
                   mock.patch.object(dr, "stage_g0c", stage_g0c),
                   mock.patch.object(dr, "stage_f3", lambda *a: calls.append("f3") or {
                       "verdict": "no_pass", "decision": {"alpha_star": 1.15}}),
                   mock.patch.object(dr, "stage_refs", lambda *a: calls.append("refs") or {
                       "references": {key: {"ALL": {"M7": 30.123456}} for key in ("REF1", "REF2", "REF3")}})]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = dr.run_g0a(config(out, skip=skip))
        return code, calls, json.loads((out / "dgr_g0a.json").read_text())

    def test_order(self):
        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), lambda: self.CENSUS)
        self.assertEqual((code, calls), (0, ["env", "g0r", "dryrun", "g0c", "f3", "refs"]))
        self.assertEqual(summary["stages"]["g0c"]["premises"], {"F1": False, "F2": False})
        self.assertEqual(summary["stages"]["f3"]["verdict"], "no_pass")
        self.assertEqual(summary["stages"]["refs"], {"REF1": 30.1235, "REF2": 30.1235, "REF3": 30.1235})
        g0r = summary["stages"]["g0r"]
        self.assertEqual(g0r["published"], {"A": {"class": "reproduced", "delta_m7": 0.8175}})
        self.assertEqual((g0r["tool"], g0r["r0_run"], g0r["r0_m6_S"], g0r["repeat_phi"], g0r["sampler_rejected"]),
                         ("sampler", "eval-init-sampler", 36.5, 0.0, None))
        self.assertEqual(g0r["path"], {"phi": 0.012, "em_difference": -0.1, "consistent": True})
        self.assertEqual((g0r["p0_reproduction"], g0r["repeated_questions_same_response_pct"]),
                         ("posthoc", {"p0": 40.0, "r0": None}))

    def test_f3_waits_for_g0c(self):
        def stop():
            raise dr.Stop("a worker failed")

        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), stop)
        self.assertEqual((code, calls), (1, ["env", "g0r", "dryrun", "g0c"]))
        self.assertEqual((summary["verdict"], summary["reason"]), ("STOP", "a worker failed"))
        self.assertNotIn("f3", summary["stages"])

    def test_selftest_required(self):
        with tempfile.TemporaryDirectory() as scratch:
            with contextlib.redirect_stdout(io.StringIO()):
                code = dr.run_g0a(config(Path(scratch)))
            summary = json.loads((Path(scratch) / "dgr_g0a.json").read_text())
        self.assertEqual((code, summary["verdict"]), (1, "STOP"))

    def test_f3_left_to_a_later_call(self):
        """Run B between G0-C and F3: the first call ends after G0-C, the later one runs every stage (the finished
        ones are reused by the stages themselves). The order G0-C before F3 of section 8 cannot be turned round."""
        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), lambda: self.CENSUS, skip=("f3",))
        self.assertEqual((code, calls, summary["verdict"]), (0, ["env", "g0r", "dryrun", "g0c"], "PASS"))
        self.assertEqual(summary["stages"]["f3"], "left to a later call (--skip f3)")
        self.assertEqual(summary["stages"]["refs"], "left to a later call (--skip f3)")

    def test_references_left_to_a_later_call(self):
        """F3 is returned before the three reference evaluations (reported only) take the GPUs."""
        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), lambda: self.CENSUS, skip=("refs",))
        self.assertEqual((code, calls, summary["verdict"]), (0, ["env", "g0r", "dryrun", "g0c", "f3"], "PASS"))
        self.assertEqual(summary["stages"]["f3"]["verdict"], "no_pass")
        self.assertEqual(summary["stages"]["refs"], "left to a later call (--skip refs)")
        self.assertEqual(summary["stages"]["g0c"]["U_QTA"], 0.5)

    def test_g0c_needs_its_sample_of_the_selftest(self):
        """A selftest whose census sample stopped lets G0-R and the dry run go on (and run B, see SelftestLevels);
        G0-C does not start, and F3 waits for it."""
        for skip in ((), ("f3",)):
            with tempfile.TemporaryDirectory() as scratch:
                code, calls, summary = self.run_a(Path(scratch), lambda: self.CENSUS, skip=skip, sample=False)
            self.assertEqual((code, calls, summary["verdict"]), (1, ["env", "g0r", "dryrun"], "STOP"))
            self.assertIn("G0-C: its sample in the selftest", summary["reason"])
            self.assertEqual(set(summary["stages"]), {"g0r", "dryrun"})

    def test_skip_argument(self):
        with tempfile.TemporaryDirectory() as scratch:
            seen = []
            with mock.patch.object(dr, "run_g0a", lambda cfg: seen.append(cfg.skip) or 0), \
                    mock.patch.object(dr, "run_g0b", lambda cfg: seen.append(cfg.skip) or 0):
                for extra in ([], ["--skip", "f3"], ["--skip", "refs"]):
                    self.assertEqual(dr.main(["g0a", "--out", scratch, "--sr1-root", scratch] + extra), 0)
                self.assertEqual(dr.main(["g0b", "--out", scratch, "--sr1-root", scratch]), 0)
                for refused in ("g0c", "g0r"):  # only F3 can be left out: nothing in run A follows it
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                        dr.main(["g0a", "--out", scratch, "--sr1-root", scratch, "--skip", refused])
        self.assertEqual(seen, [(), ("f3",), ("refs",), ()])


class SelftestLevels(unittest.TestCase):
    """The selftest records its core (everything G0-R, the dry run, F3 and run B use) before the census sample: a
    stop of the sample ends the command with STOP and leaves the rest free to run."""

    def run_selftest(self, out, sample):
        env = {"probe": {"verdict": "PASS", "blobs_differ": [], "blobs_unreviewed": []}, "disk": {},
               "retriever": {"health": {"first_title": "T"}}}
        order = []
        patches = [mock.patch.object(dr, "selftest", lambda: (True, {})),
                   mock.patch.object(dr, "check_environment", lambda *a: env),
                   mock.patch.object(dr, "build_panels", lambda *a: ({"rows": 9, "duplicates": 0}, {}, {"rows": 4})),
                   mock.patch.object(dr, "stage_template", lambda *a: order.append("template") or {
                       "verdict": "PASS", "test": {"rows": 9}, "train": {"rows": 30}, "chat": {"samples": 8}}),
                   mock.patch.object(dr, "stage_smoke", lambda *a: order.append("smoke") or {"verdict": "PASS"}),
                   mock.patch.object(dr, "stage_f3_selfcheck",
                                     lambda *a: order.append("f3") or {"pass": True, "tensors": 435}),
                   mock.patch.object(dr, "stage_census_smoke", lambda *a: order.append("census") or sample())]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = dr.run_g0a_selftest(config(out))
        return code, order, json.loads((out / "dgr_g0a_selftest.json").read_text())

    def test_sample_stops(self):
        def stop():
            raise dr.Stop("G0-C smoke: the scoring step is not usable")

        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            code, order, summary = self.run_selftest(out, stop)
            record = json.loads((out / "selftest.json").read_text())
            self.assertEqual((code, order, summary["verdict"]), (1, ["template", "smoke", "f3", "census"], "STOP"))
            self.assertEqual(summary["stages"]["template"]["verdict"], "PASS")
            self.assertEqual((summary["stages"]["core"], "g0c_smoke" in summary["stages"]), ("PASS", False))
            self.assertEqual((record["verdict"], record["census"]), ("PASS", False))
            dr.require_selftest(out)  # run B and the stages of run A other than G0-C may start
            with self.assertRaisesRegex(dr.Stop, "G0-C: its sample"):
                dr.require_selftest(out, census=True)

    def test_all_pass(self):
        sample = {"questions": 256, "flips": 3, "same_answer": 250, "same_length": 240,
                  "position_check": {"ok": True}, "teacher_rows": 70,
                  "evaluation": {"rows": 256, "identical": False, "different": 4, "em_different": 3, "seconds": 41.5,
                                 "examples": []}}
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            code, order, summary = self.run_selftest(out, lambda: sample)
            record = json.loads((out / "selftest.json").read_text())
            self.assertEqual((code, summary["verdict"], record["census"]), (0, "PASS", True))
            self.assertEqual(record["stages"]["g0c_smoke"]["questions"], 256)
            self.assertEqual(record["stages"]["g0c_smoke"]["evaluation"],
                             {"identical": False, "different": 4, "em_different": 3, "seconds": 41.5})
            dr.require_selftest(out, census=True)
            dr.write_json(out / "selftest.json", dict(record, fingerprint="other code"))
            with self.assertRaisesRegex(dr.Stop, "the code changed"):
                dr.require_selftest(out)


class Bundle(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            (out / "g0r.json").write_text('{"verdict": "DONE"}\n', encoding="ascii")
            run = out / "runs" / "eval-init-fast"
            run.mkdir(parents=True)
            (run / "run.json").write_text('{"rows": 1}\n', encoding="ascii")
            (run / "train.log").write_text("line one\nOPENAI_API_KEY=sk-" + "A" * 30 + "\nend\n", encoding="utf-8")
            files, within = dr.bundle(out, "dgr_g0a", "PASS", None, ["g0r.json", "missing.json"], ["eval-init-fast"])
            header, sections = parse(Path(files[0]).read_text(encoding="ascii"))
        self.assertTrue(within)
        self.assertEqual(header["experiment"], "dgr_g0a")
        self.assertEqual(header["protocol_sha256"], dr.PROTOCOL_SHA256)
        names = [section["path"] for section in sections]
        self.assertEqual(names, ["g0r.json", "eval-init-fast_run.json", "eval-init-fast_train_log_tail.txt"])
        self.assertTrue(all(section["ok"] for section in sections))
        self.assertNotIn("A" * 30, sections[2]["content"].decode("ascii"))

    def test_longer_tail_for_an_unfinished_run(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            sizes = {}
            for name in ("train-b0-s1", "train-b0-s2"):
                run = out / "runs" / name
                run.mkdir(parents=True)
                (run / "train.log").write_text("".join(f"line {k:06d}\n" for k in range(5000)), encoding="ascii")
                (run / "log_scan.json").write_text("{}\n", encoding="ascii")
            (out / "runs" / "train-b0-s1" / "run_done.json").write_text("{}\n", encoding="ascii")
            files, _ = dr.bundle(out, "dgr_g0b", "STOP", "x", [], ["train-b0-s1", "train-b0-s2"])
            _, sections = parse(Path(files[0]).read_text(encoding="ascii"))
            sizes = {section["path"]: section["bytes"] for section in sections}
        self.assertEqual((sizes["train-b0-s1_train_log_tail.txt"], sizes["train-b0-s2_train_log_tail.txt"]),
                         (dr.LOG_TAIL, dr.LOG_TAIL_UNFINISHED))
        self.assertIn("train-b0-s2_log_scan.json", sizes)

    def test_tail_withholds_whole_test_set_metrics(self):
        """verl prints means over the whole test set after training; TEST-C must stay sealed (section 8)."""
        block = [f"{RAY}(\"Final validation metrics: {{'val/test_score/nq': 0.3971, \"",
                 f"{RAY} \"'val/test_score/musique': 0.1241, 'val/test_score/bamboogle': \"", f"{RAY} '0.2326}}')",
                 f"{RAY}step:151 - val/test_score/nq:0.397 - val/test_score/musique:0.124", "after the block"]
        with tempfile.TemporaryDirectory() as scratch:
            log = Path(scratch) / "train.log"
            log.write_text("before\n" + "\n".join(block) + "\n", encoding="utf-8")
            text = dr.ascii_tail(log)
            self.assertEqual(text, f"before\n{dr.WITHHELD}\nafter the block\n")
            log.write_text("x" * 50 + "\n" + "\n".join(block) + "\n", encoding="utf-8")
            for limit in range(20, 400, 7):  # wherever the window starts, no number of the block gets out
                self.assertNotRegex(dr.ascii_tail(log, limit), r"0\.\d{3}")

    def test_tail_stays_within_a_bundle_line(self):
        with tempfile.TemporaryDirectory() as scratch:
            log = Path(scratch) / "train.log"
            log.write_bytes(b"\xff" * 60000)
            self.assertLessEqual(len(dr.ascii_tail(log, dr.LOG_TAIL_UNFINISHED)), 3 * dr.LOG_TAIL_UNFINISHED)


if __name__ == "__main__":
    unittest.main()
