"""mixread_v2: the orchestrator (mix_run) on the fake environment of mix_selftest: slots, full-load readings, V2,
run names, reuse, resume and one chain end to end."""

import argparse
import io
import json
import shutil
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

from work3 import mix_core, mix_run, mix_selftest as st
from work3.mv_core import REPO, Refused, read_json, write_chunk, write_json


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="mix-run-"))
        self.previous, mix_run.LOG = mix_run.LOG, io.StringIO()

    def tearDown(self):
        mix_run.LOG = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def context(self, name="mixread-run1"):
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        return mix_run.Context(name, directory, dict(st.ARGS), st.SIZES, "f" * 64, None, {})


class Files(Base):
    def test_code_files_exist_and_cover_reach(self):
        for path in mix_run.CODE_FILES:
            self.assertTrue((Path(REPO) / path).is_file(), path)
        for path in mix_run.MIX_FILES:
            self.assertIn(path, mix_run.CODE_FILES)
        from work3 import reach_diag

        self.assertTrue(set(reach_diag.CODE_FILES) <= set(mix_run.CODE_FILES))

    def test_write_lines_streams_and_replaces(self):
        path = self.root / "a" / "rows.jsonl"
        mix_run.write_lines(path, ({"i": i, "text": " x"} for i in range(3)))
        self.assertEqual(mix_run.load_lines(path), [{"i": i, "text": " x"} for i in range(3)])
        self.assertFalse(path.with_name("rows.jsonl.tmp").exists())

    def test_store_is_int32_little_endian(self):
        writer = mix_run.StoreWriter()
        writer.add("a", [1, 2, 70000], "abc", [5])
        writer.add("b", [3], "d")
        writer.write(self.root / "store")
        data = (self.root / "store" / "ids.bin").read_bytes()
        values = array("i")
        values.frombytes(data)
        if sys.byteorder != "little":
            values.byteswap()
        self.assertEqual(list(values), [1, 2, 70000, 3])
        rows = mix_run.load_lines(self.root / "store" / "index.jsonl")
        self.assertEqual([(row["key"], row["offset"], row["length"]) for row in rows], [("a", 0, 3), ("b", 3, 1)])
        self.assertEqual(rows[0]["docs"], [5])

    def test_exit_codes(self):
        self.assertEqual([mix_run.exit_for(verdict) for verdict in ("MIX_MAIN", "MIX_UNTESTABLE", "INVALID",
                                                                     "INFEASIBLE", "FULL_LOAD_FAIL", "INCOMPLETE")],
                         [0, 0, 1, 4, 5, 3])
        self.assertEqual(mix_run.STAGE_OF["chain"], "M_READ")


class Samples(Base):
    def test_read_samples(self):
        path = self.root / "gpu.csv"
        path.write_text(f"{st.stamp(st.CLOCK0)}, 0, 95, 70000, 81559, 650.00, 700.00, 1980\n"
                        f"{st.stamp(st.CLOCK0 + 1)}, 0, [N/A], 70000, 81559, 650.00, 700.00, 1980\n"
                        "garbage\n", encoding="ascii")
        found = mix_run.read_samples(path)
        self.assertEqual(len(found["0"]), 1)
        self.assertAlmostEqual(found["0"][0][0], st.CLOCK0, places=2)

    def events(self, queued, slots, jobs, idle=()):
        return {"cards": ["0"], "names": {"0": "0"}, "queued": queued, "slots": slots, "k": slots,
                "jobs": jobs, "idle": list(idle)}

    def test_phase_readings_summarise_full_starts(self):
        ctx = self.context()
        rows = [(st.CLOCK0 + t, 95.0, 900.0, 1000.0, 600.0, 700.0) for t in range(1000)]
        rows += [(st.CLOCK0 + 1000 + t, 0.0, 10.0, 1000.0, 50.0, 700.0) for t in range(400)]
        (ctx.path("logs")).mkdir(parents=True)
        ctx.path("logs", "gpu-x.csv").write_text("".join(
            f"{st.stamp(t)}, 0, {u:.0f}, {m:.0f}, {total:.0f}, {p:.2f}, {limit:.2f}, 1980\n"
            for t, u, m, total, p, limit in rows), encoding="ascii")
        tokens = ctx.path("tokens.jsonl")
        tokens.write_text("".join(json.dumps([st.CLOCK0 + t, 100]) + "\n" for t in range(1000)), encoding="ascii")
        jobs = [{"id": "a", "plan": {"tokens": str(tokens)}}, {"id": "b", "plan": {"tokens": None}}]
        first = self.events(2, 1, [{"job": "a", "card": "0", "slot": 0, "start": st.CLOCK0, "end": st.CLOCK0 + 999}])
        second = self.events(1, 2, [{"job": "b", "card": "0", "slot": 0, "start": st.CLOCK0 + 1000,
                                     "end": st.CLOCK0 + 1399}], [{"card": "0", "slot": 1, "t": st.CLOCK0 + 1000}])
        with open(ctx.path("logs", "events-x.jsonl"), "w", encoding="ascii") as stream:
            stream.write(json.dumps(first) + "\n" + json.dumps(second) + "\n")
        reference = {"power": {"0": 600.0}, "tps": {"0": 100.0}}
        found = mix_run.phase_readings(ctx, "x", jobs, "train", reference)
        self.assertEqual((found["full_starts"], found["partial_starts"]), ([0], [1]))
        self.assertTrue(found["report_only"] and found["invocations"][0]["report_only"])
        self.assertTrue(found["invocations"][0]["lines_met"], found["invocations"][0])
        self.assertFalse(found["invocations"][1]["lines_met"])
        self.assertTrue(found["lines_met"])
        last = mix_run.phase_readings(ctx, "x", jobs, "train", reference, last_only=True)
        self.assertFalse(last["lines_met"])
        self.assertFalse(mix_run.phase_readings(ctx, "none", jobs, "train", reference)["lines_met"])


class ReportOnly(Base):
    """v2 (2.13): F2 and F3 never stop a run; only an F1 without any configuration that runs is FULL_LOAD_FAIL."""

    def capacity(self, ctx, f1_ok, lines_met):
        write_json(ctx.path("cap", "capacity.json"), {"pass": f1_ok, "f1": {"pass": f1_ok},
                                                      "f2_f3_lines_met": lines_met, "main_over_limit": False})

    def test_cap_lines_not_met_go_on(self):
        ctx = self.context()
        self.capacity(ctx, True, False)
        self.assertIsNone(mix_run.after_cap(ctx))

    def test_cap_without_any_configuration_stops(self):
        ctx = self.context()
        self.capacity(ctx, False, None)
        with self.assertRaises(mix_run.Verdict) as caught:
            mix_run.after_cap(ctx)
        self.assertEqual((caught.exception.verdict, caught.exception.exit_code), ("FULL_LOAD_FAIL", 5))
        self.assertEqual(caught.exception.code, "CAP_NO_CONFIG")

    def test_pilot_lines_not_met_go_on(self):
        ctx = self.context()
        for name in ("V6-pilot", "V2-pilot"):
            mix_run.validity_part(ctx, name, {"pass": True})
        write_json(ctx.path("pilot", "pilot.json"), {"decision": "PILOT_CONTINUE",
                                                     "full_load": {"report_only": True, "lines_met": False}})
        self.assertIsNone(mix_run.after_pilot(ctx))
        write_json(ctx.path("pilot", "pilot.json"), {"decision": "MIX_PILOT_STOP",
                                                     "full_load": {"report_only": True, "lines_met": True}})
        with self.assertRaises(mix_run.Verdict):
            mix_run.after_pilot(ctx)

    def test_protocol_and_key_prefix(self):
        self.assertEqual(mix_core.PROTOCOL, "mixread_v2")
        self.assertEqual(mix_core.mix_key("x"), __import__("hashlib").sha256(b"mixread_v1|x").hexdigest())
        self.assertTrue((Path(REPO) / "research" / "protocols" / "mixread_v2.md").is_file())


class BatchEquivalence(unittest.TestCase):
    """V5 (2.11): batched scoring and greedy decoding equal one by one on the toy model, through the layouts and the
    length batches of the GPU code; the float32 evaluation path (revision r1) in the GPU source."""

    def test_toy_batched_equals_single(self):
        for seed in (1, 2, 3, 1217):
            for cap in (8, 12, 25, 40, 1 << 20):
                s_ok, p_ok, differ = st.toy_equivalence(cap, seed=seed)
                self.assertTrue(s_ok and p_ok, (seed, cap, differ))

    def test_toy_catches_wrong_layouts(self):
        self.assertFalse(st.toy_equivalence(40, score_layout=st.wrong_score_layout)[0])
        self.assertFalse(st.toy_equivalence(40, decode_layout=st.wrong_decode_layout)[1])

    def test_float32_evaluation_path(self):
        import ast

        tree = ast.parse((Path(REPO) / "work3" / "mix_gpu.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

        def names(name):
            return {node.attr if isinstance(node, ast.Attribute) else node.id
                    for node in ast.walk(functions[name]) if isinstance(node, (ast.Attribute, ast.Name))}

        def calls(name, callee):
            return [node for node in ast.walk(functions[name]) if isinstance(node, ast.Call) and
                    getattr(node.func, "id", getattr(node.func, "attr", None)) == callee]

        for name in ("score_many", "decode_many", "eval_probe"):
            self.assertNotIn("autocast", names(name), name)
            self.assertIn("require_float32", names(name), name)
        for name in ("run_update", "train_probe", "check_logprobs"):
            self.assertIn("autocast", names(name), name)
        self.assertTrue(any(keyword.arg == "evaluate" for call in calls("model_for", "load_model")
                            for keyword in call.keywords))
        self.assertTrue(any(keyword.arg == "evaluate" for call in calls("job_rehearse", "load_model")
                            for keyword in call.keywords))
        self.assertTrue(calls("job_cap", "float"))
        self.assertEqual(mix_core.REVISION, "r1")


class Slots(Base):
    def test_linked_failure_stops_every_job(self):
        ctx = self.context()
        env = st.FakeEnv(st.World(fail_once={"j0"}))
        jobs = []
        for index in range(8):
            out = ctx.path("cap", f"r{index}")
            jobs.append({"id": f"j{index}", "tokens": 1, "plan": {
                "kind": "rehearse", "mode": "train", "cap": 8192, "seconds": 100 + 50 * index, "rank": index,
                "out": str(out / "out.json"), "tokens": str(out / "tokens.jsonl"), "done": str(out / "done.json"),
                "outputs": [str(out / "out.json")], "store": str(ctx.path("prep", "store"))}})
        with self.assertRaises(mix_run.StageFailed):
            mix_run.run_jobs(ctx, env, "linked", jobs, 2, "train", linked=True)
        events = mix_run.phase_events(ctx, "linked")[-1]
        self.assertEqual(len(events["jobs"]), 8)
        self.assertEqual(sum(1 for job in jobs if mix_run.job_done(job)), 0)  # the others were stopped

    def test_unlinked_failure_lets_the_others_finish(self):
        ctx = self.context()
        env = st.FakeEnv(st.World(fail_once={"j0"}))
        jobs = []
        for index in range(5):
            out = ctx.path("x", f"r{index}")
            jobs.append({"id": f"j{index}", "tokens": 10 - index, "plan": {
                "kind": "rehearse", "mode": "train", "cap": 8192, "seconds": 100, "rank": index,
                "out": str(out / "out.json"), "tokens": str(out / "tokens.jsonl"), "done": str(out / "done.json"),
                "outputs": [str(out / "out.json")]}})
        with self.assertRaises(mix_run.StageFailed):
            mix_run.run_jobs(ctx, env, "free", jobs, 1, "train")
        self.assertEqual(sum(1 for job in jobs if mix_run.job_done(job)), 4)
        events = mix_run.run_jobs(ctx, env, "free", jobs, 1, "train")
        self.assertEqual([event["job"] for event in events["jobs"]], ["j0"])
        self.assertEqual(events["queued"], 1)
        self.assertTrue(any(entry["t"] == events["jobs"][0]["start"] for entry in events["idle"]))


class GpuWait(Base):
    def test_busy_cards_wait_then_go_on(self):
        ctx = self.context()
        ctx.path("logs").mkdir(parents=True)
        env = st.FakeEnv(st.World(busy_checks=4))
        self.assertEqual(mix_run.wait_for_gpus(ctx, env, "x"), 4 * mix_run.GPU_WAIT_POLL)
        self.assertEqual(read_json(ctx.path("gpu_wait.json"))["state"], "done")
        self.assertEqual(mix_run.load_lines(ctx.path("logs", "gpu_wait.jsonl"))[0]["checks"], 5)
        self.assertEqual(mix_run.wait_for_gpus(ctx, env, "y"), 0)  # idle now: no wait, nothing more logged
        self.assertEqual(len(mix_run.load_lines(ctx.path("logs", "gpu_wait.jsonl"))), 1)

    def test_fewer_gpus_refuse_or_stop(self):
        ctx = self.context()
        ctx.path("logs").mkdir(parents=True)
        env = st.FakeEnv(st.World(refusals=["2 visible GPUs, 4 are needed"]))
        with self.assertRaises(mix_run.StageFailed):
            mix_run.wait_for_gpus(ctx, env, "x")
        with self.assertRaises(Refused):
            mix_run.execute("mixread-run1", dict(st.ARGS), env=env, sizes=st.SIZES, root=self.root / "r")
        self.assertFalse((self.root / "r" / "mixread-run1").exists())

    def test_a_busy_start_is_no_refusal(self):
        env = st.FakeEnv(st.World(busy_checks=1))  # only the check at the start sees the busy card
        line, code = st.run(env, self.root, until="M_INPUTS")
        self.assertEqual(code, 0, line)
        self.assertTrue((self.root / "mixread-run1" / "inputs.json").is_file())


class Evaluation(Base):
    def prepare(self):
        ctx = self.context()
        write_json(ctx.path("inputs", "inputs_data.json"), {"backend": {"model": "/m"}})
        rows = []
        writer = mix_run.StoreWriter()
        entries = [{"item": f"nq:{i}", "qkey": f"q{i}", "dataset": "nq", "question": "?"} for i in range(10)]
        mix_run.write_lines(ctx.path("inputs", "sets", "devn-nq.jsonl"), entries)
        mix_run.write_lines(ctx.path("inputs", "sets", "devn-hotpotqa.jsonl"), [])
        mix_run.write_lines(ctx.path("prep", "pairs.jsonl"), [])
        for entry in entries:
            writer.add(f"nat|{entry['item']}", [1] * (100 + 10 * int(entry["qkey"][1:])), "p" + entry["item"])
        writer.write(ctx.path("prep", "store"))
        return ctx, rows

    def test_parts_cover_each_set_once(self):
        ctx, _ = self.prepare()
        jobs = mix_run.decode_jobs(ctx, "pilot", [("NAT-1216", "/a"), ("ISO-1216", "/b")], 1, 1 << 20)
        devn = [job for job in jobs if job["set"] == "devn"]
        self.assertGreater(len(devn), 2)
        for model in ("NAT-1216", "ISO-1216"):
            joined = [key for job in sorted(devn, key=lambda job: job["part"]) if job["model"] == model
                      for key in job["plan"]["prompts"]]
            self.assertEqual(joined, mix_run.set_prompts(ctx, "devn"))
        self.assertEqual(len({job["id"] for job in jobs}), len(jobs))

    def test_v2_finds_missing_repeated_and_changed_prompts(self):
        ctx, _ = self.prepare()
        keys = mix_run.set_prompts(ctx, "devn")
        jobs = []

        def job(model, rows, part=0):
            path = ctx.path("eval", f"{model}-{part}.jsonl")
            write_chunk(path, rows)
            jobs.append({"id": f"{model}-{part}", "model": model, "set": "devn", "part": part,
                         "plan": {"out": str(path)}})

        good = [{"p": key, "pred": "x", "sha": "s" + key} for key in keys]
        job("A", good[:4], 0)
        job("A", good[4:], 1)
        job("B", good)
        self.assertTrue(mix_run.check_v2(ctx, jobs)["pass"])
        jobs.clear()
        job("A", good)
        job("B", good[:-1])
        self.assertFalse(mix_run.check_v2(ctx, jobs)["pass"])
        jobs.clear()
        job("A", good)
        job("B", good[:3] + [dict(good[3], sha="other")] + good[4:])
        self.assertFalse(mix_run.check_v2(ctx, jobs)["pass"])
        jobs.clear()
        job("A", good + good[:1])
        self.assertFalse(mix_run.check_v2(ctx, jobs)["pass"])


class Runs(Base):
    def verdict(self, name, verdict):
        write_json(self.root / name / "inputs.json", {"args": st.ARGS})
        write_json(self.root / name / "verdict.json", {"verdict": verdict})

    def refusal(self, run_id, args=None):
        try:
            mix_run.precheck(run_id, dict(args or st.ARGS), self.root)
        except Refused as error:
            return str(error)
        return None

    def test_run_names(self):
        self.assertIsNone(self.refusal("mixread-run1"))
        self.assertIn("SEQUENCE", self.refusal("mixread-run2"))
        self.verdict("mixread-run1", "FULL_LOAD_FAIL")
        self.assertIsNone(self.refusal("mixread-run2"))
        self.assertIn("SEQUENCE", self.refusal("mixread-run3"))
        self.assertIn("unknown parts", self.refusal("mixread-run2", dict(st.ARGS, reuse_run="mixread-run1",
                                                                         reuse=["cap"])))
        self.assertIsNone(self.refusal("mixread-run2", dict(st.ARGS, reuse_run="mixread-run1", reuse=["prep"])))
        self.verdict("mixread-run2", "MIX_STOP")
        self.assertIn("CONCLUDED", self.refusal("mixread-run3"))
        with self.assertRaises(Refused):
            mix_run.execute("mixread-run9", dict(st.ARGS), env=st.FakeEnv(st.World()), root=self.root)

    def test_existing_verdict_is_read_again(self):
        self.verdict("mixread-run1", "MIX_STOP")
        namespace = argparse.Namespace(id="mixread-run1", accept_long_main=False)
        line, code = mix_run.command_run(namespace, "M_READ", root=self.root)
        self.assertEqual((line["verdict"], code), ("MIX_STOP", 0))
        status, _ = mix_run.command_status(namespace, root=self.root)
        self.assertEqual(status["verdict"], "MIX_STOP")

    def test_resume_args_only_add_accept_long_main(self):
        recorded = {"args": dict(st.ARGS)}
        (self.root / "r").mkdir()
        args = mix_run.resume_args(recorded, argparse.Namespace(accept_long_main=True), self.root / "r")
        self.assertTrue(args["accept_long_main"])
        self.assertEqual({key: value for key, value in args.items() if key != "accept_long_main"},
                         {key: value for key, value in st.ARGS.items() if key != "accept_long_main"})
        self.assertTrue((self.root / "r" / "resume_overrides.jsonl").is_file())


class Chain(Base):
    def test_chain_and_stage_subcommands(self):
        env = st.FakeEnv(st.World())
        line, code = st.run(env, self.root, until="M_PREP")
        self.assertEqual((line["verdict"], code), (None, 0))
        directory = self.root / "mixread-run1"
        self.assertEqual(sorted(path.stem for path in (directory / "stages").glob("*.json")), ["M_INPUTS", "M_PREP"])
        line, code = st.run(env, self.root, resume=True, args=read_json(directory / "inputs.json")["args"])
        self.assertEqual((line["verdict"], code), ("MIX_MAIN", 0))
        self.assertEqual(env.launches["retrieve-00"], 1)
        verdict = read_json(directory / "verdict.json")
        self.assertEqual(verdict["decision_row"], 6)
        main = read_json(directory / "main.json")
        self.assertEqual(len(main["models"]), 28)
        for name in ("th", "tw", "tt", "nqr", "devn", "pfall", "pdiag"):
            self.assertIn(name, main["models"]["ISO-17"])
        pilot = read_json(directory / "pilot" / "pilot.json")
        self.assertEqual(set(pilot["arms"]), set(mix_core.ARMS))
        self.assertEqual(set(pilot["stop_lines"]), {"S1", "S2", "S3"})


if __name__ == "__main__":
    unittest.main()
