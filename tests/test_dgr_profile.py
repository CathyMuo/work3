"""Protocol v1.1 and v1.2: the template check of section 1.2, the start gate, and the equivalent evaluation profile
of section 2 for the official greedy path (work3.dgr_lanes and its orchestration in work3.dgr_run). The trainer is a
stand-in program, started, watched and stopped as real processes; tests/dgr_stub_trainer.py says what it leaves
behind."""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from tests import dgr_stub_trainer as stub
from work3 import dgr_lanes, dgr_panels, dgr_run as dr, dgr_stats, dgr_verl
from work3.rspo_bundle import parse
from work3.rspo_text import TEMPLATE

BLOCKS = dgr_lanes.blocks_for(dr.cache_needed(4))
PROFILES = dgr_lanes.candidates(3, BLOCKS, 0.55)
ONE, TWO, THREE, LIGHT = PROFILES


def slowness():
    """How much longer a process takes to start here than on an idle machine (at least 1): every duration of the
    stand-in runs is multiplied by it, so that the order of events does not depend on the machine."""
    started = time.time()
    for _ in range(3):
        subprocess.run([sys.executable, "-S", str(Path(stub.__file__).resolve()), "--nothing"], check=True)
    return min(20.0, max(1.0, (time.time() - started) / 3 / 0.05))


SLOW = None


class Lanes(unittest.TestCase):
    """The pure parts (work3.dgr_lanes)."""

    def test_candidates(self):
        self.assertEqual([(p["lanes"], p["level"], p["blocks"], p["memory"]) for p in PROFILES],
                         [(1, "resident", BLOCKS, 0.9), (2, "resident", BLOCKS, 0.9), (3, "resident", BLOCKS, 0.9),
                          (1, "light", None, 0.55)])
        self.assertEqual(dgr_lanes.candidates(0, BLOCKS, 0.55), [])

    def test_search(self):
        self.assertTrue(dr.profile_search_check(dr.cache_needed(4)))

    def test_cache_that_cannot_change_the_schedule(self):
        """One engine gets 64 of the 256 rows of a batch; a sequence is at most 4096 + 500 tokens, 288 blocks of 16
        tokens, and the engine wants one more block free before it appends."""
        needed = dgr_lanes.blocks_needed(256, 4, 4596)
        self.assertEqual(needed, 64 * 289)
        self.assertEqual(dgr_lanes.blocks_needed(1, 4, 4596), 289)       # the one-row last batch
        self.assertEqual(dgr_lanes.blocks_needed(257, 4, 4096), 65 * 257)
        self.assertTrue(dgr_lanes.blocks_enough(18682, needed))          # 18682 - 186 kept free = 18496
        self.assertFalse(dgr_lanes.blocks_enough(18681, needed))
        self.assertTrue(dgr_lanes.blocks_enough(dgr_lanes.blocks_for(needed), needed))

    def test_ready_event(self):
        self.assertTrue(dgr_lanes.has_event(['{"event": "process"}\n', '{"event": "ready", "time": 1.5}\n']))
        self.assertFalse(dgr_lanes.has_event(['{"event": "ready", "time": 1.5}']))  # half written
        self.assertFalse(dgr_lanes.has_event(['{"event": "gate"}\n']))

    def test_records_equal(self):
        whole = stub.records()
        changed = [dict(record, em=1 - record["em"]) if record["pos"] in (7, 300) else record for record in whole]
        changed[11] = dict(changed[11], response_tokens=1)
        check = dgr_lanes.records_equal(whole, changed)
        self.assertEqual((check["identical"], check["different"], check["em_different"]), (False, 3, 2))
        self.assertEqual([item["pos"] for item in check["examples"]], [7, 11, 300])

    def test_merge_workers(self):
        records = [{"rank": rank, "level": "resident", "blocks": 5, "calls": {"generate": 9}, "seconds": {},
                    "syncs": 1, "peak_mib": {"generate": 100 + rank}, "headroom_mib": {"generate": 900 - rank}}
                   for rank in (1, 0, 2)]
        records[2]["peak_mib"]["update"] = 7
        merged = dgr_lanes.merge_workers(records)
        self.assertEqual((merged["ranks"], merged["calls"], merged["peak_mib"], merged["headroom_mib"]),
                         (3, {"generate": 9}, {"generate": 102, "update": 7}, {"generate": 898}))
        self.assertEqual((merged["used"], merged["token_ranks"], merged["greedy"]), ({}, {}, None))
        for record in records:
            record.update(greedy=True, used={"0|1": 4}, token_ranks={"first": 10, "other": 0, "unknown": 1})
        merged = dgr_lanes.merge_workers(records)
        self.assertEqual((merged["used"], merged["token_ranks"], merged["greedy"]),
                         ({"0|1": 12}, {"first": 30, "other": 0, "unknown": 3}, True))

    def test_greedy_records(self):
        """Section 2 (v1.2): what the GPU workers of an evaluation by the official greedy path must show."""
        good = [{"rank": rank, "greedy": True, "used": {"0|1": 5},
                 "token_ranks": {"first": 90, "other": 0, "unknown": 2}} for rank in range(4)]
        self.assertIsNone(dgr_lanes.greedy_problem(good, 4))
        self.assertIsNone(dgr_lanes.greedy_problem([dict(record, token_ranks=None) for record in good], 4))
        self.assertRegex(dgr_lanes.greedy_problem(good[:3], 4), "3 worker records, 4 expected")
        for change in ({"greedy": False}, {"used": {}}, {"used": {"0|1": 4, "1|0.95": 1}}, {"used": {"1|0.95": 5}},
                       {"token_ranks": {"first": 90, "other": 1, "unknown": 0}}):
            records = good[:2] + [dict(good[2], **change)] + good[3:]
            self.assertRegex(dgr_lanes.greedy_problem(records, 4), "worker 2: ")

    def test_sampling_parameters_and_repeats(self):
        line = "(WorkerDict pid=7) kwargs: {'n': 1, 'max_tokens': 500, 'temperature': 1.0, 'top_p': 0.95}\n"
        self.assertEqual(dgr_lanes.parse_sampling(["x\n", line])["temperature"], 1.0)
        self.assertIsNone(dgr_lanes.parse_sampling(["kwargs: {'n': 1}\n"]))
        rows = [("nq", "q1", 0), ("nq", "q2", 1), ("popqa", "q1", 0), ("nq", "q1", 2), ("nq", "q1", 3)]
        self.assertEqual(dgr_panels.repeats(rows), [[0, 3], [0, 4]])
        records = [{"answer": answer, "searches": 1, "response_tokens": size}
                   for answer, size in (("a", 5), ("b", 5), ("a", 5), ("a", 5), ("a", 6))]
        self.assertEqual(dgr_lanes.repeat_agreement(records, [[0, 3], [0, 4]]),
                         {"pairs": 2, "same_response_pct": 50.0, "same_answer_pct": 100.0})
        self.assertIsNone(dgr_lanes.repeat_agreement(records, [])["same_answer_pct"])


class Template(unittest.TestCase):
    def test_report(self):
        good = [{"content": TEMPLATE.format(question="who wrote it?"), "role": "user"}]
        self.assertTrue(TEMPLATE.startswith("Answer the given question. You must conduct reasoning inside <think>"))
        self.assertTrue(TEMPLATE.endswith("For example, <answer> Beijing </answer>. Question: {question}\n"))
        self.assertIn("You can search as many times as your want.", TEMPLATE)  # the official wording
        report = dgr_panels.template_report([good] * 4, TEMPLATE)
        self.assertEqual((report["rows"], report["bad"], report["ok"]), (4, 0, True))
        bad = [[{"content": "Question: who?\n", "role": "user"}],                       # no instructions
               good + good,                                                            # two messages
               [{"content": TEMPLATE.format(question=""), "role": "user"}],            # empty question
               [{"content": TEMPLATE.format(question="who?").rstrip("\n"), "role": "user"}],  # no final newline
               [dict(good[0], role="system")], [{"role": "user"}], None]
        report = dgr_panels.template_report([good] + bad, TEMPLATE)
        self.assertEqual((report["rows"], report["bad"], report["ok"]), (8, 7, False))
        self.assertEqual([item["row"] for item in report["examples"]], [1, 2, 3])
        self.assertFalse(dgr_panels.template_report([], TEMPLATE)["ok"])

    def test_spread(self):
        self.assertEqual(dgr_panels.spread(list(range(100)), 4), [0, 25, 50, 75])
        self.assertEqual(dgr_panels.spread([1, 2], 5), [1, 2])
        self.assertEqual(dgr_panels.spread([], 5), [])

    def test_chat_report(self):
        class Tokenizer:
            def __init__(self, system="You are Qwen.", template="chatml"):
                self.system, self.chat_template = system, template

            def apply_chat_template(self, chat, add_generation_prompt, tokenize):
                assert add_generation_prompt and not tokenize and len(chat) == 1
                return f"<s>{self.system}</s><u>{chat[0]['content']}</u><a>"

            def __call__(self, text, add_special_tokens):
                assert add_special_tokens is False
                return {"input_ids": [ord(char) for char in text]}

        samples = [[{"content": TEMPLATE.format(question=f"q{number}?"), "role": "user"}] for number in range(3)]
        same = dgr_panels.chat_report(samples, {"INIT": Tokenizer(), "BASE0": Tokenizer()})
        self.assertTrue(same["ok"] and same["text_equal"] and same["ids_equal"])
        self.assertEqual(same["wrapper"], {"before": "<s>You are Qwen.</s><u>", "after": "</u><a>"})
        self.assertEqual(same["text_sha256"]["INIT"], same["text_sha256"]["BASE0"])
        other = dgr_panels.chat_report(samples, {"INIT": Tokenizer("You are a helpful assistant."),
                                                 "BASE0": Tokenizer()})
        self.assertEqual((other["ok"], other["text_equal"], other["ids_equal"]), (False, False, False))
        none = dgr_panels.chat_report(samples, {"INIT": Tokenizer(template=None), "BASE0": Tokenizer()})
        self.assertEqual((none["ok"], none["has_template"]), (False, {"INIT": False, "BASE0": True}))
        self.assertFalse(dgr_panels.chat_report([], {"INIT": Tokenizer(), "BASE0": Tokenizer()})["ok"])

    def test_stage_stops_on_a_failed_report(self):
        def run(report):
            def fake(command, **kwargs):
                if report is not None:
                    Path(command[8]).write_text(json.dumps(report), encoding="ascii")
                return types.SimpleNamespace(returncode=0 if report is not None else 1, stderr="no transformers")

            settings = types.SimpleNamespace(python="python3", sr1_root="/sr1", train_files="/t", test_files="/v",
                                             models={"INIT": "/i", "BASE0": "/b"})
            with tempfile.TemporaryDirectory() as scratch, mock.patch.object(dr.subprocess, "run", fake):
                out = dr.stage_template(settings, Path(scratch))
                return out, json.loads((Path(scratch) / "template.json").read_text())

        part = {"rows": 5, "bad": 0, "ok": True, "examples": []}
        chat = {"samples": 8, "ok": True}
        out, written = run({"test": part, "train": part, "chat": chat})
        self.assertEqual((out["verdict"], written["verdict"]), ("PASS", "PASS"))
        for broken in ({"test": dict(part, bad=1, ok=False), "train": part, "chat": chat},
                       {"test": part, "train": part, "chat": dict(chat, ok=False)}):
            with self.assertRaisesRegex(dr.Stop, "template check failed"):
                run(broken)
        with self.assertRaisesRegex(dr.Stop, "did not run"):
            run(None)


class Gate(unittest.TestCase):
    def test_wait_for_gate(self):
        ticks = iter(range(1000))
        seen = iter([False, False, False, True])
        naps = []
        waited = dgr_verl.wait_for_gate("/gate", limit=60, poll=2.0, clock=lambda: next(ticks), sleep=naps.append,
                                        exists=lambda path: next(seen))
        self.assertEqual((naps, waited > 0), ([2.0, 2.0, 2.0], True))
        ticks = iter(range(0, 1000, 40))
        with self.assertRaisesRegex(RuntimeError, "did not open"):
            dgr_verl.wait_for_gate("/gate", limit=60, clock=lambda: next(ticks), sleep=lambda _: None,
                                   exists=lambda path: False)

    def test_opens_at_once_when_the_file_is_there(self):
        with tempfile.TemporaryDirectory() as scratch:
            gate = Path(scratch) / "gate"
            gate.write_text("go\n")
            self.assertLess(dgr_verl.wait_for_gate(str(gate), limit=1.0), 1.0)


class Base(unittest.TestCase):
    """A factory machine in a scratch directory: 600 test questions, a prefix of 256, real processes."""

    def setUp(self):
        global SLOW
        SLOW = SLOW or slowness()
        self.scratch = tempfile.TemporaryDirectory()
        root = Path(self.scratch.name)
        self.out, self.plan = root / "out", root / "plan.json"
        python = root / "python"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "{Path(stub.__file__).resolve()}" "$@"\n')
        python.chmod(0o755)
        (root / "sr1").mkdir()
        self.behave({})
        self.config = types.SimpleNamespace(
            models={key: f"/models/{key}" for key in dr.MODELS}, val_batch_fast=1024, out=self.out, n_gpus=4,
            train_files="/data/train.parquet", test_files="/data/test.parquet", retriever_url="http://127.0.0.1:1/r",
            engineering={"gpu_memory_utilization": 0.55}, gpu_wait=False, python=str(python),
            sr1_root=str(root / "sr1"), profiles=PROFILES, train_level="resident", lane_failures=0,
            lane_ready_seconds=60.0, lane_stall_seconds=60.0)
        rows = stub.rows()
        self.test = {"rows": len(rows), "order_sha256": dgr_panels.order_digest(rows)}
        panel = {source: [row for row in range(len(rows)) if rows[row][0] == source] for source in stub.SOURCES}
        self.panels = {"S": panel, "ALL": panel}
        sampler = dr.ResourceSampler
        patches = [mock.patch.dict(os.environ, {"STUB_PLAN": str(self.plan)}),
                   mock.patch.object(dr, "ResourceSampler", lambda: sampler(facts=lambda: {}, table=lambda: [])),
                   mock.patch.object(dr, "require_reviewed_tree", lambda cfg: None),
                   mock.patch.object(dr, "POOL_POLL_SECONDS", 0.02), mock.patch.object(dr, "PREFIX_ROWS", 256),
                   mock.patch.object(dr.dgr_stats, "summary", lambda em, panel: {"M6": 100.0 * sum(em) / len(em)}),
                   contextlib.redirect_stdout(io.StringIO())]
        self.stack = contextlib.ExitStack()
        for patch in patches:
            self.stack.enter_context(patch)

    def tearDown(self):
        self.stack.close()
        self.scratch.cleanup()

    def behave(self, plan):
        self.plan.write_text(json.dumps({name: dict(act, work=act.get("work", 0.05) * SLOW)
                                         for name, act in plan.items()}))

    def timeline(self, event="run_start"):
        lines = [json.loads(line) for line in dr.read_lines(self.out / dr.TIMELINE_FILE)]
        return [line.get("run") for line in lines if line["event"] == event]

    def done(self, name):
        return dr.read_json(self.out / "runs" / name / "run_done.json")

    def official(self, name=dr.R0_RUNS["verl"], model="INIT"):
        """The single-process evaluation by the official greedy path."""
        settings = dr.run_settings(self.config, name, "eval", f"/models/{model}", self.config.test_files, 256,
                                   greedy=True)
        dr.launch(self.config, settings)
        return settings

    def choose_tool(self, tool="verl"):
        dr.write_json(self.out / dr.TOOL_FILE, {"decided": True, "tool": tool, "r0_run": dr.R0_RUNS[tool]})

    def accept(self, profile):
        self.choose_tool()
        dr.write_json(self.out / dr.PROFILE_FILE, {"candidates": PROFILES, "decided": True, "accepted": profile,
                                                   "verified": [profile] if profile else [], "probes": [],
                                                   "checks": [], "fallbacks": []})

    def pool(self, names, fillers=(), profile=THREE, **options):
        return dr.run_pool(self.config, profile, [(name, "/m/" + name) for name in names],
                           [(name, "/m/" + name) for name in fillers], self.test["rows"], self.test["order_sha256"],
                           **options)


class Pool(Base):
    def test_evaluations_run_side_by_side(self):
        self.behave({"": {"work": 0.6}})
        self.assertEqual(self.pool(["a", "b", "c", "d"], fillers=["x"]), {})
        self.assertEqual(self.timeline(), ["a", "b", "c", "d", "x"])  # required ones first
        times = {name: [dr.event_value(self.out / "runs" / name, event, "time") for event in ("working", "finished")]
                 for name in "abcd"}
        self.assertLess(times["c"][0], times["a"][1])  # three at a time
        self.assertGreater(times["d"][0], min(times[name][1] for name in "abc"))
        done = self.done("a")
        self.assertEqual((done["settings"]["profile"], done["cache_blocks"], done["validation_seconds"]),
                         (THREE, BLOCKS, 100.0))
        self.assertEqual((done["timing"]["workers"]["ranks"], done["timing"]["loop"]["seconds"]["loop"]), (4, 2.0))
        started = dr.read_json(self.out / "runs" / "a" / "settings.json")
        self.assertEqual((started["fast"]["level"], started["fast"]["blocks"],
                          started["engineering"]["gpu_memory_utilization"]), ("resident", BLOCKS, 0.9))
        self.assertNotIn("profile", started)
        self.assertIs(started["greedy"], True)
        self.assertEqual((done["timing"]["workers"]["used"], done["timing"]["workers"]["token_ranks"]["other"]),
                         ({"0|1": 12}, 0))
        self.assertEqual((started["val_batch_size"], started["val_files"]), (256, self.config.test_files))

    def test_free_lanes_take_later_evaluations(self):
        self.behave({"": {"work": 0.8}})
        self.assertEqual(self.pool(["a"], fillers=["x", "y", "z"]), {})
        self.assertEqual(self.timeline(), ["a", "x", "y"])
        with mock.patch.object(dr, "FILLER_WINDOW_SECONDS", 0.0):  # "b" is not a fresh neighbour any more
            self.assertEqual(self.pool(["b"], fillers=["z"]), {})
        self.assertFalse((self.out / "runs" / "z").exists())

    def test_processes_that_cannot_be_used(self):
        self.behave({"crash": {"act": "crash"}, "preempt": {"act": "preempt"}, "small": {"act": "small_cache"},
                     "few": {"act": "few_workers"}, "two": {"act": "two_validations"}, "stall": {"act": "stall"},
                     "hang": {"act": "hang"}, "sampled": {"act": "sampled"}, "second": {"act": "not_first"}})
        reasons = {"crash": "exit code 3.*out of memory", "preempt": "preempted", "small": "cache of 100 blocks",
                   "few": "3 worker records", "two": "2 validation calls", "stall": "nothing written",
                   "hang": "not ready", "sampled": "not a greedy evaluation.*engine calls {'1|0.95': 3}",
                   "second": "not a greedy evaluation.*'other': 4"}
        for name, reason in reasons.items():
            self.config.lane_failures = 0
            self.config.lane_ready_seconds = 0.8 * SLOW if name == "hang" else 60.0
            self.config.lane_stall_seconds = 0.8 * SLOW if name == "stall" else 60.0
            failures = self.pool([name, "good-" + name], profile=TWO)
            self.assertEqual(list(failures), [name])
            self.assertRegex(failures[name].replace("\n", " "), reason)
            self.assertEqual(self.config.lane_failures, 1)  # one lane less for the rest of the command
            self.assertFalse((self.out / "runs" / name / "run_done.json").exists())
            self.assertRegex(dr.read_json(self.out / "runs" / name / "profile_failed.json")["reason"].replace(
                "\n", " "), reason)
            self.assertTrue((self.out / "runs" / ("good-" + name) / "run_done.json").is_file())
        child = int((self.out / "runs" / "hang" / "child.pid").read_text())
        self.assertFalse(alive(child))  # what a given-up process had started is gone too

    def test_no_lane_left(self):
        self.behave({"": {"act": "crash"}})
        failures = self.pool(["a", "b", "c", "d"], profile=TWO)
        self.assertEqual(sorted(failures), ["a", "b", "c", "d"])
        self.assertEqual(failures["d"], "no lane left after earlier failures")
        self.assertEqual(len(self.timeline()), 2)

    def test_an_interrupted_pool_leaves_no_process(self):
        self.behave({"": {"act": "hang"}})

        def interrupt(seconds):
            if (self.out / "runs" / "a" / "child.pid").is_file() and \
                    (self.out / "runs" / "a" / "child.pid").read_text():
                raise KeyboardInterrupt
            nap(seconds)

        nap = time.sleep
        with mock.patch.object(dr.time, "sleep", interrupt), self.assertRaises(KeyboardInterrupt):
            self.pool(["a"])
        self.assertFalse(alive(int((self.out / "runs" / "a" / "child.pid").read_text())))

    def test_gate_and_common_failure(self):
        gate = Path(self.scratch.name) / "gate"
        self.assertEqual(self.pool(["a", "b"], profile=TWO, gate=gate), {})
        ready = max(dr.event_value(self.out / "runs" / name, "ready", "event") is not None for name in "ab")
        starts = [dr.event_value(self.out / "runs" / name, "working", "time") for name in "ab"]
        self.assertTrue(ready and abs(starts[0] - starts[1]) < 0.3 * SLOW)  # they waited for each other
        gate.unlink()
        self.behave({"c": {"act": "crash"}})
        self.assertIn("c", self.pool(["d", "c"], profile=TWO, gate=gate))
        self.assertFalse(gate.exists() or (self.out / "runs" / "d" / "run_done.json").exists())


def alive(pid):
    for _ in range(100):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return False
        if state == "Z":
            return False
        time.sleep(0.02)
    return True


class Leftovers(unittest.TestCase):
    def test_own_processes(self):
        """Only processes of this run: its settings file in their environment, or the session it was started in."""
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "settings.json")
            mine = subprocess.Popen(["sleep", "60"], env=dict(os.environ, DGR_SETTINGS=path))
            other = subprocess.Popen(["sleep", "60"], env=dict(os.environ, DGR_SETTINGS=path + ".other"))
            session = subprocess.Popen(["sleep", "60"], start_new_session=True)
            try:
                for _ in range(100):  # until the children run their own program
                    found = dr.own_processes(path, session.pid)
                    if found == sorted([mine.pid, session.pid]):
                        break
                    time.sleep(0.02)
                self.assertEqual(found, sorted([mine.pid, session.pid]))
                self.assertEqual(dr.own_processes(path), [mine.pid])
            finally:
                for process in (mine, other, session):
                    process.kill()
                    process.wait()

    def test_grace_then_kill(self):
        ticks, killed = iter(range(0, 1000, 5)), []
        left = [[8, 9], [9], [9], []]  # 8 ends by itself within the grace period
        out = dr.stop_leftovers("s", grace=10.0, find=lambda path, session: left.pop(0),
                                kill=lambda pid, number: killed.append((pid, number)), clock=lambda: next(ticks),
                                sleep=lambda _: None)
        self.assertEqual((out, set(killed)), ([9], {(9, signal.SIGKILL)}))
        ticks = iter(range(0, 1000, 5))
        self.assertEqual(dr.stop_leftovers("s", find=lambda *a: [], clock=lambda: next(ticks)), [])


class Evaluations(Base):
    def run_some(self, names, **options):
        return dr.evaluations(self.config, [(name, "/m/" + name) for name in names], options.pop("batch", 256),
                              self.test, self.panels, ("S",), **options)

    def level(self, name):
        return (dr.read_json(self.out / "runs" / name / "settings.json").get("fast") or {}).get("level", "official")

    def test_accepted_profile_and_fallback(self):
        self.accept(THREE)
        self.behave({"b": {"act": "crash", "work": 0}})
        real = dr.launch

        def launch(cfg, settings):  # the official process that repeats "b" works
            self.behave({})
            return real(cfg, settings)

        with mock.patch.object(dr, "launch", launch):
            found = self.run_some(["a", "b", "c"], fillers=[("x", "/m/x")])
        self.assertEqual([found[name]["S"]["M6"] for name in "abc"], [100.0 / 3] * 3)
        self.assertEqual([self.level(name) for name in "abc"], ["resident", "official", "resident"])
        self.assertNotIn("profile", self.done("b")["settings"])
        state = dr.profile_state(self.out)
        self.assertEqual([item["run"] for item in state["fallbacks"]], ["b"])
        self.assertEqual((state["accepted"], self.config.lane_failures), (THREE, 1))
        started = len(self.timeline())
        self.run_some(["a", "b", "c"])  # everything is reused
        self.assertEqual(len(self.timeline()), started)

    def test_the_tool_must_be_chosen(self):
        with self.assertRaisesRegex(dr.Stop, "no evaluation tool is chosen yet"):
            self.run_some(["a"])
        self.assertEqual(self.timeline(), [])
        self.run_some(["a"], tool="verl")  # G0-R itself names the tool while it is choosing
        self.assertEqual(self.timeline(), ["a"])

    def test_the_single_process_is_greedy_too(self):
        self.choose_tool()
        self.run_some(["a"])
        done = self.done("a")
        self.assertEqual((self.level("a"), done["settings"]["greedy"], done["timing"]["workers"]["used"]),
                         ("official", True, {"0|1": 12}))
        self.behave({"b": {"act": "sampled"}, "c": {"act": "not_first"}, "d": {"act": "few_workers"}})
        for name, reason in (("b", "engine calls {'1|0.95': 3}"), ("c", "'other': 4"), ("d", "3 worker records")):
            with self.assertRaisesRegex(dr.Stop, f"{name}: the evaluation did not decode greedily.*{reason}"):
                self.run_some([name])
            with self.assertRaisesRegex(dr.Stop, "did not decode greedily"):  # a finished one is checked again
                self.run_some([name])
        self.assertEqual(self.timeline().count("b"), 1)

    def test_a_sampled_evaluation_is_not_a_greedy_one(self):
        """P0, the official validation as released, and a greedy evaluation of the same name do not replace each
        other."""
        self.choose_tool()
        sampled = dr.run_settings(self.config, "a", "eval", "/m/a", self.config.test_files, 256)
        dr.launch(self.config, sampled)
        self.assertFalse((self.out / "runs" / "a" / "worker_0.json").exists())
        self.assertEqual(dr.unfinished(self.config, [("a", "/m/a")]), [("a", "/m/a")])
        self.run_some(["a"])
        self.assertEqual(self.timeline(), ["a", "a"])
        self.assertEqual(len(list((self.out / "runs").glob("a.failed-*"))), 1)  # the sampled one is set aside

    def test_where_the_profile_is_not_used(self):
        self.accept(TWO)
        self.run_some(["a"], equivalent=False)
        self.run_some(["b"], batch=1024)
        self.assertEqual([self.level(name) for name in "ab"], ["official", "official"])
        self.config.profiles = []  # --eval-lanes 0
        self.run_some(["c"])
        self.config.profiles, self.config.lane_failures = PROFILES, 2
        self.run_some(["d"])
        self.assertEqual([self.level(name) for name in "cd"], ["official", "official"])

    def test_a_run_counts_only_under_a_verified_profile(self):
        self.accept(TWO)
        self.run_some(["a"])
        self.accept(None)
        self.assertEqual(dr.unfinished(self.config, [("a", "/m/a")]), [("a", "/m/a")])
        self.run_some(["a"])
        self.assertEqual(self.level("a"), "official")

    def test_an_unexpected_error_of_the_pool(self):
        self.accept(TWO)
        with mock.patch.object(dr, "run_pool", side_effect=KeyError("x")):
            self.run_some(["a"])
        self.assertEqual(self.level("a"), "official")
        self.assertIn("KeyError", dr.profile_state(self.out)["fallbacks"][0]["reason"])


class SmokeEvaluation(Base):
    """The selftest's evaluation by the official greedy path (section 2, v1.2)."""

    def setUp(self):
        super().setUp()
        self.smoke = dict(self.test)  # the stand-in trainer answers its 600 questions whatever the file

    def test_greedy_single_process(self):
        summary = dr.stage_smoke(self.config, self.out, self.smoke)
        self.assertEqual((summary["verdict"], summary["run"], summary["rows"]), ("PASS", "smoke-init-greedy", 600))
        self.assertEqual((summary["decoding"]["used"], summary["decoding"]["token_ranks"]),
                         ({"0|1": 12}, {"first": 3600, "other": 0, "unknown": 0}))
        started = dr.read_json(self.out / "runs" / "smoke-init-greedy" / "settings.json")
        self.assertEqual((started["greedy"], started["val_batch_size"], "fast" in started), (True, 256, False))
        self.assertTrue(started["val_files"].endswith("panels/smoke.parquet"))
        self.assertEqual(dr.read_json(self.out / "smoke.json"), summary)

    def test_an_evaluation_that_sampled_stops(self):
        for act, reason in (("sampled", "engine calls {'1|0.95': 3}"), ("not_first", "'other': 4")):
            self.behave({"smoke": {"act": act}})
            with self.assertRaisesRegex(dr.Stop, f"smoke-init-greedy: the evaluation did not decode greedily.*{reason}"):
                dr.stage_smoke(self.config, self.out, self.smoke)
            self.assertFalse((self.out / "smoke.json").exists())
            dr.set_aside(self.out / "runs" / "smoke-init-greedy")


class Choice(Base):
    """stage_profile: probes on the prefix, then INIT on the whole test set."""
    RATES = {"probe-resident1": {"seconds": 20.0}, "probe-resident2": {"seconds": 24.0},
             "probe-resident3": {"seconds": 30.0}, "probe-light1": {"seconds": 40.0},
             "eval-init-resident": {"work": 0.8}}

    def choose(self, plan=()):
        self.behave(dict(self.RATES, **dict(plan)))
        self.settings = self.official()
        return dr.stage_profile(self.config, self.out, self.test, self.settings)

    def test_the_fastest_identical_profile_is_used(self):
        state = self.choose()
        self.assertEqual((state["accepted"], state["decided"], state["verified"]), (THREE, True, [THREE]))
        self.assertEqual([(probe["profile"], probe["rate"]) for probe in state["probes"]],
                         [(ONE, 12.8), (TWO, round(512 / 24, 4)), (THREE, 25.6)])
        self.assertEqual(self.timeline(), ["eval-init-verl", "probe-resident1-1", "probe-resident2-1",
                                           "probe-resident2-2", "probe-resident3-1", "probe-resident3-2",
                                           "probe-resident3-3", "eval-init-resident3", "eval-ref1", "eval-ref2"])
        self.assertEqual(state["checks"][0]["check"]["rows"], stub.ROWS)
        self.assertEqual(state["reference_cache"], {"blocks": 60000, "blocks_needed": 18496})
        dr.stage_profile(self.config, self.out, self.test, self.settings)  # decided once
        self.assertEqual(state["reference_run"], "eval-init-verl")
        self.choose_tool()
        with mock.patch.object(dr, "launch", mock.Mock(side_effect=AssertionError)):  # the fillers count
            dr.evaluations(self.config, [("eval-ref1", "/models/REF1"), ("eval-ref2", "/models/REF2")], 256,
                           self.test, self.panels, ("ALL", "S"))
        self.assertEqual(len(self.timeline()), 10)

    def test_a_difference_on_the_whole_test_set(self):
        """The next fastest candidate is checked, and what ran beside the refused one is not used."""
        state = self.choose({"eval-init-resident3": {"act": "wrong", "work": 0.8}, "eval-ref1": {"work": 1.2}})
        self.assertEqual((state["accepted"], state["verified"]), (TWO, [TWO]))
        self.assertEqual([entry["check"]["identical"] for entry in state["checks"]], [False, True])
        self.assertEqual(state["checks"][0]["check"]["different"], 1)
        self.assertEqual(self.done("eval-ref1")["settings"]["profile"], TWO)
        self.assertEqual(dr.unfinished(self.config, [("eval-ref2", "/models/REF2")]), [("eval-ref2", "/models/REF2")])

    def test_a_failed_probe_ends_the_search_upwards(self):
        state = self.choose({"probe-resident2-2": {"act": "crash"}})
        self.assertEqual([probe["identical"] for probe in state["probes"]], [True, False])
        self.assertEqual((state["accepted"], self.config.lane_failures), (ONE, 0))
        self.assertIn("probe-resident2-2", state["probes"][1]["failed"])

    def test_without_a_usable_profile(self):
        state = self.choose({"probe-resident1": {"act": "wrong"}, "probe-light1": {"act": "crash"}})
        self.assertEqual([probe["profile"] for probe in state["probes"]], [ONE, LIGHT])
        self.assertEqual((state["accepted"], state["decided"], state["checks"]), (None, True, []))
        self.assertIsNone(dr.usable_profile(self.config))

    def test_light_when_resident_cannot_be_used(self):
        state = self.choose({"probe-resident1": {"act": "crash"}})
        self.assertEqual(state["accepted"], LIGHT)

    def test_an_interrupted_choice_goes_on(self):
        real, seen = dr.check_profile, []

        def interrupted(*args):
            if not seen:
                seen.append(1)
                raise KeyboardInterrupt
            return real(*args)

        with mock.patch.object(dr, "check_profile", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.choose()
            self.assertIsNone(dr.usable_profile(self.config))
            state = dr.stage_profile(self.config, self.out, self.test, self.settings)
        self.assertEqual(state["accepted"], THREE)
        self.assertEqual(sum(name.startswith("probe-") for name in self.timeline()), 6)  # no probe ran twice

    def test_an_error_leaves_the_official_way_and_the_choice_open(self):
        with mock.patch.object(dr, "prefix_file", side_effect=dgr_lanes.Failure("no pyarrow")):
            state = self.choose()
        self.assertEqual((state["accepted"], state["decided"]), (None, False))
        self.assertIn("no pyarrow", state["error"])
        self.assertIsNone(dr.usable_profile(self.config))
        self.assertEqual(self.choose()["accepted"], THREE)

    def test_prefix_of_another_file(self):
        self.official()
        reference = [dict(record, index=record["index"] + 1) for record in stub.records()]
        with self.assertRaisesRegex(dgr_lanes.Failure, "first rows"):
            dr.prefix_file(self.config, self.out, reference)

    def test_a_profile_checked_against_another_evaluation_does_not_count(self):
        state = self.choose()
        self.assertEqual(state["verified"], [THREE])
        other = self.official("eval-init-other")
        with mock.patch.object(dr, "prefix_file", side_effect=dgr_lanes.Failure("stop here")):
            state = dr.stage_profile(self.config, self.out, self.test, other)
        self.assertEqual((state["verified"], state["accepted"], state["decided"]), ([], None, False))

    def test_decoding_facts(self):
        self.official()
        dr.write_json(self.out / "panels" / "repeats.json", [[0, 3], [5, 10]])
        facts = dr.decoding_facts(self.config, self.out, "eval-init-verl", self.test)
        self.assertEqual((facts["pairs"], facts["same_response_pct"], facts["same_answer_pct"], facts["run"]),
                         (2, 0.0, 50.0, "eval-init-verl"))


class Reported(unittest.TestCase):
    def test_an_error_in_a_report_ends_nothing(self):
        """Times and the decoding facts are written after hours of work: a broken file must not lose the run."""
        with tempfile.TemporaryDirectory() as scratch:
            Path(scratch, "timing.json").write_text("{half")
            self.assertIn("JSONDecodeError", dr.reported(dr.run_timing, scratch)["error"])
        self.assertEqual(dr.reported(dr.run_timing, "/nowhere"), {})


class TrainLevels(unittest.TestCase):
    """launch_training: the levels of continued training and the way back from them."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.out = Path(self.scratch.name)
        self.config = types.SimpleNamespace(out=self.out, train_level="resident")
        self.settings = {"run": "train-b0-s1", "mode": "train", "run_dir": str(self.out / "runs" / "train-b0-s1"),
                         "engineering": {"gpu_memory_utilization": 0.55}}
        self.started, self.crash, self.headroom = [], (), 20000

    def tearDown(self):
        self.scratch.cleanup()

    def launch(self, cfg, settings):
        level = (settings.get("fast") or {}).get("level", "official")
        run_dir = Path(settings["run_dir"])
        if dr.finished(settings):
            return run_dir
        self.started.append(level)
        if level in self.crash:
            raise dr.RunFailed(f"run failed at {level}")
        run_dir.mkdir(parents=True, exist_ok=True)
        dr.write_json(run_dir / "worker_0.json", {"rank": 0, "headroom_mib": {"update": self.headroom}})
        dr.write_json(run_dir / "run_done.json", {"settings": settings})
        return run_dir

    def train(self, **options):
        with mock.patch.object(dr, "launch", self.launch), contextlib.redirect_stdout(io.StringIO()):
            return dr.launch_training(self.config, self.settings, **options)

    def test_fastest_level_and_reuse(self):
        self.train(headroom=dr.HEADROOM_MIB)
        self.train()
        self.assertEqual((self.started, dr.finished_training(self.settings)["level"]), (["resident"], "resident"))
        self.assertFalse((self.out / dr.LEVEL_FILE).exists())
        done = dr.read_json(self.out / "runs" / "train-b0-s1" / "run_done.json")["settings"]
        self.assertEqual((done["engineering"]["param_offload"], done["engineering"]["optimizer_offload"]),
                         (False, False))

    def test_a_crash_lowers_the_level_for_good(self):
        self.crash = ("resident",)
        self.train()
        self.assertEqual(self.started, ["resident", "light"])
        self.settings = dict(self.settings, run="next", run_dir=str(self.out / "runs" / "next"))
        self.train()
        self.assertEqual(self.started, ["resident", "light", "light"])
        state = dr.read_json(self.out / dr.LEVEL_FILE)
        self.assertEqual((state["level"], state["lowered"][0]["run"]), ("light", "train-b0-s1"))

    def test_finished_runs_are_kept_after_a_lower_level(self):
        self.train(headroom=dr.HEADROOM_MIB)
        with contextlib.redirect_stdout(io.StringIO()):
            dr.lower_level(self.config, "another", "resident", "crash")
        self.train(headroom=dr.HEADROOM_MIB)
        self.assertEqual(self.started, ["resident"])

    def test_little_memory_left_in_the_dry_run(self):
        self.headroom = dr.HEADROOM_MIB - 1
        self.train(headroom=dr.HEADROOM_MIB)
        self.assertEqual((self.started, dr.finished_training(self.settings)["level"]), (["resident", "light"], "light"))
        self.train(headroom=dr.HEADROOM_MIB)
        self.assertEqual(self.started, ["resident", "light"])
        self.assertEqual(len(list((self.out / "runs").glob("train-b0-s1.failed-*"))), 1)

    def test_the_official_level_has_no_way_back(self):
        self.crash = dr.TRAIN_LEVELS
        with self.assertRaises(dr.RunFailed):
            self.train()
        self.assertEqual(self.started, list(dr.TRAIN_LEVELS))
        self.config.train_level, self.started, self.crash = "official", [], ()
        self.train()
        self.assertEqual(self.started, ["official"])
        self.assertEqual(dr.read_json(self.out / "runs" / "train-b0-s1" / "run_done.json")["settings"], self.settings)

    def test_other_stops_are_not_repeated(self):
        with mock.patch.object(dr, "launch", side_effect=dr.Stop("non-finite updates")), \
                self.assertRaisesRegex(dr.Stop, "non-finite"):
            dr.launch_training(self.config, self.settings)
        self.assertFalse((self.out / dr.LEVEL_FILE).exists())


class TrainRuns(Base):
    def test_last_checkpoints_are_evaluated_together(self):
        """3.1: every run is trained and audited, then the saved directories are evaluated as INIT was; a free lane
        takes an F3 checkpoint, whose evaluation the F3 stage finds finished."""
        self.accept(THREE)
        lines = [{"score_mean": 0.31 + 0.01 * k, "dead_fraction": 0.2, "all_right_groups": 1, "groups": 4,
                  "questions_sha256": f"q{k}"} for k in range(2)]
        audited, extrapolated = [], []

        def train(cfg, settings, headroom=None):
            run = Path(settings["run_dir"])
            (run / "ckpt" / "actor" / "global_step_2").mkdir(parents=True, exist_ok=True)
            dr.write_json(run / "run_done.json", {"settings": settings, "seconds": 500.0})
            self.assertEqual((settings["mode"], settings["skip_validation"]), ("train", True))
            return run

        def model(cfg, out, alpha):
            extrapolated.append(alpha)
            return str(out / "f3" / f"alpha_{alpha:.2f}")

        self.behave({"": {"work": 0.5}})
        specs = [("train-b1-s1", 2e-6, 0.001, 1), ("train-b1-s2", 2e-6, 0.001, 2)]
        with mock.patch.object(dr, "launch_training", train), mock.patch.object(dr, "f3_model", model), \
                mock.patch.object(dr, "audit_updates", lambda run, steps: audited.append(run.name)), \
                mock.patch.object(dr, "read_steps", lambda run: lines), \
                mock.patch.object(dr, "stage_f3_selfcheck", lambda *a: None), \
                mock.patch.object(dr, "read_step_log", lambda run: {1: {"timing_s/step": 100.0}}):
            found = dr.train_runs(self.config, self.out, specs, 2, 256, self.test, self.panels)
            self.assertEqual((audited, extrapolated), (["train-b1-s1", "train-b1-s2"], [1.15]))
            self.assertEqual(self.timeline(), ["train-b1-s1-eval", "train-b1-s2-eval", "eval-f3-1.15"])
            self.assertEqual(self.done("train-b1-s1-eval")["settings"]["model"],
                             str(self.out / "runs" / "train-b1-s1" / "ckpt" / "actor" / "global_step_2"))
            summary = found["train-b1-s1"]
            self.assertEqual((summary["run"], summary["seconds"], summary["train_em"], summary["step_seconds"],
                              summary["pairing"]),
                             ("train-b1-s1-eval", 500.0, [0.31, 0.32], [100.0, None], ["q0", "q1"]))
            self.assertGreater(summary["eval_seconds"], 0)
            with mock.patch.object(dr.dgr_stats, "f3_decision", lambda runs, r0, panel: {"verdict": "no_pass"}):
                dr.stage_f3(self.config, self.out, self.test, self.panels, [0], 256)
            self.assertEqual(self.timeline()[3:5], ["eval-f3-1.30", "eval-f3-1.50"])
            self.assertEqual(self.timeline().count("eval-f3-1.15"), 1)
            lines.pop()
            with self.assertRaisesRegex(dr.Stop, "1 steps logged"):
                dr.train_runs(self.config, self.out, specs, 2, 256, self.test, self.panels)


class Arguments(unittest.TestCase):
    def test_defaults_and_switches(self):
        import argparse

        def parse_arguments(extra):
            parser = argparse.ArgumentParser()
            dr.add_common(parser)
            with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": "/w"}):
                return dr.Config(parser.parse_args(extra))

        default = parse_arguments([])
        self.assertEqual((default.profiles, default.train_level, default.lane_failures), (PROFILES, "resident", 0))
        self.assertEqual((default.lane_ready_seconds, default.lane_stall_seconds), (900.0, 1800.0))
        self.assertEqual(default.engineering, {"gpu_memory_utilization": 0.55, "max_num_batched_tokens": 8192,
                                               "ppo_micro_batch_size": 64})  # finished runs stay reusable
        self.assertEqual(str(default.out), "/w/dgr-g0")
        self.assertEqual(parse_arguments(["--eval-lanes", "0"]).profiles, [])
        self.assertEqual(parse_arguments(["--eval-lanes", "1"]).profiles, [ONE, LIGHT])
        self.assertEqual(parse_arguments(["--train-level", "official"]).train_level, "official")

    def test_code_files_and_protocol(self):
        for name in ("work3/dgr_lanes.py", "work3/dgr_fast.py"):
            self.assertIn(name, dr.CODE_FILES)
        self.assertEqual((dr.PROTOCOL, dr.PROTOCOL_VERSION), ("research/protocols/dgr_p1_v1_2.md", "DGR-P1-v1.2"))
        self.assertEqual(dr.protocol_digest(), dr.PROTOCOL_SHA256)
        import hashlib
        for name, digest in (  # the frozen texts of the earlier versions stay as they were
                ("dgr_p1_v1.md", "3b1cd0b6667075737539f7d95e81aa02826a164970ddbb0410ec1bcc4f1509b9"),
                ("dgr_p1_v1_1.md", "2a917a455dc64c55d2d061763899001f6ed1865bf9bc048a2e4cb10751c8f240")):
            self.assertEqual(hashlib.sha256((dr.REPO / "research/protocols" / name).read_bytes()).hexdigest(), digest)
        text = (dr.REPO / dr.PROTOCOL).read_text(encoding="utf-8")
        for row in dgr_stats.PUBLISHED_ROWS.values():  # the numbers of section 2 are the ones the code compares with
            cells = " | ".join(f"{row['rates'][source]:.1f}" for source in dgr_stats.SOURCES7)
            self.assertIn(f"{cells} | {row['mean7']:.1f} |", text)


if __name__ == "__main__":
    unittest.main()
