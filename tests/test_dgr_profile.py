"""Protocol v1.1: the template check of section 1.2, the start gate, and the equivalent evaluation profile of
section 2 (work3.dgr_shards and its orchestration in work3.dgr_run) with the trainer processes replaced by
stand-ins."""

import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from work3 import dgr_panels, dgr_run as dr, dgr_shards as sh, dgr_stats, dgr_verl
from work3.rspo_bundle import parse
from work3.rspo_text import TEMPLATE

ROWS = 600  # blocks 0 and 2 (the short one, 88 rows) in shard 0 of two, block 1 in shard 1
SOURCES = ("nq", "popqa")
PREEMPT_LINE = ("(WorkerDict pid=7) WARNING scheduler.py:1489] Sequence group 12 is preempted by "
                "PreemptionMode.RECOMPUTE mode because there is not enough KV cache space.\n")


def test_rows():
    return [(SOURCES[row * 2 // ROWS], f"question {row}", row) for row in range(ROWS)]


def official_records():
    return [{"pos": row, "source": source, "index": index, "score": float(row % 3 == 0), "em": int(row % 3 == 0),
             "answer": f"a{row}" if row % 5 else None, "searches": row % 4, "response_tokens": 100 + row}
            for row, (source, _, index) in enumerate(test_rows())]


def config(out, **changes):
    values = {"models": {key: f"/models/{key}" for key in dr.MODELS}, "val_batch_fast": 1024, "out": Path(out),
              "n_gpus": 4, "train_files": "/data/train.parquet", "test_files": "/data/test.parquet",
              "retriever_url": "http://127.0.0.1:8000/retrieve", "engineering": {"gpu_memory_utilization": 0.55},
              "gpu_wait": False, "python": "python3", "sr1_root": "/sr1", "shard_reserve_gib": None,
              "shard_ready_seconds": 0.0, "profiles": sh.candidates(2, "auto", 0.55)}
    values.update(changes)
    return types.SimpleNamespace(**values)


class Sampler:
    keepalive = {"checks": 1, "hits": 0, "pids": []}

    def start(self):
        pass

    def stop(self):
        return {"0": {"samples": 1}}


class Plan(unittest.TestCase):
    def test_blocks_keep_the_official_batches(self):
        for rows, shards in ((dgr_panels.TEST_ROWS, 2), (dgr_panels.TEST_ROWS, 3), (ROWS, 2), (256, 1), (257, 2)):
            positions = sh.plan(rows, shards)
            self.assertEqual(sorted(row for part in positions for row in part), list(range(rows)))
            for part in positions:  # every batch of 256 a shard's loader forms is one batch of the official loader
                for start in range(0, len(part), sh.BLOCK):
                    batch = part[start:start + sh.BLOCK]
                    self.assertEqual(batch[0] % sh.BLOCK, 0)
                    self.assertEqual(batch, list(range(batch[0], min(batch[0] + sh.BLOCK, rows))))
        self.assertEqual([len(part) for part in sh.plan(dgr_panels.TEST_ROWS, 2)], [25857, 25856])
        self.assertEqual(sh.plan(dgr_panels.TEST_ROWS, 2)[0][-1], dgr_panels.TEST_ROWS - 1)  # the one-row last batch
        with self.assertRaises(ValueError):
            sh.plan(256, 2)
        self.assertNotEqual(sh.positions_digest([0, 1]), sh.positions_digest([1, 0]))

    def test_candidates(self):
        self.assertEqual(sh.candidates(2, "0.17,0.33", 0.55), [
            {"shards": 2, "memory": [0.17, 0.33], "keep_weights": True},
            {"shards": 1, "memory": [0.55], "keep_weights": True}])
        self.assertEqual(sh.candidates(2, " Auto ", 0.55)[0], {"shards": 2, "memory": "auto", "keep_weights": True})
        self.assertEqual(sh.candidates(1, "ignored", 0.5), [{"shards": 1, "memory": [0.5], "keep_weights": True}])
        self.assertEqual(sh.candidates(2, "0.2,0.3", 0.55, keep_weights=False),
                         [{"shards": 2, "memory": [0.2, 0.3], "keep_weights": False}])
        self.assertEqual(sh.candidates(0, "0.17,0.33", 0.55), [])
        for bad in ("0.2", "0.2,1.5", "0.2,0.3,0.4", "0.2,0"):
            with self.assertRaises(ValueError):
                sh.candidates(2, bad, 0.55)

    def test_merge_and_compare(self):
        whole = official_records()
        positions = sh.plan(ROWS, 2)
        parts = [[dict(whole[row], pos=local) for local, row in enumerate(rows)] for rows in positions]
        merged = sh.merge_records([list(reversed(parts[0])), parts[1]], positions)
        self.assertEqual(merged, whole)
        self.assertTrue(sh.records_equal(whole, merged)["identical"])
        changed = [dict(record, em=1 - record["em"]) if record["pos"] in (7, 300) else record for record in merged]
        changed[11] = dict(changed[11], response_tokens=1)
        check = sh.records_equal(whole, changed)
        self.assertEqual((check["identical"], check["different"], check["em_different"]), (False, 3, 2))
        self.assertEqual([item["pos"] for item in check["examples"]], [7, 11, 300])
        self.assertFalse(sh.records_equal(whole, merged[:-1])["identical"])
        for broken in ([parts[0][:-1], parts[1]], [parts[0], parts[1] + [dict(parts[1][0])]]):
            with self.assertRaises(sh.Failure):
                sh.merge_records(broken, positions)
        with self.assertRaises(sh.Failure):
            sh.merge_records(parts, [positions[0], positions[0][:256]])  # a row twice, another missing

    def test_gate_memory(self):
        gpus = [{"memory_total_mib": 81559, "memory_used_mib": 57000}, {"memory_total_mib": 81559,
                                                                         "memory_used_mib": 66000}]
        held = [18000 + 11600, 18000 + 11600]   # per process: its weights (both copies) and its cache
        ok = sh.gate_memory(gpus[:1], 70000, held)
        self.assertEqual((ok["ok"], ok["need_mib"], ok["predicted_free_mib"], ok["free_mib"]),
                         (True, 4096, 10800, [24559]))
        self.assertFalse(sh.gate_memory(gpus[:1], 63000, held)["ok"])          # the predicted peak leaves 3800 MiB
        self.assertFalse(sh.gate_memory(gpus, 70000, held, reserve_gib=8.0)["ok"])   # the second GPU has 15.2 GiB
        self.assertTrue(sh.gate_memory(gpus, 70000, held, reserve_gib=5.0)["ok"])
        self.assertFalse(sh.gate_memory([], 70000, held)["ok"])
        self.assertFalse(sh.gate_memory(gpus[:1], None, held)["ok"])
        self.assertFalse(sh.gate_memory(gpus[:1], 70000, [held[0], None])["ok"])
        self.assertFalse(sh.gate_memory(gpus[:1], 70000, [])["ok"])
        self.assertFalse(sh.gate_memory([{"memory_total_mib": 81559, "memory_used_mib": None}], 70000, held)["ok"])
        self.assertEqual(sh.min_free_mib(gpus), 15559)
        self.assertIsNone(sh.min_free_mib(gpus + [{"memory_total_mib": 81559, "memory_used_mib": None}]))
        self.assertIsNone(sh.min_free_mib([]))

    def test_cache_that_cannot_change_the_schedule(self):
        """One engine gets 64 of the 256 rows of a batch; a sequence is at most 4096 + 500 tokens, 288 blocks of 16
        tokens, and the engine wants one more block free before it appends."""
        needed = sh.blocks_needed(256, 4, 4596)
        self.assertEqual(needed, 64 * 289)
        self.assertEqual(sh.blocks_needed(1, 4, 4596), 289)       # the one-row last batch
        self.assertEqual(sh.blocks_needed(257, 4, 4096), 65 * 257)
        self.assertTrue(sh.blocks_enough(18682, needed))          # 18682 - 186 kept free = 18496
        self.assertFalse(sh.blocks_enough(18681, needed))
        self.assertFalse(sh.blocks_enough(None, needed))
        self.assertTrue(sh.blocks_enough(sh.blocks_for(needed), needed))
        self.assertEqual(sh.blocks_for(needed), 20552)
        qwen3b = {"num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2, "hidden_size": 2048}
        self.assertEqual(sh.block_bytes(qwen3b), 589824)          # 0.5625 MiB
        self.assertEqual(sh.block_bytes({"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 64}),
                         2 * 2 * 4 * 16 * 16 * 2)                 # no grouped heads: every head has its own
        lines = ["(WorkerDict pid=7) INFO 12-23 spmd_gpu_executor.py:140] # GPU blocks: 20110, # CPU blocks: 0\n",
                 "(WorkerDict pid=8) INFO 12-23 spmd_gpu_executor.py:140] # GPU blocks: 20100, # CPU blocks: 0\n"]
        self.assertEqual(sh.parse_blocks(lines), 20100)
        self.assertIsNone(sh.parse_blocks(["# CPU blocks: 0\n"]))

    def test_auto_fraction(self):
        """The engine takes fraction x (free memory once the process holds its weights)."""
        target = sh.blocks_for(sh.blocks_needed(256, 4, 4596)) * 0.5625      # 11560.5 MiB
        first = sh.auto_fraction(70000, 20480, target)
        self.assertAlmostEqual(first, 0.2335)
        got = int(first * (70000 - 18300) / 0.5625)                          # the process held 18300 MiB, not 20480
        self.assertTrue(sh.blocks_enough(got, sh.blocks_needed(256, 4, 4596)))
        seen = sh.observed_footprint(70000, got, first, 0.5625)
        self.assertAlmostEqual(seen, 18300, delta=3)
        second = sh.auto_fraction(70000 - 18300 + 5900 - got * 0.5625, seen + 512, target)
        self.assertTrue(0.3 < second < 0.5)
        for free, footprint in ((20000, 20480), (30000, 20480), (None, 20480)):
            with self.assertRaises(sh.Failure):
                sh.auto_fraction(free, footprint, target)

    def test_ready_event(self):
        self.assertTrue(sh.has_event(['{"event": "process"}\n', '{"event": "ready", "time": 1.5}\n']))
        self.assertFalse(sh.has_event(['{"event": "process"}\n', '{"event": "ready", "time": 1.5}']))  # half written
        self.assertFalse(sh.has_event(['{"event": "gate"}\n']))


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

            with tempfile.TemporaryDirectory() as scratch, mock.patch.object(dr.subprocess, "run", fake):
                out = dr.stage_template(config(scratch), Path(scratch))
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


class Profile(unittest.TestCase):
    """launch_profile, evaluation and stage_profile with every trainer process replaced by a stand-in that is ready
    at once and writes its shard's records when the gate opens (or at once without a gate)."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.out = Path(self.scratch.name)
        self.rows = test_rows()
        self.test = {"rows": ROWS, "order_sha256": dgr_panels.order_digest(self.rows)}
        self.panels = {"ALL": {source: [row for row in range(ROWS) if self.rows[row][0] == source]
                               for source in SOURCES}}
        self.panels["S"] = {source: rows[::2] for source, rows in self.panels["ALL"].items()}
        self.records = official_records()
        self.behaviour, self.started, self.stopped, self.free_mib = {}, [], [], 70000
        self.shard_rows = {}
        case = self

        class Process:
            pid = 0

            def __init__(self, command, **kwargs):
                assert kwargs["start_new_session"] and kwargs["cwd"] == "/sr1"
                with open(command[-1], encoding="ascii") as stream:
                    self.settings = json.load(stream)
                self.dir, self.code = Path(self.settings["run_dir"]), None
                self.mode = case.behaviour.get(self.settings["run"], "ok")
                case.started.append(self.settings)
                assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
                # the engine: its cache is fraction x (memory free once the process holds its 18000 MiB of weights);
                # the bf16 copy (5900 MiB) leaves the GPU again when the engine is built
                fraction = self.settings["engineering"]["gpu_memory_utilization"]
                blocks = 15000 if self.mode == "small_cache" else int(fraction * (case.free_mib - 18000) / 0.5625)
                if self.mode != "no_blocks_line":
                    kwargs["stdout"].write(f"(WorkerDict pid=7) INFO spmd_gpu_executor.py:140] # GPU blocks: "
                                           f"{blocks}, # CPU blocks: 0\n")
                    kwargs["stdout"].flush()
                self.held = int(18000 - 5900 + blocks * 0.5625)
                case.free_mib -= self.held
                events = [{"event": "process", "verl_file": "/sr1/verl/__init__.py"}]
                if self.mode != "never_ready":
                    events.append({"event": "ready", "time": 1.0})
                self.write_events(events, "w")

            def write_events(self, events, mode):
                with open(self.dir / "events.jsonl", mode, encoding="ascii") as stream:
                    stream.writelines(json.dumps(event, sort_keys=True) + "\n" for event in events)

            def poll(self):
                gate = self.settings.get("start_gate")
                if self.code is None and self.mode != "never_ready" and (gate is None or os.path.exists(gate)):
                    self.finish()
                return self.code

            def release(self):
                case.free_mib, self.held = case.free_mib + self.held, 0

            def finish(self):
                self.release()
                if self.mode == "crash":
                    self.code = 1
                    return
                rows = case.shard_rows[self.settings["val_files"]]
                records = [dict(case.records[row], pos=local) for local, row in enumerate(rows)]
                if self.mode == "one_answer_differs":
                    records[3] = dict(records[3], answer="another")
                (self.dir / "val").mkdir()
                (self.dir / "val" / "val_1.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records), encoding="ascii")
                (self.dir / "val" / "val_1.summary.json").write_text(
                    json.dumps({"consistent": self.mode != "inconsistent", "mismatch": [],
                                "means": {"nq": 0.3}}), encoding="ascii")
                (self.dir / "fit_done.json").write_text("{}", encoding="ascii")
                self.write_events([{"event": "validation", "seconds": 12.5}], "a")
                with open(self.dir / "train.log", "a", encoding="utf-8") as log:
                    log.write("validation generation end\n" + (PREEMPT_LINE if self.mode == "preempt" else ""))
                self.code = 0

        def shard_files(cfg, test, shards):
            positions = sh.plan(test["rows"], shards)
            items = []
            for number, rows in enumerate(positions):
                path = cfg.test_files if shards == 1 else f"/shards/{shards}/shard-{number}.parquet"
                self.shard_rows[path] = rows
                items.append({"file": path, "rows": len(rows),
                              "order_sha256": dgr_panels.order_digest([self.rows[row] for row in rows])})
            return items, positions

        def official_launch(cfg, settings):
            self.started.append(settings)
            run_dir = Path(settings["run_dir"])
            if run_dir.exists():
                run_dir.rename(run_dir.with_name(run_dir.name + ".failed-x"))
            (run_dir / "val").mkdir(parents=True)
            (run_dir / "val" / "val_1.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in self.records), encoding="ascii")
            (run_dir / "val" / "val_1.summary.json").write_text(json.dumps({"consistent": True, "mismatch": []}))
            dr.write_json(run_dir / "run_done.json", {"settings": settings, "seconds": 100.0})
            return run_dir

        self.official_launch = official_launch
        patches = [mock.patch.object(dr.subprocess, "Popen", Process),
                   mock.patch.object(dr, "require_reviewed_tree", lambda cfg: None),
                   mock.patch.object(dr, "shard_files", shard_files),
                   mock.patch.object(dr, "ResourceSampler", Sampler),
                   mock.patch.object(dr, "stop_processes", lambda processes: self.stopped.append(len(processes)) or [
                       process.release() for process in processes]),
                   mock.patch.object(dr, "gpu_facts", lambda: {"ok": True, "gpus": [
                       {"index": 0, "memory_total_mib": 81559, "memory_used_mib": 81559 - self.free_mib}]}),
                   mock.patch.object(dr, "launch", official_launch),
                   mock.patch.object(dr, "cache_block_mib", lambda model: 0.5625),
                   mock.patch("sys.stdout", io.StringIO())]
        self.stack = contextlib.ExitStack()
        for patch in patches:
            self.stack.enter_context(patch)
        self.two, self.one = sh.candidates(2, "auto", 0.55)

    def tearDown(self):
        self.stack.close()
        self.scratch.cleanup()

    def read(self, run_dir):
        return dr.read_records(run_dir / "val" / "val_1.jsonl", ROWS, self.test["order_sha256"])[1]

    def test_two_processes_share_the_gpus_and_merge(self):
        cfg = config(self.out)
        run_dir = dr.launch_profile(cfg, "eval-x", "/models/X", self.two, self.test)
        self.assertEqual(self.read(run_dir), self.records)
        first, second = self.started
        self.assertEqual([one["run"] for one in self.started], ["eval-x.s0", "eval-x.s1"])
        # 70000 MiB free, 20480 assumed for the weights: 11560.5 / 49520; then 45759 free and 18000.5 + 512 seen
        self.assertEqual([one["engineering"]["gpu_memory_utilization"] for one in self.started], [0.2335, 0.4244])
        self.assertEqual([one["engineering"]["param_offload"] for one in self.started], [False, False])
        self.assertEqual((first["val_batch_size"], first["n_gpus"], first["mode"]), (256, 4, "eval"))
        self.assertEqual(first["start_gate"], second["start_gate"])
        self.assertTrue(Path(first["start_gate"]).is_file())
        self.assertEqual(first["run_dir"], str(run_dir / "shards" / "0"))
        done = json.loads((run_dir / "run_done.json").read_text())
        self.assertEqual(done["settings"]["profile"], self.two)
        self.assertEqual(done["settings"]["val_files"], "/data/test.parquet")
        self.assertEqual([item["rows"] for item in done["shards"]], [344, 256])
        self.assertEqual(done["shards"][0]["validation_seconds"], 12.5)
        self.assertEqual([item["cache_blocks"] for item in done["shards"]], [21585, 20943])
        self.assertEqual([item["gpu_memory_utilization"] for item in done["shards"]], [0.2335, 0.4244])
        self.assertTrue(done["memory"]["gate"]["ok"])
        self.assertEqual(len(done["memory"]["ready_mib"]), 2)
        cache = done["memory"]["cache"]
        self.assertEqual((cache["blocks_needed"], cache["target_mib"]), (18496, 11560.5))
        self.assertEqual([item["blocks"] for item in cache["processes"]], [21585, 20943])
        self.assertAlmostEqual(cache["processes"][0]["footprint_mib"], 18000, delta=3)
        self.assertEqual(cache["processes"][1]["footprint_assumed_mib"], cache["processes"][0]["footprint_mib"] + 512)
        gate_check = done["memory"]["gate"]  # 70000 - 2 x (18000 of weights + its cache), 2 x 2 GiB to spare
        self.assertEqual((gate_check["need_mib"], gate_check["free_mib"]), (4096, [21879]))
        self.assertAlmostEqual(gate_check["predicted_free_mib"], 70000 - 36000 - (21585 + 20943) * 0.5625, delta=5)
        summary = json.loads((run_dir / "val" / "val_1.summary.json").read_text())
        self.assertNotIn("means", summary)  # per-shard means cover TEST-C rows and stay in the shard directories
        self.assertEqual(len(dr.read_lines(run_dir / "events.jsonl")), 6)
        self.assertIn("==== eval-x.s1 ====", (run_dir / "train.log").read_text())
        self.assertEqual(self.stopped, [])
        dr.launch_profile(cfg, "eval-x", "/models/X", self.two, self.test)  # finished: reused
        self.assertEqual(len(self.started), 2)
        dr.launch_profile(cfg, "eval-x", "/models/X", self.one, self.test)  # another profile: not the same run
        self.assertEqual(len(self.started), 3)

    def test_one_process_keeps_the_weights_and_needs_no_gate(self):
        run_dir = dr.launch_profile(config(self.out), "eval-x", "/models/X", self.one, self.test)
        self.assertEqual(self.read(run_dir), self.records)
        (only,) = self.started
        self.assertNotIn("start_gate", only)
        self.assertEqual((only["val_files"], only["engineering"]["gpu_memory_utilization"],
                          only["engineering"]["param_offload"]), ("/data/test.parquet", 0.55, False))
        done = json.loads((run_dir / "run_done.json").read_text())
        self.assertEqual({"gate", "cache"} & set(done["memory"]), set())  # the official engine settings: no check
        self.assertEqual(done["shards"][0]["cache_blocks"], int(0.55 * 52000 / 0.5625))

    def test_attempts_that_cannot_be_used(self):
        cases = {"crash": ("eval-x.s1", "exit codes"), "preempt": ("eval-x.s0", "preempted"),
                 "never_ready": ("eval-x.s0", "not ready"), "inconsistent": ("eval-x.s1", "differs from verl")}
        for mode, (run, text) in cases.items():
            self.behaviour = {run: mode}
            before = len(self.stopped)
            with self.assertRaisesRegex(sh.Failure, text):
                dr.launch_profile(config(self.out), "eval-x", "/models/X", self.two, self.test)
            run_dir = self.out / "runs" / "eval-x"
            self.assertFalse((run_dir / "run_done.json").exists(), mode)
            self.assertIn(text, json.loads((run_dir / "profile_failed.json").read_text())["reason"])
            self.assertTrue((run_dir / "train.log").is_file())
            self.assertEqual(len(self.stopped) - before, 1 if mode in ("crash", "never_ready") else 0, mode)
            self.free_mib = 70000
        cases = {"small_cache": ("eval-x.s1", "a cache of 15000 blocks, 18496 are needed", 2),
                 "no_blocks_line": ("eval-x.s0", "a cache of None blocks", 1)}
        for mode, (run, text, running) in cases.items():  # stopped before anything validates
            self.behaviour = {run: mode}
            with self.assertRaisesRegex(sh.Failure, text):
                dr.launch_profile(config(self.out), "eval-x", "/models/X", self.two, self.test)
            self.assertFalse((self.out / "runs" / "eval-x" / "gate").exists(), mode)
            self.assertEqual(self.stopped[-1], running, mode)
            self.free_mib = 70000
        self.behaviour = {}
        fixed = {"shards": 2, "memory": [0.17, 0.33], "keep_weights": True}  # 0.17 x 52000 MiB: 15715 blocks
        with self.assertRaisesRegex(sh.Failure, "a cache of 15715 blocks"):
            dr.launch_profile(config(self.out), "eval-x", "/models/X", fixed, self.test)
        self.free_mib = 62000  # both caches fit; with both copies of the weights the peak leaves under 2 x 2 GiB
        with self.assertRaisesRegex(sh.Failure, "not enough free GPU memory"):
            dr.launch_profile(config(self.out), "eval-x", "/models/X", self.two, self.test)
        self.assertFalse((self.out / "runs" / "eval-x" / "gate").exists())  # nothing started validating
        self.assertEqual(self.stopped[-1], 2)
        self.free_mib = 30000  # not even the first cache
        with self.assertRaisesRegex(sh.Failure, "no room for a cache"):
            dr.launch_profile(config(self.out), "eval-x", "/models/X", self.two, self.test)
        self.assertEqual(self.stopped[-1], 0)
        self.free_mib = 70000
        run_dir = dr.launch_profile(config(self.out), "eval-x", "/models/X", self.two, self.test)
        self.assertEqual(self.read(run_dir), self.records)  # the failed attempts were moved aside
        self.assertEqual(len(list((self.out / "runs").glob("eval-x.failed-*"))) >= 1, True)

    def accept(self, profile):
        dr.write_json(self.out / dr.PROFILE_FILE, {"decided": True, "accepted": profile, "candidates": [profile]})

    def test_evaluation_uses_the_accepted_profile_and_falls_back(self):
        cfg = config(self.out)
        out = dr.evaluation(cfg, "eval-a", "/models/A", 256, self.test, self.panels)  # nothing accepted: official
        self.assertEqual([one["run"] for one in self.started], ["eval-a"])
        self.assertEqual(out["em"], [record["em"] for record in self.records])
        self.accept(self.two)
        again = dr.evaluation(cfg, "eval-a", "/models/A", 256, self.test, self.panels)  # the finished run is kept
        self.assertEqual((len(self.started), again["em"] == out["em"]), (1, True))
        under = dr.evaluation(cfg, "eval-b", "/models/B", 256, self.test, self.panels)
        self.assertEqual([one["run"] for one in self.started[1:]], ["eval-b.s0", "eval-b.s1"])
        self.assertEqual((under["em"], under["S"]), (out["em"], out["S"]))
        dr.evaluation(cfg, "eval-b", "/models/B", 256, self.test, self.panels)  # reused under the profile
        self.assertEqual(len(self.started), 3)
        self.accept(None)
        dr.evaluation(cfg, "eval-b", "/models/B", 256, self.test, self.panels)  # still reused: same official settings
        self.assertEqual(len(self.started), 3)
        self.accept(self.two)
        dr.evaluation(cfg, "eval-c", "/models/7B", 256, self.test, self.panels, equivalent=False)
        dr.evaluation(cfg, "eval-d", "/models/D", 1024, self.test, self.panels)  # not the official batch
        self.assertEqual([one["run"] for one in self.started[3:]], ["eval-c", "eval-d"])
        self.behaviour = {"eval-e.s1": "crash"}
        fallback = dr.evaluation(cfg, "eval-e", "/models/E", 256, self.test, self.panels)
        self.assertEqual([one["run"] for one in self.started[5:]], ["eval-e.s0", "eval-e.s1", "eval-e"])
        self.assertEqual(fallback["em"], out["em"])
        done = json.loads((self.out / "runs" / "eval-e" / "run_done.json").read_text())
        self.assertNotIn("profile", done["settings"])

    def test_fallbacks_are_kept_and_a_profile_can_be_left(self):
        cfg = config(self.out)
        state = dr.stage_profile(cfg, self.out, self.test, self.panels, self.official(cfg))
        self.assertEqual((state["accepted"], state["fallbacks"]), (self.two, []))
        self.behaviour = {"eval-e.s1": "crash"}
        dr.evaluation(cfg, "eval-e", "/models/E", 256, self.test, self.panels)
        (noted,) = json.loads((self.out / dr.PROFILE_FILE).read_text())["fallbacks"]  # where the bundle carries it
        self.assertEqual(noted["run"], "eval-e")
        self.assertIn("exit codes", noted["reason"])
        self.behaviour = {}
        none = config(self.out, profiles=[])  # --eval-shards 0 on a later command: the accepted profile is left
        self.assertEqual((dr.accepted_profile(self.out), dr.usable_profile(none)), (self.two, None))
        dr.evaluation(none, "eval-f", "/models/F", 256, self.test, self.panels)
        self.assertEqual(self.started[-1]["run"], "eval-f")
        single = config(self.out, profiles=[self.one])  # and so it is when the call lists other candidates only
        dr.evaluation(single, "eval-g", "/models/G", 256, self.test, self.panels)
        self.assertEqual(self.started[-1]["run"], "eval-g")
        dr.evaluation(none, "eval-e", "/models/E", 256, self.test, self.panels)  # what is finished is reused
        self.assertEqual(self.started[-1]["run"], "eval-g")
        state = dr.stage_profile(none, self.out, self.test, self.panels, {"run": "eval-init-b256"})
        self.assertEqual((state["accepted"], [item["run"] for item in state["fallbacks"]]), (None, ["eval-e"]))

    def test_failed_attempt_is_returned(self):
        self.behaviour = {"eval-init-profile1.s0": "crash"}
        with self.assertRaises(sh.Failure):
            dr.launch_profile(config(self.out), "eval-init-profile1", "/models/INIT", self.two, self.test)
        with mock.patch.object(dr, "git_head", lambda: "0" * 40):
            files, _ = dr.bundle(self.out, "dgr_g0a", "PASS", None, [], dr.run_names(self.out, ("eval-",)))
        _, sections = parse(Path(files[0]).read_text(encoding="ascii"))
        names = [section["path"] for section in sections]
        self.assertEqual(names, ["eval-init-profile1_profile_failed.json", "eval-init-profile1_train_log_tail.txt"])
        failed = json.loads(sections[0]["content"].decode("ascii"))
        self.assertIn("exit codes", failed["reason"])
        self.assertEqual(failed["memory"]["cache"]["blocks_needed"], 18496)

    def official(self, cfg):
        settings = dr.run_settings(cfg, "eval-init-b256", "eval", cfg.models["INIT"], cfg.test_files, 256)
        self.official_launch(cfg, settings)
        self.started.clear()
        return {"run": "eval-init-b256"}

    def test_stage_accepts_the_first_identical_profile(self):
        cfg = config(self.out)
        state = dr.stage_profile(cfg, self.out, self.test, self.panels, self.official(cfg))
        self.assertEqual((state["decided"], state["accepted"]), (True, self.two))
        (tried,) = state["tried"]
        self.assertEqual((tried["run"], tried["check"]["identical"], tried["official_seconds"]),
                         ("eval-init-profile1", True, 100.0))
        self.assertEqual(dr.accepted_profile(self.out), self.two)
        self.assertTrue((self.out / "runs" / "eval-init-profile1" / "run.json").is_file())
        count = len(self.started)
        self.assertEqual(dr.stage_profile(cfg, self.out, self.test, self.panels, {"run": "eval-init-b256"}), state)
        self.assertEqual(len(self.started), count)  # decided once
        fewer = config(self.out, profiles=sh.candidates(1, "", 0.55))
        self.assertEqual(dr.stage_profile(fewer, self.out, self.test, self.panels,
                                          {"run": "eval-init-b256"})["accepted"], self.one)  # other candidates

    def test_stage_rejects_a_profile_that_changes_one_record(self):
        cfg = config(self.out)
        self.behaviour = {"eval-init-profile1.s1": "one_answer_differs"}
        state = dr.stage_profile(cfg, self.out, self.test, self.panels, self.official(cfg))
        first, second = state["tried"]
        self.assertEqual((first["check"]["identical"], first["check"]["different"], first["check"]["em_different"]),
                         (False, 1, 0))
        self.assertEqual((second["run"], second["check"]["identical"]), ("eval-init-profile2", True))
        self.assertEqual(state["accepted"], self.one)

    def test_stage_without_a_usable_profile(self):
        cfg = config(self.out)
        self.behaviour = {"eval-init-profile1.s0": "crash", "eval-init-profile2.s0": "preempt"}
        state = dr.stage_profile(cfg, self.out, self.test, self.panels, self.official(cfg))
        self.assertEqual((state["decided"], state["accepted"]), (True, None))
        self.assertEqual(["failed" in item for item in state["tried"]], [True, True])
        self.assertIsNone(dr.accepted_profile(self.out))
        dr.evaluation(cfg, "eval-ref1", "/models/REF1", 256, self.test, self.panels)
        self.assertEqual(self.started[-1]["run"], "eval-ref1")  # the official single process


class TrainRun(unittest.TestCase):
    def test_last_checkpoint_is_evaluated_as_a_model_directory(self):
        """3.1: the trainer saves and does not validate; the saved checkpoint goes through `evaluation`, like INIT."""
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            seen = {}
            lines = [{"score_mean": 0.3 + step / 100, "dead_fraction": 0.4, "all_right_groups": 1, "groups": 4,
                      "questions_sha256": f"q{step}"} for step in (1, 2)]

            def launch(cfg, settings):
                seen["train"] = settings
                run = Path(settings["run_dir"])
                (run / "ckpt" / "actor" / "global_step_2").mkdir(parents=True, exist_ok=True)
                dr.write_json(run / "run_done.json", {"settings": settings, "seconds": 500.0})
                return run

            def evaluation(cfg, name, model, val_batch, test, panels, halves=("S",), equivalent=True):
                seen["eval"] = (name, model, val_batch, halves, equivalent)
                dr.write_json(out / "runs" / name / "run_done.json", {"seconds": 90.0})
                return {"run": name, "em": [1, 0], "S": {"M6": 40.0}}

            with mock.patch.object(dr, "launch", launch), mock.patch.object(dr, "evaluation", evaluation), \
                    mock.patch.object(dr, "audit_updates", lambda run, steps: seen.setdefault("audited", steps)), \
                    mock.patch.object(dr, "read_steps", lambda run: lines), \
                    mock.patch.object(dr, "read_step_log", lambda run: {1: {"timing_s/step": 100.0}}):
                summary = dr.train_run(config(out), "train-b0-s1", 1e-6, 0.001, 1, 2, 256, {}, {})
                self.assertEqual((seen["train"]["mode"], seen["train"]["skip_validation"], seen["audited"]),
                                 ("train", True, 2))
                self.assertEqual(seen["eval"], ("train-b0-s1-eval", str(
                    out / "runs" / "train-b0-s1" / "ckpt" / "actor" / "global_step_2"), 256, ("S",), True))
                self.assertEqual((summary["S"]["M6"], summary["seconds"], summary["eval_seconds"]), (40.0, 500.0, 90.0))
                self.assertEqual((summary["train_em"], summary["step_seconds"], summary["pairing"]),
                                 ([0.31, 0.32], [100.0, None], ["q1", "q2"]))
                lines.pop()
                with self.assertRaisesRegex(dr.Stop, "1 steps logged"):
                    dr.train_run(config(out), "train-b0-s1", 1e-6, 0.001, 1, 2, 256, {}, {})


class Arguments(unittest.TestCase):
    def test_defaults_and_switches(self):
        import argparse

        def parse(extra):
            parser = argparse.ArgumentParser()
            dr.add_common(parser)
            with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": "/w"}):
                return dr.Config(parser.parse_args(extra))

        default = parse([])
        self.assertEqual(default.profiles, [{"shards": 2, "memory": "auto", "keep_weights": True},
                                            {"shards": 1, "memory": [0.55], "keep_weights": True}])
        self.assertEqual(parse(["--eval-shard-memory", "0.23,0.42"]).profiles[0]["memory"], [0.23, 0.42])
        self.assertEqual(default.engineering, {"gpu_memory_utilization": 0.55, "max_num_batched_tokens": 8192,
                                               "ppo_micro_batch_size": 64})  # finished runs stay reusable
        self.assertEqual(str(default.out), "/w/dgr-g0")
        self.assertEqual(parse(["--eval-shards", "0"]).profiles, [])
        self.assertEqual(parse(["--eval-shards", "1"]).profiles, [{"shards": 1, "memory": [0.55],
                                                                  "keep_weights": True}])
        self.assertEqual(parse(["--eval-shards", "3"]).profiles[0], {"shards": 3, "memory": "auto",
                                                                     "keep_weights": True})
        with self.assertRaises(ValueError):
            parse(["--eval-shards", "3", "--eval-shard-memory", "0.2,0.3"])

    def test_code_files_and_protocol(self):
        self.assertIn("work3/dgr_shards.py", dr.CODE_FILES)
        self.assertEqual((dr.PROTOCOL, dr.PROTOCOL_VERSION), ("research/protocols/dgr_p1_v1_1.md", "DGR-P1-v1.1"))
        self.assertEqual(dr.protocol_digest(), dr.PROTOCOL_SHA256)
        v1 = (dr.REPO / "research/protocols/dgr_p1_v1.md").read_bytes()  # the frozen v1 text stays as it was
        import hashlib
        self.assertEqual(hashlib.sha256(v1).hexdigest(),
                         "3b1cd0b6667075737539f7d95e81aa02826a164970ddbb0410ec1bcc4f1509b9")
        text = (dr.REPO / dr.PROTOCOL).read_text(encoding="utf-8")
        for row in dgr_stats.PUBLISHED_ROWS.values():  # the numbers of section 2 are the ones the code compares with
            cells = " | ".join(f"{row['rates'][source]:.1f}" for source in dgr_stats.SOURCES7)
            self.assertIn(f"{cells} | {row['mean7']:.1f} |", text)


if __name__ == "__main__":
    unittest.main()
