"""The sampling module in the orchestrator, with real worker processes on stand-ins (dgr_census_stub). Stage G0-C:
the sampler route, resuming, a failing worker, the verl route when the paths disagree, the smoke check of the
selftest, the check of the retrieval server. Section 2 of protocol v1.2: evaluations by the module and the choice of
the standard evaluation tool."""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TESTS = str(Path(__file__).resolve().parent)
sys.path.insert(0, TESTS)  # not "tests.": another package may own that name

import dgr_census_stub as stub
from dgr_census_fakes import corpus, item
from test_dgr_run import config
from work3 import dgr_census as dc
from work3 import dgr_panels, dgr_run as dr, dgr_stats
from work3.mv_core import write_chunk

SIX = dgr_stats.SOURCES6
PER_SOURCE = 10


def server(url, payload, timeout=0):
    return {"result": [[{"document": {"id": key, "contents": text}, "score": score}
                        for key, text, score in corpus(query)[:payload["topk"]]] for query in payload["queries"]]}


class Base(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)
        rows = list(range(PER_SOURCE * len(SIX)))
        self.items = [item(row=row, source=SIX[row // PER_SOURCE]) for row in rows]
        self.items += [item("trainp", row, ("nq", "hotpotqa")[row % 2]) for row in range(40)]
        # the test set of the stand-in machine: the sixty questions of S-sub in row order
        self.test_items = [dict(one, panel="test") for one in self.items[:len(rows)]]
        test_file = self.out / "test.jsonl"
        write_chunk(test_file, self.test_items)
        self.test = {"ssub_rows": rows[::-1], "smoke_rows": [7, 3, 25, 4, 14, 24, 34, 44, 54, 5], "rows": len(rows),
                     "order_sha256": dgr_panels.order_digest([(one["source"], None, one["index"])
                                                              for one in self.test_items])}
        panel = {source: [row for row in rows if row // PER_SOURCE == k] for k, source in enumerate(SIX)}
        self.panels = {"ALL": panel, "S": panel}
        self.config = config(self.out, python=sys.executable, test_files=str(test_file),
                             census={"chunk": 16, "engine": {"max_num_seqs": 16}, "score_tokens": 64})
        dr.write_json(self.out / "panels" / "train_panels.json", {"trainp_rows": list(range(40))})
        write_chunk(self.out / "g0c" / "items.jsonl", self.items)
        self.r0([int(row % 10 < 4) for row in rows])
        self.launched, self.official_other = [], ()
        for patch in (mock.patch.object(dr, "CENSUS_MODULE", "dgr_census_stub"),
                      mock.patch.dict(os.environ, PYTHONPATH=TESTS),
                      mock.patch.object(dr, "CENSUS_POLL_SECONDS", 0.05),
                      mock.patch.object(dr, "census_retriever", lambda url: {"ok": True}),
                      mock.patch.object(dr, "launch", self.launch),
                      mock.patch.object(dr, "require_selftest", lambda out, census=False: None),
                      mock.patch.object(dr, "require_reviewed_tree", lambda cfg: None),
                      contextlib.redirect_stdout(io.StringIO())):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def r0(self, em):
        dr.write_json(self.out / "runs" / "eval-init-sampler" / "run.json",
                      {"rows": len(em), "em_bitmap": dgr_panels.pack_bits(em)})

    def stage(self):
        return dr.stage_g0c(self.config, self.out, self.test, {"r0_run": "eval-init-sampler", "val_batch": 256},
                            {"pi_dead_train": 0.3})

    def launch(self, cfg, settings):
        """What a verl run leaves behind, taken from the stand-in policy: an evaluation by the official greedy path
        (of S-sub for 4.2, or of the test set) or the learning-rate-0 run of the verl route. The official path
        answers the questions whose rows are in self.official_other the other way."""
        run_dir = Path(settings["run_dir"])
        if dr.finished(settings):
            return run_dir
        self.launched.append(settings)
        greedy, census = settings["mode"] == "eval", settings["val_files"].endswith("greedy.parquet")
        ssub = [one for one in self.items if one["panel"] == "ssub"]
        items = (ssub if census else self.test_items) if greedy else self.items
        jobs = [(position, sample) for position in range(len(items)) for sample in ([-1] if greedy else range(5))]
        records = dc.run_episodes([dc.Episode(items[p], s, stub.CODEC) for p, s in jobs], stub.generate, stub.search)
        lines, val = [], []
        for (position, _), record in zip(jobs, records):
            lines.append({"pos" if greedy else "uid": position if greedy else str(position), "score": record["em"],
                          "ids": [token for _, ids in record["segments"] for token in ids],
                          "runs": [[flag, len(ids)] for flag, ids in record["segments"]]})
            row = dc.evaluation_row(record, position, position if census else items[position]["index"], stub.CODEC)
            if items[position]["row"] in self.official_other:
                row.update(em=1 - row["em"], score=1.0 - row["score"])
            val.append(row)
        if not greedy:  # verl balances the batch, so a question's samples are not adjacent; fillers follow
            lines = lines[::2] + lines[1::2] + [dict(lines[0], uid=str(len(items) + 3))]
            (run_dir / "ckpt" / "actor").mkdir(parents=True)
        target = run_dir / ("val/responses_1.jsonl" if greedy else "responses.jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(json.dumps(line) + "\n" for line in lines))
        if greedy:
            (run_dir / "val" / "val_1.jsonl").write_text("".join(json.dumps(line) + "\n" for line in val))
            dr.write_json(run_dir / "val" / "val_1.summary.json", {"consistent": True, "mismatch": []})
            for rank in range(cfg.n_gpus if settings.get("greedy") else 0):
                dr.write_json(run_dir / f"worker_{rank}.json", {
                    "rank": rank, "greedy": True, "used": {"0|1": 5},
                    "token_ranks": {"first": 50, "other": 0, "unknown": 0}})
        dr.write_json(run_dir / "run_done.json", {"settings": settings, "seconds": 7.0})
        return run_dir

    def expected(self, result):
        """Per ten questions: 4 right (visible), 2 READ, 2 NEAR, 2 MISS. a_vis 4/6, U_QTA 20 x 2/3, rho 1, U_DGA 20."""
        for name, value in (("p_visible", 60.0), ("a_vis", 4 / 6), ("p_wrong_near", 20.0), ("U_QTA", 40 / 3),
                            ("rho_conv", 1.0), ("U_DGA", 20.0)):
            self.assertAlmostEqual(result["bounds"][name], value, msg=name)
        rates = result["base_rates"]["ssub"]["equal_weight"]
        self.assertEqual((rates["dead"], rates["right"]), (60.0, 40.0))
        self.assertAlmostEqual(rates["dead_READ"], 100 / 3)
        self.assertAlmostEqual(rates["searches_mean"], 0.8 * 1 + 0.2 * 4)
        self.assertEqual((result["teacher"]["auc"], result["teacher"]["read_dead_negative"]), (1.0, 1.0))
        self.assertEqual(result["teacher"]["unscored"], 40)  # rows 8 and 9 of each ten never answer
        self.assertEqual((result["premises"]["F1"], result["premises"]["F2"]), (True, True))


class Stage(Base):
    def test_sampler_route_and_reuse(self):
        result = self.stage()
        self.assertEqual((result["verdict"], result["route"], result["path"]["flips"]), ("DONE", "sampler", 0))
        self.assertEqual(set(result["phases"]), {"greedy", "sampled", "score"})
        self.assertEqual(result["phases"]["sampled"]["chunks"], 32)  # 100 questions x 5 = 500 in chunks of 16
        self.assertEqual((result["path"]["reference_run"], result["path"]["r0_run"]),
                         ("census-greedy", "eval-init-sampler"))
        official = self.launched[0]  # 4.2: S-sub by the official greedy path, one single process
        self.assertEqual([(run["run"], run["mode"]) for run in self.launched], [("census-greedy", "eval")])
        self.assertEqual((official["greedy"], official["record_responses"], official["val_batch_size"]),
                         (True, True, 256))
        self.assertNotIn("fast", official)
        self.assertTrue(official["val_files"].endswith("g0c/verl/greedy.parquet"))
        self.assertEqual(result["counts"]["trajectories"], 60 * 6 + 40 * 5)
        self.expected(result)
        rows = json.loads((self.out / "g0c_rows.json").read_text())
        self.assertEqual(rows["ssub"]["wrong_class"][:10], "----RRNNMM")
        examples = json.loads((self.out / "g0c_examples.json").read_text())
        self.assertEqual({entry["class"] for entry in examples}, set(dc.CLASSES))
        self.assertEqual(examples[0]["rank"], 2)
        with mock.patch.object(dr, "census_phase", side_effect=AssertionError("started again")):
            self.assertEqual(self.stage()["key"], result["key"])

    def test_resume_after_a_lost_chunk(self):
        self.stage()
        (self.out / "g0c.json").unlink()
        chunks = sorted((self.out / "g0c").glob("sampled-*/chunks/*.jsonl"))
        kept = chunks[1].stat().st_mtime_ns
        chunks[0].write_text("cut short")
        result = self.stage()
        self.assertEqual(chunks[1].stat().st_mtime_ns, kept)
        self.expected(result)

    def test_failing_worker_stops(self):
        with mock.patch.dict(os.environ, CENSUS_STUB_FAIL="1"):
            with self.assertRaisesRegex(dr.Stop, "phase greedy failed.*engine out of memory"):
                self.stage()
        self.assertIn("engine out of memory", (self.out / "g0c" / "worker_tail.txt").read_text())
        self.assertFalse((self.out / "g0c.json").exists())
        self.assertEqual(self.stage()["verdict"], "DONE")
        self.assertFalse((self.out / "g0c" / "worker_tail.txt").exists())

    def test_stalled_workers_stop(self):
        """Workers that finish no chunk for the time allowed are stopped and the command stops with them, so that
        whatever follows it can run; the next call goes on as usual."""
        started = time.time()  # the limit leaves the stand-in workers time to start and print their first line
        with mock.patch.dict(os.environ, CENSUS_STUB_HANG="1"), mock.patch.object(dr, "CENSUS_STALL_SECONDS", 6.0):
            with self.assertRaisesRegex(dr.Stop, r"phase greedy stalled \(no chunk finished in 6 seconds\).*"
                                                 r"4 chunks missing.*loading the engine"):
                self.stage()
        self.assertLess(time.time() - started, 60)
        self.assertFalse((self.out / "g0c.json").exists())
        self.assertEqual(self.stage()["verdict"], "DONE")

    def test_workers_that_do_not_exit(self):
        """A phase is finished when its chunks are written: workers that stay alive after that do not hold it."""
        started = time.time()
        with mock.patch.dict(os.environ, CENSUS_STUB_LINGER="1"):
            result = self.stage()
        self.assertLess(time.time() - started, 120)
        self.assertEqual(result["verdict"], "DONE")
        self.expected(result)

    def test_stall_limit_can_be_turned_off(self):
        self.config.census["stall_seconds"] = 0
        with mock.patch.object(dr, "CENSUS_STALL_SECONDS", 0.0):
            self.assertEqual(self.stage()["verdict"], "DONE")

    def test_misplaced_positions_stop(self):
        """The technical check comes before the readings: a census whose scoring positions fail it leaves no rate,
        bound or premise behind (nor those of an earlier census), and is worked out again at the next call."""
        earlier = self.stage()
        dr.write_json(self.out / "g0c.json", dict(earlier, key="other code"))  # as after a change of the census code
        with mock.patch.object(dc, "POSITION_AGREEMENT_MIN", 1.01):
            with self.assertRaisesRegex(dr.Stop, "do not line up"):
                self.stage()
        left = json.loads((self.out / "g0c.json").read_text())
        self.assertEqual((left["verdict"], left["position_check"]["ok"], left["route"]), ("STOP", False, "sampler"))
        self.assertEqual(set(left), {"key", "path", "route", "retriever", "position_check", "counts", "phases",
                                     "verdict", "readings", "finished_utc"})
        self.assertFalse((self.out / "g0c_rows.json").exists() or (self.out / "g0c_examples.json").exists())
        result = self.stage()
        self.assertEqual(result["verdict"], "DONE")
        self.expected(result)

    def test_wrong_questions_stop(self):
        self.test["ssub_rows"] = self.test["ssub_rows"][1:]
        with self.assertRaisesRegex(dr.Stop, "panels of 1.3"):
            self.stage()


class VerlRoute(Base):
    def test_route(self):
        """4.2 (v1.2): the module against the official greedy path on S-sub. The rebuilt greedy trajectories are
        those of the official path, whose responses the stand-in takes from the same policy."""
        self.official_other = set(range(4, 60, 10))  # one question in ten differs: 10% > 3.0%
        self.r0([int(row % 10 < 5) for row in range(60)])
        audited = []
        with mock.patch.object(dr, "audit_updates", lambda run_dir, steps: audited.append((run_dir.name, steps))):
            result = self.stage()
        self.assertEqual((result["route"], result["path"]["flips"], result["path_verl"]["flips"]), ("verl", 6, 6))
        self.assertEqual(set(result["phases"]), {"greedy", "replay", "score"})
        self.expected(result)
        greedy, sampled = self.launched
        self.assertEqual((greedy["mode"], greedy["record_responses"], greedy["greedy"]), ("eval", True, True))
        self.assertNotIn("greedy", sampled)  # the learning-rate-0 run samples
        self.assertEqual((sampled["mode"], sampled["lr"], sampled["steps"], sampled["skip_validation"]),
                         ("dryrun", 0.0, 1, True))
        self.assertTrue(sampled["train_files"].endswith("g0c/verl/train.parquet"))
        self.assertEqual(audited, [("census-sample", 1)])
        self.assertFalse((self.out / "runs" / "census-sample" / "ckpt").exists())


class Smoke(Base):
    def test_smoke(self):
        """The selftest: the module evaluates the questions of the smoke evaluation and is held against the records
        of the official greedy path, then the census path runs on them."""
        smoke = [dict(self.items[row], panel="smoke") for row in self.test["smoke_rows"]]
        write_chunk(self.out / "g0c" / "smoke.jsonl", smoke + self.items[60:76])
        subset = {"rows": len(smoke), "order_sha256": dgr_panels.order_digest([(one["source"], None, one["index"])
                                                                               for one in smoke])}
        records = dc.run_episodes([dc.Episode(one, -1, stub.CODEC) for one in smoke], stub.generate, stub.search)
        val = self.out / "runs" / dr.SMOKE_RUN / "val" / "val_1.jsonl"
        val.parent.mkdir(parents=True)
        lines = [dc.evaluation_row(record, k, one["index"], stub.CODEC)
                 for k, (one, record) in enumerate(zip(smoke, records))]
        lines[0].update(em=1, score=1.0, answer="Paris")
        val.write_text("".join(json.dumps(line) + "\n" for line in reversed(lines)))
        result = dr.stage_census_smoke(self.config, self.out, self.test, subset)
        self.assertEqual((result["questions"], result["flips"], result["same_answer"], result["same_length"]),
                         (10, 1, 9, 10))
        self.assertEqual((result["position_check"]["agreement"], result["teacher_rows"]), (1.0, 5 * 14))
        self.assertNotIn("bounds", json.dumps(result))
        check = result["evaluation"]
        self.assertEqual((check["rows"], check["identical"], check["different"], check["em_different"]),
                         (10, False, 1, 1))
        self.assertEqual((check["run"], check["reference"]), ("smoke-init-sampler", "smoke-init-greedy"))
        done = dr.read_json(self.out / "runs" / "smoke-init-sampler" / "run_done.json")
        self.assertEqual((done["settings"]["tool"], done["settings"]["questions"], done["settings"]["chunk"]),
                         ("sampler", 10, 16))
        self.assertEqual(self.launched, [])  # no verl run: the official records are those of the smoke evaluation


class SamplerEvaluation(Base):
    """Section 2 (v1.2): a model directory on the whole test set by the sampling module."""

    def evaluate(self, name="eval-x", model="/models/X"):
        return dr.evaluations(self.config, [(name, model)], 256, self.test, self.panels, ("ALL", "S"),
                              tool="sampler")[name]

    def timeline(self):
        lines = [json.loads(line) for line in dr.read_lines(self.out / dr.TIMELINE_FILE)]
        return [(line["run"], line.get("level")) for line in lines if line["event"] == "run_start"]

    def test_records_and_reuse(self):
        found = self.evaluate()
        self.assertEqual(found["em"], [int(row % 10 < 4) for row in range(60)])
        self.assertEqual((found["rows"], found["ALL"]["M6"], found["no_answer"]), (60, 40.0, 12))
        run_dir = self.out / "runs" / "eval-x"
        records = [json.loads(line) for line in (run_dir / "val" / "val_1.jsonl").read_text().splitlines()]
        self.assertEqual([record["pos"] for record in records], list(range(60)))
        self.assertEqual(set(records[0]), {"pos", "source", "index", "score", "em", "answer", "searches",
                                           "response_tokens"})  # the keys of the official recorder
        self.assertEqual((records[0]["answer"], records[0]["searches"], records[5]["answer"], records[9]["answer"],
                          records[9]["searches"]), ("Paris", 1, "Rome", None, 5))
        done = dr.read_json(run_dir / "run_done.json")
        self.assertEqual((done["settings"]["tool"], done["settings"]["model"], done["settings"]["questions"],
                          done["phase"]["chunks"]), ("sampler", "/models/X", 60, 4))
        self.assertEqual(self.timeline(), [("eval-x", "sampler")])
        items = dr.read_json(self.out / "panels" / "test_items.json")
        self.assertEqual((items["rows"], items["order_sha256"]), (60, self.test["order_sha256"]))
        with mock.patch.object(dr, "census_phase", side_effect=AssertionError("started again")), \
                mock.patch.object(dr, "census_command", side_effect=AssertionError("written again")):
            self.assertEqual(self.evaluate()["em"], found["em"])
        self.assertEqual(self.launched, [])  # the official trainer is not started

    def test_an_interrupted_evaluation_goes_on(self):
        with mock.patch.dict(os.environ, CENSUS_STUB_FAIL="1"):
            with self.assertRaisesRegex(dr.Stop, "eval-x phase sampler failed.*engine out of memory"):
                self.evaluate()
        run_dir = self.out / "runs" / "eval-x"
        self.assertIn("engine out of memory", (run_dir / "worker_tail.txt").read_text())
        self.assertFalse((run_dir / "run_done.json").exists() or (run_dir / "val").exists())
        kept = {chunk.name: chunk.stat().st_mtime_ns for chunk in run_dir.glob("sampler-*/chunks/*.jsonl")}
        self.assertTrue(kept)
        self.assertEqual(self.evaluate()["rows"], 60)
        again = {chunk.name: chunk.stat().st_mtime_ns for chunk in run_dir.glob("sampler-*/chunks/*.jsonl")}
        self.assertEqual({name: again[name] for name in kept}, kept)  # finished chunks are not played again
        self.assertEqual(len(list((self.out / "runs").glob("eval-x.failed-*"))), 0)

    def test_another_model_or_tool_under_the_name(self):
        self.evaluate()
        self.evaluate(model="/models/Y")
        self.assertEqual(len(list((self.out / "runs").glob("eval-x.failed-*"))), 1)
        self.assertEqual(dr.read_json(self.out / "runs" / "eval-x" / "run_done.json")["settings"]["model"],
                         "/models/Y")

    def test_questions_of_another_test_set_stop(self):
        self.test["order_sha256"] = "0" * 64
        with self.assertRaisesRegex(dr.Stop, "not the rows of the test set"):
            self.evaluate()

    def test_the_options_of_the_choice_are_kept(self):
        """What decides which sequences are computed together stays as it was when the tool was chosen."""
        self.evaluate()
        dr.write_json(self.out / dr.TOOL_FILE, {"decided": True, "tool": "sampler", "r0_run": "eval-x",
                                                "sampler_options": dr.sampler_options(self.config)})
        self.config.census = dict(self.config.census, chunk=7, engine={"max_num_seqs": 7})
        with mock.patch.object(dr, "census_phase", side_effect=AssertionError("started again")):
            dr.evaluations(self.config, [("eval-x", "/models/X")], 256, self.test, self.panels)  # the standard tool
        settings = dr.sampler_settings(self.config, "eval-y", "/models/Y", self.out / "test.jsonl", 60)
        self.assertEqual((settings["chunk"], settings["engine"]), (16, {"max_num_seqs": 16}))


class ToolChoice(Base):
    """Section 2 (v1.2): the standard evaluation tool is chosen on INIT alone, and R0 comes with the choice."""

    def choose(self):
        return dr.stage_tool(self.config, self.out, self.test, self.panels)

    def runs(self):
        lines = [json.loads(line) for line in dr.read_lines(self.out / dr.TIMELINE_FILE)]
        return [line["run"] for line in lines if line["event"] == "run_start"]

    def test_the_sampling_module_is_chosen(self):
        state = self.choose()
        self.assertEqual((state["decided"], state["tool"], state["r0_run"]), (True, "sampler", "eval-init-sampler"))
        self.assertEqual((state["path"]["consistent"], state["path"]["flips"], state["path"]["reference_run"]),
                         (True, 0, "census-greedy"))
        self.assertEqual((state["repeat"]["ok"], state["repeat"]["phi"], state["repeat"]["runs"]),
                         (True, 0.0, ["eval-init-sampler", "eval-init-sampler-repeat"]))
        self.assertEqual(state["sampler_options"], {"chunk": 16, "engine": {"max_num_seqs": 16}})
        self.assertEqual(self.runs(), ["eval-init-sampler", "eval-init-sampler-repeat"])
        self.assertEqual([run["run"] for run in self.launched], ["census-greedy"])
        self.assertEqual(dr.standard_tool(self.out), "sampler")
        with mock.patch.object(dr, "census_phase", side_effect=AssertionError("started again")):
            self.assertEqual(self.choose(), state)  # decided once
        self.config.census = dict(self.config.census, chunk=9)  # another command line later
        result = self.stage()  # G0-C reads 4.2 from the chunks of the choice and samples the rest
        self.assertEqual((result["route"], result["path"]["flips"]), ("sampler", 0))
        self.assertEqual(len(list((self.out / "g0c").glob("greedy-*"))), 1)

    def test_the_paths_disagree(self):
        self.official_other = set(range(4, 60, 10))
        state = self.choose()
        self.assertEqual((state["tool"], state["r0_run"], state["sampler_rejected"]),
                         ("verl", "eval-init-verl", "4.2 does not hold on S-sub"))
        self.assertEqual((state["path"]["consistent"], state["path"]["flips"]), (False, 6))
        # no equivalent profile (no candidates here): the single process is repeated
        self.assertEqual([run["run"] for run in self.launched],
                         ["census-greedy", "eval-init-verl", "eval-init-verl-repeat"])
        self.assertEqual([run.get("greedy") for run in self.launched], [True, True, True])
        self.assertEqual((state["repeat"]["ok"], state["repeat"]["runs"]),
                         (True, ["eval-init-verl", "eval-init-verl-repeat"]))
        self.assertEqual(self.runs(), [])  # the module evaluated nothing
        self.assertEqual(dr.read_json(self.out / dr.PROFILE_FILE)["accepted"], None)

    def test_the_module_does_not_repeat_itself(self):
        with mock.patch.dict(os.environ, CENSUS_STUB_OTHER="eval-init-sampler-repeat"):
            state = self.choose()
        self.assertEqual((state["tool"], state["sampler_rejected"]),
                         ("verl", "its two evaluations of INIT differ (phi > 1.0%)"))
        self.assertEqual((state["repeat"]["runs"], state["r0_run"]),
                         (["eval-init-verl", "eval-init-verl-repeat"], "eval-init-verl"))
        self.assertEqual(self.runs(), ["eval-init-sampler", "eval-init-sampler-repeat"])

    def test_the_module_cannot_run(self):
        with mock.patch.object(dr, "sampler_problem", lambda out: "its sample in the selftest did not pass"), \
                mock.patch.object(dr, "census_phase", side_effect=AssertionError("the module was started")):
            state = self.choose()
        self.assertEqual((state["tool"], state["sampler_rejected"]),
                         ("verl", "its sample in the selftest did not pass"))
        self.assertNotIn("path", state)
        self.assertEqual([run["run"] for run in self.launched], ["eval-init-verl", "eval-init-verl-repeat"])

    def test_the_module_fails_on_the_way(self):
        with mock.patch.dict(os.environ, CENSUS_STUB_FAIL="1"):
            state = self.choose()
        self.assertEqual(state["tool"], "verl")
        self.assertRegex(state["sampler_rejected"], "it could not run: G0-C phase greedy failed")
        self.assertEqual([run["run"] for run in self.launched],
                         ["census-greedy", "eval-init-verl", "eval-init-verl-repeat"])

    def test_the_official_path_must_work(self):
        """4.2 needs it, and it is the tool that is left: its failure stops the command and decides nothing."""
        with mock.patch.object(dr, "launch", side_effect=dr.RunFailed("run census-greedy failed")):
            with self.assertRaises(dr.RunFailed):
                self.choose()
        self.assertFalse((self.out / dr.TOOL_FILE).exists())

    def test_an_irreproducible_official_path_stops(self):
        self.official_other = set(range(4, 60, 10))
        real = self.launch

        def launch(cfg, settings):
            self.official_other = {4, 14} if settings["run"].endswith("-repeat") else set(range(4, 60, 10))
            return real(cfg, settings)

        with mock.patch.object(dr, "launch", launch):
            with self.assertRaisesRegex(dr.Stop, "evaluation is not reproducible"):
                self.choose()
        state = dr.read_json(self.out / dr.TOOL_FILE)
        self.assertEqual((state["decided"], state["tool"], state["repeat"]["ok"]), (False, None, False))
        with self.assertRaisesRegex(dr.Stop, "no evaluation tool is chosen yet"):
            dr.standard_tool(self.out)

    def test_nothing_is_decided_before_r0(self):
        real, calls = dr.sampler_evaluation, []

        def interrupted(cfg, name, *rest):
            calls.append(name)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(cfg, name, *rest)

        with mock.patch.object(dr, "sampler_evaluation", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.choose()
        self.assertFalse((self.out / dr.TOOL_FILE).exists())
        state = self.choose()  # the finished evaluation and the chunks of 4.2 are kept
        self.assertEqual((state["tool"], self.runs()), ("sampler", ["eval-init-sampler", "eval-init-sampler-repeat"]))

    def test_later_evaluations_run_the_way_r0_did(self):
        state = self.choose()
        self.assertEqual(state["identity"], dr.evaluation_identity(self.config, "sampler"))
        self.assertNotIn("engine", state["identity"])  # the module's own limits are kept as sampler_options
        self.assertEqual(dr.chosen_tool(self.config), "sampler")
        self.config.engineering = dict(self.config.engineering, gpu_memory_utilization=0.1)
        self.assertEqual(dr.chosen_tool(self.config), "sampler")  # the trainer's engine is not this tool's
        self.config.retriever_url = "http://127.0.0.1:9/retrieve"
        with self.assertRaisesRegex(dr.Stop, "would not evaluate the way R0 was evaluated.*retriever_url changed"):
            dr.chosen_tool(self.config)
        with self.assertRaisesRegex(dr.Stop, "would not evaluate the way R0 was evaluated"):
            dr.evaluations(self.config, [("eval-x", "/m/x")], 256, self.test, self.panels)

    def test_the_official_path_keeps_its_engine_limits(self):
        identity = dr.evaluation_identity(self.config, "verl")
        self.assertEqual(sorted(identity["engine"]), ["gpu_memory_utilization", "max_num_batched_tokens"])
        dr.write_json(self.out / dr.TOOL_FILE, {"decided": True, "tool": "verl", "r0_run": "eval-init-verl",
                                                "identity": identity})
        self.assertEqual(dr.chosen_tool(self.config), "verl")
        self.config.engineering = dict(self.config.engineering, ppo_micro_batch_size=7)  # training only
        self.assertEqual(dr.chosen_tool(self.config), "verl")
        self.config.engineering = dict(self.config.engineering, max_num_batched_tokens=1)
        with self.assertRaisesRegex(dr.Stop, "engine changed since the evaluation tool was chosen"):
            dr.chosen_tool(self.config)


class RetrieverCheck(unittest.TestCase):
    def test_good(self):
        self.assertTrue(dr.census_retriever("u", server)["ok"])

    def test_problems(self):
        def change(function):
            def post(url, payload, timeout=0):
                out = server(url, payload)
                function(out["result"], payload["topk"])
                return out
            return post

        def rising(result, topk):
            result[0][-1]["score"] = 2.0

        def three_only(result, topk):
            del result[0][3:]

        def other_top(result, topk):
            if topk == 3:
                result[1][0]["document"] = {"id": "z", "contents": "z"}

        def no_id(result, topk):
            del result[0][0]["document"]["id"]

        for function in (rising, three_only, other_top, no_id):
            with self.assertRaises(dr.Stop, msg=function.__name__):
                dr.census_retriever("u", change(function))


if __name__ == "__main__":
    unittest.main()
