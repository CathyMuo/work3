"""Stage G0-C of the orchestrator with real worker processes on stand-ins (dgr_census_stub): the sampler route,
resuming, a failing worker, the verl route when the paths disagree, the smoke check of the selftest, the check of the
retrieval server, and the place of the stage in run A."""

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
        self.test = {"ssub_rows": rows[::-1], "smoke_rows": [7, 3, 25, 4, 14, 24, 34, 44, 54, 5]}
        self.config = config(self.out, python=sys.executable, census={"chunk": 16, "engine": {}, "score_tokens": 64})
        dr.write_json(self.out / "panels" / "train_panels.json", {"trainp_rows": list(range(40))})
        write_chunk(self.out / "g0c" / "items.jsonl", self.items)
        self.r0([int(row % 10 < 4) for row in rows])
        for patch in (mock.patch.object(dr, "CENSUS_MODULE", "dgr_census_stub"),
                      mock.patch.dict(os.environ, PYTHONPATH=TESTS),
                      mock.patch.object(dr, "CENSUS_POLL_SECONDS", 0.05),
                      mock.patch.object(dr, "census_retriever", lambda url: {"ok": True}),
                      contextlib.redirect_stdout(io.StringIO())):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def r0(self, em):
        dr.write_json(self.out / "runs" / "eval-init-fast" / "run.json",
                      {"rows": len(em), "em_bitmap": dgr_panels.pack_bits(em)})

    def stage(self):
        return dr.stage_g0c(self.config, self.out, self.test, {"r0_run": "eval-init-fast", "val_batch": 1024},
                            {"pi_dead_train": 0.3})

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
    def launch(self, cfg, settings):
        """What the two verl runs leave behind, taken from the stand-in policy."""
        run_dir = Path(settings["run_dir"])
        self.launched.append(settings)
        greedy = settings["mode"] == "eval"
        items = [one for one in self.items if one["panel"] == "ssub"] if greedy else self.items
        jobs = [(position, sample) for position in range(len(items)) for sample in ([-1] if greedy else range(5))]
        records = dc.run_episodes([dc.Episode(items[p], s, stub.CODEC) for p, s in jobs], stub.generate, stub.search)
        lines, val = [], []
        for (position, _), record in zip(jobs, records):
            lines.append({"pos" if greedy else "uid": position if greedy else str(position), "score": record["em"],
                          "ids": [token for _, ids in record["segments"] for token in ids],
                          "runs": [[flag, len(ids)] for flag, ids in record["segments"]]})
            val.append({"pos": position, "source": record["source"], "index": position, "em": record["em"],
                        "answer": record["answer"], "searches": 1, "response_tokens": 9})
        if not greedy:  # verl balances the batch, so a question's samples are not adjacent; fillers follow
            lines = lines[::2] + lines[1::2] + [dict(lines[0], uid=str(len(items) + 3))]
            (run_dir / "ckpt" / "actor").mkdir(parents=True)
        path = run_dir / ("val/responses_1.jsonl" if greedy else "responses.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        if greedy:
            (run_dir / "val" / "val_1.jsonl").write_text("".join(json.dumps(line) + "\n" for line in val))
            dr.write_json(run_dir / "val" / "val_1.summary.json", {"consistent": True, "mismatch": []})
        return run_dir

    def test_route(self):
        self.r0([int(row % 10 < 5) for row in range(60)])  # one question in ten flips: 10% > 3.0%
        self.launched, audited = [], []
        with mock.patch.object(dr, "launch", self.launch), \
                mock.patch.object(dr, "audit_updates", lambda run_dir, steps: audited.append((run_dir.name, steps))):
            result = self.stage()
        self.assertEqual((result["route"], result["path"]["flips"], result["path_verl"]["flips"]), ("verl", 6, 6))
        self.assertEqual(set(result["phases"]), {"greedy", "replay", "score"})
        self.expected(result)
        greedy, sampled = self.launched
        self.assertEqual((greedy["mode"], greedy["record_responses"]), ("eval", True))
        self.assertEqual((sampled["mode"], sampled["lr"], sampled["steps"], sampled["skip_validation"]),
                         ("dryrun", 0.0, 1, True))
        self.assertTrue(sampled["train_files"].endswith("g0c/verl/train.parquet"))
        self.assertEqual(audited, [("census-sample", 1)])
        self.assertFalse((self.out / "runs" / "census-sample" / "ckpt").exists())


class Smoke(Base):
    def test_smoke(self):
        smoke = [dict(self.items[row], panel="smoke") for row in self.test["smoke_rows"]]
        write_chunk(self.out / "g0c" / "smoke.jsonl", smoke + self.items[60:76])
        records = dc.run_episodes([dc.Episode(one, -1, stub.CODEC) for one in smoke], stub.generate, stub.search)
        val = self.out / "runs" / "smoke-init" / "val" / "val_1.jsonl"
        val.parent.mkdir(parents=True)
        lines = [{"pos": k, "em": r["em"], "answer": r["answer"], "response_tokens": r["response_tokens"]}
                 for k, r in enumerate(records)]
        lines[0].update(em=1, answer="Paris")
        val.write_text("".join(json.dumps(line) + "\n" for line in reversed(lines)))
        result = dr.stage_census_smoke(self.config, self.out, self.test)
        self.assertEqual((result["questions"], result["flips"], result["same_answer"], result["same_length"]),
                         (10, 1, 9, 10))
        self.assertEqual((result["position_check"]["agreement"], result["teacher_rows"]), (1.0, 5 * 14))
        self.assertNotIn("bounds", json.dumps(result))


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
