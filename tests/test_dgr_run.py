"""DGR orchestrator: the offline selftest, the protocol hash, retriever and GPU checks, the per-question record checks,
and the stage logic of G0-R (section 2), the dry run (4.6), G0-B (section 3) and the run-A order (section 8) with the
GPU runs replaced by stand-ins."""

import contextlib
import io
import json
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


def config(out, **changes):
    values = {"models": {key: f"/models/{key}" for key in dr.MODELS}, "val_batch_fast": 1024, "out": Path(out),
              "n_gpus": 4, "train_files": "/data/train.parquet", "test_files": "/data/test.parquet",
              "retriever_url": "http://127.0.0.1:8000/retrieve", "engineering": {}, "gpu_wait": False,
              "python": "python3", "sr1_root": "/sr1"}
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

    def run_g0r(self, vectors):
        def evaluation(cfg, name, model, val_batch, test, panels, halves=("S",)):
            self.calls.append((name, val_batch))
            em = vectors.get(name, self.em)
            out = {"run": name, "rows": len(em), "em": em, "em_bitmap": dgr_panels.pack_bits(em)}
            for half in halves:
                out[half] = dgr_stats.summary(em, panels[half])
            return out

        with mock.patch.object(dr, "evaluation", evaluation):
            return dr.stage_g0r(config(self.scratch.name), Path(self.scratch.name), {}, self.panels)

    def test_fast_batch_adopted(self):
        out = self.run_g0r({})
        self.assertEqual((out["val_batch"], out["r0_run"]), (1024, "eval-init-fast"))
        self.assertEqual(out["reproduction"]["verdict"], "reproduced")
        self.assertEqual([name for name, _ in self.calls],
                         ["eval-init-b256", "eval-init-fast", "eval-ref1", "eval-ref2", "eval-ref3"])
        self.assertEqual(self.calls[-1][1], 1024)

    def test_official_batch_and_repeat(self):
        out = self.run_g0r({"eval-init-fast": flip(self.em, range(0, 7000, 80))})  # 88 flips = 1.26%
        self.assertEqual((out["val_batch"], out["r0_run"]), (256, "eval-init-b256"))
        self.assertTrue(out["repeat_check"]["ok"])
        self.assertEqual(self.calls[2], ("eval-init-b256-repeat", 256))

    def test_irreproducible_evaluation_stops(self):
        with self.assertRaises(dr.Stop):
            self.run_g0r({"eval-init-fast": flip(self.em, range(0, 7000, 80)),
                          "eval-init-b256-repeat": flip(self.em, range(1, 7000, 80))})
        self.assertEqual(json.loads((Path(self.scratch.name) / "g0r.json").read_text())["verdict"], "STOP")

    def test_far_from_published_stops(self):
        low = list(self.em)
        for k in range(7):
            ones = [row for row in self.panel[SOURCES7[k]] if low[row]]
            for row in ones[:40]:  # -4.0 points on every set
                low[row] = 0
        with self.assertRaises(dr.Stop):
            self.run_g0r({"eval-init-b256": low, "eval-init-fast": low})


class DryRun(unittest.TestCase):
    def make_run(self, run_dir, equal=True, tau=(100.0,) * 16):
        run_dir.mkdir(parents=True)
        lines = [{"step": s, "groups": 128, "dead_groups": 32 if s % 2 else 24, "odd_size_groups": 0,
                  "logprob_absdiff_mean": 0.0, "questions": 128, "score_mean": 0.4, "dead_fraction": 0.25,
                  "cycle_seconds": None} for s in range(1, 17)]
        (run_dir / "steps.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")
        log = "".join(f"step:{s} - timing_s/step:{tau[s - 1]:.3f} - actor/kl_loss:0.000\n" for s in range(1, 17))
        (run_dir / "train.log").write_text(log, encoding="ascii")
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
                with self.assertRaises(dr.Stop):
                    dr.stage_dryrun(config(out), out, 1024)

    def test_dry_run_settings(self):
        settings = dr.run_settings(config("/o"), "dryrun-init", "dryrun", "/m", "/t", 1024, steps=16,
                                   skip_validation=True)
        self.assertEqual((settings["lr"], settings["steps"], settings["skip_validation"]), (0.0, 16, True))


class G0B(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.out = Path(self.scratch.name)
        self.panel = {source: list(range(100 * k, 100 * k + 100)) for k, source in enumerate(dgr_stats.SOURCES6)}
        base = ([1] * 40 + [0] * 60) * 6
        (self.out / "dryrun.json").write_text(json.dumps({"steps_rule": {"steps": 100}}), encoding="ascii")
        (self.out / "g0r.json").write_text(json.dumps({"val_batch": 1024, "r0_run": "eval-init-fast"}),
                                           encoding="ascii")
        r0 = self.out / "runs" / "eval-init-fast"
        r0.mkdir(parents=True)
        (r0 / "run.json").write_text(json.dumps({"S": {"M6": 40.0}, "rows": 600,
                                                 "em_bitmap": dgr_panels.pack_bits(base)}), encoding="ascii")
        self.base = base
        self.calls = []

    def tearDown(self):
        self.scratch.cleanup()

    def run_g0b(self, m6, collapse=()):
        def train_run(cfg, name, lr, kl, seed, steps, val_batch, test, panels):
            self.calls.append((name, lr, kl, seed, steps, val_batch))
            gain = m6(name)
            em = list(self.base)
            for k in range(6):
                for row in range(40, 40 + int(round(gain)) if gain > 0 else 40):
                    em[100 * k + row] = 1
            train_em = [0.4] * 50 + ([0.1] * 50 if name in collapse else [0.45] * 50)
            return {"run": name, "em": em, "S": {"M6": 40.0 + gain}, "train_em": train_em,
                    "pairing": [f"seed{seed}"] * 20}

        with mock.patch.object(dr, "train_run", train_run):
            return dr.stage_g0b(config(self.out), self.out, {}, {"S": self.panel})

    def test_b0_kept(self):
        out = self.run_g0b(lambda name: {"s1": 1.0, "s2": 2.0, "s3": 3.0}[name[-2:]])
        self.assertEqual(out["bstar"]["arm"], "B0")
        self.assertEqual([c[0] for c in self.calls], ["train-b0-s1", "train-b0-s2", "train-b0-s3", "train-b1-s1",
                                                      "train-b1-s2"])
        self.assertEqual(self.calls[3][1:3], (2e-6, 0.001))
        self.assertEqual(self.calls[0][4:], (100, 1024))
        self.assertIn(out["verdict"], ("DONE", "UNDERPOWERED"))
        self.assertTrue(out["pairing"]["B0-B1-s1"] and out["pairing"]["B0-s1-vs-s2-differ"])

    def test_b1_chosen_gets_seed_three(self):
        out = self.run_g0b(lambda name: 3.0 if "-b1" in name else 2.0)
        self.assertEqual(out["bstar"]["arm"], "B1")
        self.assertEqual(self.calls[-1][0], "train-b1-s3")
        self.assertEqual(out["bstar"]["runs"], ["B1-s1", "B1-s2", "B1-s3"])

    def test_fallback_after_b0_collapse(self):
        out = self.run_g0b(lambda name: 2.0, collapse={"train-b0-s2"})
        self.assertEqual(out["bstar"]["config"], "fallback")
        names = [c[0] for c in self.calls]
        self.assertEqual(names[5:], ["train-b0f-s1", "train-b0f-s2", "train-b0f-s3", "train-b1f-s1", "train-b1f-s2"])
        self.assertEqual(self.calls[5][1:3], (5e-7, 0.005))
        self.assertEqual(self.calls[8][1:3], (1e-6, 0.005))

    def test_collapse_twice_stops(self):
        with self.assertRaises(dr.Stop):
            self.run_g0b(lambda name: 2.0, collapse={"train-b0-s1", "train-b0f-s1"})
        self.assertEqual(json.loads((self.out / "g0b.json").read_text())["verdict"], "STOP")


class Order(unittest.TestCase):
    """Run A keeps the order of section 8: F3 runs only after the G0-C result exists."""

    def run_a(self, out, with_g0c):
        fingerprint, _ = dr.code_fingerprint(dr.REPO, dr.CODE_FILES)
        (out / "selftest.json").write_text(json.dumps({"verdict": "PASS", "fingerprint": fingerprint}))
        if with_g0c:
            (out / "g0c.json").write_text("{}")
        r0 = out / "runs" / "eval-init-fast"
        r0.mkdir(parents=True)
        (r0 / "run.json").write_text(json.dumps({"rows": 8, "em_bitmap": dgr_panels.pack_bits([1] * 8)}))
        calls = []
        g0r = {"reproduction": {"verdict": "reproduced"}, "val_batch": 1024, "consistency": {"phi": 0.0},
               "r0_run": "eval-init-fast"}
        dry = {"tau": 100.0, "steps_rule": {"steps": 200}, "pi_dead_train": 0.3, "premise_pi_dead": True}
        patches = [mock.patch.object(dr, "check_environment", lambda *a: calls.append("env")),
                   mock.patch.object(dr, "build_panels", lambda *a: ({}, {}, {})),
                   mock.patch.object(dr, "stage_g0r", lambda *a: calls.append("g0r") or g0r),
                   mock.patch.object(dr, "stage_dryrun", lambda *a: calls.append("dryrun") or dry),
                   mock.patch.object(dr, "stage_f3", lambda *a: calls.append("f3") or {
                       "verdict": "no_pass", "decision": {"alpha_star": 1.15}})]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code = dr.run_g0a(config(out))
        return code, calls, json.loads((out / "dgr_g0a.json").read_text())

    def test_f3_waits_for_g0c(self):
        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), with_g0c=False)
        self.assertEqual((code, calls), (0, ["env", "g0r", "dryrun"]))
        self.assertIn("not run", summary["stages"]["g0c"])

    def test_f3_after_g0c(self):
        with tempfile.TemporaryDirectory() as scratch:
            code, calls, summary = self.run_a(Path(scratch), with_g0c=True)
        self.assertEqual(calls, ["env", "g0r", "dryrun", "f3"])
        self.assertEqual(summary["stages"]["f3"]["verdict"], "no_pass")

    def test_selftest_required(self):
        with tempfile.TemporaryDirectory() as scratch:
            with contextlib.redirect_stdout(io.StringIO()):
                code = dr.run_g0a(config(Path(scratch)))
            summary = json.loads((Path(scratch) / "dgr_g0a.json").read_text())
        self.assertEqual((code, summary["verdict"]), (1, "STOP"))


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


if __name__ == "__main__":
    unittest.main()
