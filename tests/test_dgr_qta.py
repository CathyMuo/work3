"""DGR §6 的合成数据回归，不加载模型，不启动 GPU 或服务。"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from work3 import dgr_census as census, dgr_panels as panels, dgr_qta as q
from work3 import dgr_qta_gpu as gpu, dgr_qta_run as run, dgr_run as dr, dgr_stats as stats
from work3.mv_core import write_chunk


def sample(dev, start=0):
    for i in range(start, start + 1000):
        content = q.TEMPLATE.format(question=f"原题 {i}?")
        key = panels.row_digest(panels.PREFIX_TRAIN, "nq", content)
        if (panels.h_value(key) % 10 == 0) == dev:
            return dict(row=i, panel="mine", source="nq", content=content, dev=dev, golds=["blue"])
    raise AssertionError


def record(item, number, text=None, blue=True):
    docs = [(str(i), "The Blue." if i in (0, 5) and blue else "yellow", -i) for i in range(50)]
    row = q.pool_record(text or q.question(item["content"]), docs, item["golds"])
    return dict(row=item["row"], sample=number, queries=[row])


def gates(naive=True, qta=True):
    base = {"H3": [20, 100], "H3q": [30, 100]}
    good = q.select(base, [{"H3": [23, 100], "H3q": [29, 100]}] * 4)
    bad = q.select(base, [base] * 4)
    return {"qta": good if qta else bad, "naive": good if naive else bad}


class Mine(unittest.TestCase):
    def test_raw_question_not_template(self):
        text = "  原始问题?\n"
        self.assertEqual(q.question(q.TEMPLATE.format(question=text)), text)
        with self.assertRaises(q.Stop):
            q.question("原题")

    def test_same_question_exact_text_only(self):
        items = [sample(False), sample(False, 1001), sample(True)]
        records = [record(r, i, "query") for r in items for i in range(5)]
        train, dev, counts = q.split_queries(items, records, "qta")
        self.assertEqual(counts["duplicate"], 12)
        self.assertEqual([r["row"] for r in train], [i["row"] for i in items[:2]])
        self.assertEqual(len(dev), 1)
        self.assertEqual(train[0]["pos"], ["0", "5"])
        self.assertEqual(train[0]["neg"], ["1", "2", "3", "4", "6", "7", "8", "9"])

    def test_exclusions_and_fixed_development(self):
        a, b, c = sample(False), sample(False, 1001), sample(True)
        a["golds"] = ["YES!", "no"]
        rec = [record(a, 0), record(b, 0, blue=False), record(c, 0, blue=False)]
        train, dev, counts = q.split_queries([a, b, c], rec, "naive")
        self.assertEqual((train, len(dev), counts["no_positive"], counts["yes_no_or_empty"]), ([], 1, 1, 1))

    def test_naive_requires_original(self):
        item = sample(False)
        with self.assertRaises(q.Stop):
            q.split_queries([item], [record(item, 0, "别的题")], "naive")

    def test_guard_split(self):
        item = sample(True)
        item["dev"] = False
        with self.assertRaises(q.Stop):
            q.mine_items([item])

    def test_trajectory_integrity(self):
        item = sample(False)
        rec = record(item, 0)
        for rows in ([rec], [rec] * 5):
            with self.assertRaises(q.Stop):
                q.split_queries([item], rows, "qta")
        query = rec["queries"][0]
        for field, value in (("ids", ["1"] * 50), ("scores", list(range(50))), ("hits", [51]),
                             ("scores", [float("nan")] * 50)):
            with self.assertRaises(q.Stop):
                q.supervision(dict(query, **{field: value}))

    def test_document_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus"
            path.write_text('{"id":"26"}\n{"id":"2"}\n')
            self.assertEqual(q.passage_rows(path, {"2"}, 2), {"2": 1})
            with self.assertRaises(q.Stop):
                q.passage_rows(path, {"0"}, 2)

    def test_in_batch_labels_and_remainder(self):
        rows = [{"text": str(i), "pos": [i], "neg": [-1] * (i % 9)} for i in range(257)]
        batches = list(q.training_order(rows))
        self.assertEqual(batches, list(q.training_order(rows)))
        self.assertEqual([len(b[0]) for b in batches], [256, 1])
        for texts, bank, labels in batches:
            self.assertEqual([bank[k] for k in labels], list(map(int, texts)))
        self.assertEqual(q.lr_at(2e-5, 1, 100), 2e-5 / 5)
        self.assertEqual(q.lr_at(2e-5, 20, 100), 2e-5)


class Deployment(unittest.TestCase):
    def test_actual_cli_contract(self):
        cfg = gpu.cli_config({"e5": "m", "index": "i", "corpus": "c"})
        self.assertTrue(cfg.faiss_gpu and cfg.retrieval_use_fp16)
        self.assertEqual((cfg.retrieval_query_max_length, cfg.retrieval_batch_size, cfg.retrieval_pooling_method,
                          cfg.retrieval_topk), (256, 512, "mean", 3))

    def test_1000_is_per_query_ordered(self):
        before = [["a", "b", "c"]] * 1000
        ok = [(0., .001)] * 100
        self.assertEqual(q.parity(ok, before, before)["different"], 0)
        for scores, after in ((ok[:-1], before), ([(0., .001001)] * 100, before),
                              ([(float("nan"), 0.)] * 100, before), (ok, before[:-1]),
                              (ok, before[:-1] + [["a", "c", "b"]])):
            with self.assertRaises(q.Stop):
                q.parity(scores, before, after)

    def test_development_counts(self):
        class Endpoint:
            def search(self, queries, k):
                return [[("id", text, .9)] for text in queries]
        rows = [{"text": "The Blue.", "golds": ["blue"]}, {"text": "red", "golds": ["blue"]}]
        self.assertEqual(gpu.development(Endpoint(), rows, rows[:1]), {"H3": [1, 2], "H3q": [1, 1]})

    def test_g0_contract(self):
        g0c = {"verdict": "DONE", "bounds": {"U_QTA": 1.}, "premises": {"F2_U_QTA": True}}
        tool = dict(decided=True, tool="sampler", path={"consistent": True}, repeat={"ok": True},
                    retriever={"ok": True}, r0_run=q.R0, sampler_options=q.OPTIONS)
        g0r = dict(verdict="DONE", r0_run=q.R0, tool=tool)
        settings = dict(q.OPTIONS, run=q.R0, questions=51713, contract=census.CONTRACT_VERSION)
        self.assertEqual(q.check_g0(g0c, tool, g0r, settings, settings), 1.)
        self.assertLess(q.check_g0(dict(g0c, bounds={"U_QTA": .9}, premises={"F2_U_QTA": False}),
                                   tool, g0r, settings, settings), 1.)
        for changed in (dict(tool, tool="verl"), dict(tool, decided=False), dict(tool, sampler_options={})):
            with self.assertRaises(q.Stop):
                q.check_g0(g0c, changed, dict(g0r, tool=changed), settings, settings)
        with self.assertRaises(q.Stop):
            q.check_g0(g0c, tool, g0r, dict(settings, chunk=256), settings)

    def test_process_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "e5-base-v2").mkdir()
            (p / "wiki-18.jsonl").touch()
            (p / "e5_Flat.index").touch()
            args = ["python", "retrieval_server.py", "--topk", "3", "--retriever_name", "e5",
                    "--index_path", "e5_Flat.index", "--corpus_path", "wiki-18.jsonl",
                    "--retriever_model", "e5-base-v2", "--faiss_gpu"]
            table = [{"pid": 1, "args": args, "cwd": tmp}]
            cfg = argparse.Namespace(models={"INIT": "m"}, sr1_root="s", retriever_url="u")
            self.assertEqual(run.assets(cfg, table)["corpus"], str(p / "wiki-18.jsonl"))
            for t in ([], table * 2, [dict(table[0], args=args[:-1])]):
                with self.assertRaises(q.Stop):
                    run.assets(cfg, t)

    def test_no_worker_for_conflicting_endpoint(self):
        with self.assertRaises(q.Stop):
            gpu.four({}, Path("."), {"mode": "evaluate"})


class Decisions(unittest.TestCase):
    def test_exact_boundaries_and_tie(self):
        self.assertEqual(q.selected(gates()), {"qta": 0, "naive": 0})
        self.assertEqual(q.selected(gates(False)), {"qta": 0})
        self.assertEqual(q.selected(gates(qta=False)), {})
        base = {"H3": [200, 1000], "H3q": [500, 1000]}
        bad = {"H3": [999, 1000], "H3q": [489, 1000]}
        low = {"H3": [229, 1000], "H3q": [490, 1000]}
        self.assertEqual(q.select(base, [bad] * 4)["verdict"], "NO_GUARD")
        self.assertEqual(q.select(base, [bad, low, low, low])["verdict"], "LOW_H3")

    def test_distinct_grids(self):
        both = gates()
        a = both["qta"]
        both["naive"] = q.select(a["baseline"], [a["baseline"]] * 3 + a["trials"][:1])
        self.assertEqual(q.selected(both), {"qta": 0, "naive": 3})
        both["qta"]["choice"] = 1
        with self.assertRaises(q.Stop):
            q.selected(both)

    def test_no_test_access_with_failed_main(self):
        with self.assertRaises(q.Stop):
            run.evaluate(None, {}, None, {"select": {"gates": gates(qta=False)}}, False)
        with self.assertRaises(q.Stop):
            q.screened(None, None, {}, gates(qta=False))

    def test_s_only_and_paired(self):
        test = {"source_runs": [[s, i * 4, 4] for i, s in enumerate(stats.SOURCES7)], "rows": 28,
                "half_S": panels.pack_bits([1, 0, 1, 0] * 7)}
        r0 = dict(metric_check=True, order_check=True, run=q.R0, rows=28, S={"M6": 0.},
                  em_bitmap=panels.pack_bits([0, 1] * 14))
        x = {i: int(i % 4 == 0) for i in range(0, 28, 2)}
        naive = {i: 0 for i in x}
        report = q.screened(test, r0, {"qta": x, "naive": naive}, gates())
        self.assertEqual(report["screen"]["d"], 50.)
        self.assertAlmostEqual(report["screen"]["se"], 50 / 6 ** .5)
        self.assertEqual(report["pairs"]["qta_vs_naive"]["dbar"], 50.)
        self.assertEqual(report["S_count"], 14)
        self.assertEqual(panels.unpack_bits(report["S_bits"]["qta"], 14), list(x.values()))
        r0["em_bitmap"] = panels.pack_bits([0] * 28)
        self.assertEqual(report, q.screened(test, r0, {"qta": x, "naive": naive}, gates()))
        self.assertNotIn("naive", q.screened(test, r0, {"qta": x}, gates(False))["S"])
        with self.assertRaises(q.Stop):
            q.screened(test, r0, {"qta": x}, gates())
        with self.assertRaises(q.Stop):
            q.screened(test, r0, {"qta": {**x, 3: 1}}, gates(False))

    def test_projection_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            test = {"source_runs": [["nq", 0, 2]], "rows": 2, "half_S": panels.pack_bits([1, 0])}
            rows = [dict(pos=0, index=7, source="nq", em=1, score=1), dict(pos=1, index=8, source="nq")]
            # 第二行没有可读取的分数。
            todo = {"chunks": [{"name": "a", "jobs": [[0, -1], [1, -1]]}], "directory": out}
            write_chunk(out / "a.jsonl", rows)
            self.assertEqual(run.projected_em(todo, rows, test), {0: 1})
            write_chunk(out / "a.jsonl", rows[::-1])
            with self.assertRaises(q.Stop):
                run.projected_em(todo, rows, test)

    def test_r0_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.jsonl"
            write_chunk(path, [{"panel": "mine"}] * 30000)
            sampled = run.plan("mine", path, path.parent)
            self.assertEqual(len(sampled["chunks"]), 293)
            self.assertEqual(len(sampled["chunks"][-1]["jobs"]), 496)
            write_chunk(path, [{"panel": "test"}] * 51713)
            plan = run.plan("evaluate", path, path.parent)
            self.assertEqual(len(plan["chunks"]), 102)
            self.assertEqual(plan["chunks"][1]["jobs"][0], [512, -1])
            self.assertEqual(plan["chunks"][-1]["jobs"][-1], [51712, -1])


class StageDiscipline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.config = argparse.Namespace(out=self.out.parent / "dgr-g0")
        self.identity = {"fingerprint": run.fingerprint(), "U_QTA": 10., "options": q.OPTIONS}

    def call(self, stage, paused=False):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture), mock.patch.object(run, "available"), \
                mock.patch.object(dr, "require_disk"), mock.patch.object(dr, "ResourceSampler") as sampler:
            sampler.return_value.stop.return_value = {}
            sampler.return_value.keepalive = {"hits": 0}
            code = run.run_stage(self.config, stage, self.out, paused)
        return code, json.loads(capture.getvalue().strip())

    def test_lock_and_aliases(self):
        with run.locked(self.out):
            with self.assertRaises(q.Stop), run.locked(self.out):
                self.fail()
        (self.out / "alias").symlink_to(self.out)
        with self.assertRaises(q.Stop), run.locked(self.out):
            self.fail()

    def test_upper_bound_stops_first(self):
        with mock.patch.object(run, "source", return_value=({}, dict(self.identity, U_QTA=.99))), \
                mock.patch.dict(run.WORK, check=mock.Mock(side_effect=AssertionError)) as work:
            code, info = self.call("check")
            self.assertEqual((code, info["verdict"]), (0, "PREMISE_FAILED"))
            work["check"].assert_not_called()

    def test_check_failure_never_starts_mine(self):
        with mock.patch.object(run, "source", return_value=({"url": "local"}, self.identity)), \
                mock.patch.dict(run.WORK, check=mock.Mock(side_effect=q.Stop("自检失败")), mine=mock.Mock()) as work:
            self.assertEqual(self.call("check")[0], 1)
            self.assertEqual(self.call("mine")[0], 1)
            work["mine"].assert_not_called()
            self.assertFalse((self.out / "check.json").exists())

    def test_only_after_memory_failure_and_only_evaluate(self):
        with mock.patch.object(run, "source") as src:
            self.assertEqual(self.call("evaluate", True)[0], 1)
            self.assertEqual(self.call("mine", True)[0], 1)
            src.assert_not_called()
        dr.write_json(self.out / "source.json", self.identity)
        dr.write_json(self.out / "assets.local.json", {"url": "local"})
        selected = {"select": {"gates": gates(), "chosen": q.selected(gates())}}
        with mock.patch.object(run, "source", return_value=({"url": "local"}, self.identity)), \
                mock.patch.object(run, "prior", return_value=selected), mock.patch.object(run, "evaluate") as ev:
            ev.side_effect = q.Stop("部署不符")
            self.assertEqual(self.call("evaluate")[0], 1)
            self.assertFalse((self.out / "coexist_failed.json").exists())
            ev.side_effect = q.Capacity("显存不足")
            self.assertTrue(self.call("evaluate")[1]["coexist_oom"])
            ev.side_effect = None
            ev.return_value = {"screen": {"verdict": "no_pass"}}
            self.assertEqual(self.call("evaluate", True)[1]["verdict"], "NO_PASS")

    def test_refuse_source_change_and_reuse(self):
        with mock.patch.object(run, "source", return_value=({"url": "local"}, self.identity)), \
                mock.patch.object(run, "verify_stage"), \
                mock.patch.dict(run.WORK, check=mock.Mock(return_value={"a": 3})) as work:
            self.assertEqual(self.call("check")[0], 0)
            self.assertTrue(self.call("check")[1]["reused"])
            work["check"].assert_called_once()
            self.identity["changed"] = True
            self.assertEqual(self.call("check")[0], 1)

    def test_bundle_allowlist(self):
        (self.out / "sealed").mkdir()
        (self.out / "sealed/raw.json").write_text("private")
        report = run.bundle(self.out, "check", {"verdict": "PASS", "fingerprint": "a"}, {"check": {"ok": True}})
        bundle = (Path(report["bundle"]) / "return_bundle.txt").read_text()
        _, sections = dr.parse(bundle)
        self.assertEqual([s["path"] for s in sections], ["status.json", "check.json"])
        self.assertNotIn("private", bundle)
        self.assertTrue(all(s["sha256_ok"] and s["canonical_ok"] for s in sections))

    def test_stale_check_rejected_before_reading(self):
        data = {"deployment": {"pairs": 100, "queries": 1000, "max_abs_error": .002,
                               "different": 0, "direct_top3": True}}
        with self.assertRaises(q.Stop):
            run.verify_stage("check", data, self.out)

    def test_cannot_skip_development(self):
        with self.assertRaises(q.Stop):
            run.prior(self.out, "evaluate", self.identity)

    def test_nonmatching_process_does_not_get_stopped(self):
        with mock.patch.object(dr, "gpu_facts", return_value={"ok": True, "count": 4,
                    "gpus": [{"index": i, "name": "H800", "processes": [{"pid": 23}]} for i in range(4)]}), \
                mock.patch.object(dr, "process_table", return_value=[]):
            with self.assertRaises(q.Stop):
                run.available()

    def test_full_synthetic_evaluation_after_gate(self):
        test = {"source_runs": [[s, i * 4, 4] for i, s in enumerate(stats.SOURCES7)], "rows": 28,
                "half_S": panels.pack_bits([1, 0, 1, 0] * 7), "order_sha256": "example"}
        reference = dict(metric_check=True, order_check=True, run=q.R0, rows=28, S={"M6": 0.},
                         em_bitmap=panels.pack_bits([0, 1] * 14))
        self.config.out = self.out / "baseline"
        dr.write_json(self.config.out / "runs" / q.R0 / "run.json", reference)
        items = [dict(source=s, panel="test", index=i) for i, s in
                 enumerate(panels.expand_runs(test["source_runs"]))]
        testfile = self.out / "test.jsonl"
        write_chunk(testfile, items)
        write_chunk(self.out / "check.jsonl", [sample(False)] * 1000)
        top = [("1", "A"), ("2", "B"), ("3", "C")]
        evidence = {"check": {"deployment": {"top3_sha256": q.digest([top] * 1000)}}}
        endpoint = mock.Mock()
        endpoint.search.return_value = [[(d, text, 0.) for d, text in top]] * 1000

        def fake_four(paths, out, plan, deployed):
            self.assertIs(deployed, endpoint)
            for chunk in plan["chunks"]:
                rows = []
                for pos, _ in chunk["jobs"]:
                    if plan["mode"] == "check":
                        rows.append({"pos": pos})
                    else:
                        em = int(plan["directory"].name == "qta")
                        rows.append(dict(items[pos], pos=pos, score=em, em=em))
                write_chunk(plan["directory"] / (chunk["name"] + ".jsonl"), rows)

        with mock.patch.object(gpu, "Endpoint", return_value=endpoint), \
                mock.patch.object(gpu, "check_tower", return_value="exported"), \
                mock.patch.object(gpu, "four", side_effect=fake_four), \
                mock.patch.object(run, "test_panel", return_value=(testfile, test, items)) as open_test:
            for allow in (False, True):
                both = gates(allow)
                evidence["select"] = {"gates": both, "chosen": q.selected(both)}
                report = run.evaluate(self.config, {}, self.out, evidence, False)
                self.assertEqual(report["screen"]["verdict"], "pass")
                self.assertEqual("naive" in report["S"], allow)
                self.assertEqual(len(report["pairs"]), 3 if allow else 1)
            evidence["check"]["deployment"]["top3_sha256"] = "changed"
            open_test.reset_mock()
            with self.assertRaises(q.Stop):
                run.evaluate(self.config, {}, self.out, evidence, False)
            open_test.assert_not_called()

    def test_grid_uses_same_dev_and_resumes(self):
        for arm in q.ARMS:
            write_chunk(self.out / "mine" / ("dev-" + arm + ".jsonl"), [{"row": 1}])
            for rank in range(4):
                dr.write_json(self.out / f"train/{arm}-{rank}/done.json", {"tower_sha256": "test"})

        def tower(out, arm, rank):
            return out / f"train/{arm}-{rank}/tower"

        def dev(endpoint, questions, original):
            self.assertEqual(questions, original)
            path = endpoint.activate.call_args.args[0]
            return {"H3": [25 if path.parent.name in ("qta-1", "naive-3") else 20, 100], "H3q": [24, 100]}

        with mock.patch.object(gpu, "Endpoint"), mock.patch.object(gpu, "check_tower", side_effect=tower), \
                mock.patch.object(gpu, "development", side_effect=dev) as evaluate_dev:
            result = run.select(self.config, {}, self.out)
            self.assertEqual(result["chosen"], {"qta": 1, "naive": 3})
            self.assertEqual(run.select(self.config, {}, self.out), result)
            self.assertEqual(evaluate_dev.call_count, 10)

    def test_non_memory_failure_does_not_allow_pausing_service(self):
        self.assertFalse(q.memory_error(RuntimeError("bad token IDs")))
        self.assertTrue(q.memory_error(RuntimeError("CUDA out of memory. Tried to allocate")))


if __name__ == "__main__":
    unittest.main()
