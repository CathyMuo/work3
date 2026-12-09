"""Board: progress and ETA for every stage kind, robust step parsing, the ablation run."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from work3 import board as B


def run_dir(tmp: str) -> Path:
    d = Path(tmp) / "work3_p0"
    (d / "logs").mkdir(parents=True)
    return d


class StepParseTest(unittest.TestCase):
    def test_numpy2_tensor_and_ansi(self):
        self.assertEqual(B._num("np.float64(0.25)"), 0.25)
        self.assertEqual(B._num("np.int64(7)"), 7.0)
        self.assertEqual(B._num("tensor(0.5, device='cuda:0')"), 0.5)
        self.assertIsNone(B._num("nan"))
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "x.log"
            log.write_text("\x1b[36m(TaskRunner pid=1)\x1b[0m step:1 - critic/score/mean:np.float64(0.3) - "
                           "timing_s/step:500.0\n(TaskRunner pid=1) step:2 - critic/score/mean:0.4\n")
            d = B.MetricsCache().get(log)
            self.assertEqual([r["critic/score/mean"] for r in d["rows"]], [0.3, 0.4])
            self.assertEqual(d["unparsed_step_lines"], 0)
            self.assertEqual(B.step_metrics(log.read_text())[0]["critic/score/mean"], 0.3)

    def test_stage_types(self):
        self.assertEqual([B.stage_type(n) for n in ("ablate_micro2", "ablate_micro2_eval", "ablate_micro1_convert",
                                                  "iter2_solver", "eval0", "pool3")],
                         ["solver", "eval", "convert", "solver", "eval", "pool"])
        self.assertEqual([B.stage_kind(n) for n in ("iter1_challenger", "ablate_micro1", "eval3", "ablate_micro2_eval",
                                                  "iter1_gen_data", "pool1", "iter1_convert")],
                         ["train", "train", "eval", "eval", "gen", "p1pool", "other"])


class ProgressTest(unittest.TestCase):
    def status(self, d, plan, kind="p0"):
        return B.run_status("x", "X", d, plan, kind, time.time())

    def test_eval_progress_from_validation_batches(self):
        with tempfile.TemporaryDirectory() as t:
            d = run_dir(t)
            (d / "logs" / "eval1.log").write_text("validation generation end\n" * 50)
            (d / "logs" / "eval1.start").write_text(str(int(time.time() - 1800)))
            s = self.status(d, [("eval1", "评测", 3.0)])
            c = s["current"]
            self.assertAlmostEqual(c["fraction"], 50 / 203)
            self.assertIn("12,800 / 51,713", c["progress_text"])
            self.assertAlmostEqual(c["stage_remaining_seconds"], 1800 * (203 - 50) / 50, delta=60)

    def test_gen_bar_skips_loading_bars(self):
        bars = B.tqdm_progress("Loading safetensors checkpoint shards: 100%|##| 2/2 [00:01<00:00]\n"
                               "Capturing batches (bs=160 avail_mem=1 GB): 100%|##| 35/35 [00:10<00:00]\n"
                               "(main_task pid=1) 30%|###  | 20/67 [1:04:00<2:30:00, 192.96s/it]\n")
        b = B.gen_bar(bars)
        self.assertEqual((b["n"], b["total"]), (20, 67))

    def test_p1_pool_progress_and_k(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "work3_p1"
            (d / "logs").mkdir(parents=True)
            (d / "logs" / "pool1.log").write_text("[p1 pool1] batch 1: 500 drawn, 500 to run\n")
            (d / "logs" / "pool1.start").write_text(str(int(time.time() - 600)))
            with (d / "pool1_questions.jsonl").open("w") as f:
                for q in range(100):
                    f.write(json.dumps({"qid": q, "scores": [1, 0, 0, 0, 0], "k": 1 if q % 2 else 3}) + "\n")
            s = self.status(d, [("pool1", "题池 1", 2.0)], kind="p1")
            p = s["current"]["p1"]
            self.assertEqual((p["questions"], p["drawn"], p["k_hist"]["1"], p["k_hist"]["3"]), (100, 500, 50, 50))
            self.assertAlmostEqual(s["current"]["fraction"], 100 / (500 + 125))
            self.assertIsNotNone(s["current"]["stage_remaining_seconds"])
            self.assertIn("pool1", s["p1_pools"])

    def test_no_progress_output_uses_start_time(self):
        with tempfile.TemporaryDirectory() as t:
            d = run_dir(t)
            (d / "logs" / "iter1_convert.log").write_text("working\n")
            (d / "logs" / "iter1_convert.start").write_text(str(int(time.time() - 60)))
            c = self.status(d, [("iter1_convert", "转 HF", 0.1)])["current"]
            self.assertAlmostEqual(c["fraction"], 60 / 360, delta=0.02)
            self.assertIn("典型耗时", c["eta_basis"])

    def test_rate_from_board_samples_without_start(self):
        key = ("k", "s")
        self.assertIsNone(B.progress_rate(key, 1000.0, 0.10))
        self.assertIsNone(B.progress_rate(key, 1060.0, 0.12))          # under 2 minutes
        self.assertAlmostEqual(B.progress_rate(key, 1300.0, 0.20), 0.10 / 300)


class AblationRunTest(unittest.TestCase):
    def test_ablation_spec_lanes_and_compare(self):
        with tempfile.TemporaryDirectory() as t:
            dz = Path(t) / "drzero"
            d = dz / "work3_p0"
            (d / "logs").mkdir(parents=True)
            line = "(TaskRunner pid=1) step:{} - critic/score/mean:np.float64(0.5) - timing_s/step:200.0\n"
            (d / "logs" / "iter3_solver.log").write_text("".join(line.format(s) for s in range(1, 51)))
            (d / "logs" / "ablate_micro2.log").write_text("".join(line.format(s) for s in range(1, 11)) +
                                                          "Training Progress:  20%|##  | 10/50 [00:33:20<2:13:20, 200.00s/it]\n")
            board = B.Board(str(dz), None)
            st = board.state()
            ab = next(r for r in st["runs"] if r["id"] == "p0-ablate")
            self.assertEqual(ab["current"]["stage"], "ablate_micro2")
            self.assertEqual([l["label"] for l in ab["lanes"]], ["微批次 2", "微批次 1"])
            self.assertIn("200 秒/步", ab["current"]["eta_basis"])
            stages = board.metric_stages("p0-ablate")
            self.assertEqual([(s["name"], s["steps"]) for s in stages["stages"]], [("ablate_micro2", 10)])
            m = board.metrics("p0-ablate", "ablate_micro2", compare=True)
            self.assertEqual(sorted(m["series"]), ["ablate_micro2", "iter3_solver"])
            p0 = next(r for r in st["runs"] if r["id"] == "p0")
            self.assertNotIn("ablate", (p0["current"] or {}).get("stage", ""))   # separate runs
            self.assertNotIn("ablate_micro2", [s["name"] for s in board.metric_stages("p0")["stages"]])


class RoadmapTest(unittest.TestCase):
    def test_p1_no_go_cancels_p2(self):
        with tempfile.TemporaryDirectory() as t:
            dz = Path(t) / "drzero"
            (dz / "work3_p0" / "logs").mkdir(parents=True)
            (dz / "work3_p1" / "logs").mkdir(parents=True)
            (dz / "work3_p1" / "p1_summary.json").write_text(json.dumps(
                {"verdict": "NO-GO", "pooled": {"eta_k1": 0.68, "diff": -0.04}}))
            st = B.Board(str(dz), None).state()
            rm = {p["key"]: p for p in st["roadmap_history"]}
            self.assertEqual(rm["P1"]["status"], "未通过（NO-GO）")
            self.assertEqual((rm["P2"]["status"], rm["P2"]["remaining_seconds"]), ("已取消（P1 未通过）", 0))
            self.assertEqual(rm["M"]["remaining_seconds"], 0)


NOW = B.parse_moment("2026-12-09T15:40+08:00")
STATE = {
    "updated_at": "2026-12-09T15:40+08:00",
    "timeline": {"start": "2026-11-13", "start_confirmed": False, "end": "2027-01-23T19:59+08:00",
                 "deadlines": [{"label": "摘要", "at": "2027-01-15T19:59+08:00"},
                               {"label": "全文", "at": "2027-01-23T19:59+08:00"}]},
    "phases": [
        {"key": "explore", "title": "方案探索与收束", "progress": 100, "started": "timeline.start",
         "ended": "2026-12-09", "used_days": 26, "remaining_days": 0, "eta": "2026-12-09"},
        {"key": "jia", "title": "当前试验：甲", "progress": 25, "status_text": "代码完成，厂内未开跑",
         "substeps": [{"title": "代码", "progress": 100}, {"title": "G0", "progress": 0}],
         "started": "2026-12-09", "used_days": 1, "remaining_days": 5, "eta": "2026-12-14",
         "estimate": ["remaining_days", "eta"]},
        {"key": "writing", "title": "投稿写作", "progress": 0, "used_days": 0, "remaining_days": 45,
         "eta": "2027-01-23T19:59+08:00"},
    ],
}


class StateRoadmapTest(unittest.TestCase):
    """The roadmap card reads research/STATE.json: phases, progress bars, elapsed, remaining and finish times."""

    def test_phases_render_from_state(self):
        rm = B.roadmap(STATE, NOW)
        self.assertEqual([p["key"] for p in rm["phases"]], ["explore", "jia", "writing"])
        explore, jia, writing = rm["phases"]
        self.assertEqual((explore["state"], explore["status"], explore["progress_text"]), ("done", "已完成", "100%"))
        self.assertEqual((explore["used_text"], explore["remaining_text"], explore["eta_text"]),
                         ("26 天", "0 天", "2026-12-09"))
        self.assertEqual((jia["state"], jia["status"], jia["progress"]), ("running", "代码完成，厂内未开跑", 25.0))
        self.assertEqual([(s["title"], s["state"], s["progress_text"]) for s in jia["substeps"]],
                         [("代码", "done", "100%"), ("G0", "pending", "0%")])
        self.assertEqual(jia["eta_text"], "2026-12-14（估计）")
        self.assertTrue(jia["remaining_text"].startswith("约 ") and jia["remaining_text"].endswith("（估计）"))
        self.assertEqual(jia["used_text"], "0.7 天")  # live, from started (the snapshot used_days is a fallback)
        self.assertEqual((writing["state"], writing["status"]), ("pending", "未开始"))
        self.assertEqual((writing["eta_text"], writing["remaining_text"]), ("2027-01-23 19:59", "45.2 天"))
        self.assertNotIn("估计", writing["remaining_text"])
        t = rm["timeline"]
        self.assertEqual((t["progress"], t["used_text"], t["phases_done"]), (37.1, "26.7 天", "1/3"))
        self.assertEqual(t["remaining_text"], "距摘要 37.2 天；距全文 45.2 天")
        self.assertEqual(t["start_note"], "起点待用户确认")
        self.assertFalse(t["start_confirmed"])

    def test_missing_fields_fall_back_to_pending(self):
        for state in (None, {}, {"phases": "not a list", "timeline": "nope"}):
            rm = B.roadmap(state, NOW)
            self.assertEqual(rm["phases"], [])
            t = rm["timeline"]
            self.assertIsNone(t["progress"])
            for key in ("progress_text", "start_text", "used_text", "remaining_text", "eta_text", "phases_done"):
                self.assertEqual(t[key], "待定", key)
            self.assertEqual(rm["updated_at"], "待定")
        rm = B.roadmap({"phases": [{"title": "只有标题"}, "skip me", {"progress": "abc", "used_days": "",
                                                                       "eta": 5, "substeps": [None]}],
                        "timeline": {"start": "not a date", "deadlines": [{"label": "摘要", "at": "soon"}, 7]}}, NOW)
        self.assertEqual(len(rm["phases"]), 2)
        for phase in rm["phases"]:
            self.assertIsNone(phase["progress"])
            for key in ("progress_text", "used_text", "remaining_text", "eta_text", "status"):
                self.assertEqual(phase[key], "待定", key)
        self.assertEqual(rm["phases"][0]["title"], "只有标题")
        self.assertEqual(rm["phases"][1]["substeps"][0]["progress_text"], "待定")
        self.assertEqual(rm["timeline"]["start_text"], "待定")
        self.assertEqual(rm["timeline"]["eta_text"], "摘要 soon")
        self.assertEqual(rm["timeline"]["remaining_text"], "距摘要 待定")

    def test_progress_boundaries(self):
        self.assertEqual([B.percent(v) for v in (0, 100, 150, -3, "25%", " 7 ", 12.5)],
                         [0.0, 100.0, 100.0, 0.0, 25.0, 7.0, 12.5])
        self.assertEqual([B.percent(v) for v in (True, None, "x", float("nan"), [])], [None] * 5)
        zero, full = B.phase_view({"progress": 0}, NOW), B.phase_view({"progress": 100}, NOW)
        self.assertEqual((zero["state"], zero["status"], zero["progress_text"]), ("pending", "未开始", "0%"))
        self.assertEqual((full["state"], full["status"], full["remaining_text"]), ("done", "已完成", "0 天"))
        self.assertEqual(B.phase_view({"progress": 0.5}, NOW)["state"], "running")
        self.assertEqual(B.phase_view({"progress": 99.9}, NOW)["status"], "进行中 99.9%")
        window = {"timeline": {"start": "2026-12-01", "end": "2026-12-11"}}
        for at, expected in (("2026-11-30", 0.0), ("2026-12-01", 0.0), ("2026-12-06", 50.0), ("2026-12-11", 100.0),
                             ("2027-02-01", 100.0)):
            self.assertEqual(B.roadmap(window, B.parse_moment(at))["timeline"]["progress"], expected, at)
        self.assertIsNone(B.roadmap({"timeline": {"start": "2026-12-11", "end": "2026-12-01"}}, NOW)["timeline"]["progress"])

    def test_live_values_snapshot_fallback_and_derived_progress(self):
        phase = B.phase_view({"progress": 40, "used_days": 3, "remaining_days": 2, "estimate": ["remaining_days"]}, NOW)
        self.assertEqual((phase["used_text"], phase["remaining_text"]), ("3 天", "约 2 天（估计）"))
        late = B.phase_view({"progress": 40, "eta": "2026-12-01", "remaining_days": 2}, NOW)
        self.assertEqual(late["remaining_text"], "已过预计完成时刻，待更新")
        derived = B.phase_view({"substeps": [{"progress": 100}, {"progress": 0}, {"progress": 50}]}, NOW)
        self.assertEqual((derived["progress"], derived["progress_basis"]), (50.0, "按子步骤平均"))
        partial = B.phase_view({"substeps": [{"progress": 100}, {}]}, NOW)
        self.assertIsNone(partial["progress"])
        future = B.phase_view({"progress": 10, "started": "2027-01-01", "used_days": 2}, NOW)
        self.assertEqual(future["used_text"], "2 天")  # a start in the future falls back to the snapshot
        self.assertEqual(B.days_text("待实测", True), "待实测（估计）")
        self.assertEqual(B.phase_view({"progress": 5, "state": "stalled"}, NOW)["status"], "受阻")

    def test_board_state_serves_both_roadmaps(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "research").mkdir()
            (Path(t) / "research" / "STATE.json").write_text(json.dumps(STATE, ensure_ascii=False), encoding="utf-8")
            st = B.Board(None, None, root=Path(t)).state()
            self.assertEqual([p["key"] for p in st["roadmap"]["phases"]], ["explore", "jia", "writing"])
            self.assertEqual([p["key"] for p in st["roadmap_history"]], ["P0", "P1", "P2", "M", "S"])
            json.dumps(st)  # the endpoint serialises it
        with tempfile.TemporaryDirectory() as t:  # no STATE.json at all
            st = B.Board(None, None, root=Path(t)).state()
            self.assertEqual(st["roadmap"]["phases"], [])
            self.assertEqual(st["roadmap"]["timeline"]["progress_text"], "待定")

    def test_repository_state_and_page(self):
        state = json.loads((B.ROOT / "research" / "STATE.json").read_text(encoding="utf-8"))
        rm = B.roadmap(state, NOW)
        self.assertEqual([p["key"] for p in rm["phases"]], ["explore", "jia", "writing"])
        self.assertEqual([p["progress"] for p in rm["phases"]], [100.0, 25.0, 0.0])
        self.assertEqual([(s["title"], s["progress"]) for s in rm["phases"][1]["substeps"]],
                         [("代码", 100.0), ("preflight", 0.0), ("G0", 0.0), ("G1", 0.0)])
        self.assertFalse(state["timeline"]["start_confirmed"])
        self.assertIn("待用户确认", rm["timeline"]["start_note"])
        self.assertTrue(rm["phases"][1]["eta_text"].endswith("（估计）"))
        for phase in state["phases"]:
            for key in ("progress", "used_days", "remaining_days", "eta"):
                self.assertIn(key, phase, (phase["key"], key))
        page = B.PAGE.read_text(encoding="utf-8")
        self.assertIn("roadmapCard(s.roadmap, s.roadmap_history, s.pilots_remaining_seconds)", page)
        self.assertIn("历史路线：P0–P2", page)


if __name__ == "__main__":
    unittest.main()
