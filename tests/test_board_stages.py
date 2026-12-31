"""Board: the research roadmap card (research/STATE.json), the empty run area and the frozen-gate list."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from work3 import board as B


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

    def test_board_state_serves_roadmap(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "research").mkdir()
            (Path(t) / "research" / "STATE.json").write_text(json.dumps(STATE, ensure_ascii=False), encoding="utf-8")
            st = B.Board(root=Path(t)).state()
            self.assertEqual([p["key"] for p in st["roadmap"]["phases"]], ["explore", "jia", "writing"])
            self.assertNotIn("roadmap_history", st)
            json.dumps(st)  # the endpoint serialises it
        with tempfile.TemporaryDirectory() as t:  # no STATE.json at all
            st = B.Board(root=Path(t)).state()
            self.assertEqual(st["roadmap"]["phases"], [])
            self.assertEqual(st["roadmap"]["timeline"]["progress_text"], "待定")
            self.assertEqual(st["runs"], [])   # no run cards at all: the page shows 当前无运行卡

    def test_repository_state_and_page(self):
        state = json.loads((B.ROOT / "research" / "STATE.json").read_text(encoding="utf-8"))
        rm = B.roadmap(state, NOW)
        self.assertEqual([p["key"] for p in rm["phases"]],
                         ["explore", "newdir", "dgr1", "candidate_pilots", "kv_pilot", "neighbor_pilot", "writing"])
        self.assertEqual([p["progress"] for p in rm["phases"]], [100.0, 75.0, 62.5, 33.3, 100.0, 100.0, 0.0])
        self.assertEqual([(s["title"], s["progress"]) for s in rm["phases"][1]["substeps"]],
                         [("离线盘点", 100.0), ("训练链路只读清点", 100.0), ("选定方案与第一批协议", 100.0),
                          ("一级查新", 0.0)])
        self.assertEqual([s["progress"] for s in rm["phases"][2]["substeps"]],
                         [100.0] * 3 + [0.0, 100.0, 100.0, 0.0, 0.0])
        self.assertEqual([s["progress"] for s in rm["phases"][3]["substeps"]], [100.0, 0.0, 0.0])
        self.assertIn("INCONCLUSIVE", state["current_stage"])
        self.assertIn("相邻干扰厂内指南", state["next_action"])
        self.assertIn("仅补核旧记录", state["next_action"])
        paused, kv, neighbor = rm["phases"][3:6]
        self.assertEqual(paused["state"], "stalled")
        self.assertEqual((kv["state"], kv["remaining_text"]), ("done", "0 天"))
        self.assertIn("RESEARCH_STOP", kv["status"])
        self.assertIn("1/768", kv["result"])
        self.assertEqual([s["progress"] for s in kv["substeps"]], [100.0] * 4)
        self.assertIn("待补核", neighbor["status"])
        self.assertEqual([s["progress"] for s in neighbor["substeps"]], [100.0] * 4)
        self.assertEqual((neighbor["state"], neighbor["remaining_text"]), ("done", "0 天"))
        self.assertIn("370 秒", neighbor["basis"])
        self.assertIn("246/6,144", neighbor["result"])
        self.assertIn("技术停止", state["current_stage"])
        self.assertEqual(rm["phases"][2]["state"], "stalled")
        self.assertFalse(state["timeline"]["start_confirmed"])
        self.assertIn("待用户确认", rm["timeline"]["start_note"])
        self.assertEqual(rm["phases"][1]["state"], "stalled")
        for phase in state["phases"]:
            for key in ("progress", "used_days", "remaining_days", "eta"):
                self.assertIn(key, phase, (phase["key"], key))
        page = B.PAGE.read_text(encoding="utf-8")
        self.assertIn("roadmapCard(s.roadmap)", page)
        self.assertNotIn("legacyRoad", page)
        self.assertNotIn("历史路线", page)
        self.assertEqual(sorted(e["id"] for e in state["experiment_results"]),
                         ["JIA_TEST_V1", "KV_PILOT_V1", "MIXREAD_V2", "MV_DIAG_V1", "NEIGHBOR_PILOT_V1",
                          "REACH_DIAG_V1", "SEL_DIAG_V1"])
        result = next(e for e in state["experiment_results"] if e["id"] == "NEIGHBOR_PILOT_V1")
        self.assertEqual((result["feedback"], result["verdict"]), (106, "INCONCLUSIVE"))
        self.assertEqual(set(result["stop_lines"]), {"ablation", "mechanism"})
        result = next(e for e in state["experiment_results"] if e["id"] == "KV_PILOT_V1")
        self.assertEqual((result["feedback"], result["verdict"]), (105, "RESEARCH_STOP"))
        self.assertEqual(set(result["stop_lines"]), {"opportunity", "beats_all", "shrinks_gap"})
        self.assertIn("当前无运行卡", page)
        for old in ("runCard", "pollWiki", "/api/wiki-rsi", "/api/metrics", "训练曲线", "DRZERO_DIR"):
            self.assertNotIn(old, page)

    def test_only_current_gates_remain(self):
        gates = json.loads((B.ROOT / "research" / "STATE.json").read_text(encoding="utf-8"))["frozen_gates"]
        self.assertEqual(sorted(gates), ["CONSENSUS_PILOT_V1", "DGR_P1_V1_2", "EXCHANGE_PILOT_V1", "JIA_TEST_V1",
                                         "KV_PILOT_V1", "MIXREAD_V2", "MV_DIAG_V1", "NEIGHBOR_PILOT_V1"])
        for key in gates:  # each one says how it ended, or for the live plan where it stands
            self.assertIn("status", gates[key], key)
        dgr = gates["DGR_P1_V1_2"]
        self.assertIn("冻结（2026-12-21）", dgr["status"])
        self.assertIn("v1.1 修订于 2026-12-23", dgr["status"])
        self.assertIn("v1.2 修订于 2026-12-23", dgr["status"])
        self.assertEqual(dgr["file"], "research/protocols/dgr_p1_v1_2.md")
        protocol = (B.ROOT / dgr["file"]).read_bytes()
        self.assertEqual(hashlib.sha256(protocol).hexdigest(), dgr["sha256"])
        earlier = dgr["previous"]  # the texts frozen before stay as they were
        self.assertEqual([entry["file"] for entry in earlier],
                         ["research/protocols/dgr_p1_v1.md", "research/protocols/dgr_p1_v1_1.md"])
        for entry in earlier:
            self.assertEqual(hashlib.sha256((B.ROOT / entry["file"]).read_bytes()).hexdigest(), entry["sha256"])
        self.assertIn("1.2816", dgr["SCREEN"])
        self.assertIn("2.394", dgr["F3"])
        self.assertIn("1.96", dgr["F2"])
        mix = gates["MIXREAD_V2"]
        self.assertIn("MIX_PILOT_STOP", mix["status"])
        self.assertIn("< 40", mix["S2"])
        self.assertIn("< −40", mix["S3"])
        jia = gates["JIA_TEST_V1"]
        self.assertIn("50·n_F ≥ 3N", jia["G0"]["G0-i"])
        self.assertIn("8/100", jia["G0"]["G0-ii"])
        self.assertIn("n_nz ≥ 200", jia["G0"]["G0-iii"])
        self.assertIn("0.015N", jia["G1"]["G1-i"])
        self.assertIn("≥ −N", jia["G1"]["G1-ii"])
        self.assertIn("6/100", gates["MV_DIAG_V1"]["T0"])
        kv = gates["KV_PILOT_V1"]
        self.assertEqual(kv["file"], "research/protocols/kv_pilot_v1.md")
        self.assertEqual(hashlib.sha256((B.ROOT / kv["file"]).read_bytes()).hexdigest(), kv["sha256"])
        self.assertIn("RESEARCH_STOP", kv["status"])
        neighbor = gates["NEIGHBOR_PILOT_V1"]
        self.assertEqual(neighbor["file"], "research/protocols/neighbor_pilot_v1.md")
        self.assertEqual(hashlib.sha256((B.ROOT / neighbor["file"]).read_bytes()).hexdigest(), neighbor["sha256"])
        self.assertIn("INCONCLUSIVE", neighbor["status"])
        for key in ("EXCHANGE_PILOT_V1", "CONSENSUS_PILOT_V1"):
            self.assertIn("暂缓", gates[key]["status"])
        for key in ("P0", "P1", "P2", "AMP_GAP_P0A", "RSPO_DIAG_V1", "CONTINUAL_RLVR", "DECISION_CHECK_B0"):
            self.assertNotIn(key, gates)

    def test_motivation_matches_the_protocol(self):
        brief = (B.ROOT / "research" / "briefing.html").read_text(encoding="utf-8")
        plan = (B.ROOT / "research" / "EXPERIMENT_PLAN.md").read_text(encoding="utf-8")
        for text in (brief, plan):
            self.assertIn("同预算", text)
            self.assertIn("共享 KV", text)
            self.assertIn("相邻干扰校正首试", text)
            self.assertIn("OPEN_JUDGE", text)
            self.assertIn("INCONCLUSIVE", text)
            self.assertIn("RESEARCH_STOP", text)
            self.assertIn("DGR-P1-v1.2", text)
            self.assertIn("降档", text)
            for needle in ("研究问题与动机", "0.1016", "0.632", "0.682", "可翻转集 ≥ 6%", "SG ≥ 8 点",
                           "信号密度 ≥ 10%", "续训 100 步", "Maj@5 提升 ≥ 1.5 点", "TTRL", "不把甲写成已验证"):
                self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
