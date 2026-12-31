import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from work3 import board as B


class ParseTest(unittest.TestCase):
    def test_markdown_escapes_and_renders(self):
        h = B.md_to_html("# T\n\n| a | b |\n| --- | --- |\n| `x` | <s> |\n\n- one\n  cont\n- **two**\n\npara [l](u)")
        self.assertIn("<table>", h); self.assertIn("&lt;s&gt;", h); self.assertIn("<code>x</code>", h)
        self.assertIn("<li>one cont</li>", h); self.assertIn("<b>two</b>", h)
        self.assertNotIn("<s>", h)

    def test_research_reads_repo_files(self):
        r = B.research(B.ROOT)
        self.assertIn("<table>", r["plan_html"])
        self.assertTrue(r["decisions"])
        self.assertIn("frozen_gates", r["state"])


class ServerTest(unittest.TestCase):
    def test_http_endpoints(self):
        board = B.Board()
        from http.server import ThreadingHTTPServer
        srv = ThreadingHTTPServer(("127.0.0.1", 0), B.make_handler(board))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            page = urllib.request.urlopen(base + "/").read().decode()
            self.assertIn("/api/state", page)
            self.assertIn("当前无运行卡", page)
            st = json.loads(urllib.request.urlopen(base + "/api/state").read())
            self.assertEqual(st["runs"], [])                      # no run cards, and no run directory is read
            self.assertEqual([p["key"] for p in st["roadmap"]["phases"]],
                             ["explore", "newdir", "dgr1", "candidate_pilots", "kv_pilot", "neighbor_pilot", "writing"])
            self.assertNotIn("roadmap_history", st)
            res = json.loads(urllib.request.urlopen(base + "/api/research").read())
            self.assertIn("plan_html", res)
            brief = urllib.request.urlopen(base + "/api/briefing").read().decode()
            self.assertIn("jia_test_v1", brief)
            self.assertIn("研究问题与动机", brief)
            for gone in ("/api/log?run=p0", "/api/metrics?run=p0&stage=x", "/api/stages?run=p0",
                         "/api/history", "/api/rewardlog?run=p0", "/api/wiki-rsi"):
                with self.assertRaises(urllib.error.HTTPError, msg=gone) as cm:
                    urllib.request.urlopen(base + gone)
                self.assertEqual(cm.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()


class EmptyBoardTest(unittest.TestCase):
    def test_no_state_and_no_run_directory_do_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            board = B.Board(root=Path(d))
            st = board.state()
            self.assertEqual(st["runs"], [])
            self.assertEqual(st["roadmap"]["phases"], [])
            json.dumps(st)
            r = B.research(Path(d))
            self.assertEqual((r["plan_html"], r["state"], r["decisions"]), ("", {}, []))


if __name__ == "__main__":
    unittest.main()
