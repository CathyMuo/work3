"""DGR-P1-v1 section 1.3: hash halves, S-sub, smoke subset, TRAIN-P and MINE, bitmaps and source runs."""

import base64
import hashlib
import unittest

from work3 import dgr_panels as dp
from work3.dgr_stats import SOURCES6, SOURCES7


def synthetic_test(per_source=800):
    rows = []
    for source in SOURCES7:
        rows += [(source, f"Question: what is item {position} of {source}?", position)
                 for position in range(per_source)]
    return rows


class Hashing(unittest.TestCase):
    def test_row_digest_by_hand(self):
        expected = hashlib.sha256(b"w3-fr-v1\nnq\nwho wrote it").hexdigest()
        self.assertEqual(dp.row_digest(dp.PREFIX_TEST, "nq", "who wrote it"), expected)
        self.assertEqual(dp.h_value(expected), int(expected[:8], 16))
        train = hashlib.sha256(b"w3-fr-v1-train\nnq\nwho wrote it").hexdigest()
        self.assertEqual(dp.row_digest(dp.PREFIX_TRAIN, "nq", "who wrote it"), train)

    def test_bits(self):
        self.assertEqual(dp.pack_bits([1, 0, 0, 0, 0, 0, 0, 0]), base64.b64encode(b"\x80").decode())
        flags = [1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1]
        self.assertEqual(dp.unpack_bits(dp.pack_bits(flags), len(flags)), flags)
        with self.assertRaises(dp.PanelError):
            dp.unpack_bits(dp.pack_bits(flags), 17)

    def test_source_runs(self):
        sources = ["a", "a", "b", "a", "a", "a"]
        runs = dp.source_runs(sources)
        self.assertEqual(runs, [["a", 0, 2], ["b", 2, 1], ["a", 3, 3]])
        self.assertEqual(dp.expand_runs(runs), sources)

    def test_order_digest(self):
        rows = [("nq", "x", 3), ("popqa", "y", None)]
        self.assertEqual(dp.order_digest(rows), hashlib.sha256(b"nq\t3\npopqa\tNone\n").hexdigest())


class TestPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_test() + [("nq", "Question: what is item 5 of nq?", 800)]  # one duplicate
        cls.test = dp.test_panels(cls.rows, expected_rows=None)

    def test_halves_follow_hash_parity(self):
        halves = {half: dp.half_panel(self.test, half) for half in ("S", "C", "ALL")}
        flat = {half: sorted(row for rows in panel.values() for row in rows) for half, panel in halves.items()}
        self.assertEqual(self.test["duplicates"], 1)
        self.assertNotIn(len(self.rows) - 1, flat["ALL"])  # the duplicate is in neither half
        self.assertEqual(sorted(flat["S"] + flat["C"]), flat["ALL"])
        for position in (0, 1, 2, 999, 4000):
            source, content, _ = self.rows[position]
            even = dp.h_value(dp.row_digest(dp.PREFIX_TEST, source, content)) % 2 == 0
            self.assertEqual(position in flat["S"], even)
            self.assertEqual(position in flat["C"], not even)

    def test_ssub(self):
        ssub = self.test["ssub_rows"]
        self.assertEqual(len(ssub), 6 * dp.SSUB_PER_SOURCE)
        s_rows = {row for rows in dp.half_panel(self.test, "S").values() for row in rows}
        for source in SOURCES6:
            mine = sorted((dp.row_digest(dp.PREFIX_TEST, s, c), p) for p, (s, c, _) in enumerate(self.rows)
                          if s == source and p in s_rows)
            expected = sorted(p for _, p in mine[:dp.SSUB_PER_SOURCE])
            self.assertEqual(sorted(p for p in ssub if self.rows[p][0] == source), expected)
        self.assertFalse(any(self.rows[p][0] == "bamboogle" for p in ssub))

    def test_smoke(self):
        smoke = self.test["smoke_rows"]
        self.assertEqual(len(smoke), 256)
        s_rows = {row for rows in dp.half_panel(self.test, "S").values() for row in rows}
        self.assertTrue(set(smoke) <= s_rows)
        for source, quota in zip(SOURCES7, dp.SMOKE_QUOTA):
            self.assertEqual(sum(1 for p in smoke if self.rows[p][0] == source), quota)

    def test_counts_and_summary(self):
        counts = self.test["counts"]
        self.assertEqual(counts["nq"]["rows"], 801)
        self.assertEqual(counts["nq"]["duplicates"], 1)
        self.assertEqual(counts["nq"]["S"] + counts["nq"]["C"], 800)
        train = dp.train_panels([("nq", f"t{p}", p) for p in range(dp.MINE_END + 5)], expected_rows=None)
        summary = dp.summary(dict(self.test, shared_source_index=1), train)
        self.assertEqual(summary["test"]["ssub_count"], 2100)
        self.assertEqual(summary["train"]["mine_count"], dp.MINE_END - dp.TRAINP_ROWS)

    def test_row_count_and_sources(self):
        with self.assertRaises(dp.PanelError):
            dp.test_panels(self.rows)  # not 51,713 rows
        with self.assertRaises(dp.PanelError):
            dp.test_panels([r for r in self.rows if r[0] != "musique"], expected_rows=None)
        with self.assertRaises(dp.PanelError):
            dp.half_panel(self.test, "X")


class TrainPanels(unittest.TestCase):
    def test_trainp_mine_and_dev(self):
        rows = [("nq" if p % 2 else "hotpotqa", f"train question {p}", p) for p in range(dp.MINE_END + 50)]
        rows.append(("nq", "train question 1", 99999))  # a duplicate of row 1
        out = dp.train_panels(rows, expected_rows=None)
        order = sorted((dp.row_digest(dp.PREFIX_TRAIN, s, c), p) for p, (s, c, _) in enumerate(rows[:-1]))
        self.assertEqual(out["duplicates"], 1)
        self.assertEqual(out["trainp_rows"], [p for _, p in order[:dp.TRAINP_ROWS]])
        self.assertEqual(out["mine_rows"], [p for _, p in order[dp.TRAINP_ROWS:dp.MINE_END]])
        self.assertEqual(out["mine_dev_rows"], sorted(p for d, p in order[dp.TRAINP_ROWS:dp.MINE_END]
                                                      if int(d[:8], 16) % 10 == 0))
        self.assertNotIn(len(rows) - 1, out["trainp_rows"] + out["mine_rows"])
        with self.assertRaises(dp.PanelError):
            dp.train_panels(rows[:100], expected_rows=None)


if __name__ == "__main__":
    unittest.main()
