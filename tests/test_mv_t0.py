"""mv_diag_v1 trial 0: files, pre-reading checks, the readings of section 2.4 and the integer gate of section 2.5."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from work3 import mv_t0
from work3.mv_core import Infeasible
from work3.mv_selftest import expected_for, write_rspo_run


class Readings(unittest.TestCase):
    def test_item_readings(self):
        row = mv_t0.item_readings(["Paris"], ["paris", "Lyon", "lyon", "Nice", None])
        self.assertEqual((row["c"], row["m"], row["pass5"], row["maj5"], row["flip"], row["bottom"]),
                         (1, 2, 1, 0, 1, 1))
        self.assertEqual(row["kappa"], Fraction(2, 4))
        self.assertEqual(row["maj5_merged"], 0)

    def test_aliases_split_votes(self):
        row = mv_t0.item_readings(["USA", "United States"], ["usa", "united states", "canada", "canada", None])
        self.assertEqual(row["c"], 2)
        self.assertEqual(row["maj5"], 0)  # canada has two votes, each alias one
        self.assertEqual(row["maj5_merged"], Fraction(1, 2))  # merged: two against two

    def test_empty_answer_is_none(self):
        self.assertIsNone(mv_t0.vote_key(None))
        self.assertIsNone(mv_t0.vote_key(" the "))
        self.assertEqual(mv_t0.vote_key("The Paris!"), "paris")

    def test_gate_integer_form(self):
        rows = [mv_t0.item_readings(["alpha"], ["alpha", "beta", "beta", "gamma", "delta"]) for _ in range(6)]
        rows += [mv_t0.item_readings(["alpha"], ["alpha"] * 5) for _ in range(94)]
        result = mv_t0.aggregate(rows)
        self.assertEqual(result["gate"]["pass5_items"], 100)
        self.assertTrue(result["gate"]["holds"])  # SG5 = 6/100 exactly passes
        rows[0] = mv_t0.item_readings(["alpha"], ["alpha"] * 5)
        self.assertFalse(mv_t0.aggregate(rows)["gate"]["holds"])


class Files(unittest.TestCase):
    def test_missing_directory(self):
        with self.assertRaises(Infeasible) as caught:
            mv_t0.stage_files("/nonexistent-mv-run")
        self.assertEqual(caught.exception.verdict, "INFEASIBLE_T0")

    def test_pass_and_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rspo_run(tmp, "pass", 40)
            summary, examples = mv_t0.analyse(tmp, expected_for(tmp, 40))
            self.assertEqual(summary["verdict"], "PASS_T0")
            self.assertTrue(examples)
            self.assertEqual(summary["readouts"]["primary"]["all"]["items"], 40)

    def test_mismatch_and_em_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rspo_run(tmp, "fail", 40)
            summary, _ = mv_t0.analyse(tmp, expected_for(tmp, 40, wrong_em=True))
            self.assertEqual(summary["verdict"], "INFEASIBLE_T0")
            expected = expected_for(tmp, 40)
            path = Path(tmp) / "traj-s1-0.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["em"] = 1 - row["em"]
            path.write_text("\n".join([json.dumps(row)] + lines[1:]) + "\n", encoding="utf-8")
            summary, _ = mv_t0.analyse(tmp, expected)
            self.assertEqual(summary["verdict"], "INFEASIBLE_T0")
            self.assertTrue(any("recomputed EM" in item for item in summary["failed_checks"]))

    def test_world_and_rollouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rspo_run(tmp, "fail", 40)
            expected = expected_for(tmp, 40)
            path = Path(tmp) / "traj-s1opt-1.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["world"] = "sig"
            path.write_text("\n".join([json.dumps(row)] + lines[1:]) + "\n", encoding="utf-8")
            summary, _ = mv_t0.analyse(tmp, expected)
            self.assertEqual(summary["verdict"], "INFEASIBLE_T0")
            path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
            summary, _ = mv_t0.analyse(tmp, expected)
            self.assertEqual(summary["verdict"], "INFEASIBLE_T0")

    def test_frozen_expected_integers(self):
        counts = mv_t0.Expected().counts
        self.assertEqual(counts["s1"], {"em": 3396, "all_wrong": 995, "all_right": 352, "mixed": 653,
                                        "all_wrong_by_dataset": {"nq": 563, "hotpotqa": 432}})
        self.assertEqual(counts["s1opt"], {"em": 4437, "all_wrong": 813})
        self.assertEqual((mv_t0.Expected().items, mv_t0.Expected().records), (2000, 10000))


if __name__ == "__main__":
    unittest.main()
