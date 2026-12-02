import hashlib
import io
import json
import math
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from work3 import claim_cert_b1_posthoc as posthoc
from work3.claim_cert_b1_stats import (ALPHAS, CHOICE, TARGETS, UNIFORM, YES_NO, aggregate, round_floats, run_split,
                                       uniform_reference)
from work3.claim_cert_diag import unpack

FORBIDDEN = ("tpr", "gain", "fdr", "positive", "retention", "kept", "threshold", "ideal", "reference")


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def scored(rng, truth, depth, strong):
    """One yes / no score that sharpens with depth; extreme scores snap to exactly 0 or 1, as when Yes or No is
    missing from the top 20 candidates."""
    centre = (1.0 + 0.4 * depth) * (1 if truth else -1) * (2.0 if strong else 1.0)
    value = sigmoid(centre + rng.gauss(0, 1.5))
    return 0.0 if value < 0.03 else 1.0 if value > 0.97 else value


def synthetic_rows(n, seed):
    rng = random.Random(seed)
    rows = []
    for index in range(n):
        truth = rng.random() < 0.5
        row = {"key": f"fever_dev:dev_{index}", "truth": truth}
        for arm, strong in (("primary", False), ("secondary", True)):
            scores = {"c0": scored(rng, truth, 0, strong)}
            scores.update({config: scored(rng, truth, depth, strong)
                           for config, depth in zip(UNIFORM, (1, 2, 3, 3.5, 3.6))})
            pn = {config: (0.0 if rng.random() < 0.4 else rng.random()) for config in CHOICE}
            row[arm] = {"scores": scores, "pn": pn, "choice": {}, "parsed": {key: True for key in YES_NO + CHOICE}}
        rows.append(row)
    return rows


def write_run(directory, rows, run, splits):
    """A finished formal run as the entry writes it: claims.jsonl, run_summary.json (earlier rule form) and
    inputs.json."""
    directory.mkdir(parents=True)
    (directory / "claims.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="ascii")
    arms = {}
    for arm in ("primary", "secondary"):
        claims = [{"key": row["key"], "truth": row["truth"], "scores": row[arm]["scores"], "pn": row[arm]["pn"]}
                  for row in rows]
        arms[arm] = {"aggregate": aggregate([run_split(claims, repeat, tie_break=False) for repeat in range(splits)])}
    summary = {"protocol": "claim_cert_b1_v1", "phase": "run", "run": run, "verdict": "UNTESTABLE_NO_HEADROOM",
               "analysis": {"arms": arms}, "provenance": {"code_fingerprint": "f" * 64}}
    (directory / "run_summary.json").write_text(json.dumps(round_floats(summary), indent=2), encoding="ascii")
    digest = hashlib.sha256("\n".join(sorted(row["key"] for row in rows)).encode()).hexdigest()
    (directory / "inputs.json").write_text(json.dumps({"data": {"formal": {"keys_sha256": digest}}}),
                                           encoding="ascii")
    truth = sum(row["truth"] for row in rows)
    return {"claims": len(rows), "true": truth, "false": len(rows) - truth, "keys_sha256": digest}


def keys_in(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from keys_in(item, f"{path}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from keys_in(item, path)


class Logistic(unittest.TestCase):
    def test_recovers_known_weights(self):
        rng = random.Random(1)
        x1 = [rng.gauss(0, 2) for _ in range(5000)]
        x2 = [rng.gauss(0, 2) for _ in range(5000)]
        labels = [rng.random() < sigmoid(0.5 + 1.2 * a + 0.8 * b) for a, b in zip(x1, x2)]
        weights, status = posthoc.fit_logistic(x1, x2, labels)
        self.assertEqual(status, "converged")
        for found, true in zip(weights, (0.5, 1.2, 0.8)):
            self.assertAlmostEqual(found, true, delta=0.15)

    def test_not_converged_and_fallback(self):
        rng = random.Random(2)
        x1, x2 = [rng.gauss(0, 1) for _ in range(500)], [rng.gauss(0, 1) for _ in range(500)]
        labels = [rng.random() < sigmoid(3 * a - 2 * b) for a, b in zip(x1, x2)]
        weights, status = posthoc.fit_logistic(x1, x2, labels, steps=2)
        self.assertEqual(status, "not_converged")  # the weights of the last step are kept
        self.assertTrue(all(math.isfinite(weight) for weight in weights))
        # one label only: the unpenalised intercept runs off until the curvature vanishes
        self.assertEqual(posthoc.fit_logistic([0.1, -0.2, 0.3], [1.0, 2.0, -1.0], [True, True, True]),
                         (None, "fallback"))
        self.assertEqual(posthoc.fit_logistic([], [], []), (None, "fallback"))

    def test_solver(self):
        solution = posthoc.solve3([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]], [3.0, 5.0, 5.0])
        for found, true in zip(solution, (1.0, 1.0, 1.0)):
            self.assertAlmostEqual(found, true)


class Pieces(unittest.TestCase):
    def test_compare_within_tolerance(self):
        expected = {"a": 0.123456, "b": [1, {"c": "x"}], "d": None}
        self.assertEqual(posthoc.compare({"a": 0.1234564, "b": [1, {"c": "x"}], "d": None}, expected), (4, []))
        leaves, mismatches = posthoc.compare({"a": 0.1235, "b": [1, {"c": "y"}], "e": 1}, expected)
        self.assertEqual([row["path"] for row in mismatches], ["/a", "/b/1/c", "/d", "/e"])

    def test_combinations_and_ties(self):
        self.assertEqual([(a, b) for a, b, _ in posthoc.combinations_s8(3)][:3],
                         [("c0", "c5"), ("c0", "c10"), ("c0", "c20")])
        self.assertAlmostEqual(dict(((a, b), f) for a, b, f in posthoc.combinations_s8(10))[("c0", "c10")], 1.0)
        rows = synthetic_rows(300, 2)
        ties = posthoc.tie_counts(rows)
        c1 = ties["primary"]["c1"]
        self.assertEqual(c1["exact_0"] + c1["exact_1"] + sum(0.0 < row["primary"]["scores"]["c1"] < 1.0
                                                             for row in rows), 300)
        self.assertEqual(c1["below_1e-6"], c1["exact_0"])
        self.assertEqual(ties["secondary"]["n1"]["exact_0"],
                         sum(row["secondary"]["pn"]["n1"] == 0.0 for row in rows))

    def test_s8_split_reads_against_the_fused_reference(self):
        rows = synthetic_rows(1600, 3)
        claims = posthoc.arm_claims(rows, "primary")
        result = posthoc.s8_split(claims, 0)
        self.assertEqual(set(result["fusion"]), set(UNIFORM))
        for alpha in ALPHAS:
            uniform = result["uniform"][str(alpha)]
            self.assertEqual(set(uniform), {"c0", *UNIFORM})
            points = [(posthoc.COST[key], uniform[key]["tpr"] or 0.0) for key in posthoc.S8_CONFIGS]
            for target in TARGETS:
                cell = result["adaptive"][str(alpha)][str(target)]
                self.assertIn(cell["first"], posthoc.S8_STAGE1)
                self.assertAlmostEqual(cell["gain"], (cell["tpr"] or 0.0) - uniform_reference(points, cell["cost"]))
                self.assertGreaterEqual(cell["gain"] - cell["gain_random"], -1e-12)
        summary = posthoc.s8_summary([result, posthoc.s8_split(claims, 1)])
        self.assertEqual(summary["splits"], 2)
        self.assertEqual(sum(summary["fusion"]["c5"][state] for state in ("converged", "not_converged", "fallback")), 2)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name) / "progress"
        self.rows = synthetic_rows(1200, 5)
        expected = write_run(self.root / "claim-cert-b1-run1", self.rows, "claim-cert-b1-run1", 3)
        for patcher in (mock.patch.dict(posthoc.EXPECTED, expected),
                        mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": str(self.root)})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_main(self, *extra):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = posthoc.main(["--run", "claim-cert-b1-run1", "--splits", "3", "--workers", "2", *extra])
        return code, json.loads(stdout.getvalue().strip().splitlines()[-1])

    def test_passes_and_reports_only_the_agreed_readings(self):
        before = {path.name: path.read_bytes() for path in (self.root / "claim-cert-b1-run1").iterdir()}
        code, line = self.run_main()
        out = self.root / posthoc.RUN_NAME
        self.assertEqual((code, line["verdict"], line["checks"]),
                         (0, "PASS", {"inputs_ok": True, "reproduced": True, "bundle_within_limit": True}))
        self.assertEqual(before, {path.name: path.read_bytes() for path in (self.root / "claim-cert-b1-run1").iterdir()})
        bundle = (out / "return_bundle.txt").read_bytes()
        self.assertTrue(bundle.isascii())
        self.assertNotIn(self.folder.name, bundle.decode("ascii"))
        report = unpack(out / "return_bundle.txt", Path(self.folder.name) / "unpacked")
        self.assertEqual((report["ok"], [row["path"] for row in report["sections"]]), (True, ["posthoc.json"]))
        body = json.loads((out / "posthoc.json").read_text(encoding="ascii"))
        self.assertEqual(body["reproduction"]["primary"]["mismatches"], 0)
        self.assertGreater(body["reproduction"]["primary"]["leaves"], 100)
        self.assertEqual(set(body), {"protocol", "amendment", "item", "run", "repo_revision", "source", "checks",
                                     "reproduction", "nei_usable", "ties", "earlier_form_budget", "amended_budget",
                                     "s8", "verdict", "acceptance", "seconds"})
        # amendment 3, item 6.4: the amended rules report escalation share and cost only
        names = {path.rsplit("/", 1)[-1] for path in keys_in(body["amended_budget"])}
        self.assertFalse([name for name in names if any(word in name for word in FORBIDDEN)])
        amended = body["amended_budget"]["primary"]["0.1"]
        earlier = body["earlier_form_budget"]["primary"]["0.1"]
        for target in ("3", "5", "10"):
            self.assertLessEqual(amended[target]["test_share"], amended[target]["nominal_share"] + 0.06)
        self.assertEqual({earlier[target]["evaluated"] for target in ("3", "5", "10")}, {3})
        self.assertIn("mean_gain", body["s8"]["primary"]["targets"][0])

    def test_a_changed_summary_fails_without_readings(self):
        path = self.root / "claim-cert-b1-run1" / "run_summary.json"
        summary = json.loads(path.read_text(encoding="ascii"))
        summary["analysis"]["arms"]["secondary"]["aggregate"]["targets"][4]["mean_gain"] += 0.01
        path.write_text(json.dumps(summary), encoding="ascii")
        code, line = self.run_main()
        body = json.loads((self.root / posthoc.RUN_NAME / "posthoc.json").read_text(encoding="ascii"))
        self.assertEqual((code, line["verdict"], line["checks"]["reproduced"]), (1, "FAIL", False))
        self.assertEqual(body["reproduction"]["secondary"]["mismatches"], 1)
        self.assertTrue(body["reproduction"]["secondary"]["first_mismatches"][0]["path"].endswith("/mean_gain"))
        self.assertFalse({"earlier_form_budget", "amended_budget", "s8"} & set(body))

    def test_other_claims_stop_before_any_reading(self):
        with mock.patch.dict(posthoc.EXPECTED, {"keys_sha256": "0" * 64}):
            code, line = self.run_main()
        body = json.loads((self.root / posthoc.RUN_NAME / "posthoc.json").read_text(encoding="ascii"))
        self.assertEqual((code, line["checks"]["inputs_ok"]), (1, False))
        self.assertFalse(body["checks"]["keys_sha256"])
        self.assertFalse({"reproduction", "ties", "s8", "amended_budget"} & set(body))

    def test_missing_files_and_bad_arguments(self):
        (self.root / "claim-cert-b1-run1" / "claims.jsonl").unlink()
        code, line = self.run_main()
        self.assertEqual((code, line["verdict"]), (2, "UNUSABLE"))
        self.assertIn("claims.jsonl", line["error"])
        self.assertFalse((self.root / posthoc.RUN_NAME).exists())
        with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            for bad in (["--run", "../x"], ["--run", "claim-cert-b1-posthoc"], ["--run", "other-run"],
                        ["--run", "claim-cert-b1-run1", "--out", str(self.root / "claim-cert-b1-run1")]):
                with self.assertRaises(SystemExit):
                    posthoc.main(bad)


if __name__ == "__main__":
    unittest.main()
