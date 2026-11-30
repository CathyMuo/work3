import io
import json
import math
import os
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from work3.claim_cert_stats import (ALPHAS, CONFIGS, COST, GRID, TARGETS, aggregate, auc, binom_cdf, decide,
                                    escalated, evaluate, final_scores, fit_rule, judge_calibration, judge_errors,
                                    ltt, run_split, split_of)


def brute_cdf(f, m, p):
    return sum(math.comb(m, j) * p ** j * (1 - p) ** (m - j) for j in range(f + 1))


def synthetic_claims(n=3000, seed=1, true_rate=0.2):
    """Scores grow more informative with more passages; stage-2 configs separate true from false best."""
    generator = random.Random(seed)
    strength = {"q1": 0.6, "q3": 1.0, "q5": 1.2, "q10": 1.5, "q20": 1.8, "qa3": 1.1, "qa10": 1.6, "qa20": 1.9}
    claims = []
    for index in range(n):
        truth = generator.random() < true_rate
        stratum = "known" if truth else generator.choice(["wrong", "unknown", "partial"])
        base = generator.gauss(0, 1)
        scores = {}
        for key in CONFIGS:
            value = strength[key] * (1.5 if truth else -1.5) + base + generator.gauss(0, 1)
            scores[key] = 1 / (1 + math.exp(-value))
        claims.append({"qid": f"c{index}", "truth": truth, "stratum": stratum, "scores": scores,
                       "self_judge": scores["q20"] >= 0.5})
    return claims


class Thresholds(unittest.TestCase):
    def test_binomial_tail_matches_brute_force(self):
        for f, m, p in [(0, 10, 0.1), (3, 20, 0.1), (7, 50, 0.2), (49, 50, 0.05), (2, 5, 0.5)]:
            self.assertAlmostEqual(binom_cdf(f, m, p), brute_cdf(f, m, p), places=10)
        self.assertEqual(binom_cdf(5, 5, 0.1), 1.0)
        self.assertGreater(binom_cdf(10, 20000, 0.1), 0.0 - 1e-300)

    def test_grid_is_fixed_and_increasing(self):
        self.assertEqual(len(GRID), 50)
        self.assertTrue(all(a < b for a, b in zip(GRID, GRID[1:])))
        self.assertAlmostEqual(GRID[0], 1 / (1 + math.exp(4)))

    def test_ltt_certifies_only_clean_regions(self):
        scores = [0.999] * 200 + [0.3] * 200
        truth = [True] * 200 + [False] * 200
        threshold = ltt(scores, truth, 0.1)
        self.assertIsNotNone(threshold)
        self.assertGreater(threshold, 0.3)
        self.assertEqual(evaluate(scores, truth, threshold), {"tpr": 1.0, "kept": 0.5, "fdr": 0.0})
        self.assertIsNone(ltt([0.9] * 30, [False] * 30, 0.1))
        self.assertEqual(evaluate([0.9], [True], None)["kept"], 0.0)

    def test_ltt_controls_fdr_on_random_data(self):
        violations = 0
        for seed in range(40):
            claims = synthetic_claims(2000, seed)
            calib, test = claims[:1000], claims[1000:]
            threshold = ltt([c["scores"]["q3"] for c in calib], [c["truth"] for c in calib], 0.1)
            result = evaluate([c["scores"]["q3"] for c in test], [c["truth"] for c in test], threshold)
            violations += result["fdr"] > 0.15
        self.assertLessEqual(violations, 4)


class Policies(unittest.TestCase):
    def test_escalation_fraction_and_below_rule(self):
        generator = random.Random(3)
        stage1 = [generator.random() for _ in range(1000)]
        truth = [score > 0.7 for score in stage1]
        fitted = fit_rule(stage1, truth, 0.1, 0.3, "near")
        share = sum(escalated(score, fitted) for score in stage1) / len(stage1)
        self.assertAlmostEqual(share, 0.3, delta=0.02)
        below = fit_rule(stage1, truth, 0.1, 0.9, "below")
        centre = below["centre"]
        flagged = [score for score in stage1 if escalated(score, below)]
        self.assertTrue(all(math.log(s / (1 - s)) < centre for s in flagged))
        stage2 = [1.0 - score for score in stage1]
        scores, flags = final_scores(stage1, stage2, fitted)
        self.assertEqual(sum(flags), round(share * 1000))
        self.assertTrue(all(score == (s2 if flag else s1) for score, s1, s2, flag in zip(scores, stage1, stage2, flags)))

    def test_split_fractions(self):
        counts = {"tune": 0, "calib": 0, "test": 0}
        for index in range(20000):
            counts[split_of(f"q{index}", 0)] += 1
        self.assertAlmostEqual(counts["tune"] / 20000, 0.25, delta=0.02)
        self.assertAlmostEqual(counts["test"] / 20000, 0.5, delta=0.02)
        self.assertNotEqual(split_of("q1", 0), split_of("q1", 1)) if split_of("q1", 0) == "tune" else None

    def test_run_split_shapes_and_cost_matching(self):
        claims = synthetic_claims(4000, 7)
        result = run_split(claims, 0)
        for alpha in ALPHAS:
            uniform = result["uniform"][str(alpha)]
            self.assertEqual(set(uniform), set(CONFIGS))
            for target in TARGETS:
                cell = result["adaptive"][str(alpha)][str(target)]
                self.assertLessEqual(cell["cost"], target + 0.6)
                affordable = [row["tpr"] for row in uniform.values() if row["cost"] <= cell["cost"] + 1e-9]
                self.assertAlmostEqual(cell["gain"], cell["tpr"] - max(affordable), places=9)
        judged = run_split(claims, 0, "self_judge")
        self.assertIn("0.1", judged["uniform"])

    def test_aggregate_and_decision(self):
        claims = synthetic_claims(3000, 11)
        splits = [run_split(claims, repeat) for repeat in range(3)]
        rows = aggregate(splits)
        self.assertEqual(len(rows), len(ALPHAS) * len(TARGETS))
        self_judge = {"errors": judge_errors(claims, "self_judge"),
                      "calibration": judge_calibration([run_split(claims, r, "self_judge") for r in range(2)])}
        self.assertIn("fp_gap_wrong_unknown", self_judge["errors"])
        validity = {"claims": True}
        verdict = decide(rows, self_judge, validity)["verdict"]
        self.assertIn(verdict, {"GO", "PIVOT", "NO-GO"})
        self.assertEqual(decide(rows, self_judge, {"claims": False})["verdict"], "INCOMPLETE")
        go_row = [{"alpha": 0.1, "target": 10, "mean_gain": 0.12, "adaptive_fdr": 0.08}]
        no_judge = {"calibration": {"0.1": {"uniform_q3_ratio": 1.0}}, "errors": {"fp_gap_wrong_unknown": 0.0}}
        self.assertEqual(decide(go_row, no_judge, validity)["verdict"], "GO")
        broken = {"calibration": {"0.1": {"uniform_q3_ratio": 1.6}}, "errors": {"fp_gap_wrong_unknown": 0.12}}
        low = [{"alpha": 0.1, "target": 10, "mean_gain": 0.02, "adaptive_fdr": 0.08}]
        self.assertEqual(decide(low, broken, validity)["verdict"], "PIVOT")
        self.assertEqual(decide(low, no_judge, validity)["verdict"], "NO-GO")
        unsafe = [{"alpha": 0.1, "target": 10, "mean_gain": 0.2, "adaptive_fdr": 0.14}]
        self.assertEqual(decide(unsafe, no_judge, validity)["verdict"], "NO-GO")
        self.assertEqual(set(decide(go_row, no_judge, validity)), {"verdict", "g1_pass", "judge_pass"})

    def test_auc(self):
        self.assertEqual(auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]), 1.0)
        self.assertEqual(auc([0.5, 0.5], [False, True]), 0.5)
        self.assertIsNone(auc([0.1, 0.2], [True, True]))

    def test_costs_cover_configs(self):
        self.assertEqual(set(COST), set(CONFIGS))


class Pipeline(unittest.TestCase):
    def test_claims_and_analysis_without_gpus(self):
        import tempfile
        from pathlib import Path

        import work3.claim_cert as cc

        questions = [{"qid": f"q{i}", "question": f"Question {i}?", "prop": "occupation"} for i in range(600)]
        knownness = {f"q{i}": {"answer": "" if i == 5 else f"answer {i}", "abstains": i == 6,
                               "greedy_correct": i % 5 == 0, "stratum": "known" if i % 5 == 0 else "wrong"}
                     for i in range(600)}
        claims = cc.build_claims(questions, knownness, "run")
        self.assertEqual(len(claims), 598)
        self.assertEqual(len(cc.build_claims(questions, knownness, "smoke")), cc.SMOKE_CLAIMS)
        generator = random.Random(5)
        verified = {}
        for claim in claims:
            sign = 1.5 if claim["truth"] else -1.5
            verified[claim["qid"]] = {"scores": {key: 1 / (1 + math.exp(-(sign + generator.gauss(0, 1))))
                                                 for key in CONFIGS}}
        with tempfile.TemporaryDirectory() as folder:
            records, result = cc.analysis({"directory": Path(folder)}, claims, verified, None, "smoke")
        self.assertEqual(len(records), 598)
        self.assertEqual(result["splits"], 3)
        self.assertGreater(result["verifier"]["q20"]["auc"], 0.8)
        self.assertIsNone(result["external_judge"])


def synthetic_run(root, n=600):
    """A finished claim-cert run and its source run under `root`, shaped like claim-cert-run-j1 after the export."""
    from work3.claim_cert import AUDIT_CELLS, SOURCE_SUMMARY, SUMMARY
    from work3.claim_cert_diag import MULTI, SINGLE

    run_dir, source_dir = Path(root) / "claim-cert-run-j1", Path(root) / "answer-prior-run-v1"
    (run_dir / "audit").mkdir(parents=True)
    source_dir.mkdir()
    relations = SINGLE + MULTI
    claims = synthetic_claims(n, 9)
    for index, claim in enumerate(claims):
        claim["prop"] = relations[index % len(relations)]
        claim["judge_score"] = round(claim["scores"]["q10"], 4)
        claim["judge"] = claim["judge_score"] >= 0.5
    with (run_dir / "claims.jsonl").open("w", encoding="utf-8") as stream:
        for claim in claims:
            stream.write(json.dumps(claim) + "\n")
    summary = {"verdict": "PIVOT", "judge_gate": "external",
               "counts": {"claims": len(claims), "true": sum(claim["truth"] for claim in claims)},
               "self_judge": {"errors": judge_errors(claims, "self_judge")},
               "external_judge": {"errors": judge_errors(claims, "judge")}}
    (run_dir / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    inputs = {"provenance": {"protocol": "claim_cert_b0_v1", "source_run": source_dir.name}, "claims": len(claims)}
    (run_dir / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    items = "".join(f"## 第 {number} 条\n- 关系：genre\n- 问题：What genre is Work {number}?\n- 判断：\n\n"
                    for number in range(1, 121))
    (run_dir / "audit" / "audit.md").write_text("# 论断标签盲审（反馈 #66）\n\n" + items, encoding="utf-8")
    cells = [cell for cell, _, size in AUDIT_CELLS for _ in range(size)]
    random.Random(3).shuffle(cells)
    with (run_dir / "audit" / "audit_key.jsonl").open("w", encoding="utf-8") as stream:
        for number, cell in enumerate(cells, 1):
            stream.write(json.dumps({"item": number, "qid": f"c{number}", "cell": cell, "prop": "genre",
                                     "judge_key": "judge"}) + "\n")
    source = {"phase": "run", "verdict": "NO-GO", "note": "合成的来源运行"}
    (source_dir / SOURCE_SUMMARY).write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run_dir, source_dir


def packed_run(folder):
    """Run mode on a synthetic run; returns the run directory, the source directory and the bundle path."""
    from work3.claim_cert_diag import BUNDLE, run_diag

    run_dir, source_dir = synthetic_run(folder)
    with redirect_stdout(io.StringIO()):
        run_diag(run_dir, source_dir, 2)
    return run_dir, source_dir, run_dir / "audit" / BUNDLE


class Diagnostics(unittest.TestCase):
    def test_audit_cells(self):
        from work3.claim_cert import AUDIT_CELLS, audit_cell

        self.assertEqual(sum(size for *_, size in AUDIT_CELLS), 120)
        base = {"truth": False, "stratum": "wrong", "judge": True}
        self.assertEqual(audit_cell(base, "judge"), "A")
        self.assertEqual(audit_cell({**base, "judge": False}, "judge"), "C")
        self.assertEqual(audit_cell({**base, "stratum": "unknown"}, "judge"), "B")
        self.assertIsNone(audit_cell({**base, "stratum": "unknown", "judge": False}, "judge"))
        self.assertEqual(audit_cell({**base, "truth": True, "stratum": "known"}, "judge"), "D")

    def test_relation_split_and_diagnosis(self):
        from work3.claim_cert_diag import MULTI, SINGLE, by_relation, diagnose

        self.assertFalse(set(SINGLE) & set(MULTI))
        self.assertEqual(len(SINGLE) + len(MULTI), 16)
        claims = synthetic_claims(1200, 4)
        for index, claim in enumerate(claims):
            claim["prop"] = "occupation" if index % 2 else "father"
            claim["judge"] = claim["self_judge"]
        table = by_relation(claims, "self_judge")
        self.assertEqual(set(table), {"occupation", "father"})
        self.assertEqual(table["father"]["group"], "single")
        result = diagnose(claims, 2)
        self.assertEqual(set(result["groups"]), {"all", "single", "multi"})
        self.assertIn("exploratory_g1", result["groups"]["single"])
        self.assertIn("judge", result["groups"]["all"]["errors"])

    def test_diag_run_mode_pass(self):
        from work3.claim_cert_diag import BUNDLE, main

        with tempfile.TemporaryDirectory() as folder:
            run_dir, _ = synthetic_run(folder)
            with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": folder}), redirect_stdout(io.StringIO()) as output:
                code = main(["--run", "claim-cert-run-j1", "--splits", "2"])
            line = json.loads(output.getvalue().strip().split("\n")[-1])
            self.assertEqual((code, line["verdict"]), (0, "PASS"))
            self.assertEqual(set(line["checks"]), {"claims_match_summary", "judge_errors_match_summary",
                                                   "relations_all_grouped", "audit_export_intact",
                                                   "bundle_within_limit"})
            self.assertTrue(all(line["checks"].values()))
            for name in ("diag.json", "diag.md", BUNDLE):
                self.assertTrue((run_dir / "audit" / name).is_file())
            self.assertEqual(line["bundle_bytes"], (run_dir / "audit" / BUNDLE).stat().st_size)
            diag = json.loads((run_dir / "audit" / "diag.json").read_text(encoding="utf-8"))
            self.assertEqual(set(diag), {"relations", "groups", "meta", "checks"})
            self.assertEqual((diag["meta"]["run"], diag["meta"]["source_run"], diag["meta"]["splits"]),
                             ("claim-cert-run-j1", "answer-prior-run-v1", 2))
            self.assertEqual(diag["checks"], line["checks"])
            (run_dir / "inputs.json").unlink()
            with mock.patch.dict(os.environ, {"WIKI_RSI_ROOT": folder}), redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(["--run", "claim-cert-run-j1", "--splits", "2"]), 2)
            self.assertIn("inputs.json", error.getvalue())

    def test_diag_run_mode_fails_on_mismatch(self):
        from work3.claim_cert import SUMMARY
        from work3.claim_cert_diag import BUNDLE, run_diag

        with tempfile.TemporaryDirectory() as folder:
            run_dir, source_dir = synthetic_run(folder)
            summary = json.loads((run_dir / SUMMARY).read_text(encoding="utf-8"))
            summary["self_judge"]["errors"]["fp_wrong"] = 0.999
            (run_dir / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            key = run_dir / "audit" / "audit_key.jsonl"
            key.write_text("".join(key.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                line, code = run_diag(run_dir, source_dir, 2)
            self.assertEqual((code, line["verdict"]), (1, "FAIL"))
            self.assertFalse(line["checks"]["judge_errors_match_summary"])
            self.assertFalse(line["checks"]["audit_export_intact"])
            self.assertTrue(line["checks"]["claims_match_summary"] and line["checks"]["relations_all_grouped"])
            bundle = (run_dir / "audit" / BUNDLE).read_text(encoding="utf-8")
            self.assertIn("\nverdict: FAIL\n", bundle)

    def test_bundle_roundtrip(self):
        from work3.claim_cert import SOURCE_SUMMARY, SUMMARY
        from work3.claim_cert_diag import unpack

        with tempfile.TemporaryDirectory() as folder:
            run_dir, source_dir, bundle = packed_run(folder)
            out = Path(folder) / "unpacked"
            result = unpack(bundle, out)
            originals = {"audit/diag.md": run_dir / "audit" / "diag.md",
                         "audit/diag.json": run_dir / "audit" / "diag.json", SUMMARY: run_dir / SUMMARY,
                         "inputs.json": run_dir / "inputs.json",
                         f"answer-prior-run-v1/{SOURCE_SUMMARY}": source_dir / SOURCE_SUMMARY,
                         "audit/audit_key.jsonl": run_dir / "audit" / "audit_key.jsonl"}
            self.assertTrue(result["ok"])
            self.assertEqual([row["path"] for row in result["sections"]], list(originals))
            self.assertEqual(result["last_section"], "audit/audit_key.jsonl")
            self.assertTrue(all(row["sha256_ok"] and row["canonical_ok"] for row in result["sections"]))
            for name, path in originals.items():
                self.assertEqual((out / name).read_bytes(), path.read_bytes())
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual([row["path"] for row in result["not_included"]], ["claims.jsonl", "audit/audit.md"])
            self.assertIn("gzip_bytes", result["not_included"][0])

    def test_bundle_survives_whitespace_damage(self):
        from work3.claim_cert_diag import unpack

        with tempfile.TemporaryDirectory() as folder:
            run_dir, _, bundle = packed_run(folder)
            lines = [line.strip() for line in bundle.read_text(encoding="utf-8").split("\n")]
            damaged = Path(folder) / "pasted.txt"
            damaged.write_bytes(("回执正文：文本包如下。\r\n\r\n  厂内说明一行  \r\n" + "\r\n".join(lines)
                                 + "\r\n以上是全部内容。\r\n谢谢\r\n").encode("utf-8"))
            out = Path(folder) / "unpacked"
            result = unpack(damaged, out)
            self.assertTrue(result["ok"])
            self.assertTrue(all(row["canonical_ok"] for row in result["sections"]))
            self.assertFalse(result["sections"][1]["sha256_ok"])  # diag.json lost its indentation
            self.assertEqual(result["verdict"], "PASS")
            for name in ("audit/diag.json", "wiki_rsi_claim_cert_summary.json", "inputs.json"):
                self.assertEqual(json.loads((out / name).read_text(encoding="utf-8")),
                                 json.loads((run_dir / name).read_text(encoding="utf-8")))
            read_jsonl = lambda path: [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
                                       if line.strip()]
            self.assertEqual(read_jsonl(out / "audit" / "audit_key.jsonl"),
                             read_jsonl(run_dir / "audit" / "audit_key.jsonl"))

    def test_bundle_detects_corruption(self):
        from work3.claim_cert import SUMMARY
        from work3.claim_cert_diag import main

        with tempfile.TemporaryDirectory() as folder:
            _, _, bundle = packed_run(folder)
            text = bundle.read_text(encoding="utf-8")
            begin, end = text.index(f"===== BEGIN {SUMMARY} "), text.index(f"===== END {SUMMARY} ")
            changed = text[begin:end].replace('"claims": 600', '"claims": 601', 1)
            self.assertNotEqual(changed, text[begin:end])
            corrupt = Path(folder) / "corrupt.txt"
            corrupt.write_text(text[:begin] + changed + text[end:], encoding="utf-8")
            out = Path(folder) / "unpacked"
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--unpack", str(corrupt), "--out", str(out)]), 1)
            self.assertEqual(json.loads(output.getvalue().strip().split("\n")[-1])["canonical_mismatch"], [SUMMARY])
            self.assertTrue((out / f"{SUMMARY}.mismatch").is_file())
            self.assertFalse((out / SUMMARY).exists())
            truncated = Path(folder) / "truncated.txt"
            truncated.write_text(text[:text.rindex("===== END ")], encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(["--unpack", str(truncated), "--out", str(Path(folder) / "cut")]), 2)
            self.assertIn("END marker missing", error.getvalue())


if __name__ == "__main__":
    unittest.main()
