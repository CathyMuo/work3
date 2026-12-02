"""Post-hoc CPU diagnostics on the FEVER formal run of the plan-B second experiment (claim_cert_b1_v1, amendment 3,
item 6). None of them is a reading of the protocol's decision table: they do not change the FEVER verdict and are not
the revised retest of section 9. This module is outside the code fingerprint; the HoVer runs never import it.

Read-only on a finished run directory ($WIKI_RSI_ROOT/<run>/claims.jsonl, run_summary.json, inputs.json); writes
posthoc.json and return_bundle.txt under $WIKI_RSI_ROOT/claim-cert-b1-posthoc/. Standard library only, CPU only.

1. Checks: the per-claim scores are those of the run (10,241 claims, the formal key digest of amendment 1) and the
   earlier form of the escalation rules reproduces the run's two arm summaries. Any failure stops here: the bundle
   then carries the checks only.
2. Ties: how many scores are exactly 0, exactly 1, clipped by the logit, unparsed; the largest blocks of equal values.
3. Escalation budget: nominal against realised test escalation share and cost of the chosen policies, under the
   earlier form (from the reproduction) and under amendment 3. No retention, gain, error rate or positive-split count
   of the amended rules is computed into the output.
4. S8 (section 12, closed-book-first family): every passage-reading score fused with c0 by a logistic regression fitted
   on the tuning split; first stage c0, c1 or c3; reference built from c0 and the fused uniform configurations.

    bash scripts/run_claim_cert_b1_posthoc.sh --run claim-cert-b1-run1
    python3 -m work3.claim_cert_diag --unpack return_bundle.txt --out DIR      # home
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from work3.claim_cert_b1_stats import (ALPHAS, CHOICE, COST, NEI_OF, PARSED_MIN, PROTOCOL, STAGE2, TARGETS, UNIFORM,
                                       YES_NO, aggregate, combinations, escalate, fit_escalation, part_of,
                                       random_reference, round_floats, run_split, tie_order, uniform_reference)
from work3.claim_cert_diag import (BUNDLE, BUNDLE_LIMIT, EXIT_FAIL, EXIT_INPUT, EXIT_PASS, atomic_write, bundle_bytes,
                                   repo_revision, sha256)
from work3.claim_cert_stats import evaluate, logit, ltt, mean
from work3.wiki_rsi_progress import progress_root

RUN_NAME = "claim-cert-b1-posthoc"
RUN_ID = "claim-cert-b1-"  # prefix of the formal run directories of this protocol
ARMS = ("primary", "secondary")
SPLITS = 50
# The FEVER formal set of amendment 1 (the read-only inventory of feedback #69).
EXPECTED = {"claims": 10241, "true": 5094, "false": 5147,
            "keys_sha256": "3c851aca381d057ff9908cd66b1f92df83b317b4f0101e00dac7644edd137d24"}
TOLERANCE = 1e-6           # summaries carry 6 decimals
MISMATCHES_SHOWN = 20
S8_STAGE1 = ("c0", "c1", "c3")
S8_CONFIGS = ("c0",) + UNIFORM
FUSION = {"penalty": 1.0, "steps": 100, "tolerance": 1e-9, "halvings": 30}


# ----------------------------------------------------------------------------- inputs

class Unusable(ValueError):
    """The run directory does not hold what the diagnostics need; nothing is written."""


def read_claims(path):
    """Rows {key, truth, primary: {scores, pn, parsed}, secondary: ...}; raises Unusable on any malformed row."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                record = {"key": row["key"], "truth": row["truth"]}
                if not isinstance(record["key"], str) or not isinstance(record["truth"], bool):
                    raise TypeError("key or truth")
                for arm in ARMS:
                    scores = {config: float(row[arm]["scores"][config]) for config in YES_NO}
                    pn = {config: float(row[arm]["pn"][config]) for config in CHOICE}
                    parsed = {config: bool(row[arm]["parsed"][config]) for config in YES_NO + CHOICE}
                    if not all(math.isfinite(value) for value in list(scores.values()) + list(pn.values())):
                        raise ValueError("non-finite score")
                    record[arm] = {"scores": scores, "pn": pn, "parsed": parsed}
            except (ValueError, KeyError, TypeError) as error:
                raise Unusable(f"claims.jsonl line {number}: {type(error).__name__} {error}"[:200]) from None
            rows.append(record)
    return rows


def keys_digest(keys):
    return sha256("\n".join(sorted(keys)).encode("utf-8"))


def check_inputs(rows, summary, inputs, run):
    """Field-by-field: the claims are the formal set of the run, and the summary is that run's."""
    keys = [row["key"] for row in rows]
    truth = sum(row["truth"] for row in rows)
    found = {"claims": len(rows), "true": truth, "false": len(rows) - truth, "keys_sha256": keys_digest(keys)}
    data = inputs.get("data") if isinstance(inputs, dict) else None
    formal = data.get("formal") if isinstance(data, dict) and isinstance(data.get("formal"), dict) else {}
    checks = {"claims": found["claims"] == EXPECTED["claims"], "unique_keys": len(set(keys)) == len(keys),
              "labels": (found["true"], found["false"]) == (EXPECTED["true"], EXPECTED["false"]),
              "keys_sha256": found["keys_sha256"] == EXPECTED["keys_sha256"],
              "inputs_formal": formal.get("keys_sha256") == EXPECTED["keys_sha256"],
              "summary_run": summary.get("protocol") == PROTOCOL and summary.get("phase") == "run"
              and summary.get("run") == run and isinstance(summary.get("analysis"), dict)}
    return checks, found


def parse_rates(rows, arm):
    return {config: sum(row[arm]["parsed"][config] for row in rows) / len(rows) for config in YES_NO + CHOICE}


def arm_claims(rows, arm):
    return [{"key": row["key"], "truth": row["truth"], "scores": row[arm]["scores"], "pn": row[arm]["pn"]}
            for row in rows]


# ----------------------------------------------------------------------------- reproduction

def compare(found, expected, path="", out=None, counter=None):
    """Mismatching leaves of two JSON-like values (numbers within TOLERANCE); returns (leaves compared, mismatches)."""
    out = [] if out is None else out
    counter = [0] if counter is None else counter
    if isinstance(found, dict) and isinstance(expected, dict):
        for key in sorted(set(found) | set(expected), key=str):
            if key not in found or key not in expected:
                counter[0] += 1
                out.append({"path": f"{path}/{key}", "found": key in found, "expected": key in expected})
                continue
            compare(found[key], expected[key], f"{path}/{key}", out, counter)
    elif isinstance(found, list) and isinstance(expected, list) and len(found) == len(expected):
        for index, (left, right) in enumerate(zip(found, expected)):
            compare(left, right, f"{path}/{index}", out, counter)
    else:
        counter[0] += 1
        numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (found, expected))
        same = abs(found - expected) <= TOLERANCE if numbers else found == expected
        if not same:
            out.append({"path": path, "found": found, "expected": expected})
    return counter[0], out


def normalised(value):
    """As a summary stores it: floats to 6 decimals, then through JSON (tuples become lists)."""
    return json.loads(json.dumps(round_floats(value)))


def budget(cells, target):
    """Nominal against realised escalation of the chosen policies over the splits of one alpha and target."""
    nominal = {(first, second): fraction for first, second, fraction in combinations(target)}
    rows = [cell for cell in cells if cell.get("status", "ok") == "ok" and cell.get("first")]
    if not rows:
        return {"evaluated": 0}
    shares = [nominal[(cell["first"], cell["second"])] for cell in rows]
    costs = [COST[cell["first"]] + share * COST[cell["second"]] for cell, share in zip(rows, shares)]
    return {"evaluated": len(rows), "nominal_share": mean(shares),
            "test_share": mean(cell["escalated"] for cell in rows),
            "nominal_cost": mean(costs), "test_cost": mean(cell["cost"] for cell in rows),
            "largest_share_excess": max(cell["escalated"] - share for cell, share in zip(rows, shares)),
            "rules": dict(Counter(cell["rule"] for cell in rows)),
            "policies": dict(Counter(f"{cell['first']}->{cell['second']}:{cell['rule']}" for cell in rows))}


def budget_table(splits):
    """budget() for every alpha and target of a list of split results (or of their reduced cells)."""
    return {str(alpha): {str(target): budget([split["adaptive"][str(alpha)][str(target)] for split in splits], target)
                         for target in TARGETS} for alpha in ALPHAS}


def reduced(result):
    """Only what the amended budget may report: policy, realised escalation share and cost."""
    return {"adaptive": {alpha: {target: {key: cell.get(key) for key in ("status", "first", "second", "rule",
                                                                          "escalated", "cost")}
                                          for target, cell in cells.items()}
                         for alpha, cells in result["adaptive"].items()}}


# ----------------------------------------------------------------------------- ties

def blocks(values, top=3):
    return [[value, count] for value, count in Counter(values).most_common(top)]


def tie_counts(rows):
    result = {}
    for arm in ARMS:
        entry = {}
        for config in YES_NO:
            values = [row[arm]["scores"][config] for row in rows]
            entry[config] = {"exact_0": sum(value == 0.0 for value in values),
                             "exact_1": sum(value == 1.0 for value in values),
                             "below_1e-6": sum(value < 1e-6 for value in values),
                             "above_1-1e-6": sum(value > 1.0 - 1e-6 for value in values),
                             "exact_0.5": sum(value == 0.5 for value in values),
                             "unparsed": sum(not row[arm]["parsed"][config] for row in rows),
                             "distinct": len(set(values)), "largest_blocks": blocks(values)}
        for config in CHOICE:
            values = [row[arm]["pn"][config] for row in rows]
            entry[config] = {"exact_0": sum(value == 0.0 for value in values),
                             "exact_third": sum(value == 1 / 3 for value in values),
                             "unparsed": sum(not row[arm]["parsed"][config] for row in rows),
                             "distinct": len(set(values)), "largest_blocks": blocks(values)}
        result[arm] = entry
    return result


# ----------------------------------------------------------------------------- S8

def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def softplus(value):
    return value + math.log1p(math.exp(-value)) if value > 0 else math.log1p(math.exp(value))


def solve3(matrix, vector):
    """Gaussian elimination with partial pivoting for a 3 x 3 system."""
    rows = [list(row) + [value] for row, value in zip(matrix, vector)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda index: abs(rows[index][column]))
        if rows[pivot][column] == 0.0:
            raise ZeroDivisionError("singular")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for index in range(column + 1, 3):
            factor = rows[index][column] / rows[column][column]
            for position in range(column, 4):
                rows[index][position] -= factor * rows[column][position]
    solution = [0.0] * 3
    for index in (2, 1, 0):
        solution[index] = (rows[index][3] - sum(rows[index][position] * solution[position]
                                                for position in range(index + 1, 3))) / rows[index][index]
    return solution


def fit_logistic(x1, x2, labels, penalty=FUSION["penalty"], steps=FUSION["steps"], tolerance=FUSION["tolerance"]):
    """P(true) = sigmoid(w0 + w1 x1 + w2 x2) by penalised maximum likelihood (penalty / 2 * (w1^2 + w2^2)); Newton
    steps from zero, halved while the penalised likelihood would fall. Returns (weights, status) with status
    'converged', 'not_converged' (weights of the last step) or 'fallback' (None: the fit broke down numerically,
    with non-finite weights or a singular curvature matrix; the caller then uses ck unfused)."""
    def objective(weights):
        total = 0.0
        for a, b, y in zip(x1, x2, labels):
            z = weights[0] + weights[1] * a + weights[2] * b
            total += (z if y else 0.0) - softplus(z)
        return total - 0.5 * penalty * (weights[1] ** 2 + weights[2] ** 2)

    weights, current = [0.0, 0.0, 0.0], None
    try:
        current = objective(weights)
        for _ in range(steps):
            gradient = [0.0, 0.0, 0.0]
            hessian = [[0.0] * 3 for _ in range(3)]
            for a, b, y in zip(x1, x2, labels):
                p = sigmoid(weights[0] + weights[1] * a + weights[2] * b)
                features, weight = (1.0, a, b), p * (1.0 - p)
                for i in range(3):
                    gradient[i] += (float(y) - p) * features[i]
                    for j in range(3):
                        hessian[i][j] += weight * features[i] * features[j]
            gradient[1] -= penalty * weights[1]
            gradient[2] -= penalty * weights[2]
            hessian[1][1] += penalty
            hessian[2][2] += penalty
            step = solve3(hessian, gradient)
            scale = 1.0
            for _ in range(FUSION["halvings"]):
                trial = [weight + scale * delta for weight, delta in zip(weights, step)]
                value = objective(trial)
                if value >= current - 1e-12:
                    break
                scale /= 2
            change = max(abs(new - old) for new, old in zip(trial, weights))
            weights, current = trial, value
            if not all(math.isfinite(weight) for weight in weights):
                return None, "fallback"
            if change < tolerance:
                return weights, "converged"
        return weights, "not_converged"
    except (ZeroDivisionError, OverflowError, ValueError):
        return None, "fallback"


def combinations_s8(target, stage1=S8_STAGE1):
    """(first, second, fraction) with first in c0 / c1 / c3 and second in c5 / c10 / c20; fraction capped at 1."""
    rows = []
    for first in stage1:
        for second in STAGE2:
            fraction = (target - COST[first]) / COST[second]
            if fraction > 0:
                rows.append((first, second, min(1.0, fraction)))
    return rows


def fused_rows(claims, tune):
    """Per-claim S8 scores: raw c0 and, for every depth k, the fusion of c0 and ck fitted on the tuning claims."""
    weights, status = {}, {}
    closed = [logit(claim["scores"]["c0"]) for claim in tune]
    labels = [claim["truth"] for claim in tune]
    for key in UNIFORM:
        weights[key], status[key] = fit_logistic(closed, [logit(claim["scores"][key]) for claim in tune], labels)
    rows = []
    for claim in claims:
        scores = {"c0": claim["scores"]["c0"]}
        x1 = logit(claim["scores"]["c0"])
        for key in UNIFORM:
            w = weights[key]
            scores[key] = (claim["scores"][key] if w is None
                           else sigmoid(w[0] + w[1] * x1 + w[2] * logit(claim["scores"][key])))
        rows.append({"key": claim["key"], "truth": claim["truth"], "scores": scores, "pn": claim["pn"],
                     "group": claim.get("group")})
    return rows, weights, status


def s8_flags(rows, first, fitted, ties):
    return [escalate(fitted, row["scores"][first], row["pn"][NEI_OF[first]] if first in NEI_OF else 0.0,
                     ties[row["key"]]) for row in rows]


def s8_policy(rows, first, second, fitted, ties):
    flags = s8_flags(rows, first, fitted, ties)
    scores = [row["scores"][second] if flag else row["scores"][first] for row, flag in zip(rows, flags)]
    share = sum(flags) / len(flags) if flags else 0.0
    return scores, share, COST[first] + share * COST[second]


def s8_split(claims, repeat, nei=True, alphas=ALPHAS, targets=TARGETS):
    """S8 on one split: fused uniform reference (c0 and f1..f20) and the closed-book-first policy family."""
    parts = {"tune": [], "calib": [], "test": []}
    for claim in claims:
        parts[part_of(claim, repeat)].append(claim)
    rows, weights, status = fused_rows(claims, parts["tune"])
    by_key = {row["key"]: row for row in rows}
    tune, calib, test = ([by_key[claim["key"]] for claim in parts[name]] for name in ("tune", "calib", "test"))
    ties = {row["key"]: tie_order(repeat, row["key"]) for row in rows}
    labels = lambda subset: [row["truth"] for row in subset]
    column = lambda subset, key: [row["scores"][key] for row in subset]
    truth_test, pooled = labels(test), tune + calib
    result = {"repeat": repeat, "fusion": {key: {"status": status[key], "weights": weights[key]} for key in UNIFORM},
              "uniform": {}, "adaptive": {}}
    for alpha in alphas:
        uniform = {}
        for key in S8_CONFIGS:
            threshold = ltt(column(pooled, key), labels(pooled), alpha)
            uniform[key] = {**evaluate(column(test, key), truth_test, threshold), "threshold": threshold}
        points = [(COST[key], uniform[key]["tpr"] or 0.0) for key in S8_CONFIGS]
        adaptive = {}
        for target in targets:
            if not tune or not calib or not test or not any(truth_test):
                adaptive[str(target)] = {"status": "empty_split"}
                continue
            best = None
            for first, second, fraction in combinations_s8(target):
                rules = ("near", "below", "nei") if nei and first in NEI_OF else ("near", "below")
                for rule in rules:
                    pn = [row["pn"][NEI_OF[first]] if first in NEI_OF else 0.0 for row in tune]
                    fitted = fit_escalation(rule, column(tune, first), pn, labels(tune), alpha, fraction,
                                            [ties[row["key"]] for row in tune])
                    scores, _, cost = s8_policy(tune, first, second, fitted, ties)
                    tuned = evaluate(scores, labels(tune), ltt(scores, labels(tune), alpha))
                    rank = (tuned["tpr"] or 0.0, -cost, first, second, rule)
                    if best is None or rank > best[0]:
                        best = (rank, first, second, rule, fitted)
            _, first, second, rule, fitted = best
            calib_scores, _, _ = s8_policy(calib, first, second, fitted, ties)
            threshold = ltt(calib_scores, labels(calib), alpha)
            test_scores, share, cost = s8_policy(test, first, second, fitted, ties)
            outcome = evaluate(test_scores, truth_test, threshold)
            retention = outcome["tpr"] or 0.0
            adaptive[str(target)] = {"status": "ok", **outcome, "cost": cost, "escalated": share, "first": first,
                                     "second": second, "rule": rule,
                                     "gain": retention - uniform_reference(points, cost),
                                     "gain_random": retention - random_reference(points, cost)}
        result["uniform"][str(alpha)] = uniform
        result["adaptive"][str(alpha)] = adaptive
    return result


def s8_summary(splits):
    total = len(splits)
    fusion = {}
    for key in UNIFORM:
        states = Counter(split["fusion"][key]["status"] for split in splits)
        fitted = [split["fusion"][key]["weights"] for split in splits if split["fusion"][key]["weights"]]
        fusion[key] = {"converged": states.get("converged", 0), "not_converged": states.get("not_converged", 0),
                       "fallback": states.get("fallback", 0),
                       "mean_weights": [mean(weights[index] for weights in fitted) for index in range(3)]
                       if fitted else None}
    uniform, targets = {}, []
    for alpha in ALPHAS:
        key = str(alpha)
        uniform[key] = {config: {"tpr": mean(split["uniform"][key][config]["tpr"] for split in splits),
                                 "fdr": mean(split["uniform"][key][config]["fdr"] for split in splits),
                                 "certified": sum(split["uniform"][key][config]["threshold"] is not None
                                                  for split in splits)}
                        for config in S8_CONFIGS}
        for target in TARGETS:
            cells = [split["adaptive"][key][str(target)] for split in splits]
            done = [cell for cell in cells if cell["status"] == "ok"]
            row = {"alpha": alpha, "target": target, "splits": total, "evaluated": len(done)}
            if done:
                gains = [cell["gain"] for cell in done]
                row.update({"mean_gain": mean(gains), "mean_gain_random": mean(cell["gain_random"] for cell in done),
                            "positive_splits": sum(gain > 0 for gain in gains),
                            "adaptive_tpr": mean(cell["tpr"] for cell in done),
                            "adaptive_fdr": mean(cell["fdr"] for cell in done),
                            "adaptive_cost": mean(cell["cost"] for cell in done),
                            "escalated": mean(cell["escalated"] for cell in done),
                            "closed_book_first": sum(cell["first"] == "c0" for cell in done),
                            "policies": dict(Counter(f"{c['first']}->{c['second']}:{c['rule']}" for c in done))})
            targets.append(row)
    return {"splits": total, "fusion": fusion, "uniform": uniform, "targets": targets}


# ----------------------------------------------------------------------------- driver

_ARMS, _NEI = None, None


def _init(arms, nei):
    global _ARMS, _NEI
    _ARMS, _NEI = arms, nei


def _job(job):
    kind, arm, repeat = job
    if kind == "reproduce":
        return run_split(_ARMS[arm], repeat, nei=_NEI[arm], tie_break=False)
    if kind == "amended":
        return reduced(run_split(_ARMS[arm], repeat, nei=_NEI[arm], tie_break=True))
    return s8_split(_ARMS[arm], repeat, nei=_NEI[arm])


def diagnose(rows, summary, splits=SPLITS, workers=None):
    """The readings of item 6 after the input checks: reproduction first, the rest only if it holds."""
    arms = {arm: arm_claims(rows, arm) for arm in ARMS}
    nei = {arm: all(rate >= PARSED_MIN for config, rate in parse_rates(rows, arm).items() if config in CHOICE)
           for arm in ARMS}
    jobs = [(kind, arm, repeat) for kind in ("reproduce", "amended", "s8") for arm in ARMS for repeat in range(splits)]
    with ProcessPoolExecutor(max_workers=workers or max(1, min(16, os.cpu_count() or 1)), initializer=_init,
                             initargs=(arms, nei)) as pool:
        results = list(pool.map(_job, jobs))
    grouped = {}
    for (kind, arm, _), result in zip(jobs, results):
        grouped.setdefault((kind, arm), []).append(result)
    reproduction, ok = {}, True
    for arm in ARMS:
        expected = summary["analysis"]["arms"][arm]["aggregate"]
        leaves, mismatches = compare(normalised(aggregate(grouped[("reproduce", arm)])), expected)
        reproduction[arm] = {"leaves": leaves, "mismatches": len(mismatches),
                             "first_mismatches": mismatches[:MISMATCHES_SHOWN]}
        ok = ok and not mismatches
    readings = {"nei_usable": nei, "ties": tie_counts(rows)}
    if ok:
        readings.update({
            "earlier_form_budget": {arm: budget_table(grouped[("reproduce", arm)]) for arm in ARMS},
            "amended_budget": {arm: budget_table(grouped[("amended", arm)]) for arm in ARMS},
            "s8": {arm: s8_summary(grouped[("s8", arm)]) for arm in ARMS}})
    return ok, reproduction, readings


def run_posthoc(run, out_dir, splits=SPLITS, workers=None):
    """Returns (final line, exit code). Raises Unusable when the run directory lacks a needed file."""
    started = monotonic()
    run_dir = progress_root() / run
    paths = {name: run_dir / name for name in ("claims.jsonl", "run_summary.json", "inputs.json")}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise Unusable(f"{run_dir} lacks " + ", ".join(missing))
    try:
        summary = json.loads(paths["run_summary.json"].read_text(encoding="utf-8"))
        inputs = json.loads(paths["inputs.json"].read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise Unusable(f"summary or inputs unreadable: {type(error).__name__}") from None
    rows = read_claims(paths["claims.jsonl"])
    checks, found = check_inputs(rows, summary, inputs, run)
    claims_bytes = paths["claims.jsonl"].read_bytes()
    body = {"protocol": PROTOCOL, "amendment": 3, "item": 6, "run": run, "repo_revision": repo_revision(),
            "source": {"claims_bytes": len(claims_bytes), "claims_sha256": sha256(claims_bytes),
                       "summary_sha256": sha256(paths["run_summary.json"].read_bytes()),
                       "run_code_fingerprint": (summary.get("provenance") or {}).get("code_fingerprint"),
                       "run_verdict": summary.get("verdict"), "found": found},
            "checks": dict(checks)}
    reproduced = False
    if all(checks.values()):
        reproduced, reproduction, readings = diagnose(rows, summary, splits, workers)
        body.update({"reproduction": reproduction, **readings})
    checks = {"inputs_ok": all(checks.values()), "reproduced": reproduced}
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def assemble(within):
        final = {**checks, "bundle_within_limit": within}
        verdict = "PASS" if all(final.values()) else "FAIL"
        data = json.dumps(round_floats({**body, "verdict": verdict, "acceptance": final,
                                        "seconds": round(monotonic() - started, 1)}),
                          ensure_ascii=True, indent=1) + "\n"
        sections = [("posthoc.json", data.encode("ascii"))]
        header = {"run": RUN_NAME, "protocol": PROTOCOL, "source_run": run,
                  "repo_revision": body["repo_revision"] or "unknown", "created_utc": created, "verdict": verdict,
                  "checks": json.dumps(final), "sections": json.dumps([name for name, _ in sections])}
        return final, verdict, sections, bundle_bytes(header, sections)

    final, verdict, sections, bundle = assemble(True)
    if len(bundle) > BUNDLE_LIMIT:
        final, verdict, sections, bundle = assemble(False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(out_dir / "posthoc.json", sections[0][1])
    atomic_write(out_dir / BUNDLE, bundle)
    line = {"verdict": verdict, "checks": final, "bundle": str(out_dir / BUNDLE), "bundle_bytes": len(bundle),
            "bundle_sha256": sha256(bundle), "seconds": round(monotonic() - started, 1)}
    return line, EXIT_PASS if verdict == "PASS" else EXIT_FAIL


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="the finished formal run, e.g. claim-cert-b1-run1")
    parser.add_argument("--out", type=Path, help=f"output directory (default: $WIKI_RSI_ROOT/{RUN_NAME})")
    parser.add_argument("--workers", type=int, help="CPU processes (default: up to 16)")
    parser.add_argument("--splits", type=int, default=SPLITS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    name = args.run
    if not name.startswith(RUN_ID) or name == RUN_NAME or "/" in name or not all(
            char.isalnum() or char == "-" for char in name):
        parser.error("--run must name a formal run directory claim-cert-b1-<name>")
    out = args.out or progress_root() / RUN_NAME
    if Path(out).resolve() == (progress_root() / name).resolve():
        parser.error("--out must not be the run directory")
    try:
        line, code = run_posthoc(name, out, args.splits, args.workers)
    except Unusable as error:
        print(json.dumps({"verdict": "UNUSABLE", "error": str(error)}), flush=True)
        return EXIT_INPUT
    print(json.dumps(line, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
