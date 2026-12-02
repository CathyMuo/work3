"""Statistics of the plan-B second experiment (claim_cert_b1_v1): splits, uniform and adaptive two-stage policies, the
three escalation rules, the uniform-depth and random-allocation references, the ideal escalation gain, premises,
G1, the decision table, judge readouts and the label-noise floor of the pre-audit.

Frozen protocol: research/protocols/claim_cert_b1.md. Standard library only, so every rule is unit-tested on CPU.
The certified threshold (exact binomial test over the fixed grid, Bonferroni, delta 0.1), the distance of the near /
below rules and their first-experiment form are imported unchanged from the first experiment; nothing here edits
that module or its tables.

Amendment 3 (tie order): every escalation rule takes exactly ceil(fraction * n) tuning claims in the order of its
primary key (near / below: logit distance to the centre, ascending; nei: pN, descending); equal keys are ordered by
sha256("claim_cert_b1:tie:<split>:<claim key>"). The cut (key, hash) of the tuning split is applied unchanged to the
calibration and test splits. Without repeated scores this equals the earlier form, which stays available
(`tie_break=False`) only to reproduce a run made before the amendment. The 50 splits hash a group key when a claim
carries one (HoVer: its hpqa_id), else the claim key.
"""

import hashlib
import math
import random
from collections import Counter

from work3.claim_cert_stats import (GRID, auc, distance, escalated, evaluate, fit_rule, logit, ltt, mean,
                                    percentile)

PROTOCOL = "claim_cert_b1_v1"
ALPHAS = (0.05, 0.1, 0.2)
G1_ALPHA = 0.1
YES_NO = ("c0", "c1", "c3", "c5", "c10", "c20")        # yes / no prompts; c0 is closed book
CHOICE = ("n1", "n3")                                   # three-way prompts, read only by the nei rule
CONFIGS = YES_NO + CHOICE
COST = {"c0": 0, "c1": 1, "c3": 3, "c5": 5, "c10": 10, "c20": 20}
UNIFORM = ("c1", "c3", "c5", "c10", "c20")             # c0 is neither a policy nor part of any reference
STAGE1 = ("c1", "c3")
STAGE2 = ("c5", "c10", "c20")
RULES = ("near", "below", "nei")
NEI_OF = {"c1": "n1", "c3": "n3"}
TARGETS = (3, 5, 10)
SPLITS = {"run": 50, "pilot": 3}
FRACTIONS = {"tune": 0.25, "calib": 0.25}             # rest is test
G1 = {"gain": 0.10, "gain_random": 0.03, "fdr": 0.10, "positive_share": 0.8}    # 40 of 50 splits
PREMISE1 = {"certified_share": 0.9, "retention": 0.05}                             # 45 of 50 splits
PREMISE2 = {"ideal": 0.10}
NEAR_LINE = 0.05
PARSED_MIN, AUC_MIN = 0.95, 0.60
JUDGE_CUT = 0.5
AUDIT_CELLS = (("A", 60), ("B", 20), ("C", 20), ("D", 20))
PREAUDIT_FLOOR, LOW_ALPHA_FLOOR = 0.05, 0.025
REVIEW_SEED, REVIEW_ITEMS = 20261201, 20
BOOTSTRAP, BOOT_SEED = 1000, 20261201
WILSON_Z = 1.959963984540054
# decision-table rows 1-8, in reading order; ASCII codes so that every returned file stays ASCII
VERDICTS = {"INCOMPLETE": 1, "UNTESTABLE_LABELS": 2, "UNTESTABLE_UNCERTIFIABLE": 4, "GO": 5,
            "UNTESTABLE_NO_HEADROOM": 6, "NO-GO_NEAR": 7, "NO-GO": 8}
VERDICT_NAMES = {"INCOMPLETE": "INCOMPLETE", "UNTESTABLE_LABELS": "测不了（标签）",
                 "UNTESTABLE_UNCERTIFIABLE": "测不了（认证不出）", "GO": "GO",
                 "UNTESTABLE_NO_HEADROOM": "测不了（深读无余量）", "NO-GO_NEAR": "NO-GO（接近）", "NO-GO": "NO-GO"}


def at_least(count, share, total):
    """count >= share * total, exact for the frozen shares (0.8 * 50 = 40, 0.9 * 50 = 45)."""
    return count >= math.ceil(share * total - 1e-9)


# ----------------------------------------------------------------------------- splits and references

def split_of(key, repeat):
    """25 / 25 / 50 split of claim keys (or group keys), as in the first experiment with this protocol's prefix."""
    value = int(hashlib.sha256(f"{PROTOCOL}:split:{repeat}:{key}".encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32
    if value < FRACTIONS["tune"]:
        return "tune"
    return "calib" if value < FRACTIONS["tune"] + FRACTIONS["calib"] else "test"


def part_of(claim, repeat):
    """The part of one claim in split `repeat`: claims sharing a group key (amendment 3, HoVer) move together;
    a claim without one is split by its own key, exactly as before."""
    return split_of(claim.get("group") or claim["key"], repeat)


def running_best(points):
    """(cost, retention) sorted by cost, each retention raised to the best at that cost or below."""
    rows, best = [], -math.inf
    for cost, value in sorted(points):
        best = max(best, value)
        rows.append((cost, best))
    return rows


def uniform_reference(points, cost):
    """U(c): every claim reads the same depth. Between two grid costs, linear interpolation of the neighbours."""
    rows = running_best(points)
    if cost <= rows[0][0]:
        return rows[0][1]
    for (low, low_value), (high, high_value) in zip(rows, rows[1:]):
        if low <= cost <= high:
            return low_value + (cost - low) / (high - low) * (high_value - low_value)
    return rows[-1][1]


def random_reference(points, cost):
    """E(c): a random share of claims reads deep and the rest shallow, any two depths mixed; the upper concave
    envelope of the points. Never below U(c)."""
    if cost <= min(price for price, _ in points):
        return uniform_reference(points, cost)
    best = max(value for price, value in points if price <= cost + 1e-12)
    for low, low_value in points:
        for high, high_value in points:
            if low < cost < high:
                share = (high - cost) / (high - low)
                best = max(best, share * low_value + (1 - share) * high_value)
    return best


# ----------------------------------------------------------------------------- escalation rules

def combinations(target):
    """(first, second, fraction) usable at a target cost; fraction = (T - first) / second, capped at 1."""
    rows = []
    for first in STAGE1:
        for second in STAGE2:
            fraction = (target - COST[first]) / COST[second]
            if fraction > 0:
                rows.append((first, second, min(1.0, fraction)))
    return rows


TIE_PREFIX = "claim_cert_b1:tie"


def tie_order(repeat, key):
    """Amendment 3: the order of claims whose primary escalation key is equal, fixed per split."""
    return hashlib.sha256(f"{TIE_PREFIX}:{repeat}:{key}".encode("utf-8")).hexdigest()


def rule_key(rule, score, pn, centre):
    """Primary escalation key, ascending = escalated first. inf: the claim cannot be escalated (below, at or above
    the centre)."""
    if rule == "nei":
        return -pn
    return distance(score, centre, rule)


def fit_escalation(rule, stage1, pn, labels, alpha, fraction, ties=None):
    """Escalation rule fixed on the tuning split.

    With `ties` (one tie hash per claim, amendment 3): exactly ceil(fraction * n) claims in the order (primary key,
    tie hash); the cut is the last of them. near / below centre on the stage-1 certified threshold (the grid top when
    none is certified); nei ranks pN from the highest. below never escalates a claim at or above the centre, even
    when that leaves budget unused.

    Without `ties` (the form before amendment 3, kept to reproduce earlier runs): near / below are the first
    experiment's rule (every claim within the tuned width); nei escalates every claim whose pN is at least the
    ceil(fraction * n)-th largest."""
    if ties is None:
        if rule == "nei":
            ranked = sorted(pn, reverse=True)
            if not ranked:
                return {"rule": "nei", "cut": math.inf}
            count = min(len(ranked), max(1, math.ceil(fraction * len(ranked) - 1e-9)))
            return {"rule": "nei", "cut": ranked[count - 1]}
        return fit_rule(stage1, labels, alpha, fraction, rule)
    centre = None
    if rule != "nei":
        threshold = ltt(stage1, labels, alpha)
        centre = logit(threshold if threshold is not None else max(GRID))
    keys = [rule_key(rule, score, value, centre) for score, value in zip(stage1, pn)]
    ranked = sorted((key, tie) for key, tie in zip(keys, ties) if key != math.inf)
    if not ranked:
        return {"rule": rule, "centre": centre, "order": None}  # nothing can be escalated under this rule
    count = min(len(ranked), max(1, math.ceil(fraction * len(keys) - 1e-9)))
    return {"rule": rule, "centre": centre, "order": ranked[count - 1]}


def escalate(fitted, score, pn, tie=None):
    if "order" in fitted:  # amendment 3
        if fitted["order"] is None:
            return False
        key = rule_key(fitted["rule"], score, pn, fitted["centre"])
        return key != math.inf and (key, tie) <= fitted["order"]
    if fitted["rule"] == "nei":
        return pn >= fitted["cut"]
    return escalated(score, fitted)


def apply_policy(rows, first, second, fitted, ties=None):
    """Final scores (second stage for escalated claims), escalation flags and the realised cost. `ties` maps claim
    keys to tie hashes when the rule was fitted with them."""
    nei = NEI_OF[first]
    flags = [escalate(fitted, row["scores"][first], row["pn"][nei], ties[row["key"]] if ties else None)
             for row in rows]
    scores = [row["scores"][second] if flag else row["scores"][first] for row, flag in zip(rows, flags)]
    share = sum(flags) / len(flags) if flags else 0.0
    return scores, flags, COST[first] + share * COST[second]


def ideal_gain(test, uniform, target, points):
    """I for one target: escalate only the claims a perfect oracle would rescue (true, not certified under the first
    stage alone, certified under the second stage alone), within the budget. Returns the best combination or None."""
    trues = [row for row in test if row["truth"]]
    if not trues:
        return None
    best = None
    for first, second, budget in combinations(target):
        low, high = uniform[first]["threshold"], uniform[second]["threshold"]
        kept = [low is not None and row["scores"][first] >= low for row in trues]
        rescuable = sum(1 for row, flag in zip(trues, kept)
                        if not flag and high is not None and row["scores"][second] >= high)
        used = min(budget, rescuable / len(test))
        retention = (sum(kept) + used * len(test)) / len(trues)
        cost = COST[first] + used * COST[second]
        value = retention - uniform_reference(points, cost)
        if best is None or value > best["ideal"]:
            best = {"ideal": value, "first": first, "second": second, "retention": retention, "cost": cost,
                    "escalated": used}
    return best


# ----------------------------------------------------------------------------- one split

def column(rows, key):
    return [row["scores"][key] for row in rows]


def run_split(claims, repeat, label_key="truth", nei=True, alphas=ALPHAS, targets=TARGETS, tie_break=True):
    """Uniform and adaptive policies on one tuning / calibration / test split of one verifier arm.

    claims: dicts with key, truth, scores (c0..c20), pn (n1, n3), optionally a group key (claims of one group stay
    in one part) and, for judge-label calibration, the judge label. `label_key` names the labels used for tuning and
    calibration; the test split is always scored against the truth. `nei` false drops the nei rule (three-way prompts
    parsed below 0.95). `tie_break` false applies the escalation rules as before amendment 3 (reproduction only)."""
    parts = {"tune": [], "calib": [], "test": []}
    for claim in claims:
        parts[part_of(claim, repeat)].append(claim)
    ties = {claim["key"]: tie_order(repeat, claim["key"]) for claim in claims} if tie_break else None
    tune, calib, test = parts["tune"], parts["calib"], parts["test"]
    labels = lambda rows: [bool(row[label_key]) for row in rows]
    truth_test = [bool(row["truth"]) for row in test]
    rules = RULES if nei else tuple(rule for rule in RULES if rule != "nei")
    pooled = tune + calib  # the uniform baseline gets the tuning claims too (conservative for the method)
    result = {"repeat": repeat, "sizes": {name: len(rows) for name, rows in parts.items()}, "uniform": {},
              "adaptive": {}}
    for alpha in alphas:
        uniform = {}
        for key in YES_NO:
            threshold = ltt(column(pooled, key), labels(pooled), alpha) if pooled else None
            uniform[key] = {**evaluate(column(test, key), truth_test, threshold), "cost": COST[key],
                            "threshold": threshold}
        points = [(COST[key], uniform[key]["tpr"] or 0.0) for key in UNIFORM]
        adaptive = {}
        for target in targets:
            options = combinations(target)
            if not options:
                adaptive[str(target)] = {"status": "no_combination"}
                continue
            if not tune or not calib or not test or not any(truth_test):
                adaptive[str(target)] = {"status": "empty_split"}
                continue
            best = None
            for first, second, fraction in options:
                for rule in rules:
                    fitted = fit_escalation(rule, column(tune, first), [row["pn"][NEI_OF[first]] for row in tune],
                                            labels(tune), alpha, fraction,
                                            [ties[row["key"]] for row in tune] if ties else None)
                    scores, _, cost = apply_policy(tune, first, second, fitted, ties)
                    tuned = evaluate(scores, labels(tune), ltt(scores, labels(tune), alpha))
                    rank = (tuned["tpr"] or 0.0, -cost, first, second, rule)
                    if best is None or rank > best[0]:
                        best = (rank, first, second, rule, fitted)
            _, first, second, rule, fitted = best
            calib_scores, _, _ = apply_policy(calib, first, second, fitted, ties)
            threshold = ltt(calib_scores, labels(calib), alpha)
            test_scores, flags, cost = apply_policy(test, first, second, fitted, ties)
            outcome = evaluate(test_scores, truth_test, threshold)
            share = sum(flags) / len(flags)
            retention = outcome["tpr"] or 0.0
            distinct = (1 - share) * COST[first] + share * COST[second]  # S6: distinct passages read
            affordable = [uniform[key]["tpr"] or 0.0 for key in UNIFORM if COST[key] <= cost + 1e-9]
            ideal = ideal_gain(test, uniform, target, points)
            adaptive[str(target)] = {
                "status": "ok", **outcome, "cost": cost, "first": first, "second": second, "rule": rule,
                "threshold": threshold, "escalated": share,
                "reference_uniform": uniform_reference(points, cost),
                "reference_random": random_reference(points, cost),
                "gain": retention - uniform_reference(points, cost),
                "gain_random": retention - random_reference(points, cost),
                "gain_distinct": retention - uniform_reference(points, distinct), "cost_distinct": distinct,
                "gain_b0": retention - (max(affordable) if affordable else 0.0),
                "ideal": None if ideal is None else ideal["ideal"], "ideal_policy": ideal}
        result["uniform"][str(alpha)] = uniform
        result["adaptive"][str(alpha)] = adaptive
    return result


# ----------------------------------------------------------------------------- aggregation, premises, G1

def aggregate(splits, alphas=ALPHAS, targets=TARGETS):
    """Means over splits (unrounded; rounding happens only when a summary is written)."""
    uniform, rows = {}, []
    for alpha in alphas:
        key = str(alpha)
        uniform[key] = {config: {"tpr": mean(split["uniform"][key][config]["tpr"] for split in splits),
                                 "fdr": mean(split["uniform"][key][config]["fdr"] for split in splits),
                                 "kept": mean(split["uniform"][key][config]["kept"] for split in splits),
                                 "certified": sum(split["uniform"][key][config]["threshold"] is not None
                                                  for split in splits)}
                        for config in YES_NO}
        for target in targets:
            cells = [split["adaptive"][key][str(target)] for split in splits]
            done = [cell for cell in cells if cell["status"] == "ok"]
            row = {"alpha": alpha, "target": target, "splits": len(cells), "evaluated": len(done),
                   "skipped": dict(Counter(cell["status"] for cell in cells if cell["status"] != "ok"))}
            if done:
                gains = [cell["gain"] for cell in done]
                row.update({
                    "mean_gain": mean(gains), "gain_p10": percentile(gains, 0.1),
                    "gain_p50": percentile(gains, 0.5), "gain_p90": percentile(gains, 0.9),
                    "positive_splits": sum(gain > 0 for gain in gains),
                    "mean_gain_random": mean(cell["gain_random"] for cell in done),
                    "mean_ideal": mean(cell["ideal"] for cell in done),
                    "adaptive_tpr": mean(cell["tpr"] for cell in done),
                    "adaptive_fdr": mean(cell["fdr"] for cell in done),
                    "fdr_over_alpha_share": mean(float(cell["fdr"] > alpha) for cell in done),
                    "adaptive_cost": mean(cell["cost"] for cell in done),
                    "escalated": mean(cell["escalated"] for cell in done),
                    "mean_gain_distinct": mean(cell["gain_distinct"] for cell in done),
                    "mean_gain_b0": mean(cell["gain_b0"] for cell in done),
                    "policies": dict(Counter(f"{c['first']}->{c['second']}:{c['rule']}" for c in done)),
                    "ideal_policies": dict(Counter(f"{c['ideal_policy']['first']}->{c['ideal_policy']['second']}"
                                                   for c in done if c["ideal_policy"]))})
            rows.append(row)
    return {"splits": len(splits), "uniform": uniform, "targets": rows}


def readings(aggregated):
    """Premise one, premise two, G1 by target and the near-miss line of one arm at alpha 0.1."""
    total = aggregated["splits"]
    uniform = aggregated["uniform"][str(G1_ALPHA)]
    rows = [row for row in aggregated["targets"] if row["alpha"] == G1_ALPHA and row["evaluated"]]
    # the uniform configuration with the highest mean retention (ties: the cheaper one)
    best = max(UNIFORM, key=lambda key: (uniform[key]["tpr"] or 0.0, -COST[key]))
    premise1 = {"best_uniform": best, "certified_splits": uniform[best]["certified"],
                "mean_tpr": uniform[best]["tpr"] or 0.0}
    premise1["pass"] = (at_least(premise1["certified_splits"], PREMISE1["certified_share"], total)
                        and premise1["mean_tpr"] >= PREMISE1["retention"])
    g1 = {}
    for row in rows:
        conditions = {"mean_gain": row["mean_gain"] >= G1["gain"],
                      "mean_gain_random": row["mean_gain_random"] >= G1["gain_random"],
                      "mean_fdr": row["adaptive_fdr"] <= G1["fdr"],
                      "positive_splits": at_least(row["positive_splits"], G1["positive_share"], total)}
        g1[str(row["target"])] = {**conditions, "pass": all(conditions.values())}
    ideal = {str(row["target"]): row["mean_ideal"] for row in rows}
    top = max((row["mean_gain"] for row in rows), default=None)
    return {"premise1": premise1, "premise2": {"mean_ideal": ideal,
                                               "pass": any(value is not None and value >= PREMISE2["ideal"]
                                                           for value in ideal.values())},
            "g1": g1, "g1_pass": any(cell["pass"] for cell in g1.values()), "top_mean_gain": top,
            "mixing": any(row["mean_gain"] >= G1["gain"] and row["mean_gain_random"] < G1["gain_random"]
                          for row in rows)}


def decide(validity, preaudit_passed, primary, secondary):
    """The decision table, read in order. primary / secondary are `readings` of the two verifier arms (secondary may
    be None). Label flags come from the pre-audit record and are added by the caller."""
    flags = {"verifier_dependent": False, "gain_from_mixing": False}
    if not all(validity.values()):
        return {"verdict": "INCOMPLETE", "row": 1, "arm": None, "flags": flags}
    if not preaudit_passed:
        return {"verdict": "UNTESTABLE_LABELS", "row": 2, "arm": None, "flags": flags}
    arm, reading = "primary", primary
    if not primary["premise1"]["pass"]:
        if secondary is None or not secondary["premise1"]["pass"]:
            return {"verdict": "UNTESTABLE_UNCERTIFIABLE", "row": 4, "arm": None, "flags": flags}
        arm, reading = "secondary", secondary  # row 3: read the secondary arm from row 5 on
        flags["verifier_dependent"] = True
    if reading["g1_pass"]:
        verdict = "GO"
    elif not reading["premise2"]["pass"]:
        verdict = "UNTESTABLE_NO_HEADROOM"
    elif reading["top_mean_gain"] is not None and reading["top_mean_gain"] >= NEAR_LINE:
        verdict = "NO-GO_NEAR"
    else:
        verdict = "NO-GO"
    if arm == "primary" and verdict in ("NO-GO", "NO-GO_NEAR") and secondary is not None and secondary["g1_pass"]:
        flags["verifier_dependent"] = True
    flags["gain_from_mixing"] = reading["mixing"]
    return {"verdict": verdict, "row": VERDICTS[verdict], "arm": arm, "fallback": arm == "secondary",
            "flags": flags}


# ----------------------------------------------------------------------------- judge readouts (S1, S2)

def gap_interval(high, low, seed):
    """Bootstrap 95% interval of mean(high) - mean(low); None when a side is empty."""
    if not high or not low:
        return None
    generator = random.Random(seed)
    gaps = sorted(sum(generator.choices(high, k=len(high))) / len(high)
                  - sum(generator.choices(low, k=len(low))) / len(low) for _ in range(BOOTSTRAP))
    return [percentile(gaps, 0.025), percentile(gaps, 0.975)]


def judge_errors(claims, strata=("judge_c0", "primary_c0")):
    """Both error types of the judge label against the dataset label, overall and split by a closed-book score
    (>= 0.5: the model believes the claim before reading), with the gap between the two layers and its interval."""
    falses = [claim for claim in claims if not claim["truth"]]
    trues = [claim for claim in claims if claim["truth"]]
    rate = lambda rows, wrong: (sum(wrong(row) for row in rows) / len(rows)) if rows else None
    false_positive = lambda row: bool(row["judge"])
    false_negative = lambda row: not row["judge"]
    result = {"fp": rate(falses, false_positive), "fn": rate(trues, false_negative),
              "n": {"false": len(falses), "true": len(trues)},
              "agreement": rate(claims, lambda row: bool(row["judge"]) == bool(row["truth"])), "by_closed_book": {}}
    for stratum in strata:
        entry = {}
        for name, rows, wrong in (("fp", falses, false_positive), ("fn", trues, false_negative)):
            high = [float(wrong(row)) for row in rows if row[stratum] >= JUDGE_CUT]
            low = [float(wrong(row)) for row in rows if row[stratum] < JUDGE_CUT]
            entry[name] = {"believed": mean(high), "doubted": mean(low), "n_believed": len(high), "n_doubted": len(low),
                           "gap": None if not high or not low else mean(high) - mean(low),
                           "ci95": gap_interval(high, low, f"{BOOT_SEED}:{stratum}:{name}")}
        result["by_closed_book"][stratum] = entry
    return result


def judge_calibration(splits, alphas=ALPHAS, targets=TARGETS):
    """S2: realised test FDR (against the dataset label) when tuning and calibration use judge labels."""
    rows = {}
    for alpha in alphas:
        key = str(alpha)
        entry = {}
        for config in UNIFORM:
            fdr = mean(split["uniform"][key][config]["fdr"] for split in splits)
            entry[config] = {"fdr": fdr, "ratio": None if fdr is None else fdr / alpha}
        for target in targets:
            fdr = mean(split["adaptive"][key][str(target)].get("fdr") for split in splits)
            entry[f"adaptive_{target}"] = {"fdr": fdr, "ratio": None if fdr is None else fdr / alpha}
        rows[key] = entry
    return rows


# ----------------------------------------------------------------------------- label pre-audit (section 10)

def audit_cell(truth, judge):
    """A: label false, judge true; B: label true, judge false; C: both false; D: both true."""
    if truth:
        return "D" if judge else "B"
    return "A" if judge else "C"


def review_items():
    """The 20 items of the adversarial review, fixed by the protocol."""
    return sorted(random.Random(REVIEW_SEED).sample(range(1, 121), REVIEW_ITEMS))


def wilson(hits, total, z=WILSON_Z):
    if not total:
        return None
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def counted_share(choices, hits):
    """(hits, denominator) over choices 1-3; choices 4 and 5 leave the denominator."""
    counted = [choice for choice in choices if choice in (1, 2, 3)]
    return sum(choice in hits for choice in counted), len(counted)


def preaudit_readout(choices, key_rows, base_rate, accept_true, accept_false):
    """Label-noise floor and the pre-audit decision. choices: {item: 1..5} (blind labels); key_rows: the blind-audit
    answer table rows (item, cell); base_rate: share of true claims in the formal set; accept_true / accept_false:
    shares of label-true / label-false pre-audit claims the judge accepts (e and f of the protocol)."""
    by_cell = {cell: [] for cell, _ in AUDIT_CELLS}
    for row in key_rows:
        by_cell[row["cell"]].append(choices[row["item"]])
    hits, total = counted_share(by_cell["A"], (1, 3))
    strict, _ = counted_share(by_cell["A"], (1,))
    l_a = hits / total if total else 1.0  # no countable A item: the least favourable value
    l_strict = strict / total if total else 1.0
    interval = wilson(hits, total) or [1.0, 1.0]
    denominator = base_rate * accept_true + (1 - base_rate) * accept_false
    share_false = (1 - base_rate) * accept_false / denominator if denominator else 0.0
    floor = share_false * l_a
    floors = [share_false * value for value in interval]
    c_hits, c_total = counted_share(by_cell["C"], (2,))
    d_hits, d_total = counted_share(by_cell["D"], (1,))
    b_hits, b_total = counted_share(by_cell["B"], (2, 3))
    consistent = {"C": bool(c_total) and c_hits / c_total > 0.5, "D": bool(d_total) and d_hits / d_total > 0.5}
    if not all(consistent.values()):
        decision = "PAUSE"
    else:
        decision = "PASS" if floor <= PREAUDIT_FLOOR else "FAIL"
    return {"decision": decision, "label_noise_floor": floor, "floor_wilson95": floors,
            "L_A": l_a, "L_A_counts": [hits, total], "L_A_wilson95": interval, "L_A_strict": l_strict,
            "floor_strict": share_false * l_strict, "F": share_false, "E_B": b_hits / b_total if b_total else None,
            "E_B_counts": [b_hits, b_total], "consistency": consistent,
            "consistency_counts": {"C": [c_hits, c_total], "D": [d_hits, d_total]},
            "choices_by_cell": {cell: dict(sorted(Counter(values).items())) for cell, values in by_cell.items()},
            "choice_5": sum(values.count(5) for values in by_cell.values()),
            "flags": {"label_boundary": (floors[0] <= PREAUDIT_FLOOR) != (floors[1] <= PREAUDIT_FLOOR),
                      "low_alpha_limited": floor > LOW_ALPHA_FLOOR},
            "inputs": {"base_rate": base_rate, "accept_true": accept_true, "accept_false": accept_false}}


# ----------------------------------------------------------------------------- descriptive

def depth_curve(claims):
    """S4: AUC and mean score by label of every yes / no configuration, and the mean pN of the three-way prompts."""
    truth = [bool(claim["truth"]) for claim in claims]
    rows = {}
    for key in YES_NO:
        scores = [claim["scores"][key] for claim in claims]
        rows[key] = {"auc": auc(scores, truth),
                     "mean_true": mean(score for score, label in zip(scores, truth) if label),
                     "mean_false": mean(score for score, label in zip(scores, truth) if not label)}
    for key in CHOICE:
        values = [claim["pn"][key] for claim in claims]
        rows[key] = {"mean_pn_true": mean(value for value, label in zip(values, truth) if label),
                     "mean_pn_false": mean(value for value, label in zip(values, truth) if not label)}
    return rows


def round_floats(value, digits=6):
    """A copy with every float rounded, for written summaries (decisions use the unrounded values)."""
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item, digits) for item in value]
    return value
