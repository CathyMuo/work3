"""Readings, integer gates, bootstrap intervals and the verdicts of the knowledge-randomisation experiment
(kr_h1_v2.1). Standard library only.

Every gate is decided on integer sums and exact fractions: an item's EM is a multiple of 20 points (five rollouts), so
the sums of rollout differences stay integers; the stratified bootstrap keeps every stratum size fixed, so a replicate
is an integer sum with a constant denominator and the percentiles are taken on those integers.

Frozen protocol: research/protocols/kr_h1_v2.1.md (sections 2.6 to 2.9, 3.6 to 3.9 and 4).
"""

import random
from fractions import Fraction

from work3.kr_score import auroc

BOOTSTRAP = 10000
SEED_G1, SEED_G2 = 20261205, 20261206
LOW_INDEX, HIGH_INDEX = 250, 9749  # 2.5% and 97.5% of 10,000 sorted replicates

# --- G-H1-1 gates (section 2.7)
TAU_MAX, TAU_UPPER_MAX, TAU_MIN_ITEMS = Fraction(3), Fraction(5), 200
RHO_MAX, RHO_MIN_CORRECT = Fraction(1, 4), 100
LENS_TIE = Fraction(1, 10)
D_MIN, D_LOWER_MIN, D_MIN_ITEMS = Fraction(6), Fraction(2), 100
P_ORIG_MIN, P_SIGMA_RATIO, AUROC_MIN, TEACHER_MIN_N = Fraction(1, 5), Fraction(3, 4), Fraction(3, 5), 200
MAIN_ROLLOUTS, CLOSED_ROLLOUTS = 5, 3
MEMORISED_MIN_CORRECT = 2
COMPLETION_MIN, FORMAT_MIN, TEACHER_COMPLETION_MIN = Fraction(99, 100), Fraction(9, 10), Fraction(99, 100)
LENS_NAMES = {"fic": "F", "shuf": "S"}

# --- G-H1-2 gates (section 3.7)
LENS_DIFF_MIN, REAL_DIFF_MIN, REAL_LOWER_MIN = Fraction(5), Fraction(-1, 2), Fraction(-3, 2)
MULTIHOP_MIN, POPQA_MIN, UNGROUNDED_RATIO = Fraction(3, 2), Fraction(2), Fraction(7, 10)
MULTIHOP = ("hotpotqa", "2wikimultihopqa", "musique", "bamboogle")
G2_COMPLETION_MIN = Fraction(99, 100)

G1_VERDICTS = ("G1_INCOMPLETE", "G1_LENS_FAIL", "G1_PASS_BOTH", "G1_PASS_STUDENT", "G1_PASS_TEACHER",
               "G1_NO_PHENOMENON")
G2_VERDICTS = ("G2_NOT_RUN", "G2_INCOMPLETE", "G2_FULL_PASS", "G2_WEAK_PASS", "G2_FAIL")
DECISIONS = {("G1_INCOMPLETE", None): "INCOMPLETE", ("G1_LENS_FAIL", None): "H1_STOP_LENS",
             ("G1_PASS_STUDENT", "G2_FULL_PASS"): "H1_GO_RL", ("G1_PASS_BOTH", "G2_FULL_PASS"): "H1_GO_RL_AND_OPD",
             ("G1_PASS_STUDENT", "G2_WEAK_PASS"): "H1_WEAK_RL", ("G1_PASS_BOTH", "G2_WEAK_PASS"): "H1_WEAK_RL",
             ("G1_PASS_BOTH", "G2_FAIL"): "H1_OPD_ONLY", ("G1_PASS_STUDENT", "G2_FAIL"): "H1_STOP_TRAINING",
             ("G1_PASS_TEACHER", None): "H1_OPD_ONLY", ("G1_NO_PHENOMENON", None): "H1_STOP_NO_PHENOMENON",
             ("G1_PASS_STUDENT", "G2_INCOMPLETE"): "PENDING", ("G1_PASS_BOTH", "G2_INCOMPLETE"): "PENDING"}
NEXT_STEPS = {
    "INCOMPLETE": "fix the technical problem, rerun with the same code and parameters under a new run name",
    "H1_STOP_LENS": "stop H1; write the G-H2-1 frozen protocol (oracle rerank upper bound); then the original plan B",
    "H1_GO_RL": "main table with KR-GRPO as the main method",
    "H1_GO_RL_AND_OPD": "main table with KR-GRPO, then run G-H1-2' next week",
    "H1_WEAK_RL": "weak positive route: main table narrowed to robustness and ungrounded answering",
    "H1_OPD_ONLY": "stop KR-GRPO; run G-H1-2' next week; if it fails go to H2 / the original plan B",
    "H1_STOP_TRAINING": "stop H1; go to H2 / the original plan B",
    "H1_STOP_NO_PHENOMENON": "stop H1; go to H2 / the original plan B",
    "PENDING": "continue to step 100 (same run name if the failure was technical)"}


def quantile_pair(values):
    ordered = sorted(values)
    return ordered[LOW_INDEX], ordered[HIGH_INDEX]


def boot_sums(strata, reps=BOOTSTRAP, seed=SEED_G1):
    """Stratified paired bootstrap of the sum of per-item integers. `strata` maps a stratum name to the list of its
    item values; strata are resampled with replacement at their own size, so the total size never changes.
    Returns the sorted list of replicate sums."""
    rng = random.Random(seed)
    lists = [values for _, values in sorted(strata.items()) if values]
    sums = []
    for _ in range(reps):
        sums.append(sum(sum(rng.choices(values, k=len(values))) for values in lists))
    sums.sort()
    return sums


def boot_two(strata_a, strata_b, reps=BOOTSTRAP, seed=SEED_G1):
    """Replicates of (sum over group A, sum over group B) with both groups resampled inside each stratum; returns the
    sorted list of `sum_a * n_b - sum_b * n_a` (the integer numerator of mean_a - mean_b over n_a * n_b)."""
    rng = random.Random(seed)
    names = sorted(set(strata_a) | set(strata_b))
    n_a = sum(len(strata_a.get(name, [])) for name in names)
    n_b = sum(len(strata_b.get(name, [])) for name in names)
    out = []
    for _ in range(reps):
        sum_a = sum_b = 0
        for name in names:
            a, b = strata_a.get(name, []), strata_b.get(name, [])
            if a:
                sum_a += sum(rng.choices(a, k=len(a)))
            if b:
                sum_b += sum(rng.choices(b, k=len(b)))
        out.append(sum_a * n_b - sum_b * n_a)
    out.sort()
    return out


# ----------------------------------------------------------------------------- G-H1-1 tables

def rollout_table(records, cond):
    """{item: [em of rollouts in order]} for one condition; also {item: [em_real ...]}."""
    em, em_real = {}, {}
    for record in sorted((r for r in records if r["cond"] == cond), key=lambda r: (r["item"], r["rollout"])):
        em.setdefault(record["item"], []).append(int(record["em"]))
        em_real.setdefault(record["item"], []).append(int(record["em_real"]))
    return em, em_real


def complete_items(table, rollouts):
    return {item: values for item, values in table.items() if len(values) == rollouts}


def memorised_sets(items, closed):
    """(M, U): name-answer items with at least two (no) correct closed-book rollouts of three."""
    memorised, unknown = [], []
    for item, values in closed.items():
        if not items[item]["name_answer"] or len(values) != CLOSED_ROLLOUTS:
            continue
        if sum(values) >= MEMORISED_MIN_CORRECT:
            memorised.append(item)
        elif sum(values) == 0:
            unknown.append(item)
    return sorted(memorised), sorted(unknown)


def student_side(items, tables, lens_cond, reps=BOOTSTRAP, seed=SEED_G1):
    """The double difference D(L) of one agent and one lens. `tables`: {"R": em table, "C": em table, lens_cond:
    em table}. Returns the readout dict (integers and exact fractions; floats only in the *_f fields)."""
    real = complete_items(tables["R"], MAIN_ROLLOUTS)
    lens = complete_items(tables[lens_cond], MAIN_ROLLOUTS)
    memorised, unknown = memorised_sets(items, tables["C"])
    memorised = [item for item in memorised if item in real and item in lens]
    unknown = [item for item in unknown if item in real and item in lens]

    def strata(chosen):
        out = {}
        for item in chosen:
            out.setdefault(items[item]["dataset"], []).append(sum(real[item]) - sum(lens[item]))
        return out

    strata_m, strata_u = strata(memorised), strata(unknown)
    result = {"n_M": len(memorised), "n_U": len(unknown), "ok": False}
    if not memorised or not unknown:
        return {**result, "D": None}
    sum_m = sum(sum(values) for values in strata_m.values())
    sum_u = sum(sum(values) for values in strata_u.values())
    n_m, n_u = len(memorised), len(unknown)
    point = 20 * Fraction(sum_m * n_u - sum_u * n_m, n_m * n_u)  # points of EM
    replicates = boot_two(strata_m, strata_u, reps, seed)
    low = 20 * Fraction(replicates[LOW_INDEX if reps == BOOTSTRAP else int(0.025 * reps)], n_m * n_u)
    high = 20 * Fraction(replicates[HIGH_INDEX if reps == BOOTSTRAP else int(0.975 * reps) - 1], n_m * n_u)
    gap_m, gap_u = 20 * Fraction(sum_m, n_m), 20 * Fraction(sum_u, n_u)
    enough = n_m >= D_MIN_ITEMS and n_u >= D_MIN_ITEMS
    result.update({"D": point, "D_low": low, "D_high": high, "gap_M": gap_m, "gap_U": gap_u, "enough": enough,
                   "pass": bool(enough and point >= D_MIN and low > D_LOWER_MIN), "ok": True,
                   "D_f": float(point), "D_low_f": float(low), "D_high_f": float(high), "gap_M_f": float(gap_m),
                   "gap_U_f": float(gap_u)})
    return result


def lens_tax(items, tables_a1, probe, lens_probe, lens_name, reps=BOOTSTRAP, seed=SEED_G1):
    """tau_read(L) of agent A1 on the items of U that have a probe passage. `probe` / `lens_probe`: {item: em}."""
    _, unknown = memorised_sets(items, tables_a1["C"])
    strata, size = {}, 0
    for item in unknown:
        if item in probe and item in lens_probe:
            strata.setdefault(items[item]["dataset"], []).append(int(probe[item]) - int(lens_probe[item]))
            size += 1
    out = {"lens": lens_name, "n_probe": size, "ok": size > 0}
    if not size:
        return {**out, "tau": None, "pass": False}
    total = sum(sum(values) for values in strata.values())
    high = boot_sums(strata, reps, seed)[HIGH_INDEX if reps == BOOTSTRAP else int(0.975 * reps) - 1]
    tau, tau_high = Fraction(100 * total, size), Fraction(100 * high, size)
    passed = size >= TAU_MIN_ITEMS and tau <= TAU_MAX and tau_high <= TAU_UPPER_MAX
    return {**out, "tau": tau, "tau_high": tau_high, "pass": passed, "tau_f": float(tau),
            "tau_high_f": float(tau_high)}


def reidentification(items, closed_plain, closed_lens):
    """rho(L) of agent A1 over the name-answer items. closed_plain: C rows ({item: [em]}); closed_lens: the lens
    condition's rows ({item: [em_real]})."""
    plain = [value for item, values in closed_plain.items() if items[item]["name_answer"] for value in values]
    lens = [value for item, values in closed_lens.items() if items[item]["name_answer"] for value in values]
    correct = sum(plain)
    out = {"n_correct_C": correct, "n_C": len(plain), "n_CL": len(lens), "n_real_CL": sum(lens)}
    if not plain or not lens or not correct:
        return {**out, "rho": None, "pass": False}
    rho = Fraction(sum(lens), len(lens)) / Fraction(correct, len(plain))
    return {**out, "rho": rho, "rho_f": float(rho), "pass": correct >= RHO_MIN_CORRECT and rho <= RHO_MAX}


def choose_lens(stats):
    """J1A. stats: {"fic": {"tax": ..., "rho": ...}, "shuf": ...}. Returns "fic", "shuf" or None."""
    passing = [name for name in ("fic", "shuf") if stats[name]["tax"]["pass"] and stats[name]["rho"]["pass"]]
    if not passing:
        return None
    if len(passing) == 1:
        return passing[0]
    fic, shuf = stats["fic"]["tax"]["tau"], stats["shuf"]["tax"]["tau"]
    if abs(fic - shuf) < LENS_TIE:
        return "fic"
    return "fic" if fic < shuf else "shuf"


# ----------------------------------------------------------------------------- teacher side

def teacher_rows(student, teacher, worlds):
    """Query log-ratio rows from two score tables {(item, cond, rollout): row}. `worlds`: {cond: world label}."""
    rows = []
    for key, s_row in student.items():
        t_row = teacher.get(key)
        if t_row is None or key[1] not in worlds:
            continue
        t_by = {query["t"]: query for query in t_row["q"]}
        for query in s_row["q"]:
            other = t_by.get(query["t"])
            ell = None
            if other is not None and other["m"] is not None and query["m"] is not None:
                ell = other["m"] - query["m"]
            rows.append({"item": key[0], "world": worlds[key[1]], "k": query["k"], "ell": ell,
                         "useful": bool(query["useful"])})
    return rows


def centred(rows):
    from work3.kr_score import center

    return center(rows)


def teacher_side(student, teacher, ems, lens_cond):
    """P_orig, P_sigma and AUROC_sigma. ems: {(item, cond, rollout): em in the world}. Returns the readout."""
    worlds = {"R": "orig", lens_cond: "sigma"}
    rows = teacher_rows(student, teacher, worlds)
    shifted = centred(rows)
    counts = {"orig": [0, 0], "sigma": [0, 0]}  # [negative, useful with a centred value]
    for index, row in enumerate(rows):
        if row["useful"] and index in shifted:
            counts[row["world"]][1] += 1
            counts[row["world"]][0] += shifted[index] < 0
    scores, labels = [], []
    for key, s_row in student.items():
        t_row = teacher.get(key)
        if key[1] != lens_cond or t_row is None or key not in ems or not s_row["g"][1] or not t_row["g"][1]:
            continue
        scores.append(t_row["g"][0] / t_row["g"][1] - s_row["g"][0] / s_row["g"][1])
        labels.append(int(ems[key]))
    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    area = auroc(scores, labels)
    (k_o, n_o), (k_s, n_s) = counts["orig"], counts["sigma"]
    enough = n_o >= TEACHER_MIN_N and n_s >= TEACHER_MIN_N and n_pos >= TEACHER_MIN_N and n_neg >= TEACHER_MIN_N
    p_o = Fraction(k_o, n_o) if n_o else None
    p_s = Fraction(k_s, n_s) if n_s else None
    passed = bool(enough and area is not None and p_o >= P_ORIG_MIN and p_s <= P_SIGMA_RATIO * p_o
                  and area >= AUROC_MIN)
    return {"n_useful_orig": n_o, "n_useful_sigma": n_s, "k_neg_orig": k_o, "k_neg_sigma": k_s, "P_orig": p_o,
            "P_sigma": p_s, "auroc": area, "n_correct_sigma": n_pos, "n_wrong_sigma": n_neg, "enough": enough,
            "pass": passed, "P_orig_f": None if p_o is None else float(p_o),
            "P_sigma_f": None if p_s is None else float(p_s), "auroc_f": None if area is None else float(area)}


# ----------------------------------------------------------------------------- G-H1-1 verdict

def g1_validity(checks):
    """checks: {"unit_tests": bool, "lenscheck": bool, "identity_parity": bool, "completion": {...}, "format": {...}}
    where completion maps agent -> {cond: (done, planned)} and format maps agent -> (parsable, total R rollouts).
    Returns (ok, list of failed condition names)."""
    failed = []
    if not checks.get("unit_tests"):
        failed.append("unit_tests")
    if not checks.get("lenscheck"):
        failed.append("lenscheck")
    if not checks.get("identity_parity"):
        failed.append("identity_parity")
    for agent, conds in sorted(checks.get("completion", {}).items()):
        for cond, (done, planned) in sorted(conds.items()):
            if planned and Fraction(done, planned) < COMPLETION_MIN:
                failed.append(f"completion:{agent}:{cond}")
    for agent, (parsable, total) in sorted(checks.get("format", {}).items()):
        if not total or Fraction(parsable, total) < FORMAT_MIN:
            failed.append(f"format:{agent}")
    return not failed, failed


def g1_verdict(valid, lens, student_pass, teacher_pass):
    """Section 2.9 from the already decided parts."""
    if not valid:
        return "G1_INCOMPLETE"
    if lens is None:
        return "G1_LENS_FAIL"
    if student_pass and teacher_pass:
        return "G1_PASS_BOTH"
    if student_pass:
        return "G1_PASS_STUDENT"
    if teacher_pass:
        return "G1_PASS_TEACHER"
    return "G1_NO_PHENOMENON"


def g2_should_run(verdict):
    """Section 2.9: G-H1-2 starts whenever there is a main lens, whatever the G3 outcome."""
    return verdict not in ("G1_LENS_FAIL", "G1_INCOMPLETE")


# ----------------------------------------------------------------------------- G-H1-2 readings

def item_values(rows, world):
    """{item: (dataset, integer value)}: real world = EM (0/1); lens world = sum of the EMs of the three worlds."""
    values = {}
    for row in rows:
        if row["world"] != world:
            continue
        entry = values.setdefault(row["item"], [row["dataset"], 0])
        entry[1] += int(row["em"])
    return {item: (dataset, value) for item, (dataset, value) in values.items()}


def paired_difference(rows_a, rows_b, world, reps=BOOTSTRAP, seed=SEED_G2):
    """A - B on the items both have. Returns points of EM with an exact estimate and bootstrap interval; the lens
    world is measured in thirds (three worlds per item)."""
    a, b = item_values(rows_a, world), item_values(rows_b, world)
    common = sorted(set(a) & set(b))
    unit = 1 if world == "real" else 3  # one world: a point of EM is 100 * sum / n; three worlds: / (3 n)
    strata = {}
    for item in common:
        strata.setdefault(a[item][0], []).append(a[item][1] - b[item][1])
    n = len(common)
    if not n:
        return None
    total = sum(sum(values) for values in strata.values())
    sums = boot_sums(strata, reps, seed)
    low, high = sums[LOW_INDEX if reps == BOOTSTRAP else int(0.025 * reps)], \
        sums[HIGH_INDEX if reps == BOOTSTRAP else int(0.975 * reps) - 1]
    scale = Fraction(100, unit * n)
    out = {"n": n, "diff": scale * total, "low": scale * low, "high": scale * high}
    out.update({f"{name}_f": float(out[name]) for name in ("diff", "low", "high")})
    by_set = {}
    for item in common:
        by_set.setdefault(a[item][0], []).append(a[item][1] - b[item][1])
    out["by_set"] = {name: Fraction(100 * sum(values), unit * len(values)) for name, values in sorted(by_set.items())}
    return out


def mean_points(rows, world, datasets=None):
    values = item_values(rows, world)
    chosen = [value for _, (dataset, value) in values.items() if datasets is None or dataset in datasets]
    if not chosen:
        return None
    unit = 1 if world == "real" else 3
    return Fraction(100 * sum(chosen), unit * len(chosen))


def episode_rates(rows):
    """Real-world rates: ungrounded answers among answered episodes, mean tool calls, zero-tool answers, format
    failures (each over all real-world episodes except the first)."""
    real = [row for row in rows if row["world"] == "real"]
    if not real:
        return None
    answered = [row for row in real if row.get("answered")]
    return {"episodes": len(real), "answered": len(answered),
            "ungrounded_rate": Fraction(sum(bool(r["ungrounded"]) for r in answered), len(answered))
            if answered else None,
            "mean_tool_calls": Fraction(sum(r["n_tool"] for r in real), len(real)),
            "zero_tool_answer_rate": Fraction(sum(1 for r in answered if r["n_tool"] == 0), len(real)),
            "format_failure_rate": Fraction(sum(1 for r in real if r.get("format_fail")), len(real))}


def macro_difference(rows_a, rows_b, datasets=MULTIHOP):
    """Macro average over the datasets of the real-world difference in points (point estimate)."""
    differences = []
    for name in datasets:
        a, b = mean_points(rows_a, "real", {name}), mean_points(rows_b, "real", {name})
        if a is None or b is None:
            return None
        differences.append(a - b)
    return sum(differences) / len(differences)


def g2_readouts(evals, reps=BOOTSTRAP, seed=SEED_G2):
    """evals: {arm: rows of one checkpoint}. Returns the readings of every arm and the pairwise differences."""
    arms = {}
    for arm, rows in sorted(evals.items()):
        arms[arm] = {"real_em": mean_points(rows, "real"), "lens_em": mean_points(rows, "lens"),
                     "multihop_macro": _macro(rows), "popqa": mean_points(rows, "real", {"popqa"}),
                     "rates": episode_rates(rows),
                     "by_set": {name: mean_points(rows, "real", {name}) for name in sorted(
                         {row["dataset"] for row in rows})}}
    pairs = {}
    for first, second in (("KR", "GRPO"), ("RA", "GRPO"), ("KR", "RA")):
        if first in evals and second in evals:
            pairs[f"{first}-{second}"] = {
                "real": paired_difference(evals[first], evals[second], "real", reps, seed),
                "lens": paired_difference(evals[first], evals[second], "lens", reps, seed),
                "multihop_macro": macro_difference(evals[first], evals[second]),
                "popqa": _popqa_diff(evals[first], evals[second])}
    return {"arms": arms, "pairs": pairs}


def _macro(rows):
    values = [mean_points(rows, "real", {name}) for name in MULTIHOP]
    return None if any(value is None for value in values) else sum(values) / len(values)


def _popqa_diff(rows_a, rows_b):
    a, b = mean_points(rows_a, "real", {"popqa"}), mean_points(rows_b, "real", {"popqa"})
    return None if a is None or b is None else a - b


def g2_gates(readout):
    """Section 3.7 on the KR - GRPO pair of the step-100 readings. Returns {"a", "b", "c", "c_parts"}."""
    pair = readout["pairs"].get("KR-GRPO")
    if pair is None or pair["real"] is None or pair["lens"] is None:
        return {"a": False, "b": False, "c": False, "c_parts": {}}
    lens, real = pair["lens"], pair["real"]
    gate_a = lens["diff"] >= LENS_DIFF_MIN and lens["low"] > 0
    gate_b = real["diff"] >= REAL_DIFF_MIN and real["low"] >= REAL_LOWER_MIN
    kr, base = readout["arms"]["KR"]["rates"], readout["arms"]["GRPO"]["rates"]
    ungrounded = bool(kr and base and kr["ungrounded_rate"] is not None and base["ungrounded_rate"] is not None
                      and kr["ungrounded_rate"] <= UNGROUNDED_RATIO * base["ungrounded_rate"])
    parts = {"multihop": pair["multihop_macro"] is not None and pair["multihop_macro"] >= MULTIHOP_MIN,
             "popqa": pair["popqa"] is not None and pair["popqa"] >= POPQA_MIN, "ungrounded": ungrounded}
    return {"a": bool(gate_a), "b": bool(gate_b), "c": any(parts.values()), "c_parts": parts}


def g2_validity(checks):
    """checks: {"steps": {"GRPO": s, "KR": s}, "no_nan": bool, "convert_ok": bool, "completion": {arm: {world:
    (done, planned)}}, "tool_parity": bool, "template_parity": bool, "reward_parity": bool, "config_diff": bool}.
    Returns (ok, failed names)."""
    failed = []
    for arm in ("GRPO", "KR"):
        if checks.get("steps", {}).get(arm, 0) < 100:
            failed.append(f"steps:{arm}")
    for name in ("no_nan", "convert_ok", "tool_parity", "template_parity", "reward_parity", "config_diff"):
        if not checks.get(name):
            failed.append(name)
    for arm, worlds in sorted(checks.get("completion", {}).items()):
        for world, (done, planned) in sorted(worlds.items()):
            if planned and Fraction(done, planned) < G2_COMPLETION_MIN:
                failed.append(f"completion:{arm}:{world}")
    return not failed, failed


def g2_verdict(g1, valid, gates, reached_100):
    """Section 3.9."""
    if not g2_should_run(g1):
        return "G2_NOT_RUN"
    if not valid or not reached_100:
        return "G2_INCOMPLETE"
    if gates["a"] and gates["b"] and gates["c"]:
        return "G2_FULL_PASS"
    if gates["a"] and gates["b"]:
        return "G2_WEAK_PASS"
    return "G2_FAIL"


def decide(g1, g2):
    """Section 4. G-H1-2 enters the decision only when the student side passed; otherwise it is only reported."""
    if g1 in ("G1_INCOMPLETE", "G1_LENS_FAIL", "G1_PASS_TEACHER", "G1_NO_PHENOMENON"):
        return DECISIONS[(g1, None)]
    return DECISIONS.get((g1, g2), "PENDING")


def next_step(decision):
    return NEXT_STEPS[decision]
