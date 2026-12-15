"""reach_diag_v1: the pure-standard-library core (protocol sections 2.1-2.3, 2.7-2.16).

Keys and seeds, the rebuilt old sets and the four new ones, the counts of both stages, every gate as an integer
inequality, the states of both directions, the decision table, the bootstraps and the report-only readings. Nothing
here touches a GPU, a file or the network; the text rules are in reach_text.
"""

import hashlib
import random
from collections import Counter, defaultdict
from fractions import Fraction

from work3 import reach_text
from work3.rspo_text import classify_answers, item_key, normalize_answer

PROTOCOL = "reach_diag_v1"
GPU_SEED = 20261215
BOOT_SEED = 20261215
BOOT_REPS = 10000
LOW_INDEX = 250
T0PP_SHA256 = "3c380ae5379b491a5a66e69ca905733f2a9b9589dd21644172d0407442fa2b4a"
S1_KEYS_SHA256 = "77962f08ba2240642339362b7ce271c9504fb294d6e12214c6bbf603425c112d"
TRAIN_DATASETS = ("nq", "hotpotqa")
P_FILES = (("hotpotqa", "dev"), ("2wikimultihopqa", "dev"))
DATA_FILES = (("nq", "train"), ("nq", "test"), ("hotpotqa", "train"), ("hotpotqa", "dev"), ("2wikimultihopqa", "dev"))

H1_STATES = ("H_S1_PASS", "H_FAIL_P1", "H_UNREAD")
E1_STATES = ("E_S1_PASS", "E_FAIL_P1", "E_FAIL_P2")
H2_STATES = ("H_FAIL_YIELD", "H_PASS", "H_FAIL_P3", "H_FAIL_MECH")
E2_STATES = ("E_FAIL_YIELD", "E_PASS", "E_FAIL_P3")
RESEARCH = ("REACH_STOP", "HQR_GO", "EGR_GO", "REACH_GO")
STAGE1_PASS = "REACH_STAGE1_PASS"
HQR_ARMS = ("RET", "HQR", "PLA", "HQR1G")
EGR_ARMS = ("RET", "EGR", "EGRU")
FAMILY = {"HQR": "hqr", "PLA": "hqr", "HQR1G": "hqr1g", "EGR": "egr", "EGRU": "egru"}
CLASSES = ("NOANS", "CORRECT", "INELIG", "R0M", "R0E", "R1", "R2")


class SetShort(ValueError):
    code = "SET_SHORT"


class SetMismatch(ValueError):
    code = "SET_MISMATCH"


# ----------------------------------------------------------------------------- keys and seeds (2.1)

def reach_key(*parts):
    return hashlib.sha256(("reach_diag_v1|" + "|".join(str(part) for part in parts)).encode("utf-8")).hexdigest()


def reach_seed(*parts):
    return int(reach_key(*parts)[:8], 16)


def set_sha256(label, entries):
    return reach_key("set", label, *[entry["item"] + "=" + entry["qkey"] for entry in entries])


def gold_keys(golden):
    return sorted({key for key in (normalize_answer(answer) for answer in golden) if key})


def entry_of(dataset, row):
    return {"item": item_key(dataset, row["qkey"]), "dataset": dataset, "qkey": row["qkey"],
            "question": row["question"], "golden": list(row["golden"])}


# ----------------------------------------------------------------------------- the sets (2.2, 2.3)

def select(tag, dataset, rows, exclude, count):
    """The first `count` rows (de-duplicated, first occurrence) without the excluded question keys, ordered by
    reach_key(tag, dataset, qkey); fewer is SET_SHORT."""
    seen, pool = set(), []
    for row in rows:
        if row["qkey"] in exclude or row["qkey"] in seen:
            continue
        seen.add(row["qkey"])
        pool.append(row)
    if len(pool) < count:
        raise SetShort(f"{tag}/{dataset}: {len(pool)} questions available, {count} needed")
    pool.sort(key=lambda row: reach_key(tag, dataset, row["qkey"]))
    entries = [entry_of(dataset, row) for row in pool[:count]]
    if len({entry["item"] for entry in entries}) != len(entries):
        raise SetShort(f"{tag}/{dataset}: item key collision")
    return entries, len(pool)


def old_sets(eval_rows, train_rows, train_qkeys, check=True):
    """2.2: v1's E0 and T0, v2's E0' and T0', sel's T0'' and RSPO's S1 rebuilt from the data files and checked
    against their recorded hashes (SetMismatch otherwise). Returns (X_train question keys, E0 and E0' question keys,
    the record of the checks)."""
    from work3 import jia_g0, rspo_data, sel_core

    found = {}
    v1 = jia_g0.v1_sets(eval_rows, train_rows)
    found["v1_e0"] = (jia_g0.set_sha256_v1("e0", v1["e0"]), jia_g0.V1_SET_SHA256["e0"])
    found["v1_t0"] = (jia_g0.set_sha256_v1("t0", v1["t0"]), jia_g0.V1_SET_SHA256["t0"])
    try:
        v2, _counts = jia_g0.build_sets(eval_rows, train_rows, train_qkeys, expected_v1=None)
    except ValueError as error:
        raise SetMismatch(f"v2 sets: {error}") from error
    found["v2_e0"] = (jia_g0.set_sha256("e0", v2["e0"]), sel_core.E0P_SHA256)
    found["v2_t0"] = (jia_g0.set_sha256("t0", v2["t0"]), sel_core.T0P_SHA256)
    t0_qkeys = {entry["qkey"] for entry in v1["t0"] + v2["t0"]}
    try:
        t0pp, _counts = sel_core.build_t0pp(train_rows, t0_qkeys)
    except ValueError as error:
        raise SetMismatch(f"T0'': {error}") from error
    found["t0pp"] = (sel_core.set_sha256("t0pp", t0pp), T0PP_SHA256)
    s1 = rspo_data.sample_s1({name: train_rows[name] for name in TRAIN_DATASETS})
    found["s1"] = (rspo_data.sample_keys_sha256(s1), S1_KEYS_SHA256)
    record = {name: {"sha256": mine, "frozen": frozen, "same": mine == frozen} for name, (mine, frozen)
              in found.items()}
    if check:
        wrong = [name for name, value in record.items() if not value["same"]]
        if wrong:
            raise SetMismatch("rebuilt sets differ from their recorded hashes: " + ", ".join(wrong))
    x_train = {entry["qkey"] for entry in v1["t0"] + v2["t0"] + t0pp + s1}
    eval_exclude = {entry["qkey"] for entry in v1["e0"] + v2["e0"]}
    record["x_train_questions"] = len(x_train)
    return x_train, eval_exclude, record


def new_sets(train_rows, p_rows, x_train, eval_exclude, train_qkeys, sizes):
    """2.3: D1, D3, D2 (training files) and P (multi-hop dev files); each is NQ (or the first file) first, then the
    second, each by key order. Returns ({label: entries}, counts)."""
    sets, counts, used = {}, {}, set(x_train)
    for label, per_set in (("d1", sizes.d1_per_set), ("d3", sizes.d3_per_set), ("d2", sizes.d2_per_set)):
        sets[label], counts[label] = [], {}
        for dataset in TRAIN_DATASETS:
            entries, available = select(label, dataset, train_rows[dataset], used, per_set)
            sets[label] += entries
            counts[label][dataset] = {"available": available, "chosen": len(entries)}
        used |= {entry["qkey"] for entry in sets[label]}
    exclude = set(eval_exclude) | set(train_qkeys)
    sets["p"], counts["p"] = [], {}
    for dataset, _split in P_FILES:
        entries, available = select("p", dataset, p_rows[dataset], exclude, sizes.p_per_set)
        sets["p"] += entries
        counts["p"][dataset] = {"available": available, "chosen": len(entries)}
    for label, entries in sets.items():
        if len({entry["item"] for entry in entries}) != len(entries):
            raise SetShort(f"{label}: item key collision across datasets")
    return sets, counts


def d1m_set(rows, train_qkeys, p_entries, count):
    """2.15: D1M, `count` MuSiQue training questions without the training files' and P's question keys."""
    exclude = set(train_qkeys) | {entry["qkey"] for entry in p_entries}
    entries, available = select("d1m", "musique", rows, exclude, count)
    return entries, {"musique": {"available": available, "chosen": len(entries)}}


# ----------------------------------------------------------------------------- samples and their classes

def sample_id(label, item, rollout):
    return f"{label}|{item}|{rollout}"


def classes_of(entries, records, verify=None, strict=False):
    """{(item, rollout): class} with R1 and R2 for the ME samples verified (2.5, 2.6); unverified ME stay ME."""
    golden = {entry["item"]: entry["golden"] for entry in entries}
    field = "r1_strict" if strict else "r1"
    out = {}
    for record in records:
        if record.get("greedy"):
            continue
        name = reach_text.sample_class(record, golden[record["item"]], strict)
        if name == "ME" and verify is not None:
            row = verify.get((record["item"], record["rollout"]))
            if row is not None:
                name = "R1" if row[field] else "R2"
        out[(record["item"], record["rollout"])] = name
    return out


def all_wrong(entries, records, samples):
    """Questions whose `samples` samples all have EM 0 (no answer counts as wrong)."""
    em = defaultdict(list)
    for record in records:
        if not record.get("greedy"):
            em[record["item"]].append(int(record.get("em") or 0))
    return {entry["item"] for entry in entries if len(em[entry["item"]]) == samples and not any(em[entry["item"]])}


def placebo_of(row):
    """2.7: the placebo candidate e' of a relabelled sample: unreachable in both templates (an unusable or void
    template counts as unreachable), first of e*'s source, else first of any source, with a usable query (the same
    template as q*, else T1). None when there is none."""
    star = row["star"]
    cands = row["cands"]
    unreachable = [index for index, cand in enumerate(cands)
                   if not cand.get("r1") and not cand.get("r2") and
                   reach_text.chosen_query(cand, star["template"]) is not None]
    for pool in ([index for index in unreachable if cands[index]["source"] == star["source"]], unreachable):
        if pool:
            return pick(cands, pool[0], star["template"])
    return None


def pick(cands, index, template):
    """Candidate `index` with its query of `template`, else of T1 (and that query's relabelled-turn length)."""
    cand = cands[index]
    used = template if cand.get(f"q{template}") else 1
    return {"e": cand["e"], "q": cand[f"q{used}"], "template": used, "index": index, "source": cand["source"],
            "tokens": cand.get(f"len{used}")}


def pla_of(row, item, rollout):
    """2.11: the PLA candidate: C_t*[j], j = reach_seed("pla", item, rollout) mod |C_t*|, whatever it reaches; its
    query is the template of q*, else T1; a candidate with neither usable passes to the next one (a query never holds
    the gold answer)."""
    cands = row["cands"]
    start = reach_seed("pla", item, rollout) % len(cands)
    for step in range(len(cands)):
        index = (start + step) % len(cands)
        if reach_text.chosen_query(cands[index], row["star"]["template"]) is not None:
            return pick(cands, index, row["star"]["template"])
    return None


# ----------------------------------------------------------------------------- stage one (2.7-2.10)

def stage1_counts(entries, records, verify, cont, sizes, label="d1"):
    """The counts of 2.10 on D1 (or D1M). verify: {(item, rollout): verify row}; cont: {job id: cont row}."""
    classes = classes_of(entries, records, verify)
    wrong = all_wrong(entries, records, sizes.samples)
    n_me = sum(1 for name in classes.values() if name in ("R1", "R2"))
    r1 = [key for key, name in classes.items() if name == "R1"]
    q1 = len({item for item, _rollout in r1})
    big_a, n_p, a_p, b_p = 0, 0, 0, 0
    for item, rollout in r1:
        hqr = cont.get(sample_id(label, item, rollout) + "|hqr")
        pla = cont.get(sample_id(label, item, rollout) + "|pla")
        good = bool(hqr) and any(hqr["em"])
        big_a += int(good)
        if pla is not None:
            n_p += 1
            a_p += int(good)
            b_p += int(any(pla["em"]))
    r0e = [key for key, name in classes.items() if name == "R0E"]
    q_e = len({item for item, _rollout in r0e if item in wrong})
    v = 0
    for item, rollout in r0e:
        row = cont.get(sample_id(label, item, rollout) + "|r0")
        v += int(bool(row) and any(out["passed"] for out in row["outs"]))
    return {"n_ME": n_me, "n1": len(r1), "Q1": q1, "A": big_a, "n_p": n_p, "A_p": a_p, "B_p": b_p,
            "Q_E": q_e, "n0": len(r0e), "V": v, "all_wrong_questions": len(wrong), "questions": len(entries),
            "samples": len(classes), "classes": dict(Counter(classes.values()))}


def gate(name, left, right, passed, text):
    return {"gate": name, "left": left, "right": right, "pass": bool(passed), "rule": text}


def stage1_gates(c, sizes):
    h1 = [gate("H-P1a", 5 * c["n1"], c["n_ME"], 5 * c["n1"] >= c["n_ME"], "5*n1 >= n_ME"),
          gate("H-P1b", c["Q1"], sizes.q1_min, c["Q1"] >= sizes.q1_min, f"Q1 >= {sizes.q1_min}")]
    h2 = [gate("H-P2a", 20 * c["A"], 7 * c["n1"], 20 * c["A"] >= 7 * c["n1"], "20*A >= 7*n1"),
          gate("H-P2b", c["n_p"], sizes.np_min, c["n_p"] >= sizes.np_min, f"n_p >= {sizes.np_min}"),
          gate("H-P2c", 20 * (c["A_p"] - c["B_p"]), 3 * c["n_p"], 20 * (c["A_p"] - c["B_p"]) >= 3 * c["n_p"],
               "20*(A_p - B_p) >= 3*n_p")]
    e1 = [gate("E-P1", c["Q_E"], sizes.qe_min, c["Q_E"] >= sizes.qe_min, f"Q_E >= {sizes.qe_min}")]
    e2 = [gate("E-P2", 5 * c["V"], 3 * c["n0"], 5 * c["V"] >= 3 * c["n0"], "5*V >= 3*n0")]
    return {"H-P1": h1, "H-P2": h2, "E-P1": e1, "E-P2": e2}


def passed(parts):
    return all(part["pass"] for part in parts)


def stage1_states(gates):
    if not passed(gates["H-P1"]):
        hqr = "H_FAIL_P1"
    else:
        hqr = "H_S1_PASS" if passed(gates["H-P2"]) else "H_UNREAD"
    if not passed(gates["E-P1"]):
        egr = "E_FAIL_P1"
    else:
        egr = "E_S1_PASS" if passed(gates["E-P2"]) else "E_FAIL_P2"
    return hqr, egr


def stage1_conclusion(hqr, egr):
    alive = [name for name, state in (("HQR", hqr), ("EGR", egr)) if state.endswith("_S1_PASS")]
    return (STAGE1_PASS if alive else "REACH_STOP"), alive


def descriptive_eligible(c, sizes):
    """2.15: alt_testbed_eligible of the MuSiQue run (the H-P1 rule with Q1 >= 50 and both H-P2 inequalities)."""
    return 5 * c["n1"] >= c["n_ME"] and c["Q1"] >= sizes.q1_min_desc and 20 * c["A"] >= 7 * c["n1"] and \
        c["n_p"] >= sizes.np_min and 20 * (c["A_p"] - c["B_p"]) >= 3 * c["n_p"]


# ----------------------------------------------------------------------------- stage two (2.12, 2.13)

def bootstrap_low_sum(values, reps=BOOT_REPS, seed=BOOT_SEED):
    """sel_core.bootstrap_low_sum: the resampled sum at sorted index 250 of 10,000 (scaled for other numbers)."""
    from work3 import sel_core

    return sel_core.bootstrap_low_sum(values, reps=reps, seed=seed)


def stage2_gates(p_entries, e2e, n_s, repaired, sizes, directions):
    """e2e: {model: {item: row}} of the greedy P trajectories; repaired: {model: number of D3 R0E states repaired}.
    Returns the gates of the directions in `directions`."""
    eligible = [entry for entry in p_entries if classify_answers(entry["golden"])["eligible"]]
    n_pe, n_p = len(eligible), len(p_entries)

    def hit(model):
        return sum(1 for entry in eligible if e2e[model][entry["item"]]["hit"])

    def em(model):
        return sum(1 for entry in p_entries if e2e[model][entry["item"]]["em"])

    out = {}
    if "HQR" in directions:
        lift = hit("HQR") - max(hit("RET"), hit("BASE"))
        guard = em("HQR") - em("RET")
        d = [int(e2e["HQR"][entry["item"]]["hit"]) - int(e2e["PLA"][entry["item"]]["hit"]) for entry in eligible]
        low = bootstrap_low_sum(d, reps=sizes.reps)
        out["H-P3"] = [gate("H-P3a", 100 * lift, 3 * n_pe, 100 * lift >= 3 * n_pe,
                            "100*(hit(HQR) - max(hit(RET), hit(BASE))) >= 3*N_Pe"),
                       gate("H-P3b", 200 * guard, -n_p, 200 * guard >= -n_p, "200*(em(HQR) - em(RET)) >= -N_P")]
        out["H-M"] = [gate("H-M", low, 0, low > 0, "bootstrap lower bound of sum(hit_i(HQR) - hit_i(PLA)) > 0")]
        out["H-M"][0]["sum"] = sum(d)
    if "EGR" in directions:
        lift = repaired["EGR"] - max(repaired["RET"], repaired["BASE"])
        guard = em("EGR") - em("RET")
        out["E-P3"] = [gate("E-P3a", 25 * lift, 2 * n_s, 25 * lift >= 2 * n_s,
                            "25*(c(EGR) - max(c(RET), c(BASE))) >= 2*n_S"),
                       gate("E-P3b", 200 * guard, -n_p, 200 * guard >= -n_p, "200*(em(EGR) - em(RET)) >= -N_P")]
    out["counts"] = {"N_P": n_p, "N_Pe": n_pe, "n_S": n_s,
                     "hit": {model: hit(model) for model in e2e}, "em": {model: em(model) for model in e2e},
                     "repaired": dict(repaired)}
    return out


def yield_states(n_hqr, n_egr, n_s, sizes, directions):
    """2.12: the feasibility floor of the probe, checked before training."""
    out = {}
    if "HQR" in directions:
        out["HQR"] = n_hqr >= sizes.yield_min
    if "EGR" in directions:
        out["EGR"] = n_egr >= sizes.yield_min and n_s >= sizes.ns_min
    return out


def stage2_states(gates, yields, stage1):
    """The second-stage state of each direction (a direction that did not survive stage one keeps its state)."""
    hqr, egr = stage1
    if hqr == "H_S1_PASS":
        if not yields.get("HQR"):
            hqr = "H_FAIL_YIELD"
        elif not passed(gates["H-P3"]):
            hqr = "H_FAIL_P3"
        else:
            hqr = "H_PASS" if passed(gates["H-M"]) else "H_FAIL_MECH"
    if egr == "E_S1_PASS":
        if not yields.get("EGR"):
            egr = "E_FAIL_YIELD"
        else:
            egr = "E_PASS" if passed(gates["E-P3"]) else "E_FAIL_P3"
    return hqr, egr


def decision(stage1, final):
    """2.13, rows 3-7 (rows 1 and 2 are the technical stops of the orchestrator): (verdict, row). stage1: the
    first-stage states of HQR and EGR; final: their states after the probe (the same when it did not run)."""
    if stage1[0] != "H_S1_PASS" and stage1[1] != "E_S1_PASS":
        return "REACH_STOP", 3
    hqr, egr = final
    if hqr == "H_PASS" and egr == "E_PASS":
        return "REACH_GO", 4
    if hqr == "H_PASS":
        return "HQR_GO", 5
    if egr == "E_PASS":
        return "EGR_GO", 6
    return "REACH_STOP", 7


# ----------------------------------------------------------------------------- report-only readings (2.14)

def frac(numerator, denominator):
    return None if not denominator else [numerator, denominator]


def ratio_interval(units, label, reps):
    """95% interval of sum(num)/sum(den) by resampling the units (questions), 2.14: indices 250 and 9,750 of
    10,000 (scaled). units: [(num, den)]."""
    if not units:
        return None
    generator = random.Random(reach_seed("boot", label))
    n, values = len(units), []
    for _ in range(reps):
        num = den = 0
        for _ in range(n):
            a, b = units[generator.randrange(n)]
            num += a
            den += b
        values.append(Fraction(num, den) if den else Fraction(0))
    values.sort()
    low, high = values[LOW_INDEX * reps // BOOT_REPS], values[(BOOT_REPS - LOW_INDEX) * reps // BOOT_REPS - 1]
    return [float(low), float(high)]


def diff_interval(pairs, label, reps):
    """95% interval of the mean paired difference (pairs: [(a_i, b_i)] per question)."""
    if not pairs:
        return None
    generator = random.Random(reach_seed("boot", label))
    n, values = len(pairs), []
    for _ in range(reps):
        total = 0
        for _ in range(n):
            a, b = pairs[generator.randrange(n)]
            total += a - b
        values.append(Fraction(total, n))
    values.sort()
    low, high = values[LOW_INDEX * reps // BOOT_REPS], values[(BOOT_REPS - LOW_INDEX) * reps // BOOT_REPS - 1]
    return [float(low), float(high)]


def class_shares(entries, classes):
    by_dataset = {entry["item"]: entry["dataset"] for entry in entries}
    out = {}
    for dataset in sorted(set(by_dataset.values())) + ["all"]:
        counts = Counter(name for (item, _rollout), name in classes.items()
                         if dataset == "all" or by_dataset[item] == dataset)
        total = sum(counts.values())
        out[dataset] = {name: frac(counts.get(name, 0), total) for name in CLASSES}
        out[dataset]["samples"] = total
    return out
