"""sel_diag_v1: the pure-standard-library core (protocol sections 2.1-2.13).

Keys and seeds, the question sets, the 8-sample pool and its candidates, the vote readers (MAJ, RGV, CONF), the
bootstraps, the readings J1-J4, the gates G1-G3, M and T, and the decision table. Every gate compares exact
fractions or integers; nothing here touches a GPU, a file or the network.
"""

import hashlib
import math
import random
from collections import Counter
from fractions import Fraction

from work3.mv_votes import credit, maj_monte_carlo, n_correct, pass_at_k, top_wrong
from work3.rspo_text import item_key, normalize_answer

PROTOCOL = "sel_diag_v1.2"  # v1.1, v1.2: implementation only; keys keep the "sel_diag_v1|" prefix

# ----------------------------------------------------------------------------- frozen constants

GPU_SEED = 20261211
BOOT_SEED = 20261211
BOOT_REPS = 10000
LOW_INDEX = 250  # the lower bound is the sorted resample at index 250 (0-based) of 10,000
SCALE = 840  # lcm(1..8): every MAJ@8 credit times SCALE is an integer
K_POOL = 8
K_MAIN = 16
K_FULL = 64
TRIGGER_VOTES = 7  # triggered when the top key has fewer than 7 of the 8 votes
M_CAND = 3
LAMBDAS = (Fraction(1, 2), Fraction(1), Fraction(2))
MC_SUBSETS = 4000
ANSWER_RATE = Fraction(995, 1000)

T0PP_PER_SET = 500
MT_CAP = 3000
TQ_PER_SET = 24000

TRAIN_STEPS = 150
TRAIN_BATCH = 128
GROUP = 8
VAL_ROWS = 256
SAVE_EVERY = 50
SMOKE_STEPS = 2
SEEDS = (1, 2, 3)
EPISODES_NEEDED = TRAIN_STEPS * TRAIN_BATCH + VAL_ROWS  # 19,456

JUDGE_DATASETS = ("nq", "hotpotqa")
MT_DATASETS = (("nq", "test"), ("triviaqa", "test"), ("popqa", "test"), ("hotpotqa", "dev"),
               ("2wikimultihopqa", "dev"), ("musique", "dev"), ("bamboogle", "test"))
TRAIN_FILES = (("nq", "train"), ("hotpotqa", "train"))

E0_SHA256 = "63d1120b65f5baee41c915fc01a8456eb268c11987ce90f7716bfede812cc931"   # v1 E0 (v1 key prefix)
E0P_SHA256 = "87768c7a45cf6fe38e14a927341b98e7bc1500cd224243894f444df864bb7af7"  # v2 E0' (v2 key prefix)
T0_SHA256 = "5972d8368428bbb57352239e5829ad787ac8bd4d0a33997cc6e25696d7cac55d"   # v1 T0
T0P_SHA256 = "d90ba5729996ef5787943834ab44a6714c531abd922f8d0f4d8dc29a297fcb4f"  # v2 T0'

# thresholds (protocol 2.9, 2.11, 2.12, 2.13)
H8_MIN = Fraction(8, 100)
G2A, G2A_LB = Fraction(30, 1000), Fraction(15, 1000)
G2B = Fraction(10, 1000)
G3A, G3A_LB = Fraction(20, 1000), Fraction(10, 1000)
G3B = Fraction(10, 100)
G3C = Fraction(3, 100)
G1A, G1A_LB = Fraction(20, 1000), Fraction(10, 1000)
G1B = Fraction(-10, 1000)
M1 = Fraction(20, 1000)
M2_DATASETS = 5
T1_CHS, T2_CHS = Fraction(15, 1000), Fraction(10, 1000)
T1_SA, T2_SA = Fraction(15, 1000), Fraction(10, 1000)

DIAG_VERDICTS = ("INFEASIBLE_DIAG", "UNTESTABLE_DIAG", "UNTESTABLE_NO_HEADROOM", "CHS_GO", "SA_GO",
                 "CHS_GO_NOMECH", "EGS_GO", "SEL_STOP")
GO_FOR = {"chs": ("CHS_GO", "CHS_GO_NOMECH"), "sa": ("SA_GO",), "egs": ("EGS_GO",)}
METHOD_ARM = {"chs": "BOTH", "sa": "POOL", "egs": "EGS"}


class SetShort(ValueError):
    code = "SET_SHORT"

    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail


# ----------------------------------------------------------------------------- keys and seeds (2.1)

def sel_key(*parts):
    return hashlib.sha256(("sel_diag_v1|" + "|".join(str(part) for part in parts)).encode("utf-8")).hexdigest()


def sel_seed(*parts):
    return int(sel_key(*parts)[:8], 16)


def mc_seed(collection, item, k):
    return int(sel_key("maj", collection, item, k)[:16], 16)


def trainer_seed(direction, arm, seed):
    return sel_seed("trainer", direction, arm, seed) & 0x7FFFFFFF


def set_sha256(label, entries):
    return sel_key("set", label, *[entry["item"] + "=" + entry["qkey"] for entry in entries])


# ----------------------------------------------------------------------------- question sets (2.3)

def entry_of(dataset, row):
    return {"item": item_key(dataset, row["qkey"]), "dataset": dataset, "qkey": row["qkey"],
            "question": row["question"], "golden": list(row["golden"])}


def select(tag, dataset, rows, exclude, count, cap=None):
    """Rows of one dataset without the excluded question keys, de-duplicated (first occurrence), ordered by
    sel_key(tag, dataset, qkey); the first `count` (SetShort when fewer), or the first min(cap, available)."""
    seen, pool = set(), []
    for row in rows:
        qkey = row["qkey"]
        if qkey in exclude or qkey in seen:
            continue
        seen.add(qkey)
        pool.append(row)
    pool.sort(key=lambda row: sel_key(tag, dataset, row["qkey"]))
    if count is not None:
        if len(pool) < count:
            raise SetShort(f"{tag}/{dataset}: {len(pool)} questions available, {count} needed")
        chosen = pool[:count]
    else:
        if not pool:
            raise SetShort(f"{tag}/{dataset}: no question available")
        chosen = pool[:min(cap, len(pool))]
    entries = [entry_of(dataset, row) for row in chosen]
    if len({entry["item"] for entry in entries}) != len(entries):
        raise SetShort(f"{tag}/{dataset}: item key collision")
    return entries, len(pool)


def build_t0pp(train_rows, exclude, per_set=T0PP_PER_SET):
    """T0'': 500 per training file, without v1 T0 and v2 T0' (exclude: their question keys)."""
    out, counts = [], {}
    for dataset in JUDGE_DATASETS:
        entries, available = select("t0pp", dataset, train_rows[dataset], exclude, per_set)
        out += entries
        counts[dataset] = {"available": available, "chosen": len(entries)}
    return out, counts


def build_mt(eval_rows, exclude, cap=MT_CAP):
    """MT: per evaluation file, without E0, E0' and Q_train, the first min(cap, available) by sel_key("mt", ...)."""
    out, counts = [], {}
    for dataset, _split in MT_DATASETS:
        entries, available = select("mt", dataset, eval_rows[dataset], exclude, None, cap)
        out += entries
        counts[dataset] = {"available": available, "chosen": len(entries)}
    return out, counts


def build_tq(train_rows, exclude, per_set=TQ_PER_SET):
    out, counts = [], {}
    for dataset in JUDGE_DATASETS:
        entries, available = select("tq", dataset, train_rows[dataset], exclude, per_set)
        out += entries
        counts[dataset] = {"available": available, "chosen": len(entries)}
    return out, counts


# ----------------------------------------------------------------------------- votes, pool and candidates (2.4)

def gold_keys(golden):
    return sorted({key for key in (normalize_answer(answer) for answer in golden) if key})


def vote_of(record):
    """The record's vote key, or None (bottom): no answer, empty after normalisation, or the v2 closing answer."""
    if record.get("closing_answer"):
        return None
    return record.get("key")


def pool_records(records, k):
    """The records of rollouts 0..k-1 in rollout order (missing ones are an error of the caller)."""
    chosen = sorted((row for row in records if not row.get("greedy") and 0 <= row["rollout"] < k),
                    key=lambda row: row["rollout"])
    if [row["rollout"] for row in chosen] != list(range(k)):
        raise ValueError(f"pool of {k}: rollouts {[row['rollout'] for row in chosen]}")
    return chosen


def candidates(pool):
    """H: up to M_CAND keys by votes (ties by first appearance), each with its surface string (most frequent raw
    answer under the key, ties by first appearance) and its votes."""
    order, votes, surfaces = {}, Counter(), {}
    for index, row in enumerate(pool):
        key = vote_of(row)
        if key is None:
            continue
        order.setdefault(key, index)
        votes[key] += 1
        surfaces.setdefault(key, Counter())[row["answer"].strip()] += 1
    ranked = sorted(votes, key=lambda key: (-votes[key], order[key]))
    out = []
    for key in ranked[:M_CAND]:
        counts = surfaces[key]
        first = {}
        for row in pool:
            if vote_of(row) == key:
                first.setdefault(row["answer"].strip(), len(first))
        surface = sorted(counts, key=lambda text: (-counts[text], first[text]))[0]
        out.append({"key": key, "surface": surface, "votes": votes[key], "rank": len(out)})
    return out


def is_triggered(pool):
    counts = Counter(key for key in (vote_of(row) for row in pool) if key is not None)
    return not counts or max(counts.values()) < TRIGGER_VOTES


def majority_answer(pool):
    """The top key's surface on an untriggered pool (exactly one key has >= 7 votes there)."""
    found = candidates(pool)
    return found[0]["surface"] if found else None


def maj_credit(pool, correct):
    return credit([vote_of(row) for row in pool], set(correct))


def pass_indicator(pool, correct):
    return int(any(vote_of(row) is not None and vote_of(row) in correct for row in pool))


def em_of(answer, correct):
    key = normalize_answer(answer) if answer else ""
    return int(bool(key) and key in correct)


def answered(answer):
    return bool(answer) and bool(normalize_answer(answer))


# ----------------------------------------------------------------------------- weighted votes (2.6)

def weighted_credit(keys, weights, correct):
    """Weighted plurality over non-None keys; ties split evenly; None when every weight is zero (caller falls back)."""
    totals = {}
    for key, weight in zip(keys, weights):
        if key is None:
            continue
        totals[key] = totals.get(key, Fraction(0)) + Fraction(weight)
    if not totals or max(totals.values()) <= 0:
        return None
    top = max(totals.values())
    tied = [key for key, total in totals.items() if total == top]
    return Fraction(sum(1 for key in tied if key in correct), len(tied))


def answer_tokens(text):
    return set(normalize_answer(text or "").split())


def rgv_weight(answer, docs):
    """max over shown documents of |T(a) & T(d)| / |T(a)| (T: normalised token set)."""
    tokens = answer_tokens(answer)
    if not tokens or not docs:
        return Fraction(0)
    return max(Fraction(len(tokens & answer_tokens(doc)), len(tokens)) for doc in docs)


def rgv_credit(pool, docs_by_rollout, correct):
    keys = [vote_of(row) for row in pool]
    weights = [rgv_weight(row.get("answer"), docs_by_rollout.get(row["rollout"], [])) if key is not None else 0
               for row, key in zip(pool, keys)]
    found = weighted_credit(keys, weights, set(correct))
    return credit(keys, set(correct)) if found is None else found


def conf_weight(mean_logprob):
    """exp(mean token log-probability) as an exact fraction of the float (ties are then exact)."""
    return Fraction(math.exp(mean_logprob)) if mean_logprob is not None else Fraction(0)


def conf_credit(pool, correct):
    keys = [vote_of(row) for row in pool]
    weights = [conf_weight(row.get("mean_logprob")) if key is not None else 0 for row, key in zip(pool, keys)]
    found = weighted_credit(keys, weights, set(correct))
    return credit(keys, set(correct)) if found is None else found


# ----------------------------------------------------------------------------- bootstraps (2.1, 2.11)

def scaled(value):
    """A credit difference times SCALE as an integer (exact: every denominator divides SCALE)."""
    product = Fraction(value) * SCALE
    if product.denominator != 1:
        raise ValueError(f"{value} times {SCALE} is not an integer")
    return int(product)


def bootstrap_low_sum(values, reps=BOOT_REPS, seed=BOOT_SEED):
    """The resampled sum at sorted index LOW_INDEX (scaled for other replicate numbers) of integer values."""
    generator = random.Random(seed)
    values = list(values)
    n = len(values)
    if not n:
        return 0
    sums = sorted(sum(values[generator.randrange(n)] for _ in range(n)) for _ in range(reps))
    return sums[LOW_INDEX * reps // BOOT_REPS]


def mean_and_low(differences, reps=BOOT_REPS):
    """(mean, bootstrap lower bound of the mean) of credit differences, both exact fractions."""
    values = [scaled(value) for value in differences]
    n = len(values)
    if not n:
        return Fraction(0), Fraction(0)
    return Fraction(sum(values), n * SCALE), Fraction(bootstrap_low_sum(values, reps), n * SCALE)


def stratified_low(groups, reps=BOOT_REPS, seed=BOOT_SEED):
    """Lower bound of the macro mean (equal weight per group) under resampling within each group."""
    generator = random.Random(seed)
    names = sorted(groups)
    data = {name: [scaled(value) for value in groups[name]] for name in names}
    macros = []
    for _ in range(reps):
        total = Fraction(0)
        for name in names:
            values = data[name]
            n = len(values)
            total += Fraction(sum(values[generator.randrange(n)] for _ in range(n)), n * SCALE)
        macros.append(total / len(names))
    macros.sort()
    return macros[LOW_INDEX * reps // BOOT_REPS]


def macro(groups):
    names = sorted(groups)
    return sum((Fraction(sum((Fraction(v) for v in groups[name]), Fraction(0)), len(groups[name]))
                for name in names), Fraction(0)) / len(names)


# ----------------------------------------------------------------------------- readings J1-J4 (2.8)

def sg16(keys_by_item, correct_by_item, collection, subsets=MC_SUBSETS, fill_bottom=False):
    """Pass@16 - MAJ@16 over 64-sample keys (bottom not voting); with fill_bottom every bottom becomes a correct vote."""
    total_pass, total_maj = Fraction(0), Fraction(0)
    for item, keys in keys_by_item.items():
        correct = correct_by_item[item]
        if fill_bottom:
            keys = [correct[0] if key is None and correct else key for key in keys]
        n, c = len(keys), n_correct(keys, set(correct))
        total_pass += pass_at_k(n, c, 16)
        total_maj += maj_monte_carlo(keys, set(correct), 16, mc_seed(collection, item, 16), subsets)
    count = len(keys_by_item)
    return (total_pass - total_maj) / count if count else Fraction(0)


def flippable(keys, correct):
    n, c, m = len(keys), n_correct(keys, set(correct)), top_wrong(keys, set(correct))
    return 10 * c >= n and c < m


def top_wrong_key(keys, correct):
    order, counts = {}, Counter()
    for index, key in enumerate(keys):
        if key is None or key in correct:
            continue
        order.setdefault(key, index)
        counts[key] += 1
    if not counts:
        return None
    return sorted(counts, key=lambda key: (-counts[key], order[key]))[0]


def j2_share(keys_by_item, correct_by_item):
    """Among flippable questions: the share whose top wrong key is the same in rollouts 0..31 and 32..63."""
    same = total = 0
    for item, keys in keys_by_item.items():
        correct = set(correct_by_item[item])
        if not flippable(keys, correct):
            continue
        total += 1
        first, second = top_wrong_key(keys[:32], correct), top_wrong_key(keys[32:], correct)
        same += int(first is not None and first == second)
    return {"flippable": total, "same": same, "share": Fraction(same, total) if total else None,
            "overturned": bool(total) and 100 * same < 60 * total}


def j3(greedy_em_by_dataset, maj64_by_dataset):
    """greedy EM vs MAJ@64 per dataset; overturned when greedy exceeds MAJ@64 by more than 2 points anywhere."""
    out, overturned = {}, False
    for name in sorted(greedy_em_by_dataset):
        gap = greedy_em_by_dataset[name] - maj64_by_dataset[name]
        out[name] = {"greedy": greedy_em_by_dataset[name], "maj64": maj64_by_dataset[name], "gap": gap}
        overturned = overturned or gap > Fraction(2, 100)
    return {"datasets": out, "overturned": overturned}


def j4(counts):
    """counts: {"U": u, "I": i} over wrong valid samples of S_gap; U share and whether it reaches one half."""
    u, i = counts.get("U", 0), counts.get("I", 0)
    return {"U": u, "I": i, "u_share": Fraction(u, u + i) if u + i else None, "overturned": u + i > 0 and 2 * u >= u + i}


# ----------------------------------------------------------------------------- gates G1-G3 (2.9)

def rate_ok(answers):
    n = len(answers)
    return n > 0 and 1000 * sum(1 for answer in answers if answered(answer)) >= 995 * n


def cells_positive(rows, arm):
    sums = {}
    for row in rows:
        sums[row["cell"]] = sums.get(row["cell"], Fraction(0)) + row["em"][arm] - row["maj8"]
    return {cell: value > 0 for cell, value in sorted(sums.items())}


def gate_g2(rows, reps=BOOT_REPS):
    mean_a, low_a = mean_and_low([row["em"]["BOTH"] - row["maj8"] for row in rows], reps)
    mean_b, low_b = mean_and_low([row["em"]["BOTH"] - row["em"]["POOL"] for row in rows], reps)
    cells = cells_positive(rows, "BOTH")
    a = mean_a >= G2A and low_a >= G2A_LB
    b = mean_b >= G2B and low_b > 0
    c = bool(cells) and all(cells.values())
    return {"a": a, "b": b, "c": c, "all": a and b and c, "mean_both_minus_maj8": mean_a, "low_a": low_a,
            "mean_both_minus_pool": mean_b, "low_b": low_b, "cells": cells}


def gate_g3(rows, t0pp_rows, reps=BOOT_REPS):
    mean_a, low_a = mean_and_low([row["em"]["POOL"] - row["maj8"] for row in rows], reps)
    s2 = [row for row in rows if row["s2"]]
    s2_mean = (sum((row["em"]["POOL"] - row["maj8"] for row in s2), Fraction(0)) / len(s2)) if s2 else None
    dev = (sum((row["em"]["POOL"] - row["maj8"] for row in t0pp_rows), Fraction(0)) / len(t0pp_rows)
           if t0pp_rows else None)
    a = mean_a >= G3A and low_a >= G3A_LB
    b = s2_mean is not None and s2_mean >= G3B
    c = dev is not None and dev >= G3C
    return {"a": a, "b": b, "c": c, "all": a and b and c, "mean_pool_minus_maj8": mean_a, "low_a": low_a,
            "s2_questions": len(s2), "s2_mean": s2_mean, "t0pp_mean": dev}


def gate_g1(rows, reps=BOOT_REPS):
    mean_a, low_a = mean_and_low([row["em"]["EGS"] - row["maj8"] for row in rows], reps)
    closed = [row for row in rows if row["closed_correct"]]
    c_mean = (sum((row["em"]["EGS"] - row["maj8"] for row in closed), Fraction(0)) / len(closed)) if closed else None
    cells = cells_positive(rows, "EGS")
    a = mean_a >= G1A and low_a >= G1A_LB
    b = c_mean is None or c_mean >= G1B
    c = bool(cells) and all(cells.values())
    return {"a": a, "b": b, "c": c, "all": a and b and c, "mean_egs_minus_maj8": mean_a, "low_a": low_a,
            "closed_questions": len(closed), "closed_mean": c_mean, "cells": cells}


def headroom(rows):
    n = len(rows)
    value = (Fraction(sum(row["pass8"] for row in rows)) - sum((row["maj8"] for row in rows), Fraction(0))) / n
    return value, value >= H8_MIN


def decide(g1, g2, g3):
    """Rows 3-8 of the decision table (rows 0-2 are decided before the gates are computed)."""
    if g2["all"]:
        return "CHS_GO", "G2_ALL"
    if g2["a"] and g2["c"] and not g2["b"]:
        if g3["all"]:
            return "SA_GO", "POOL_SUFFICES"
        return "CHS_GO_NOMECH", "G2_NO_MECHANISM"
    if g3["all"]:
        return "SA_GO", "G3_ALL"
    if g1["all"]:
        return "EGS_GO", "G1_ALL"
    return "SEL_STOP", "NO_GATE"


# ----------------------------------------------------------------------------- the main-table gate M (2.11)

def gate_main(rows, arm, reps=BOOT_REPS):
    """rows: per question {"dataset", "em": {arm: 0/1}, "maj8": Fraction, "rgv8": Fraction}."""
    by_maj, by_rgv = {}, {}
    for row in rows:
        by_maj.setdefault(row["dataset"], []).append(row["em"][arm] - row["maj8"])
        by_rgv.setdefault(row["dataset"], []).append(row["em"][arm] - row["rgv8"])
    per_dataset = {name: sum(values, Fraction(0)) / len(values) for name, values in sorted(by_maj.items())}
    macro_maj = macro(by_maj)
    positive = sum(1 for value in per_dataset.values() if value > 0)
    low_maj = stratified_low(by_maj, reps)
    low_rgv = stratified_low(by_rgv, reps)
    m1, m2, m3 = macro_maj >= M1, positive >= M2_DATASETS, low_maj > 0 and low_rgv > 0
    return {"m1": m1, "m2": m2, "m3": m3, "all": m1 and m2 and m3, "macro_minus_maj8": macro_maj,
            "macro_minus_rgv8": macro(by_rgv), "low_maj8": low_maj, "low_rgv8": low_rgv,
            "datasets_positive": positive, "per_dataset_minus_maj8": per_dataset}


def main_verdict(direction, valid, gate):
    if not valid:
        return "UNTESTABLE_MAIN", "METHOD_ANSWER_RATE"
    tag = direction.upper()
    return (f"{tag}_MAIN_PASS", "M_ALL") if gate["all"] else (f"{tag}_MAIN_FAIL", "M_NOT_ALL")


# ----------------------------------------------------------------------------- training gates T (2.12, 2.13)

def macro_of(rows, value):
    groups = {}
    for row in rows:
        groups.setdefault(row["dataset"], []).append(value(row))
    return macro(groups)


def gate_chs_train(rows):
    """rows: per MT question {"dataset", "em": {"BOTH", "chsrl-1".., "nosearch-1"..}, ...}."""
    per_seed = {seed: macro_of(rows, lambda row, s=seed: row["em"][f"chsrl-{s}"] - row["em"]["BOTH"])
                for seed in SEEDS}
    vs_nosearch = {seed: macro_of(rows, lambda row, s=seed: row["em"][f"chsrl-{s}"] - row["em"][f"nosearch-{s}"])
                   for seed in SEEDS}
    mean_t1 = sum(per_seed.values(), Fraction(0)) / len(SEEDS)
    mean_t2 = sum(vs_nosearch.values(), Fraction(0)) / len(SEEDS)
    t1 = mean_t1 >= T1_CHS and all(value > 0 for value in per_seed.values())
    t2 = mean_t2 >= T2_CHS
    if t1 and t2:
        verdict = "CHS_TRAIN_GO"
    elif t1:
        verdict = "CHS_TRAIN_NOSEARCH"
    else:
        verdict = "CHS_TRAIN_FAIL"
    return {"t1": t1, "t2": t2, "mean_chsrl_minus_both": mean_t1, "per_seed_minus_both": per_seed,
            "mean_chsrl_minus_nosearch": mean_t2, "per_seed_minus_nosearch": vs_nosearch}, verdict


def gate_sa_train(rows):
    """rows: per MT question {"dataset", "em": {"init", "sa-1".., "ttrl-1"..}}."""
    vs_ttrl = {seed: macro_of(rows, lambda row, s=seed: row["em"][f"sa-{s}"] - row["em"][f"ttrl-{s}"])
               for seed in SEEDS}
    vs_init = {seed: macro_of(rows, lambda row, s=seed: row["em"][f"sa-{s}"] - row["em"]["init"]) for seed in SEEDS}
    mean_t1 = sum(vs_ttrl.values(), Fraction(0)) / len(SEEDS)
    mean_t2 = sum(vs_init.values(), Fraction(0)) / len(SEEDS)
    t1 = mean_t1 >= T1_SA and all(value > 0 for value in vs_ttrl.values())
    t2 = mean_t2 >= T2_SA
    if t1 and t2:
        verdict = "SA_TRAIN_GO"
    elif t2:
        verdict = "SA_TRAIN_NOADV"
    else:
        verdict = "SA_TRAIN_FAIL"
    return {"t1": t1, "t2": t2, "mean_sa_minus_ttrl": mean_t1, "per_seed_minus_ttrl": vs_ttrl,
            "mean_sa_minus_init": mean_t2, "per_seed_minus_init": vs_init}, verdict


# ----------------------------------------------------------------------------- EGS selection (2.6)

def egs_choice(cands, deltas, lam):
    """cands: H in vote order; deltas: {key: [delta_t ...]} over trajectories with a search. S(h) = ln v(h) +
    lam * mean delta; ties: more votes, then first appearance (the order of H)."""
    best, best_score = None, None
    for index, cand in enumerate(cands):
        values = deltas.get(cand["key"]) or []
        score = math.log(cand["votes"]) + (float(lam) * (sum(values) / len(values)) if values else 0.0)
        rank = (score, cand["votes"], -index)
        if best_score is None or rank > best_score:
            best, best_score = cand, rank
    return best


def choose_lambda(scores):
    """scores: {lambda: mean em on T0''}; the largest mean, ties to the smaller lambda."""
    return sorted(scores, key=lambda lam: (-scores[lam], lam))[0]


# ----------------------------------------------------------------------------- JSON-friendly numbers

def plain(value):
    """Fractions as {"num", "den", "value"} recursively, for the summaries (exact and readable)."""
    if isinstance(value, Fraction):
        return {"num": value.numerator, "den": value.denominator, "value": round(float(value), 6)}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value
