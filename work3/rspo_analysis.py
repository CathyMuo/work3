"""Readings, integer gates, validity checks and the verdict of the retrieval-smoothing diagnostic, plus the retrieval
self-checks, the descriptive diagnostics, the bootstrap intervals and the example picks. Standard library only;
passage texts come from an injected `contents_of(doc_id)`.

Frozen protocol: research/protocols/rspo_diag_v1.md (sections 5.6, 6.8, 8, 9 and 11).
"""

import math
import random
import re
from collections import Counter

from work3.rspo_noise import World, inclusion_by_rank, overlap_count, select, standardise
from work3.rspo_text import (DATASETS, G, GLOBAL_SEED, K_SHOW, M_POOL, MAX_MODEL_LEN, MAX_NEW_TOKENS,
                             MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS, PROTOCOL, ascii_clip, classify_answers, doc_hit,
                             doc_token_string, key_hash, request_seed, tokens)

A1_MIN, A2_MIN, A3A_MIN, A3B_MAX = 0.30, 0.25, 0.05, 0.10
A2_MIN_DENOM = 30
BOOTSTRAP = 2000
BOOTSTRAP_LOW = 50  # of 2000 sorted replicates: the interval is the values at positions 50 and 1949
N_NONFAIL_SAMPLE = 500
SELFCHECK_RECOMPUTE = 200
EXAMPLE_COUNTS = (("NEAR", 20), ("READ", 6), ("MISS", 6))
BUCKETS = (("4-10", 4, 10), ("11-25", 11, 25), ("26-50", 26, 50))
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def _ratio(num, den):
    return num / den if den else None


def searches(record):
    """The executed retrievals of a trajectory."""
    return [turn for turn in record["turns"] if turn["action"] == "search" and turn["pool"] is not None]


def _by_item(records, world=None):
    table = {}
    for record in records:
        if world is None or record["world"] == world:
            table.setdefault(record["item"], []).append(record)
    for rows in table.values():
        rows.sort(key=lambda record: record["rollout"])
    return table


# ----------------------------------------------------------------------------- groups and categories

def group_rewards(records, world=None):
    """{item: [em of rollouts 0..4]}; raises when a group does not have exactly those five trajectories."""
    result = {}
    for item, rows in _by_item(records, world).items():
        if [record["rollout"] for record in rows] != list(range(G)):
            raise ValueError(f"{item}: expected rollouts 0..{G - 1}, got {[record['rollout'] for record in rows]}")
        result[item] = [int(record["em"]) for record in rows]
    return result


def complete_rewards(records, world, items):
    """group_rewards restricted to the sampled items whose five trajectories are present and finished."""
    table, result = _by_item(records, world), {}
    for entry in items:
        rows = table.get(entry["item"], [])
        if [record["rollout"] for record in rows] == list(range(G)) and all(record["done"] for record in rows):
            result[entry["item"]] = [int(record["em"]) for record in rows]
    return result


def split_groups(rewards):
    """(all wrong, all correct, mixed) item sets."""
    wrong = {item for item, values in rewards.items() if sum(values) == 0}
    right = {item for item, values in rewards.items() if sum(values) == len(values)}
    return wrong, right, set(rewards) - wrong - right


def s2_groups(items, rewards, n_nonfail=N_NONFAIL_SAMPLE):
    """Section 7, item 1: the all-wrong groups and the sample of the others, both in sample order."""
    wrong = [entry for entry in items if entry["item"] in rewards and sum(rewards[entry["item"]]) == 0]
    others = [entry for entry in items if entry["item"] in rewards and sum(rewards[entry["item"]]) > 0]
    chosen = {entry["item"] for entry in
              sorted(others, key=lambda entry: key_hash("s2n", entry["item"]))[:n_nonfail]}
    return wrong, [entry for entry in others if entry["item"] in chosen]


class DocStrings:
    """Passage token strings cached by document id (a negative id, which only a broken pool has, holds nothing)."""

    def __init__(self, contents_of):
        self.contents_of, self.cache = contents_of, {}

    def __call__(self, doc):
        value = self.cache.get(doc)
        if value is None:
            value = self.cache[doc] = doc_token_string(self.contents_of(doc)) if doc >= 0 else " "
        return value


def bucket_of(rank):
    """The near-miss bucket of an initial near-miss rank (4 to 50)."""
    return next(label for label, low, high in BUCKETS if low <= rank <= high)


def categorize(F, items, s1_records, contents_of, kind="matchable", strings=None):
    """Section 8: for each matchable all-wrong item, "READ" (a shown passage holds an answer), "NEAR" (only ranks 4
    to 50 of some pool do; best_rank is the smallest such rank) or "MISS". `kind="strict"` uses the strict aliases
    and keeps only the items that have one."""
    strings = strings or DocStrings(contents_of)
    table, result = _by_item(s1_records), {}
    for entry in items:
        item = entry["item"]
        if item not in F:
            continue
        label = classify_answers(entry["golden"])
        aliases = label[kind]
        if not label["eligible"] or not aliases:
            continue
        read, best, issued = False, None, 0
        for record in table.get(item, []):
            for turn in searches(record):
                issued += 1
                if not read and any(doc_hit(strings(doc), aliases) for doc in turn["shown"]):
                    read = True
                limit = M_POOL if best is None else best - 1
                for rank, (doc, _) in enumerate(turn["pool"][:limit], 1):
                    if rank > K_SHOW and doc_hit(strings(doc), aliases):
                        best = rank
                        break
        cat = "READ" if read else "NEAR" if best is not None else "MISS"
        result[item] = {"cat": cat, "noquery": issued == 0, "best_rank": best if cat == "NEAR" else None}
    return result


# ----------------------------------------------------------------------------- S2 readings, gates, verdict

def _mixed(values):
    return 0 < sum(values) < len(values)


def _kind(values):
    return "all_wrong" if sum(values) == 0 else "all_correct" if sum(values) == len(values) else "mixed"


def s2_readings(F, N, s2_records):
    """Section 8 over the all-wrong items F and the sampled others N (iterables of item keys)."""
    det, sig = group_rewards(s2_records, "det"), group_rewards(s2_records, "sig")
    F, N = list(F), list(N)
    n_det, n_sig = sum(_mixed(det[x]) for x in F), sum(_mixed(sig[x]) for x in F)
    S = sum(sum(det[x]) - sum(sig[x]) for x in N)
    matrix = Counter(f"{_kind(det[x])}->{_kind(sig[x])}" for x in N)
    return {"F": len(F), "N": len(N), "n_det": n_det, "n_sig": n_sig, "C_det": _ratio(n_det, len(F)),
            "C_sig": _ratio(n_sig, len(F)), "delta_C": _ratio(n_sig - n_det, len(F)), "S": S,
            "D": _ratio(S, G * len(N)),
            "C_ge1": {"det": _ratio(sum(sum(det[x]) > 0 for x in F), len(F)),
                      "sig": _ratio(sum(sum(sig[x]) > 0 for x in F), len(F))},
            "N_mixed": {"det": sum(_mixed(det[x]) for x in N), "sig": sum(_mixed(sig[x]) for x in N)},
            "transitions_N": {"all_correct->mixed": matrix["all_correct->mixed"],
                              "mixed->all_wrong": matrix["mixed->all_wrong"],
                              "mixed->all_correct": matrix["mixed->all_correct"],
                              "matrix": dict(sorted(matrix.items()))}}


def gates(F, I, near, FE, n_sig=None, n_det=None, S=None, N=None, a2_min_denom=A2_MIN_DENOM):
    """Section 8, decided in integer arithmetic. A3a and A3b are unmet when S2 was not run; |F| = 0 fails A3."""
    ran = n_sig is not None
    return {
        "A1": {"num": F, "den": I, "value": _ratio(F, I), "threshold": A1_MIN, "pass": I > 0 and 10 * F >= 3 * I},
        "A2": {"num": near, "den": FE, "value": _ratio(near, FE), "threshold": A2_MIN, "min_den": a2_min_denom,
               "pass": FE >= a2_min_denom and FE > 0 and 4 * near >= FE},
        "A3a": {"num": n_sig - n_det if ran else None, "den": F,
                "value": _ratio(n_sig - n_det, F) if ran else None, "threshold": A3A_MIN, "n_sig": n_sig,
                "n_det": n_det, "pass": ran and F > 0 and 20 * (n_sig - n_det) >= F},
        "A3b": {"num": S, "den": G * N if ran else None, "value": _ratio(S, G * N) if ran else None,
                "threshold": A3B_MAX, "pass": ran and 10 * S <= 5 * N},
    }


def literal_readings(n_sig, n_det, F, S, N):
    """Section 9, item 6: the draft's original numbers, reported only."""
    ran = n_sig is not None and F > 0
    return {"C_sig_ge_0_15": bool(ran and 20 * n_sig >= 3 * F),
            "delta_C_ge_0_15": bool(ran and 20 * (n_sig - n_det) >= 3 * F),
            "D_le_0_03": bool(n_sig is not None and 20 * S <= 3 * N)}


def decide(s0_passed, validity, gate_table):
    """Section 9, rows 1 to 6: (verdict, exit code)."""
    if not s0_passed:
        return "INCOMPLETE", 4
    if not all(validity.values()):
        return "INCOMPLETE", 1
    if not gate_table["A1"]["pass"]:
        return "UNTESTABLE_NO_PLATEAU", 0
    if not gate_table["A2"]["pass"]:
        return "UNTESTABLE_NO_NEARMISS", 0
    if not (gate_table["A3a"]["pass"] and gate_table["A3b"]["pass"]):
        return "NO-GO", 0
    return "PASS_TO_A4", 0


# ----------------------------------------------------------------------------- self-checks and validity

def trajectory_key(record):
    return f"{record['stage']}|{record['world']}|{record['item']}|{record['rollout']}"


def retrieval_selfchecks(s1_records, s2_records, sigma0, sample=SELFCHECK_RECOMPUTE):
    """Section 5.6. sigma0 may be None when S2 was not run."""
    det = list(s1_records) + [record for record in s2_records if record["world"] == "det"]
    sig = [record for record in s2_records if record["world"] == "sig"]
    det_checked = det_failed = repeat_checked = repeat_failed = 0
    for record in det:
        for turn in searches(record):
            det_checked += 1
            det_failed += turn["shown"] != [doc for doc, _ in turn["pool"][:K_SHOW]]
    candidates = []
    for record in sig:
        seen = {}
        for turn in searches(record):
            if turn["query"] in seen:
                repeat_checked += 1
                repeat_failed += seen[turn["query"]] != turn["shown"]
            seen.setdefault(turn["query"], turn["shown"])
            candidates.append((key_hash("chk", trajectory_key(record), turn["t"]), record, turn))
    candidates.sort(key=lambda row: row[0])
    recompute_failed, chosen = 0, candidates[:sample] if sigma0 is not None else []
    for _, record, turn in chosen:
        pool = [(doc, score) for doc, score in turn["pool"]]
        recompute_failed += select(pool, sigma0, World("s2", record["item"], record["rollout"])) != turn["shown"]
    return {"det_top3": {"checked": det_checked, "failed": det_failed},
            "repeated_query": {"checked": repeat_checked, "failed": repeat_failed},
            "recompute": {"checked": len(chosen), "failed": recompute_failed, "available": len(candidates)},
            "ok": not (det_failed or repeat_failed or recompute_failed)}


def _expected_trajectories(records, entries, worlds):
    """Number of (item, world) groups without exactly rollouts 0..4 finished, and of unexpected trajectories."""
    table = {}
    for record in records:
        table.setdefault((record["item"], record["world"]), []).append(record)
    wanted = {(entry["item"], world) for entry in entries for world in worlds}
    bad = sum(1 for key in wanted
              if sorted(record["rollout"] for record in table.get(key, [])) != list(range(G))
              or not all(record["done"] for record in table.get(key, [])))
    extra = sum(len(rows) for key, rows in table.items() if key not in wanted)
    return {"incomplete_groups": bad, "unexpected_trajectories": extra}


def _pool_ok(turn):
    pool = turn["pool"]
    return pool is not None and len(pool) == M_POOL and all(doc >= 0 for doc, _ in pool)


def validity_checks(*, s0_passed, data_unchanged, fingerprint_stable, items, s1_records, s2_records, s2_items,
                    sigma0, calibration_ok, within_time, bundle_ok=True):
    """Section 11: ({check: bool}, details). `s2_items` is None when S2 was not run."""
    records = list(s1_records) + list(s2_records)
    s1_state = _expected_trajectories(s1_records, items, ("det",))
    s2_state = None if s2_items is None else _expected_trajectories(s2_records, s2_items, ("det", "sig"))
    trajectories_ok = not any(s1_state.values()) and s2_state is not None and not any(s2_state.values())
    bad_pools = sum(1 for record in records for turn in record["turns"]
                    if turn["action"] == "search" and turn["t"] <= MAX_SEARCH_TURNS and not _pool_ok(turn))
    selfchecks = retrieval_selfchecks(s1_records, s2_records, sigma0)
    long_prompts = sum(1 for record in records if record["turns"] and
                       record["turns"][0]["prompt_tokens"] > MAX_PROMPT_TOKENS)
    no_room = sum(1 for record in records for turn in record["turns"]
                  if min(MAX_NEW_TOKENS, MAX_MODEL_LEN - turn["prompt_tokens"] - 1) < 1)
    seeds, mismatched = {}, 0
    for record in s2_records:
        for turn in record["turns"]:
            key = (record["item"], record["rollout"], turn["t"])
            mismatched += turn["seed"] != request_seed("s2", *key)
            mismatched += seeds.setdefault(key, turn["seed"]) != turn["seed"]
    validity = {"s0_passed": bool(s0_passed), "data_unchanged": bool(data_unchanged),
                "fingerprint_stable": bool(fingerprint_stable), "trajectories_complete": bool(trajectories_ok),
                "pools_full": bad_pools == 0, "retrieval_selfchecks": selfchecks["ok"],
                "calibration_ok": bool(calibration_ok), "prompt_lengths_ok": long_prompts == 0 and no_room == 0,
                "s2_seeds_paired": s2_items is not None and mismatched == 0, "within_time": bool(within_time),
                "bundle_ascii_within_limit": bool(bundle_ok)}
    details = {"s1": s1_state, "s2": s2_state, "bad_pools": bad_pools, "selfchecks": selfchecks,
               "long_prompts": long_prompts, "no_room": no_room, "seed_mismatches": mismatched}
    return validity, details


# ----------------------------------------------------------------------------- descriptive diagnostics

def normalise_query(query):
    return re.sub(r"\s+", " ", query.strip().casefold())


def repeat_rates(records):
    total = repeats = 0
    for record in records:
        seen = set()
        for turn in searches(record):
            query = normalise_query(turn["query"])
            total += 1
            repeats += query in seen
            seen.add(query)
    return {"searches": total, "repeats": repeats, "rate": _ratio(repeats, total)}


def behavior(records):
    n = len(records)
    turns = [turn for record in records for turn in record["turns"]]
    observed = [turn for turn in turns if turn["obs_tokens"] is not None]
    ends = Counter()
    for record in records:
        last = record["turns"][-1] if record["turns"] else None
        if last is None or not record["done"]:
            ends["unfinished"] += 1
        elif last["action"] == "answer":
            ends["answered_in_final_turn" if last["t"] > MAX_SEARCH_TURNS else "answered"] += 1
        else:
            ends["no_answer"] += 1
    return {"trajectories": n, "mean_searches": _ratio(sum(len(searches(record)) for record in records), n),
            "share_with_search": _ratio(sum(bool(searches(record)) for record in records), n),
            "answer_rate": _ratio(sum(bool(record["answer"]) for record in records), n),
            "em_rate": _ratio(sum(record["em"] for record in records), n),
            "invalid_action_share": _ratio(sum(turn["action"] == "invalid" for turn in turns), len(turns)),
            "end_reasons": dict(sorted(ends.items())),
            "finish_reasons": dict(sorted(Counter(str(turn["finish"]) for turn in turns).items())),
            "mean_generated_tokens": _ratio(sum(turn["gen_tokens"] for turn in turns), n),
            "truncated_observation_share": _ratio(sum(bool(turn["obs_truncated"]) for turn in observed),
                                                  len(observed)),
            "max_context_tokens": max((record["context_tokens"] for record in records), default=None)}


def pool_counts(records):
    """Distinct query strings of one stage with a tie at the pool boundary, and with a degenerate pool."""
    seen, ties, flat = set(), 0, 0
    for record in records:
        for turn in searches(record):
            if turn["query"] in seen:
                continue
            seen.add(turn["query"])
            ties += bool(turn["tie"])
            flat += standardise([score for _, score in turn["pool"]])[3]
    return {"queries": len(seen), "tie_at_boundary": ties, "degenerate": flat}


def _quantile(values, q):
    position = q * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def pool_z_stats(instances):
    """Mean standardised score at ranks 1 to 5 and the quantiles of the rank-3 minus rank-4 gap."""
    rows = [standardise([score for _, score in pool])[0] for _, pool in instances]
    if not rows:
        return {"instances": 0}
    gaps = sorted(z[K_SHOW - 1] - z[K_SHOW] for z in rows)
    return {"instances": len(rows),
            "mean_z_by_rank": [math.fsum(z[rank] for z in rows) / len(rows) for rank in range(5)],
            "gap_rank3_rank4": {"mean": math.fsum(gaps) / len(gaps),
                                **{f"q{int(q * 100):02d}": _quantile(gaps, q) for q in QUANTILES}}}


def calibration_record(result, cal_items, instances):
    """Section 6, item 8, plus the inclusion share of every original rank at sigma_0."""
    Q, R = result["Q"], result["R"]

    def share(count, size):
        return None if count is None or not size else count / (K_SHOW * R * size)

    record = {**result, "O_hat_bracket": None if result["bracket"] is None else
              {key: share(value, Q) for key, value in result["bracket"].items()},
              "sigma0_repr": None if result["sigma0"] is None else repr(result["sigma0"]),
              "O_hat_sigma0": share(result["O_cnt"], Q), "O_hat_sigma0_by_dataset": None, "inclusion_by_rank": None,
              "pool_z": pool_z_stats(instances)}
    if result["sigma0"] is not None:
        by_dataset = {}
        for name in DATASETS:
            subset = [item for (key, _), item in zip(instances, cal_items) if key.startswith(name + ":")]
            by_dataset[name] = {"instances": len(subset),
                                "O_hat": share(overlap_count(subset, result["sigma0"]), len(subset))}
        record["O_hat_sigma0_by_dataset"] = by_dataset
        record["inclusion_by_rank"] = inclusion_by_rank(cal_items, result["sigma0"])
    return record


# ----------------------------------------------------------------------------- bootstrap

def bootstrap(all_wrong, near, diffs_F, rows_N, replicates=BOOTSTRAP, seed=GLOBAL_SEED):
    """Section 9, item 9. `all_wrong`: 0/1 per item; `near`: 0/1 per matchable all-wrong item; `diffs_F`: mixed_sig
    minus mixed_det per all-wrong item; `rows_N`: (reward sum det minus sig, mixed_sig minus mixed_det) per sampled
    other item. One resample per replicate in this order; the interval is the sorted values at 50 and 1949 (of 2000)."""
    rng = random.Random(seed)
    values = {name: [] for name in ("a1", "a2", "delta_C", "D", "delta_P_sig")}
    for _ in range(replicates):
        a1 = sum(rng.choices(all_wrong, k=len(all_wrong))) / len(all_wrong) if all_wrong else None
        a2 = sum(rng.choices(near, k=len(near))) / len(near) if near else None
        delta_c = sum(rng.choices(diffs_F, k=len(diffs_F))) / len(diffs_F) if diffs_F else None
        d = mixed_n = None
        if rows_N:
            drawn = rng.choices(rows_N, k=len(rows_N))
            d = sum(row[0] for row in drawn) / (G * len(drawn))
            mixed_n = sum(row[1] for row in drawn) / len(drawn)
        delta_p = None
        if a1 is not None and (delta_c is not None or mixed_n is not None):
            delta_p = (a1 * delta_c if delta_c is not None else 0.0) + \
                ((1 - a1) * mixed_n if mixed_n is not None else 0.0)
        for name, value in zip(values, (a1, a2, delta_c, d, delta_p)):
            values[name].append(value)
    low = BOOTSTRAP_LOW * replicates // BOOTSTRAP
    high = replicates - 1 - low
    result = {"replicates": replicates, "seed": seed, "positions": [low, high]}
    for name, series in values.items():
        kept = sorted(value for value in series if value is not None)
        result[name] = [kept[low], kept[high]] if len(kept) == replicates else None
    return result


def psig(a1, C_F, C_N):
    """Section 9, item 5: the share of mixed groups over the whole training distribution."""
    if a1 is None or (C_F is None and a1 > 0) or (C_N is None and a1 < 1):
        return None
    return a1 * (C_F or 0.0) + (1 - a1) * (C_N or 0.0)


# ----------------------------------------------------------------------------- examples

def hit_span(contents, aliases):
    """(start, end) in the original text of the first answer-string occurrence (to the whitespace-delimited chunk)."""
    words, spans = [], []
    for match in re.finditer(r"\S+", contents):
        for word in tokens(match.group()):
            words.append(word)
            spans.append(match.span())
    best = None
    for alias in aliases:
        target = alias.split()
        for start in range(len(words) - len(target) + 1):
            if words[start:start + len(target)] == target:
                if best is None or spans[start][0] < best[0]:
                    best = (spans[start][0], spans[start + len(target) - 1][1])
                break
    return best


def _representative(cat, info, rows, aliases, strings):
    """(query, pool rank, doc) of the retrieval that shows why the item has its category."""
    for record in rows:
        for turn in searches(record):
            ranked = [doc for doc, _ in turn["pool"]]
            if cat == "NEAR":
                rank = info["best_rank"]
                if len(ranked) >= rank and doc_hit(strings(ranked[rank - 1]), aliases):
                    return turn["query"], rank, ranked[rank - 1]
            elif cat == "READ":
                for doc in turn["shown"]:
                    if doc_hit(strings(doc), aliases):
                        return turn["query"], ranked.index(doc) + 1, doc
            else:
                return turn["query"], None, None
    return "", None, None


def pick_examples(categories, items, s1_records, contents_of, counts=EXAMPLE_COUNTS, strings=None):
    """Section 9, item 10; every string is ASCII-escaped and clipped."""
    strings = strings or DocStrings(contents_of)
    table = _by_item(s1_records)
    entries = {entry["item"]: entry for entry in items}
    examples = []
    for cat, number in counts:
        chosen = sorted((item for item, info in categories.items() if info["cat"] == cat),
                        key=lambda item: key_hash("ex", cat, item))[:number]
        for item in chosen:
            entry, info = entries[item], categories[item]
            aliases = classify_answers(entry["golden"])["matchable"]
            query, rank, doc = _representative(cat, info, table.get(item, []), aliases, strings)
            title = snippet = ""
            if doc is not None:
                contents = contents_of(doc)
                title = contents.split("\n")[0]
                span = hit_span(contents, aliases) or (0, 0)
                left = max(0, span[0] - max(0, (240 - (span[1] - span[0])) // 2))
                snippet = contents[left:left + 240]
            examples.append({"cat": cat, "item": item, "dataset": entry["dataset"],
                             "question": ascii_clip(entry["question"], 200),
                             "golden": [ascii_clip(answer, 60) for answer in entry["golden"][:3]],
                             "query": ascii_clip(query, 150), "rank": rank, "title": ascii_clip(title, 200),
                             "snippet": ascii_clip(snippet, 240)})
    return examples


# ----------------------------------------------------------------------------- the summary

def _delta(members, det, sig):
    n_det, n_sig = sum(_mixed(det[x]) for x in members), sum(_mixed(sig[x]) for x in members)
    return {"n": len(members), "n_det": n_det, "n_sig": n_sig, "delta_C": _ratio(n_sig - n_det, len(members))}


def _fraction(num, den):
    return {"num": num, "den": den, "value": _ratio(num, den)}


def optional_readings(items, records, contents_of, strings=None):
    """Section 4.9: A1 and A2 style readings and the category shares of the reporting arm; no gates."""
    rewards = complete_rewards(records, "det", items)
    wrong = split_groups(rewards)[0]
    categories = categorize(wrong, items, records, contents_of, strings=strings)
    shares = Counter(info["cat"] for info in categories.values())
    return {"items": len(rewards), "a1": _fraction(len(wrong), len(rewards)),
            "a2": _fraction(shares["NEAR"], len(categories)),
            "categories": {cat: _fraction(shares[cat], len(categories)) for cat in ("READ", "NEAR", "MISS")},
            "miss_without_query": sum(info["cat"] == "MISS" and info["noquery"] for info in categories.values()),
            "behavior": behavior(records), "repeat_rates": repeat_rates(records), "pools": pool_counts(records)}


def summarize(*, run_id, code_fingerprint, s0_passed, data_unchanged, fingerprint_stable, within_time, items,
              s1_records, s2_records, calibration, contents_of, optional_records=None, optional_status=None,
              seconds=None, bundle_ok=True, n_nonfail=N_NONFAIL_SAMPLE, a2_min_denom=A2_MIN_DENOM,
              replicates=BOOTSTRAP):
    """(summary, examples, optional summary or None). `calibration` is calibration_record(...) or None."""
    strings = DocStrings(contents_of)
    rewards = complete_rewards(s1_records, "det", items)
    wrong_entries, nonfail_entries = s2_groups(items, rewards, n_nonfail)
    wrong, right, mixed = split_groups(rewards)
    labels = {entry["item"]: classify_answers(entry["golden"]) for entry in items}
    eligible = {item for item, label in labels.items() if label["eligible"] and item in rewards}
    categories = categorize(wrong, items, s1_records, contents_of, strings=strings)
    strict = categorize(wrong, items, s1_records, contents_of, kind="strict", strings=strings)
    near = {item for item, info in categories.items() if info["cat"] == "NEAR"}
    sigma0 = None if calibration is None else calibration["sigma0"]

    F_keys = [entry["item"] for entry in wrong_entries]
    N_keys = [entry["item"] for entry in nonfail_entries]
    s2_ran = sigma0 is not None and bool(s2_records)
    det = complete_rewards(s2_records, "det", wrong_entries + nonfail_entries)
    sig = complete_rewards(s2_records, "sig", wrong_entries + nonfail_entries)
    F2 = [x for x in F_keys if x in det and x in sig]
    N2 = [x for x in N_keys if x in det and x in sig]
    readings2 = s2_readings(F2, N2, [record for record in s2_records
                                     if record["item"] in det and record["item"] in sig]) if s2_ran else None
    gate_table = gates(len(wrong), len(rewards), len(near), len(categories),
                       readings2 and readings2["n_sig"], readings2 and readings2["n_det"],
                       readings2 and readings2["S"], readings2 and readings2["N"], a2_min_denom)
    validity, details = validity_checks(
        s0_passed=s0_passed, data_unchanged=data_unchanged, fingerprint_stable=fingerprint_stable, items=items,
        s1_records=s1_records, s2_records=s2_records,
        s2_items=wrong_entries + nonfail_entries if sigma0 is not None else None, sigma0=sigma0,
        calibration_ok=calibration is not None and calibration["ok"], within_time=within_time, bundle_ok=bundle_ok)
    verdict, exit_code = decide(s0_passed, validity, gate_table)

    a1 = _ratio(len(wrong), len(rewards))
    paired = set(F2)
    by_dataset = {}
    for name in DATASETS:
        members = [x for x in rewards if x.startswith(name + ":")]
        wrong_d = [x for x in members if x in wrong]
        row = {"a1": _fraction(len(wrong_d), len(members)),
               "a2": _fraction(sum(x in near for x in wrong_d), sum(x in categories for x in wrong_d))}
        if readings2:
            F_d = [x for x in F2 if x.startswith(name + ":")]
            N_d = [x for x in N2 if x.startswith(name + ":")]
            part = _delta(F_d, det, sig)
            S_d = sum(sum(det[x]) - sum(sig[x]) for x in N_d)
            row.update(C_det=_fraction(part["n_det"], len(F_d)), C_sig=_fraction(part["n_sig"], len(F_d)),
                       delta_C=part["delta_C"], D=_fraction(S_d, G * len(N_d)))
        by_dataset[name] = row

    shares = Counter(info["cat"] for info in categories.values())
    category_rows = {}
    for cat in ("READ", "NEAR", "MISS"):
        members = [x for x in F_keys if x in categories and categories[x]["cat"] == cat]
        category_rows[cat] = {"share": _fraction(shares[cat], len(categories)),
                              "s2": _delta([x for x in members if x in paired], det, sig) if readings2 else None}
    category_rows["MISS"]["without_query"] = sum(info["cat"] == "MISS" and info["noquery"]
                                                 for info in categories.values())
    unmatched = [x for x in F_keys if x not in categories]
    category_rows["unmatchable"] = {"n": len(unmatched),
                                    "s2": _delta([x for x in unmatched if x in paired], det, sig)
                                    if readings2 else None}
    buckets = {}
    for label, _, _ in BUCKETS:
        members = [x for x in F_keys if x in near and bucket_of(categories[x]["best_rank"]) == label]
        buckets[label] = {"n": len(members),
                          "s2": _delta([x for x in members if x in paired], det, sig) if readings2 else None}

    F_eligible = [x for x in F_keys if x in eligible]
    eligible_only = {"a1": _fraction(len(F_eligible), len(eligible)),
                     "s2": _delta([x for x in F_eligible if x in paired], det, sig) if readings2 else None}
    s2_det = [record for record in s2_records if record["world"] == "det"]
    s2_sig = [record for record in s2_records if record["world"] == "sig"]

    p_table = None
    if readings2:
        C_F = {world: _ratio(readings2[f"n_{world}"], len(F2)) for world in ("det", "sig")}
        C_N = {world: _ratio(readings2["N_mixed"][world], len(N2)) for world in ("det", "sig")}
        values = {world: psig(a1, C_F[world], C_N[world]) for world in ("det", "sig")}
        p_table = {**values, "delta": None if None in values.values() else values["sig"] - values["det"],
                   "C_w_N": C_N}

    intervals = None
    if rewards:
        intervals = bootstrap(
            [int(entry["item"] in wrong) for entry in items if entry["item"] in rewards],
            [int(x in near) for x in F_keys if x in categories],
            [int(_mixed(sig[x])) - int(_mixed(det[x])) for x in F2] if readings2 else [],
            [(sum(det[x]) - sum(sig[x]), int(_mixed(sig[x])) - int(_mixed(det[x]))) for x in N2]
            if readings2 else [], replicates=replicates)

    examples = pick_examples(categories, items, s1_records, contents_of, strings=strings)
    optional_summary = None
    if optional_records is not None:
        optional_summary = {"protocol": PROTOCOL, "arm": "s1opt", **(optional_status or {}),
                            "readings": optional_readings(items, optional_records, contents_of, strings)}

    strict_near = sum(info["cat"] == "NEAR" for info in strict.values())
    pools = {"s1": pool_counts(s1_records), "s2": pool_counts(s2_records)}
    readings = {
        "by_dataset": by_dataset,
        "categories": category_rows,
        "near_miss_buckets": buckets,
        "strict_alias_a2": _fraction(strict_near, len(strict)),
        "eligible_only": eligible_only,
        "repeat_rates": {"s1": repeat_rates(s1_records), "s2_det": repeat_rates(s2_det),
                         "s2_sig": repeat_rates(s2_sig), "selfcheck_repeated_query":
                         details["selfchecks"]["repeated_query"]},
        "psig": p_table,
        "transitions_N": readings2 and readings2["transitions_N"],
        "C_ge1": readings2 and readings2["C_ge1"],
        "literal_C_sig_vs_0_15": literal_readings(readings2 and readings2["n_sig"], readings2 and readings2["n_det"],
                                                  len(F2), readings2 and readings2["S"], len(N2)),
        "calibration": calibration,
        "behavior": {"s1": behavior(s1_records), "s2_det": behavior(s2_det), "s2_sig": behavior(s2_sig),
                     "s1opt": behavior(optional_records) if optional_records is not None else None},
        "bootstrap_ci": intervals,
        "optional_arm": optional_status or {"ran": False, "reason": "not requested"},
        "tie_at_boundary": {stage: counts["tie_at_boundary"] for stage, counts in pools.items()},
        "degenerate_pools": {stage: counts["degenerate"] for stage, counts in pools.items()},
    }
    trajectory_counts = Counter(f"{record['stage']}/{record['world']}" for record in
                                list(s1_records) + list(s2_records) + list(optional_records or []))
    summary = {
        "protocol": PROTOCOL, "run": run_id, "verdict": verdict, "exit_code": exit_code,
        "code_fingerprint": code_fingerprint, "validity": validity, "validity_details": details,
        "gates": gate_table,
        "sigma0": {"repr": None if sigma0 is None else repr(sigma0), "value": sigma0},
        "readings": readings,
        "counts": {"items": len(items), "complete_groups": len(rewards), "F": len(wrong), "S": len(right),
                   "M": len(mixed), "E": len(eligible), "F_and_E": len(categories), "N": len(N_keys),
                   "trajectories": dict(sorted(trajectory_counts.items()))},
        "seconds": seconds or {},
    }
    return summary, examples, optional_summary
