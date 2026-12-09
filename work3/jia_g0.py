"""G0 of jia_test_v1 and the sampling shared with the G1 evaluation: the three frozen question sets (section 2.3), the
search-agent episodes with real retrieval at temperature 1.0 (several samples per question, plus one greedy sample in
G1), the GPU worker, and the readings and gates of G0 (section 2.4) and G1 (section 2.5).

The sets, the episode loop and the readings use the standard library only; the GPU worker
(`python -m work3.jia_g0 worker`) reuses mv_t3.GpuBackend (vLLM, the exact E5 searcher and the corpus).

Frozen protocol: research/protocols/jia_test_v1.md (sections 2.2 to 2.5).
"""

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from work3.jia_votes import BOOTSTRAP_SEED, high_share, jia_key, jia_seed, mc_seed, signal, vote_key
from work3.mv_core import StageFailed, claim, json_lines, read_chunk, write_chunk, write_json
from work3.mv_votes import (LOW_INDEX, credit, kappa, maj_monte_carlo, median, n_correct, number, pass_at_k,
                            top_wrong)
from work3.rspo_episode import Traj, max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             extract_answer, information_block, item_key, normalize_answer, parse_action,
                             prompt_question, user_message)

DATASETS = (("nq", "test", "train"), ("hotpotqa", "dev", "train"))  # (name, evaluation split, training split)
LAST_TURN = MAX_SEARCH_TURNS + 1
K_SHOW = 3
CHUNK = 250
MODEL = "searchr1"  # the model label of G0 in the Monte Carlo seeds
G0_VERDICTS = ("PASS_G0", "FAIL_G0", "UNTESTABLE_G0", "INFEASIBLE_G0")
G1_VERDICTS = ("PASS_G1", "WEAK_G1", "FAIL_G1", "INVALID_G1", "INFEASIBLE_G1")
ARMS = (("a", "grpo"), ("b", "majority"))  # (arm, objective); arm A is the reference


@dataclass(frozen=True)
class Sizes:
    """The frozen sizes of sections 2.3 to 2.5. Only the tests and the self-test use smaller ones."""

    per_set: int = 1000
    samples: int = 64
    train_samples: int = 8
    ks: tuple = (1, 4, 16, 64)
    gate_k: int = 16
    mc_subsets: int = 4000
    replicates: int = 10000
    eval_samples: int = 16
    maj_k: int = 5
    steps: int = 100
    batch: int = 128
    smoke_steps: int = 2
    save_every: int = 25
    parse_min: Fraction = Fraction(98, 100)


# ----------------------------------------------------------------------------- the sets (section 2.3)

def _entry(name, row):
    return {"item": item_key(name, row["qkey"]), "dataset": name, "question": prompt_question(row["question"]),
            "golden": list(row["golden"]), "qkey": row["qkey"]}


def _ordered(rows, tag, name):
    return sorted(rows, key=lambda row: jia_key(tag, name, row["qkey"]))


def build_sets(eval_rows, train_rows, sizes=Sizes()):
    """{"e0", "t0", "v1"}: lists of entries in the frozen order, and the counts per set and dataset. eval_rows and
    train_rows map a dataset name to the de-duplicated rows of kr_data.read_set. A set that cannot be filled raises
    ValueError (an input problem, not a reading)."""
    sets, counts = {"e0": [], "t0": [], "v1": []}, {}
    for name, _eval_split, _train_split in DATASETS:
        e0 = [_entry(name, row) for row in _ordered(eval_rows[name], "g0", name)[:sizes.per_set]]
        t0 = [_entry(name, row) for row in _ordered(train_rows[name], "g0train", name)[:sizes.per_set]]
        taken = {entry["qkey"] for entry in e0}
        v1 = [_entry(name, row) for row in _ordered(eval_rows[name], "g1val", name)
              if row["qkey"] not in taken][:sizes.per_set]
        counts[name] = {"eval_rows": len(eval_rows[name]), "train_rows": len(train_rows[name]), "e0": len(e0),
                        "t0": len(t0), "v1": len(v1)}
        for label, chosen in (("e0", e0), ("t0", t0), ("v1", v1)):
            if len(chosen) != sizes.per_set:
                raise ValueError(f"SET_SHORT: {label} has {len(chosen)} questions of {name}, {sizes.per_set} needed")
            if len({entry["item"] for entry in chosen}) != len(chosen):
                raise ValueError(f"ITEM_COLLISION: two questions of {label}/{name} share an item key")
            sets[label] += chosen
    return sets, counts


def set_sha256(label, entries):
    return jia_key("set", label, *[entry["item"] + "=" + entry["qkey"] for entry in entries])


def write_entries(path, entries):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")


def read_entries(path):
    return json_lines(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- episodes (sections 2.2, 2.4, 2.5)

@dataclass
class JTraj(Traj):
    tag: str = ""
    greedy: bool = False
    want_logprobs: bool = False
    turn: int = 1
    gold_keys: list = field(default_factory=list)
    key: object = None


def gold_keys(golden):
    return sorted({key for key in (normalize_answer(answer) for answer in golden) if key})


def build_trajs(tag, entries, samples, greedy, encode_prompt):
    """`samples` sampled trajectories per question (rollouts 0..samples-1) and, when `greedy`, one greedy trajectory
    (rollout -1); encode_prompt(user content) -> token ids."""
    trajs = []
    for entry in entries:
        ids = list(encode_prompt(user_message(entry["question"])))
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"{entry['item']}: prompt of {len(ids)} tokens")
        keys = gold_keys(entry["golden"])
        for rollout in range(samples):
            trajs.append(JTraj(tag, "real", entry["item"], entry["dataset"], rollout, list(ids), tag=tag,
                               gold_keys=keys))
        if greedy:
            trajs.append(JTraj(tag, "real", entry["item"], entry["dataset"], -1, list(ids), tag=tag, greedy=True,
                               gold_keys=keys))
    return trajs


def request_seed(tag, item, rollout, turn):
    """Section 2.7: jia_seed(tag, item, r, turn) for tag g0, g0train and g1eval; greedy requests carry no seed."""
    return jia_seed(tag, item, rollout, turn)


def _observe(traj, turn, text, encode):
    ids = list(encode(text))
    turn["obs_tokens"] = len(ids)
    turn["obs_truncated"] = len(ids) > MAX_OBS_TOKENS
    traj.context += ids[:MAX_OBS_TOKENS]


def run_episodes(trajs, generate, retrieve, contents_of, encode, on_turn=None):
    """Every trajectory to its end under the Search-R1 v0.3 contract (at most 4 searches and one closing turn, the
    exact top 3 shown), one synchronised turn at a time; same driver as mv_t3 with this protocol's seeds.

    generate(active, t, seeds, limits) returns (text, generated tokens, finish, stop string) per active trajectory;
    retrieve(queries) returns {query: (pool, tie)}."""
    for t in range(1, LAST_TURN + 1):
        active = [traj for traj in trajs if not traj.done]
        if not active:
            break
        seeds = [None if traj.greedy else request_seed(traj.tag, traj.item, traj.rollout, t) for traj in active]
        outputs = generate(active, t, seeds, [max_tokens_for(traj) for traj in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for traj, seed, output in zip(active, seeds, outputs):
            text, gen_tokens, finish, stop_str = output[:4]
            kind, content = parse_action(text)
            traj.turns.append({"t": t, "seed": seed, "gen_tokens": gen_tokens, "finish": finish, "stop_str": stop_str,
                               "action": kind, "query": None, "shown": None, "obs_tokens": None,
                               "obs_truncated": None, "text": text})
            traj.context += list(encode(text))
            traj.turn = t + 1
            if kind == "answer" or t >= LAST_TURN:
                traj.done = True
                continue
            if kind == "search":
                pending.append((traj, content))
            else:
                _observe(traj, traj.turns[-1], INVALID_MESSAGE, encode)
                traj.n_invalid += 1
        if pending:
            found = retrieve([query for _, query in pending])
            for traj, query in pending:
                pool, _tie = found[query]
                shown = [doc for doc, _ in pool[:K_SHOW]]
                turn = traj.turns[-1]
                turn.update(query=query, shown=shown)
                _observe(traj, turn, information_block([contents_of(doc) for doc in shown]), encode)
                traj.n_search += 1
        if on_turn is not None:
            on_turn(t, trajs)


def record_of(traj):
    """The compact record of one trajectory; the turn texts are not kept (the readings never use them)."""
    traj.answer = extract_answer([turn["text"] for turn in traj.turns])
    traj.key = vote_key(traj.answer)
    traj.em = int(traj.key is not None and traj.key in traj.gold_keys)
    return {"item": traj.item, "dataset": traj.dataset, "tag": traj.tag, "rollout": traj.rollout,
            "greedy": traj.greedy, "answer": traj.answer, "key": traj.key, "em": traj.em,
            "finished": bool(traj.turns) and traj.turns[-1]["finish"] != "length", "done": traj.done,
            "n_search": traj.n_search, "n_invalid": traj.n_invalid,
            "turns": [{"action": turn["action"], "finish": turn["finish"], "gen_tokens": turn["gen_tokens"],
                       "query": turn["query"]} for turn in traj.turns]}


def process_unit(tag, entries, samples, greedy, backend):
    trajs = build_trajs(tag, entries, samples, greedy, backend.encode_prompt)
    run_episodes(trajs, backend.generate, backend.retrieve, backend.contents_of, backend.encode,
                 getattr(backend, "on_turn", None))
    return [record_of(traj) for traj in trajs]


# ----------------------------------------------------------------------------- units and the GPU worker

def plan_units(directory, phase, entries):
    """phase is a directory label (g0a, g0b, eval-a, eval-b)."""
    return [{"name": f"{phase}-{index:03d}", "path": str(Path(directory) / phase / f"chunk-{index:03d}.jsonl"),
             "items": [entry["item"] for entry in entries[start:start + CHUNK]]}
            for index, start in enumerate(range(0, len(entries), CHUNK))]


def collect(units):
    rows = []
    for unit in units:
        found = read_chunk(unit["path"])
        if found is None:
            raise StageFailed("UNIT_MISSING", f"unit {unit['name']} is missing or damaged")
        rows += found
    return rows


def worker(args):
    from work3 import mv_t3

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    mv_t3.GPU_SEED = plan["gpu_seed"]  # section 2.7: engine seed 20261209 + rank (GpuBackend reads the module value)
    GpuBackend = mv_t3.GpuBackend
    entries = {entry["item"]: entry for entry in read_entries(plan["entries"])}
    status = Path(plan["status"])
    done = 0

    def write_status(turn, unit):
        write_json(status, {"rank": plan["rank"], "units_done": done, "turn": turn, "unit": unit,
                            "updated_at": int(time.time())})

    write_status(0, None)
    backend = None
    try:
        for unit in plan["units"]:
            if read_chunk(unit["path"]) is not None or not claim(plan["claims"], unit["name"]):
                continue
            if backend is None:
                backend = GpuBackend(plan)
            backend.on_turn = lambda t, every, label=unit["name"]: write_status(t, label)
            rows = process_unit(plan["tag"], [entries[item] for item in unit["items"]], plan["samples"],
                                plan["greedy"], backend)
            backend.searcher.cache.clear()
            write_chunk(Path(unit["path"]), rows)
            done += 1
            write_status(0, None)
    finally:
        if backend is not None:
            backend.close()
    return 0


# ----------------------------------------------------------------------------- readings

def group_records(entries, records, samples, greedy=False):
    """{item: {"keys": [keys of rollouts 0..samples-1], "greedy": record or None, "records": [...]}}; raises
    StageFailed when a planned trajectory is missing or doubled (a technical fault, not a reading)."""
    table = {entry["item"]: {"keys": [None] * samples, "seen": set(), "greedy": None, "records": []}
             for entry in entries}
    for row in records:
        slot = table.get(row["item"])
        if slot is None:
            raise StageFailed("UNPLANNED_RECORD", f"record of an unplanned question {row['item']}")
        if row["rollout"] == -1:
            if slot["greedy"] is not None:
                raise StageFailed("DOUBLE_RECORD", f"two greedy records of {row['item']}")
            slot["greedy"] = row
        else:
            if row["rollout"] in slot["seen"] or not 0 <= row["rollout"] < samples:
                raise StageFailed("DOUBLE_RECORD", f"rollout {row['rollout']} of {row['item']}")
            slot["seen"].add(row["rollout"])
            slot["keys"][row["rollout"]] = row["key"]
        slot["records"].append(row)
    missing = [item for item, slot in table.items()
               if len(slot["seen"]) != samples or (greedy and slot["greedy"] is None)]
    if missing:
        raise StageFailed("TRAJECTORIES_MISSING", f"{len(missing)} questions lack planned trajectories")
    return table


def parse_rate(records):
    """(answered, finished): trajectories whose last generation was not cut at the token cap, and those of them
    with a non-empty <answer> (the 98% feasibility condition)."""
    finished = [row for row in records if row["finished"]]
    return sum(1 for row in finished if row["answer"]), len(finished)


def question_readings(entry, keys, ks, run, model, subsets):
    """Per-question integers and fractions of section 2.4 (and 2.5 with model = the arm's objective)."""
    correct = set(gold_keys(entry["golden"]))
    n, c, m = len(keys), n_correct(keys, correct), top_wrong(keys, correct)
    row = {"item": entry["item"], "dataset": entry["dataset"], "n": n, "c": c, "m": m,
           "flippable": 10 * c >= n and c < m, "kappa": kappa(n, c, m),
           "bottom": sum(1 for key in keys if key is None), "pass": {}, "maj": {}}
    for k in ks:
        row["pass"][k] = pass_at_k(n, c, k)
        if k == 1:
            row["maj"][k] = Fraction(c, n)
        elif k == n:
            row["maj"][k] = credit(keys, correct)
        else:
            row["maj"][k] = maj_monte_carlo(keys, correct, k, mc_seed(run, model, entry["item"], k), subsets)
    return row


def describe(rows, records, ks):
    """Readings of a list of question rows (one dataset or all)."""
    count = len(rows)
    kappas = [row["kappa"] for row in rows if row["kappa"] is not None]
    samples = sum(row["n"] for row in rows)
    result = {"questions": count, "flippable": sum(1 for row in rows if row["flippable"]),
              "flippable_share": number(Fraction(sum(1 for row in rows if row["flippable"]), count)) if count else None,
              "kappa_median": number(median(kappas)) if kappas else None, "kappa_defined": len(kappas),
              "bottom_share": number(Fraction(sum(row["bottom"] for row in rows), samples)) if samples else None,
              "mean_searches": round(sum(row["n_search"] for row in records) / len(records), 4) if records else None}
    for k in ks:
        result[f"pass@{k}"] = number(sum((row["pass"][k] for row in rows), Fraction(0)) / count) if count else None
        result[f"maj@{k}"] = number(sum((row["maj"][k] for row in rows), Fraction(0)) / count) if count else None
    return result


def by_dataset(rows, records, ks):
    out = {}
    for name, _eval_split, _train_split in DATASETS:
        out[name] = describe([row for row in rows if row["dataset"] == name],
                             [row for row in records if row["dataset"] == name], ks)
    out["all"] = describe(rows, records, ks)
    return out


def bootstrap_low(indicators, replicates, seed=BOOTSTRAP_SEED):
    """The resampled count at sorted position 250 (scaled for other replicate numbers) of 0/1 indicators."""
    generator = random.Random(seed)
    values = list(indicators)
    n = len(values)
    counts = sorted(sum(values[generator.randrange(n)] for _ in range(n)) for _ in range(replicates))
    return counts[LOW_INDEX * replicates // 10000]


def analyse_g0(sets, records_a, records_b, run, sizes=Sizes()):
    """(summary, verdict, reason) of G0. records_a: the G0a records over E0; records_b: the G0b records over T0."""
    e0, t0 = sets["e0"], sets["t0"]
    table = group_records(e0, records_a, sizes.samples)
    rows = [question_readings(entry, table[entry["item"]]["keys"], sizes.ks, run, MODEL, sizes.mc_subsets)
            for entry in e0]
    readings = by_dataset(rows, records_a, sizes.ks)
    total = len(rows)
    n_flip = sum(1 for row in rows if row["flippable"])
    low = bootstrap_low([1 if row["flippable"] else 0 for row in rows], sizes.replicates)
    pass_k = sum((row["pass"][sizes.gate_k] for row in rows), Fraction(0)) / total
    maj_k = sum((row["maj"][sizes.gate_k] for row in rows), Fraction(0)) / total
    gap = pass_k - maj_k
    train = group_records(t0, records_b, sizes.train_samples)
    n_nz = n_mixed = 0
    sums_list = []
    for entry in t0:
        keys = train[entry["item"]]["keys"]
        nonzero, mixed, sums = signal(keys, set(gold_keys(entry["golden"])))
        n_nz += nonzero
        n_mixed += mixed
        sums_list.append(sums)
    weighted, unweighted = high_share(sums_list)
    answered_a, finished_a = parse_rate(records_a)
    answered_b, finished_b = parse_rate(records_b)
    answered, finished = answered_a + answered_b, finished_a + finished_b
    gates = g0_gates(n_flip, low, total, pass_k, maj_k, n_nz, len(t0))
    gates["ii_selection_gap"]["k"] = sizes.gate_k
    summary = {"readings_e0": readings,
               "train_distribution": {"groups": len(t0), "signal_nonzero": n_nz, "grpo_mixed": n_mixed,
                                      "grpo_mixed_share": number(Fraction(n_mixed, len(t0))),
                                      "high_k_share_weighted": number(weighted) if weighted is not None else None,
                                      "high_k_share_unweighted": number(unweighted) if unweighted is not None
                                      else None,
                                      "mean_searches": round(sum(row["n_search"] for row in records_b) /
                                                             len(records_b), 4) if records_b else None},
               "parse": {"answered": answered, "finished": finished, "g0a": [answered_a, finished_a],
                         "g0b": [answered_b, finished_b], "holds": parse_holds(answered, finished)},
               "gates": gates}
    verdict, reason = g0_verdict(summary["parse"]["holds"], gates)
    return summary, verdict, reason


def parse_holds(answered, finished):
    """The 98% feasibility condition: 100 * answered >= 98 * finished (and something finished)."""
    return finished > 0 and 100 * answered >= 98 * finished


def g0_gates(n_flip, low, total, pass_k, maj_k, n_nz, groups):
    """Section 2.4, integer and fraction forms: 50 n_F >= 3N and 25 * (bootstrap count at 250) >= N; Pass@16 -
    Maj@16 >= 8/100; 10 n_nz >= the number of groups."""
    gap = pass_k - maj_k
    return {"i_flippable": {"n_F": n_flip, "N": total, "bootstrap_low_count": low,
                            "share": number(Fraction(n_flip, total)),
                            "holds": 50 * n_flip >= 3 * total and 25 * low >= total},
            "ii_selection_gap": {"pass": number(pass_k), "maj": number(maj_k), "gap": number(gap),
                                 "holds": gap >= Fraction(8, 100)},
            "iii_signal_density": {"n_nz": n_nz, "groups": groups, "share": number(Fraction(n_nz, groups)),
                                   "holds": 10 * n_nz >= groups}}


def g0_verdict(parse_ok, gates):
    """Rows 2 to 4 of the G0 table (row 1, inputs, is raised before any reading)."""
    if not parse_ok:
        return "UNTESTABLE_G0", "fewer than 98% of the finished trajectories carry a non-empty <answer>"
    if all(gate["holds"] for gate in gates.values()):
        return "PASS_G0", "flippable >= 6% (bootstrap low >= 4%), SG >= 8 points, signal density >= 10%"
    return "FAIL_G0", "gates not met: " + ", ".join(name for name, gate in gates.items() if not gate["holds"])


def analyse_g1(v1, records, run, sizes=Sizes()):
    """(summary, verdict, reason) of the G1 readings; records maps arm ("a", "b") to its evaluation records. The
    feasibility and validity conditions of the training are checked before this is called."""
    k, n = sizes.maj_k, sizes.eval_samples
    per_arm, summary = {}, {"arms": {}}
    for arm, objective in ARMS:
        table = group_records(v1, records[arm], n, greedy=True)
        rows = []
        for entry in v1:
            row = question_readings(entry, table[entry["item"]]["keys"], (1, k, n), run, objective, sizes.mc_subsets)
            row["greedy_em"] = table[entry["item"]]["greedy"]["em"]
            rows.append(row)
        answered, finished = parse_rate(records[arm])
        per_arm[arm] = {row["item"]: row for row in rows}
        summary["arms"][arm] = {"objective": objective, "readings": by_dataset(rows, records[arm], (1, k, n)),
                                "greedy_em": sum(row["greedy_em"] for row in rows),
                                "parse": {"answered": answered, "finished": finished,
                                          "holds": parse_holds(answered, finished)}}
    total = len(v1)
    diffs = [per_arm["b"][entry["item"]]["maj"][k] - per_arm["a"][entry["item"]]["maj"][k] for entry in v1]
    delta = sum(diffs, Fraction(0))
    low = paired_low(diffs, sizes.replicates)
    gates = g1_gates(delta, low, summary["arms"]["a"]["greedy_em"], summary["arms"]["b"]["greedy_em"], total)
    gates["i_maj"]["k"] = k
    summary["gates"] = gates
    verdict, reason = g1_verdict(all(summary["arms"][arm]["parse"]["holds"] for arm, _ in ARMS), gates, delta, total)
    return summary, verdict, reason


def g1_gates(delta, low, e_a, e_b, total):
    """Section 2.5, exact forms: sum_q d_q >= 0.015 N and the bootstrap mean at 250 > 0; 100 (e_B - e_A) >= -N."""
    return {"i_maj": {"sum_d": number(delta), "gain": number(delta / total), "N": total,
                      "bootstrap_low_mean": number(low), "holds": delta >= Fraction(15, 1000) * total and low > 0},
            "ii_greedy": {"e_a": e_a, "e_b": e_b, "N": total, "holds": 100 * (e_b - e_a) >= -total}}


def g1_verdict(parse_ok, gates, delta, total):
    """Rows 2 (parse part) to 5 of the G1 table. WEAK_G1 needs G1-ii and 0.5 <= gain < 1.5 points; a gain of 1.5
    points or more whose bootstrap low is not positive is FAIL_G1, as the frozen table reads ("otherwise")."""
    if not parse_ok:
        return "INVALID_G1", "fewer than 98% of the finished evaluation trajectories carry an <answer>"
    if gates["i_maj"]["holds"] and gates["ii_greedy"]["holds"]:
        return "PASS_G1", "Maj@5 +1.5 points with a positive paired bootstrap low, greedy EM not 1 point worse"
    if gates["ii_greedy"]["holds"] and Fraction(5, 1000) * total <= delta < Fraction(15, 1000) * total:
        return "WEAK_G1", "Maj@5 gain between 0.5 and 1.5 points, greedy EM not 1 point worse"
    return "FAIL_G1", "Maj@5 gain or greedy EM outside the gates"


def paired_low(diffs, replicates, seed=BOOTSTRAP_SEED):
    """Sorted position 250 (scaled) of the resampled mean of the paired differences, exact (a Fraction). The
    differences share the denominator lcm(1..k) * subsets, so the resampling runs on integers."""
    if not diffs:
        return Fraction(0)
    scale = 1
    for value in diffs:
        scale = scale * value.denominator // math.gcd(scale, value.denominator)
    integers = [int(value * scale) for value in diffs]
    generator = random.Random(seed)
    n = len(integers)
    sums = sorted(sum(integers[generator.randrange(n)] for _ in range(n)) for _ in range(replicates))
    return Fraction(sums[LOW_INDEX * replicates // 10000], n * scale)


def g1_examples(v1, records, limit=12):
    """A few questions where the two arms' Maj@5 differ most visibly (answers clipped, ASCII), for the bundle."""
    from work3.mv_core import ascii_clip

    by_item = {}
    for arm, _ in ARMS:
        for row in records[arm]:
            if row["rollout"] == -1:
                by_item.setdefault(row["item"], {})[arm] = row
    entries = {entry["item"]: entry for entry in v1}
    chosen = sorted((item for item, arms in by_item.items() if len(arms) == 2 and arms["a"]["em"] != arms["b"]["em"]),
                    key=lambda item: jia_key("example", item))[:limit]
    return [{"item": item, "dataset": entries[item]["dataset"], "question": ascii_clip(entries[item]["question"], 120),
             "gold": ascii_clip(entries[item]["golden"][0], 120),
             "greedy_a": ascii_clip(by_item[item]["a"]["answer"], 120),
             "greedy_b": ascii_clip(by_item[item]["b"]["answer"], 120)} for item in chosen]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("worker")
    one.add_argument("--plan", required=True)
    one.add_argument("--rank", type=int, required=True)
    args = parser.parse_args(argv)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
