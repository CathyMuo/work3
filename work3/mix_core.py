"""mixread_v2: the pure-standard-library core (protocol sections 2.1-2.3, 2.5-2.18).

Keys and seeds, the question sets, the pair mining and the packs, the data order and the updates of every arm, the
pair terms (written once for any number type: Python floats in the tests, torch tensors on the GPU), the statistics,
the bootstrap lower bounds, the stop lines, the gates, the decision table, the full-load readings F1-F3 and the job
queue. Nothing here touches a GPU, a file or the network; the text rules are in mix_text.

Frozen protocol: research/protocols/mixread_v2.md (mixread_v1 with the full-load readings F2 and F3 reported
only; the keys keep the prefix mixread_v1, so sets, pairs, seeds and orders are those of v1).
"""

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

from work3 import mix_text
from work3.rspo_text import classify_answers, item_key

PROTOCOL = "mixread_v2"
# Implementation revision under the same frozen protocol. r1: scoring and decoding compute in float32 (the frozen
# bfloat16 base weights upcast exactly), so that batched and one-by-one evaluation agree within V5 (2.11).
REVISION = "r1"
PILOT_SEED = 1216
MAIN_SEEDS = (17, 29, 43)
BOOT_SEED = 121600
BOOT_REPS = 10000
LOW_INDEX = 250
RUN_NAMES = ("mixread-run1", "mixread-run2", "mixread-run3")
TRAIN_DATASETS = ("nq", "hotpotqa")
DATA_FILES = (("nq", "train"), ("nq", "test"), ("hotpotqa", "train"), ("hotpotqa", "dev"), ("2wikimultihopqa", "dev"),
              ("triviaqa", "test"))
WIKI2_SHA256 = "b4d74d73d1cb3c0632c665a85e1e5060e3411968b807721618cfd2464fc905e3"
D1_SHA256 = "c09c9cb41dfabfc62a62a24bade852fb53ba4d67409fc0b2a73aac79d2f07049"
P_SHA256 = "1f31c9d489de3fee2d2e310506ccd6a6ed04aa0f9ab1e8f50c29e5a31d54aefa"
# reach_diag_v1's frozen sizes (reach_diag.Sizes; checked by the tests): D1, P and the sets built before them
REACH_SIZES = SimpleNamespace(d1_per_set=1000, d3_per_set=2000, d2_per_set=10000, p_per_set=2000)
MT_FILES = (("hotpotqa", "dev"), ("2wikimultihopqa", "dev"), ("triviaqa", "test"))
MT_CAP = 3000
EVAL_FILES = {"th": ("hotpotqa", "dev"), "tw": ("2wikimultihopqa", "dev"), "tt": ("triviaqa", "test"),
              "nqr": ("nq", "test")}
MAIN_SETS = ("th", "tw", "tt")
EVAL_SETS = MAIN_SETS + ("nqr",)
ARMS = ("NAT", "NATX", "RAFT", "MIX", "BUN", "FIX", "ISO", "SHUF", "AVG")
EXT = ("NAT", "NATX", "RAFT")
NATURAL_ARMS = EXT
TERM_ARMS = ("BUN", "FIX", "ISO", "SHUF", "AVG")
CONSTRUCT_ARMS = ("MIX",) + TERM_ARMS
TERM_WEIGHT = 0.5
MARGIN = 0.1
FIX_TARGET = 0.5
TARGET_HIGH = 2.0
PACK_KINDS = ("mix", "solo1", "solo2")
RESEARCH = ("MIX_PILOT_STOP", "MIX_MAIN", "MIX_MINOR", "MIX_NARROW", "MIX_STOP")
FINAL = RESEARCH + ("MIX_UNTESTABLE",)
TECHNICAL = ("INFEASIBLE", "INVALID", "FULL_LOAD_FAIL")
LORA_RANK, LORA_ALPHA = 32, 64
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PEAK_LR = 1e-4
CLIP_NORM = 1.0
MAX_NEW_TOKENS = 64
KILO = 1024
TRAIN_CAPS = tuple(value * KILO for value in (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96))
EVAL_CAPS = (128 * KILO, 256 * KILO, 512 * KILO, 768 * KILO, KILO * KILO, 3 * KILO * KILO // 2, 2 * KILO * KILO)
REFINE_STEP = 2 * KILO
SLOTS = (1, 2, 3, 4)
MEMORY_SHARE = Fraction(92, 100)
K_TOLERANCE = Fraction(98, 100)  # F1, training k: a smaller k within 98% of the best throughput is taken


@dataclass(frozen=True)
class Sizes:
    """The frozen sizes; only the tests and the self-test use smaller ones (the readings scale with them)."""

    devn: int = 2000
    u: int = 6000
    ptrain: int = 3000
    pdiag: int = 500
    pfall: int = 500
    pilot_pairs: int = 1000
    pilot_u: int = 2000
    th: int = 1500
    th_min: int = 1200
    tw: int = 3000
    tt: int = 3000
    neighbors: int = 32
    top: int = 12
    pack: int = 6
    fill_tries: int = 64
    pairs_per_update: int = 8
    u_per_update: int = 16
    main_epochs: int = 2
    reps: int = BOOT_REPS
    v5: int = 200
    v5_agree: int = 198
    v5_tolerance: float = 0.02
    v6_window: int = 50
    v6_check: int = 20
    audit: int = 100
    examples: int = 4
    gpus: int = 4
    check_hashes: bool = True

    @property
    def pool_min(self):
        return self.devn + self.u

    @property
    def pairs_min(self):
        return self.ptrain + self.pdiag + self.pfall


class SetMismatch(ValueError):
    code = "SET_MISMATCH"


# ----------------------------------------------------------------------------- keys and seeds (2.1)

def mix_key(*parts):
    return hashlib.sha256(("mixread_v1|" + "|".join(str(part) for part in parts)).encode("utf-8")).hexdigest()


def mix_seed(*parts):
    return int(mix_key(*parts)[:8], 16)


def set_sha256(label, entries):
    return mix_key("set", label, *[entry["item"] + "=" + entry["qkey"] for entry in entries])


def keys_sha256(label, keys):
    return mix_key("keys", label, *sorted(keys))


# ----------------------------------------------------------------------------- the sets (2.3)

def entry_of(dataset, row, golden=True):
    out = {"item": item_key(dataset, row["qkey"]), "dataset": dataset, "qkey": row["qkey"],
           "question": row["question"]}
    if golden:
        out["golden"] = list(row["golden"])
    return out


def ordered(tag, dataset, rows, exclude):
    """The rows (de-duplicated, first occurrence) without the excluded question keys, by mix_key(tag, dataset, qkey)."""
    seen, pool = set(), []
    for row in rows:
        if row["qkey"] in exclude or row["qkey"] in seen:
            continue
        seen.add(row["qkey"])
        pool.append(row)
    pool.sort(key=lambda row: mix_key(tag, dataset, row["qkey"]))
    return pool


def old_record(found):
    """{name: {"sha256", "frozen", "same"}} for the hashes that have a frozen value."""
    return {name: {"sha256": mine, "frozen": frozen, "same": mine == frozen} for name, (mine, frozen) in found.items()}


def build_sets(rows, qkeys, old, sizes):
    """2.3. rows: {"<dataset>/<split>": de-duplicated valid rows}; qkeys: {label: question keys of every valid row};
    old: {"x_train": T0 | T0' | T0'' | S1, "e0": E0 | E0', "d1", "p", "mt": question keys}. Returns (sets, counts,
    premises) where premises holds P1 and P3 with their numbers; when P1 fails for a dataset its DEVN, U and
    PAIRPOOL are not built (the run stops with MIX_UNTESTABLE)."""
    q_train = set(qkeys["nq/train"]) | set(qkeys["hotpotqa/train"])
    q_eval = set()
    for dataset, split in EVAL_FILES.values():
        q_eval |= set(qkeys[f"{dataset}/{split}"])
    x_old = set(old["x_train"]) | set(old["d1"])
    sets, counts, premises = {}, {}, {"P1": {}, "P3": {}}
    for dataset in TRAIN_DATASETS:
        pool_devn = ordered("devn", dataset, rows[f"{dataset}/train"], x_old | q_eval)
        size = len(pool_devn)
        premises["P1"][dataset] = {"pool": size, "min": sizes.pool_min, "pass": size >= sizes.pool_min}
        counts[f"pool/{dataset}"] = size
        if size < sizes.pool_min:
            continue
        devn = pool_devn[:sizes.devn]
        taken = {row["qkey"] for row in devn}
        pool_u = ordered("u", dataset, [row for row in pool_devn if row["qkey"] not in taken], set())
        u = pool_u[:sizes.u]
        taken |= {row["qkey"] for row in u}
        rest = [row for row in pool_devn if row["qkey"] not in taken]
        rest.sort(key=lambda row: row["qkey"])
        sets[f"devn/{dataset}"] = [entry_of(dataset, row) for row in devn]
        sets[f"u/{dataset}"] = [entry_of(dataset, row) for row in u]
        sets[f"pairpool/{dataset}"] = [entry_of(dataset, row) for row in rest]
    excludes = {"th": set(old["e0"]) | set(old["mt"]) | set(old["p"]) | q_train,
                "tw": set(old["mt"]) | set(old["p"]) | q_train,
                "tt": set(old["mt"]) | q_train,
                "nqr": q_train}
    wanted = {"th": sizes.th, "tw": sizes.tw, "tt": sizes.tt, "nqr": None}
    minimum = {"th": sizes.th_min, "tw": sizes.tw, "tt": sizes.tt}
    for label, (dataset, split) in EVAL_FILES.items():
        pool = ordered("test", dataset, rows[f"{dataset}/{split}"], excludes[label])
        count = len(pool) if wanted[label] is None else min(wanted[label], len(pool))
        sets[label] = [entry_of(dataset, row) for row in pool[:count]]
        counts[f"available/{label}"] = len(pool)
        if label in minimum:
            premises["P3"][label] = {"available": len(pool), "min": minimum[label], "pass": len(pool) >= minimum[label]}
    for label, entries in sets.items():
        if len({entry["item"] for entry in entries}) != len(entries):
            raise SetMismatch(f"{label}: item key collision")
    sets_keys = {"q_train": q_train, "q_eval": q_eval, "x_old": x_old, "excludes": excludes}
    return sets, counts, premises, sets_keys


def intersections(sets, old, sets_keys):
    """The intersections of every evaluation set with the old sets and the training files (all expected 0)."""
    named = {"e0_e0p": old["e0"], "t0_t0p_t0pp_s1": old["x_train"], "d1": old["d1"], "p": old["p"], "mt": old["mt"],
             "q_train": sets_keys["q_train"]}
    out = {}
    for label in EVAL_SETS:
        keys = {entry["qkey"] for entry in sets.get(label, [])}
        out[label] = {name: len(keys & set(other)) for name, other in named.items()}
    return out


def premise_pass(premises, key):
    return all(value["pass"] for value in premises.get(key, {}).values())


# ----------------------------------------------------------------------------- pair mining (2.5-2.7)

def neighbors_exact(keys, vectors, count):
    """2.6, step 2, in pure Python: for every key, the `count` other keys of largest inner product (exact float sum),
    ties by key. The numpy version (mix_gpu.neighbors) must give the same lists (the self-test compares them)."""
    out = {}
    for i, key in enumerate(keys):
        scored = [(-math.fsum(a * b for a, b in zip(vectors[i], vectors[j])), other)
                  for j, other in enumerate(keys) if j != i]
        scored.sort()
        out[key] = [other for _, other in scored[:count]]
    return out


def mine(dataset, group, neighbors):
    """2.6, step 3. group: {qkey: question record with "golden", "type", "top3" (visible texts)}; neighbors:
    {qkey: [qkey]}. Returns ([(qkey_1, qkey_2)] with qkey_1 < qkey_2, counts)."""
    paired, pairs = set(), []
    reasons = Counter()
    for qkey in sorted(group, key=lambda key: mix_key("pairorder", dataset, key)):
        if qkey in paired:
            continue
        found = None
        for other in neighbors.get(qkey, []):
            if other in paired or other == qkey or other not in group:
                continue
            ok, failed = mix_text.compatible(group[qkey], group[other])
            if ok:
                found = other
                break
            reasons[f"incompatible_{failed}"] += 1
        if found is None:
            reasons["no_partner"] += 1
            continue
        paired |= {qkey, found}
        pairs.append(tuple(sorted((qkey, found))))
    return pairs, dict(reasons)


def pair_id_of(dataset, qkey_1, qkey_2):
    return mix_key("pair", dataset, qkey_1, qkey_2)[:16]


def slot_order(pair_id, size=6):
    return sorted(range(size), key=lambda k: mix_key("slot", pair_id, k))


def pick_fill(pair_id, kind, k, pack, banned, aliases, pool, text_of, tries=64):
    """2.7: the first candidate pool[mix_seed("fill", pair_id, kind, k, t) mod len(pool)], t = 0..63, outside both
    questions' first 12 passages (`banned`), with no gold alias of either question visible, not already in the pack;
    None after 64 tries."""
    if not pool:
        return None
    for t in range(tries):
        doc = pool[mix_seed("fill", pair_id, kind, k, t) % len(pool)]
        if doc in banned or doc in pack:
            continue
        if mix_text.any_visible(aliases, [text_of(doc)]):
            continue
        return doc
    return None


def build_packs(pair_id, one, two, pool, text_of, size=6, tries=64):
    """2.7: the mixed pack and both solo packs of a pair, or (None, reason). one, two: {"golden", "top3_ids",
    "top12_ids"} of the first and second question; text_of(doc) gives a passage's visible text."""
    a, b = list(one["top3_ids"]), list(two["top3_ids"])
    banned = set(one["top12_ids"]) | set(two["top12_ids"])
    aliases = list(one["golden"]) + list(two["golden"])
    m0 = a + [doc for doc in b if doc not in a]
    fills = {}
    for k in range(len(m0), size):
        doc = pick_fill(pair_id, "mix", k, m0, banned, aliases, pool, text_of, tries)
        if doc is None:
            return None, "fill_mix"
        m0.append(doc)
        fills[("mix", k)] = doc
    solos = {}
    for kind, others, own in (("solo1", b, a), ("solo2", a, b)):
        pack = list(m0)
        for k, doc in enumerate(m0):
            if doc in others and doc not in own:
                found = pick_fill(pair_id, kind, k, pack, banned, aliases, pool, text_of, tries)
                if found is None:
                    return None, f"fill_{kind}"
                pack[k] = found
                fills[(kind, k)] = found
        solos[kind] = pack
    order = slot_order(pair_id, size)
    packs = {"m0": m0, "order": order, "mix": [m0[k] for k in order], "solo1": [solos["solo1"][k] for k in order],
             "solo2": [solos["solo2"][k] for k in order],
             "fills": {f"{kind}:{k}": doc for (kind, k), doc in sorted(fills.items())}}
    return packs, None


def split_pairs(dataset, pairs, sizes):
    """2.6, step 6: the pairs by mix_key("split", dataset, pair_id): PTRAIN, PDIAG, PFALL (the rest is not used)."""
    ordered_pairs = sorted(pairs, key=lambda pair: mix_key("split", dataset, pair["pair_id"]))
    first, second = sizes.ptrain, sizes.ptrain + sizes.pdiag
    return {"ptrain": ordered_pairs[:first], "pdiag": ordered_pairs[first:second],
            "pfall": ordered_pairs[second:second + sizes.pfall]}


def check_pair(pair, one, two, text_of, size=6):
    """V3 for one pair from the stored packs and the stored question records: the conditions of 2.5 and 2.6, six
    different passages in the mixed pack, the solo packs differ from it only at the other question's own positions,
    no gold alias of either question in a fill. Returns the list of problems (empty: it holds)."""
    problems = []
    for name, record in (("q1", one), ("q2", two)):
        ok, reason = mix_text.pairable(record["golden"], record["target"], [text_of(doc) for doc in record["top3_ids"]])
        if not ok:
            problems.append(f"{name} not pairable ({reason})")
        if record["type"] != mix_text.answer_type(record["target"] or ""):
            problems.append(f"{name} answer type differs")
    left = {"golden": one["golden"], "type": one["type"], "top3": [text_of(doc) for doc in one["top3_ids"]]}
    right = {"golden": two["golden"], "type": two["type"], "top3": [text_of(doc) for doc in two["top3_ids"]]}
    ok, failed = mix_text.compatible(left, right)
    if not ok:
        problems.append(f"incompatible (condition {failed})")
    if not one["qkey"] < two["qkey"] or pair["pair_id"] != pair_id_of(pair["dataset"], one["qkey"], two["qkey"]):
        problems.append("pair order or pair id")
    mix, solo1, solo2 = pair["mix"], pair["solo1"], pair["solo2"]
    if len(mix) != size or len(set(mix)) != size or len(set(solo1)) != size or len(set(solo2)) != size:
        problems.append("a pack does not hold six different passages")
    a, b = set(one["top3_ids"]), set(two["top3_ids"])
    for kind, pack, foreign in (("solo1", solo1, b - a), ("solo2", solo2, a - b)):
        for position, (doc_mix, doc_solo) in enumerate(zip(mix, pack)):
            if doc_mix in foreign:
                if doc_solo == doc_mix:
                    problems.append(f"{kind} keeps the other question's passage at slot {position}")
            elif doc_solo != doc_mix:
                problems.append(f"{kind} differs from the mixed pack at slot {position}")
    if [pair["m0"][k] for k in slot_order(pair["pair_id"], size)] != mix:
        problems.append("slot order")
    expected_m0 = list(one["top3_ids"]) + [doc for doc in two["top3_ids"] if doc not in a]
    if pair["m0"][:len(expected_m0)] != expected_m0:
        problems.append("M0 does not start with A and B")
    banned = set(one["top12_ids"]) | set(two["top12_ids"])
    aliases = list(one["golden"]) + list(two["golden"])
    for key, doc in pair["fills"].items():
        if doc in banned:
            problems.append(f"fill {key} lies in a first-12 list")
        if mix_text.any_visible(aliases, [text_of(doc)]):
            problems.append(f"fill {key} shows a gold alias")
    return problems


def raft_pack(dataset, qkey, golden, top12_ids, text_of, size=6):
    """2.8, RAFT: for the questions with mix_seed("raft", dataset, qkey) mod 5 = 0, the first six of the first 12
    passages (by rank) in which no gold alias is visible; None (the natural pack) for the other questions, when fewer
    than six remain or when the question has no matchable alias."""
    if mix_seed("raft", dataset, qkey) % 5 != 0:
        return None
    if not classify_answers(golden)["matchable"]:
        return None
    kept = [doc for doc in top12_ids if not mix_text.any_visible(golden, [text_of(doc)])]
    return kept[:size] if len(kept) >= size else None


# ----------------------------------------------------------------------------- arms, data order, updates (2.8, 2.9)

def updates_per_epoch(stage, sizes):
    pairs, us = (sizes.pilot_pairs, sizes.pilot_u) if stage == "pilot" else (sizes.ptrain, sizes.u)
    if pairs % sizes.pairs_per_update or us % sizes.u_per_update or \
            pairs // sizes.pairs_per_update != us // sizes.u_per_update:
        raise ValueError(f"{stage}: {pairs} pairs and {us} U questions do not make equal updates")
    return pairs // sizes.pairs_per_update


def sequences_per_update(arm, sizes):
    n = 2 * (sizes.u_per_update + 2 * sizes.pairs_per_update)
    c = 2 * 4 * sizes.pairs_per_update
    x = 2 * 2 * sizes.pairs_per_update
    if arm in NATURAL_ARMS:
        return n
    return n + c if arm == "MIX" else n + c + x


def update_count(arm, stage, sizes):
    """750 / 125 updates; NATX: the ISO sequences in NAT updates, ceil(base * 160 / 64)."""
    base = updates_per_epoch(stage, sizes) * (sizes.main_epochs if stage == "main" else 1)
    if arm != "NATX":
        return base
    return -(-base * sequences_per_update("ISO", sizes) // sequences_per_update("NAT", sizes))


def warmup_updates(total):
    return -(-total * 5 // 100)


def lr_at(step, total, peak=PEAK_LR):
    """Update s = 1..total: linear warm-up over the first ceil(5% of total) updates, then a cosine down to 0 at the
    last update."""
    warm = warmup_updates(total)
    if step <= warm:
        return peak * step / warm
    return peak * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / (total - warm)))


def stage_data(pairs, us, stage, sizes):
    """The training data of a stage: PTRAIN (pilot: its first 1,000 pairs per set) in the split order, U (pilot: its
    first 2,000 questions per set) in the U order."""
    count_pairs, count_u = (sizes.pilot_pairs, sizes.pilot_u) if stage == "pilot" else (sizes.ptrain, sizes.u)
    return ({dataset: list(pairs[dataset][:count_pairs]) for dataset in TRAIN_DATASETS},
            {dataset: list(us[dataset][:count_u]) for dataset in TRAIN_DATASETS})


def epoch_order(seed, epoch, pairs, us):
    """2.9: per set, the pairs by mix_key("order", r, e, "pair", dataset, pair_id) and the U questions by
    mix_key("order", r, e, "u", dataset, qkey)."""
    out_pairs = {dataset: sorted(pairs[dataset], key=lambda pair: mix_key("order", seed, epoch, "pair", dataset,
                                                                       pair["pair_id"]))
                 for dataset in TRAIN_DATASETS}
    out_u = {dataset: sorted(us[dataset], key=lambda entry: mix_key("order", seed, epoch, "u", dataset,
                                                                    entry["qkey"]))
             for dataset in TRAIN_DATASETS}
    return out_pairs, out_u


def shuffled_targets(pairs, targets):
    """SHUF: the (t_1, t_2) of the next pair of the same set in the fixed (split) order, the last taking the
    first's. pairs: {dataset: pairs in split order}; targets: {item: t}."""
    out = {}
    for dataset in TRAIN_DATASETS:
        found = pairs[dataset]
        for index, pair in enumerate(found):
            nxt = found[(index + 1) % len(found)]
            out[pair["pair_id"]] = (targets[nxt["q1"]], targets[nxt["q2"]])
    return out


def natural_key(item, raft_items=frozenset(), arm=None):
    return f"raft|{item}" if arm == "RAFT" and item in raft_items else f"nat|{item}"


def target_key(item):
    return f"tgt|{item}"


def mix_key_of(pair_id, index):
    return f"mix|{pair_id}|{index}"


def solo_key_of(pair_id, index):
    return f"solo|{pair_id}|{index}"


def update_spec(arm, pairs, us, raft_items, targets, shuf, has_target):
    """One update: {"single": [(prompt key, target key)], "groups": [group], "n_ce", "n_groups"}; a group is
    {"S": [[s11, s12], [s21, s22]] (prompt key, target key), "t": (t1, t2) or None, "pair"}. pairs, us: this update's
    pairs and U questions per set; the CE sequences of a group are its diagonal."""
    single, groups = [], []
    for dataset in TRAIN_DATASETS:
        for entry in us[dataset]:
            if has_target(entry["item"]):
                single.append((natural_key(entry["item"], raft_items, arm), target_key(entry["item"])))
        for pair in pairs[dataset]:
            for item in (pair["q1"], pair["q2"]):
                single.append((natural_key(item, raft_items, arm), target_key(item)))
    if arm in CONSTRUCT_ARMS:
        for dataset in TRAIN_DATASETS:
            for pair in pairs[dataset]:
                pid, one, two = pair["pair_id"], pair["q1"], pair["q2"]
                single += [(solo_key_of(pid, 1), target_key(one)), (solo_key_of(pid, 2), target_key(two))]
                if arm == "MIX":
                    single += [(mix_key_of(pid, 1), target_key(one)), (mix_key_of(pid, 2), target_key(two))]
                    continue
                s = [[(mix_key_of(pid, 1), target_key(one)), (mix_key_of(pid, 1), target_key(two))],
                     [(mix_key_of(pid, 2), target_key(one)), (mix_key_of(pid, 2), target_key(two))]]
                if arm in ("ISO", "AVG"):
                    t = (targets[one], targets[two])
                elif arm == "SHUF":
                    t = shuf[pid]
                else:
                    t = None
                groups.append({"S": s, "t": t, "pair": pid})
    return {"single": single, "groups": groups, "n_ce": len(single) + 2 * len(groups), "n_groups": len(groups)}


def job_updates(arm, seed, stage, pairs, us, raft_items, targets, sizes, has_target=lambda item: True):
    """Every update of one job, in order (a generator). pairs, us: stage_data; targets: {item: t} (ISO, SHUF, AVG)."""
    per_epoch = updates_per_epoch(stage, sizes)
    shuf = shuffled_targets(pairs, targets) if arm == "SHUF" else None
    order = None
    for step in range(update_count(arm, stage, sizes)):
        epoch, u = divmod(step, per_epoch)
        if u == 0:
            order = epoch_order(seed, epoch, pairs, us)
        p = {dataset: order[0][dataset][sizes.pairs_per_update * u:sizes.pairs_per_update * (u + 1)]
             for dataset in TRAIN_DATASETS}
        q = {dataset: order[1][dataset][sizes.u_per_update * u:sizes.u_per_update * (u + 1)]
             for dataset in TRAIN_DATASETS}
        yield update_spec(arm, p, q, raft_items, targets, shuf, has_target)


def spec_tokens(spec, length):
    """(sequences, non-padded tokens) of one update; length(prompt key, target key) -> tokens."""
    seqs = list(spec["single"]) + [cell for group in spec["groups"] for row in group["S"] for cell in row]
    return len(seqs), sum(length(*seq) for seq in seqs)


def plan_passes(units, cap):
    """The forward passes of one update: units = [(sequence lengths, payload)] (a group's four sequences are one
    unit), by their longest sequence (ties keep the order), cut so that a pass holds at most `cap` padded tokens
    (longest sequence x sequences) and at least one unit. Only the throughput depends on the cut."""
    order = sorted(range(len(units)), key=lambda index: max(units[index][0]))
    passes, current, longest, rows = [], [], 0, 0
    for index in order:
        lengths = units[index][0]
        top = max(longest, max(lengths))
        if current and top * (rows + len(lengths)) > cap:
            passes.append(current)
            current, longest, rows = [], 0, 0
            top = max(lengths)
        current.append(units[index][1])
        longest, rows = top, rows + len(lengths)
    if current:
        passes.append(current)
    return passes


# ----------------------------------------------------------------------------- the losses (2.8)

class FloatOps:
    """The operations of pair_term for Python floats (the tests; the GPU passes torch's)."""

    @staticmethod
    def relu(x):
        return x if x > 0 else 0.0

    @staticmethod
    def maximum(a, b):
        return a if a >= b else b

    @staticmethod
    def logaddexp(a, b):
        top = max(a, b)
        return top + math.log(math.exp(a - top) + math.exp(b - top))


def margins(s):
    """m_1 = s(q1, t1) - s(q1, t2), m_2 = s(q2, t2) - s(q2, t1) on the mixed pack; s[i][j] = s(q_i, t_j)."""
    return s[0][0] - s[0][1], s[1][1] - s[1][0]


def pair_term(arm, s, t, ops):
    """The pair term of one pair (2.8, before the weight 0.5): s = the 2 x 2 score matrix on the mixed pack, t =
    (t_1, t_2) (ISO, SHUF, AVG)."""
    m1, m2 = margins(s)
    if arm == "BUN":
        rows = [ops.logaddexp(s[i][0], s[i][1]) - s[i][i] for i in (0, 1)]
        cols = [ops.logaddexp(s[0][j], s[1][j]) - s[j][j] for j in (0, 1)]
        return (rows[0] + rows[1] + cols[0] + cols[1]) / 4
    if arm == "FIX":
        return ops.relu(ops.maximum(FIX_TARGET - m1 - MARGIN, FIX_TARGET - m2 - MARGIN))
    if arm in ("ISO", "SHUF"):
        return ops.relu(ops.maximum(t[0] - m1 - MARGIN, t[1] - m2 - MARGIN))
    if arm == "AVG":
        return 0.5 * (ops.relu(t[0] - m1 - MARGIN) + ops.relu(t[1] - m2 - MARGIN))
    raise ValueError(f"no pair term for {arm}")


def total_loss(arm, ce_scores, groups, ops=FloatOps):
    """2.8 on numbers (the reference of the GPU loss): ce_scores = s of every CE sequence outside the groups;
    groups = [(S, t)]. The CE of a sequence is -s (the mean target-token log-probability); total = the mean CE over
    all CE sequences (a group's diagonal included) + 0.5 x the mean pair term."""
    values = [-value for value in ce_scores] + [-s[i][i] for s, _t in groups for i in (0, 1)]
    ce = sum(values) / len(values)
    if arm not in TERM_ARMS or not groups:
        return ce
    return ce + TERM_WEIGHT * sum(pair_term(arm, s, t, ops) for s, t in groups) / len(groups)


def isolation_target(m_solo):
    """t_i = clip(m_i(solo pack of question i), 0, 2)."""
    return min(TARGET_HIGH, max(0.0, m_solo))


# ----------------------------------------------------------------------------- statistics (2.10)

def em_percent(correct):
    return Fraction(100 * sum(correct), len(correct)) if correct else Fraction(0)


def mean(values):
    values = list(values)
    return sum(values, Fraction(0)) / len(values)


def em_table(bits, arms, seeds, sets):
    """bits: {(arm, seed): {set: [0/1 per question]}} -> {"cell": EM(arm, seed, set), "arm_set": EM(arm, set),
    "arm": EM(arm), "seed": EM(arm, seed)} (percentage points, exact)."""
    cell = {(arm, seed, name): em_percent(bits[(arm, seed)][name]) for arm in arms for seed in seeds for name in sets}
    arm_set = {(arm, name): mean(cell[(arm, seed, name)] for seed in seeds) for arm in arms for name in sets}
    arm_mean = {arm: mean(arm_set[(arm, name)] for name in sets) for arm in arms}
    seed_mean = {(arm, seed): mean(cell[(arm, seed, name)] for name in sets) for arm in arms for seed in seeds}
    return {"cell": cell, "arm_set": arm_set, "arm": arm_mean, "seed": seed_mean}


def best_external(arm_mean):
    """c*: the Ext arm of largest EM(arm), ties in the order NAT, NATX, RAFT."""
    best = EXT[0]
    for arm in EXT[1:]:
        if arm_mean[arm] > arm_mean[best]:
            best = arm
    return best


def stratified_low(groups, reps=BOOT_REPS):
    """sel_core.stratified_low with BOOT_SEED: within each stratum resample with replacement, the stratum means
    averaged with equal weight; the sorted resample at index 250 of 10,000 (scaled for other numbers)."""
    from work3 import sel_core

    return sel_core.stratified_low(groups, reps=reps, seed=BOOT_SEED)


def paired_groups(bits_a, bits_b, seeds, strata):
    """{stratum: [per unit, the mean over the seeds of a's value minus b's]} (multiples of 1/3)."""
    out = {}
    for name in strata:
        rows = []
        for index in range(len(bits_a[seeds[0]][name])):
            rows.append(Fraction(sum(bits_a[seed][name][index] - bits_b[seed][name][index] for seed in seeds),
                                 len(seeds)))
        out[name] = rows
    return out


def comparison(bits, a, b, seeds, strata, reps):
    """The paired difference and its bootstrap lower bound (percentage points) of arm a minus arm b."""
    groups = paired_groups({seed: bits[(a, seed)] for seed in seeds}, {seed: bits[(b, seed)] for seed in seeds},
                           seeds, strata)
    diff = mean(mean(values) for values in groups.values()) * 100
    return {"a": a, "b": b, "diff": diff, "low": stratified_low(groups, reps) * 100}


def comparisons_needed():
    """Every bootstrap the reading needs: (kind, a, b) with kind natural (TH, TW, TT) or pairs (PFALL, two sets)."""
    out = []
    for kind in ("natural", "pairs"):
        for b in EXT + ("MIX", "BUN", "FIX", "SHUF", "AVG"):
            out.append((kind, "ISO", b))
        for b in EXT:
            out.append((kind, "MIX", b))
    return out


def bc_table(pair_bits, arms, seeds, datasets=TRAIN_DATASETS):
    """BC(arm) = 100 x the share of pairs with both questions right on the mixed pack, mean over the seeds, the two
    sets with equal weight. pair_bits: {(arm, seed): {dataset: [0/1 per pair]}}."""
    return {arm: mean(mean(em_percent(pair_bits[(arm, seed)][dataset]) for seed in seeds) for dataset in datasets)
            for arm in arms}


# ----------------------------------------------------------------------------- the stop lines (2.14)

def stop_lines(k_nat, n_devn, cross_nat, cross_iso, mix_answers, right_iso, right_nat):
    """S1-S3 as integer inequalities (with the frozen sizes: K < 120, C(NAT) - C(ISO) < 40, n(ISO) - n(NAT) < -40);
    each line holds (True) when its stop condition is met."""
    s1 = 100 * k_nat < 3 * n_devn
    s2 = 100 * (cross_nat - cross_iso) < 2 * mix_answers
    s3 = 100 * (right_iso - right_nat) < -n_devn
    return {"S1": {"stop": s1, "K_NAT": k_nat, "N": n_devn, "rule": "100*K < 3*N"},
            "S2": {"stop": s2, "C_NAT": cross_nat, "C_ISO": cross_iso, "answers": mix_answers,
                   "rule": "100*(C(NAT) - C(ISO)) < 2*answers"},
            "S3": {"stop": s3, "n_ISO": right_iso, "n_NAT": right_nat, "N": n_devn,
                   "rule": "100*(n(ISO) - n(NAT)) < -N"}}


# ----------------------------------------------------------------------------- gates (2.15)

def gate(name, value, rule, passed):
    return {"gate": name, "value": value, "rule": rule, "pass": bool(passed)}


def main_gates(table, comps, threshold):
    """The five conditions of the main gate (threshold 1) or of the minor gate (threshold 1/2). comps: {(kind, a,
    b): comparison}."""
    arm_mean, arm_set, seed_mean = table["arm"], table["arm_set"], table["seed"]
    star = best_external(arm_mean)
    delta = arm_mean["ISO"] - arm_mean[star]
    seeds = sorted({seed for (_arm, seed) in seed_mean})
    out = [gate("1", delta, f"delta_ext >= {threshold}", delta >= threshold),
           gate("2", {b: comps[("natural", "ISO", b)]["low"] for b in EXT}, "low(ISO - c) > 0 for every c in Ext",
                all(comps[("natural", "ISO", b)]["low"] > 0 for b in EXT))]
    above = [name for name in MAIN_SETS if arm_set[("ISO", name)] - arm_set[(star, name)] > 0]
    out.append(gate("3", above, "EM(ISO, set) - EM(c*, set) > 0 on at least two of TH, TW, TT", len(above) >= 2))
    floor = {f"{name}/{b}": arm_set[("ISO", name)] - arm_set[(b, name)] for name in MAIN_SETS for b in EXT}
    out.append(gate("4", floor, "EM(ISO, set) - EM(c, set) >= -1 for every set and c in Ext",
                    all(value >= -1 for value in floor.values())))
    wins = [seed for seed in seeds if seed_mean[("ISO", seed)] > seed_mean[(star, seed)]]
    out.append(gate("5", wins, "ISO above c* on the three-set mean in at least two seeds", len(wins) >= 2))
    return {"c_star": star, "delta_ext": delta, "conditions": out, "pass": all(item["pass"] for item in out)}


def narrow_gates(table, bc, comps):
    arm_mean = table["arm"]
    star = best_external(arm_mean)
    delta = arm_mean["ISO"] - arm_mean[star]
    lift = bc["ISO"] - max(bc[arm] for arm in EXT)
    out = [gate("1", lift, "BC(ISO) - max(BC(NAT), BC(NATX), BC(RAFT)) >= 5", lift >= 5),
           gate("2", {b: comps[("pairs", "ISO", b)]["low"] for b in EXT}, "pair-level low(ISO - c) > 0 for every c",
                all(comps[("pairs", "ISO", b)]["low"] > 0 for b in EXT)),
           gate("3", {"delta_ext": delta, "lows": {b: comps[("natural", "ISO", b)]["low"] for b in EXT}},
                "delta_ext >= -0.5 and low(ISO - c) >= -1 for every c in Ext",
                delta >= Fraction(-1, 2) and all(comps[("natural", "ISO", b)]["low"] >= -1 for b in EXT))]
    return {"conditions": out, "pass": all(item["pass"] for item in out)}


def attribution(table, bc, comps):
    arm_mean = table["arm"]

    def test(others, natural_min, pair_min):
        natural = arm_mean["ISO"] - max(arm_mean[arm] for arm in others)
        pairs = bc["ISO"] - max(bc[arm] for arm in others)
        n_ok = natural >= natural_min and all(comps[("natural", "ISO", arm)]["low"] > 0 for arm in others)
        p_ok = pairs >= pair_min and all(comps[("pairs", "ISO", arm)]["low"] > 0 for arm in others)
        return {"natural_diff": natural, "natural_lows": {arm: comps[("natural", "ISO", arm)]["low"] for arm in others},
                "natural_pass": n_ok, "pair_diff": pairs,
                "pair_lows": {arm: comps[("pairs", "ISO", arm)]["low"] for arm in others}, "pair_pass": p_ok,
                "pass": n_ok or p_ok}

    star = best_external(arm_mean)
    return {"AT1": {"against": ["MIX", "BUN"], **test(("MIX", "BUN"), Fraction(2, 5), 3)},
            "AT2": {"against": ["FIX", "SHUF"], **test(("FIX", "SHUF"), Fraction(2, 5), 3)},
            "AT3": {"against": ["AVG"], "natural_diff": arm_mean["ISO"] - arm_mean["AVG"],
                    "natural_low": comps[("natural", "ISO", "AVG")]["low"], "pair_diff": bc["ISO"] - bc["AVG"],
                    "pair_low": comps[("pairs", "ISO", "AVG")]["low"], "report_only": True},
            "MIX_vs_c_star": {"c_star": star, "natural_diff": arm_mean["MIX"] - arm_mean[star],
                              "natural_low": comps[("natural", "MIX", star)]["low"],
                              "pair_diff": bc["MIX"] - bc[star], "pair_low": comps[("pairs", "MIX", star)]["low"]}}


def decide(states):
    """2.16, first row that holds: states = {"inputs_ok", "premises_ok", "valid", "pilot_stop", "full_load_ok",
    "main", "minor", "narrow"} (a missing key: not reached). Returns (verdict, row)."""
    if not states.get("inputs_ok", True):
        return "INFEASIBLE", 1
    if not states.get("premises_ok", True):
        return "MIX_UNTESTABLE", 2
    if not states.get("valid", True):
        return "INVALID", 3
    if states.get("pilot_stop"):
        return "MIX_PILOT_STOP", 4
    if not states.get("full_load_ok", True):
        return "FULL_LOAD_FAIL", 5
    if states.get("main"):
        return "MIX_MAIN", 6
    if states.get("minor"):
        return "MIX_MINOR", 7
    if states.get("narrow"):
        return "MIX_NARROW", 8
    return "MIX_STOP", 9


# ----------------------------------------------------------------------------- batch layouts (2.8, 2.10, V5)

def score_layout(rows, pad_id):
    """The batch of one scoring forward (2.8): rows = [(prompt ids + target ids, number of target tokens)]. Right
    padding to the longest row and no attention mask: attention is causal, so a real token never sees the pads that
    follow it, and every row keeps the positions 0 .. len - 1 it has alone. picks = the (row, column) of every target
    token, read from the output at column - 1. Returns (tokens, picks, counts)."""
    width = max(len(ids) for ids, _ in rows)
    tokens = [list(ids) + [pad_id] * (width - len(ids)) for ids, _ in rows]
    picks = [(row, column) for row, (ids, count) in enumerate(rows) for column in range(len(ids) - count, len(ids))]
    return tokens, picks, [count for _, count in rows]


def decode_layout(prompts, pad_id):
    """The prefill of one batched greedy decoding (2.10): left padding to the longest prompt, mask 1 on the real
    tokens only, positions counted over the real tokens (a pad has position 0 and is never attended), so the last
    column holds every row's last prompt token at the position it has alone. Returns (tokens, mask, positions)."""
    width = max(len(ids) for ids in prompts)
    tokens, mask, positions = [], [], []
    for ids in prompts:
        pad = width - len(ids)
        tokens.append([pad_id] * pad + list(ids))
        mask.append([0] * pad + [1] * len(ids))
        positions.append([0] * pad + list(range(len(ids))))
    return tokens, mask, positions


def greedy_collect(values, finished, stop_id, generated):
    """One step of batched greedy decoding (2.10): values = this step's argmax of every row, finished = rows that
    stopped before it; an unfinished row keeps its token unless it is the stop token. Returns the tokens kept."""
    kept = 0
    for row, value in enumerate(values):
        if not finished[row] and value != stop_id:
            generated[row].append(value)
            kept += 1
    return kept


# ----------------------------------------------------------------------------- full load (2.13)

def best_per_k(measured):
    """{k: its best four-card mean throughput over the candidates without overflow} (a k without one is left out)."""
    best = {}
    for k, rows in measured.items():
        values = [row["tps"] for row in rows.values() if not row["overflow"] and row["tps"] is not None]
        if values:
            best[k] = max(values)
    return best


def cap_at(measured, k):
    """F1, the cap at k: the largest candidate without overflow whose throughput is at least 95% of the best at k.
    Returns (cap, best) or (None, None)."""
    best = best_per_k(measured).get(k)
    if best is None:
        return None, None
    caps = [cap for cap, row in measured[k].items()
            if not row["overflow"] and row["tps"] is not None and Fraction(row["tps"]) >= Fraction(95, 100) *
            Fraction(best)]
    return max(caps), best


def choose_train(measured):
    """F1, training: measured = {k: {cap: {"tps": four-card mean tokens/s or None, "overflow": bool}}}. k: the
    smallest k whose best throughput (over its candidates without overflow) is at least 98% of the best over every k
    (a k without such a candidate does not take part); cap: cap_at that k. Returns (k, cap, best at k) or
    (None, None, None)."""
    best = best_per_k(measured)
    if not best:
        return None, None, None
    top = max(best.values())
    chosen = min(k for k, value in best.items() if Fraction(value) >= K_TOLERANCE * Fraction(top))
    cap, value = cap_at(measured, chosen)
    return chosen, cap, value


def phase_k(k_train, jobs, gpus=4):
    """The training processes per card of a phase with `jobs` training jobs: min(k_train, max(1, jobs // gpus)), so
    that no card starts with an empty slot (a training job cannot be split): the pilot (9 jobs) at most 2."""
    return min(k_train, max(1, jobs // gpus))


def refine_caps(results, step=REFINE_STEP):
    """F1, the fine pass: between the largest candidate without overflow and the smallest with overflow, every
    `step` tokens (none when either is missing)."""
    ok = [cap for cap, overflow in results.items() if not overflow]
    bad = [cap for cap, overflow in results.items() if overflow]
    if not ok or not bad:
        return []
    low, high = max(ok), min(bad)
    return [cap for cap in range(low + step, high, step) if cap not in results]


def choose_eval(measured):
    """F1, evaluation and scoring: the (k, cap) of the highest per-card throughput, ties: the smaller k (then the
    smaller cap). measured = {k: {cap: {"tps", "overflow"}}}."""
    found = [(-row["tps"], k, cap) for k, rows in measured.items() for cap, row in rows.items()
             if not row["overflow"] and row["tps"] is not None]
    if not found:
        return None, None, None
    tps, k, cap = sorted(found)[0]
    return k, cap, -tps


def lpt_queue(jobs):
    """Jobs by predicted tokens, largest first (ties by id): a free slot takes the head."""
    return sorted(jobs, key=lambda job: (-job["tokens"], job["id"]))


def slot_list(cards, k):
    """The slots, interleaved over the cards (the first slot of every card, then the second, ...)."""
    return [(card, slot) for slot in range(k) for card in cards]


def simulate_slots(jobs, cards, k, speed=lambda job: job["tokens"]):
    """The list schedule of `jobs` on the slots (report: predicted wall clock); returns ({job id: (card, slot,
    start, end)}, makespan)."""
    slots = {slot: 0.0 for slot in slot_list(cards, k)}
    placed = {}
    for job in lpt_queue(jobs):
        slot = min(slots, key=lambda key: (slots[key], key[1], key[0]))
        start = slots[slot]
        slots[slot] = start + speed(job)
        placed[job["id"]] = (slot[0], slot[1], start, slots[slot])
    return placed, max(slots.values()) if slots else 0.0


def _median(values):
    ordered_values = sorted(values)
    n = len(ordered_values)
    if not n:
        return None
    return ordered_values[n // 2] if n % 2 else (ordered_values[n // 2 - 1] + ordered_values[n // 2]) / 2


def _avg(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def window(samples, begin, end, skip=60.0, minimum=180.0, long=1800.0):
    """F2: the samples [(t, util, mem, total, power, limit)] of one card in one segment: from 60 s after its first
    busy sample (utilisation >= 10%), at least 180 s (else every sample of the segment); a window longer than 30
    minutes keeps its middle 80%."""
    inside = [row for row in samples if begin <= row[0] <= end]
    busy = [row[0] for row in inside if row[1] >= 10]
    if not busy:
        return inside, False
    start = busy[0] + skip
    kept = [row for row in inside if row[0] >= start]
    if not kept or kept[-1][0] - kept[0][0] < minimum:
        return inside, False
    span = kept[-1][0] - kept[0][0]
    if span > long:
        cut = span * 0.1
        kept = [row for row in kept if kept[0][0] + cut <= row[0] <= kept[-1][0] - cut]
    return kept, True


def steady(samples, tokens, begin, end, underslot=None):
    """The F2 readings of one card: samples as in window, tokens = [(t, non-padded tokens)] of the card's processes
    (summed), underslot = the time after which the card is under-slotted (its samples leave the window)."""
    cut_end = min(end, underslot) if underslot is not None else end
    kept, enough = window(samples, begin, cut_end)
    if not enough:  # 2.13: a window below 180 s (after the under-slot cut) takes every sample of the segment
        kept = [row for row in samples if begin <= row[0] <= end]
    if not kept:
        return None
    t0, t1 = kept[0][0], kept[-1][0]
    span = max(t1 - t0, 1e-9)
    done = sum(count for t, count in tokens if t0 <= t <= t1)
    limits = [row[5] for row in kept if row[5]]
    power = _avg(row[4] for row in kept)
    return {"t0": t0, "t1": t1, "samples": len(kept), "window": "steady" if enough else "segment",
            "util_mean": _avg(row[1] for row in kept),
            "mem_median_share": _median(row[2] / row[3] for row in kept if row[3]),
            "power_mean_w": power, "power_limit_w": max(limits) if limits else None,
            "power_share_of_limit": (power / max(limits)) if limits and power is not None else None,
            "tps": done / span}


def f2(cards, kind, reference):
    """F2 for one segment: cards = {card: steady readings}; kind = train or eval; reference = {"power": {card: W},
    "tps": {card: tokens/s}} (the capacity steady state and the capacity measurement). Returns (every line met, per
    card). v2: reported only, never a stop (2.13)."""
    readings = {card: value for card, value in cards.items() if value is not None}
    if not readings:
        return False, {}
    mean_tps = _avg(value["tps"] for value in readings.values())
    out, ok = {}, len(readings) == len(cards)
    for card, value in sorted(readings.items()):
        checks = {"util": value["util_mean"] >= 90}
        if kind == "train":
            checks["memory"] = value["mem_median_share"] is not None and value["mem_median_share"] >= 0.85
        ref_power = (reference.get("power") or {}).get(card)
        checks["power"] = ref_power is not None and value["power_mean_w"] is not None and \
            value["power_mean_w"] >= 0.9 * ref_power
        ref_tps = (reference.get("tps") or {}).get(card)
        checks["tps_vs_mean"] = value["tps"] >= 0.85 * mean_tps
        checks["tps_vs_capacity"] = ref_tps is not None and value["tps"] >= 0.9 * ref_tps
        out[card] = {**value, "checks": checks, "lines_met": all(checks.values())}
        ok = ok and out[card]["lines_met"]
    return ok, out


def f3(cards):
    """F3: cards = {card: [utilisation samples of the segment]}; the share below 10% is at most 15% over the four
    cards and at most 25% on every card. v2: reported only, never a stop (2.13)."""
    low = {card: sum(1 for value in values if value < 10) for card, values in cards.items()}
    total = {card: len(values) for card, values in cards.items()}
    all_low, all_total = sum(low.values()), sum(total.values())
    share = {card: (low[card] / total[card]) if total[card] else None for card in cards}
    ok = all_total > 0 and all_low <= 0.15 * all_total and all(total[card] and low[card] <= 0.25 * total[card]
                                                                for card in cards)
    return ok, {"low_share_all": (all_low / all_total) if all_total else None, "low_share": share,
                "samples": total}


# ----------------------------------------------------------------------------- validity helpers (2.11)

def v1_sets(sets, pairs_split, sets_keys, old_ok):
    """V1: the old hashes, DEVN, U and PAIRPOOL pairwise disjoint, PTRAIN, PDIAG and PFALL without a shared
    question, no training-side key in Q_eval, no evaluation key in its excluded set."""
    problems = [] if old_ok else ["an old set hash differs"]
    for dataset in TRAIN_DATASETS:
        groups = [{entry["qkey"] for entry in sets.get(f"{name}/{dataset}", [])} for name in ("devn", "u", "pairpool")]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            problems.append(f"{dataset}: DEVN, U and PAIRPOOL are not disjoint")
        seen = Counter()
        for name in ("ptrain", "pdiag", "pfall"):
            for pair in pairs_split.get(dataset, {}).get(name, []):
                seen.update([pair["q1"], pair["q2"]])
        if any(count > 1 for count in seen.values()):
            problems.append(f"{dataset}: a question lies in two pairs")
        for name in ("devn", "u", "pairpool"):
            if {entry["qkey"] for entry in sets.get(f"{name}/{dataset}", [])} & sets_keys["q_eval"]:
                problems.append(f"{dataset}: {name} holds an evaluation question")
    for label in EVAL_SETS:
        if {entry["qkey"] for entry in sets.get(label, [])} & sets_keys["excludes"][label]:
            problems.append(f"{label}: holds an excluded question")
    return {"pass": not problems, "problems": problems}


def v6_job(result, planned, check_differs):
    """V6 for one training job: every planned update done, every loss finite, the mean total loss of the last 50
    updates below that of the first 50, the LoRA model's log-probabilities on the V5 questions not all equal to the
    initial model's."""
    losses = result.get("losses") or []
    window_size = result.get("v6_window", 50)
    problems = []
    if result.get("updates") != planned or len(losses) != planned:
        problems.append(f"{result.get('updates')} updates of {planned}")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in losses):
        problems.append("a loss is not finite")
    elif len(losses) >= window_size and not \
            sum(losses[-window_size:]) / window_size < sum(losses[:window_size]) / window_size:
        problems.append("the last 50 updates do not have a lower mean loss than the first 50")
    if not check_differs:
        problems.append("the LoRA model's log-probabilities equal the initial model's")
    return problems


def plain(value):
    """JSON-friendly copy: Fractions as [numerator, denominator] plus a float, tuples as lists."""
    if isinstance(value, Fraction):
        return {"exact": [value.numerator, value.denominator], "value": float(value)}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def bits_hex(bits):
    """0/1 values as a hexadecimal string, four values per digit, the first value in the highest bit."""
    out, padded = [], list(bits) + [0] * (-len(bits) % 4)
    for start in range(0, len(padded), 4):
        a, b, c, d = padded[start:start + 4]
        out.append("0123456789abcdef"[a * 8 + b * 4 + c * 2 + d])
    return "".join(out)


def group_by(entries, key):
    out = defaultdict(list)
    for entry in entries:
        out[entry[key]].append(entry)
    return out
