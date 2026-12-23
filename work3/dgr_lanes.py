"""Equivalent high-throughput evaluation of the DGR first batch (protocol research/protocols/dgr_p1_v1_2.md,
section 2, an engineering parameter): the pure parts. Since v1.2 it serves the official greedy path only, and the
records to reproduce are those of that path's single process.

The official validation is one process that reads the test set in batches of 256 rows. As released, its agent loop
drops the request for greedy decoding, so the responses are sampled (temperature 1, top_p 0.95) from a random stream
per GPU that starts from a fixed seed and runs on from batch to batch; work3.dgr_fast delivers the request (v1.2).
Either way a process that goes through the whole test set in the official order computes every batch exactly as the
single process does, which cutting the test set into parts would not guarantee.

So one process stays one evaluation, the work its workers repeat for nothing is left out (work3.dgr_fast), and
several processes run side by side on the same four GPUs, each evaluating another checkpoint ("lanes"). What one
process computes does not depend on its neighbours: every process owns its random state, and its engine's cache has a
fixed size that holds its whole share of a batch at the longest sequence, so that nothing is ever queued or
preempted for lack of cache (blocks_needed).

A profile is tried on the first whole batches of the test set, where the official records of INIT give the answer to
compare with, and is used only after the evaluation of INIT on the whole test set under it gave the official record
for every question. Standard library only; Python 3.9 compatible.
"""

import ast
import math
import re

BLOCK = 256
PREFIX_BLOCKS = 6      # whole batches of the test set a candidate is tried on
RECORD_KEYS = ("source", "index", "em", "answer", "searches", "response_tokens")
PREEMPTED = "is preempted by"  # vLLM's warning when a sequence loses its cache blocks; its first occurrence is logged
READY_EVENT = "ready"
GREEDY_USED = "0|1"    # temperature|top_p of a greedy engine call, as work3.dgr_fast records them
KV_BLOCK_TOKENS = 16   # tokens per cache block (vLLM's default block size)
KV_WATERMARK = 0.01    # share of the blocks the block manager keeps free when it admits a prompt
KV_MARGIN = 1.02       # cache asked for, as a multiple of the worst case
LANE_MEMORY = 0.90     # upper limit for the cache as a share of the free memory; its size itself is fixed
MIN_GAIN = 1.05        # one more lane has to raise the throughput by this factor
BLOCKS_LINE = re.compile(r"# GPU blocks: (\d+)")
SAMPLING_LINE = re.compile(r"kwargs: (\{.*?'temperature'.*?\})")


class Failure(RuntimeError):
    """An evaluation under a profile that cannot be used; the caller falls back to the official single process."""


def blocks_needed(batch, gpus, max_tokens, block_tokens=KV_BLOCK_TOKENS):
    """Cache blocks with which nothing an engine schedules depends on the size of its cache: its share of one
    validation batch (the rows are split evenly over the GPUs) with every sequence at max_tokens, and one more block
    per sequence, which the engine wants free before it appends a token."""
    rows = -(-int(batch) // int(gpus))
    return rows * (-(-int(max_tokens) // block_tokens) + 1)


def blocks_enough(blocks, needed, watermark=KV_WATERMARK):
    """Whether a cache of `blocks` holds `needed` blocks beside the share the block manager keeps free."""
    return blocks is not None and blocks - int(watermark * blocks) >= needed


def blocks_for(needed, margin=KV_MARGIN, watermark=KV_WATERMARK):
    """The cache size to ask for: the worst case, the share kept free, and a small margin."""
    return int(math.ceil(needed * margin / (1.0 - watermark)))


def parse_blocks(lines):
    """The cache blocks the engine of a process reported in its log, or None (the smallest over the GPUs)."""
    found = [int(match.group(1)) for line in lines for match in BLOCKS_LINE.finditer(line)]
    return min(found) if found else None


def candidates(lanes, blocks, official_memory):
    """The profiles that may be tried: 1 to `lanes` processes whose engines keep weights and cache on the GPU, then
    one process that only leaves the unused log-probabilities out. lanes 0: none (official evaluation only)."""
    if lanes < 1:
        return []
    out = [{"lanes": count, "level": "resident", "blocks": int(blocks), "memory": LANE_MEMORY}
           for count in range(1, int(lanes) + 1)]
    return out + [{"lanes": 1, "level": "light", "blocks": None, "memory": float(official_memory)}]


def next_probe(profiles, probes):
    """The next profile to try given the results so far ([{"profile", "identical", "rate"}]), or None. More lanes are
    tried while the last step was usable and faster; "light" only when "resident" failed on its own."""
    done = [item["profile"] for item in probes]
    usable = [item for item in probes if item.get("identical")]
    for profile in profiles:
        if profile in done:
            continue
        if profile["level"] == "light":
            return None if usable else profile
        if profile["lanes"] == 1:
            return profile
        before = {item["profile"]["lanes"]: item for item in usable if item["profile"]["level"] == "resident"}
        last, earlier = before.get(profile["lanes"] - 1), before.get(profile["lanes"] - 2)
        if last and (earlier is None or last["rate"] >= MIN_GAIN * earlier["rate"]):
            return profile
    return None


def ranked(probes):
    """The usable profiles, fastest first; a profile with more lanes must be faster by MIN_GAIN to come first."""
    usable = sorted((item for item in probes if item.get("identical")), key=lambda item: item["profile"]["lanes"])
    best = []
    for item in usable:
        if not best or item["rate"] >= MIN_GAIN * best[0]["rate"]:
            best.insert(0, item)
        else:
            best.append(item)
    return [item["profile"] for item in best]


def records_equal(reference, candidate, keys=RECORD_KEYS, examples=5):
    """Section 2: the profile's records against the official ones, question by question. Both lists are in test-set
    order. "identical" needs every key of every row equal."""
    if len(reference) != len(candidate):
        return {"identical": False, "rows": len(reference), "candidate_rows": len(candidate), "different": None,
                "em_different": None, "examples": []}
    different, em_different, shown = 0, 0, []
    for position, (first, second) in enumerate(zip(reference, candidate)):
        unequal = [key for key in keys if first.get(key) != second.get(key)]
        if unequal:
            different += 1
            em_different += "em" in unequal
            if len(shown) < examples:
                shown.append({"pos": position, "keys": unequal})
    return {"identical": different == 0, "rows": len(reference), "candidate_rows": len(candidate),
            "different": different, "em_different": em_different, "examples": shown}


def has_event(lines, name=READY_EVENT):
    """Whether the lines of a run's events.jsonl hold the event (a half-written last line does not count)."""
    return any(f'"event": "{name}"' in line for line in lines if line.endswith("\n"))


def merge_workers(records):
    """The worker_<rank>.json files of one run in one record: seconds and calls of rank 0 (the ranks run in step),
    the highest memory peak and the smallest headroom over the GPUs, and the sampling parameters seen."""
    first = min(records, key=lambda record: record["rank"])
    out = {key: first.get(key) for key in ("level", "blocks", "calls", "seconds", "syncs", "syncs_skipped", "marks",
                                           "sampling", "do_sample_received", "greedy")}
    out["ranks"] = len(records)
    out["used"], out["token_ranks"] = {}, {}  # temperature|top_p of the engine calls, token ranks: over all GPUs
    for record in records:
        for name in ("used", "token_ranks"):
            for key, count in (record.get(name) or {}).items():
                out[name][key] = out[name].get(key, 0) + count
    for key, pick in (("peak_mib", max), ("headroom_mib", min)):
        phases = {phase for record in records for phase in record.get(key, {})}
        out[key] = {phase: pick(record[key][phase] for record in records if phase in record.get(key, {}))
                    for phase in sorted(phases)}
    return out


def greedy_problem(records, gpus, used=GREEDY_USED):
    """Section 2 (v1.2): why the worker records do not show a greedy evaluation, or None. Every GPU worker must have
    written its record with the greedy switch on, every call of its engine must have received temperature 0 and
    top_p 1, and no token it took may have had another rank than 1 (tokens without a reported rank are only
    counted)."""
    if len(records) != gpus:
        return f"{len(records)} worker records, {gpus} expected"
    for record in sorted(records, key=lambda record: record.get("rank", 0)):
        calls, taken = record.get("used") or {}, record.get("token_ranks") or {}
        if not record.get("greedy") or not calls.get(used) or set(calls) != {used} or taken.get("other"):
            return (f"worker {record.get('rank')}: greedy={record.get('greedy')}, engine calls {calls}, "
                    f"token ranks {taken}")
    return None


# ----------------------------------------------------------------------------- what the validation decodes with

def parse_sampling(lines):
    """The sampling parameters verl's rollout printed when it was built, or None."""
    for line in lines:
        match = SAMPLING_LINE.search(line)
        if match:
            try:
                return ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                return None
    return None


def repeat_agreement(records, pairs, keys=("answer", "searches", "response_tokens")):
    """The test set holds rows with word-for-word the same prompt. Greedy decoding would give both rows of a pair
    almost always the same response, sampling often does not. pairs: [first row, later row]."""
    same = sum(all(records[a].get(key) == records[b].get(key) for key in keys) for a, b in pairs)
    answer = sum(records[a].get("answer") == records[b].get("answer") for a, b in pairs)
    count = len(pairs)
    return {"pairs": count, "same_response_pct": round(100.0 * same / count, 2) if count else None,
            "same_answer_pct": round(100.0 * answer / count, 2) if count else None}
