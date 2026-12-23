"""Equivalent high-throughput evaluation of the DGR first batch (protocol research/protocols/dgr_p1_v1_1.md,
section 2, an engineering parameter): the pure parts.

The official validation runs one process that reads the test set in batches of 256 rows; inside a batch the rows
still active at each turn are split evenly over the four GPUs, so what one GPU computes together depends on the whole
batch of 256 and on the number of GPUs. A profile keeps both: the test set is cut into whole 256-row blocks, block b
goes to shard b % shards, and every shard is evaluated by its own process on the same four GPUs with the same batch
of 256. The processes share the GPUs, so each one is given its own share of the GPU memory. A profile is used only
after the evaluation of INIT under it gave the same record for every question as the official evaluation
(work3.dgr_run), and every later evaluation under it is discarded when a process fails or its engine preempted a
sequence for lack of cache.

What an engine schedules together must not depend on its share of the memory either. The engine admits a prompt
only while enough cache blocks are free and takes blocks back from a running sequence when none is left; neither can
happen when the cache holds the engine's whole share of one batch at the longest sequence (blocks_needed). Every
process of a profile with more than one process must report at least that many blocks before it starts validating;
the official single process is far above it. The fraction of the free GPU memory an engine takes for its cache is
therefore worked out per process from the memory that is free when the process starts (auto_fraction).

Standard library only; Python 3.9 compatible.
"""

import hashlib
import math
import re

BLOCK = 256
RECORD_KEYS = ("source", "index", "em", "answer", "searches", "response_tokens")
PREEMPTED = "is preempted by"  # vLLM's warning when a sequence loses its cache blocks; its first occurrence is logged
READY_EVENT = "ready"
# GPU memory (GiB) kept for each process beyond its weights and its cache: the activations of one engine step.
GATE_RESERVE_GIB = 2.0
KV_BLOCK_TOKENS = 16   # tokens per cache block (vLLM's default block size)
KV_WATERMARK = 0.01    # share of the blocks the block manager keeps free when it admits a prompt
KV_MARGIN = 1.10       # cache asked for, as a multiple of the worst case
KV_DTYPE_BYTES = 2     # the engine runs in bf16
# GiB assumed for what the first process holds on a GPU at the moment its engine sizes the cache (its fp32 weights,
# the engine's bf16 copy, the CUDA context: about 18 for a 3B checkpoint). The next processes use the value observed
# for the first one.
FOOTPRINT_GIB = 20.0
MAX_FRACTION = 0.90
BLOCKS_LINE = re.compile(r"# GPU blocks: (\d+)")
AUTO = "auto"


class Failure(RuntimeError):
    """An evaluation under a profile that cannot be used; the caller falls back to the official single process."""


def plan(rows, shards, block=BLOCK):
    """Row positions per shard, in evaluation order: whole blocks of `block` rows, block b in shard b % shards. The
    last block may be shorter; it is the last block of its shard, as it is the last batch of the official loader."""
    if rows < 1 or shards < 1 or block < 1:
        raise ValueError("rows, shards and block must be positive")
    blocks = (rows + block - 1) // block
    if shards > blocks:
        raise ValueError(f"{shards} shards for {blocks} blocks")
    out = [[] for _ in range(shards)]
    for number in range(blocks):
        out[number % shards].extend(range(number * block, min((number + 1) * block, rows)))
    return out


def positions_digest(positions):
    return hashlib.sha256(",".join(map(str, positions)).encode("ascii")).hexdigest()


def parse_memory(text, shards):
    """The GPU memory fractions of a profile with several processes: "auto" (worked out per process when it starts,
    see auto_fraction) or one value per shard such as "0.23,0.42", each in (0, 1)."""
    if str(text).strip().lower() == AUTO:
        return AUTO
    values = [float(part) for part in str(text).split(",") if part.strip()]
    if len(values) != shards or any(not 0.0 < value < 1.0 for value in values):
        raise ValueError(f"--eval-shard-memory needs 'auto' or {shards} fractions between 0 and 1, got {text!r}")
    return values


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
    """The cache size to ask for: the worst case, the share kept free, and a margin for the memory readings."""
    return int(math.ceil(needed * margin / (1.0 - watermark)))


def block_bytes(model_config, block_tokens=KV_BLOCK_TOKENS, dtype_bytes=KV_DTYPE_BYTES):
    """Bytes of one cache block of a model, from its config.json: keys and values of block_tokens tokens in every
    layer (the engine's own formula)."""
    heads = int(model_config["num_attention_heads"])
    kv_heads = int(model_config.get("num_key_value_heads") or heads)
    head_size = int(model_config["hidden_size"]) // heads
    return int(model_config["num_hidden_layers"]) * 2 * kv_heads * head_size * block_tokens * dtype_bytes


def parse_blocks(lines):
    """The cache blocks the engine of a process reported in its log, or None. Every rank prints the same number (the
    smallest over the GPUs); the smallest one found is returned."""
    found = [int(match.group(1)) for line in lines for match in BLOCKS_LINE.finditer(line)]
    return min(found) if found else None


def min_free_mib(gpus):
    """The free memory of the fullest GPU (MiB), or None when a reading is missing."""
    free = [None if gpu.get("memory_total_mib") is None or gpu.get("memory_used_mib") is None
            else int(gpu["memory_total_mib"] - gpu["memory_used_mib"]) for gpu in gpus]
    return min(free) if free and all(value is not None for value in free) else None


def auto_fraction(free_mib, footprint_mib, target_mib, ceiling=MAX_FRACTION):
    """The engine takes fraction x (GPU memory still free once the process holds its weights) for its cache. The
    fraction that gives target_mib when the process holds footprint_mib at that moment, rounded up to 4 places.
    Failure when the GPU has no room for it."""
    if free_mib is None:
        raise Failure("no reading of the free GPU memory")
    room = free_mib - footprint_mib
    if room <= 0 or target_mib / room > ceiling:
        raise Failure(f"no room for a cache of {target_mib:.0f} MiB: {free_mib} MiB free on the fullest GPU, "
                      f"{footprint_mib:.0f} MiB of it for the weights of the process")
    return math.ceil(target_mib / room * 10000) / 10000


def observed_footprint(free_mib, blocks, fraction, block_mib):
    """What a process held when its engine sized the cache, from the blocks it got: the engine saw
    blocks x block / fraction MiB free out of the free_mib measured before the process started."""
    return free_mib - blocks * block_mib / fraction


def candidates(shards, memory, single_memory, keep_weights=True):
    """The profiles to try, in order: `shards` processes when shards > 1, then one process with the weights kept on
    the GPU. shards == 0: none (official evaluation only)."""
    if shards < 1:
        return []
    out = []
    if shards > 1:
        out.append({"shards": int(shards), "memory": parse_memory(memory, shards), "keep_weights": bool(keep_weights)})
    if keep_weights:
        out.append({"shards": 1, "memory": [float(single_memory)], "keep_weights": True})
    return out


def merge_records(parts, positions):
    """Per-shard record lists (their "pos" counts rows of the shard file) -> one list in test-set order with "pos"
    the test row. Raises Failure when a shard's records are not exactly its rows."""
    merged = []
    for number, (records, rows) in enumerate(zip(parts, positions)):
        records = sorted(records, key=lambda record: record["pos"])
        if [record["pos"] for record in records] != list(range(len(rows))):
            raise Failure(f"shard {number}: {len(records)} records for {len(rows)} rows, or positions out of order")
        merged.extend(dict(record, pos=row) for record, row in zip(records, rows))
    merged.sort(key=lambda record: record["pos"])
    if [record["pos"] for record in merged] != list(range(len(merged))):
        raise Failure("the shards do not cover every test row exactly once")
    return merged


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


def gate_memory(gpus, start_free_mib, held_mib, reserve_gib=None):
    """Before the gate opens. While it generates a process holds at most what it held when its engine sized the cache
    (its fp32 weights and the engine's bf16 copy) plus its cache; the engine frees the cache after every call and
    takes it again at the next, and the bf16 copy may or may not still be counted against the process while it
    waits. So the room is judged by the predicted peak: start_free_mib, the free memory of the fullest GPU before the
    first process started, minus held_mib, one such sum per process, must leave the reserve of every process; and so
    must the memory free now. gpus: rows with memory_total_mib and memory_used_mib. Returns {"ok", "reserve_gib",
    "need_mib", "free_mib": [...], "predicted_free_mib"}; missing readings count as not ok."""
    reserve = GATE_RESERVE_GIB if reserve_gib is None else float(reserve_gib)
    need = int(reserve * 1024 * len(held_mib))
    free = [None if gpu.get("memory_total_mib") is None or gpu.get("memory_used_mib") is None
            else int(gpu["memory_total_mib"] - gpu["memory_used_mib"]) for gpu in gpus]
    known = start_free_mib is not None and bool(held_mib) and all(value is not None for value in held_mib)
    predicted = int(start_free_mib - sum(held_mib)) if known else None
    return {"ok": bool(free) and all(value is not None and value >= need for value in free)
            and predicted is not None and predicted >= need,
            "reserve_gib": reserve, "need_mib": need, "free_mib": free, "predicted_free_mib": predicted}


def used_mib(gpus):
    return [gpu.get("memory_used_mib") for gpu in gpus]
