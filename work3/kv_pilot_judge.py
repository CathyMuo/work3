"""共享页首试的独立计费复核与题簇配对裁决。"""
from collections import Counter
import math
from statistics import fmean

from work3 import pilot_common as common
from work3.kv_pilot_pages import COMPRESSED

OFFSETS = (0, 16, 32)
STRONG = ("window", "snap", "pyramid", "adaptive", "delete", "entropy", "laprox")
SWAP = ("mean", "diagonal", "joint")
ARMS = ("dense", *COMPRESSED)
CALLS = (("dense", 0),) + tuple((a, o) for o in OFFSETS for a in COMPRESSED)
COUNTS = {"smoke": 8, "plan": 32, "pilot": 256}
BYTES_PER_TOKEN = 2 * 28 * 4 * 128 * 2
TIMES = ("prefill_s", "observe_s", "select_s", "move_s", "ttft_s", "decode_s", "total_s")
PEAKS = ("peak_bytes", "selection_peak_bytes", "decode_peak_bytes", "baseline_bytes")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def check_sample(records):
    counts = Counter((r["split"], r["bucket"]) for r in records)
    require(counts == {(s, b): n // 2 for s, n in COUNTS.items() for b in ("short", "long")},
            "长短层或独立阶段数量不足")
    for key in ("cluster", "qid"):
        require(len({r[key] for r in records}) == len(records), "题簇或题键跨区重合")
    for r in records:
        length = len(r["ids"]) - 1
        require(2048 <= length <= 16384 and (length < 6144) == (r["bucket"] == "short"),
                "实际输入长度与层不符")
        require(r["answers"] and all(isinstance(a, str) and a.strip() for a in r["answers"]),
                "缺少参考答案")


def padded(length):
    return (length + 127) // 128 * 128


def schedule(records):
    """同层降序蛇形分片。各卡相同题的全部臂复用批边界。"""
    ranks = [[] for _ in range(4)]
    for bucket in ("long", "short"):
        group = sorted((r for r in records if r["bucket"] == bucket),
                       key=lambda r: (-len(r["ids"]), r["cluster"]))
        require(len(group) >= 4 and len(group) % 4 == 0, "每层须恰分四卡")
        for rank in range(4):
            batch = []
            for i in range(0, len(group), 4):
                r = group[i + (rank if i % 8 == 0 else 3 - rank)]
                length = len(r["ids"]) - 1
                if batch and (len(batch) == 16 or (len(batch) + 1) * width > 32768 or
                              width * 8 > length * 9):
                    ranks[rank].append(batch)
                    batch = []
                if not batch:
                    width = padded(length)
                batch.append(r)
            if batch:
                ranks[rank].append(batch)
    return ranks


def audit_call(batch, arm, offset, lengths, stats, validate):
    """从真实题和独立的 Qwen2 架构常量复算底层存储与交换数。"""
    n = len(batch)
    prefixes = [len(r["ids"]) - 1 for r in batch]
    width = padded(max(prefixes))
    cache = width if arm == "dense" else width // 4
    padding = sum((width - p) if arm == "dense" else (width - p) % 32 for p in prefixes)
    require(len(lengths) == n and all(type(v) is int and 1 <= v <= 128 for v in lengths),
            "生成计数错误")
    meta = n * (8 + cache + 128) + 128 * 8
    expected = dict(batch_size=n, valid_samples=n, generated_tokens=sum(lengths),
                    prompt_tokens=sum(prefixes) + n, padded_prefix_tokens=width * n,
                    prefix_width=width, cache_width=cache, padding_bytes=padding * BYTES_PER_TOKEN,
                    kv_bytes=cache * n * BYTES_PER_TOKEN, dense_kv_bytes=width * n * BYTES_PER_TOKEN,
                    metadata_bytes=meta, index_bytes=0, last_input_bytes=8 * n,
                    persistent_bytes=cache * n * BYTES_PER_TOKEN + meta,
                    final_kv_bytes=(cache + max(lengths)) * n * BYTES_PER_TOKEN,
                    decode_steps=max(lengths), decode_slots=n * max(lengths),
                    swaps=28 * 4 * n if arm in SWAP else 0, invalid=0)
    for key, value in expected.items():
        require(stats[key] == value, f"{arm}/{offset} 物理计数不符 {key}")
    for k in (*TIMES, *PEAKS, "temporary_index_bytes", "tokens_per_s"):
        require(math.isfinite(stats[k]) and stats[k] >= 0, f"实测值无效 {k}")
    require(stats["total_s"] > 0 and stats["decode_s"] > 0 and stats["prefill_s"] > 0 and
            stats["peak_bytes"] >= max(stats["decode_peak_bytes"], stats["selection_peak_bytes"],
                                       stats["baseline_bytes"] + stats["kv_bytes"]), "峰值或计时异常")
    if arm in SWAP:
        require(len(stats["pool_checks"]) == 28, "候选池指纹缺层")
    check = stats["validation"]
    if validate:
        require(check and check["passed"] is True and check["steps"] == 4 and
                check["kind"] == ("original" if arm == "dense" else "masked") and
                check["absolute_starts"] == prefixes and check["physical_start"] == cache and
                0 <= check["top1_gap"] <= .5 and
                0 <= check["max_abs"] <= 1 and 0 <= check["rmse"] <= .125 and
                check["seconds"] > 0 and check["peak_bytes"] > 0, "四步校验失败")
    else:
        require(check is None, "校验与计费混入同一执行")


def audit_costs(costs, stage, n):
    require(n == COUNTS[stage], "独立题簇数未达标")
    batches = {}
    for row in costs:
        key = (row["rank"], row["batch"])
        calls = batches.setdefault(key, {})
        call = row["arm"], row["offset"]
        require(call not in calls, "同批重复臂")
        calls[call] = row
    require({k[0] for k in batches} == set(range(4)), "卡分片不全")
    for calls in batches.values():
        require(set(calls) == set(CALLS), "臂或窗不全")
        require(len({c["persistent_bytes"] for c in calls.values() if c["arm"] != "dense"}) == 1,
                "压缩臂持久预算不齐")
        for o in OFFSETS:
            require(all(calls[a, o]["pool_checks"] == calls["joint", o]["pool_checks"] for a in SWAP),
                    "交换候选池不一致")
    by_arm = {}
    for arm in ARMS:
        rows = [r for r in costs if r["arm"] == arm]
        count = sum(r["valid_samples"] for r in rows)
        require(count == n * (1 if arm == "dense" else 3), "实际生成样本数不符")
        totals = {k: sum(r[k] for r in rows) for k in
                  (*TIMES, "generated_tokens", "decode_slots", "prompt_tokens", "padded_prefix_tokens",
                   "kv_bytes", "padding_bytes", "metadata_bytes", "persistent_bytes", "swaps")}
        prefill = sum(totals[k] for k in ("prefill_s", "observe_s", "select_s", "move_s"))
        logical = totals["prompt_tokens"] - count
        by_arm[arm] = dict(totals, samples=count, calls=len(rows),
                           tokens_per_gpu_second=totals["generated_tokens"] / totals["decode_s"],
                           prefix_per_gpu_second=logical / prefill,
                           kv_over_unpadded=totals["kv_bytes"] / (logical * BYTES_PER_TOKEN),
                           **{k: max(r[k] for r in rows) for k in PEAKS})
    return by_arm


def forecast(by_arm, records):
    """以每卡实测单位成本代入完整批次，保留额外强线和固定项的未测状态。"""
    rates = {}
    for arm, a in by_arm.items():
        prefill = sum(a[k] for k in ("prefill_s", "observe_s", "select_s", "move_s"))
        residual = max(0., a["total_s"] - prefill - a["decode_s"])
        rates[arm] = (prefill / a["padded_prefix_tokens"], a["decode_s"] / a["decode_slots"],
                      residual / a["calls"])
    stages = {}
    for stage in ("plan", "pilot"):
        shards = schedule([r for r in records if r["split"] == stage])
        times = []
        for shard in shards:
            seconds = 0.
            for batch in shard:
                width = padded(max(len(r["ids"]) - 1 for r in batch))
                for arm, _ in CALLS:
                    p, d, other = rates[arm]
                    seconds += len(batch) * (width * p + 128 * d) + other
            times.append(seconds)
        stages[stage] = max(times)
    formal = {a: 512 * (1 if a == "dense" else 3) * (16384 * p + 128 * d + other) / 3600
              for a, (p, d, other) in rates.items()}
    return dict(projection_only=True, stage_generation_wall_s=stages,
                formal_known_arms_h=formal, formal_remaining_h=120 - sum(formal.values()),
                unmeasured=["CORE", "ResKV", "formal_setup", "validation", "long_summary"])


def _value(row, arm, offset, metric=0):
    return row["scores"]["dense" if arm == "dense" else f"{arm}.{offset}"][metric]


def _averages(rows):
    return {arm: {"f1": fmean(_value(r, arm, o) for r in rows for o in OFFSETS),
                  "em": fmean(_value(r, arm, o, 1) for r in rows for o in OFFSETS)}
            for arm in ARMS}


def decide(rows, stage, costs, locked=None):
    n = len(rows)
    require(stage in ("plan", "pilot") and n == COUNTS[stage] and
            len({r["cluster"] for r in rows}) == n, "缺配对或阶段不符")
    require(locked in STRONG if stage == "pilot" else locked is None, "强线锁定无效")
    for row in rows:
        require(len(row["scores"]) == len(CALLS), "题级计数不完整")
        for a, o in CALLS:
            f1, em = (_value(row, a, o, i) for i in (0, 1))
            require(0 <= f1 <= 1 and em in (0, 1), "非法得分")
    overall = _averages(rows)
    strongest = max(STRONG, key=lambda a: overall[a]["f1"])
    baseline = locked or strongest
    columns = {a: [] for a in ARMS if a != "joint"}
    columns["opportunity"] = []
    for r in rows:
        for a in ARMS:
            if a != "joint":
                columns[a].append(fmean(_value(r, "joint", o) - _value(r, a, o) for o in OFFSETS))
        events = [int(_value(r, "dense", o, 1) and not _value(r, baseline, o, 1)
                      and not _value(r, "delete", o, 1)
                      and any(_value(r, a, o, 1) for a in SWAP)) for o in OFFSETS]
        r["rescue"] = events
        columns["opportunity"].append(fmean(events))
    intervals = common._bootstrap(columns)
    hits = sum(sum(r["rescue"]) for r in rows)
    dense = overall["dense"]["f1"]
    joint = overall["joint"]["f1"]
    gates = {
        "opportunity": hits * 100 >= 4 * n * len(OFFSETS),
        "beats_locked": joint > overall[baseline]["f1"],
        "beats_all": joint > overall[strongest]["f1"],
        "beats_mean": joint > overall["mean"]["f1"],
        "beats_diagonal": joint > overall["diagonal"]["f1"],
        "shrinks_gap": abs(joint - dense) < abs(overall[strongest]["f1"] - dense),
        "lower_peak": costs["joint"]["peak_bytes"] < costs["dense"]["peak_bytes"],
        "smaller_store": costs["joint"]["persistent_bytes"] < 3 * costs["dense"]["persistent_bytes"],
    }
    if stage == "plan":
        decision = "OPEN_JUDGE"
    elif all(gates.values()):
        decision = "PRIORITY"
    else:
        decision = "RESEARCH_STOP"
    opportunity = intervals.pop("opportunity")
    return dict(decision=decision, clusters=n, locked=baseline, strongest=strongest, gates=gates,
                totals=overall, opportunity=opportunity, joint_minus=intervals,
                bootstrap=[common.BOOT_SEED, common.REPS],
                rescue_hits=hits, paired_windows=3 * n, rescued_clusters=sum(any(r["rescue"]) for r in rows),
                strata={b: _averages([r for r in rows if r["bucket"] == b]) for b in ("short", "long")},
                per_window={o: {a: fmean(_value(r, a, o) for r in rows) for a in ARMS} for o in OFFSETS})
