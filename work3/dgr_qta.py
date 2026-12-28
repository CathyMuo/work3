"""DGR-P1-v1.2 第六节。纯标准库合同，开发选配和测试筛选分开。"""
import base64
import collections
import hashlib
import json
import math
import random
from pathlib import Path

from work3 import dgr_census as census, dgr_panels as panels, dgr_stats as stats
from work3.mv_core import read_chunk
from work3.rspo_text import TEMPLATE, YES_NO

ARMS = ("qta", "naive")
GRID = ((5e-6, 0.), (5e-6, 1.), (2e-5, 0.), (2e-5, 1.))
BATCH, SEED, TEMP = 256, 1, .01
PAIRS, QUERIES, TOL = 100, 1000, .001
SAMPLES, POOL = census.SAMPLES, census.POOL
MINE = panels.MINE_END - panels.TRAINP_ROWS
INDEX_SHAPE = (21015324, 768)
R0 = "eval-init-sampler"
OPTIONS = {"chunk": 512, "engine": {"max_num_seqs": 512, "gpu_memory_utilization": .78,
                                    "max_num_batched_tokens": 32768}}


class Stop(ValueError):
    """技术停止。不要在回传中放原查询、回答或路径。"""


class Capacity(Stop):
    """共存评测试驻留或生成的显存失败。"""


def memory_error(exc):
    return isinstance(exc, Capacity) or any(s in str(exc).lower() for s in (
        "cuda out of memory", "cuda error: out of memory", "no available memory for the cache blocks",
        "free memory on device", "cudamalloc error out of memory",
        "cudaerrormemoryallocation", "maximum number of tokens that can be stored in kv cache",
        "larger than the maximum number of tokens that can be stored in kv cache"))


def require(ok, reason):
    if not ok:
        raise Stop(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode("ascii")).hexdigest()


def check_g0(g0c, tool, g0r, settings, expected):
    require(g0c["verdict"] == "DONE", "G0-C 未完成")
    upper = g0c["bounds"]["U_QTA"]
    require(type(upper) in (int, float) and math.isfinite(upper), "U_QTA 缺失或无效")
    require(g0c["premises"]["F2_U_QTA"] is (upper >= census.U_QTA_MIN), "U_QTA 前提标志不一致")
    require(g0r["verdict"] == "DONE" and g0r["r0_run"] == tool["r0_run"] == R0
            and g0r["tool"] == tool and tool["decided"] and tool["tool"] == "sampler"
            and tool["path"]["consistent"] and tool["repeat"]["ok"] and tool["retriever"]["ok"]
            and tool["sampler_options"] == OPTIONS, "G0-R 与已选 sampler 合同不符")
    require(settings == expected and settings["run"] == R0 and settings["questions"] == panels.TEST_ROWS
            and settings["chunk"] == OPTIONS["chunk"] and settings["engine"] == OPTIONS["engine"]
            and settings["contract"] == census.CONTRACT_VERSION, "R0 配置、输入或引擎已变")
    return upper


def question(content):
    left, right = TEMPLATE.split("{question}")
    require(content.startswith(left) and content.endswith(right)
            and len(content) > len(left) + len(right), "不是已核验的原题模板")
    return content[len(left):len(content) - len(right)]


def mine_items(items):
    """重验散列与分组。位置是训练文件行号，重复键已由 train_panels 取首次。"""
    seen = set()
    for item in items:
        key = panels.row_digest(panels.PREFIX_TRAIN, item["source"], item["content"])
        require(item["panel"] == "mine" and item["row"] not in seen
                and item["dev"] is (panels.h_value(key) % panels.MINE_DEV_MOD == 0), "MINE 切分不符")
        seen.add(item["row"])
    return {item["row"]: item for item in items}


def pool_record(text, docs, golds):
    require(len(docs) == POOL, "原题检索不足 50 篇")
    matcher = census.Golds(golds)
    return {"q": text, "ids": [str(d[0]) for d in docs], "scores": [float(d[2]) for d in docs],
            "hits": [i for i, doc in enumerate(docs, 1) if matcher.match(doc[1])[0]]}


def supervision(query):
    ids, scores, hits = query["ids"], query["scores"], set(query["hits"])
    require(len(ids) == len(set(ids)) == len(scores) == POOL and hits <= set(range(1, POOL + 1))
            and all(math.isfinite(x) for x in scores) and all(x >= y for x, y in zip(scores, scores[1:])),
            "冻结检索的编号、名次或分数异常")
    pos = [d for i, d in enumerate(ids, 1) if i in hits]
    neg = [d for i, d in enumerate(ids, 1) if i not in hits][:8]
    return pos, neg


def split_queries(items, records, arm):
    """§6.2 只对监督过滤。§6.5 留全体开发题，按题去重后的全部实际查询作 H3。"""
    require(arm in ARMS, "未知对照")
    index = mine_items(items)
    seen, samples, train, dev = set(), set(), [], []
    counts = collections.Counter()
    width = SAMPLES if arm == "qta" else 1
    for record in records:
        row, sample = record["row"], record["sample"]
        require(row in index and 0 <= sample < width and (row, sample) not in samples, "轨迹缺失或重复")
        samples.add((row, sample))
        item = index[row]
        if arm == "naive":
            require(len(record["queries"]) == 1 and record["queries"][0]["q"] == question(item["content"]),
                    "对照没有使用原始题面")
        for query in record["queries"]:
            text = query["q"]
            require(isinstance(text, str), "查询必须是文本")
            pos, neg = supervision(query)
            counts["executed"] += 1
            if (row, text) in seen:
                counts["duplicate"] += 1
                continue
            seen.add((row, text))
            if item["dev"]:
                dev.append({"row": row, "text": text, "golds": item["golds"]})
            elif not set(census.Golds(item["golds"]).plain).difference(YES_NO):
                counts["yes_no_or_empty"] += 1
            elif not pos:
                counts["no_positive"] += 1
            else:
                train.append({"row": row, "text": text, "pos": pos, "neg": neg})
    require(len(samples) == width * len(items), "MINE 轨迹总数不符")
    counts.update(trajectories=len(samples), train=len(train), dev=len(dev))
    return train, dev, dict(counts)


def passage_rows(corpus, requested, expected=INDEX_SHAPE[0]):
    """索引位置是语料行号，不能假定文档编号从 0 或 1 开始。"""
    lookup = {}
    count = 0
    with Path(corpus).open("rb") as stream:
        for count, line in enumerate(stream, 1):
            doc = json.loads(line)
            key = str(doc["id"])
            if key in requested:
                require(key not in lookup, "语料中文档编号不唯一")
                lookup[key] = count - 1
    require(count == expected and len(lookup) == len(requested), "索引、语料行数或监督文档编号不一致")
    return lookup


def training_order(rows):
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    for start in range(0, len(order), BATCH):
        batch = [rows[i] for i in order[start:start + BATCH]]
        docs, targets = [], []
        for row in batch:
            targets.append(len(docs))
            docs.extend([rng.choice(row["pos"])] + row["neg"])
        yield [r["text"] for r in batch], docs, targets


def lr_at(lr, step, total):
    require(1 <= step <= total, "更新步号不合法")
    return lr * min(1., step / math.ceil(total * .05))


def parity(scores, before, after):
    require(len(scores) == PAIRS and all(math.isfinite(x) and math.isfinite(y) for x, y in scores),
            "冻结塔内积复算数量不足或非有限")
    err = max(abs(x - y) for x, y in scores)
    require(err <= TOL, f"冻结塔与原服务最大内积差 {err:.9g} 超过 1e-3")
    require(len(before) == len(after) == QUERIES and all(len(row) == 3 for row in before + after),
            "部署校验需要 1000 条完整的前三名")
    mismatch = sum(x != y for x, y in zip(before, after))
    require(not mismatch, f"未训练塔部署后有 {mismatch} 条前三名不一致")
    return {"pairs": PAIRS, "max_abs_error": err, "queries": QUERIES, "different": mismatch,
            "top3_sha256": digest(before)}


def select(baseline, trials):
    """整型交叉相乘，边界恰等于 −1、+3 点时通过。列表顺序为预定网格顺序。"""
    require(len(trials) == len(GRID), "四个配置未齐")
    for scores in [baseline] + list(trials):
        for metric in ("H3", "H3q"):
            hits, count = scores[metric]
            require(type(hits) is int and type(count) is int and 0 <= hits <= count and
                    count == baseline[metric][1] > 0, "开发集分母或命中数不合法")
    eligible = [i for i, t in enumerate(trials)
                if 100 * (t["H3q"][0] - baseline["H3q"][0]) >= -baseline["H3q"][1]]
    best = max(eligible, key=lambda i: trials[i]["H3"][0]) if eligible else None
    passed = best is not None and 100 * (trials[best]["H3"][0] - baseline["H3"][0]) >= 3 * baseline["H3"][1]
    return {"eligible": eligible, "best": best, "choice": best if passed else None,
            "verdict": "PASS" if passed else ("NO_GUARD" if best is None else "LOW_H3"),
            "baseline": baseline, "trials": trials,
            "delta_pp": [{k: 100 * (t[k][0] - baseline[k][0]) / baseline[k][1] for k in ("H3", "H3q")}
                         for t in trials]}


def selected(gates):
    require(set(gates) == set(ARMS), "缺少独立选配结果")
    for result in gates.values():
        require(select(result["baseline"], result["trials"]) == result, "开发集选择记录不一致")
    require(gates["qta"]["baseline"] == gates["naive"]["baseline"], "开发集基准不同")
    if gates["qta"]["choice"] is None:
        return {}
    return {arm: result["choice"] for arm, result in gates.items() if result["choice"] is not None}


def screened(test, reference, evaluations, gates):
    """仅从 S 的位置取 EM，两个确定性比较均使用逐题配对误差。"""
    chosen = selected(gates)
    require(chosen and set(evaluations) == set(chosen), "开发门控不允许该评测")
    panel = panels.half_panel(test, "S")
    rows = sorted(i for group in panel.values() for i in group)
    require(reference["order_check"] and reference["metric_check"] and reference["run"] == R0
            and reference["rows"] == test["rows"], "R0 记录不符")
    bits = base64.b64decode(reference["em_bitmap"], validate=True)
    require(len(bits) == (test["rows"] + 7) // 8, "R0 位图长度不符")
    em = {"r0": {i: (bits[i // 8] >> (7 - i % 8)) & 1 for i in rows}}
    for arm, values in evaluations.items():
        require(sorted(values) == rows, "筛选行未对齐")
        em[arm] = values
    scores = {name: stats.summary(values, panel) for name, values in em.items()}
    require(abs(scores["r0"]["M6"] - reference["S"]["M6"]) < 1e-10, "R0 的 S 位图与摘要不符")
    pairs = {}
    for x, y in (("qta", "r0"), ("naive", "r0"), ("qta", "naive")):
        if x in em and y in em:
            pairs[x + "_vs_" + y] = stats.compare([em[x]], [em[y]], panel)
    comp = pairs["qta_vs_r0"]
    return {"S": scores, "pairs": pairs, "screen": stats.screen_deterministic(comp["dbar"], comp["se_items"], 1.96),
            "positions_sha256": digest(rows), "S_count": len(rows),
            "S_bits": {k: panels.pack_bits([v[i] for i in rows]) for k, v in em.items()}}


def valid_chunk(path):
    data = read_chunk(path)
    require(data is not None, "分块缺失或校验失败")
    return data
