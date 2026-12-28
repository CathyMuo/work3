"""固定前二十段的一换一净命中首试。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

from work3 import exchange_pilot_gpu as gpu, mix_text
from work3.exchange_pilot_data import SIZES, load_inputs, records, require
from work3.pilot_common import SEEDS, PilotRun, digest, evaluate, fingerprint, norm, paired_ci

METHOD = "exchange"
ABLATION = "direct_delta"
LEARNED = ("list_mmr", *gpu.HEADS)
ARMS = (*gpu.BASELINES, METHOD)


def assets(run, args):
    missing = [k for k in ("index", "data_root", "model", "corpus", "e5")
               if getattr(args, k) is None or not getattr(args, k).exists()]
    if missing:
        run.write("missing", {"arguments": missing})
        raise ValueError(f"缺资产参数或路径 {missing}")
    for name, width, depth, family in (("model", 3584, 28, "qwen2"), ("e5", 768, 12, "bert")):
        path = getattr(args, name)
        config = json.loads((path / "config.json").read_text())
        require((config["hidden_size"], config["num_hidden_layers"], config["model_type"]) ==
                (width, depth, family), f"{name} 模型结构不符")
        if name == "model":
            require(config["eos_token_id"] == 151645 and (path / "tokenizer.json").is_file(),
                    "读者停止符或分词器不符")
        require(any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file(), f"{name} 缺权重")
    require(args.corpus.is_file() and args.index.is_file(), "语料与索引需指定文件")
    splits, report, formal_n = load_inputs(args, run)
    run.stage("split", **report["counts"])
    model = fingerprint(args.model)
    e5 = fingerprint(args.e5)
    index = fingerprint(args.index)
    corpus = gpu.corpus_offsets(args.corpus, run.path)
    run.write("manifest", {"split": report, "sizes": SIZES, "formal_n_scenario": formal_n, "model": model,
                           "e5": e5, "corpus": corpus, "index": index, "seeds": SEEDS, "rates": gpu.RATES,
                           "baselines": gpu.BASELINES, "k": gpu.K, "body_tokens": 160, "title_tokens": 32})
    return splits, formal_n


def verify_assets(run, args):
    frozen = run.metadata["manifest"]
    for name in ("model", "e5", "corpus", "index"):
        require(fingerprint(getattr(args, name)) == frozen[name], f"裁决前 {name} 身份改变")


def annotate(pool, gold):
    """只由标注器调用。二十位掩码从第一段到第二十段。"""
    aliases = {mix_text.alias_string(answer) for answer in gold} - {None}
    long_aliases = {a for a in aliases if len(a.strip().split()) > 1}
    visible = [mix_text.visible_text(tuple(part)) for part in pool["parts"]]

    def mask(texts, words):
        return [int(any(a in mix_text.doc_string(t) for a in words)) for t in texts]

    return {"hit_mask": mask(visible, aliases), "full_mask": mask(pool["full"], aliases),
            "long_mask": mask(visible, long_aliases), "short": len(long_aliases) < len(aliases),
            "aliases": len(aliases)}


def validate_pool(pool, items):
    require(set(pool) == {r["key"] for r in items} and len(pool) == len(items), "检索题键不一致")
    for item in items:
        row = pool[item["key"]]
        require(row["question"] == item["question"] and len(row["parts"]) == len(row["full"]) ==
                len(row["ids"]) == len(set(row["ids"])) == len(set(row["names"])) == 20, "前二十段不完整")


def collect(run, args, stage, items, cost):
    run.stage(stage + "_retrieve", n=len(items))
    start = time.monotonic()
    tasks = [(args, run.path, stage, [(i["key"], i["question"]) for i in items[rank::4]]) for rank in range(4)]
    stats = gpu.launch(gpu.retrieve, tasks)
    pool = {}
    for rank in range(4):
        shard = list(records(run.path / f"{stage}-{rank}.jsonl"))
        require([r["key"] for r in shard] == [r["key"] for r in items[rank::4]], "检索分片重叠或错序")
        pool.update((r["key"], r) for r in shard)
    validate_pool(pool, items)
    cost[stage] = {"retrieval": stats, "wall_s": time.monotonic() - start}
    run.write("cost", cost)
    return pool


def train(run, splits, args, cost):
    items = splits["fit"]
    pool = collect(run, args, "fit", items, cost)
    masks = [annotate(pool[r["key"]], r["gold"])["hit_mask"] for r in items]
    run.write("check", {"zero_positive": masks.count([0] * 20), "fit_n": len(items),
                        "e5_parity": [s["parity"] for s in cost["fit"]["retrieval"]],
                        "e5_batch": [s["batch_max_error"] for s in cost["fit"]["retrieval"]]})
    del pool
    run.stage("train", n=len(items))
    started = time.monotonic()
    stats = gpu.launch(gpu.fit, [(run.path, [i["key"] for i in items], masks)] * 4)
    cost["train"] = {"wall_s": time.monotonic() - started, "ranks": stats}
    run.write("cost", cost)
    return {name: fp for stat in stats for name, fp in stat["models"].items()}


def predict(run, items, stage, grid, models, cost):
    run.stage(stage + "_predict", questions=len(items))
    for name, expected in models.items():
        require(fingerprint(run.path / (name + ".pt")) == expected, "模型已变化")
    results = gpu.launch(gpu.predict, [(run.path, stage, [r["key"] for r in items[rank::4]], grid)
                                       for rank in range(4)])
    merged = {}
    for rank, (shard, _) in enumerate(results):
        require(set(shard) == {r["key"] for r in items[rank::4]} and all(len(v) == 3 for v in shard.values()),
                "预测题目或种子缺失")
        merged.update(shard)
    cost[stage]["predict"] = [s for _, s in results]
    return merged


def hit(mask, choice):
    docs = choice["docs"]
    require(len(docs) == len(set(docs)) == 5 and all(type(d) is int and 0 <= d < 20 for d in docs),
            "选择结果越界或重复")
    return int(any(mask[i] for i in docs))


def tune(items, pool, predictions):
    counts = Counter()
    for item in items:
        key = item["key"]
        mask = annotate(pool[key], item["gold"])["hit_mask"]
        for choices in predictions[key]:
            require(set(choices) == {"keep", "e5"} | {f"{arm}-{i}" for arm in LEARNED for i in (0, 1)},
                    "调参臂不完整")
            for name, choice in choices.items():
                counts[name] += hit(mask, choice)
    grid = {arm: int(counts[arm + "-1"] > counts[arm + "-0"]) for arm in LEARNED}
    best = {arm: counts[f"{arm}-{grid[arm]}" if arm in grid else arm] for arm in ARMS}
    return {"baseline": max(gpu.BASELINES, key=best.get), "grid": grid, "counts": counts,
            "selected": best, "n": len(items) * 3, "tie_order": gpu.BASELINES}


def selected(raw, grid):
    chosen = {arm: raw[f"{arm}-{grid[arm]}"] if arm in grid else raw[arm] for arm in ARMS}
    initial = set(chosen["keep"]["docs"])
    for arm in gpu.HEADS:
        docs = chosen[arm]["docs"]
        require(len(initial - set(docs)) <= 1, "超出一换一动作空间")
    return chosen


def score(item, pool, seed, choices, baseline, stage, labels):
    mask = labels["hit_mask"]
    initial = choices["keep"]["docs"]
    m = choices[METHOD]
    hits = sum(mask[i] for i in initial)
    scores = {a: hit(mask, c) for a, c in choices.items()}
    titles = [norm(pool["parts"][i][0] or "") for i in initial if pool["parts"][i][0]]
    first = mask.index(1) + 1 if any(mask) else None
    fields = {"source": "triviaqa", "initial": str(min(hits, 2)), "repeat": str(len(titles) > len(set(titles))),
              "first": "out" if not first else ("1-5" if first <= 5 else "6-20"),
              "answer": "single_word_present" if labels["short"] else "other",
              "aliases": "multiple" if labels["aliases"] > 1 else str(labels["aliases"])}
    return dict(key=item["key"], seed=seed, stage=stage, groups=fields, scores=scores, hit5=scores[METHOD],
                u=int(not scores[baseline] and not hits and any(mask)), reachable=int(not scores[baseline] and any(mask)),
                top20_ids_digest=digest(json.dumps([pool["ids"], pool["names"]])), initial5=initial,
                drop=next(iter(set(initial) - set(m["docs"])), None),
                add=next(iter(set(m["docs"]) - set(initial)), None), choices=choices,
                full_hit5={a: hit(labels["full_mask"], c) for a, c in choices.items()},
                multiword_hit5={a: hit(labels["long_mask"], c) for a, c in choices.items()}, **labels)


def reader_tasks(rows, pool, baseline):
    requests = [{} for _ in range(4)]
    ranks = {key: i % 4 for i, key in enumerate(sorted(pool))}
    references = []
    for row in rows:
        key = row["key"]
        request = {}
        for name, arm in (("method", METHOD), ("baseline", baseline), ("keep", "keep")):
            docs = row["choices"][arm]["docs"]
            parts = [pool[key]["parts"][i] for i in docs]
            prompt = mix_text.chat_prompt(parts, pool[key]["question"])
            ref = digest(key + "|" + prompt)
            requests[ranks[key]][ref] = prompt
            request[name] = ref
        references.append(request)
    return requests, references


def reader(run, args, items, rows, pool, baseline, cost):
    jobs, refs = reader_tasks(rows, pool, baseline)
    run.stage("reader", logical=len(rows) * 3, physical=sum(map(len, jobs)))
    start = time.monotonic()
    responses = gpu.launch(gpu.read_answers, [(args.model, run.path, list(j.items())) for j in jobs])
    results = {}
    for job, (found, _) in zip(jobs, responses):
        require(set(job) == set(found), "读者请求集合不符")
        results.update(found)
    gold = {r["key"]: [a for a in r["gold"] if mix_text.normalize_answer(a)] for r in items}
    for row, request in zip(rows, refs):
        aliases = gold[row["key"]]
        row["EM"] = {a: mix_text.em(results[k][0], aliases) for a, k in request.items()}
        row["F1"] = {a: mix_text.f1(results[k][0], aliases) for a, k in request.items()}
        row["finish"] = {a: results[k][1] for a, k in request.items()}
        row["reader_keys"] = request
    cost["reader"] = {"logical": len(rows) * 3, "physical": len(results), "reuse": len(rows) * 3 - len(results),
                      "ranks": [s for _, s in responses], "wall_s": time.monotonic() - start}


def paired(rows, value):
    totals = defaultdict(float)
    for r in rows:
        totals[r["key"]] += value(r)
    return paired_ci([totals[k] / len(SEEDS) for k in sorted(totals)])


def direction(rows, baseline, stage):
    rescue = sum(r["scores"][METHOD] - r["scores"][ABLATION] for r in rows if r["groups"]["initial"] == "0")
    loss = sum(r["scores"][ABLATION] - r["scores"][METHOD] for r in rows if r["groups"]["initial"] == "1")
    details = {"rescue": rescue, "extra_loss": loss, "denominator": len(rows),
               "rescue_ci": paired(rows, lambda r: (r["scores"][METHOD] - r["scores"][ABLATION])
                                    if r["groups"]["initial"] == "0" else 0),
               "reachable": sum(r["reachable"] for r in rows),
               "single_word_sensitive": sum(r["scores"][METHOD] != r["multiword_hit5"][METHOD] for r in rows),
               "full_only": sum(not r["scores"][METHOD] and r["full_hit5"][METHOD] for r in rows)}
    net = sum(r["scores"][METHOD] - r["scores"][baseline] for r in rows)
    for field in ("full_hit5", "multiword_hit5"):
        alt = sum(r[field][METHOD] - r[field][baseline] for r in rows)
        details[field + "_net"] = alt
    details["measurement_uncertain"] = any((details[f + "_net"] > 0) != (net > 0)
                                            for f in ("full_hit5", "multiword_hit5"))
    ok = rescue > 0 and loss <= rescue
    if stage == "judge":
        for field in ("EM", "F1"):
            details[field] = {"totals": {arm: sum(r[field][arm] for r in rows) for arm in ("method", "baseline", "keep")},
                              "vs_B": paired(rows, lambda r: r[field]["method"] - r[field]["baseline"])}
        details["reader_limit"] = sum(r["finish"]["method"] == "length" for r in rows)
        details["reader_flips"] = {"fixed": sum(r["EM"]["method"] > r["EM"]["baseline"] for r in rows),
                                   "broken": sum(r["EM"]["method"] < r["EM"]["baseline"] for r in rows)}
        details["lost_by_cut"] = sum(not r["scores"][METHOD] and r["full_hit5"][METHOD]
                                     and not r["EM"]["method"] for r in rows)
        details["reordered_same_set"] = sum(set(r["choices"][METHOD]["docs"]) == set(r["choices"][baseline]["docs"])
                                            and r["choices"][METHOD]["docs"] != r["choices"][baseline]["docs"]
                                            and r["EM"]["method"] < r["EM"]["baseline"] for r in rows)
        details["changes_ordered_package"] = sum(r["choices"][METHOD]["docs"] != r["choices"][baseline]["docs"]
                                                 for r in rows)
        ok = ok and details["EM"]["vs_B"]["hi95"] >= 0
    return ok, details


def execute(run, args):
    run.stage("assets")
    splits, formal_n = assets(run, args)
    cost = {}
    models = train(run, splits, args, cost)
    items = splits["tune"]
    pool = collect(run, args, "tune", items, cost)
    lock = tune(items, pool, predict(run, items, "tune", None, models, cost))
    baseline = lock["baseline"]
    run.write("selection", lock)
    run.stage("locked", baseline=baseline)
    for stage in ("plan", "judge"):
        if stage == "judge":
            run.stage("verify_assets")
            verify_assets(run, args)
        items = splits[stage]
        pool = collect(run, args, stage, items, cost)
        predictions = predict(run, items, stage, lock["grid"], models, cost)
        rows = []
        for item in items:
            entry = pool[item["key"]]
            labels = annotate(entry, item["gold"])
            for seed, raw in zip(SEEDS, predictions[item["key"]]):
                rows.append(score(item, entry, seed, selected(raw, lock["grid"]), baseline, stage, labels))
        require(len(rows) == len(items) * len(SEEDS), "裁决分母不符")
        if stage == "judge":
            reader(run, args, items, rows, pool, baseline, cost)
        run.stage(stage + "_score", n=len(rows))
        run.write("cost", cost)
        ok, details = direction(rows, baseline, stage)
        metrics = evaluate(rows, METHOD, baseline, ABLATION, .01, formal_n, ok, stage)
        metrics["direction"] = details
        run.stage(stage + "_decision", decision=metrics["decision"])
        run.pack(stage, metrics, rows)
        print(stage, metrics["decision"], flush=True)
        if metrics["decision"] != "OPEN_JUDGE":
            break


def selftest():
    pool = {"parts": [(None, "Parisian"), ("Paris", "capital")] * 10, "full": ["Paris"] * 20}
    labels = annotate(pool, ["Paris"])
    require(labels["hit_mask"] == [0, 1] * 10, "整词命中错误")
    result = gpu.choose_action(list(range(5)), list(range(20)), [0.] * 74 + [.1], None)
    require(result["docs"] == [0, 1, 2, 3, 19], "动作回映错误")
    print("exchange_pilot_v1 CPU 自检通过")


def main(argv=None):
    parser = argparse.ArgumentParser(description="TriviaQA 固定二十段集合交换首试")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="启动四卡真实首试")
    modes.add_argument("--selftest", action="store_true", help="仅 CPU 自检（默认）")
    for name, help_text in (("data-root", "FlashRAG 根目录"), ("model", "Qwen2.5-7B-Instruct 本地目录"),
                            ("e5", "E5-base-v2 本地目录"), ("index", "wiki-18 原始 FlatIP"),
                            ("corpus", "wiki-18 JSONL"), ("out", "全新输出目录")):
        parser.add_argument("--" + name, type=Path, help=help_text)
    parser.add_argument("--history", type=Path, action="append", default=[], help="附加历史 question JSONL，可重复")
    args = parser.parse_args(argv)
    if not args.run:
        if any(value for k, value in vars(args).items() if k != "selftest"):
            parser.error("提供资产参数时须同时给 --run")
        selftest()
        return 0
    if not args.out:
        parser.error("--run 须指定 --out")
    try:
        with PilotRun(args.out, "exchange") as run:
            execute(run, args)
    except Exception as exc:
        print(f"技术停止 {type(exc).__name__} {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
