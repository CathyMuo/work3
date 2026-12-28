"""HellaSwag 四次呈现首试，见 research/protocols/neighbor_pilot_v1.md。"""

import argparse
import itertools
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from work3.pilot_common import SEEDS, PilotRun, digest, evaluate, fingerprint, norm, paired_ci, split_rows

SIZES = (4096, 512, 512, 2048)
POOLS = ("balanced", "cycle", "random")
OPTIONS = range(4)
LETTERS = "ABCD"
PERMUTATIONS = tuple(itertools.permutations(OPTIONS))
RATES = (.001, .003)
METHOD = "directed"
ABLATION = "no_direction"
PAIR_HEADS = (METHOD, ABLATION, "nonadjacent", "shuffle")
HEADS = PAIR_HEADS + tuple(f"{pool}_deepsets" for pool in POOLS)
BASELINES = tuple(f"{pool}_{name}" for pool in POOLS for name in ("prob", "log", "prior", "deepsets")) + PAIR_HEADS[1:]
ARMS = BASELINES + (METHOD,)
FEATURE_DIM = 20


def require(valid, why):
    if not valid:
        raise ValueError(why)


def field(row, *names):
    metadata = row.get("metadata") or {}
    require(isinstance(metadata, dict), "metadata 必须为对象")
    for name in names:
        for obj in (row, metadata):
            if obj.get(name) is not None:
                return obj[name]
    return None


def rendered(question):
    """只接受唯一、按行可逆的 A–D 选项序列。"""
    markers = list(re.finditer(r"(?m)^([A-D])([.)：:]) ", question))
    require("".join(m[1] for m in markers) == LETTERS and len({m[2] for m in markers}) == 1,
            "缺独立选项且无法唯一还原 A–D 四行")
    context = question[:markers[0].start() - 1]
    ends = [m.start() - 1 for m in markers[1:]] + [len(question)]
    choices = [question[m.end():end] for m, end in zip(markers, ends)]
    rebuilt = "\n".join([context] + [m[0] + c for m, c in zip(markers, choices)])
    require(rebuilt == question and all("\n" not in c for c in choices), "选项逐字往返失败")
    return context, choices


def content(row):
    context = field(row, "ctx", "context", "question", "question_stem")
    require(isinstance(context, str), "缺上下文")
    choices = field(row, "endings", "choices", "options")
    if choices is None:
        context, choices = rendered(context)
    elif isinstance(choices, dict):
        if set(choices) == set(LETTERS):
            choices = [choices[c] for c in LETTERS]
        else:
            require(choices.get("label") == list(LETTERS), "选项键未按 A–D 排列")
            choices = choices.get("text")
    require(isinstance(choices, list) and len(choices) == 4, "需要四项")
    require(all(isinstance(s, str) and s.strip() and "<|" not in s for s in [context] + choices),
            "题面、选项为空或含特殊标记")
    require(not re.search(r"(?m)^A[.):：] ", context), "上下文重复含选项")
    return context, choices


def item_text(context, choices):
    return "\n".join([norm(context)] + sorted(norm(c) for c in choices))


def groups(context, source):
    keys = ["ctx:" + digest(norm(context))]
    if source is not None:
        require(type(source) in (int, str) and str(source).strip(), "来源标识非法")
        keys.append("src:" + norm(str(source)))
    return keys


def resolve_label(value, choices, base):
    require(type(value) in (int, str), "标签类型非法")
    token = str(value).strip()
    matches = {i for i, c in enumerate(choices) if token == c.strip()}
    if token in tuple(LETTERS):
        matches.add(LETTERS.index(token))
    if re.fullmatch("[0-4]", token):
        matches.add(int(token) - base)
    require(len(matches) == 1 and matches.issubset(OPTIONS), "标签越界、缺失或多义")
    return matches.pop()


def parse_train(row, base, positions=None):
    require(field(row, "split") in (None, "train"), "只允许 train")
    context, choices = content(row)
    fields = ("label", "answer", "answerKey", "golden_answers", "answer_text")
    labels = []
    for obj in (row, row.get("metadata") or {}):
        for name in fields:
            if name in obj:
                values = obj[name] if isinstance(obj[name], list) else [obj[name]]
                require(bool(values), "空标签")
                labels.extend(resolve_label(value, choices, base) for value in values)
    require(len(set(labels)) == 1, "标签缺失或答案文本、序号冲突")
    if positions is not None:
        positions[labels[0]] += 1
    require(len(set(map(norm, choices))) == 4, "规范化后存在重复选项")
    order = sorted(OPTIONS, key=lambda i: digest(norm(choices[i])))
    source = field(row, "source_id")
    activity = field(row, "activity_label")
    require(activity is None or (isinstance(activity, str) and activity.strip()), "活动标签非法")
    return {"text": item_text(context, choices), "source": "hellaswag",
            "group": groups(context, source),
            "stratum": activity or "unknown", "context": context, "choices": [choices[i] for i in order],
            "gold": order.index(labels[0])}


def read_rows(path, convert):
    data = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                obj = json.loads(line)
                require(isinstance(obj, dict), "每行须为对象")
                data.append(convert(obj))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"JSONL 第 {number} 行，{exc}") from exc
    require(data, "题目或排重文件为空")
    return data


def audit_key(row):
    # 正式排重只取题面和选项，ARC 的非四选项题也参与。
    source = field(row, "source_id")
    if isinstance(row.get("text"), str) and row["text"].strip() and "question" not in row:
        return {"text": row["text"], "group": groups(row.get("ctx") or row["text"].split("\n")[0], source)}
    if isinstance(row.get("question"), dict):
        row = row["question"]
        if source is None:
            source = field(row, "source_id")
    question = field(row, "ctx", "context", "question", "question_stem", "stem")
    choices = field(row, "choices", "options", "endings")
    if isinstance(choices, dict):
        choices = choices["text"] if "text" in choices else list(choices.values())
    if isinstance(choices, list):
        texts = [c.get("text") if isinstance(c, dict) else c for c in choices]
        require(len(texts) >= 2 and all(isinstance(t, str) and t.strip() for t in [question] + texts),
                "排重题或选项缺失")
    else:
        question, texts = content(row)
    return {"text": item_text(question, texts), "group": groups(question, source)}


def history_keys(args):
    if args.history:
        return [key for path in args.history for key in read_rows(path, audit_key)]
    inventory = json.loads(args.inventory_only.read_text(encoding="utf-8"))
    entries = [d for d in inventory["root"] if d["name"] == "hellaswag"]
    require(inventory["meta"]["run"] == "claim-cert-b1-inventory" and len(entries) == 1,
            "历史清点身份不符")
    entry = entries[0]
    require("train.jsonl" in entry["data_files"] and not entry["truncated"] and
            0 < args.train.stat().st_size <= entry["bytes"], "清点记录不覆盖训练文件")
    return []


def pools(key, seed):
    rng = random.Random(digest(f"neighbor|{seed}|{key}"))
    mapping = rng.sample(list(OPTIONS), 4)

    def shifts(order):
        return [tuple(mapping[(x + r) % 4] for x in order) for r in OPTIONS]

    return {"balanced": shifts((0, 1, 3, 2)), "cycle": shifts(OPTIONS),
            "random": rng.sample(PERMUTATIONS, 4)}


def layouts(key):
    return sorted({perm for seed in SEEDS for pool in pools(key, seed).values() for perm in pool})


def prompt(context, choices, perm):
    lines = [f"{letter}. {choices[i]}" for letter, i in zip(LETTERS, perm)]
    return ("Choose the most plausible continuation of the context. "
            "Reply with only A, B, C or D.\n" + context + "\n" + "\n".join(lines))


def winner(values):
    require(len(values) == 4 and all(math.isfinite(x) for x in values), "四项得分非法")
    # 原始选项在解析时已按内容散列编号。
    return max(OPTIONS, key=lambda i: values[i])


def centered(perm, scores):
    require(tuple(sorted(perm)) == tuple(OPTIONS), "非法排列")
    winner(scores)
    mean = sum(scores) / 4
    return [scores[perm.index(i)] - mean for i in OPTIONS]


def probs(scores):
    largest = max(scores)
    weights = [math.exp(x - largest) for x in scores]
    return [x / sum(weights) for x in weights]


def shifts(perms, rows, i, j):
    """两种有向分差相对非邻接均值的偏移，及保持位置顺序的非邻接对照。"""
    gaps = {1: [], -1: [], 0: []}
    for perm, row in zip(perms, rows):
        pos = perm.index(i) - perm.index(j)
        gaps[pos if abs(pos) == 1 else 0].append((pos, row[i] - row[j], perm.index(i)))
    require([len(gaps[x]) for x in (1, -1, 0)] == [1, 1, 2], "邻接未配平")
    other = sorted(gaps[0])
    mean = (other[0][1] + other[1][1]) / 2
    directed = [gaps[x][0][1] - mean for x in (1, -1)]
    locations = [gaps[x][0][2] / 3 for x in (1, -1)]
    control = [part[1] - mean for part in other] + [part[2] / 3 for part in other]
    return directed + locations, control


def lexical(choices):
    words = [set(norm(choice).split()) for choice in choices]
    return [[len(a & b) / max(1, len(a | b)) for b in words] for a in words]


def features(item, seed, scores):
    """以内容编号回映，参数只含题面与未标注四分数。"""
    choices, key = item["choices"], item["key"]
    similarities = lexical(choices)
    lengths = [len(c) for c in choices]
    order = pools(key, seed)
    data = {"rows": {}, "layouts": order}
    for name, perms in order.items():
        rows = [centered(p, scores[p]) for p in perms]
        data["rows"][name] = rows
        deep = [[] for _ in OPTIONS]
        for p, row in zip(perms, rows):
            for i in OPTIONS:
                loc = [int(i == c) for c in p]
                deep[i].append([row[c] for c in p] + loc + [similarities[i][c] for c in p] +
                               [math.log(lengths[i] / lengths[c]) for c in p] +
                               [row[i], max(row) - row[i], int(winner(row) == i), math.log(lengths[i])])
        data[f"{name}_deepsets"] = deep

    rows = data["rows"]["balanced"]
    means = [sum(r[i] for r in rows) / 4 for i in OPTIONS]
    variances = [sum((r[i] - means[i]) ** 2 for r in rows) / 4 for i in OPTIONS]
    wins = [sum(winner(r) == i for r in rows) / 4 for i in OPTIONS]
    data["means"] = means
    top = sorted(OPTIONS, key=lambda i: -means[i])[:2]
    perm = order["balanced"]
    displacement = {(i, j): shifts(perm, rows, i, j) for i in OPTIONS for j in OPTIONS if i != j}
    data["top2"] = top
    data["neighbor_shift"] = displacement[tuple(top)][0][:2]
    data["shift"] = max(map(abs, data["neighbor_shift"]))
    data["gap"] = means[top[0]] - means[top[1]]
    offset = random.Random(digest(f"shuffle|{seed}|{key}")).randint(1, 3)
    for head in PAIR_HEADS:
        data[head] = [[[0.] * FEATURE_DIM for _ in OPTIONS] for _ in OPTIONS]
    for (i, j), (directed, nonadjacent) in displacement.items():
        gaps = [r[i] - r[j] for r in rows]
        base = [means[i], means[j], variances[i], variances[j], wins[i], wins[j],
                similarities[i][j], math.log(lengths[i] / lengths[j]), min(gaps), max(gaps),
                means[i] - means[j], sum(abs(g) for g in gaps) / 4, math.log(lengths[i]),
                math.log(lengths[j]), sum(g > 0 for g in gaps) / 4, abs(means[i] - means[j])]
        shuffled = displacement[((i + offset) % 4, (j + offset) % 4)][0]
        for head, extra in zip(PAIR_HEADS, (directed, [0.] * 4, nonadjacent, shuffled)):
            data[head][i][j] = base + extra
    return data


def learn_priors(xs):
    priors = {}
    for name in POOLS:
        sums = [0.] * 4
        for data in xs:
            for row, perm in zip(data["rows"][name], data["layouts"][name]):
                p = probs(row)
                for position, i in enumerate(perm):
                    sums[position] += p[i]
        priors[name] = [math.log(max(v / len(xs) / 4, 1e-30)) for v in sums]
    return priors


def controls(data, priors):
    choices = {}
    for name in POOLS:
        rows = data["rows"][name]
        perm = data["layouts"][name]
        adjusted = [probs([row[i] - priors[name][p.index(i)] for i in OPTIONS])
                    for row, p in zip(rows, perm)]
        for rule, scores in (("log", rows), ("prob", list(map(probs, rows))), ("prior", adjusted)):
            choices[f"{name}_{rule}"] = winner([sum(c) / 4 for c in zip(*scores)])
    return choices



def blind(items):
    return [{k: item[k] for k in ("key", "context", "choices")} for item in items]


def collect(run, readers, part, stage, costs):
    run.stage("collect_" + stage, n=len(part))
    start = time.monotonic()
    results, ranks = readers.collect(stage, blind(part))
    require(len(results) == len(part) and [row["rank"] for row in ranks] == list(OPTIONS), "四卡集合异常")
    expected = Counter()
    for i, item in enumerate(part):
        key = item["key"]
        require(set(layouts(key)) == set(results[key]), "物理前向集合不符")
        expected[i % 4] += len(results[key])
    for rank in ranks:
        i = rank["rank"]
        require(rank["n"] == len(part[i::4]) and rank["distinct"] == expected[i], "每卡读数异常")
    logical = len(part) * 12 * len(SEEDS)
    elapsed = time.monotonic() - start
    physical = sum(expected.values())
    shards = {p.name: fingerprint(p) for p in sorted(run.path.glob(f"{stage}-*.jsonl"))}
    require(len(shards) == 4, "缺少逐卡分片")
    costs[stage] = {"logical": logical, "physical": physical, "reused": logical - physical,
                    "shards": shards, "ranks": ranks, "wall_s": elapsed,
                    "tokens_s": sum(r["tokens"] for r in ranks) / elapsed}
    run.write("cost", costs)
    run.stage(stage + "_scored", logical=logical, physical=physical)
    return results


def all_features(part, seed, scores):
    return [features(item, seed, scores[item["key"]]) for item in blind(part)]


def infer(xs, priors, models):
    from work3.neighbor_pilot_gpu import predict_heads

    predictions = predict_heads(models, xs)
    require(len(predictions) == len(xs), "选择器漏题")
    for data, pred in zip(xs, predictions):
        fixed = controls(data, priors)
        pred.update({arm: [choice] for arm, choice in fixed.items()})
        require(set(pred) == set(ARMS), "缺候选臂")
        for arm, choices in pred.items():
            require(len(choices) == len(models.get(arm, [None])) and all(c in OPTIONS for c in choices),
                    "选择器配置数或选项编号错误")
    return predictions


def select(tune_counts):
    indices = {a: max(range(len(v)), key=lambda i: v[i]) for a, v in tune_counts.items()}
    baseline = max(BASELINES, key=lambda a: tune_counts[a][indices[a]])
    return baseline, indices


def fit(run, splits, scores):
    from work3.neighbor_pilot_gpu import fit_heads

    run.stage("fit_heads")
    counts = {a: [0] * (len(RATES) if a in HEADS else 1) for a in ARMS}
    learned, metadata = {}, {}
    for seed in SEEDS:
        xs = all_features(splits["fit"], seed, scores["fit"])
        priors = learn_priors(xs)
        cut = sorted(x["shift"] for x in xs)[math.ceil(.75 * len(xs)) - 1]
        output = run.path / f"heads-{seed}.pt"
        models = fit_heads(xs, [t["gold"] for t in splits["fit"]], seed, output)
        del xs
        tune_xs = all_features(splits["tune"], seed, scores["tune"])
        preds = infer(tune_xs, priors, models)
        for guesses, item in zip(preds, splits["tune"]):
            for arm, ids in guesses.items():
                for config, index in enumerate(ids):
                    counts[arm][config] += int(item["gold"] == index)
        learned[seed] = (models, priors, cut)
        metadata[seed] = {"q75": cut, "prior_log": priors, "weights": fingerprint(output)}
        run.stage("tuned", seed=seed, n=len(tune_xs))
    baseline, indices = select(counts)
    frozen = {}
    for seed, (models, priors, cut) in learned.items():
        frozen[seed] = ({name: [pair[indices[name]]] for name, pair in models.items()}, priors, cut)
    run.write("selection", {"seeds": metadata, "correct": counts, "n": len(SEEDS) * len(splits["tune"]),
                            "lr": {h: RATES[indices[h]] for h in HEADS}, "baseline": baseline})
    run.stage("locked", baseline=baseline)
    return frozen, baseline


def results_rows(items, scores, frozen, baseline, stage):
    rows = []
    for seed in SEEDS:
        models, priors, cut = frozen[seed]
        xs = all_features(items, seed, scores)
        guesses = infer(xs, priors, models)
        for item, x, pred in zip(items, xs, guesses):
            choices = {a: pred[a][0] for a in ARMS}
            truth = item["gold"]
            hits = {a: int(value == truth) for a, value in choices.items()}
            high = x["shift"] > cut
            first = x["layouts"]["balanced"][0]
            row_hit = any(winner(s) == truth for s in x["rows"]["balanced"])
            u = int(not hits[baseline] and high and row_hit)
            longest = max(len(c.split()) for c in item["choices"])
            groups = {"activity": item["stratum"], "source": "hellaswag", "high": str(int(high)),
                      "gold_position": LETTERS[first.index(truth)], "length": "long" if longest > 16 else "short",
                      "margin": "<.5" if x["gap"] < .5 else (".5-2" if x["gap"] < 2 else "2+")}
            rows.append({"stage": stage, "key": item["key"], "seed": seed, "groups": groups,
                         "u": u, "scores": hits, "choice_id": choices, "gold_id": truth, "row_hit": row_hit,
                         "row_perm": x["layouts"], "centered_scores": x["rows"], "top2": x["top2"],
                         "neighbor_shift": x["neighbor_shift"], "high_shift": high,
                         "flip": hits[METHOD] - hits[baseline]})
    return rows


def mechanism(rows):
    split = {}
    for high in (True, False):
        part = [r for r in rows if r["high_shift"] == high]
        net = sum(r["scores"][METHOD] - r["scores"][ABLATION] for r in part)
        split["high" if high else "low"] = {"n": len(part), "net": net,
                                             "mean": net / len(part) if part else None}
    hi, lo = split["high"]["mean"], split["low"]["mean"]
    return hi is not None and lo is not None and hi > max(0, lo), split


def layout_delta(rows, other):
    by_key = Counter()
    for row in rows:
        by_key[row["key"]] += row["scores"]["balanced_log"] - row["scores"][f"{other}_log"]
    return paired_ci([by_key[k] / len(SEEDS) for k in sorted(by_key)])


def prepare(run, args):
    run.stage("assets")
    for name in ("train", "model", "excluded"):
        if not getattr(args, name):
            run.write("missing", {"argument": name})
            raise ValueError(f"缺少 --{name}")
    if not (args.history or args.inventory_only):
        run.write("missing", {"argument": "history_or_inventory_only"})
        raise ValueError("缺历史题清单或仅清点凭据")
    require(re.search(r"(^|[._-])train($|[._-])", args.train.stem.lower()) and args.train.suffix == ".jsonl",
            "需 train JSONL")
    require(len({p.resolve() for p in args.excluded}) == 3, "正式三集须独立")
    for name, paths in (("train", [args.train]), ("model", [args.model]), ("excluded", args.excluded),
                        ("history", args.history or [args.inventory_only])):
        for index, path in enumerate(paths):
            if not path.exists():
                run.write("missing", {"argument": name, "index": index})
                raise FileNotFoundError(path)
    require(args.model.is_dir(), "缺模型目录")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    require((config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")) ==
            ("qwen2", 3584, 28), "模型结构与 Qwen2.5-7B 不符")
    require(any(args.model.glob("*.safetensors")), "缺 safetensors 权重")
    assets = {"train": fingerprint(args.train), "model": fingerprint(args.model),
              "history": [fingerprint(p) for p in args.history or [args.inventory_only]],
              "inventory_only": bool(args.inventory_only), "excluded": [fingerprint(p) for p in args.excluded]}
    run.write("assets", assets)
    run.stage("split")
    label_counts = Counter()
    items = read_rows(args.train, lambda row: parse_train(row, args.index_base, label_counts))
    labels = {}
    for item in items:
        canonical = item["text"]
        require(labels.setdefault(canonical, item["gold"]) == item["gold"], "相同内容标签冲突")
    require(set(label_counts) == set(OPTIONS), "训练母集未覆盖四个原始答案位置，需核对标签起点")
    old = history_keys(args)
    parts = [read_rows(path, audit_key) for path in args.excluded]
    formal = [{norm(r["text"]) for r in part} for part in parts]
    require(len(formal[0]) >= 2 and len({h["sha256"] for h in assets["excluded"]}) == 3, "正式题键不足或重复")
    banned = [entry for part in parts for entry in part]
    splits, report = split_rows(items, "neighbor", SIZES, old, banned)
    run.write("manifest", {"split": report, "index_base": args.index_base, "train": "hellaswag",
                           "gold_by_source_position": label_counts,
                           "missing_source_id": sum(len(x["group"]) == 1 for x in items),
                           "missing_activity": sum(x["stratum"] == "unknown" for x in items),
                           "sizes": SIZES, "seeds": SEEDS, "pools": POOLS, "rates": RATES,
                           "baseline_order": BASELINES, "formal_unique": list(map(len, formal)),
                           "formal_n_scenario": len(formal[0])})
    return splits, len(formal[0])


def execute(run, args):
    from work3.neighbor_pilot_gpu import Readers

    splits, formal_n = prepare(run, args)
    costs = {}
    with Readers(args.model, run.path) as readers:
        fit_scores = collect(run, readers, splits["fit"], "fit", costs)
        check = [rank["check"] for rank in costs["fit"]["ranks"]]
        require(all(r["pairs"] == 4 and r["boundary"] and r["max_error"] <= .5 for r in check)
                and len({tuple(r["letter_ids"]) for r in check}) == 1, "四卡批量抽核未通过")
        flips = sum(r["flips"] for r in check)
        run.write("check", {"fit": check, "argmax_flips": flips, "bf16": True, "softmax": "fp32"})
        tune_scores = collect(run, readers, splits["tune"], "tune", costs)
        start = time.monotonic()
        frozen, baseline = fit(run, splits, {"fit": fit_scores, "tune": tune_scores})
        costs["train_s"] = time.monotonic() - start
        del fit_scores, tune_scores
        for stage in ("plan", "judge"):
            scores = collect(run, readers, splits[stage], stage, costs)
            start = time.monotonic()
            rows = results_rows(splits[stage], scores, frozen, baseline, stage)
            require(len(rows) == len(splits[stage]) * len(SEEDS), "裁决题数异常")
            ok, detail = mechanism(rows)
            metrics = evaluate(rows, METHOD, baseline, ABLATION, .01, formal_n, ok, stage)
            metrics.update(direction=detail, placement_vs_cycle=layout_delta(rows, "cycle"),
                           placement_vs_random=layout_delta(rows, "random"),
                           measurement_uncertain=bool(flips))
            costs[stage]["selector_and_stats_s"] = time.monotonic() - start
            run.write("cost", costs)
            run.pack(stage, metrics, rows)
            print(stage, metrics["decision"], flush=True)
            if metrics["decision"] != "OPEN_JUDGE":
                return


def selftest():
    row = {"ctx": "自检题", "endings": ["甲", "乙", "丙", "丁"], "label": "2", "golden_answers": ["丙"]}
    item = parse_train(row, 0)
    item["key"] = digest(item["text"])
    require(item["choices"][item["gold"]] == "丙", "回映错误")
    scores = {p: [float(i) for i in p] for p in layouts(item["key"])}
    for seed in SEEDS:
        data = features(blind([item])[0], seed, scores)
        require(len(layouts(item["key"])) <= 24 and data["shift"] == 0, "配平自检失败")
        require(all(len(v) == FEATURE_DIM for h in HEADS for row in data[h] for v in row), "特征形状错误")
        require(controls(data, learn_priors([data]))["balanced_log"] == 3, "判分自检失败")
    print("neighbor_pilot_v1 CPU 自检通过")


def main(argv=None):
    cli = argparse.ArgumentParser(description="HellaSwag 四次呈现邻接校正首试")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="按冻结协议占用四张 GPU")
    modes.add_argument("--selftest", action="store_true", help="仅 CPU 自检（默认）")
    cli.add_argument("--train", type=Path, help="HellaSwag train JSONL")
    cli.add_argument("--model", type=Path, help="Qwen2.5-7B-Instruct 本地目录")
    cli.add_argument("--index-base", type=int, choices=(0, 1), default=0, help="数字标签起点")
    cli.add_argument("--out", type=Path, help="全新运行目录")
    history = cli.add_mutually_exclusive_group()
    history.add_argument("--history", type=Path, action="append", help="历史题 JSONL，可重复")
    history.add_argument("--inventory-only", type=Path, help="确认仅清点时提供旧 inventory.json")
    cli.add_argument("--excluded", type=Path, nargs=3, metavar=("MMLU", "ARC", "OBQA"),
                     help="正式三集排重 JSONL")
    args = cli.parse_args(argv)
    if not args.run:
        if any((args.train, args.model, args.out, args.history, args.inventory_only, args.excluded)):
            cli.error("传运行资产时需要 --run")
        selftest()
        return 0
    if not args.out:
        cli.error("--run 需要 --out")
    try:
        with PilotRun(args.out, "neighbor") as run:
            execute(run, args)
    except Exception as exc:
        print(f"STOP {type(exc).__name__}，请核对资产、运行目录与厂内日志", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
