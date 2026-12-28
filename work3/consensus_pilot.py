"""同答重复错误校正首试。运行入口见 docs/factory/consensus_pilot.md。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time

from work3 import consensus_pilot_data as data
from work3 import consensus_pilot_gpu as gpu
from work3 import consensus_pilot_rank as rank
from work3.pilot_common import PilotRun, SEEDS, digest, evaluate, fingerprint, paired_ci

DELTA = .015


def pools(rows, samples, seed):
    return {row["key"]: rank.group_routes(row["text"], samples[row["key"], seed]) for row in rows}


def tune(splits, samples):
    """三个种子独立拟合，调参只用 tune，将各倍率的三种子正确数相加。"""
    models = {}
    counts = {rate: Counter() for rate in rank.RATES}
    gold = {r["key"]: r["gold"] for r in splits["fit"]}
    for seed in SEEDS:
        train = pools(splits["fit"], samples, seed)
        models[seed] = {rate: rank.fit(train, gold, rate, seed) for rate in rank.RATES}
        validation = pools(splits["tune"], samples, seed)
        for rate in rank.RATES:
            rates = {arm: rate for arm in rank.LEARNED}
            for row in splits["tune"]:
                predictions, _ = rank.predict(validation[row["key"]], models[seed], rates)
                counts[rate].update({arm: int(predictions[arm] == row["gold"]) for arm in rank.ALL_ARMS})
    chosen = {arm: max(rank.RATES, key=lambda r: counts[r][arm]) for arm in rank.LEARNED}
    total = {arm: counts[chosen.get(arm, rank.RATES[0])][arm] for arm in rank.ALL_ARMS}
    baseline = max(rank.BASELINES, key=total.__getitem__)
    lock = {"config_correct": counts, "tune_total": len(splits["tune"]) * len(SEEDS), "selected": chosen,
            "baseline": baseline, "correct": total, "tie_order": rank.BASELINES,
            "thresholds": {s: m[chosen[rank.METHOD]]["threshold"] for s, m in models.items()}}
    return models, lock


def score(row, samples, seed, models, lock):
    key = row["key"]
    groups = rank.group_routes(row["text"], samples)
    predictions, details = rank.predict(groups, models, lock["selected"])

    # 从此处才接触该题答案和分层元数据。候选键只在本题内编号。
    answers = list(groups)
    labels = {answer: i for i, answer in enumerate(answers)}
    picks = {arm: labels.get(answer) for arm, answer in predictions.items()}
    scores = {arm: int(answer == row["gold"]) for arm, answer in predictions.items()}
    baseline = lock["baseline"]
    best = picks[baseline]
    agree = best is not None and details[best]["counts"] >= 2
    high = agree and details[best]["high"]
    hit = row["gold"] in labels
    bins = "high" if high else "low" if agree else "singleton" if answers else "empty"
    votes = [c["counts"] for c in details]
    boxes = [rank.final_box(item["text"])[1] for item in samples]
    return {
        "key": key, "seed": seed, "scores": scores, "chosen": picks,
        "u": int(not scores[baseline] and hit and high),
        "groups": {"source": row["source"], "subject": row["subject"], "level": row["level"],
                   "mode_votes": str(max(votes, default=0)), "valid_count": str(sum(votes)),
                   "shared_bin": bins, "pass8": str(int(hit))},
        "answer_class": [labels.get(rank.parsed(item["text"])) for item in samples],
        "valid_count": sum(votes), "counts": votes, "shared_bin": bins,
        "shared": [c["shared"] for c in details], "r_mean": [c["r_mean"] for c in details],
        "r_min": [c["r_min"] for c in details], "gold_hit": labels.get(row["gold"]), "pass8": int(hit),
        "truncated": sum(item["finish"] == "length" for item in samples),
        "parse_fail": rank.K - sum(votes), "box_missing": boxes.count(""),
        "separators": sum("," in box for box in boxes),
        "unit_like": sum(bool(re.search(r"\\(?:mathrm|text)|[a-zA-Z]{2,}$", box)) for box in boxes),
        "cost": sum(item["length"] for item in samples),
        "flip": {arm: scores[rank.METHOD] - value for arm, value in scores.items()},
    }


def summarize(rows, baseline, stage):
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["key"]].append(row)
    high = [r for r in rows if r["shared_bin"] == "high"]
    low = [r for r in rows if r["shared_bin"] == "low"]
    gain = sum(r["flip"][baseline] for r in high)
    metrics = evaluate(rows, rank.METHOD, baseline, "z", DELTA, data.FORMAL_N, gain > 0, stage)
    per_key, repeats = [], Counter()
    for values in by_key.values():
        repeats[sum(v["u"] for v in values)] += 1
        diffs = {a: sum(r["flip"][a] for r in values) / len(SEEDS) for a in rank.BASELINES}
        for row in values:
            row["stage"] = stage
            row["cluster_delta"] = diffs
        per_key.append(sum(r["flip"][baseline] for r in values if r["shared_bin"] == "high") / len(SEEDS))
    metrics["mechanism"] = {
        "high_count": len(high), "low_consensus_count": len(low), "denominator": len(rows),
        "high_fix": sum(r["flip"][baseline] > 0 for r in high),
        "high_break": sum(r["flip"][baseline] < 0 for r in high),
        "high_net": gain, "high_net_ci": paired_ci(per_key),
        "low_break": sum(r["flip"][baseline] < 0 for r in low),
        "low_original_correct": sum(r["scores"][baseline] for r in low),
        "u_repeat_histogram": dict(repeats),
    }
    audit = {field: sum(r[field] for r in rows) for field in
             ("truncated", "parse_fail", "box_missing", "separators", "unit_like", "cost", "pass8")}
    audit["solutions"] = len(rows) * rank.K
    audit["all_abstain"] = sum(not r["valid_count"] for r in rows)
    metrics.update(audit=audit, measurement_review=any(audit[field] for field in
                   ("parse_fail", "truncated", "separators", "unit_like")))
    return metrics


def run_pilot(args):
    with PilotRun(args.out, "consensus") as run:
        splits, manifest = data.load(args, run)
        manifest.update(engine=gpu.ENGINE, sampling=gpu.SAMPLING, seeds=SEEDS, solutions_per_pool=rank.K,
                        counts={k: len(v) for k, v in splits.items()}, formal_n_scenario=data.FORMAL_N)
        run.write("manifest", manifest)
        costs = {}
        for stage in ("plan", "judge"):
            if stage == "judge":
                run.stage("verify_lock")
                if fingerprint(path) != lock["weights"] or fingerprint(args.model) != manifest["model"]:
                    raise ValueError("裁决前权重散列不一致")
            tasks = splits["fit"] + splits["tune"] + splits["plan"] if stage == "plan" else splits["judge"]
            samples, costs[stage] = gpu.collect(run, stage, args.model, tasks, splits["fit"])
            run.write("cost", costs)
            run.write("check", {s: [card["check"] for card in item["ranks"]] for s, item in costs.items()})
            if stage == "plan":
                run.stage("fit_tune", fit=len(splits["fit"]), tune=len(splits["tune"]))
                started = time.monotonic()
                models, lock = tune(splits, samples)
                costs[stage]["fit_tune_s"] = time.monotonic() - started
                path = run.path / "selectors.json"
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(models, stream, allow_nan=False)
                lock["weights"] = fingerprint(path)
                run.write("lock", lock)
            run.stage(stage + "_score", questions=len(splits[stage]))
            started = time.monotonic()
            rows = [score(row, samples[row["key"], seed], seed, models[seed], lock)
                    for row in splits[stage] for seed in SEEDS]
            metrics = summarize(rows, lock["baseline"], stage)
            costs[stage]["scoring_ci_s"] = time.monotonic() - started
            run.write("cost", costs)
            run.stage(stage + "_decision", decision=metrics["decision"])
            run.pack(stage, metrics, rows)
            if metrics["decision"] != "OPEN_JUDGE":
                print(metrics["decision"], flush=True)
                return 0
    raise RuntimeError("裁决未到终态")


def selftest():
    """无模型、无 GPU 的计算路径核对。"""
    def fixture(n):
        operations = ("1+2=3+4=7", "2*3=6-3=3", "8/4=2", "5^2=25")
        def sample(j):
            return dict(text=operations[j] + r"\boxed{91}", length=20, logprob=-.5, finish="stop")

        return rank.group_routes("题面", [sample(0), sample(n % 4), sample(0), sample(1)] +
                                 [dict(text=r"7/2=3.5\boxed{93}", length=14, logprob=-.4, finish="stop")] * 4)

    train = {digest(str(j)): fixture(j) for j in range(20)}
    gold = {k: "91" for k in train}
    model = rank.fit(train, gold, rank.RATES[0], SEEDS[0])
    rates = {arm: rank.RATES[0] for arm in rank.LEARNED}
    predictions, _ = rank.predict(fixture(2), {rank.RATES[0]: model}, rates)
    if set(predictions) != set(rank.ALL_ARMS) or rank.parsed(r"\boxed{\frac{4}{6}}") != "2/3":
        raise ValueError("判等或臂集合错误")
    print("consensus_pilot_v1 CPU 自检通过")


def main(argv=None):
    parser = argparse.ArgumentParser(description="同答解法条件校正，离线四卡首试")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="默认，标准库 CPU 自检")
    mode.add_argument("--run", action="store_true", help="运行四卡首试，规划通过后自动裁决")
    for name, help_text in (("out", "全新运行目录"), ("math", "Hendrycks MATH 完整数据根目录"),
                            ("gsm-test", "GSM8K main test 排重文件"), ("model", "Qwen2.5-7B-Instruct"),
                            ("p0a-plan", "P0a 正式 plan.json"), ("rlvr", "原始 RLVR-MATH parquet"),
                            ("c1-tokenizer", "C1 原始 Qwen2.5-3B-Instruct 分词器目录")):
        parser.add_argument("--" + name, type=Path, help=help_text)
    args = parser.parse_args(argv)
    if args.run:
        if args.out is None:
            parser.error("--run 需要 --out")
        return run_pilot(args)
    if any(value for name, value in vars(args).items() if name not in ("selftest", "run")):
        parser.error("指定正式参数须同时使用 --run")
    selftest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
