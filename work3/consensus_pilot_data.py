"""MATH 首试离线输入。旧项目已读区从原始计划和发布时的确定性抽样重建。"""

from collections import Counter
import json
import re

from work3 import continual_rlvr_data as c1
from work3 import mv_t1
from work3.consensus_pilot_rank import final_box, parsed
from work3.pilot_common import digest, fingerprint, norm, split_rows

SIZES = (768, 128, 128, 512)
FORMAL_N = 5000
BUDGET_SHA = "d8585b1a5389f98d680728d85a69b2e25e9d9a1340b667bf7eebb7e9cd4bbb8f"
BUNDLE_SHA = "6c2c589d4e69f8272d52e185bcee4ad403d971388b7b8cb7aa6a45ae991c619f"
BUDGET_VERSION = "budget_rlvr_paired_pilot_v1"


def records(path, fields=None):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile
        for batch in ParquetFile(path).iter_batches(columns=fields):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                yield {key: row[key] for key in fields} if fields else row
    elif path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        for row in value if isinstance(value, list) else [value]:
            yield {key: row[key] for key in fields} if fields else row
    else:
        raise ValueError("只接受 Parquet、JSONL 或 JSON")


def required(row, field):
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"缺有效字段 {field}")
    return value.strip()


def partitions(root):
    files = {"train": [], "test": []}
    if not root.is_dir():
        raise FileNotFoundError("缺 Hendrycks MATH 根目录")
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if (not path.is_file() or any(p.startswith(".") for p in rel.parts)
                or path.suffix not in (".parquet", ".jsonl", ".json")):
            continue
        tags = [s for s in files if any(re.fullmatch(s + r"([_.-].*)?", p.lower()) for p in rel.parts)]
        if len(tags) > 1:
            raise ValueError("文件同时带训练和测试标记")
        if tags:
            files[tags[0]].append(path)
    if not files["train"] or not files["test"]:
        raise ValueError("MATH 需完整的 train 及独立 test 题面")
    return files


def training(rows):
    eligible, raw, counts = [], {}, Counter()
    for row in rows:
        text = required(row, "problem")
        solution = required(row, "solution")
        subject = norm(required(row, "type"))
        counts["total"] += 1
        if str(row.get("level", "")).strip().lower() == "level ?":
            counts["unknown_level"] += 1
            continue
        match = re.fullmatch(r"(?:level\s*)?([1-5])", str(row["level"]).strip(), re.I)
        if not match:
            raise ValueError("难度须为 1–5")
        level = match[1]
        raw.setdefault(digest(text)[:16], (text, level))
        _, box = final_box(solution)
        if not box:
            counts["no_last_box"] += 1
            continue
        target = parsed(solution)
        if target is None:
            counts["non_rational"] += 1
            continue
        counts["eligible"] += 1
        counts["separator"] += int("," in box)
        counts["fraction"] += int("/" in target)
        eligible.append(dict(text=text, source="hendrycks_math", stratum=subject + "|" + level,
                             subject=subject, level=level, gold=target))
    return eligible, raw, dict(counts)


def old_p0a(plan, raw):
    """旧提交 1cd44472 的正式阶段每级 200 题。两底座从同一母集同序各取满。"""
    if plan["settings"]["samples"] != 8:
        raise ValueError("需正式 P0a 运行计划")
    problems = plan["problems"]
    counts = Counter(str(row["level"]) for row in problems)
    if counts != {str(i): 200 for i in range(1, 6)} or len({row["id"] for row in problems}) != 1000:
        raise ValueError("P0a 历史计划需五级各 200 个独立题键")
    history = []
    for row in problems:
        text = required(row, "problem")
        if digest(text)[:16] != row["id"] or raw.get(row["id"]) != (text, str(row["level"])):
            raise ValueError("P0a 计划与 MATH 题键不符")
        history.append(text)
    return history


def old_rlvr(parquet, tokenizer_dir):
    """从冻结 parquet 复算 C1、预算面板和 MV-T1 的实际可用题，核历史面板字节。"""
    mv_t1.check_parquet(parquet)
    rows = mv_t1.read_math_rows(parquet)
    tokenizer = c1.load_prompt_tokenizer(tokenizer_dir)
    splits, _, _ = c1.split_rows(rows, "a", tokenizer)
    taken = [case for cases in splits.values() for case in cases]
    groups = {case["group"] for case in taken}
    pool = mv_t1.build_pool(rows)

    def length(case):
        return len(c1.prompt_ids(tokenizer, case))

    ordered = sorted(pool, key=lambda c: digest(BUDGET_VERSION + ":" + c["id"]))
    budget = []
    for case in ordered:
        if case["group"] not in groups and 1 <= length(case) <= c1.PROMPT_BOUND:
            budget.append(case)
        if len(budget) == 256:
            break
    panel = {"protocol": BUDGET_VERSION, "math_revision": c1.REVISIONS["a"], "math_sha256": c1.PARQUET_SHA["a"],
             "excluded_bundle_sha256": BUNDLE_SHA, "tokenizer_sha256": c1.tokenizer_fingerprint(tokenizer_dir),
             "cases": budget}
    if digest(json.dumps(panel, ensure_ascii=False, indent=2) + "\n") != BUDGET_SHA:
        raise ValueError("旧预算面板散列未能由原始 parquet 和 C1 分词器重建")
    mv = mv_t1.eval_set(pool, {"splits": splits}, length, 1000)
    result = []
    suffix = "\n\nSolve the problem and put the exact rational final answer in \\boxed{}."
    for case in taken + budget + mv:
        if not case["prompt"].endswith(suffix):
            raise ValueError("历史模板不匹配")
        result.append(case["prompt"][:-len(suffix)])
    return result, {"c1": len(taken), "budget": len(budget), "mv_t1": len(mv), "budget_sha256": BUDGET_SHA,
                    "c1_tokenizer": panel["tokenizer_sha256"]}


def validate_model(model):
    config = json.loads((model / "config.json").read_text())
    shape = config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")
    if (shape != ("qwen2", 3584, 28) or config.get("eos_token_id") != 151645
            or not list(model.glob("*.safetensors"))):
        raise ValueError("需 Qwen2.5-7B-Instruct 本地完整权重")
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(f"权重目录缺 {name}")
    return {"architecture": list(shape), "model": fingerprint(model),
            "tokenizer": c1.tokenizer_fingerprint(model)}


def load(args, run):
    paths = {name: getattr(args, name) for name in ("math", "gsm_test", "model", "p0a_plan", "rlvr", "c1_tokenizer")}
    missing = [name for name, path in paths.items() if path is None or not path.exists()]
    run.write("assets", {"missing": missing})
    if missing:
        raise FileNotFoundError("缺本地资产 " + ", ".join(missing))
    run.stage("check_math")
    files = partitions(args.math)
    training_rows = (r for path in files["train"] for r in records(path))
    items, raw, coverage = training(training_rows)
    excluded = [required(r, "problem") for path in files["test"] for r in records(path, ["problem"])]
    gsm = [required(r, "question") for r in records(args.gsm_test, ["question"])]
    coverage.update(math_test=len(excluded), gsm_test=len(gsm))
    run.write("coverage", coverage)
    if coverage["total"] != 7500 or len(excluded) != FORMAL_N or len(gsm) != 1319:
        raise ValueError("母集或正式排重题面数不符")
    run.stage("rebuild_history")
    history = old_p0a(json.loads(args.p0a_plan.read_text(encoding="utf-8")), raw)
    old, sources = old_rlvr(args.rlvr, args.c1_tokenizer)
    sources.update(p0a=len(history), p0a_plan=fingerprint(args.p0a_plan), rlvr=fingerprint(args.rlvr))
    run.write("history", sources)
    splits, report = split_rows(items, "consensus", SIZES, history + old, excluded + gsm)
    if any(len(splits[p]) != size for p, size in zip(("fit", "tune", "plan", "judge"), SIZES)):
        raise ValueError("分区计数错误")
    data = {name: digest("\n".join(fingerprint(p)["sha256"] for p in paths)) for name, paths in files.items()}
    data["gsm_test"] = fingerprint(args.gsm_test)
    run.stage("verify_model")
    model_info = validate_model(args.model)
    return splits, {"source": "Hendrycks MATH train", "data": data, "split": report, **model_info}
