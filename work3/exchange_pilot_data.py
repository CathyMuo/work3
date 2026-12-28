"""首试只从 FlashRAG TriviaQA train 取数，独立正式集只读排重键。"""
import html
import json
from pathlib import Path

from work3 import jia_g0
from work3.pilot_common import fingerprint, norm, split_rows

SIZES = (4096, 512, 512, 2048)
# 首次清点的文件身份。旧 NQ 和 HotpotQA 训练母集全部保守标作历史。
IDENTITY = {
    "triviaqa/train": "5790963942305e78c6927fed8e6aa38e5a2bb9beb27b583ce811adb7faffa8e4",
    "triviaqa/dev": "3d787844fe0faed97ba4f75e0abd1d6f5c2d5231672f3c673d5e3a5d5b55fd15",
    "triviaqa/test": "8f0891dece17a6a6472c87bf0e8c555c80673853d8dc7780be4d47158ec85290",
    "web_questions/test": "50ce2bf77ef8713f955171dd16e0af002935a9fecd9d40d5ec965695365e658f",
    **jia_g0.V1_DATA_SHA256,
}
FORMAL = ("web_questions/test", "curatedtrec/test")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            require(isinstance(row, dict), "需要逐行 JSON 对象")
            yield row


def canonical(question):
    require(isinstance(question, str), "题面类型异常")
    text = norm(html.unescape(question)).rstrip("?").strip()
    require(text and "<|" not in question, "题面为空或含对话标记")
    return text


def read_train(path):
    rows, ids = [], set()
    for r in records(path):
        qid, q, gold = r["id"], r["question"], r["golden_answers"]
        require(isinstance(qid, str) and qid.strip() and qid not in ids, "训练编号缺失或重复")
        ids.add(qid)
        require(isinstance(gold, list) and all(isinstance(a, str) for a in gold), "训练标签格式异常")
        gold = [a.strip() for a in gold if a.strip()]
        require(gold, "训练答案为空")
        rows.append({"text": canonical(q), "question": q, "source": "triviaqa", "gold": gold})
    return rows


def load_inputs(args, run):
    hashes, sizes, history, excluded = {}, {}, [], []
    for name in [*IDENTITY, "curatedtrec/test"]:
        path = args.data_root / (name + ".jsonl")
        hashes[name] = fingerprint(path)
        if name in IDENTITY:
            require(hashes[name]["sha256"] == IDENTITY[name], f"{name} 与清点文件身份不符")
        if name == "triviaqa/train":
            rows = read_train(path)
            require(len(rows) == 78785, "训练行数不符")
        else:
            questions = {canonical(r["question"]) for r in records(path)}
            sizes[name] = len(questions)
            require(questions, f"{name} 排重键为空")
            if name in jia_g0.V1_DATA_SHA256:
                history.extend(sorted(questions))
            else:
                excluded.extend(sorted(questions))
    for i, path in enumerate(args.history):
        hashes[f"extra_history_{i}"] = fingerprint(path)
        extra = [canonical(r["question"]) for r in records(path)]
        require(extra, "附加旧题清单为空")
        history.extend(extra)
    run.write("inputs", hashes)
    splits, report = split_rows(rows, "exchange", SIZES, history, excluded)
    report.update(unique_external=sizes, source="triviaqa/train")
    # 两集等权的等效题数。正式需重核可评题、跨集相关与实测方差。
    formal_n = int(4 / sum(1 / sizes[k] for k in FORMAL))
    return splits, report, formal_n
