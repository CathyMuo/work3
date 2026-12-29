"""共享 KV 首试。原生 Qasper 训练论文、封存排重和题级答案核分。"""

from collections import Counter
import json
from pathlib import Path
import re
import string

from work3.pilot_common import digest, norm


BOUNDS = {"short": (2048, 6143), "long": (6144, 16384)}
INSTRUCTION = "请根据下面的论文，用英文简短回答文末问题。只输出答案，尽量沿用原文措辞。是非题只答 yes 或 no。"


def _tokens(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def score(text, answers):
    """取多参考中最高的词多重集 F1 和归一化精确匹配，整段预测参与。"""
    if not isinstance(answers, list) or not answers:
        raise ValueError("缺参考答案")
    pred = _tokens(text)
    counts = Counter(pred)
    f1, em = 0.0, 0.0
    for answer in answers:
        gold = _tokens(answer)
        if not gold:
            raise ValueError("参考答案归一化后为空")
        shared = sum((counts & Counter(gold)).values())
        f1 = max(f1, 2 * shared / (len(pred) + len(gold)))
        em = max(em, float(pred == gold))
    return f1, em


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 含同名键")
    return obj


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("原文或标识为空")
    return value.strip()


def _optional_text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("原文或参考字段须为字符串或 null")
    return value.strip()


def _paper_id(value):
    key = norm(_text(value)).removeprefix("arxiv:").strip()
    return _text(re.sub(r"(?<=\d)v\d+$", "", key))


def _question_key(value):
    return _text(" ".join(re.findall(r"\w+", norm(_text(value)))))


def _exclusions(path):
    """只接受题键和清单出处，不打开封存题的答案文件。"""
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    exclusions, report = {}, {}
    for part in ("history", "formal"):
        group = manifest.get(part)
        if not isinstance(group, dict):
            raise ValueError(f"缺 {part} 排重清单")
        source = _text(group.get("source"))
        keys = {}
        for name, fn in (("paper_ids", _paper_id), ("question_ids", norm), ("questions", _question_key)):
            if not isinstance(group.get(name), list):
                raise ValueError(f"缺 {part} 的 {name} 数组")
            keys[name] = {fn(_text(value)) for value in group[name]}
        empty = not any(keys.values())
        if group.get("verified_empty", False) is not empty:
            raise ValueError(f"{part} 排重键与空集核查声明不一致")
        exclusions[part] = keys
        report[part] = {"source_sha256": digest(source), "verified_empty": empty,
                        **{k: len(v) for k, v in keys.items()}}
    return exclusions, report


def _papers(path):
    """JSON 原件按论文号映射。逐行保存或列式转换须保留论文号。"""
    if re.search(r"(?:^|[._-])(dev|val|valid|validation|test)(?:$|[._-])", path.name.lower()):
        raise ValueError("题源文件名带非训练标记")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                yield None, row
    elif suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line, object_pairs_hook=_unique)
                if isinstance(row, dict) and len(row) == 1 and "qas" not in row:
                    yield from row.items()
                else:
                    yield None, row
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if isinstance(data, dict):
            yield from data.items()
        elif isinstance(data, list):
            for row in data:
                yield None, row
        else:
            raise ValueError("原生 JSON 需要论文号映射或论文数组")
    else:
        raise ValueError("需原生 Qasper 训练 JSON、JSONL 或 Parquet")


def _rows(value, fields):
    """兼容原生对象数组与 datasets 导出的同长列数组。"""
    if isinstance(value, dict):
        columns = {name: value[name] for name in fields if name in value}
        if (not columns or not all(isinstance(v, list) for v in columns.values())
                or len({len(v) for v in columns.values()}) != 1):
            raise ValueError("原文、题目或标注列无法对齐")
        return [dict(zip(columns, row)) for row in zip(*columns.values())]
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError("原文、题目或标注结构错误")
    return value


def _references(annotations, counts):
    refs = []
    for row in _rows(annotations, ("answer",)):
        ans = row.get("answer")
        if not isinstance(ans, dict) or type(ans.get("unanswerable")) is not bool:
            raise ValueError("缺原生 answer 或 unanswerable 标志")
        spans = ans.get("extractive_spans")
        if spans is None:
            spans = []
        free = _optional_text(ans.get("free_form_answer"))
        boolean = ans.get("yes_no")
        if not isinstance(spans, list):
            raise ValueError("抽取片段须为数组")
        if boolean is not None and type(boolean) is not bool:
            raise ValueError("是非标注须为布尔或 null")
        spans = [_optional_text(span) for span in spans]
        if "" in spans:
            counts["incomplete_span_annotations"] += 1
            continue
        if sum((ans["unanswerable"], bool(spans), bool(free), boolean is not None)) > 1:
            raise ValueError("同条标注的答案类型冲突")
        if ans["unanswerable"]:
            continue
        if spans:
            value = " ".join(spans)
        elif free:
            value = free
        elif boolean is not None:
            value = "yes" if boolean else "no"
        else:
            continue
        if _tokens(value) and value not in refs:
            refs.append(value)
    return refs


def _article(key, row, counts):
    if not isinstance(row, dict) or row.get("split", "train") != "train":
        raise ValueError("需 train 原生论文记录")
    ids = {_paper_id(x) for x in (key, row.get("paper_id"), row.get("id")) if x is not None}
    if len(ids) != 1:
        raise ValueError("论文 ID 缺失或有冲突")
    paper_id = ids.pop()
    title = _optional_text(row.get("title"))
    abstract = _optional_text(row.get("abstract"))
    body, paragraphs = [], []
    for section in _rows(row.get("full_text"), ("section_name", "paragraphs")):
        name = _optional_text(section.get("section_name"))
        if name:
            body.append(name)
        if not isinstance(section.get("paragraphs"), list):
            raise ValueError("缺原生正文段落数组")
        for para in section["paragraphs"]:
            para = _optional_text(para)
            if not para:
                counts["empty_paragraphs"] += 1
                continue
            body.append(para)
            paragraphs.append(para)
    content = "\n".join([title, abstract, *body]) if title and abstract and paragraphs else None
    questions = []
    for item in _rows(row.get("qas"), ("question_id", "question", "answers", "split")):
        if item.get("split", "train") != "train":
            raise ValueError("题目含非训练标记")
        qid = norm(_text(item.get("question_id")))
        text = _text(item.get("question"))
        refs = _references(item.get("answers"), counts)
        counts["questions"] += 1
        counts["unscorable_questions"] += int(not refs)
        questions.append((qid, _question_key(text), text, refs))
    keys = {("qid", q[0]) for q in questions}
    if len(keys) != len(questions):
        raise ValueError("同篇论文题号重复")
    keys.add(("paper", paper_id))
    if title:
        keys.add(("title", digest(norm(title))))
    if paragraphs:
        keys.add(("body", digest(norm(" ".join(paragraphs)))))
    return paper_id, keys, content, questions


def _prompt_ids(tokenizer, content, question):
    markers = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}
    markers.update(getattr(tokenizer, "all_special_tokens", ()))
    if any(marker in content or marker in question for marker in markers):
        raise ValueError("论文或题面含聊天模板特殊标记")
    prompt = f"{INSTRUCTION}\n\n{content}\n\n问题：{question}\n答案："
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                        add_generation_prompt=True, truncation=False)
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("提示须为未截断的一维词元 ID 数组")
    return ids


def _partition(pool):
    ordered = sorted(pool, key=lambda x: (len(x["ids"]), x["cluster"]))
    n = len(ordered)
    smoke = set()
    for i in range(4):
        group = ordered[i * n // 4:(i + 1) * n // 4]
        if group:
            pick = min(group, key=lambda x: digest("kv-v1/smoke/" + x["cluster"]))
            smoke.add(pick["cluster"])
    remaining = [x for x in ordered if x["cluster"] not in smoke]
    plan = sorted(remaining, key=lambda x: digest("kv-v1/plan/" + x["cluster"]))
    pilot = sorted(plan[16:], key=lambda x: digest("kv-v1/pilot/" + x["cluster"]))
    for row in ordered:
        if row["cluster"] in smoke:
            yield dict(row, split="smoke")
    for row in plan[:16]:
        yield dict(row, split="plan")
    for row in pilot[:128]:
        yield dict(row, split="pilot")


def prepare(config, tokenizer):
    """返回本地记录和可回传的覆盖摘要。缺额留给预检按固定分母判停。"""
    exclusions, sources = _exclusions(Path(config["exclusions"]))
    counts, frequency = Counter(), Counter()
    papers = []
    for key, row in _papers(Path(config["qasper_train"])):
        paper = _article(key, row, counts)
        frequency.update(paper[1])
        papers.append(paper)
    pools = {name: [] for name in BOUNDS}
    used = set()
    for pid, keys, content, qas in sorted(papers, key=lambda p: digest(p[0])):
        if content is None:
            counts["incomplete_papers"] += 1
            continue
        if any(frequency[key] > 1 for key in keys):
            counts["duplicate_papers"] += 1
            continue
        blocked = False
        for part, index in exclusions.items():
            if pid in index["paper_ids"] or any(
                q[0] in index["question_ids"] or q[1] in index["questions"] for q in qas
            ):
                blocked = True
                counts[f"{part}_papers"] += 1
        if blocked:
            continue
        choices = [q for q in qas if q[3] and q[1] not in used]
        if not choices:
            counts["no_unique_answerable_papers"] += 1
            continue
        qid, qkey, text, refs = min(choices, key=lambda q: digest(q[0]))
        ids = _prompt_ids(tokenizer, content, text)
        n = len(ids) - 1
        if not 2048 <= n <= 16384:
            counts["too_short" if n < 2048 else "too_long"] += 1
            continue
        used.add(qkey)
        bucket = "short" if n <= BOUNDS["short"][1] else "long"
        pools[bucket].append(dict(cluster=digest(pid), qid=digest(qid), bucket=bucket,
                                  ids=ids, answers=refs))
    records, coverage = [], {}
    for bucket, pool in pools.items():
        selected = list(_partition(pool))
        lengths = [len(r["ids"]) - 1 for r in selected]
        coverage[bucket] = {"available": len(pool), "selected": len(selected),
                            "min_prefix": min(lengths, default=None),
                            "max_prefix": max(lengths, default=None),
                            "splits": dict(Counter(r["split"] for r in selected))}
        records.extend(selected)
    return records, {"papers": len(papers), "questions": counts.pop("questions", 0),
                     "filters": dict(counts), "exclusions": sources, "coverage": coverage}
