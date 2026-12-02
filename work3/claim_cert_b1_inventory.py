"""Read-only inventory of the datasets the plan-B second experiment (claim_cert_b1_v1) will read, and what the
protocol's data rules R1-R7 give on them.

Standard library only, CPU only, no network. Reads dataset files and, when present, the audit export of the first
experiment; writes up to four small files under $WIKI_RSI_ROOT/claim-cert-b1-inventory/ (or, with --dataset-dir,
under claim-cert-b1-inventory-<folder>/) and touches nothing else. The returned bundle is ASCII only (amendment 1):
inventory.json escapes every non-ASCII character, and the readable inventory.md stays local; home regenerates it
from the JSON with --render. Frozen protocol: research/protocols/claim_cert_b1.md. Factory guides:
docs/factory/claim_cert_b1_inventory.md (FEVER) and docs/factory/claim_cert_b1_hover_inventory.md (HoVer).

    # factory: exit 0 on PASS, 1 on FAIL (the bundle is still written), 2 when the input is not a directory
    bash scripts/run_claim_cert_b1_inventory.sh --root /path/to/FlashRAG_datasets
    bash scripts/run_claim_cert_b1_inventory.sh --dataset-dir --backup-labels    # datasets/hover of this repo
    # home: split the returned bundle back into files and verify every checksum; the readable report
    python3 -m work3.claim_cert_diag --unpack return_bundle.txt --out DIR
    python3 -m work3.claim_cert_b1_inventory --render DIR/inventory.json --out inventory.md
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from work3.claim_cert import RUN_ID
from work3.claim_cert_diag import (BUNDLE, BUNDLE_LIMIT, EXIT_FAIL, EXIT_INPUT, EXIT_PASS, atomic_write, bundle_bytes,
                                   canonical_text, repo_revision, sha256)
from work3.wiki_rsi_progress import REPO, progress_root

PROTOCOL = "claim_cert_b1_v1"
RUN_NAME = "claim-cert-b1-inventory"
DEFAULT_DATASETS = ("fever", "boolq", "strategyqa", "triviaqa", "nq", "web_questions", "ambig_qa", "asqa")
DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
SAMPLES, SAMPLE_CHARS, TOP_VALUES = 3, 400, 20
PARSE_LIMIT = 1 << 31       # bytes; a larger .jsonl file is listed but not parsed
ARRAY_LIMIT = 1 << 29       # bytes; a larger .json file is listed but not parsed (it has to be loaded whole)
TREE_LIMIT = 50_000         # files; directory sizes stop counting here
DATA_SUFFIXES = (".jsonl", ".json")
TEXT_KEYS = ("question", "claim", "input", "text", "query")
ID_KEYS = ("id", "qid", "_id", "uid")
LABEL_KEYS = ("golden_answers", "label", "labels", "answer", "answers", "output")
# Amendment 3 (backup testbed HoVer): the source question a claim was built from groups the 50 splits; hops and the
# supporting facts are only described.
GROUP_KEYS = {"hpqa_id": "hpqa"}
HOPS_KEY, FACTS_KEY = "num_hops", "supporting_facts"
BACKUP_FIELDS = ("claim", "uid", "label")   # text, id and label fields of the backup testbed's labelled files
HOVER_DIR = REPO / "datasets" / "hover"     # the official train and dev release files, unchanged (CC BY-SA 4.0)

# Protocol R1: label values after strip + upper-case. Anything else is reported as unregistered.
TRUE_LABELS = frozenset({"SUPPORTS", "SUPPORTED"})
FALSE_LABELS = frozenset({"REFUTES", "REFUTED"})
DROPPED_LABELS = frozenset({"NOT ENOUGH INFO", "NOT_ENOUGH_INFO", "NEI"})
BACKUP_FALSE_LABELS = frozenset({"NOT_SUPPORTED"})  # backup testbed only
# Protocol R3-R7.
RULES = {"formal_min": 8000, "train_only_per_class": 6000, "pilot_per_class": 2000, "pilot_per_class_from_dev": 1500,
         "base_rate_low": 0.30, "base_rate_high": 0.80, "floor_claims": 4000, "floor_per_class": 1000}


# ----------------------------------------------------------------------------- reading files

def kind(value):
    """Short JSON type name; lists name their element types."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, dict):
        return "dict"
    if isinstance(value, list):
        return "list[" + "|".join(sorted({kind(item) for item in value})) + "]"
    return type(value).__name__


def split_name(stem):
    """train / dev / test from a file stem; other stems are kept as they are."""
    lower = stem.lower()
    if "train" in lower:
        return "train"
    if "dev" in lower or "val" in lower:
        return "dev"
    if "test" in lower:
        return "test"
    return lower


def text_value(row):
    for key in TEXT_KEYS:
        if isinstance(row.get(key), str) and row[key].strip():
            return key, row[key]
    return None, ""


def id_value(row):
    for key in ID_KEYS:
        value = row.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return key, str(value).strip()
    return None, None


def label_values(row):
    """(field, values): the answer strings under the first known label field. Lists of strings, KILT-style lists of
    {"answer": ...}, and bare strings, booleans or numbers are all accepted; an empty list means no label."""
    for key in LABEL_KEYS:
        if key not in row:
            continue
        value = row[key]
        found = []
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                item = item.get("answer")
            if isinstance(item, bool):
                found.append(json.dumps(item))
            elif isinstance(item, (int, float)):
                found.append(str(item))
            elif isinstance(item, str) and item.strip():
                found.append(item.strip())
        return key, found
    return None, []


def group_value(row):
    """Group key of a row ('hpqa:<id>'), or None."""
    for key, prefix in GROUP_KEYS.items():
        value = row.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return f"{prefix}:{str(value).strip()}"
    return None


def hops_value(row):
    value = row.get(HOPS_KEY)
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        return int(value)
    return None


def fact_titles(row):
    """Number of distinct page titles among a row's supporting facts ([title, sentence] pairs), or None."""
    facts = row.get(FACTS_KEY)
    if not isinstance(facts, list):
        return None
    return len({item[0] for item in facts if isinstance(item, list) and item and isinstance(item[0], str)})


def size_histogram(counts):
    """{'1': n, '2': n, '3': n, '4': n, '5+': n} over the sizes in a Counter of group -> members."""
    sizes = Counter(min(size, 5) for size in counts.values())
    return {("5+" if size == 5 else str(size)): sizes.get(size, 0) for size in range(1, 6)}


def read_rows(path):
    """(rows, digest, note). rows are (line number, object or None, raw text); None marks a line that is not a JSON
    object. The digest covers the file bytes exactly as stored."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    if path.suffix == ".jsonl":
        if size > PARSE_LIMIT:
            return None, None, f"超过 {PARSE_LIMIT} 字节，未解析"
        rows = []
        with path.open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                digest.update(raw)
                try:
                    text = raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    rows.append((number, None, ""))
                    continue
                if not text:
                    continue
                try:
                    value = json.loads(text)
                except ValueError:
                    value = None
                rows.append((number, value if isinstance(value, dict) else None, text))
        return rows, digest.hexdigest(), None
    if size > ARRAY_LIMIT:
        return None, None, f"超过 {ARRAY_LIMIT} 字节，未解析"
    data = path.read_bytes()
    digest.update(data)
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return [(1, None, "")], digest.hexdigest(), "不是合法的 JSON"
    if not isinstance(value, list):
        return [], digest.hexdigest(), "顶层不是数组，未解析"
    return ([(number, item if isinstance(item, dict) else None, json.dumps(item, ensure_ascii=False))
             for number, item in enumerate(value, 1)], digest.hexdigest(), None)


def scan_file(path):
    """Statistics of one data file and, for the rule resolution, one record per parsed row."""
    stats = {"file": path.name, "split": split_name(path.stem), "bytes": path.stat().st_size}
    rows, digest, note = read_rows(path)
    if note:
        stats["note"] = note
    if rows is None:
        return stats, []
    fields, text_fields, id_fields, label_fields, meta = {}, Counter(), Counter(), Counter(), Counter()
    per_row, first_values, lengths, question_marks = Counter(), Counter(), [], 0
    ids, samples, records, errors, first_error = [], [], [], 0, None
    groups, hops_labels, titles = Counter(), Counter(), Counter()
    for number, row, raw in rows:
        if row is None:
            errors += 1
            first_error = first_error or number
            continue
        for key, value in row.items():
            entry = fields.setdefault(key, {"rows": 0, "types": Counter()})
            entry["rows"] += 1
            entry["types"][kind(value)] += 1
        text_key, text = text_value(row)
        id_key, identifier = id_value(row)
        label_key, labels = label_values(row)
        text_fields[text_key] += 1
        id_fields[id_key] += 1
        label_fields[label_key] += 1
        if isinstance(row.get("metadata"), dict):
            meta.update(row["metadata"].keys())
        lengths.append(len(text))
        question_marks += text.rstrip().endswith("?")
        per_row["0" if not labels else "1" if len(labels) == 1 else "2+"] += 1
        if labels:
            first_values[labels[0]] += 1
        ids.append(identifier)
        if len(samples) < SAMPLES:
            samples.append(raw[:SAMPLE_CHARS])
        group, hops, count = group_value(row), hops_value(row), fact_titles(row)
        if group is not None:
            groups[group] += 1
        if hops is not None:
            hops_labels[(hops, labels[0] if labels else "")] += 1
        if count is not None:
            titles[count] += 1
        records.append({"line": number, "id": identifier, "text": text, "labels": labels, "group": group,
                        "hops": hops})
    parsed = len(records)
    unique_ids = len({identifier for identifier in ids if identifier is not None})
    by_id = parsed > 0 and unique_ids == parsed  # every row has an id and no id repeats
    for record in records:
        record["key"] = f"{path.stem}:{record['id']}" if by_id else f"{path.stem}:#{record['line']}"
        record["split"] = stats["split"]
    ordered = sorted(lengths)
    top = lambda counter: next((key for key, _ in counter.most_common() if key is not None), None)
    stats.update({
        "sha256": digest, "rows": parsed, "parse_errors": errors, "first_error_line": first_error,
        "fields": {key: {"rows": entry["rows"], "types": dict(entry["types"].most_common())}
                   for key, entry in sorted(fields.items())},
        "id_field": top(id_fields), "ids": {"unique": unique_ids, "missing": sum(i is None for i in ids),
                                            "key_source": "id" if by_id else "line"},
        "text_field": top(text_fields),
        "text": {"empty": sum(not length for length in lengths), "min": ordered[0] if ordered else None,
                 "median": ordered[len(ordered) // 2] if ordered else None,
                 "mean": round(sum(ordered) / len(ordered), 1) if ordered else None,
                 "max": ordered[-1] if ordered else None,
                 "ends_with_question_mark": round(question_marks / parsed, 4) if parsed else None},
        "label_field": top(label_fields),
        "labels": {"per_row": dict(sorted(per_row.items())), "distinct_first": len(first_values),
                   "top_first": [[value, count] for value, count in first_values.most_common(TOP_VALUES)]},
        "metadata_fields": dict(meta.most_common()), "samples": samples})
    if groups:
        stats["groups"] = {"field": next(iter(GROUP_KEYS)), "rows": sum(groups.values()), "distinct": len(groups),
                           "sizes": size_histogram(groups)}
    if hops_labels:
        stats["hops"] = {str(hops): {label: count for (value, label), count in sorted(hops_labels.items())
                                     if value == hops}
                         for hops in sorted({value for value, _ in hops_labels})}
    if titles:
        stats["supporting_titles"] = {str(count): titles[count] for count in sorted(titles)}
    return stats, records


def tree_size(path):
    """(bytes, files, truncated) under a directory, without following links."""
    total = files = 0
    for folder, _, names in os.walk(path, followlinks=False):
        for name in names:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                continue
            files += 1
            if files >= TREE_LIMIT:
                return total, files, True
    return total, files, False


def list_root(root):
    """Every entry directly under the dataset root: name, kind, size and the data files inside."""
    entries = []
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        linked = path.is_symlink()
        if path.is_dir():
            # a linked folder is listed with its data files, but its size is not walked
            size, files, truncated = (os.lstat(path).st_size, None, False) if linked else tree_size(path)
            try:
                data = sorted(item.name for item in path.iterdir()
                              if item.is_file() and item.suffix in DATA_SUFFIXES)
            except OSError:
                data = None  # not readable; listed by name only
            entries.append({"name": path.name, "kind": "link" if linked else "dir", "bytes": size, "files": files,
                            "truncated": truncated, "data_files": data})
        else:
            entries.append({"name": path.name, "kind": "link" if linked else "file", "bytes": os.lstat(path).st_size})
    return entries


def scan_dataset(root, name):
    """(report, records) for one dataset directory; a missing directory is reported, not an error."""
    folder = root / name
    if not folder.is_dir():
        return {"name": name, "present": False, "files": []}, []
    files, records = [], []
    for path in sorted(folder.iterdir(), key=lambda item: item.name):
        if path.is_file() and path.suffix in DATA_SUFFIXES:
            stats, rows = scan_file(path)
            files.append(stats)
            records += rows
    others = sorted(item.name + ("/" if item.is_dir() else "") for item in folder.iterdir()
                    if not (item.is_file() and item.suffix in DATA_SUFFIXES))
    return {"name": name, "present": True, "files": files, "other_entries": others}, records


# ----------------------------------------------------------------------------- protocol rules R1-R7

def normalise(text):
    """R2: lower-case, trimmed, whitespace runs collapsed."""
    return " ".join(text.lower().split())


def truth_of(values, backup=False):
    """R1: 'true', 'false', 'dropped' (not enough info), 'unlabelled' (no label) or 'unknown' (anything else)."""
    names = {value.strip().upper() for value in values}
    if not names:
        return "unlabelled"
    if len(names) > 1:
        return "unknown"
    name = next(iter(names))
    if name in TRUE_LABELS:
        return "true"
    if name in FALSE_LABELS or (backup and name in BACKUP_FALSE_LABELS):
        return "false"
    return "dropped" if name in DROPPED_LABELS else "unknown"


def order(tag, key):
    return hashlib.sha256(f"claim_cert_b1:{tag}:{key}".encode("utf-8")).hexdigest()


def pick(rows, tag, count):
    """The first `count` rows in the fixed hash order of the protocol."""
    return sorted(rows, key=lambda row: order(tag, row["key"]))[:max(0, count)]


def without(rows, taken):
    keys = {row["key"] for row in taken}
    return [row for row in rows if row["key"] not in keys]


def describe(rows):
    true = sum(row["truth"] for row in rows)
    return {"claims": len(rows), "true": true, "false": len(rows) - true,
            "true_share": round(true / len(rows), 4) if rows else None,
            "keys_sha256": sha256("\n".join(sorted(row["key"] for row in rows)).encode("utf-8"))}


def resolve(records, rules=RULES, backup=False, with_keys=False):
    """What the frozen data rules give on these records (dicts with split, key, text, labels): the formal set, the
    pre-audit pool and the sealed reserve, as counts and key digests (and the keys themselves with `with_keys`).
    Nothing here is a judgement call; anything the rules do not cover is listed under `issues` and the status
    becomes 'mismatch'."""
    issues, by_split, unknown, labelled, no_text = [], {}, Counter(), [], 0
    for record in records:
        status = truth_of(record["labels"], backup)
        by_split.setdefault(record["split"], Counter())[status] += 1
        if status == "unknown":
            unknown[" | ".join(sorted({value.strip().upper() for value in record["labels"]}))[:80]] += 1
        elif status in ("true", "false") and record["split"] in ("train", "dev"):
            if not normalise(record["text"]):
                no_text += 1
                continue
            labelled.append({"key": record["key"], "split": record["split"], "truth": status == "true",
                             "norm": normalise(record["text"])})
    if unknown:
        issues.append("R1：出现未登记的标签取值 " + "、".join(f"{value}（{count}）" for value, count in
                                                         unknown.most_common(5)))
    if no_text:
        issues.append(f"R2：{no_text} 条带标签的记录没有论断文本")
    # R2: opposite labels on one text drop the text everywhere; duplicates keep the smallest key within a split;
    # a train claim whose text is in dev stays out of every set
    truths = {}
    for row in labelled:
        truths.setdefault(row["norm"], set()).add(row["truth"])
    conflicting = {text for text, values in truths.items() if len(values) > 1}
    kept = {}
    for row in labelled:
        if row["norm"] in conflicting:
            continue
        slot = (row["split"], row["norm"])
        if slot not in kept or row["key"] < kept[slot]["key"]:
            kept[slot] = row
    conflict_rows = sum(row["norm"] in conflicting for row in labelled)
    dev = [row for (split, _), row in kept.items() if split == "dev"]
    dev_texts = {row["norm"] for row in dev}
    train_all = [row for (split, _), row in kept.items() if split == "train"]
    train = [row for row in train_all if row["norm"] not in dev_texts]
    true_of = lambda rows: [row for row in rows if row["truth"]]
    false_of = lambda rows: [row for row in rows if not row["truth"]]
    reserve = []
    if dev and train:
        formal, branch_r3, branch_r4 = list(dev), "dev", "train"
        rest = train
        if len(formal) < rules["formal_min"]:
            extra = pick(rest, "formal", rules["formal_min"] - len(formal))
            formal, rest, branch_r3 = formal + extra, without(rest, extra), "dev+train"
        size = rules["pilot_per_class"]
        pilot = pick(true_of(rest), "pilot", size) + pick(false_of(rest), "pilot", size)
        reserve = without(rest, pilot)
    elif train:
        size = rules["train_only_per_class"]
        formal = pick(true_of(train), "formal", size) + pick(false_of(train), "formal", size)
        rest, branch_r3, branch_r4 = without(train, formal), "train", "train"
        size = rules["pilot_per_class"]
        pilot = pick(true_of(rest), "pilot", size) + pick(false_of(rest), "pilot", size)
        reserve = without(rest, pilot)
    elif dev:
        size = rules["pilot_per_class_from_dev"]
        pilot = pick(true_of(dev), "pilot", size) + pick(false_of(dev), "pilot", size)
        formal, branch_r3, branch_r4 = without(dev, pilot), "dev-minus-pilot", "dev"
    else:
        formal, pilot, branch_r3, branch_r4, size = [], [], None, None, 0
        issues.append("R3：train 与 dev 都没有带标签的论断")
    if branch_r4 and (len(true_of(pilot)) < size or len(false_of(pilot)) < size):
        issues.append(f"R4：预审池不足每类 {size} 条")
    # R6: outside the certifiable base-rate range, downsample the majority class to one half
    before = describe(formal)
    balanced, removed = False, 0
    share = before["true_share"]
    if share is not None and not rules["base_rate_low"] <= share <= rules["base_rate_high"]:
        minority, majority = sorted((true_of(formal), false_of(formal)), key=len)
        removed, balanced = len(majority) - len(minority), True
        formal = minority + pick(majority, "balance", len(minority))
    final = describe(formal)
    size_ok = (final["claims"] >= rules["floor_claims"] and final["true"] >= rules["floor_per_class"]
               and final["false"] >= rules["floor_per_class"])
    if not size_ok:
        issues.append("R7：正式集不满足规模下限")
    from_dev = sum(row["split"] == "dev" for row in formal)
    keys = {"keys": {name: sorted(row["key"] for row in rows) for name, rows in
                     (("formal", formal), ("pilot", pilot), ("reserve", reserve))}} if with_keys else {}
    return {**keys, "protocol": PROTOCOL, "status": "mismatch" if issues else "resolved", "issues": issues,
            "backup_labels": backup, "label_status_by_split": {split: dict(sorted(counts.items()))
                                                             for split, counts in sorted(by_split.items())},
            "r2": {"texts_with_opposite_labels": len(conflicting), "rows_dropped_for_opposite_labels": conflict_rows,
                   "duplicate_rows_dropped": len(labelled) - conflict_rows - len(kept),
                   "train_rows_sharing_text_with_dev": len(train_all) - len(train), "rows_without_text": no_text},
            "r3": {"branch": branch_r3, "from_dev": from_dev, "from_train": len(formal) - from_dev},
            "r4": {"branch": branch_r4, "pilot": describe(pilot)},
            "r5": {"reserve": describe(reserve)},
            "r6": {"true_share_before": share, "balanced": balanced, "rows_removed": removed},
            "r7": {"size_ok": size_ok},
            "formal": final, "rules": dict(rules)}


def backup_issues(dataset):
    """Amendment 3, backup testbed: exactly one labelled train file and one labelled dev file, whose claim, key and
    label fields are claim, uid and label. Returns the problems found (each makes the resolution a mismatch)."""
    labelled = [stats for stats in dataset.get("files", [])
                if "rows" in stats and any(size != "0" for size in stats["labels"]["per_row"])]
    issues = []
    for split in ("train", "dev"):
        found = sum(stats["split"] == split for stats in labelled)
        if found != 1:
            issues.append(f"备选测试台：带标签的 {split} 文件有 {found} 个，应为 1 个")
    for stats in labelled:
        fields = (stats["text_field"], stats["id_field"], stats["label_field"])
        if fields != BACKUP_FIELDS:
            issues.append(f"备选测试台：{stats['file']} 的论断、键、标签字段为 {'、'.join(map(str, fields))}，"
                          f"应为 {'、'.join(BACKUP_FIELDS)}")
    return issues


def testbed_facts(records, keys, backup=False):
    """Counts about groups (amendment 3) and hops: overlaps of ids and groups between splits; within the resolved
    sets, how the formal set's claims form groups and how many groups the sets share. Counts only, no keys."""
    ids, groups = {}, {}
    for record in records:
        if record["id"] is not None:
            ids.setdefault(record["split"], set()).add(record["id"])
        if record.get("group"):
            groups.setdefault(record["split"], set()).add(record["group"])
    splits = sorted(set(ids) | set(groups))
    facts = {"overlap_between_splits": {
        f"{first}|{second}": {"ids": len(ids.get(first, set()) & ids.get(second, set())),
                              "groups": len(groups.get(first, set()) & groups.get(second, set()))}
        for index, first in enumerate(splits) for second in splits[index + 1:]}}
    if not keys:
        return facts
    by_key = {record["key"]: record for record in records}
    sets = {name: [by_key[key] for key in keys[name]] for name in ("formal", "pilot", "reserve")}
    truth = lambda record: truth_of(record["labels"], backup) == "true"
    members = Counter(record.get("group") or record["key"] for record in sets["formal"])
    truths = {}
    for record in sets["formal"]:
        truths.setdefault(record.get("group") or record["key"], set()).add(truth(record))
    named = {name: {record["group"] for record in rows if record.get("group")} for name, rows in sets.items()}
    hops = Counter((record["hops"], truth(record)) for record in sets["formal"] if record.get("hops") is not None)
    facts["formal"] = {"claims": len(sets["formal"]),
                       "claims_with_group": sum(bool(record.get("group")) for record in sets["formal"]),
                       "split_units": len(members), "unit_sizes": size_histogram(members),
                       "units_with_both_labels": sum(len(values) > 1 for values in truths.values()),
                       "hops_by_truth": {str(value): {"true": hops.get((value, True), 0),
                                                      "false": hops.get((value, False), 0)}
                                         for value in sorted({value for value, _ in hops})}}
    facts["groups_shared"] = {"formal|pilot": len(named["formal"] & named["pilot"]),
                              "formal|reserve": len(named["formal"] & named["reserve"]),
                              "pilot|reserve": len(named["pilot"] & named["reserve"])}
    return facts


# ----------------------------------------------------------------------------- audit export of the first experiment

ITEM_HEADING = re.compile(r"^## 第 (\d+) 条\s*$")


def audit_items(data):
    """One checksum line per item of an audit.md, so a pasted copy can be compared item by item. Item 0 is the text
    before the first heading; the blocks concatenate back to the file."""
    blocks, current, number = [], [], 0
    for line in data.decode("utf-8").splitlines(keepends=True):
        match = ITEM_HEADING.match(line.rstrip("\r\n"))
        if match:
            blocks.append((number, "".join(current)))
            current, number = [], int(match.group(1))
        current.append(line)
    blocks.append((number, "".join(current)))
    rows = [{"item": "file", "bytes": len(data), "lines": data.count(b"\n"), "sha256": sha256(data),
             "canonical_sha256": sha256(canonical_text("audit.md", data).encode("utf-8"))}]
    for item, text in blocks:
        raw = text.encode("utf-8")
        rows.append({"item": item, "bytes": len(raw), "lines": text.count("\n"), "sha256_16": sha256(raw)[:16],
                     "canonical_16": sha256(canonical_text("audit.md", raw).encode("utf-8"))[:16]})
    return rows


# ----------------------------------------------------------------------------- report and bundle

def size_text(count):
    for unit, scale in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if count >= scale:
            return f"{count / scale:.1f}{unit}"
    return str(count)


STATUS_NAMES = {"true": "真", "false": "假", "dropped": "证据不足（剔除）", "unlabelled": "无标签", "unknown": "未登记"}


def counts_text(counts, names=None):
    return "、".join(f"{(names or {}).get(key, key)} {value}" for key, value in counts.items())


def report(result):
    """The inventory as a short Markdown text."""
    listed = result["meta"].get("listed")
    where = f"数据目录 {listed} 下" if listed else "数据集根目录下"
    lines = [f"# 数据清点（{PROTOCOL}）", "", f"{where}共 {len(result['root'])} 项。", "",
             "| 名称 | 类型 | 体积 | 文件数 | 数据文件 |", "| --- | --- | --- | --- | --- |"]
    for entry in result["root"]:
        files = "" if entry.get("files") is None else f"{entry['files']}{'+' if entry.get('truncated') else ''}"
        data = "不可读" if entry.get("data_files", []) is None else "、".join(entry.get("data_files", []))
        lines.append(f"| {entry['name']} | {entry['kind']} | {size_text(entry['bytes'])} | {files} | {data} |")
    for dataset in result["datasets"]:
        lines += ["", f"## {dataset['name']}", ""]
        if not dataset["present"]:
            lines.append("目录不存在。")
            continue
        if dataset.get("other_entries"):
            lines += ["其他条目：" + "、".join(dataset["other_entries"]), ""]
        lines += ["| 文件 | 划分 | 行数 | 解析失败 | 字段 | 论断或问题字段 | 以问号结尾 | 标签字段 | 每行标签数 | 标签取值（前几项） |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for stats in dataset["files"]:
            if "rows" not in stats:
                lines.append(f"| {stats['file']} | {stats['split']} | — | — | {stats.get('note', '')} | | | | | |")
                continue
            values = "、".join(f"{value}（{count}）" for value, count in stats["labels"]["top_first"][:6])
            per_row = "、".join(f"{key} 个的 {value} 行" for key, value in stats["labels"]["per_row"].items())
            lines.append(
                f"| {stats['file']} | {stats['split']} | {stats['rows']} | {stats['parse_errors']} | "
                f"{'、'.join(stats['fields'])} | {stats['text_field']} | {stats['text']['ends_with_question_mark']} | "
                f"{stats['label_field']} | {per_row} | {values}；共 {stats['labels']['distinct_first']} 种 |")
        for stats in dataset["files"]:
            if stats.get("metadata_fields"):
                lines.append(f"- metadata 字段（{stats['file']}）：{counts_text(stats['metadata_fields'])}")
            if stats.get("groups"):
                groups = stats["groups"]
                lines.append(f"- 组（{stats['file']}，字段 {groups['field']}）：{groups['rows']} 行，"
                             f"{groups['distinct']} 组；组大小 {counts_text(groups['sizes'])}")
            if stats.get("hops"):
                lines.append(f"- 跳数 × 标签（{stats['file']}）：" + "；".join(
                    f"{hops} 跳：{counts_text(labels)}" for hops, labels in stats["hops"].items()))
            if stats.get("supporting_titles"):
                lines.append(f"- 支持事实的不同标题数（{stats['file']}）：{counts_text(stats['supporting_titles'])}")
            for sample in stats.get("samples", []):
                lines.append(f"- 样例（{stats['file']}）：`{sample}`")
    resolved = result.get("resolution")
    if resolved:
        formal, pilot, reserve = resolved["formal"], resolved["r4"]["pilot"], resolved["r5"]["reserve"]
        by_split = "；".join(f"{split}：{counts_text(counts, STATUS_NAMES)}"
                            for split, counts in resolved["label_status_by_split"].items())
        dedup = resolved["r2"]
        lines += ["", f"## 按协议 R1–R7 取值（{result['resolve']}）", "",
                  f"状态：{'已按规则取值' if resolved['status'] == 'resolved' else '清点不符'}",
                  *[f"- {issue}" for issue in resolved["issues"]], "",
                  "| 项目 | 结果 |", "| --- | --- |",
                  f"| R1 各划分的标签 | {by_split} |",
                  f"| R2 去重 | 标签相反的文本 {dedup['texts_with_opposite_labels']} 个，剔除 "
                  f"{dedup['rows_dropped_for_opposite_labels']} 行；划分内重复 {dedup['duplicate_rows_dropped']} 行；"
                  f"train 中与 dev 同文 {dedup['train_rows_sharing_text_with_dev']} 行；"
                  f"无论断文本 {dedup['rows_without_text']} 行 |",
                  f"| R3 正式集 | 分支 {resolved['r3']['branch']}；{formal['claims']} 条，真 {formal['true']}、"
                  f"假 {formal['false']}，真论断占比 {formal['true_share']}；来自 dev {resolved['r3']['from_dev']}、"
                  f"来自 train {resolved['r3']['from_train']} |",
                  f"| R4 预审池 | 分支 {resolved['r4']['branch']}；真 {pilot['true']}、假 {pilot['false']} |",
                  f"| R5 储备集 | {reserve['claims']} 条，真 {reserve['true']}、假 {reserve['false']} |",
                  f"| R6 基线正确率 | 调整前 {resolved['r6']['true_share_before']}；"
                  f"{'已下采样' if resolved['r6']['balanced'] else '不调整'} |",
                  f"| R7 规模下限 | {'满足' if resolved['r7']['size_ok'] else '不满足'} |"]
    facts = result.get("testbed")
    if facts:
        lines += ["", "## 组与跳数（修订 3）", ""]
        lines += [f"- {pair} 之间重叠：id {value['ids']} 个，组 {value['groups']} 个"
                  for pair, value in facts["overlap_between_splits"].items()]
        if "formal" in facts:
            formal = facts["formal"]
            lines += [f"- 正式集 {formal['claims']} 条，其中带组键 {formal['claims_with_group']} 条；划分单位 "
                      f"{formal['split_units']} 个，大小 {counts_text(formal['unit_sizes'])}；真假都有的单位 "
                      f"{formal['units_with_both_labels']} 个",
                      "- 正式集跳数 × 真假：" + ("；".join(f"{hops} 跳 真 {value['true']}、假 {value['false']}"
                                                   for hops, value in formal["hops_by_truth"].items()) or "无"),
                      "- 集合之间共有的组：" + counts_text(facts["groups_shared"])]
    audit = result.get("audit")
    if audit:
        lines += ["", "## 首个实验盲审导出的逐条校验值", "",
                  f"`{audit['run']}/audit/audit.md`：" + (f"{audit['items']} 个条目，见 audit_items.jsonl。"
                                                        if audit["present"] else "文件不存在，已跳过。")]
    return "\n".join(lines) + "\n"


def run_inventory(root, out_dir, datasets=DEFAULT_DATASETS, resolve_name="fever", backup=False, audit_md=None,
                  audit_run=None, run_name=RUN_NAME, listing=None):
    """Scan, resolve and bundle. Writes inventory.json, inventory.md (local only), return_bundle.txt and, when the
    audit export is present, audit_items.jsonl under out_dir; every bundled section is ASCII. `listing` is the
    directory whose entries are listed (default: root). Returns (final line, exit code)."""
    started = monotonic()
    root, out_dir = Path(root), Path(out_dir)
    listing = Path(listing) if listing is not None else root
    names = list(dict.fromkeys(list(datasets) + [resolve_name]))
    reports, records = [], {}
    for name in names:
        entry, rows = scan_dataset(root, name)
        reports.append(entry)
        records[name] = rows
    resolution, keys = None, None
    if records[resolve_name]:
        resolution = resolve(records[resolve_name], backup=backup, with_keys=True)
        keys = resolution.pop("keys")
        if backup:
            extra = backup_issues(next(entry for entry in reports if entry["name"] == resolve_name))
            if extra:
                resolution["issues"] += extra
                resolution["status"] = "mismatch"
    meta = {"run": run_name, "protocol": PROTOCOL, "repo_revision": repo_revision(), "root_name": root.name,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if listing != root:
        meta["listed"] = listing.name
    result = {"meta": meta, "root": list_root(listing), "datasets": reports, "resolve": resolve_name,
              "resolution": resolution}
    if any(row.get("group") or row.get("hops") is not None for row in records[resolve_name]):
        result["testbed"] = testbed_facts(records[resolve_name], keys, backup)
    sections = []
    if audit_run is not None:
        present = audit_md is not None and Path(audit_md).is_file()
        rows = audit_items(Path(audit_md).read_bytes()) if present else []
        result["audit"] = {"run": audit_run, "present": present, "items": max(0, len(rows) - 2)}
        if present:
            sections.append(("audit_items.jsonl", "".join(json.dumps(row, ensure_ascii=True) + "\n"
                                                           for row in rows).encode("ascii")))
    scanned = [stats for entry in reports for stats in entry["files"]]
    checks = {"root_listed": bool(result["root"]),
              "resolve_dataset_found": any(entry["name"] == resolve_name and entry["present"] and entry["files"]
                                           for entry in reports),
              "files_parsed": all(stats.get("parse_errors", 0) == 0 and "note" not in stats for stats in scanned)}

    def assemble(within_limit):
        final = {**checks, "bundle_within_limit": within_limit}
        verdict = "PASS" if all(final.values()) else "FAIL"
        body = {**result, "checks": final, "verdict": verdict}
        files = [("inventory.json", (json.dumps(body, ensure_ascii=True, indent=2) + "\n").encode("ascii"))] + sections
        header = {"run": run_name, "protocol": PROTOCOL, "repo_revision": meta["repo_revision"] or "unknown",
                  "created_utc": meta["created_utc"], "verdict": verdict, "checks": json.dumps(final),
                  "sections": json.dumps([name for name, _ in files])}
        return final, verdict, body, files, bundle_bytes(header, files)

    final, verdict, body, files, bundle = assemble(True)
    if len(bundle) > BUNDLE_LIMIT:  # the flag only lengthens the bundle, so the second pass stays over the limit
        final, verdict, body, files, bundle = assemble(False)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files:
        atomic_write(out_dir / name, data)
    atomic_write(out_dir / "inventory.md", report(body).encode("utf-8"))  # readable copy; not in the bundle
    atomic_write(out_dir / BUNDLE, bundle)
    line = {"verdict": verdict, "checks": final,
            "resolution": resolution["status"] if resolution else None, "bundle": str(out_dir / BUNDLE),
            "bundle_bytes": len(bundle), "bundle_sha256": sha256(bundle), "seconds": round(monotonic() - started, 1)}
    return line, EXIT_PASS if verdict == "PASS" else EXIT_FAIL


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="directory that holds one folder per dataset")
    source.add_argument("--dataset-dir", type=Path, nargs="?", const=HOVER_DIR,
                        help="one dataset folder given by path (backup testbed; without a path: datasets/hover of "
                             "this repository): only it is listed, scanned and resolved; output goes to "
                             "$WIKI_RSI_ROOT/claim-cert-b1-inventory-<folder name>")
    source.add_argument("--render", type=Path, help="home: write the readable report of a returned inventory.json")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS), help="comma-separated folders to scan")
    parser.add_argument("--resolve", default="fever", help="the folder the protocol rules R1-R7 are applied to")
    parser.add_argument("--backup-labels", action="store_true",
                        help="also read NOT_SUPPORTED as false and check the backup testbed's files (HoVer)")
    parser.add_argument("--audit-run", help="first-experiment run whose audit.md gets per-item checksums; 'none' skips "
                                            "it (default: claim-cert-run-j1 with --root, none with --dataset-dir)")
    parser.add_argument("--out", type=Path, help=f"output directory (default: $WIKI_RSI_ROOT/{RUN_NAME}[-<folder>]); "
                                                 "with --render, the Markdown file to write")
    args = parser.parse_args(argv)
    if args.render is not None:
        if args.out is None:
            parser.error("--render takes --out")
        args.out.write_text(report(json.loads(args.render.read_text(encoding="utf-8"))), encoding="utf-8")
        print(json.dumps({"written": str(args.out)}), flush=True)
        return EXIT_PASS
    run_name, root, listing = RUN_NAME, args.root, None
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    if args.dataset_dir is not None:
        folder = args.dataset_dir.resolve()
        if not DATASET_NAME.fullmatch(folder.name):
            parser.error("the --dataset-dir folder name may hold letters, digits, dot, dash and underscore only")
        run_name, root, listing = f"{RUN_NAME}-{folder.name}", folder.parent, folder
        names, args.resolve = [folder.name], folder.name
    if not names or any(not DATASET_NAME.fullmatch(name) for name in names + [args.resolve]):
        parser.error("--datasets and --resolve take folder names (letters, digits, dot, dash, underscore)")
    audit_name = args.audit_run or ("none" if args.dataset_dir is not None else "claim-cert-run-j1")
    audit_run, audit_md = None, None
    if audit_name != "none":
        if not RUN_ID.fullmatch(audit_name):
            parser.error("--audit-run must be claim-cert-<name> or 'none'")
        audit_run, audit_md = audit_name, progress_root() / audit_name / "audit" / "audit.md"
    given = args.dataset_dir if args.dataset_dir is not None else args.root
    if not given.is_dir():
        option = "--dataset-dir" if args.dataset_dir is not None else "--root"
        print(f"claim_cert_b1_inventory: {option} {given} is not a directory", file=sys.stderr)
        return EXIT_INPUT
    line, code = run_inventory(root, args.out or progress_root() / run_name, names, args.resolve,
                               args.backup_labels, audit_md, audit_run, run_name, listing)
    print(json.dumps(line, ensure_ascii=False), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
