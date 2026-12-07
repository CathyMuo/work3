"""Training and evaluation data of the retrieval-smoothing diagnostic: reading and validating the NQ / HotpotQA
training rows, question keys, de-duplication, the S1 sample and the read-only count of the A4 evaluation sets.
Standard library only; pyarrow is imported inside the parquet reader.

Frozen protocol: research/protocols/rspo_diag_v1.md (section 3, rows R1 and R1b; section 4.1).
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from work3.rspo_text import (DATASETS, N_PER_DATASET, ascii_clip, item_key, key_hash, prompt_question, question_key,
                             sha256_hex)

MIN_UNIQUE = 50000
FIELDS = ("id", "question", "golden_answers", "metadata")
EVAL_SETS = (("nq", "test"), ("triviaqa", "test"), ("popqa", "test"), ("hotpotqa", "dev"),
             ("2wikimultihopqa", "dev"), ("musique", "dev"), ("bamboogle", "test"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_row(question, answers):
    """Section 4.1, item 1: (question, stripped non-empty gold answers) or None."""
    if not isinstance(question, str) or not question.strip() or not isinstance(answers, (list, tuple)):
        return None
    golden = [answer.strip() for answer in answers if isinstance(answer, str) and answer.strip()]
    return (question, golden) if golden else None


def dedupe(rows):
    """Drop every row whose question key occurs more than once; returns (unique rows in order, number dropped)."""
    seen = Counter(row["qkey"] for row in rows)
    unique = [row for row in rows if seen[row["qkey"]] == 1]
    return unique, len(rows) - len(unique)


def _sample(row, question, golden):
    """The fields of one valid row (question and answers as extracted, when they come from other parquet columns),
    each cut to 200 characters and ASCII-escaped."""
    shown = {name: row[name] for name in FIELDS if name in row}
    shown.setdefault("question", question)
    shown.setdefault("golden_answers", golden)
    return {name: ascii_clip(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str),
                             200) for name, value in shown.items()}


class _Scan:
    def __init__(self):
        self.lines = self.parse_errors = 0
        self.fields, self.rows, self.samples = Counter(), [], []

    def add(self, row, question, answers):
        for name in FIELDS:
            if name in row:  # the field (or parquet column) is present, whatever its value
                self.fields[name] += 1
        found = valid_row(question, answers)
        if found is None:
            return
        question, golden = found
        self.rows.append({"question": question, "golden": golden, "qkey": question_key(question)})
        if len(self.samples) < 3:
            self.samples.append(_sample(row, question, golden))

    def result(self, path, size, digest):
        unique, dropped = dedupe(self.rows)
        stats = {"path": str(path), "bytes": size, "sha256": digest, "lines": self.lines,
                 "parse_errors": self.parse_errors, "fields": {name: self.fields[name] for name in FIELDS},
                 "valid": len(self.rows), "dup_rows_dropped": dropped, "unique_valid": len(unique),
                 "samples": self.samples}
        return {"rows": self.rows, "stats": stats}


def read_flashrag(path):
    """A FlashRAG jsonl file: the valid rows and the counts of rows R1 / R1b."""
    path = Path(path).resolve()
    scan, digest = _Scan(), hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            scan.lines += 1
            try:
                row = json.loads(raw.decode("utf-8"))
                if not isinstance(row, dict):
                    raise ValueError("not an object")
            except ValueError:  # includes undecodable bytes and invalid JSON
                scan.parse_errors += 1
                continue
            scan.add(row, row.get("question"), row.get("golden_answers"))
    return scan.result(path, path.stat().st_size, digest.hexdigest())


def _parquet_rows(path):
    import pyarrow.parquet as parquet

    for batch in parquet.ParquetFile(str(path)).iter_batches(batch_size=4096):
        yield from batch.to_pylist()


def _parquet_question(row):
    if "question" in row:
        return row["question"]
    try:
        content = row["prompt"][0]["content"]
        marker = "Question: "
        index = content.rfind(marker)
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return content[index + len(marker):].rstrip("\n") if index >= 0 else None


def _parquet_answers(row):
    if "golden_answers" in row:
        return row["golden_answers"]
    try:
        return row["reward_model"]["ground_truth"]["target"]
    except (KeyError, TypeError):
        return None


def read_parquet_train(path, rows=None):
    """A Search-R1 style training parquet split by data_source into nq and hotpotqa. `rows` replaces the pyarrow
    reader in tests (an iterable of dicts)."""
    path = Path(path).resolve()
    scans = {name: _Scan() for name in DATASETS}
    other = 0
    for row in _parquet_rows(path) if rows is None else rows:
        scan = scans.get(row.get("data_source"))
        if scan is None:
            other += 1
            continue
        scan.lines += 1
        scan.add(row, _parquet_question(row), _parquet_answers(row))
    size, digest = (path.stat().st_size, sha256_file(path)) if path.is_file() else (None, None)
    result = {name: scan.result(path, size, digest) for name, scan in scans.items()}
    result["other_data_source_rows"] = other
    return result


def resolve_train(data_root, parquet_paths, min_unique=MIN_UNIQUE, prefer="flashrag"):
    """Rule R1: the FlashRAG training files when both have at least `min_unique` unique valid rows, else the first
    existing parquet file when both of its data sources do, else no source. When both exist, `other` holds the rows of
    the source not chosen (for the cross-check R1x). With `prefer="parquet"` the order is reversed (the Search-R1
    parquet first, FlashRAG when it is absent or short), as the knowledge-randomisation protocol states."""
    flash, stats = {}, {"flashrag": {}, "parquet": None}
    for name in DATASETS:
        path = Path(data_root) / name / "train.jsonl"
        if path.is_file():
            found = read_flashrag(path)
            flash[name], stats["flashrag"][name] = dedupe(found["rows"])[0], found["stats"]
        else:
            stats["flashrag"][name] = {"path": str(path), "missing": True}
    parquet = None
    path = next((Path(item) for item in parquet_paths if item and Path(item).is_file()), None)
    if path is not None:
        try:
            found = read_parquet_train(path)
            parquet = {name: dedupe(found[name]["rows"])[0] for name in DATASETS}
            stats["parquet"] = {name: found[name]["stats"] for name in DATASETS}
        except Exception as error:  # pyarrow missing or an unreadable file: recorded, not fatal here
            stats["parquet"] = {"path": str(path), "error": f"{type(error).__name__}: {error}"[:500]}

    def complete(rows):
        return rows is not None and all(len(rows.get(name, [])) >= min_unique for name in DATASETS)

    if prefer == "parquet":
        source = "parquet" if complete(parquet) else "flashrag" if complete(flash) else None
    elif prefer == "flashrag":
        source = "flashrag" if complete(flash) else "parquet" if complete(parquet) else None
    else:
        raise ValueError(f"prefer must be 'flashrag' or 'parquet', not {prefer!r}")
    rows = flash if source == "flashrag" else parquet if source == "parquet" else {name: [] for name in DATASETS}
    other = parquet if source == "flashrag" else flash if source == "parquet" else None
    return {"source": source, "rows": rows, "stats": stats, "other": other or None}


def sample_s1(rows_by_dataset, n=N_PER_DATASET):
    """Section 4.1, items 3 to 5. Returned in "sample order": NQ first, then HotpotQA, each by its sort key."""
    items = []
    for name in DATASETS:
        chosen = sorted(rows_by_dataset.get(name, []), key=lambda row: key_hash("s1", name, row["qkey"]))[:n]
        for row in chosen:
            items.append({"item": item_key(name, row["qkey"]), "dataset": name, "qkey": row["qkey"],
                          "question": prompt_question(row["question"]), "golden": list(row["golden"]),
                          "order": len(items)})
    if len({entry["item"] for entry in items}) != len(items):
        raise ValueError("item keys are not unique")
    return items


def sample_keys_sha256(items):
    return sha256_hex("".join(f"{entry['item']}\n" for entry in items))


def inventory_eval_sets(data_root):
    """Rule R1b: counts of the A4 evaluation sets; nothing is sampled."""
    result = {}
    for name, split in EVAL_SETS:
        path = Path(data_root) / name / f"{split}.jsonl"
        if not path.is_file():
            result[f"{name}/{split}"] = {"present": False, "path": str(path)}
            continue
        stats = read_flashrag(path)["stats"]
        result[f"{name}/{split}"] = {"present": True, **{key: stats[key] for key in (
            "path", "bytes", "sha256", "lines", "parse_errors", "fields", "valid", "dup_rows_dropped",
            "unique_valid")}}
    return result
