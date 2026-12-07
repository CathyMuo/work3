"""Questions, training tables and the training-script template of the knowledge-randomisation experiment (kr_h1_v2.1).
The sampling and the template rules use the standard library only; pyarrow is imported inside the table readers and
writers (run under the training environment).

    python3 -m work3.kr_data tables --run-dir DIR --data-root DIR ...   (training environment)
    python3 -m work3.kr_data ra-filter --run-dir DIR ...                (inference environment, GPU)
    python3 -m work3.kr_data lens-texts --run-dir DIR                   (training environment; before the vocabulary)

Frozen protocol: research/protocols/kr_h1_v2.1.md (sections 2.2 and 3.2 to 3.4, 3.8).
"""

import copy
import json
import re
from pathlib import Path

from work3.kr_lens import key_hash, world_seed
from work3.rspo_data import dedupe, read_flashrag
from work3.rspo_text import item_key, prompt_question

G1_SETS = (("nq", "test"), ("triviaqa", "test"), ("popqa", "test"), ("hotpotqa", "dev"),
           ("2wikimultihopqa", "dev"), ("musique", "dev"))
BAMBOOGLE = ("bamboogle", "test")
N_PER_SET = 500
BAMBOOGLE_ROWS = 125
TRAIN_SETS = ("nq", "hotpotqa")
TRAIN_EXTRA = 2000
STEPS_PER_ARM = 100
VAL_ROWS = 256
KR_FIELDS = ("kr_lens", "kr_seed")
TRAIN_PREFER = "parquet"  # protocol 3.3: the Search-R1 train.parquet first, the FlashRAG files when it is not usable
EVAL_WORLDS = 3  # worlds 0 to 2 of the development set
LENS_ITEMS_FILE = "lens_items.jsonl"
LENS_TEXTS_FILE = "lens_texts.json"
SOURCE_PREFIX = "searchR1_"  # the data_source names of the upstream test.parquet carry this prefix


class DataError(ValueError):
    """A data condition failed; `code` is the failure reason code."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


# ----------------------------------------------------------------------------- evaluation sets

def read_set(data_root, name, split):
    """Valid, de-duplicated rows of one FlashRAG file: [{"question", "golden", "qkey"}], plus its read statistics."""
    path = Path(data_root) / name / f"{split}.jsonl"
    if not path.is_file():
        raise DataError(f"MISSING_{name.upper()}", f"{path} does not exist")
    found = read_flashrag(path)
    return dedupe(found["rows"])[0], found["stats"]


def _pick(rows_by_set, stage, taken=frozenset(), n=N_PER_SET):
    items = []
    for name, rows in rows_by_set:
        chosen = [row for row in rows if item_key(name, row["qkey"]) not in taken]
        chosen.sort(key=lambda row: key_hash(stage, name, row["qkey"]))
        for row in chosen[:n]:
            items.append({"item": item_key(name, row["qkey"]), "dataset": name, "qkey": row["qkey"],
                          "question": prompt_question(row["question"]), "golden": list(row["golden"]),
                          "order": len(items)})
    return items


def sample_g1(sets):
    """sets: [(name, rows)] of the six G-H1-1 sets. The first 500 rows of each by the g1 key, in sample order."""
    return _pick(sets, "g1")


def sample_dev(sets, bamboogle_rows, g1_items):
    """The G-H1-2 development set: 500 per set by the g2 key skipping the G-H1-1 questions, then all of Bamboogle."""
    taken = frozenset(entry["item"] for entry in g1_items)
    items = _pick(sets, "g2", taken)
    for row in sorted(bamboogle_rows, key=lambda row: key_hash("g2", "bamboogle", row["qkey"])):
        items.append({"item": item_key("bamboogle", row["qkey"]), "dataset": "bamboogle", "qkey": row["qkey"],
                      "question": prompt_question(row["question"]), "golden": list(row["golden"]),
                      "order": len(items)})
    return items


def mark_name_answers(items, vocab):
    """Adds "name_answer": some gold alias contains a vocabulary word."""
    for entry in items:
        entry["name_answer"] = any(vocab.has_name_word(alias) for alias in entry["golden"])
    return items


def keys_sha256(items):
    from work3.rspo_text import sha256_hex

    return sha256_hex("".join(f"{entry['item']}\n" for entry in items))


def write_items(path, items):
    Path(path).write_text("".join(json.dumps(entry, ensure_ascii=True) + "\n" for entry in items), encoding="ascii")


def read_items(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="ascii").splitlines() if line]


# ----------------------------------------------------------------------------- training rows

def n_train(batch_size):
    return STEPS_PER_ARM * batch_size + TRAIN_EXTRA


def select_train(rows_by_set, batch_size):
    """The first N_train rows of the union of the training sets by the train key. rows_by_set: {name: rows}.
    Returns [{"dataset", "question", "golden", "qkey", "item", "rank"}]."""
    pool = []
    for name in TRAIN_SETS:
        for row in rows_by_set.get(name, []):
            pool.append((key_hash("train", name, row["qkey"]), name, row))
    pool.sort(key=lambda entry: entry[0])
    need = n_train(batch_size)
    if len(pool) < need:
        raise DataError("MISSING_TRAIN", f"{len(pool)} unique training rows, {need} needed")
    return [{"dataset": name, "question": prompt_question(row["question"]), "golden": list(row["golden"]),
             "qkey": row["qkey"], "item": item_key(name, row["qkey"]), "rank": rank}
            for rank, (_, name, row) in enumerate(pool[:need])]


def resolve_kr_train(data_root, parquet_path, min_unique=None):
    """The training source of the experiment (protocol 3.3): the Search-R1 parquet when it holds both sets, else the
    FlashRAG files. Used by S0, by the lensed-text sampling before VOCAB and by PREP, so that all three agree."""
    from work3 import rspo_data

    return rspo_data.resolve_train(data_root, [parquet_path], rspo_data.MIN_UNIQUE if min_unique is None
                                   else min_unique, prefer=TRAIN_PREFER)


def lens_item_rows(g1_items, dev_items, train_rows):
    """The questions and gold answers that go through a lens, as the lens sees them: the G-H1-1 sample, the G-H1-2
    development set and the training rows (all of them: the renamed half is the even ranks, but the other half is
    cheap to include and keeps the rule independent of the assignment). Pure."""
    rows = [{"stage": "g1", "item": entry["item"], "question": entry["question"], "golden": list(entry["golden"])}
            for entry in g1_items]
    rows += [{"stage": "g2eval", "item": entry["item"], "question": entry["question"],
              "golden": list(entry["golden"])} for entry in dev_items]
    rows += [{"stage": "train", "item": entry["item"], "question": entry["question"],
              "golden": list(entry["golden"])} for entry in train_rows]
    return rows


def lens_texts_record(g1_items, dev_items, train_rows, source, items_sha256):
    """What inputs.json keeps about the three samples: their key hashes, sizes, the training source and the digest of
    the lens_items file. PREP draws the samples again and must reproduce every field."""
    return {"g1": {"keys_sha256": keys_sha256(g1_items), "n": len(g1_items)},
            "g2eval": {"keys_sha256": keys_sha256(dev_items), "n": len(dev_items)},
            "train": {"keys_sha256": keys_sha256(train_rows), "n": len(train_rows), "source": source},
            "items_sha256": items_sha256}


def kr_assignment(rows, lens_kind, vocab):
    """The KR table: rows of even rank are renamed under the main lens (question and every gold alias), the others keep
    `kr_lens = none`. Returns rows with "question", "golden", "kr_lens", "kr_seed"."""
    from work3.kr_lens import Lens

    out = []
    for row in rows:
        entry = dict(row, kr_lens="none", kr_seed="")
        if row["rank"] % 2 == 0:
            seed = world_seed("train", row["item"], 0)
            lens = Lens(vocab, lens_kind, seed)
            entry.update(question=lens.rename(row["question"]), golden=lens.rename_all(row["golden"]),
                         kr_lens=lens_kind, kr_seed=seed)
        out.append(entry)
    return out


def grpo_assignment(rows):
    return [dict(row, kr_lens="none", kr_seed="") for row in rows]


def ra_filter(rows, closed_book_hits, limit=None):
    """Drops the rows the starting model answers correctly without tools; keeps the order. Returns (rows, report)."""
    kept = [row for row in rows if not closed_book_hits.get(row["item"])]
    if limit is not None:
        kept = kept[:limit]
    return kept, {"candidates": len(rows), "removed": len(rows) - len([r for r in rows
                                                                       if not closed_book_hits.get(r["item"])]),
                  "kept": len(kept), "short_of_target": max(0, (limit or len(rows)) - len(kept))}


# ----------------------------------------------------------------------------- parquet rows of the training chain

def find_question_answers(row):
    """(question text, answers) found in a row of the upstream data format. The question is the single string of the
    prompt that holds it; the answers are the gold list kept under reward_model. Raises when neither is found."""
    answers = None
    reward = row.get("reward_model") or {}
    truth = reward.get("ground_truth") if isinstance(reward, dict) else None
    if isinstance(truth, dict) and "target" in truth:
        truth = truth["target"]
    if isinstance(truth, str):
        answers = [truth]
    elif isinstance(truth, (list, tuple)) and truth and all(isinstance(value, str) for value in truth):
        answers = list(truth)
    question = None
    extra = row.get("extra_info") or {}
    if isinstance(extra, dict) and isinstance(extra.get("question"), str):
        question = extra["question"]
    if question is None:
        for message in row.get("prompt") or []:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str) and "Question: " in content:
                question = content[content.rfind("Question: ") + len("Question: "):].rstrip("\n")
            elif isinstance(content, str) and message.get("role") == "user" and question is None:
                question = content
    if question is None or answers is None:
        raise DataError("TEMPLATE_PARITY_FAIL", "cannot locate the question and the gold answers in a data row")
    return question, answers


def _substitute(value, old_question, new_question, old_answers, new_answers):
    if isinstance(value, str):
        if value == old_question:
            return new_question
        if old_question in value:
            return value.replace(old_question, new_question)
        if len(old_answers) == 1 and value == old_answers[0]:
            return new_answers[0] if new_answers else value
        return value
    if isinstance(value, (list, tuple)):
        if list(value) == list(old_answers):
            return list(new_answers)
        return [_substitute(item, old_question, new_question, old_answers, new_answers) for item in value]
    if isinstance(value, dict):
        return {key: _substitute(item, old_question, new_question, old_answers, new_answers)
                for key, item in value.items()}
    return value


def build_row(template, question, answers, kr_lens="none", kr_seed="", index=None):
    """A data row in the upstream format from a template row of the same data source: question and answers replaced
    wherever they occur, the two lens fields added to the search tool's create_kwargs."""
    old_question, old_answers = find_question_answers(template)
    row = _substitute(copy.deepcopy(template), old_question, question, old_answers, list(answers))
    extra = row.get("extra_info")
    if not isinstance(extra, dict):
        extra = row["extra_info"] = {}
    if index is not None and "index" in extra:
        extra["index"] = index
    kwargs = extra.setdefault("tools_kwargs", {}).setdefault("search", {}).setdefault("create_kwargs", {})
    kwargs["kr_lens"], kwargs["kr_seed"] = kr_lens, kr_seed
    return row


def strip_lens_fields(row):
    """The row without the two lens fields and the running index, for byte comparison with an upstream row."""
    row = copy.deepcopy(row)
    extra = row.get("extra_info")
    if isinstance(extra, dict):
        extra.pop("index", None)
        kwargs = extra.get("tools_kwargs", {}).get("search", {}).get("create_kwargs")
        if isinstance(kwargs, dict):
            for name in KR_FIELDS:
                kwargs.pop(name, None)
            if not kwargs:
                extra["tools_kwargs"]["search"].pop("create_kwargs")
    return row


def template_parity(upstream_rows, templates):
    """Section 3.8, item 4 (in the strict form available here): rebuild each upstream row from the template row of its
    data source with its own question and answers and compare. Returns the list of mismatching row numbers."""
    bad = []
    for number, row in enumerate(upstream_rows):
        template = template_for(templates, str(row.get("data_source")), fallback=None)
        if template is None:
            bad.append(number)
            continue
        question, answers = find_question_answers(row)
        rebuilt = build_row(template, question, answers)
        if json.dumps(strip_lens_fields(rebuilt), sort_keys=True, default=str) != \
                json.dumps(strip_lens_fields(row), sort_keys=True, default=str):
            bad.append(number)
    return bad


def read_parquet_rows(path):
    import pyarrow.parquet as parquet

    return parquet.read_table(str(path)).to_pylist()


def write_parquet_rows(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    parquet.write_table(pa.Table.from_pylist(rows), str(path))


def dataset_name(source):
    """The dataset of an upstream data_source: "searchR1_nq" and "nq" both give "nq"."""
    return str(source).removeprefix(SOURCE_PREFIX)


def first_rows_by_source(rows):
    """{dataset name: first upstream row of that dataset}. The row keeps its own data_source string (the upstream
    reward function dispatches on it); only the lookup key is prefix-free."""
    found = {}
    for row in rows:
        if isinstance(row.get("data_source"), str):
            found.setdefault(dataset_name(row["data_source"]), row)
    return found


def prompt_for(templates, dataset, question, golden):
    """The chat messages of one evaluation episode: the template row of the dataset with the question and answers."""
    template = template_for(templates, dataset)
    if template is None:
        raise DataError("TEMPLATE_PARITY_FAIL", f"no template row for data source {dataset!r}")
    return build_row(template, question, golden)["prompt"]


def template_for(templates, dataset, fallback="nq"):
    """The template row of `dataset` (prefix-free lookup, either spelling), else of the fallback dataset, else None."""
    by_name = {dataset_name(key): row for key, row in templates.items()}
    return by_name.get(dataset_name(dataset)) or by_name.get(fallback)


def make_table(entries, templates, fallback_source="nq"):
    """Data rows for table entries ({"dataset", "question", "golden", "kr_lens", "kr_seed"}) in order."""
    rows = []
    for index, entry in enumerate(entries):
        template = template_for(templates, entry["dataset"], fallback_source)
        if template is None:
            raise DataError("TEMPLATE_PARITY_FAIL", f"no template row for data source {entry['dataset']!r}")
        row = build_row(template, entry["question"], entry["golden"], entry["kr_lens"], entry["kr_seed"], index)
        rows.append(row)  # data_source stays the template row's own string, whatever its prefix
    return rows


# ----------------------------------------------------------------------------- the training-script template

def extract_int(text, name):
    """The integer behind `name=` in a shell script; follows one level of `name=$var` / `name=${var}`."""
    match = re.search(rf"(?:^|[\s.]){re.escape(name)}=([^\s\\]+)", text, re.MULTILINE)
    if match is None:
        raise DataError("TEMPLATE_PARSE_FAIL", f"{name} not found in the template")
    value = match.group(1).strip("\"'")
    if value.isdigit():
        return int(value)
    variable = re.fullmatch(r"\$\{?(\w+)\}?", value)
    if variable:
        inner = re.search(rf"^{variable.group(1)}=(\d+)\s*$", text, re.MULTILINE)
        if inner:
            return int(inner.group(1))
    raise DataError("TEMPLATE_PARSE_FAIL", f"{name}={value} is not an integer")


def setting_values(text):
    """{hydra key: value} of every `key=value` token of a script (later tokens win)."""
    values = {}
    for match in re.finditer(r"(?<![\w$])([A-Za-z_][\w.+]*(?:\.[\w]+)*)=(\"[^\"]*\"|'[^']*'|[^\s\\]+)", text):
        values[match.group(1).lstrip("+")] = match.group(2).strip("\"'")
    return values


def apply_settings(text, wanted):
    """Edits the template: for every key of `wanted` ({hydra key: value}) the single `key=old` occurrence is replaced;
    a key that is absent is returned as an extra command-line override; two or more occurrences refuse the run.
    Returns (new text, extra overrides in order)."""
    extra = []
    for key, value in wanted.items():
        pattern = re.compile(rf"(?<![\w.]){re.escape(key)}=(\"[^\"]*\"|'[^']*'|[^\s\\]+)")
        hits = pattern.findall(text)
        if len(hits) > 1:
            raise DataError("CONFIG_DIFF_FAIL", f"{key} occurs {len(hits)} times in the template")
        if len(hits) == 1:
            text = pattern.sub(lambda _m, v=value: f"{key}={v}", text, count=1)
        else:
            extra.append(f"{key}={value}")
    return text, extra


def config_diff(first, second, allowed):
    """Keys whose resolved value differs between two (script text, overrides) pairs; the run is refused unless every
    one of them is in `allowed`. Returns the differing keys not allowed."""
    def resolved(pair):
        text, extra = pair
        values = setting_values(text)
        values.update(setting_values(" ".join(extra)))
        return values

    a, b = resolved(first), resolved(second)
    return sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key) and key not in allowed)


# ----------------------------------------------------------------------------- command line (training environment)

def _inputs(run_dir):
    return json.loads((Path(run_dir) / "inputs.json").read_text(encoding="utf-8"))


def has_test_sources(sources):
    """test.parquet holds rows of nq and hotpotqa, whether its data_source names carry the upstream prefix or not."""
    return {"nq", "hotpotqa"} <= {dataset_name(source) for source in sources}


def inventory(run_dir):
    """S0 data items that need pyarrow (training environment): unique training rows and the sources of test.parquet.
    Writes s0_data.json and returns it."""
    run_dir = Path(run_dir)
    inputs = _inputs(run_dir)
    train = resolve_kr_train(inputs["paths"]["data_root"], inputs["paths"].get("train_parquet"))
    unique = sum(len(rows) for rows in train["rows"].values())
    test_rows = read_parquet_rows(Path(inputs["env"]["DRZERO_DIR"]) / "data" / "test.parquet")
    sources = sorted({row.get("data_source") for row in test_rows if isinstance(row.get("data_source"), str)})
    result = {"train_source": train["source"], "train_unique": unique, "test_sources": sources,
              "test_sources_ok": has_test_sources(sources)}
    (run_dir / "s0_data.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    return result


def command_tables(run_dir):
    """PREP step 1 (training environment): the GRPO, KR and validation tables, the development set, the template rows
    and the candidate file of the closed-book filter."""
    from work3.kr_vocab import load_vocab

    run_dir = Path(run_dir)
    inputs = _inputs(run_dir)
    paths, template = inputs["paths"], inputs["template"]
    out = run_dir / "g2" / "data"
    out.mkdir(parents=True, exist_ok=True)
    vocab, _ = load_vocab(run_dir / "vocab")
    lens_kind = json.loads((run_dir / "g1" / "lens.json").read_text(encoding="utf-8"))["lens"]
    batch = extract_int(Path(template["script"]).read_text(encoding="utf-8"), "train_batch_size")
    train = resolve_kr_train(paths["data_root"], paths.get("train_parquet"))
    if train["source"] is None:
        raise DataError("MISSING_TRAIN", "no training source has enough unique rows")
    chosen = select_train(train["rows"], batch)
    recorded = inputs.get("lens_texts") or {}
    if recorded.get("train", {}).get("source") != train["source"] or recorded.get("train", {}).get(
            "keys_sha256") != keys_sha256(chosen):
        raise DataError("LENS_TEXTS_MISMATCH", "the training rows differ from the ones whose words VOCAB excluded")
    grpo, kr = grpo_assignment(chosen), kr_assignment(chosen, lens_kind, vocab)
    test_rows = read_parquet_rows(Path(inputs["env"]["DRZERO_DIR"]) / "data" / "test.parquet")
    templates = first_rows_by_source(test_rows)
    if not {"nq", "hotpotqa"} <= set(templates):
        raise DataError("MISSING_TEST_PARQUET", "data/test.parquet has no nq or hotpotqa row")
    (out / "templates.json").write_text(json.dumps(templates, default=str), encoding="utf-8")
    dev_sets = [(name, read_set(paths["data_root"], name, split)[0]) for name, split in G1_SETS]
    g1_items = read_items(run_dir / "g1" / "items.jsonl")
    dev = sample_dev(dev_sets, read_set(paths["data_root"], *BAMBOOGLE)[0], g1_items)
    if recorded.get("g2eval", {}).get("keys_sha256") != keys_sha256(dev) or recorded.get("g1", {}).get(
            "keys_sha256") != keys_sha256(g1_items):
        raise DataError("LENS_TEXTS_MISMATCH", "the questions differ from the ones whose words VOCAB excluded")
    write_items(out / "dev_items.jsonl", dev)
    to_entries = [dict(entry, dataset=entry["dataset"]) for entry in dev[:VAL_ROWS]]
    for entry in to_entries:
        entry.update(kr_lens="none", kr_seed="")
    write_parquet_rows(out / "grpo.parquet", make_table(grpo, templates))
    write_parquet_rows(out / "kr.parquet", make_table(kr, templates))
    write_parquet_rows(out / "val.parquet", make_table(to_entries, templates))
    candidates = [{"item": row["item"], "golden": row["golden"],
                   "messages": build_row(template_for(templates, row["dataset"]), row["question"],
                                         row["golden"])["prompt"]} for row in grpo]
    (out / "ra_candidates.jsonl").write_text("".join(json.dumps(c, default=str) + "\n" for c in candidates),
                                              encoding="utf-8")
    summary = {"train_batch_size": batch, "n_train": len(chosen), "lens": lens_kind,
               "kr_renamed": sum(1 for row in kr if row["kr_lens"] != "none"), "dev_items": len(dev),
               "dev_keys_sha256": keys_sha256(dev), "train_source": train["source"],
               "train_keys_sha256": keys_sha256(chosen)}
    (out / "tables.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def command_lens_texts(run_dir):
    """Before VOCAB (training environment, because the Search-R1 parquet needs pyarrow): draws the three samples whose
    texts go through a lens, with the frozen rules and without V or F, and writes `vocab/lens_items.jsonl` (stage,
    item, question, gold answers; the question and gold answers only, no model output) and `vocab/lens_texts.json`."""
    from work3.kr_lens import sha256_hex

    run_dir = Path(run_dir)
    inputs = _inputs(run_dir)
    paths, template = inputs["paths"], inputs["template"]
    batch = int(template["train_batch_size"])
    sets = [(name, read_set(paths["data_root"], name, split)[0]) for name, split in G1_SETS]
    g1_items = sample_g1(sets)
    dev = sample_dev(sets, read_set(paths["data_root"], *BAMBOOGLE)[0], g1_items)
    train = resolve_kr_train(paths["data_root"], paths.get("train_parquet"))
    if train["source"] is None:
        raise DataError("MISSING_TRAIN", "no training source has enough unique rows")
    chosen = select_train(train["rows"], batch)
    text = "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in lens_item_rows(g1_items, dev, chosen))
    out = run_dir / "vocab"
    out.mkdir(parents=True, exist_ok=True)
    (out / LENS_ITEMS_FILE).write_text(text, encoding="ascii", newline="\n")
    record = lens_texts_record(g1_items, dev, chosen, train["source"], sha256_hex(text))
    (out / LENS_TEXTS_FILE).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                       newline="\n")
    return {"items": text.count("\n"), "source": train["source"], "g1": len(g1_items), "g2eval": len(dev),
            "train": len(chosen)}


def command_ra_filter(run_dir):
    """PREP step 2 (inference environment, one GPU): the closed-book answers of the starting model."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from work3.rspo_text import em_check, extract_answer

    run_dir = Path(run_dir)
    inputs = _inputs(run_dir)
    base = inputs["models"]["base"]
    rows = [json.loads(line) for line in (run_dir / "g2" / "data" / "ra_candidates.jsonl").read_text(
        encoding="utf-8").splitlines() if line]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    engine = LLM(model=base, dtype="bfloat16", max_model_len=3072, gpu_memory_utilization=0.85, seed=20261205)
    prompts = [tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
               for row in rows]
    outputs = engine.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)
    hits = {}
    for row, output in zip(rows, outputs):
        answer = extract_answer([output.outputs[0].text])
        hits[row["item"]] = int(bool(answer) and em_check(answer, row["golden"]) == 1)
    (run_dir / "g2" / "data" / "ra_hits.json").write_text(json.dumps(hits), encoding="utf-8")
    return {"candidates": len(rows), "closed_book_correct": sum(hits.values())}


def build_ra_table(out, hits, grpo_rows=None):
    """Writes ra.parquet: the GRPO rows the starting model does not answer correctly without tools (`hits` maps item
    to 0 or 1, in the order of ra_candidates.jsonl). Returns the record kept under checks["ra_table"]."""
    out = Path(out)
    grpo_rows = read_parquet_rows(out / "grpo.parquet") if grpo_rows is None else grpo_rows
    by_item = {row["item"]: row for row in (json.loads(line) for line in (out / "ra_candidates.jsonl").read_text(
        encoding="utf-8").splitlines() if line)}
    kept_items = [item for item in by_item if not hits.get(item)]
    kept_rows = [row for row, item in zip(grpo_rows, by_item) if not hits.get(item)]
    write_parquet_rows(out / "ra.parquet", kept_rows)
    return {"ok": bool(kept_rows), "candidates": len(by_item), "kept": len(kept_items),
            "short_of_target": max(0, len(by_item) - len(kept_items))}


def command_ra_table(run_dir):
    """Only the RA table, from ra_hits.json (training environment): used by the RA stage when PREP could not make it.
    Updates the ra entries of g2/checks.json and leaves every other check as PREP wrote it."""
    run_dir = Path(run_dir)
    out = run_dir / "g2" / "data"
    hits = json.loads((out / "ra_hits.json").read_text(encoding="utf-8"))
    record = build_ra_table(out, hits)
    path = run_dir / "g2" / "checks.json"
    checks = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    checks["ra_table"], checks["ra_filter_ok"] = record, True
    path.write_text(json.dumps(checks, indent=1, default=str) + "\n", encoding="utf-8")
    return record


def command_finish(run_dir):
    """PREP step 3 (training environment): the RA table and the self-checks of section 3.8 (items 4 and 5)."""
    from work3.kr_reward import load_base

    run_dir = Path(run_dir)
    out = run_dir / "g2" / "data"
    templates = json.loads((out / "templates.json").read_text(encoding="utf-8"))
    hits = json.loads((out / "ra_hits.json").read_text(encoding="utf-8")) if (out / "ra_hits.json").is_file() else None
    grpo_rows = read_parquet_rows(out / "grpo.parquet")
    checks = {}
    inputs = _inputs(run_dir)
    test_rows = read_parquet_rows(Path(inputs["env"]["DRZERO_DIR"]) / "data" / "test.parquet")
    wanted = [row for row in test_rows if dataset_name(row.get("data_source")) in ("nq", "hotpotqa")]
    sample = sorted(wanted, key=lambda row: key_hash("parity", json.dumps(row.get("prompt"), default=str)))[:200]
    bad = template_parity(sample, templates)
    checks["template_parity"] = {"ok": not bad and len(sample) == 200, "rows": len(sample), "mismatch": bad[:10]}
    reward = load_base()
    wrong, total = 0, 0
    for row in sample[:100]:
        question, answers = find_question_answers(row)
        for text, expected in ((f"<answer> {answers[0]} </answer>", 1), ("<answer> zzqx not an answer </answer>", 0)):
            value = reward(row["data_source"], text, row["reward_model"]["ground_truth"], row.get("extra_info"))
            value = value["score"] if isinstance(value, dict) else value
            total += 1
            wrong += float(value) != float(expected)
    checks["reward_parity"] = {"ok": wrong == 0 and total > 0, "calls": total, "mismatch": wrong}
    if hits is not None:
        checks["ra_table"] = build_ra_table(out, hits, grpo_rows)
    (run_dir / "g2" / "checks.json").write_text(json.dumps(checks, indent=1, default=str) + "\n", encoding="utf-8")
    return checks


def main(argv=None):
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("tables", "ra-filter", "finish", "lens-texts", "ra-table"))
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    try:
        result = {"tables": command_tables, "ra-filter": command_ra_filter, "finish": command_finish,
                  "lens-texts": command_lens_texts, "ra-table": command_ra_table}[args.command](args.run_dir)
    except DataError as error:
        print(json.dumps({"ok": False, "code": error.code, "message": str(error)[:500]}))
        return 5
    print(json.dumps({"ok": True, **{k: v for k, v in result.items() if not isinstance(v, (list, dict))}}))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
