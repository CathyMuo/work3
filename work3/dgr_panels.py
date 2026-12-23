"""Question panels of the DGR first batch (protocol research/protocols/dgr_p1_v1_1.md, section 1.3), fixed by hashes
before any result is seen:

- key of a row: SHA-256 of prefix + data_source + "\\n" + prompt[0].content (UTF-8), prefix "w3-fr-v1\\n" for the
  test set and "w3-fr-v1-train\\n" for the training set; h is the integer value of the first 8 hex digits; a row
  whose key repeats an earlier row is dropped from every panel and counted;
- TEST-S: test rows with even h; TEST-C: odd h;
- S-sub: in TEST-S, the 350 rows with the smallest digests of each of the six large sources;
- TRAIN-P: the first 2,000 training rows by ascending digest; MINE: positions 2,001 to 32,000 of that order; the
  development part of MINE is the rows with h % 10 == 0.

The pure functions take lists of (data_source, content, index) rows; read_parquet_rows needs pyarrow. Bitmaps are
the panels packed one bit per row position (row 0 is the most significant bit of the first byte), base64 encoded.
Standard library only at import time; Python 3.9 compatible.
"""

import base64
import hashlib
import json

from work3.dgr_stats import SOURCES6, SOURCES7

PREFIX_TEST = "w3-fr-v1\n"
PREFIX_TRAIN = "w3-fr-v1-train\n"
TEST_ROWS = 51713
TRAIN_ROWS = 169615
SSUB_PER_SOURCE = 350
TRAINP_ROWS = 2000
MINE_END = 32000
MINE_DEV_MOD = 10
SMOKE_QUOTA = (37, 37, 37, 37, 36, 36, 36)  # per source of SOURCES7, 256 rows of TEST-S


class PanelError(ValueError):
    """The data does not allow the frozen panels (row counts, missing sources)."""


def row_digest(prefix, source, content):
    return hashlib.sha256((prefix + source + "\n" + content).encode("utf-8")).hexdigest()


def h_value(digest):
    return int(digest[:8], 16)


def pack_bits(flags):
    """Truthy flags -> base64 of the packed bits (row 0 = most significant bit of byte 0)."""
    data = bytearray((len(flags) + 7) // 8)
    for position, flag in enumerate(flags):
        if flag:
            data[position >> 3] |= 0x80 >> (position & 7)
    return base64.b64encode(bytes(data)).decode("ascii")


def unpack_bits(text, count):
    data = base64.b64decode(text.encode("ascii"))
    if len(data) != (count + 7) // 8:
        raise PanelError(f"bitmap holds {len(data)} bytes, {count} rows need {(count + 7) // 8}")
    return [1 if data[position >> 3] & (0x80 >> (position & 7)) else 0 for position in range(count)]


def source_runs(sources):
    """Run-length form [[source, start, length], ...] of the per-row sources."""
    runs = []
    for position, source in enumerate(sources):
        if runs and runs[-1][0] == source and runs[-1][1] + runs[-1][2] == position:
            runs[-1][2] += 1
        else:
            runs.append([source, position, 1])
    return runs


def expand_runs(runs):
    sources = []
    for source, start, length in runs:
        if start != len(sources):
            raise PanelError("source runs are not contiguous")
        sources.extend([source] * length)
    return sources


def order_digest(rows):
    """SHA-256 of "data_source\\tindex\\n" per row in order: what the evaluation records must reproduce."""
    digest = hashlib.sha256()
    for source, _, index in rows:
        digest.update(f"{source}\t{index}\n".encode("utf-8"))
    return digest.hexdigest()


def _keys(rows, prefix):
    digests, duplicate, first = [], [], {}
    for position, (source, content, _) in enumerate(rows):
        digest = row_digest(prefix, source, content)
        digests.append(digest)
        duplicate.append(digest in first)
        first.setdefault(digest, position)
    return digests, duplicate


def repeats(rows):
    """[[first row, later row], ...]: the test rows whose key (source and prompt, word for word) repeats an earlier
    row's. No panel holds the later one, but the evaluation answers both."""
    first, pairs = {}, []
    for position, (source, content, _) in enumerate(rows):
        digest = row_digest(PREFIX_TEST, source, content)
        if digest in first:
            pairs.append([first[digest], position])
        else:
            first[digest] = position
    return pairs


def test_panels(rows, expected_rows=TEST_ROWS):
    """The test-set panels as JSON-ready data (row positions refer to the parquet row order)."""
    if expected_rows is not None and len(rows) != expected_rows:
        raise PanelError(f"test set has {len(rows)} rows, the protocol expects {expected_rows}")
    sources = [source for source, _, _ in rows]
    missing = [source for source in SOURCES7 if source not in set(sources)]
    if missing:
        raise PanelError(f"test set lacks sources {missing}")
    digests, duplicate = _keys(rows, PREFIX_TEST)
    half = [None if duplicate[position] else ("S" if h_value(digests[position]) % 2 == 0 else "C")
            for position in range(len(rows))]
    ssub = []
    for source in SOURCES6:
        candidates = sorted((digests[position], position) for position in range(len(rows))
                            if half[position] == "S" and sources[position] == source)
        if len(candidates) < SSUB_PER_SOURCE:
            raise PanelError(f"TEST-S has only {len(candidates)} rows of {source}")
        ssub.extend(position for _, position in candidates[:SSUB_PER_SOURCE])
    smoke = []
    for source, quota in zip(SOURCES7, SMOKE_QUOTA):
        chosen = [position for position in range(len(rows)) if half[position] == "S" and sources[position] == source]
        if len(chosen) < quota:
            raise PanelError(f"TEST-S has only {len(chosen)} rows of {source} for the smoke subset")
        smoke.extend(chosen[:quota])
    counts = {}
    for source in SOURCES7:
        positions = [position for position in range(len(rows)) if sources[position] == source]
        counts[source] = {"rows": len(positions), "S": sum(1 for p in positions if half[p] == "S"),
                          "C": sum(1 for p in positions if half[p] == "C"),
                          "duplicates": sum(1 for p in positions if duplicate[p])}
    extra = sorted(set(sources) - set(SOURCES7))
    return {"rows": len(rows), "duplicates": sum(duplicate), "counts": counts, "other_sources": extra,
            "source_runs": source_runs(sources), "order_sha256": order_digest(rows),
            "keys_sha256": hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(),
            "half_S": pack_bits([flag == "S" for flag in half]), "half_C": pack_bits([flag == "C" for flag in half]),
            "ssub_rows": sorted(ssub), "smoke_rows": sorted(smoke)}


def train_panels(rows, expected_rows=TRAIN_ROWS):
    if expected_rows is not None and len(rows) != expected_rows:
        raise PanelError(f"training set has {len(rows)} rows, the protocol expects {expected_rows}")
    digests, duplicate = _keys(rows, PREFIX_TRAIN)
    order = sorted((digests[position], position) for position in range(len(rows)) if not duplicate[position])
    if len(order) < MINE_END:
        raise PanelError(f"training set has only {len(order)} distinct rows, {MINE_END} are needed")
    trainp = [position for _, position in order[:TRAINP_ROWS]]
    mine = [position for _, position in order[TRAINP_ROWS:MINE_END]]
    mine_dev = [position for position in mine if h_value(digests[position]) % MINE_DEV_MOD == 0]
    return {"rows": len(rows), "duplicates": sum(duplicate), "order_sha256": order_digest(rows),
            "keys_sha256": hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(),
            "trainp_rows": trainp, "mine_rows": mine, "mine_dev_rows": sorted(mine_dev)}


def half_panel(test, half):
    """{source: [row positions]} of TEST-S ("S"), TEST-C ("C") or the full test set ("ALL", duplicates dropped)."""
    sources = expand_runs(test["source_runs"])
    if half == "ALL":
        flags = [a or b for a, b in zip(unpack_bits(test["half_S"], test["rows"]),
                                         unpack_bits(test["half_C"], test["rows"]))]
    elif half in ("S", "C"):
        flags = unpack_bits(test["half_" + half], test["rows"])
    else:
        raise PanelError(f"unknown half {half!r}")
    panel = {}
    for position, flag in enumerate(flags):
        if flag:
            panel.setdefault(sources[position], []).append(position)
    return panel


def rows_panel(test, positions):
    sources = expand_runs(test["source_runs"])
    panel = {}
    for position in sorted(positions):
        panel.setdefault(sources[position], []).append(position)
    return panel


def summary(test, train):
    """What the return bundle carries (no row lists except the bitmaps)."""
    keep = ("rows", "duplicates", "counts", "other_sources", "source_runs", "order_sha256", "keys_sha256", "half_S",
            "half_C", "shared_source_index")
    out = {"test": {key: test.get(key) for key in keep},
           "train": {key: train[key] for key in ("rows", "duplicates", "order_sha256", "keys_sha256")}}
    for name, positions in (("ssub", test["ssub_rows"]), ("smoke", test["smoke_rows"])):
        out["test"][name + "_count"] = len(positions)
        out["test"][name + "_sha256"] = hashlib.sha256(",".join(map(str, positions)).encode("ascii")).hexdigest()
    for name in ("trainp_rows", "mine_rows", "mine_dev_rows"):
        out["train"][name[:-5] + "_count"] = len(train[name])
        out["train"][name[:-5] + "_sha256"] = hashlib.sha256(",".join(map(str, train[name])).encode("ascii")
                                                             ).hexdigest()
    return out


def read_parquet_rows(path):
    """[(data_source, prompt[0].content, extra_info.index)] in parquet row order (needs pyarrow)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["data_source", "prompt", "extra_info"])
    rows = []
    for source, prompt, extra in zip(table.column("data_source").to_pylist(), table.column("prompt").to_pylist(),
                                     table.column("extra_info").to_pylist()):
        if not prompt or "content" not in prompt[0]:
            raise PanelError("a row has no prompt[0].content")
        index = (extra or {}).get("index", 0)  # as verl's RLHFDataset: extra_info.index, default 0
        rows.append((str(source), str(prompt[0]["content"]), None if index is None else int(index)))
    return rows


def write_subset(source_path, positions, out_path):
    """The parquet rows at `positions` (in that order) as a new parquet file (needs pyarrow)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(source_path)
    pq.write_table(table.take(pa.array(list(positions), type=pa.int64())), out_path)


def build(train_path, test_path):
    """Both panels from the two parquet files; raises PanelError on a row-count or source mismatch."""
    test_rows = read_parquet_rows(test_path)
    train_rows = read_parquet_rows(train_path)
    test = test_panels(test_rows)
    test["shared_source_index"] = len(test_rows) - len({(source, index) for source, _, index in test_rows})
    return test, train_panels(train_rows)


def dump(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


# ----------------------------------------------------------------------------- prompt template (1.2, v1.1)

def read_prompts(path):
    """The `prompt` cell of every row, in parquet row order (needs pyarrow)."""
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=["prompt"]).column("prompt").to_pylist()


def template_report(prompts, template, examples=3):
    """Section 1.2: every prompt is a single user message whose content is `template` with a non-empty question in
    place of {question} (rspo_text.TEMPLATE is the official make_prefix text, word for word)."""
    prefix, suffix = template.split("{question}")
    bad, shown = 0, []
    for position, prompt in enumerate(prompts):
        message = prompt[0] if isinstance(prompt, (list, tuple)) and len(prompt) == 1 else None
        content = message.get("content") if isinstance(message, dict) else None
        good = (isinstance(content, str) and message.get("role") == "user" and content.startswith(prefix)
                and content.endswith(suffix) and len(content) > len(prefix) + len(suffix))
        if not good:
            bad += 1
            if len(shown) < examples:
                shown.append({"row": position, "messages": len(prompt) if isinstance(prompt, (list, tuple)) else None,
                              "role": message.get("role") if isinstance(message, dict) else None,
                              "head": content[:120] if isinstance(content, str) else None,
                              "tail": content[-40:] if isinstance(content, str) else None})
    return {"rows": len(prompts), "bad": bad, "ok": bool(prompts) and bad == 0, "examples": shown,
            "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest()}


def spread(items, count):
    """Up to `count` items at evenly spaced positions, the first one included."""
    if not items:
        return []
    count = min(count, len(items))
    return [items[number * len(items) // count] for number in range(count)]


def chat_report(samples, tokenizers):
    """Section 1.2: the same messages rendered and tokenized as verl's RLHFDataset does (chat template with the
    generation prompt, then the tokenizer without special tokens) by each tokenizer; all must have a chat template
    and give the same text and the same ids. tokenizers: {name: tokenizer}; samples: prompt cells."""
    texts, ids, has = {}, {}, {}
    for name, tokenizer in tokenizers.items():
        has[name] = bool(getattr(tokenizer, "chat_template", None))
        if not has[name]:
            continue
        texts[name] = [tokenizer.apply_chat_template(list(sample), add_generation_prompt=True, tokenize=False)
                       for sample in samples]
        ids[name] = [list(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts[name]]
    names = sorted(tokenizers)
    complete = bool(samples) and all(has.values())
    text_equal = complete and all(texts[name] == texts[names[0]] for name in names)
    ids_equal = complete and all(ids[name] == ids[names[0]] for name in names)
    out = {"samples": len(samples), "has_template": has, "text_equal": text_equal, "ids_equal": ids_equal,
           "ok": complete and text_equal and ids_equal,
           "text_sha256": {name: hashlib.sha256("\n".join(texts[name]).encode("utf-8")).hexdigest() for name in texts},
           "tokens": {name: sum(len(row) for row in ids[name]) for name in ids}}
    if samples and names[0] in texts:  # what the chat template puts around the first message's content
        content = samples[0][0]["content"]
        rendered = texts[names[0]][0]
        cut = rendered.find(content)
        out["wrapper"] = {"before": rendered[:cut] if cut >= 0 else None,
                          "after": rendered[cut + len(content):] if cut >= 0 else None}
    return out
