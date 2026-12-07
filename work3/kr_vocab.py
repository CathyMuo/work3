"""Name vocabulary V, the fictional pool F and their manifest (kr_h1_v2, section 2.4). Standard library with
multiprocessing; scans the wiki-18 jsonl once. Pass or fail, the build writes `vocab.json` (the inventory of the
scan, the capacity inequality and the void prefix) next to the tables.

    python3 -m work3.kr_vocab build --corpus wiki-18.jsonl --out DIR [--workers N]

Frozen protocol: research/protocols/kr_h1_v2.md (section 2.4).
"""

import argparse
import itertools
import json
import os
import random
import re
import string
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from work3.kr_lens import N_BINS, PROTOCOL, SALT, WORD, Vocab, length_bin, parse_vocab_tables, sha256_hex

MIN_NON_INITIAL = 3
MIN_UPPER_RATIO = 0.95
MIN_LENGTH = 2
ROMAN = re.compile(r"^[ivxlcdm]+$")
STOP = frozenset(("january february march april may june july august september october november december "
                  "monday tuesday wednesday thursday friday saturday sunday i bc ad bce ce doc title question "
                  "answer information search think "
                  # titles and company-form abbreviations: almost always capitalised, never a named entity
                  "mr mrs ms mx dr jr sr st mt ft inc ltd llc plc corp gen col lt sgt capt cmdr adm maj rev prof "
                  "hon gov sen rep").split())
SKIP_BACK = frozenset(" \t \"'“”‘’«»()[]{}")
SENTENCE_END = frozenset(".!?:")
RANGES = 256
FIC_ONSETS = "bcdfghjklmnpqrstvwxz"  # the 20 consonants of the fictional alphabet: no y
FIC_VOWELS = "aeiou"
FIC_LENGTH = 7
FIC_SEED = "fic-word-list-constant"
VOID_MIN_LEVEL = 3
VOID_MAX_LEVEL = 8
FAIL_FIC_SPACE = "FIC_SPACE_SHORT"
FAIL_VOID_PREFIX = "VOID_PREFIX_MISSING"
FIC_SHAPE = re.compile(f"(?:[{FIC_ONSETS}][{FIC_VOWELS}][{FIC_ONSETS}]?)*")


class VocabError(ValueError):
    """A vocabulary condition failed; `code` is the failure reason code."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def is_initial(text, start):
    """Section 2.4, item 2: the word at `start` is sentence-initial when it begins the text, or when walking back over
    spaces, quotes and brackets reaches the text start, a line break, or one of . ! ? :"""
    index = start - 1
    while index >= 0 and text[index] in SKIP_BACK:
        index -= 1
    return index < 0 or text[index] == "\n" or text[index] in SENTENCE_END


def count_text(text, stats):
    """Add the words of one passage (title line plus body) to `stats`: key -> [upper, lower, exact-cap, others].
    Sentence-initial occurrences only register the word as seen."""
    for match in WORD.finditer(text):
        word = match.group(0)
        key = word.casefold()
        entry = stats.get(key)
        if entry is None:
            entry = stats[key] = [0, 0, 0, None]
        if is_initial(text, match.start()):
            continue
        if word[0].isupper():
            entry[0] += 1
            if word == key.capitalize():
                entry[2] += 1
            else:
                if entry[3] is None:
                    entry[3] = Counter()
                entry[3][word] += 1
        else:
            entry[1] += 1


def merge_stats(total, part):
    for key, (upper, lower, cap, others) in part.items():
        entry = total.get(key)
        if entry is None:
            total[key] = [upper, lower, cap, Counter(others) if others else None]
            continue
        entry[0] += upper
        entry[1] += lower
        entry[2] += cap
        if others:
            if entry[3] is None:
                entry[3] = Counter()
            entry[3].update(others)


def scan_range(job):
    path, start, end = job
    stats, rows = {}, 0
    with open(path, "rb") as stream:
        stream.seek(start)
        position = start
        while position < end:
            line = stream.readline()
            if not line:
                break
            position += len(line)
            count_text(json.loads(line)["contents"], stats)
            rows += 1
    return stats, rows


def byte_ranges(path, parts=RANGES):
    size = Path(path).stat().st_size
    bounds = [0]
    with open(path, "rb") as stream:
        for index in range(1, parts):
            stream.seek(max(bounds[-1], size * index // parts))
            stream.readline()
            bounds.append(min(stream.tell(), size))
    bounds.append(size)
    return [(start, end) for start, end in zip(bounds, bounds[1:]) if end > start]


def select_vocabulary(stats):
    """Section 2.4, item 3 and 4: [(key, canonical, non-initial count)] sorted by key."""
    rows = []
    for key, (upper, lower, cap, others) in stats.items():
        total = upper + lower
        if total < MIN_NON_INITIAL or len(key) < MIN_LENGTH or key in STOP or ROMAN.match(key):
            continue
        if upper / total < MIN_UPPER_RATIO:
            continue
        spellings = Counter(others) if others else Counter()
        if cap:
            spellings[key.capitalize()] += cap
        canonical = sorted(spellings.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
        rows.append((key, canonical, total))
    rows.sort()
    return rows


# ----------------------------------------------------------------------------- fictional pool

def syllable_counts(length=FIC_LENGTH):
    """N[n]: the number of strings of n letters that are a concatenation of consonant+vowel and consonant+vowel+
    consonant syllables over the y-free alphabet. The cut into syllables is unique (a consonant followed by a vowel
    always opens a syllable), so these are also the numbers of distinct words."""
    onsets, vowels = len(FIC_ONSETS), len(FIC_VOWELS)
    cv, cvc = onsets * vowels, onsets * vowels * onsets
    counts = [1] + [0] * length
    for size in range(2, length + 1):
        counts[size] = cv * counts[size - 2] + (cvc * counts[size - 3] if size >= 3 else 0)
    return counts


def fic_capacity(length=FIC_LENGTH):
    return syllable_counts(length)[length]


def is_fic_shape(word, length=FIC_LENGTH):
    return len(word) == length and word.isascii() and FIC_SHAPE.fullmatch(word) is not None


def unrank_fic(index, length=FIC_LENGTH):
    """The `index`-th (0-based) word of `length` letters in the pool, in a fixed order; a bijection from
    range(fic_capacity(length)) onto the pool."""
    counts = syllable_counts(length)
    onsets, vowels = len(FIC_ONSETS), len(FIC_VOWELS)
    word, remaining = "", length
    while remaining:
        for coda in (False, True):
            size = 3 if coda else 2
            if remaining < size:
                continue
            block = onsets * vowels * (onsets if coda else 1) * counts[remaining - size]
            if index < block:
                tail = counts[remaining - size]
                head, index = divmod(index, tail)
                onset, rest = divmod(head, vowels * (onsets if coda else 1))
                vowel, final = divmod(rest, onsets if coda else 1)
                word += FIC_ONSETS[onset] + FIC_VOWELS[vowel] + (FIC_ONSETS[final] if coda else "")
                remaining -= size
                break
            index -= block
        else:
            raise ValueError("index outside the pool")
    return word


def occupied_pool_words(all_words):
    """W_7: the words of the corpus that lie inside the fictional pool."""
    return {word for word in all_words if len(word) == FIC_LENGTH and is_fic_shape(word)}


def capacity_report(n_keys, all_words):
    """The capacity inequality |V| <= 6.0e7 - |W_7| with both sides, and whether it holds."""
    total, occupied = fic_capacity(), len(occupied_pool_words(all_words))
    return {"pool_size": total, "w7": occupied, "free": total - occupied, "need": n_keys,
            "ok": n_keys <= total - occupied}


def make_fictional(n_keys, all_words):
    """[n_keys distinct 7-letter pseudo-words] that are in no corpus word form (casefolded): a seeded sample of the
    pool. Deterministic from a protocol constant. Raises FIC_SPACE_SHORT with the numbers when the pool is too small."""
    report = capacity_report(n_keys, all_words)
    if not report["ok"]:
        raise VocabError(FAIL_FIC_SPACE, f"{n_keys} fictional words needed but only {report['free']} of the "
                         f"{report['pool_size']} pool words are outside the corpus (|W_7| = {report['w7']})")
    rng = random.Random(int(sha256_hex(f"{SALT}|{FIC_SEED}|{FIC_LENGTH}")[:16], 16))
    chosen = []
    for index in rng.sample(range(report["pool_size"]), n_keys + report["w7"]):
        word = unrank_fic(index)
        if word not in all_words:
            chosen.append(word)
            if len(chosen) == n_keys:
                break
    return chosen


def pick_void_prefix(all_words, first=VOID_MIN_LEVEL, last=VOID_MAX_LEVEL):
    """The first prefix, by length from `first` and alphabetically within a length, whose second letter is not a
    vowel of the pool alphabet and with which no corpus word starts. Returns (prefix, number of prefixes tried).
    A free prefix exists as soon as 26 * 21 * 26^(k-2) exceeds the number of corpus words (pigeonhole)."""
    tried = 0
    for level in range(first, last + 1):
        taken = {word[:level] for word in all_words if len(word) >= level}
        for letters in itertools.product(string.ascii_lowercase, repeat=level):
            if letters[1] in FIC_VOWELS:
                continue
            tried += 1
            prefix = "".join(letters)
            if prefix not in taken:
                return prefix, tried
    raise VocabError(FAIL_VOID_PREFIX, f"every prefix of {first} to {last} letters occurs in the corpus")


# ----------------------------------------------------------------------------- build and load

def _tsv(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def inventory(stats, rows_scanned, corpus_size, rows=None):
    """The facts of the scan that VOCAB reports whether it passes or fails (vocab.json)."""
    all_words = set(stats)
    rows = select_vocabulary(stats) if rows is None else rows
    lengths = Counter(len(key) for key, _, _ in rows)
    bins = [0] * N_BINS
    for key, _, _ in rows:
        bins[length_bin(len(key))] += 1
    capacity = capacity_report(len(rows), all_words)
    return {"protocol": PROTOCOL, "rows_scanned": rows_scanned, "corpus_bytes": corpus_size,
            "distinct_words": len(all_words), "n_keys": len(rows), "w7": capacity["w7"],
            "length_histogram": {str(size): lengths[size] for size in sorted(lengths)},
            "length_bin_sizes": bins, "capacity": capacity,
            "stop_words": len(STOP), "min_non_initial": MIN_NON_INITIAL, "min_upper_ratio": MIN_UPPER_RATIO}


def build_from_stats(stats, rows_scanned, corpus_size, report=None):
    """(V rows, F words, manifest) from merged statistics. `report`, when given, is a dict that receives the
    inventory and the void prefix as soon as they are known, so that a failure still leaves the numbers."""
    report = {} if report is None else report
    rows = select_vocabulary(stats)
    report.update(inventory(stats, rows_scanned, corpus_size, rows))
    if not rows:
        raise VocabError("VOCAB_EMPTY", "no word passes the vocabulary rules")
    all_words = set(stats)
    try:
        prefix, tried = pick_void_prefix(all_words)
    except VocabError:
        report["void_prefix"] = None
        raise
    report.update(void_prefix=prefix, void_prefix_tried=tried)
    fic = make_fictional(len(rows), all_words)
    vocab = Vocab(rows, fic, void_prefix=prefix)
    manifest = {"protocol": PROTOCOL, "rows_scanned": rows_scanned, "corpus_bytes": corpus_size,
                "distinct_words": len(all_words), "n_keys": len(rows), "bin_sizes": vocab.bin_sizes(),
                "shuffle_bucket_sizes": vocab.shuffle_sizes(), "void_prefix": prefix,
                "min_non_initial": MIN_NON_INITIAL, "min_upper_ratio": MIN_UPPER_RATIO}
    return rows, fic, manifest


def write_tables(directory, rows, fic, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    v_text = _tsv(rows)
    f_text = _tsv([(word,) for word in fic])
    manifest = {**manifest, "v_sha256": sha256_hex(v_text), "f_sha256": sha256_hex(f_text)}
    for name, text in (("V.tsv", v_text), ("F.tsv", f_text), ("manifest.json", json.dumps(manifest, indent=1) + "\n")):
        temporary = directory / (name + ".tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, directory / name)
    return manifest


def load_vocab(directory):
    """Vocab from a directory written by `write_tables`; verifies the recorded SHA-256 of both tables."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    v_text = (directory / "V.tsv").read_text(encoding="utf-8")
    f_text = (directory / "F.tsv").read_text(encoding="utf-8")
    if sha256_hex(v_text) != manifest["v_sha256"] or sha256_hex(f_text) != manifest["f_sha256"]:
        raise VocabError("VOCAB_HASH", f"the tables in {directory} do not match manifest.json")
    rows, fic = parse_vocab_tables(v_text, f_text)
    return Vocab(rows, fic, void_prefix=manifest["void_prefix"]), manifest


def write_report(directory, report):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "vocab.json.tmp"
    temporary.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, directory / "vocab.json")


def build(corpus, out, workers=None):
    """Scans the corpus and writes the tables and vocab.json; on a failure vocab.json (ok false, code, message and
    every number known by then) is written before the error is raised."""
    corpus = Path(corpus)
    jobs = [(str(corpus), start, end) for start, end in byte_ranges(corpus)]
    total, rows_scanned = {}, 0
    with ProcessPoolExecutor(max_workers=workers or max(1, min(32, (os.cpu_count() or 4) - 2))) as pool:
        for part, count in pool.map(scan_range, jobs):
            merge_stats(total, part)
            rows_scanned += count
    return build_stats(total, rows_scanned, corpus.stat().st_size, out)


def build_stats(stats, rows_scanned, corpus_size, out):
    report = {"protocol": PROTOCOL, "rows_scanned": rows_scanned, "corpus_bytes": corpus_size,
              "distinct_words": len(stats)}
    try:
        rows, fic, manifest = build_from_stats(stats, rows_scanned, corpus_size, report)
        manifest = write_tables(out, rows, fic, manifest)
    except Exception as error:  # noqa: BLE001 - the numbers are written whatever went wrong
        report.update(ok=False, code=getattr(error, "code", "VOCAB_ERROR"), message=str(error)[:500])
        write_report(out, report)
        raise
    write_report(out, {**report, "ok": True, "v_sha256": manifest["v_sha256"], "f_sha256": manifest["f_sha256"]})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("build")
    one.add_argument("--corpus", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    try:
        manifest = build(args.corpus, args.out, args.workers)
    except VocabError as error:
        print(json.dumps({"ok": False, "code": error.code, "message": str(error)[:500]}))
        return 5
    print(json.dumps({"ok": True, **{k: manifest[k] for k in ("n_keys", "void_prefix", "v_sha256", "f_sha256")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
