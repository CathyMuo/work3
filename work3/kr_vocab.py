"""Name vocabulary V, fictional word lists F and their manifest (kr_h1_v1, section 2.4). Standard library with
multiprocessing; scans the wiki-18 jsonl once.

    python3 -m work3.kr_vocab build --corpus wiki-18.jsonl --out DIR [--workers N]

Frozen protocol: research/protocols/kr_h1_v1.md (section 2.4).
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from work3.kr_lens import N_BINS, PROTOCOL, WORD, Vocab, bin_range, length_bin, parse_vocab_tables, sha256_hex

MIN_NON_INITIAL = 3
MIN_UPPER_RATIO = 0.95
MIN_LENGTH = 2
ROMAN = re.compile(r"^[ivxlcdm]+$")
STOP = frozenset(("january february march april may june july august september october november december "
                  "monday tuesday wednesday thursday friday saturday sunday i bc ad bce ce doc title question "
                  "answer information search think").split())
SKIP_BACK = frozenset(" \t \"'“”‘’«»()[]{}")
SENTENCE_END = frozenset(".!?:")
RANGES = 256
VOID_PREFIXES = ("qz", "zq", "xq", "qx", "zx", "xz", "jq", "qj")
CONSONANTS = "bdfghjklmnprstvwz"
CONSONANTS_EXTENDED = "bcdfghjklmnpqrstvwxyz"
VOWELS = "aeiou"
VOWELS_EXTENDED = "aeiouy"
FIC_SEED = "fic-word-list-constant"
FAIL_FIC_SPACE = "FIC_SPACE_SHORT"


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


# ----------------------------------------------------------------------------- fictional words

def _syllables(rng, consonants, vowels):
    onset, vowel = rng.choice(consonants), rng.choice(vowels)
    return onset + vowel + (rng.choice(consonants) if rng.random() < 0.5 else "")


def make_candidate(rng, low, high, consonants, vowels):
    for _ in range(50):
        word = ""
        while len(word) < low:
            word += _syllables(rng, consonants, vowels)
        if len(word) <= high:
            return word
    return word[:high]


def enumerate_short(low, high, consonants, vowels):
    """Every consonant+vowel and consonant+vowel+consonant word with a length in [low, high]."""
    found = []
    for onset in consonants:
        for vowel in vowels:
            if low <= 2 <= high:
                found.append(onset + vowel)
            if low <= 3 <= high:
                found.extend(onset + vowel + coda for coda in consonants)
    return found


def make_fictional(bin_counts, all_words, void_prefix):
    """{bin: [n_B distinct pseudo-words]}: syllable concatenations of the right length that are in no wiki-18 word
    form (casefolded) and do not start with the void prefix. Deterministic from a protocol constant."""
    result = {}
    for index in range(N_BINS):
        need = bin_counts[index]
        low, high = bin_range(index)
        rng = random.Random(int(sha256_hex(f"{PROTOCOL}|{FIC_SEED}|{index}")[:16], 16))
        chosen, seen = [], set()

        def offer(word):
            if len(chosen) < need and word not in seen and word not in all_words \
                    and not word.startswith(void_prefix) and low <= len(word) <= high:
                chosen.append(word)
            seen.add(word)

        for table in ((CONSONANTS, VOWELS), (CONSONANTS_EXTENDED, VOWELS_EXTENDED)):
            attempts = 0
            while len(chosen) < need and attempts < 40 * need + 20000:
                attempts += 1
                offer(make_candidate(rng, low, high, *table))
            if len(chosen) < need and high <= 3:
                for word in sorted(enumerate_short(low, high, *table)):
                    offer(word)
            if len(chosen) >= need:
                break
        if len(chosen) < need:
            raise VocabError(FAIL_FIC_SPACE, f"length bin {index} ({low}-{high} characters) needs {need} fictional "
                             f"words but only {len(chosen)} fit the syllable table outside wiki-18")
        result[index] = chosen
    return result


def pick_void_prefix(all_words):
    for prefix in VOID_PREFIXES:
        if not any(word.startswith(prefix) for word in all_words):
            return prefix
    raise VocabError(FAIL_FIC_SPACE, "every void prefix occurs in wiki-18")


# ----------------------------------------------------------------------------- build and load

def _tsv(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def build_from_stats(stats, rows_scanned, corpus_size):
    """(V rows, F words, manifest) from merged statistics."""
    rows = select_vocabulary(stats)
    if not rows:
        raise VocabError("VOCAB_EMPTY", "no word passes the vocabulary rules")
    counts = [0] * N_BINS
    for key, _, _ in rows:
        counts[length_bin(len(key))] += 1
    all_words = set(stats)
    prefix = pick_void_prefix(all_words)
    fic = make_fictional(counts, all_words, prefix)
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
    f_text = _tsv([(index, word) for index in sorted(fic) for word in fic[index]])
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


def build(corpus, out, workers=None):
    corpus = Path(corpus)
    jobs = [(str(corpus), start, end) for start, end in byte_ranges(corpus)]
    total, rows_scanned = {}, 0
    with ProcessPoolExecutor(max_workers=workers or max(1, min(32, (os.cpu_count() or 4) - 2))) as pool:
        for part, count in pool.map(scan_range, jobs):
            merge_stats(total, part)
            rows_scanned += count
    rows, fic, manifest = build_from_stats(total, rows_scanned, corpus.stat().st_size)
    return write_tables(out, rows, fic, manifest)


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
    print(json.dumps({"ok": True, **{k: manifest[k] for k in ("n_keys", "bin_sizes", "void_prefix", "v_sha256",
                                                             "f_sha256")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
