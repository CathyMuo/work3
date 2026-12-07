"""Consistent renaming lens of the knowledge-randomisation experiment (kr_h1_v2.2). Standard library only.

A lens renames every word of the name vocabulary V that occurs in a text (question, gold answers, shown passages)
by a bijection chosen per world, and renames queries back before the real retriever sees them, so retrieval is
equivariant by construction. Two lenses: "fic" (every name of V maps one-to-one into one pool F of 7-letter
fictional words, by an affine permutation of the global name order) and "shuf" (a fixed-point-free permutation
inside buckets of real names). "none" is the identity lens.

Frozen protocol: research/protocols/kr_h1_v2.2.md (section 2.4).
"""

import hashlib
import math
import re
import unicodedata

PROTOCOL = "kr_h1_v2.2"
SALT = "kr_h1_v1"  # literal prefix of every key and seed, kept from v1 so that later versions draw the same questions
WORD = re.compile(r"[^\W\d_]+")
LENGTH_EDGES = (2, 4, 6, 8, 10, 13)  # bins 2-3, 4-5, 6-7, 8-9, 10-12, >=13 (shuffle buckets only)
N_BINS = len(LENGTH_EDGES)
MIN_BUCKET = 100
LENSES = ("none", "fic", "shuf")
VOID_LETTERS = 10
FIC_BUCKET = "all"


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_keys(text):
    """The casefolded word forms of a text: the one way words are taken from a text, for the corpus statistics and for
    the set E of words in the lensed question and answer texts (no Unicode normalisation, as the lens itself)."""
    return {match.group(0).casefold() for match in WORD.finditer(text)}


def key_hash(*parts):
    """Deterministic ordering key, e.g. key_hash("g1", dataset, qkey)."""
    return sha256_hex(f"{SALT}|" + "|".join(map(str, parts)))


def world_seed(stage, item, index):
    """The 16-hex world seed of section 2.4; both lenses derive independent maps from it through their own name."""
    return key_hash("seed", stage, item, index)[:16]


def length_bin(size):
    """Bin number 0..5 of a word of `size` characters (size >= 2)."""
    if size < LENGTH_EDGES[0]:
        raise ValueError(f"word length {size} is below {LENGTH_EDGES[0]}")
    return sum(size >= edge for edge in LENGTH_EDGES[1:])


def bin_range(index, ceiling=16):
    low = LENGTH_EDGES[index]
    high = LENGTH_EDGES[index + 1] - 1 if index + 1 < N_BINS else ceiling
    return low, high


# ----------------------------------------------------------------------------- case shapes

def shape_of(word):
    """"lower", "upper" or "title" (anything else counts as title: capitalise the first letter)."""
    if word.islower():
        return "lower"
    if word.isupper() and len(word) >= 2:
        return "upper"
    return "title"


def render_ok(rendered, key):
    """Section 2.4 (v2.2): a written form is valid when it is exactly one word of WORD and folds back to its key, so
    that the reverse renaming takes it as one word and finds the key again."""
    return WORD.fullmatch(rendered) is not None and rendered.casefold() == key


def render(key, canonical, shape):
    """The word `key` (casefolded) in the case shape of the occurrence it replaces (section 2.4, v2.2): the candidate
    of that shape when it is valid, otherwise the canonical spelling, a corpus word that folds back to the key. The
    candidates are the key itself (lower), its upper case (upper) and, for title, the canonical spelling, or the
    capitalised key when the canonical spelling is all upper case."""
    if shape == "lower":
        candidate = key
    elif shape == "upper":
        candidate = key.upper()
    else:
        candidate = canonical if shape_of(canonical) == "title" else key.capitalize()
    return candidate if render_ok(candidate, key) else canonical


def _coprime_multiplier(h, n):
    if n <= 2:
        return 1
    a = 1 + h % (n - 1)
    while math.gcd(a, n) != 1:
        a = a % (n - 1) + 1
    return a


# ----------------------------------------------------------------------------- vocabulary

class Vocab:
    """V (casefolded key -> canonical spelling, non-initial count), the fictional pool F and the shuffle buckets.

    rows: iterable of (key, canonical, count); fic_words: [word, ...] with exactly as many words as V has keys
    (lowercase, distinct, none of them a vocabulary word); void_prefix: letters that start every void word."""

    def __init__(self, rows, fic_words, void_prefix="qzx", min_bucket=MIN_BUCKET):
        self.canon, self.count = {}, {}
        for key, canonical, count in rows:
            if key in self.canon:
                raise ValueError(f"duplicate vocabulary key {key!r}")
            if len(key) < 2:
                raise ValueError(f"vocabulary key {key!r} is shorter than 2 characters")
            self.canon[key], self.count[key] = canonical, int(count)
        self.void_prefix, self.min_bucket = void_prefix, min_bucket
        by_bin = [[] for _ in range(N_BINS)]
        for key in self.canon:
            by_bin[length_bin(len(key))].append(key)
        self.fic_order = sorted(self.canon, key=lambda word: key_hash("order", "fall", word))  # fixed global shuffle
        self.fic_pos = {key: position for position, key in enumerate(self.fic_order)}
        self.fic_words = list(fic_words)
        if len(self.fic_words) != len(self.fic_order):
            raise ValueError(f"{len(self.fic_words)} fictional words for {len(self.fic_order)} keys")
        self.fic_index = {}
        for position, word in enumerate(self.fic_words):
            if word in self.fic_index or word in self.canon:
                raise ValueError(f"fictional word {word!r} repeats or is a vocabulary word")
            self.fic_index[word] = position
        self.shuf_buckets, self.shuf_of, self.shuf_pos = {}, {}, {}
        self._build_shuffle_buckets(by_bin)

    def _build_shuffle_buckets(self, by_bin):
        for index, keys in enumerate(by_bin):
            bands = {}
            for key in keys:
                bands.setdefault(int(math.log2(max(self.count[key], 1))), []).append(key)
            groups, current = [], []
            for band in sorted(bands):  # adjacent bands merge until a group holds min_bucket keys
                current += bands[band]
                if len(current) >= self.min_bucket:
                    groups.append(current)
                    current = []
            if current:
                if groups:
                    groups[-1] += current
                else:
                    groups.append(current)
            for number, group in enumerate(groups):
                name = f"s{index}.{number}"
                group.sort(key=lambda word, n=name: key_hash("order", n, word))
                if len(group) < 2 and group:
                    raise ValueError(f"shuffle bucket {name} has {len(group)} key; a permutation without fixed "
                                     f"points needs two")
                self.shuf_buckets[name] = group
                for position, key in enumerate(group):
                    self.shuf_of[key], self.shuf_pos[key] = name, position

    def __contains__(self, key):
        return key in self.canon

    def __len__(self):
        return len(self.canon)

    def bin_sizes(self):
        """Number of keys of V per length bin (the shuffle lens buckets are built inside these bins)."""
        sizes = [0] * N_BINS
        for key in self.canon:
            sizes[length_bin(len(key))] += 1
        return sizes

    def shuffle_sizes(self):
        return {name: len(keys) for name, keys in sorted(self.shuf_buckets.items())}

    def has_name_word(self, text):
        return any(word.casefold() in self.canon for word in WORD.findall(text))


def parse_vocab_tables(v_text, f_text):
    """Vocab.__init__ arguments from the text of V.tsv (key, canonical, count) and F.tsv (one word per line)."""
    rows = []
    for line in v_text.splitlines():
        if line.strip():
            key, canonical, count = line.split("\t")
            rows.append((key, canonical, int(count)))
    fic = [line.strip() for line in f_text.splitlines() if line.strip()]
    return rows, fic


def void_word(prefix, seed, word):
    """A word of the void alphabet for a real name that does not exist in the renamed world."""
    digest = sha256_hex(f"{SALT}|void|{seed}|{word}")
    return prefix + "".join(chr(ord("a") + int(ch, 16)) for ch in digest[:VOID_LETTERS])


# ----------------------------------------------------------------------------- lens

class Lens:
    """One world of one lens. `kind` is "none", "fic" or "shuf"; `seed` the 16-hex world seed."""

    def __init__(self, vocab, kind, seed="0" * 16):
        if kind not in LENSES:
            raise ValueError(f"unknown lens {kind!r}")
        self.vocab, self.kind, self.seed = vocab, kind, seed
        self._params = {}

    def params(self, bucket, size):
        """(a, b) of the bucket in this world, derived on first use."""
        found = self._params.get(bucket)
        if found is None:
            digest = sha256_hex(f"{SALT}|world|{self.kind}|{self.seed}|{bucket}")
            high, low = int(digest[:16], 16), int(digest[16:32], 16)
            if self.kind == "fic":
                found = (_coprime_multiplier(high, size), low % size)
            else:
                found = (1, 1 + low % (size - 1))
            self._params[bucket] = found
        return found

    # --- single words (casefolded keys in, (target key, target canonical) out)
    def forward(self, key):
        vocab = self.vocab
        if self.kind == "fic":
            words = vocab.fic_words
            a, b = self.params(FIC_BUCKET, len(words))
            target = words[(a * vocab.fic_pos[key] + b) % len(words)]
            return target, target.capitalize()
        bucket = vocab.shuf_of[key]
        order = vocab.shuf_buckets[bucket]
        _, b = self.params(bucket, len(order))
        target = order[(vocab.shuf_pos[key] + b) % len(order)]
        return target, vocab.canon[target]

    def backward(self, word):
        """The vocabulary key that maps to `word` (a casefolded word of the target set), or None."""
        vocab = self.vocab
        if self.kind == "fic":
            found = vocab.fic_index.get(word)
            if found is None:
                return None
            order = vocab.fic_order
            a, b = self.params(FIC_BUCKET, len(order))
            return order[((found - b) * pow(a, -1, len(order)) % len(order)) if len(order) > 1 else 0]
        if word not in vocab.canon:
            return None
        bucket = vocab.shuf_of[word]
        order = vocab.shuf_buckets[bucket]
        _, b = self.params(bucket, len(order))
        return order[(vocab.shuf_pos[word] - b) % len(order)]

    # --- texts
    def rename(self, text):
        """Rename every vocabulary word of `text`, keeping the case shape of each occurrence."""
        if self.kind == "none":
            return text
        canon = self.vocab.canon

        def swap(match):
            word = match.group(0)
            key = word.casefold()
            if key not in canon:
                return word
            target, canonical = self.forward(key)
            return render(target, canonical, shape_of(word))

        return WORD.sub(swap, text)

    def rename_all(self, texts):
        return [self.rename(text) for text in texts]

    def unrename_query(self, text):
        """A query written in the renamed world, as the real retriever must see it: renamed words go back to the
        real names; for "fic", real names that do not exist in the world are replaced by void words."""
        if self.kind == "none":
            return text
        canon = self.vocab.canon

        def swap(match):
            word = match.group(0)
            key = word.casefold()
            source = self.backward(key)
            if source is not None:
                return render(source, canon[source], shape_of(word))
            if self.kind == "fic" and key in canon:
                return render_void(self.vocab.void_prefix, self.seed, key, shape_of(word))
            return word

        return WORD.sub(swap, text)


def render_void(prefix, seed, key, shape):
    word = void_word(prefix, seed, key)
    return word.upper() if shape == "upper" else word.capitalize() if shape == "title" else word


def make_lens(vocab, kind, stage, item, index):
    """The lens of one (stage, item, world index); "none" ignores the seed."""
    return Lens(vocab, kind, world_seed(stage, item, index))


# ----------------------------------------------------------------------------- self-checks

def check_bijection(vocab, kind, seed):
    """Section 2.8, item 2: every bucket of this world is a bijection onto its target set and has no fixed point.
    Returns a list of problems (empty when fine)."""
    lens = Lens(vocab, kind, seed)
    problems = []
    if kind == "fic":
        order = vocab.fic_order
        targets = [lens.forward(key)[0] for key in order]
        if sorted(targets) != sorted(vocab.fic_words):
            problems.append("fic pool is not a bijection")
        if any(target in vocab for target in targets):
            problems.append("fic maps a key to a real name")
        if any(target == key for target, key in zip(targets, order)):
            problems.append("fic has a fixed point")
        if any(lens.backward(target) != key for target, key in zip(targets, order)):
            problems.append("fic has no exact inverse")
    elif kind == "shuf":
        for name, order in vocab.shuf_buckets.items():
            targets = [lens.forward(key)[0] for key in order]
            if sorted(targets) != sorted(order):
                problems.append(f"shuf bucket {name} is not a bijection")
            if any(target == key for target, key in zip(targets, order)):
                problems.append(f"shuf bucket {name} has a fixed point")
            if any(lens.backward(target) != key for target, key in zip(targets, order)):
                problems.append(f"shuf bucket {name} has no exact inverse")
    return problems


def roundtrip_ok(lens, text):
    """rename -> unrename keeps the text up to case folding and canonical spelling."""
    return unicodedata.normalize("NFC", lens.unrename_query(lens.rename(text))).casefold() == \
        unicodedata.normalize("NFC", text).casefold()
