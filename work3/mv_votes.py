"""Vote readings of the majority-vote diagnostic (mv_diag_v1): plurality credit with ties, Pass@k, Maj@k (exact and
Monte Carlo), the wrong-answer concentration, the bootstrap and the within-question AUROC. Standard library only.

A sample's vote key is a string, or None for "no answer" (the protocol's bottom): None never votes and is wrong.
Exact quantities are fractions.Fraction so that gates compare exactly.

Frozen protocol: research/protocols/mv_diag_v1.md (sections 1.2 and 1.3).
"""

import bisect
import hashlib
import math
import random
from collections import Counter
from fractions import Fraction
from itertools import combinations

PROTOCOL = "mv_diag_v1"
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261208
LOW_INDEX, HIGH_INDEX = 250, 9749  # 95% interval positions among 10,000 sorted replicates (as in kr_h1)
MC_SUBSETS = 4000


def mv_key(*parts):
    """SHA-256 hex of "mv_diag_v1|part|part|..."; every ordering and seed of the protocol derives from it."""
    return hashlib.sha256((PROTOCOL + "|" + "|".join(map(str, parts))).encode("utf-8")).hexdigest()


def mv_seed(*parts):
    return int(mv_key(*parts)[:8], 16)


def credit(keys, correct):
    """Plurality over the non-None keys. With t keys tied at the top, each wins with probability 1/t (ties split
    evenly), so the credit is (correct keys among the tied ones) / t; all None scores 0."""
    counts = Counter(key for key in keys if key is not None)
    if not counts:
        return Fraction(0)
    top = max(counts.values())
    tied = [key for key, count in counts.items() if count == top]
    return Fraction(sum(1 for key in tied if key in correct), len(tied))


def n_correct(keys, correct):
    return sum(1 for key in keys if key is not None and key in correct)


def top_wrong(keys, correct):
    """m: the votes of the most frequent wrong key (None excluded); 0 without a wrong key."""
    counts = Counter(key for key in keys if key is not None and key not in correct)
    return max(counts.values()) if counts else 0


def pass_at_k(n, c, k):
    """Unbiased Pass@k from n samples with c correct: 1 - C(n-c, k) / C(n, k)."""
    if not 1 <= k <= n:
        raise ValueError(f"k={k} outside 1..{n}")
    return 1 - Fraction(math.comb(n - c, k), math.comb(n, k))


def maj_exact(keys, correct, k):
    """Maj@k averaged over every k-subset of the samples (used for small n only)."""
    n = len(keys)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} outside 1..{n}")
    if k == n:
        return credit(keys, correct)
    total, count = Fraction(0), 0
    for subset in combinations(range(n), k):
        total += credit([keys[index] for index in subset], correct)
        count += 1
    return total / count


def maj_monte_carlo(keys, correct, k, seed, subsets=MC_SUBSETS):
    """Maj@k over `subsets` subsets drawn without replacement by random.Random(seed); a Fraction. Each subset is
    scored by credit(); the sum is kept over the common denominator lcm(1..k) so that it stays exact and fast."""
    n = len(keys)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} outside 1..{n}")
    if k == n:
        return credit(keys, correct)
    codes, names = [], {}
    for key in keys:
        codes.append(-1 if key is None else names.setdefault(key, len(names)))
    good = {names[key] for key in correct if key in names}
    scale = math.lcm(*range(1, k + 1))
    generator = random.Random(seed)
    total = 0
    population = range(n)
    for _ in range(subsets):
        counts = {}
        for index in generator.sample(population, k):
            code = codes[index]
            if code >= 0:
                counts[code] = counts.get(code, 0) + 1
        if not counts:
            continue
        top = max(counts.values())
        tied = [code for code, count in counts.items() if count == top]
        hits = sum(1 for code in tied if code in good)
        if hits:
            total += scale * hits // len(tied)
    return Fraction(total, scale * subsets)


def mc_seed(view, model, question, k):
    """Section 1.3: random.Random(int(mv_key("maj", view, model, question, k)[:16], 16))."""
    return int(mv_key("maj", view, model, question, k)[:16], 16)


def kappa(n, c, m):
    """Wrong-answer concentration m / (n - c), defined when at least two samples are wrong."""
    return Fraction(m, n - c) if n - c >= 2 else None


def median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def bootstrap_counts(indicators, replicates=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Sorted counts of 1s over `replicates` resamples (with replacement) of the 0/1 indicators."""
    generator = random.Random(seed)
    values = list(indicators)
    n = len(values)
    counts = []
    for _ in range(replicates):
        counts.append(sum(values[generator.randrange(n)] for _ in range(n)) if n else 0)
    counts.sort()
    return counts


def bootstrap_interval(indicators, replicates=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """(low count, high count) at sorted positions 250 and 9,749 (scaled for other replicate numbers)."""
    counts = bootstrap_counts(indicators, replicates, seed)
    low = LOW_INDEX * replicates // BOOTSTRAP
    high = HIGH_INDEX * replicates // BOOTSTRAP
    return counts[low], counts[high]


def bootstrap_mean_interval(values, replicates=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """(low, high) of the resampled mean of real values (descriptive intervals only)."""
    generator = random.Random(seed)
    values = list(values)
    n = len(values)
    if not n:
        return None, None
    means = sorted(sum(values[generator.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return means[LOW_INDEX * replicates // BOOTSTRAP], means[HIGH_INDEX * replicates // BOOTSTRAP]


def pairwise_auc(positives, negatives):
    """P(positive > negative) + 0.5 P(equal) over all pairs, as a Fraction; None without both kinds."""
    if not positives or not negatives:
        return None
    ordered = sorted(negatives)
    wins = Fraction(0)
    for value in positives:
        below = bisect.bisect_left(ordered, value)
        equal = bisect.bisect_right(ordered, value) - below
        wins += below + Fraction(equal, 2)
    return wins / (len(positives) * len(negatives))


def number(value, digits=6):
    """A JSON-friendly copy of a reading: Fractions become {"value": float, "exact": "p/q"}."""
    if isinstance(value, Fraction):
        return {"value": round(float(value), digits), "exact": f"{value.numerator}/{value.denominator}"}
    if isinstance(value, float):
        return round(value, digits)
    return value
