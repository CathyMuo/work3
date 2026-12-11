"""Majority-vote credit of jia_test (section 2.6 of v1, unchanged in v2): the leave-one-out differential credit
c_i^(k), its frozen mixture and normalisation, the signal density of G0b, the vote key, and the protocol's hashes.
Standard library only and Python 3.9 compatible, because the advantage wrapper (work3/jia_verl.py) imports it inside
the Search-R1 training environment.

Frozen protocols: research/protocols/jia_test_v2.md (current; section 2.1 for the hashes) on top of
research/protocols/jia_test_v1.md (sections 2.1, 2.4 and 2.6).
"""

import hashlib
import math
from fractions import Fraction
from itertools import combinations

from work3.mv_votes import credit
from work3.rspo_text import normalize_answer

PROTOCOL = "jia_test_v2"
V1_PROTOCOL = "jia_test_v1"  # only to rebuild the v1 question sets that v2 must avoid
WEIGHTS = ((1, Fraction(2, 5)), (3, Fraction(3, 10)), (5, Fraction(3, 10)))
HIGH_KS = (3, 5)
BOOTSTRAP_SEED = 20261209
EPSILON = 1e-6  # verl's default for compute_grpo_outcome_advantage; the run uses the value the inventory reads


def jia_key(*parts):
    """SHA-256 hex of "jia_test_v2|part|part|..."."""
    return hashlib.sha256((PROTOCOL + "|" + "|".join(map(str, parts))).encode("utf-8")).hexdigest()


def jia_key_v1(*parts):
    """SHA-256 hex of "jia_test_v1|part|part|...": v1's key, used only to rebuild v1's E0 and T0 (v2 section 2.3)."""
    return hashlib.sha256((V1_PROTOCOL + "|" + "|".join(map(str, parts))).encode("utf-8")).hexdigest()


def jia_seed(*parts):
    return int(jia_key(*parts)[:8], 16)


def mc_seed(run, model, question, k):
    """Section 2.1: random.Random(int(jia_key("maj", run, model, question, k)[:16], 16))."""
    return int(jia_key("maj", run, model, question, k)[:16], 16)


def vote_key(answer):
    """Section 2.2: normalize_answer of the extracted answer; None (the protocol's bottom) for no answer or an answer
    that normalises to the empty string."""
    if not answer:
        return None
    key = normalize_answer(answer)
    return key or None


def _vote_value(keys, indices, correct, cache):
    """W of the votes keys[indices] (ties split evenly, None never votes), memoised on the multiset of keys."""
    multiset = tuple(sorted("\x00" if keys[index] is None else "\x01" + keys[index] for index in indices))
    if multiset not in cache:
        cache[multiset] = credit([keys[index] for index in indices], correct)
    return cache[multiset]


def credits(keys, correct, k, cache=None):
    """c_i^(k) for every sample i of a group (section 2.6), exact fractions:
    k * mean over (k-1)-subsets S of the others of mean over j outside S and i of W(S + i) - W(S + j)."""
    size = len(keys)
    if not 1 <= k <= size - 1:
        raise ValueError(f"k={k} needs at least k+1 samples, the group has {size}")
    cache = {} if cache is None else cache
    result = []
    for i in range(size):
        others = [j for j in range(size) if j != i]
        total, count = Fraction(0), 0
        for subset in combinations(others, k - 1):
            rest = [j for j in others if j not in subset]
            own = _vote_value(keys, subset + (i,), correct, cache)
            base = sum((_vote_value(keys, subset + (j,), correct, cache) for j in rest), Fraction(0)) / len(rest)
            total += own - base
            count += 1
        result.append(k * total / count)
    return result


def credit_table(keys, correct, weights=WEIGHTS):
    """{k: [c_i^(k)]} for every k of the mixture that the group size allows (k <= size - 1); one shared cache."""
    cache = {}
    return {k: credits(keys, correct, k, cache) for k, _weight in weights if k <= len(keys) - 1}


def mixed_credits(keys, correct, weights=WEIGHTS, table=None):
    """c_i = 0.4 c^(1) + 0.3 c^(3) + 0.3 c^(5) (frozen weights). A term whose k exceeds the group size - 1 is dropped;
    the protocol's group size is 8, so it keeps all three."""
    table = credit_table(keys, correct, weights) if table is None else table
    total = [Fraction(0)] * len(keys)
    for k, weight in weights:
        for index, value in enumerate(table.get(k, ())):
            total[index] += weight * value
    return total


def _std(floats, unbiased):
    mean = sum(floats) / len(floats)
    return math.sqrt(sum((value - mean) ** 2 for value in floats) / (len(floats) - 1 if unbiased else len(floats)))


def normalise(values, unbiased=True, epsilon=EPSILON):
    """A_i = c_i / (std_j c_j + epsilon) with the standard deviation of the original grpo implementation (unbiased or
    not, as the inventory reads). The credits of a group sum to zero, so nothing is subtracted; a group of zeros (and a
    group of one sample, whose credit is zero) stays zero."""
    floats = [float(value) for value in values]
    if not floats or all(value == 0.0 for value in floats):
        return [0.0] * len(floats)
    return [value / (_std(floats, unbiased) + epsilon) for value in floats]


def grpo_advantages(rewards, unbiased=True, epsilon=EPSILON):
    """verl's grpo outcome advantage of one group: (r_i - mean) / (std + epsilon); a group of one sample uses mean 0
    and std 1, as verl does. The wrapper recomputes it to check its own grouping and mask against verl's output."""
    floats = [float(value) for value in rewards]
    if len(floats) == 1:
        return [floats[0] / (1.0 + epsilon)]
    mean = sum(floats) / len(floats)
    std = _std(floats, unbiased)
    return [(value - mean) / (std + epsilon) for value in floats]


def signal(keys, correct, weights=WEIGHTS, table=None):
    """Section 2.4, G0b, for one group: (some c^(3) or c^(5) is non-zero, the group has both right and wrong samples,
    {k: sum_i |c_i^(k)|}). The share of the k >= 3 terms is read by high_share over all groups."""
    table = credit_table(keys, correct, weights) if table is None else table
    nonzero = any(value != 0 for k in HIGH_KS for value in table.get(k, ()))
    right = sum(1 for key in keys if key is not None and key in correct)
    sums = {k: sum((abs(value) for value in values), Fraction(0)) for k, values in table.items()}
    return nonzero, 0 < right < len(keys), sums


def high_share(sums_list, weights=WEIGHTS):
    """Share of the k >= 3 terms in the absolute credit, over all groups: (weighted by the mixture, unweighted). The
    weighted share is sum_{k>=3} w_k S_k / sum_k w_k S_k with S_k = sum over groups and samples of |c^(k)|."""
    totals = {k: Fraction(0) for k, _ in weights}
    for sums in sums_list:
        for k, value in sums.items():
            totals[k] += value
    weighted = {k: weight * totals[k] for k, weight in weights}
    whole, whole_raw = sum(weighted.values(), Fraction(0)), sum(totals.values(), Fraction(0))
    high = sum((weighted[k] for k in HIGH_KS if k in weighted), Fraction(0))
    high_raw = sum((totals[k] for k in HIGH_KS if k in totals), Fraction(0))
    return (high / whole if whole else None), (high_raw / whole_raw if whole_raw else None)
