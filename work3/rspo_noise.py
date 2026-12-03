"""Per-document noise of the retrieval-smoothing diagnostic: the SHA-256 -> Gumbel(0, 1) map, worlds, pools,
within-pool standardisation, perturbed top-3 selection and the automatic sigma_0 calibration. Standard library only.

Frozen protocol: research/protocols/rspo_diag_v1.md (sections 5 and 6).

Every decimal operation goes through the module's own context CTX, never the thread's default one; operators such as
unary minus use the default context and are avoided on purpose.
"""

import decimal
import hashlib
import itertools
import math
import multiprocessing
import os
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

from work3.rspo_text import GLOBAL_SEED, K_SHOW, M_POOL, PROTOCOL, key_hash

CTX = decimal.Context(prec=40, rounding=decimal.ROUND_HALF_EVEN)
TWO54 = decimal.Decimal(1 << 54)  # exact: built from a Python integer
EPS, NU_MIN = 1e-6, 1e-6
SIGMA_MIN, SIGMA_MAX = 0.01, 10.0
BISECT_ITERS = 50
GRID_POINTS = 401
CAL_MAX_QUERIES, CAL_REPLICATES = 10000, 16
MAX_PROCESSES = 32

CalItem = namedtuple("CalItem", "z doc_ids g")  # g[replicate][pool position]


def gumbel(tag, key, rollout, doc_id):
    """Section 5.4: the same bits on every platform (correctly rounded decimal logarithms, then float)."""
    text = f"{PROTOCOL}|gumbel|{GLOBAL_SEED}|{tag}|{key}|{rollout}|{doc_id}".encode("ascii")
    m = int.from_bytes(hashlib.sha256(text).digest()[:8], "big")
    u = CTX.divide(decimal.Decimal(2 * (m >> 11) + 1), TWO54)  # (k + 1/2) / 2**53, strictly inside (0, 1)
    inner = CTX.ln(u).copy_negate()
    return float(CTX.ln(inner).copy_negate())


class World:
    """One noise world: every document keeps the same noise for as long as the world lives."""

    def __init__(self, tag, key, rollout):
        self.tag, self.key, self.rollout = tag, key, rollout
        self._cache = {}

    def g(self, doc_id):
        value = self._cache.get(doc_id)
        if value is None:
            value = self._cache[doc_id] = gumbel(self.tag, self.key, self.rollout, doc_id)
        return value


def make_pool(cands, size=M_POOL):
    """(doc_id, score) candidates -> (pool of the best `size` by (-score, doc_id), tie at the cut)."""
    ordered = sorted(((int(doc), float(score)) for doc, score in cands), key=lambda pair: (-pair[1], pair[0]))
    if any(doc < 0 for doc, _ in ordered):
        raise ValueError("pool candidates contain a negative document id")
    tie = len(ordered) > size and ordered[size - 1][1] == ordered[size][1]
    return ordered[:size], tie


def standardise(scores):
    """Section 5.3: (z, mu, nu, degenerate); IEEE double operations in this order."""
    n = len(scores)
    mu = math.fsum(scores) / n
    nu = math.sqrt(math.fsum((s - mu) * (s - mu) for s in scores) / n)
    if nu <= NU_MIN:
        return [0.0] * n, mu, nu, True
    scale = nu + EPS
    return [(s - mu) / scale for s in scores], mu, nu, False


def det_top(pool, k=K_SHOW):
    return [doc for doc, _ in pool[:k]]


def _top_positions(keys, doc_ids, k=K_SHOW):
    """Positions of the k largest keys, equal keys going to the smaller document id."""
    return sorted(range(len(keys)), key=lambda j: (-keys[j], doc_ids[j]))[:k]


def select(pool, sigma, world):
    """Section 5.5. `pool` is sorted by (-score, doc_id), and the shown documents keep that order."""
    if sigma == 0:
        return det_top(pool)
    z = standardise([score for _, score in pool])[0]
    doc_ids = [doc for doc, _ in pool]
    keys = [z[j] / sigma + world.g(doc_ids[j]) for j in range(len(pool))]
    return [doc_ids[j] for j in sorted(_top_positions(keys, doc_ids))]


# ----------------------------------------------------------------------------- calibration data

def _is_full_pool(pool):
    return bool(pool) and len(pool) == M_POOL and all(doc >= 0 for doc, _ in pool)


def calibration_instances(s1_records, cap=CAL_MAX_QUERIES):
    """Section 6, item 1: (instance key, pool) of every S1 retrieval with a full pool, in the order of
    key_hash("cal", key), cut to `cap`. The order does not depend on the order of the records."""
    found = []
    for record in s1_records:
        for turn in record["turns"]:
            if turn.get("action") != "search" or not _is_full_pool(turn.get("pool")):
                continue
            key = f"{record['item']}|{record['rollout']}|{turn['t']}"
            found.append((key, [(int(doc), float(score)) for doc, score in turn["pool"]]))
    found.sort(key=lambda pair: key_hash("cal", pair[0]))
    return found[:cap]


def _cal_item(instance, replicates):
    key, pool = instance
    z = standardise([score for _, score in pool])[0]
    doc_ids = [doc for doc, _ in pool]
    return CalItem(z, doc_ids, [[gumbel("cal", key, r, doc) for doc in doc_ids] for r in range(replicates)])


def _cal_chunk(job):
    chunk, replicates = job
    return [_cal_item(instance, replicates) for instance in chunk]


def default_processes():
    return min(MAX_PROCESSES, os.cpu_count() or 1)


def build_cal_items(instances, replicates=CAL_REPLICATES, processes=None):
    """The common random numbers of the calibration, drawn once for all candidate sigmas."""
    processes = default_processes() if processes is None else processes
    if processes <= 1 or len(instances) < 2:
        return [_cal_item(instance, replicates) for instance in instances]
    size = max(1, len(instances) // (processes * 4))
    jobs = [(instances[start:start + size], replicates) for start in range(0, len(instances), size)]
    with ProcessPoolExecutor(max_workers=processes, mp_context=multiprocessing.get_context("fork")) as executor:
        return [item for part in executor.map(_cal_chunk, jobs) for item in part]


# ----------------------------------------------------------------------------- overlap counts

def _overlap_item(item, sigma):
    """Sum over the replicates of |perturbed top-3 of this instance intersected with the pool's first three|."""
    z, doc_ids, noise = item
    base = [value / sigma for value in z]  # divide first, then add (as in select)
    n = len(base)
    total = 0
    for draws in noise:
        keys = [a + b for a, b in zip(base, draws)]
        ordered = sorted(keys, reverse=True)
        if n > K_SHOW and ordered[K_SHOW] == ordered[K_SHOW - 1]:  # a tie at the cut: break it by document id
            total += sum(1 for j in _top_positions(keys, doc_ids) if j < K_SHOW)
        else:
            third = ordered[min(K_SHOW, n) - 1]
            total += sum(1 for key in keys[:K_SHOW] if key >= third)
    return total


def overlap_count(items, sigma):
    """O_cnt(sigma) of section 6, item 2."""
    return sum(_overlap_item(item, sigma) for item in items)


_SHARDS = {}  # filled before the pool forks, so the children inherit the data instead of receiving it
_TOKENS = itertools.count()


def _count_shard(task):
    token, index, sigma = task
    return overlap_count(_SHARDS[token][index], sigma)


class CalEvaluator:
    """overlap_count over forked processes; integer sums, so the result equals the single-process count."""

    def __init__(self, items, processes=None):
        processes = default_processes() if processes is None else processes
        self.items = items
        self.processes = max(1, min(processes, len(items)))
        self.executor = self.token = None
        if self.processes > 1:
            shards = min(len(items), self.processes * 4)
            self.token = next(_TOKENS)
            _SHARDS[self.token] = [items[index::shards] for index in range(shards)]
            self.executor = ProcessPoolExecutor(max_workers=self.processes,
                                                mp_context=multiprocessing.get_context("fork"))

    def count(self, sigma):
        if self.executor is None:
            return overlap_count(self.items, sigma)
        tasks = [(self.token, index, sigma) for index in range(len(_SHARDS[self.token]))]
        return sum(self.executor.map(_count_shard, tasks))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()
            _SHARDS.pop(self.token, None)
            self.executor = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ----------------------------------------------------------------------------- sigma_0

def log_grid(j):
    """Section 6, item 6: 0.01 * exp(j / 400 * ln 1000), computed in CTX."""
    exponent = CTX.multiply(CTX.divide(decimal.Decimal(j), decimal.Decimal(400)), CTX.ln(decimal.Decimal(1000)))
    return float(CTX.multiply(decimal.Decimal("0.01"), CTX.exp(exponent)))


def _within_tolerance(count, qr):
    return abs(100 * count - 180 * qr) <= 3 * qr  # |O_hat - 0.60| <= 0.01, with O_hat = count / (3 qr)


def calibrate(count_fn, Q, R=CAL_REPLICATES):
    """Section 6, items 3 to 7, with integer comparisons. `count_fn(sigma)` returns O_cnt(sigma)."""
    result = {"ok": False, "sigma0": None, "method": None, "bracket": None, "trace": [], "O_cnt": None, "Q": Q,
              "R": R, "reason": None}
    if Q <= 0:
        result["reason"] = "no calibration instances"
        return result
    qr = Q * R
    low_count, high_count = count_fn(SIGMA_MIN), count_fn(SIGMA_MAX)
    result["bracket"] = {"lo": low_count, "hi": high_count}
    if not (100 * low_count >= 183 * qr and 100 * high_count <= 177 * qr):  # >= 0.61 and <= 0.59
        result["reason"] = "bracket check failed"
        return result
    low, high = SIGMA_MIN, SIGMA_MAX
    for _ in range(BISECT_ITERS):
        mid = (low + high) / 2
        count = count_fn(mid)
        result["trace"].append([mid, count])
        if 5 * count > 9 * qr:  # O_hat(mid) > 0.60
            low = mid
        else:
            high = mid
    star = (low + high) / 2
    count = count_fn(star)
    if _within_tolerance(count, qr):
        result.update(ok=True, sigma0=star, method="bisection", O_cnt=count)
        return result
    best = None
    for j in range(GRID_POINTS):  # first (smallest) j wins ties
        sigma = log_grid(j)
        count = count_fn(sigma)
        gap = abs(100 * count - 180 * qr)
        if best is None or gap < best[0]:
            best = (gap, sigma, count)
    if _within_tolerance(best[2], qr):
        result.update(ok=True, sigma0=best[1], method="grid", O_cnt=best[2])
    else:
        result["reason"] = "grid fallback outside the tolerance"
    return result


def inclusion_by_rank(items, sigma):
    """Share of the (instance, replicate) pairs in which original rank 1, 2, ... enters the perturbed top-3."""
    width = max((len(item.z) for item in items), default=0)
    counts = [0] * width
    total = 0
    for item in items:
        base = [value / sigma for value in item.z]
        for draws in item.g:
            for j in _top_positions([a + b for a, b in zip(base, draws)], item.doc_ids):
                counts[j] += 1
            total += 1
    return [count / total for count in counts] if total else []
