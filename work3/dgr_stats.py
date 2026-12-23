"""Statistics and decision rules of the DGR first batch.

Frozen protocol: research/protocols/dgr_p1_v1_1.md (sections 1.5-1.8, 2, 3.2-3.6, 5.3; the confirmation rule of
section 9 is a plan and is only provided here as a function with explicit arguments). Every quantity is in percent
points (EM in [0, 100]). An EM vector is a sequence indexed by test row position holding 0 or 1; a panel is a mapping
data_source -> list of row positions.

Standard library only; Python 3.9 compatible.
"""

import math
from statistics import NormalDist

SOURCES6 = ("nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique")
SOURCES7 = SOURCES6 + ("bamboogle",)
MULTIHOP3 = ("hotpotqa", "2wikimultihopqa", "musique")

# Section 2 (v1.1): the two rows the Search-R1 paper (arXiv 2503.09516) gives for Qwen2.5-3B-Instruct GRPO (EM x 100)
# with the means it reports. Row A: table 3 of versions 1 and 2, the training run INIT is taken to come from. Row B:
# versions 3 to 5, a later training run; protocol v1 cited this row.
PUBLISHED_ROWS = {
    "A": {"source": "arXiv 2503.09516 v1-v2, table 3", "mean7": 36.5,
          "rates": {"nq": 40.9, "triviaqa": 55.2, "popqa": 40.5, "hotpotqa": 34.5, "2wikimultihopqa": 36.9,
                    "musique": 15.4, "bamboogle": 32.0}},
    "B": {"source": "arXiv 2503.09516 v3-v5, table 3", "mean7": 33.6,
          "rates": {"nq": 39.7, "triviaqa": 56.5, "popqa": 39.1, "hotpotqa": 33.1, "2wikimultihopqa": 31.0,
                    "musique": 12.4, "bamboogle": 23.2}},
}
PUBLISHED_MAIN = "A"
PUBLISHED = PUBLISHED_ROWS[PUBLISHED_MAIN]["rates"]
PUBLISHED_MEAN7 = PUBLISHED_ROWS[PUBLISHED_MAIN]["mean7"]

SIGMA_FLOOR_PAIRED = 0.30   # 1.6: floor of the conservative seed sd of a difference
SIGMA_FLOOR_ARM = 0.21      # 1.6: floor of one arm's conservative seed sd (unpaired form)
CHI2_LOWER_P = 0.20         # 1.6: f_S uses the 20% lower quantile of chi-square(S - 1)
SCREEN_LINE, SCREEN_Z = 0.4, 1.2816
HARM_LINE, HARM_Z = -0.5, 1.645
DET_LINE = 0.5
F3_Z = 2.394                # 5.3: Bonferroni over three alphas, two-sided 5%
SEED_SE_TARGET = 0.377      # 3.6
SEED_CHOICES = (3, 5, 8)    # 3.6
STEP_CHOICES = (200, 150, 100)  # 3.2
STEP_GPU_HOURS_CAP = 24.0
STEP_GPUS = 4
COLLAPSE_M6_DROP = 3.0      # 3.4
COLLAPSE_WINDOW = 20
STRONG_LR_GAIN = 0.5        # 3.5
PHI_MAX, DM6_MAX = 0.01, 0.20       # 2: evaluation consistency
REPRO_MEAN, REPRO_SET, REPRO_STOP = 1.5, 3.0, 3.0  # 2: reproduction check


class StatsError(ValueError):
    """Inputs that cannot be evaluated (missing rows, wrong lengths, too few runs)."""


# ----------------------------------------------------------------------------- chi-square quantile (1.6)

def _gamma_p(a, x):
    """Regularized lower incomplete gamma P(a, x) (series below a + 1, continued fraction above)."""
    if x <= 0.0:
        return 0.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        denominator = a
        for _ in range(100000):
            denominator += 1.0
            term *= x / denominator
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return min(1.0, total * math.exp(log_front))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return max(0.0, 1.0 - math.exp(log_front) * h)


def chi2_cdf(x, df):
    return _gamma_p(df / 2.0, x / 2.0)


def chi2_ppf(p, df):
    """The p-quantile of chi-square(df), by bisection to machine precision."""
    if not 0.0 < p < 1.0 or df <= 0:
        raise StatsError(f"chi2_ppf needs 0 < p < 1 and df > 0, got p={p}, df={df}")
    low, high = 0.0, max(1.0, float(df))
    while chi2_cdf(high, df) < p:
        high *= 2.0
    for _ in range(300):
        middle = (low + high) / 2.0
        if chi2_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
        if high - low <= 1e-15 * max(1.0, high):
            break
    return (low + high) / 2.0


def f_factor(count):
    """f_S = sqrt((S - 1) / chi2_{0.20, S - 1}) of section 1.6 (S >= 2)."""
    if count < 2:
        raise StatsError("f_S needs at least two runs")
    return math.sqrt((count - 1) / chi2_ppf(CHI2_LOWER_P, count - 1))


# ----------------------------------------------------------------------------- scores (1.5)

def _mean(values):
    values = list(values)
    if not values:
        raise StatsError("mean of nothing")
    return sum(values) / len(values)


def _stdev(values):
    values = list(values)
    if len(values) < 2:
        raise StatsError("standard deviation needs at least two values")
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _em_at(em, row):
    try:
        value = em[row]
    except (IndexError, KeyError):
        raise StatsError(f"row {row} has no EM value") from None
    if value not in (0, 1):
        raise StatsError(f"row {row}: EM must be 0 or 1, got {value!r}")
    return value


def source_rates(em, panel, sources=SOURCES7):
    """EM percent of each data source over the panel's rows."""
    rates = {}
    for source in sources:
        rows = panel.get(source) or []
        if not rows:
            raise StatsError(f"panel has no rows for {source}")
        rates[source] = 100.0 * sum(_em_at(em, row) for row in rows) / len(rows)
    return rates


def equal_weight(em, panel, sources=SOURCES6):
    """Equal-weight mean of the per-source EM percents (M6 with SOURCES6, M7 with SOURCES7, MH3 with MULTIHOP3)."""
    rates = source_rates(em, panel, sources)
    return sum(rates[source] for source in sources) / len(sources)


def m6(em, panel):
    return equal_weight(em, panel, SOURCES6)


def m7(em, panel):
    return equal_weight(em, panel, SOURCES7)


def mh3(em, panel):
    return equal_weight(em, panel, MULTIHOP3)


def summary(em, panel):
    """Per-source rates (only the sources the panel has) and M6, M7, MH3 where defined."""
    present = tuple(source for source in SOURCES7 if panel.get(source))
    rates = source_rates(em, panel, present)
    out = {"rates": rates}
    for name, sources in (("M6", SOURCES6), ("M7", SOURCES7), ("MH3", MULTIHOP3)):
        if all(source in rates for source in sources):
            out[name] = sum(rates[source] for source in sources) / len(sources)
    return out


# ----------------------------------------------------------------------------- paired comparison (1.6)

def se_items(delta, panel, sources=SOURCES6):
    """SE_items of section 1.6 in percent points: sqrt(sum_k (1/K^2) Var_k(delta) / n_k) * 100, where delta[row] is
    the per-question difference of the two arms' mean EM over runs and Var_k is the sample variance (n_k - 1) over
    the rows of source k."""
    total = 0.0
    for source in sources:
        rows = panel.get(source) or []
        if len(rows) < 2:
            raise StatsError(f"SE_items needs at least two rows for {source}")
        values = [delta[row] for row in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        total += variance / len(values)
    return 100.0 * math.sqrt(total) / len(sources)


def _row_means(runs, rows):
    return {row: sum(_em_at(run, row) for run in runs) / len(runs) for row in rows}


def compare(x_runs, y_runs, panel, paired=True, sources=SOURCES6):
    """X minus Y under section 1.6. x_runs, y_runs: lists of EM vectors (one per seed). With paired=True the i-th runs
    of X and Y share seed and data order and the counts must match. One run on a side means a deterministic
    reference. Returns the statistics the decision rules read."""
    if not x_runs or not y_runs:
        raise StatsError("each arm needs at least one run")
    rows = sorted({row for source in sources for row in (panel.get(source) or [])})
    x_scores = [equal_weight(run, panel, sources) for run in x_runs]
    y_scores = [equal_weight(run, panel, sources) for run in y_runs]
    x_means, y_means = _row_means(x_runs, rows), _row_means(y_runs, rows)
    delta = {row: x_means[row] - y_means[row] for row in rows}
    se_q = se_items(delta, panel, sources)
    dbar = _mean(x_scores) - _mean(y_scores)
    out = {"x_scores": x_scores, "y_scores": y_scores, "dbar": dbar, "se_items": se_q, "sources": list(sources)}
    sx, sy = len(x_runs), len(y_runs)
    if sx == 1 and sy == 1:
        out.update(kind="deterministic_pair", runs=1, sigma_hat=None, sigma_u=None, se_u=se_q)
    elif sy == 1 or sx == 1:
        many = x_scores if sy == 1 else y_scores
        sigma_hat = _stdev(many)
        sigma_u = max(f_factor(len(many)) * sigma_hat, SIGMA_FLOOR_PAIRED)
        out.update(kind="deterministic_reference", runs=len(many), sigma_hat=sigma_hat, sigma_u=sigma_u,
                   se_u=math.sqrt(se_q ** 2 + sigma_u ** 2 / len(many)))
    elif paired:
        if sx != sy:
            raise StatsError(f"paired comparison needs equal run counts, got {sx} and {sy}")
        differences = [x - y for x, y in zip(x_scores, y_scores)]
        sigma_hat = _stdev(differences)
        sigma_u = max(f_factor(sx) * sigma_hat, SIGMA_FLOOR_PAIRED)
        out.update(kind="paired", runs=sx, differences=differences, sigma_hat=sigma_hat, sigma_u=sigma_u,
                   se_u=math.sqrt(se_q ** 2 + sigma_u ** 2 / sx))
    else:
        sigma_x = max(f_factor(sx) * _stdev(x_scores), SIGMA_FLOOR_ARM)
        sigma_y = max(f_factor(sy) * _stdev(y_scores), SIGMA_FLOOR_ARM)
        out.update(kind="unpaired", runs=min(sx, sy), sigma_hat=None, sigma_x_u=sigma_x, sigma_y_u=sigma_y,
                   sigma_u=math.sqrt(sigma_x ** 2 + sigma_y ** 2),
                   se_u=math.sqrt(se_q ** 2 + sigma_x ** 2 / sx + sigma_y ** 2 / sy))
    return out


# ----------------------------------------------------------------------------- decision rules (1.7)

def screen(dbar, se_u):
    """SCREEN of section 1.7: "pass", "harmful" or "no_pass"."""
    line = max(SCREEN_LINE, SCREEN_Z * se_u)
    if dbar >= line:
        verdict = "pass"
    elif dbar <= HARM_LINE and dbar + HARM_Z * se_u < 0:
        verdict = "harmful"
    else:
        verdict = "no_pass"
    return {"verdict": verdict, "line": line, "dbar": dbar, "se_u": se_u}


def screen_deterministic(d, se, z):
    """The deterministic-pair screen of section 1.7 with the z of the calling section."""
    line = max(DET_LINE, z * se)
    if d >= line:
        verdict = "pass"
    elif d <= HARM_LINE and d + HARM_Z * se < 0:
        verdict = "harmful"
    else:
        verdict = "no_pass"
    return {"verdict": verdict, "line": line, "d": d, "se": se, "z": z}


def holm(tests, alpha=0.05):
    """Two-sided Holm step-down over [(name, estimate, se), ...]: the largest |z| is compared with
    z_{1 - alpha / (2 m)}, the next with z_{1 - alpha / (2 (m - 1))}, ... and testing stops at the first failure.
    For two tests at 5% the critical values are 2.2414 and 1.96. Batch 3 freezes how this is combined with the claim
    lines; this function only returns the step-down result."""
    normal = NormalDist()
    ranked = sorted(((estimate / se if se > 0 else math.inf, name, estimate, se) for name, estimate, se in tests),
                    key=lambda item: -abs(item[0]))
    out, still = {}, True
    for position, (z, name, estimate, se) in enumerate(ranked):
        critical = normal.inv_cdf(1.0 - alpha / (2.0 * (len(ranked) - position)))
        significant = still and abs(z) >= critical
        still = significant
        out[name] = {"z": z, "critical": critical, "significant": significant, "estimate": estimate, "se": se}
    return out


# ----------------------------------------------------------------------------- section rules

def step_rule(tau, gpus=STEP_GPUS, cap=STEP_GPU_HOURS_CAP, choices=STEP_CHOICES):
    """3.2: the largest T in choices with gpus * tau * T / 3600 <= cap, else the smallest choice."""
    if tau is None or not tau > 0:
        raise StatsError(f"step rule needs a positive step time, got {tau!r}")
    for steps in sorted(choices, reverse=True):
        if gpus * tau * steps / 3600.0 <= cap:
            return {"steps": steps, "tau": tau, "gpu_hours": gpus * tau * steps / 3600.0, "fits": True}
    steps = min(choices)
    return {"steps": steps, "tau": tau, "gpu_hours": gpus * tau * steps / 3600.0, "fits": False}


def collapsed(run_m6, r0_m6, train_em):
    """3.4: a run collapsed when its M6 (TEST-S) is below R0's by more than 3.0, or when the mean training EM of the
    last 20 steps is below half the mean of the first 20 steps."""
    if len(train_em) < 2 * COLLAPSE_WINDOW:
        raise StatsError(f"collapse rule needs at least {2 * COLLAPSE_WINDOW} steps, got {len(train_em)}")
    first, last = _mean(train_em[:COLLAPSE_WINDOW]), _mean(train_em[-COLLAPSE_WINDOW:])
    by_score = run_m6 < r0_m6 - COLLAPSE_M6_DROP
    by_reward = last < 0.5 * first
    return {"collapsed": by_score or by_reward, "by_score": by_score, "by_reward": by_reward,
            "run_m6": run_m6, "r0_m6": r0_m6, "first_mean": first, "last_mean": last}


def strong_baseline(b0_scores, b1_scores):
    """3.5: B1 when its mean M6 (TEST-S) exceeds B0's by at least 0.5, else B0."""
    gain = _mean(b1_scores) - _mean(b0_scores)
    return {"choice": "B1" if gain >= STRONG_LR_GAIN else "B0", "gain": gain}


def seed_count(se_plan, bstar_scores, choices=SEED_CHOICES, target=SEED_SE_TARGET):
    """3.6: sigma_plan = max(sqrt(2) f_S sd(B*), 0.30); the smallest S in choices with
    sqrt(se_plan^2 + sigma_plan^2 / S) <= target, else None (underpowered)."""
    count = len(bstar_scores)
    sigma_hat = _stdev(bstar_scores)
    sigma_plan = max(math.sqrt(2.0) * f_factor(count) * sigma_hat, SIGMA_FLOOR_PAIRED)
    table = {str(s): math.sqrt(se_plan ** 2 + sigma_plan ** 2 / s) for s in choices}
    chosen = next((s for s in sorted(choices) if table[str(s)] <= target), None)
    return {"seeds": chosen, "underpowered": chosen is None, "se_plan": se_plan, "sigma_hat": sigma_hat,
            "sigma_plan": sigma_plan, "se_by_seeds": table, "target": target}


def flip_rate(em_a, em_b, rows):
    rows = list(rows)
    if not rows:
        raise StatsError("flip rate of no rows")
    return sum(1 for row in rows if _em_at(em_a, row) != _em_at(em_b, row)) / len(rows)


def eval_consistency(em_official, em_fast, full_panel):
    """Section 2: the high-throughput batch is used from then on when phi <= 1.0% and |M6 difference| <= 0.20 on the
    full test set."""
    rows = sorted({row for source in SOURCES7 for row in (full_panel.get(source) or [])})
    phi = flip_rate(em_official, em_fast, rows)
    difference = m6(em_fast, full_panel) - m6(em_official, full_panel)
    return {"phi": phi, "m6_difference": difference, "fast_ok": phi <= PHI_MAX and abs(difference) <= DM6_MAX}


def repeat_consistent(em_first, em_second, full_panel):
    """Section 2: the repeated official-batch evaluation must flip at most 1.0% of the questions."""
    rows = sorted({row for source in SOURCES7 for row in (full_panel.get(source) or [])})
    phi = flip_rate(em_first, em_second, rows)
    return {"phi": phi, "ok": phi <= PHI_MAX}


def against_published(rates, row=PUBLISHED_MAIN):
    """Section 2: one published row against measured per-source rates, with the thresholds of v1 unchanged.
    "reproduced": |dM7| <= 1.5 and the six large sets within +-3.0; "deviates": |dM7| > 3.0; "measured" otherwise.
    The protocol does not name the case |dM7| <= 1.5 with a large set outside +-3.0; it is reported as "measured"
    with gap_case set."""
    published = PUBLISHED_ROWS[row]
    mean7 = sum(rates[source] for source in SOURCES7) / len(SOURCES7)
    delta = mean7 - published["mean7"]
    per_set = {source: rates[source] - published["rates"][source] for source in SOURCES7}
    sets_ok = all(abs(per_set[source]) <= REPRO_SET for source in SOURCES6)
    if abs(delta) > REPRO_STOP:
        outcome = "deviates"
    elif abs(delta) <= REPRO_MEAN and sets_ok:
        outcome = "reproduced"
    else:
        outcome = "measured"
    return {"source": published["source"], "class": outcome, "m7": mean7, "delta_m7": delta, "per_set": per_set,
            "six_sets_within": sets_ok, "gap_case": abs(delta) <= REPRO_MEAN and not sets_ok}


def reproduction(rates):
    """Section 2 (v1.1): the record of R0 against both published rows. R0 was read under v1, so the record is a
    post-hoc comparison and never a verdict: "verdict" is always "posthoc", and whether the batch goes on does not
    depend on it. The keys of the main row are repeated at the top level."""
    rows = {key: against_published(rates, key) for key in sorted(PUBLISHED_ROWS)}
    main = rows[PUBLISHED_MAIN]
    return {"verdict": "posthoc", "main_row": PUBLISHED_MAIN, "rows": rows, "m7": main["m7"],
            "delta_m7": main["delta_m7"], "per_set": main["per_set"], "six_sets_within": main["six_sets_within"],
            "gap_case": main["gap_case"]}


def f3_decision(alpha_runs, r0_run, panel_s):
    """5.3: D(alpha) = M6(theta(alpha), TEST-S) - M6(R0, TEST-S) with its deterministic-pair SE_items; alpha* is the
    alpha with the largest D (ties: the smaller alpha); pass when D(alpha*) >= max(0.5, 2.394 SE_items(alpha*)).
    alpha_runs: {alpha (float): EM vector}."""
    rows = {}
    for alpha in sorted(alpha_runs):
        result = compare([alpha_runs[alpha]], [r0_run], panel_s)
        rows[alpha] = {"d": result["dbar"], "se_items": result["se_items"], "m6": result["x_scores"][0]}
    best = max(sorted(rows), key=lambda alpha: (rows[alpha]["d"], -alpha))
    decision = screen_deterministic(rows[best]["d"], rows[best]["se_items"], F3_Z)
    return {"alphas": {repr(alpha): value for alpha, value in rows.items()}, "alpha_star": best,
            "verdict": "pass" if decision["verdict"] == "pass" else "no_pass", "screen": decision}
