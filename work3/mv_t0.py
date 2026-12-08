"""Trial 0 of the majority-vote diagnostic (mv_diag_v1): majority vote and single-sample accuracy on the retained
trajectories of the retrieval-smoothing run (stages s1 and s1opt of rspo-diag-run1). CPU only, standard library only.

Frozen protocol: research/protocols/mv_diag_v1.md (section 2).
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from work3.mv_core import Infeasible, ascii_clip
from work3.mv_votes import credit, kappa, maj_exact, median, mv_key, n_correct, number, pass_at_k, top_wrong
from work3.rspo_text import em_check, normalize_answer

ARMS = {"s1": "primary", "s1opt": "optional"}  # Qwen3-4B (thinking off) and Search-R1 v0.3 3B GRPO
ROLLOUTS = 5
GATE = Fraction(6, 100)
VERDICTS = ("PASS_T0", "FAIL_T0", "INFEASIBLE_T0")
DATASETS = ("nq", "hotpotqa")


@dataclass(frozen=True)
class Expected:
    """Section 2.3, item 4: the integers of feedback #74. Only the tests and the self-test use other values."""

    items: int = 2000
    records: int = 10000
    counts: dict = field(default_factory=lambda: {
        "s1": {"em": 3396, "all_wrong": 995, "all_right": 352, "mixed": 653,
               "all_wrong_by_dataset": {"nq": 563, "hotpotqa": 432}},
        "s1opt": {"em": 4437, "all_wrong": 813}})


PLAN = re.compile(r"plan-(s1|s1opt)-(\d+)\.json")
TRAJ = re.compile(r"traj-(s1|s1opt)-(\d+)\.jsonl")


def stage_files(run_dir):
    """{stage: [(rank, plan path, traj path)]}; raises Infeasible when a file is missing or unpaired."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise Infeasible("INFEASIBLE_T0", "MISSING_RSPO_RUN", f"{run_dir} is not a directory")
    found = {}
    for stage in ARMS:
        plans = {int(match.group(2)): path for path in run_dir.iterdir()
                 if (match := PLAN.fullmatch(path.name)) and match.group(1) == stage}
        trajs = {int(match.group(2)): path for path in run_dir.iterdir()
                 if (match := TRAJ.fullmatch(path.name)) and match.group(1) == stage}
        if not plans or not trajs:
            raise Infeasible("INFEASIBLE_T0", "MISSING_FILES", f"no plan or trajectory files of stage {stage}")
        if set(plans) != set(trajs):
            raise Infeasible("INFEASIBLE_T0", "UNPAIRED_FILES",
                             f"stage {stage}: plan ranks {sorted(plans)} differ from trajectory ranks {sorted(trajs)}")
        found[stage] = [(rank, str(plans[rank]), str(trajs[rank])) for rank in sorted(plans)]
    return found


def load_stage(files):
    """(items {item: {dataset, golden}}, compact records) of one stage, plus structural problems found."""
    items, records, problems = {}, [], []
    for rank, plan_path, traj_path in files:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        for entry in plan.get("items", []):
            if entry["item"] in items:
                problems.append(f"item {entry['item']} appears in two plans")
            items[entry["item"]] = {"dataset": entry["dataset"], "golden": list(entry["golden"])}
        with open(traj_path, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                records.append({key: row.get(key) for key in ("stage", "world", "item", "dataset", "rollout",
                                                               "answer", "em")})
    return items, records, problems


def check_stage(stage, items, records, problems, expected):
    """Section 2.3, items 1 to 3 and 4 for one stage: a list of failed checks (empty when all hold)."""
    failed = list(problems)
    if len(records) != expected.records:
        failed.append(f"{stage}: {len(records)} records, expected {expected.records}")
    if len(items) != expected.items:
        failed.append(f"{stage}: {len(items)} planned items, expected {expected.items}")
    if any(row["world"] != "det" for row in records):
        failed.append(f"{stage}: a record is not of world det")
    if any(row["stage"] != stage for row in records):
        failed.append(f"{stage}: a record carries another stage")
    rollouts = defaultdict(list)
    for row in records:
        rollouts[row["item"]].append(row["rollout"])
        entry = items.get(row["item"])
        if entry is None:
            failed.append(f"{stage}: record of {row['item']} is not in the plans")
            continue
        if row["dataset"] != entry["dataset"]:
            failed.append(f"{stage}: dataset of {row['item']} differs from the plan")
        answer = row["answer"]
        recomputed = em_check(answer, entry["golden"]) if answer else 0
        if recomputed != row["em"]:
            failed.append(f"{stage}: recomputed EM of {row['item']} rollout {row['rollout']} differs")
    if set(rollouts) != set(items) or any(sorted(values) != list(range(ROLLOUTS)) for values in rollouts.values()):
        failed.append(f"{stage}: some item does not have rollouts 0 to 4 exactly once")
    return failed[:50]


def counts_of(items, records):
    """Section 2.3, item 4: the sum of EM and the item counts by number of correct rollouts."""
    by_item = defaultdict(int)
    for row in records:
        by_item[row["item"]] += row["em"]
    wrong_by = defaultdict(int)
    for item, value in by_item.items():
        if value == 0:
            wrong_by[items[item]["dataset"]] += 1
    return {"em": sum(row["em"] for row in records),
            "all_wrong": sum(1 for value in by_item.values() if value == 0),
            "all_right": sum(1 for value in by_item.values() if value == ROLLOUTS),
            "mixed": sum(1 for value in by_item.values() if 0 < value < ROLLOUTS),
            "all_wrong_by_dataset": dict(sorted(wrong_by.items()))}


def check_counts(stage, found, expected):
    failed = []
    for key, value in expected.counts[stage].items():
        if found.get(key) != value:
            failed.append(f"{stage}: {key} is {found.get(key)}, feedback #74 has {value}")
    return failed


def vote_key(answer):
    """Section 2.4: the normalised answer; None (no answer) when missing or empty after normalisation."""
    if not answer:
        return None
    key = normalize_answer(answer)
    return key or None


def item_readings(golden, answers):
    keys = [vote_key(answer) for answer in answers]
    correct = {normalize_answer(alias) for alias in golden} - {""}
    c, m, n = n_correct(keys, correct), top_wrong(keys, correct), len(keys)
    merged = ["*" if key in correct else key for key in keys]
    return {"keys": keys, "c": c, "m": m, "pass5": int(c >= 1), "maj5": credit(keys, correct),
            "pass3": pass_at_k(n, c, 3), "maj3": maj_exact(keys, correct, 3), "flip": int(1 <= c < m),
            "kappa": kappa(n, c, m), "bottom": sum(1 for key in keys if key is None),
            "maj5_merged": credit(merged, {"*"})}


def aggregate(rows):
    """Readings over a list of item readings (section 2.4); exact fractions plus the integer gate form."""
    n = len(rows)
    if not n:
        return {"items": 0}
    p5 = sum(row["pass5"] for row in rows)
    m5 = sum((row["maj5"] for row in rows), Fraction(0))
    p3 = sum((row["pass3"] for row in rows), Fraction(0))
    m3 = sum((row["maj3"] for row in rows), Fraction(0))
    merged = sum((row["maj5_merged"] for row in rows), Fraction(0))
    em = sum(row["c"] for row in rows)
    sg5 = Fraction(p5, n) - m5 / n
    return {"items": n, "em1": number(Fraction(em, ROLLOUTS * n)), "pass5": number(Fraction(p5, n)),
            "maj5": number(m5 / n), "pass3": number(p3 / n), "maj3": number(m3 / n), "sg5": number(sg5),
            "sg3": number(p3 / n - m3 / n), "maj5_alias_merged": number(merged / n),
            "kappa_median": number(median([row["kappa"] for row in rows if row["kappa"] is not None])),
            "flip_share": number(Fraction(sum(row["flip"] for row in rows), n)),
            "bottom_share": number(Fraction(sum(row["bottom"] for row in rows), ROLLOUTS * n)),
            "gate": {"pass5_items": p5, "maj5_sum": number(m5), "n": n,
                     "holds": 100 * (p5 - m5) >= 6 * n}}


def readouts(items, records):
    """{all, nq, hotpotqa: aggregate} of one arm, plus the per-item readings."""
    answers = defaultdict(dict)
    for row in records:
        answers[row["item"]][row["rollout"]] = row["answer"]
    per_item = {item: item_readings(items[item]["golden"], [answers[item][r] for r in range(ROLLOUTS)])
                for item in sorted(items)}
    result = {"all": aggregate(list(per_item.values()))}
    for name in sorted({entry["dataset"] for entry in items.values()}):
        result[name] = aggregate([per_item[item] for item in per_item if items[item]["dataset"] == name])
    return result, per_item


def decide(failed_checks, arm_readouts):
    """Section 2.5: (verdict, reason)."""
    if failed_checks:
        return "INFEASIBLE_T0", "a pre-reading check failed"
    passing = [ARMS[stage] for stage, reading in arm_readouts.items() if reading["all"]["gate"]["holds"]]
    if passing:
        return "PASS_T0", "SG5 >= 6/100 on " + ", ".join(passing)
    return "FAIL_T0", "SG5 < 6/100 on both arms"


def examples(items, per_item_by_stage, limit=10):
    """Items solved at least once whose majority vote misses, five per arm, ASCII-clipped."""
    rows = []
    for stage, per_item in per_item_by_stage.items():
        chosen = sorted((item for item, row in per_item.items() if row["pass5"] and row["maj5"] < 1),
                        key=lambda item: mv_key("example", stage, item))[:limit // len(per_item_by_stage)]
        for item in chosen:
            row = per_item[item]
            rows.append({"arm": ARMS[stage], "item": item, "dataset": items[stage][item]["dataset"],
                         "golden": [ascii_clip(alias, 60) for alias in items[stage][item]["golden"][:3]],
                         "keys": [ascii_clip(key, 60) for key in row["keys"]], "c": row["c"], "m": row["m"]})
    return rows


def analyse(run_dir, expected=Expected()):
    """The whole trial: files, checks, readings and verdict. Returns (summary, examples)."""
    files = stage_files(run_dir)
    items, records, checks, failed = {}, {}, {}, []
    for stage in ARMS:
        stage_items, stage_records, problems = load_stage(files[stage])
        items[stage], records[stage] = stage_items, stage_records
        stage_failed = check_stage(stage, stage_items, stage_records, problems, expected)
        found = counts_of(stage_items, stage_records) if not stage_failed else {}
        if not stage_failed:
            stage_failed = check_counts(stage, found, expected)
        checks[stage] = {"counts": found, "failed": stage_failed}
        failed += stage_failed
    if not failed and set(items["s1"]) != set(items["s1opt"]):
        failed.append("the item sets of s1 and s1opt differ")
    summary = {"protocol": "mv_diag_v1", "trial": "t0", "files": {stage: [{"rank": rank, "plan": Path(plan).name,
                                                                             "traj": Path(traj).name}
                                                                            for rank, plan, traj in files[stage]]
                                                                    for stage in ARMS},
               "checks": checks, "failed_checks": failed}
    if failed:
        summary["verdict"], summary["reason"] = decide(failed, {})
        return summary, []
    arm_readouts, per_item = {}, {}
    for stage in ARMS:
        arm_readouts[stage], per_item[stage] = readouts(items[stage], records[stage])
    summary["readouts"] = {ARMS[stage]: arm_readouts[stage] for stage in ARMS}
    summary["verdict"], summary["reason"] = decide([], arm_readouts)
    return summary, examples(items, per_item)
