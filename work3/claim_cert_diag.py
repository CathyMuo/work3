"""Diagnostics of claim-cert-run-j1 (feedback #66): is the judge's error on confident errors real, or are the PopQA
single-object labels missing correct answers?

Runs at home with the standard library on the returned claims.jsonl. The relation split below was fixed on
2026-11-29 before any per-relation reading: PopQA stores one Wikidata object per question, so for relations that
usually have several valid objects a correct answer can be labelled false.

    python3 -m work3.claim_cert_diag --claims path/to/claims.jsonl [--splits 50] [--out diag.json]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from work3.claim_cert_stats import (G1_ALPHA, aggregate, judge_errors, rounded, run_split)

SINGLE = ("father", "mother", "place of birth", "capital", "director", "author", "country", "sport", "religion")
MULTI = ("occupation", "genre", "producer", "screenwriter", "composer", "color", "capital of")


def load_claims(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def judge_keys(claims):
    return ["self_judge"] + (["judge"] if claims and "judge" in claims[0] else [])


def by_relation(claims, key):
    table = {}
    for prop in sorted({claim["prop"] for claim in claims}):
        rows = [claim for claim in claims if claim["prop"] == prop]
        wrong = [claim[key] for claim in rows if not claim["truth"] and claim["stratum"] == "wrong"]
        unknown = [claim[key] for claim in rows if not claim["truth"] and claim["stratum"] == "unknown"]
        trues = [claim[key] for claim in rows if claim["truth"]]
        accepted = [claim for claim in rows if claim[key]]
        table[prop] = {"group": "single" if prop in SINGLE else "multi" if prop in MULTI else "other",
                       "claims": len(rows), "true_rate": rounded(len(trues) / len(rows)) if rows else None,
                       "fp_wrong": rounded(sum(wrong) / len(wrong)) if wrong else None, "n_wrong": len(wrong),
                       "fp_unknown": rounded(sum(unknown) / len(unknown)) if unknown else None,
                       "n_unknown": len(unknown), "fn_true": rounded(1 - sum(trues) / len(trues)) if trues else None,
                       "accepted_fdr": rounded(1 - sum(c["truth"] for c in accepted) / len(accepted))
                       if accepted else None}
    return table


_CLAIMS = None


def _init(claims):
    global _CLAIMS
    _CLAIMS = claims


def _split(repeat):
    return run_split(_CLAIMS, repeat)


def g1_on(claims, splits):
    with ProcessPoolExecutor(initializer=_init, initargs=(claims,)) as pool:
        results = list(pool.map(_split, range(splits)))
    rows = aggregate(results)
    certified = {config: rounded(sum(split["uniform"]["0.2"][config]["threshold"] is not None for split in results)
                                 / len(results)) for config in ("q3", "q20", "qa20")}
    return {"g1_alpha_0.1": [{key: row[key] for key in ("target", "mean_gain", "adaptive_tpr", "adaptive_fdr",
                                                        "adaptive_cost")} for row in rows if row["alpha"] == G1_ALPHA],
            "uniform_tpr_alpha_0.2": {config: rows[-1]["uniform"][config]["tpr"] for config in ("q3", "q20", "qa20")},
            "certified_share_alpha_0.2": certified}


def diagnose(claims, splits):
    groups = {"all": claims, "single": [c for c in claims if c["prop"] in SINGLE],
              "multi": [c for c in claims if c["prop"] in MULTI]}
    result = {"relations": {key: by_relation(claims, key) for key in judge_keys(claims)}, "groups": {}}
    for name, rows in groups.items():
        entry = {"claims": len(rows), "true_rate": rounded(sum(c["truth"] for c in rows) / len(rows)) if rows else None,
                 "errors": {key: judge_errors(rows, key) for key in judge_keys(rows)}}
        if name != "all" and rows:
            entry["exploratory_g1"] = g1_on(rows, splits)
        result["groups"][name] = entry
    return result


def report(result):
    lines = ["| 组 | 论断 | 正确率 | 判官 | 记错层误判率 | 不知道层误判率 | 差距 | 与真值一致 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, entry in result["groups"].items():
        for key, errors in entry["errors"].items():
            lines.append(f"| {name} | {entry['claims']} | {entry['true_rate']} | {key} | {errors['fp_wrong']} | "
                         f"{errors['fp_unknown']} | {errors['fp_gap_wrong_unknown']} | {errors['agreement']} |")
    for name in ("single", "multi"):
        g1 = result["groups"][name].get("exploratory_g1")
        if g1:
            lines.append(f"\n{name}：α=0.2 时各统一策略能认证的划分比例 {g1['certified_share_alpha_0.2']}，"
                         f"α=0.1 的增益 {[(row['target'], row['mean_gain']) for row in g1['g1_alpha_0.1']]}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = diagnose(load_claims(args.claims), args.splits)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report(result))


if __name__ == "__main__":
    main()
