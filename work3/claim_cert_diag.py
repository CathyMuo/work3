"""Diagnostics of claim-cert-run-j1 (feedback #66): is the judge's error on confident errors real, or are the PopQA
single-object labels missing correct answers?

Standard library only, CPU only. The relation split below was fixed on 2026-11-29 before any per-relation reading:
PopQA stores one Wikidata object per question, so for relations that usually have several valid objects a correct
answer can be labelled false. Three modes:

    # D1 on a claims file
    python3 -m work3.claim_cert_diag --claims path/to/claims.jsonl [--splits 50] [--out diag.json]
    # factory: D1 on a finished run, acceptance checks and a text bundle of the small files (guide:
    # docs/factory/claim_cert_diag.md); exit 0 on PASS, 1 on FAIL, 2 when an input file is missing
    bash scripts/run_claim_cert_diag.sh --run claim-cert-<name> [--source-run answer-prior-run-v1] [--splits 50]
    # home: split a returned bundle back into files and verify every checksum (exit 1 on a mismatch)
    python3 -m work3.claim_cert_diag --unpack return_bundle.txt --out DIR
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import monotonic

from work3.claim_cert import AUDIT_CELLS, RUN_ID, SOURCE_SUMMARY, SUMMARY
from work3.claim_cert_stats import (G1_ALPHA, aggregate, judge_errors, rounded, run_split)
from work3.wiki_rsi_progress import REPO, progress_root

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


# ----------------------------------------------------------------------------- factory run mode (feedback #67)

AUDIT_ITEMS = 120
BUNDLE = "return_bundle.txt"
BUNDLE_LIMIT = 400_000  # bytes; the return channel takes about 1 MB per block and the factory sends 400 KB batches
BUNDLE_MAGIC = "# work3 claim-cert diag return bundle v1"
SOURCE_RUN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
EXIT_PASS, EXIT_FAIL, EXIT_INPUT = 0, 1, 2


class BundleError(ValueError):
    """The bundle text is structurally broken (no header, a missing END marker, an unsafe path)."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical_text(name, data):
    """Whitespace-insensitive form of a file, so that a pasted copy can still be verified.

    .json: parsed and dumped with sorted keys, compact separators and ASCII escapes. .jsonl: every non-blank line the
    same way, joined by newlines. Other text: whitespace runs collapsed to one space, lines stripped, blank lines
    dropped. Lines are stripped before parsing JSON; in JSON written one object per line or with indentation, the
    whitespace at a line's ends is never inside a string."""
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    dump = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if name.endswith(".json"):
        return dump(json.loads("\n".join(lines)))
    if name.endswith(".jsonl"):
        return "\n".join(dump(json.loads(line)) for line in lines if line)
    return "\n".join(" ".join(line.split()) for line in lines if line)


def canonical_digest(name, data):
    return sha256(canonical_text(name, data).encode("utf-8"))


def repo_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL,
                                       text=True, timeout=10).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def atomic_write(path, data):
    """Write through a temporary file and replace, so a rerun overwrites and an interrupted run leaves no half file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def audit_intact(audit_md, audit_key, summary):
    """The export of feedback #67 is unchanged: 120 items numbered 1-120 in cells 60/20/20/20 under the gate judge."""
    rows = [json.loads(line) for line in audit_key.split("\n") if line.strip()]
    expected_key = "judge" if summary.get("judge_gate") == "external" else "self_judge"
    headings = [int(number) for number in re.findall(r"^## 第 (\d+) 条\s*$", audit_md, flags=re.MULTILINE)]
    return (len(rows) == AUDIT_ITEMS and sorted(row["item"] for row in rows) == list(range(1, AUDIT_ITEMS + 1))
            and Counter(row["cell"] for row in rows) == Counter({cell: size for cell, _, size in AUDIT_CELLS})
            and all(row["judge_key"] == expected_key for row in rows)
            and sorted(headings) == list(range(1, AUDIT_ITEMS + 1)))


def acceptance(claims, result, summary, audit_md, audit_key):
    """The four content checks; a malformed input makes its check false instead of stopping the run."""
    def guarded(test):
        try:
            return bool(test())
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            return False

    same = lambda a, b: json.loads(json.dumps(a)) == json.loads(json.dumps(b))
    groups = result["groups"]
    return {
        "claims_match_summary": guarded(lambda: len(claims) == summary["counts"]["claims"]
                                        and sum(bool(c["truth"]) for c in claims) == summary["counts"]["true"]),
        "judge_errors_match_summary": guarded(
            lambda: same(groups["all"]["errors"]["self_judge"], summary["self_judge"]["errors"])
            and (not summary.get("external_judge")
                 or same(groups["all"]["errors"]["judge"], summary["external_judge"]["errors"]))),
        "relations_all_grouped": guarded(lambda: all(c["prop"] in SINGLE or c["prop"] in MULTI for c in claims)
                                         and groups["single"]["claims"] + groups["multi"]["claims"]
                                         == groups["all"]["claims"]),
        "audit_export_intact": guarded(lambda: audit_intact(audit_md, audit_key, summary)),
    }


def file_record(name, data, compress=False):
    record = {"path": name, "bytes": len(data), "lines": data.count(b"\n") + (bool(data) and not data.endswith(b"\n")),
              "sha256": sha256(data), "canonical_sha256": canonical_digest(name, data)}
    if compress:
        record["gzip_bytes"] = len(gzip.compress(data, 9))  # reported only, never written
    return record


def bundle_section(name, data):
    text = data.decode("utf-8")
    head = (f"===== BEGIN {name} | bytes={len(data)} | sha256={sha256(data)} | "
            f"canonical_sha256={canonical_digest(name, data)} =====")
    newline = "" if not text or text.endswith("\n") else "\n"  # unpack tries both endings against sha256
    return f"{head}\n{text}{newline}===== END {name} =====\n"


def bundle_bytes(header, sections):
    lines = [BUNDLE_MAGIC] + [f"{key}: {value}" for key, value in header.items()]
    return ("\n".join(lines) + "\n" + "".join(bundle_section(name, data) for name, data in sections)).encode("utf-8")


def run_diag(run_dir, source_dir, splits):
    """D1 on a finished run, the acceptance checks and the return bundle. Writes diag.json, diag.md and
    return_bundle.txt under run_dir/audit/ and touches nothing else. Returns (final line, exit code)."""
    started = monotonic()
    run_dir, source_dir = Path(run_dir), Path(source_dir)
    paths = {"claims": run_dir / "claims.jsonl", "summary": run_dir / SUMMARY, "inputs": run_dir / "inputs.json",
             "audit_md": run_dir / "audit" / "audit.md", "audit_key": run_dir / "audit" / "audit_key.jsonl",
             "source_summary": source_dir / SOURCE_SUMMARY}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing input files: " + ", ".join(missing))
    raw = {key: path.read_bytes() for key, path in paths.items()}
    claims = [json.loads(line) for line in raw["claims"].decode("utf-8").split("\n") if line.strip()]
    summary = json.loads(raw["summary"])
    result = diagnose(claims, splits)
    print(report(result), flush=True)
    checks = acceptance(claims, result, summary, raw["audit_md"].decode("utf-8"), raw["audit_key"].decode("utf-8"))
    meta = {"run": run_dir.name, "source_run": source_dir.name, "splits": splits, "repo_revision": repo_revision(),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    not_included = [file_record("claims.jsonl", raw["claims"], compress=True), file_record("audit/audit.md",
                                                                                           raw["audit_md"])]
    diag_md = (report(result) + "\n").encode("utf-8")

    def assemble(within_limit):
        final = {**checks, "bundle_within_limit": within_limit}
        verdict = "PASS" if all(final.values()) else "FAIL"
        diag_json = (json.dumps({**result, "meta": meta, "checks": final}, ensure_ascii=False, indent=2)
                     + "\n").encode("utf-8")
        sections = [("audit/diag.md", diag_md), ("audit/diag.json", diag_json), (SUMMARY, raw["summary"]),
                    ("inputs.json", raw["inputs"]), (f"{source_dir.name}/{SOURCE_SUMMARY}", raw["source_summary"]),
                    ("audit/audit_key.jsonl", raw["audit_key"])]  # the blind-audit answer table stays last
        header = {"run": meta["run"], "source_run": meta["source_run"],
                  "repo_revision": meta["repo_revision"] or "unknown", "created_utc": meta["created_utc"],
                  "verdict": verdict, "checks": json.dumps(final), "not_included": json.dumps(not_included),
                  "sections": json.dumps([name for name, _ in sections])}
        return final, verdict, diag_json, bundle_bytes(header, sections)

    final, verdict, diag_json, bundle = assemble(True)
    if len(bundle) > BUNDLE_LIMIT:  # the flag only lengthens the bundle, so the second pass stays over the limit
        final, verdict, diag_json, bundle = assemble(False)
    out = run_dir / "audit"
    atomic_write(out / "diag.json", diag_json)
    atomic_write(out / "diag.md", diag_md)
    atomic_write(out / BUNDLE, bundle)
    line = {"verdict": verdict, "checks": final, "bundle": str(out / BUNDLE), "bundle_bytes": len(bundle),
            "bundle_sha256": sha256(bundle), "seconds": round(monotonic() - started, 1)}
    return line, EXIT_PASS if verdict == "PASS" else EXIT_FAIL


# ----------------------------------------------------------------------------- home unpack mode

BEGIN = re.compile(r"=====\s*BEGIN\s+(\S+)\s*\|\s*bytes=(\d+)\s*\|\s*sha256=([0-9a-f]{64})\s*\|\s*"
                   r"canonical_sha256=([0-9a-f]{64})\s*=====")
END = re.compile(r"=====\s*END\s+(\S+)\s*=====")
HEADER_JSON = ("checks", "not_included", "sections")


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts) or \
            not re.fullmatch(r"[A-Za-z0-9._/-]+", name):
        raise BundleError(f"unsafe section path {name!r}")
    return path


def parse_bundle(text):
    """Header and sections of a bundle, tolerating surrounding text, CRLF and lost leading or trailing spaces."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = next((index for index, line in enumerate(lines) if line.strip() == BUNDLE_MAGIC), None)
    if start is None:
        raise BundleError("bundle header line not found")
    header, index = {}, start + 1
    while index < len(lines) and not BEGIN.fullmatch(lines[index].strip()):
        key, colon, value = lines[index].strip().partition(":")
        if colon and key.strip() and key.strip() not in header:
            header[key.strip()] = value.strip()
        index += 1
    for key in HEADER_JSON:
        if key in header:
            try:
                header[key] = json.loads(header[key])
            except ValueError:
                pass  # left as text; a damaged header line is reported, not fatal
    sections = []
    while index < len(lines):
        match = BEGIN.fullmatch(lines[index].strip())
        index += 1
        if not match:
            continue  # text between or after sections
        name, size, raw_sha, canonical_sha = match.group(1), int(match.group(2)), match.group(3), match.group(4)
        safe_relative(name)
        body = []
        while index < len(lines) and not END.fullmatch(lines[index].strip()):
            if BEGIN.fullmatch(lines[index].strip()):
                raise BundleError(f"{name}: END marker missing before the next section")
            body.append(lines[index])
            index += 1
        if index >= len(lines):
            raise BundleError(f"{name}: END marker missing (truncated bundle?)")
        if END.fullmatch(lines[index].strip()).group(1) != name:
            raise BundleError(f"{name}: END marker names another section")
        index += 1
        if any(section["path"] == name for section in sections):
            raise BundleError(f"{name}: section appears twice")
        sections.append({"path": name, "bytes": size, "sha256": raw_sha, "canonical_sha256": canonical_sha,
                         "body": body})
    return header, sections


def unpack(bundle_path, out_dir):
    """Write each section under out_dir (a section whose canonical checksum fails goes to <path>.mismatch) and
    return a report; report["ok"] is false when any checksum fails or a listed section is missing."""
    header, sections = parse_bundle(Path(bundle_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    rows = []
    for section in sections:
        body = section["body"]
        candidates = ["\n".join(body) + "\n", "\n".join(body)] if body else [""]
        exact = next((text for text in candidates if sha256(text.encode("utf-8")) == section["sha256"]), None)
        content = exact if exact is not None else candidates[0]
        try:
            canonical_ok = canonical_digest(section["path"], content) == section["canonical_sha256"]
        except ValueError:
            canonical_ok = False  # a JSON section that no longer parses
        target = out_dir / safe_relative(section["path"])
        if not canonical_ok:
            target = target.with_name(target.name + ".mismatch")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        rows.append({"path": section["path"], "bytes": section["bytes"], "sha256_ok": exact is not None,
                     "canonical_ok": canonical_ok, "written": str(target)})
    listed = header.get("sections") if isinstance(header.get("sections"), list) else []
    missing = [name for name in listed if name not in {row["path"] for row in rows}]
    mismatch = [row["path"] for row in rows if not row["canonical_ok"]]
    return {"ok": bool(rows) and not mismatch and not missing, "verdict": header.get("verdict"),
            "checks": header.get("checks"), "not_included": header.get("not_included"),
            "header": {key: value for key, value in header.items() if key not in ("checks", "not_included")},
            "sections": rows, "canonical_mismatch": mismatch, "missing_sections": missing,
            "last_section": rows[-1]["path"] if rows else None}


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", type=Path, help="mode 1: D1 on a claims.jsonl file")
    parser.add_argument("--run", help="mode 2 (factory): the finished claim-cert-<name> run under $WIKI_RSI_ROOT")
    parser.add_argument("--unpack", type=Path, help="mode 3 (home): a returned return_bundle.txt")
    parser.add_argument("--source-run", default="answer-prior-run-v1", help="mode 2: the answer-prior run")
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--out", type=Path, help="mode 1: diag.json to write; mode 3: directory for the files")
    args = parser.parse_args(argv)
    modes = [name for name in ("claims", "run", "unpack") if getattr(args, name) is not None]
    if len(modes) != 1:
        parser.error("choose exactly one of --claims PATH, --run claim-cert-<name>, --unpack BUNDLE")
    if args.splits < 1:
        parser.error("--splits must be at least 1")
    if args.claims is not None:
        result = diagnose(load_claims(args.claims), args.splits)
        if args.out:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(report(result))
        return EXIT_PASS
    if args.run is not None:
        if not RUN_ID.fullmatch(args.run):
            parser.error("--run must be claim-cert-<name> (lowercase letters, digits, dashes)")
        if not SOURCE_RUN.fullmatch(args.source_run):
            parser.error("--source-run must be a run name (lowercase letters, digits, dashes)")
        if args.out is not None:
            parser.error("--run writes under <run>/audit/ and takes no --out")
        try:
            line, code = run_diag(progress_root() / args.run, progress_root() / args.source_run, args.splits)
        except FileNotFoundError as error:
            print(f"claim_cert_diag: {error}", file=sys.stderr)
            return EXIT_INPUT
        print(json.dumps(line, ensure_ascii=False), flush=True)
        return code
    if args.out is None:
        parser.error("--unpack requires --out DIR")
    try:
        result = unpack(args.unpack, args.out)
    except BundleError as error:
        print(f"claim_cert_diag: {error}", file=sys.stderr)
        return EXIT_INPUT
    for key in ("verdict", "checks", "not_included"):
        print(f"{key}: {json.dumps(result[key], ensure_ascii=False)}")
    for row in result["sections"]:
        print(f"{row['path']}: bytes={row['bytes']} sha256={'ok' if row['sha256_ok'] else 'differs'} "
              f"canonical={'ok' if row['canonical_ok'] else 'MISMATCH'} -> {row['written']}")
    print(json.dumps({"ok": result["ok"], "sections": len(result["sections"]),
                      "canonical_mismatch": result["canonical_mismatch"],
                      "missing_sections": result["missing_sections"], "last_section": result["last_section"],
                      "out": str(args.out)}, ensure_ascii=False))
    return EXIT_PASS if result["ok"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
