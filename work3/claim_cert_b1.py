"""Plan B, second experiment (claim_cert_b1_v1): at the same certified error rate and the same mean retrieval cost,
does reading a few passages first and more only for uncertain claims keep more true claims than reading the same
number of passages for every claim? Claims are FEVER statements (or, with --testbed hover, HoVer claims) with their
human labels; passages come from the stored wiki-18 E5 vectors (never re-encoded). Frozen protocol:
research/protocols/claim_cert_b1.md (HoVer: amendments 3 and 4). Factory guides: docs/factory/claim_cert_b1.md (FEVER,
finished) and docs/factory/claim_cert_b1_hover.md (HoVer).

    # factory, 4 GPUs: pre-audit run on the pre-audit pool (no gains, retention or thresholds are written anywhere)
    bash scripts/run_claim_cert_b1.sh pilot --id claim-cert-b1-pilot1 --data-root DIR --corpus ... --verifier ...
    # factory, 4 GPUs: formal run; refuses to start without a PASS pilot of the same code and a PASS pre-audit record
    bash scripts/run_claim_cert_b1.sh run --id claim-cert-b1-run1 --pilot-run claim-cert-b1-pilot1 --data-root ...
    # home, CPU: Markdown from returned JSON (blind-audit samples or a summary); the pre-audit record
    python3 -m work3.claim_cert_b1 render --samples audit_samples_1.jsonl audit_samples_2.jsonl --out audit.md
    python3 -m work3.claim_cert_b1 render --summary run_summary.json --out report.md
    python3 -m work3.claim_cert_b1 preaudit --labels LABELS.jsonl --key audit_key.jsonl --summary pilot_summary.json \
        --pilot-run claim-cert-b1-pilot1 [--corrections FIX.jsonl] --out research/protocols/claim_cert_b1_preaudit.json
    # HoVer (backup testbed, amendments 3 and 4): same commands with --testbed hover, run names
    # claim-cert-b1-hover-<name>, the data folder datasets/hover/ of this repository (--dataset-dir to change it)
    # instead of --data-root, and the pre-audit record research/protocols/claim_cert_b1_hover_preaudit.json
    bash scripts/run_claim_cert_b1.sh pilot --testbed hover --id claim-cert-b1-hover-pilot1 --corpus ... --verifier ...

Exit codes: 0 PASS (pilot) or a research verdict (run); 1 FAIL or INCOMPLETE by validity (the bundles are still
written); 2 bad arguments or a refused start (nothing written); 3 stopped by an error (incomplete.json written).
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from work3.answer_prior import (PREPARE_ID, PREPARE_SUMMARY, Stages, model_inputs, stop_workers, versions,
                                visible_gpus, wait_all)
from work3.answer_prior_text import split_contents
from work3.claim_cert import stored_shards
from work3.claim_cert_b1_inventory import HOVER_DIR
from work3.claim_cert_b1_inventory import RULES as DATA_RULES
from work3.claim_cert_b1_inventory import backup_issues, order, resolve, scan_dataset, truth_of
from work3.claim_cert_b1_stats import (AUC_MIN, AUDIT_CELLS, CHOICE, JUDGE_CUT, PARSED_MIN, PROTOCOL, SPLITS,
                                       VERDICT_NAMES, YES_NO, aggregate, audit_cell, decide, depth_curve,
                                       judge_calibration, judge_errors, preaudit_readout, readings, review_items,
                                       round_floats, run_split)
from work3.claim_cert_diag import BUNDLE, BUNDLE_LIMIT, atomic_write, bundle_bytes, sha256
from work3.claim_cert_stats import auc
from work3.wiki_rsi_progress import REPO, Progress, atomic_json, progress_root

PHASE = "claim_cert"  # progress phase shown on the board (stage timeline)
RUN_ID = re.compile(r"claim-cert-b1-[a-z0-9][a-z0-9-]{0,40}")
HOVER_RUN_ID = re.compile(r"claim-cert-b1-hover-[a-z0-9][a-z0-9-]{0,34}")  # HoVer runs are named apart from FEVER's
TESTBEDS = ("fever", "hover")
HEX64 = re.compile(r"[0-9a-f]{64}")
MAX_GPUS = 4
LIMITS = {"pilot": 90 * 60, "run": 4 * 3600}
ARMS = ("primary", "secondary")  # Qwen3-4B; Qwen3-32B, which is also the judge
SUMMARIES = {"pilot": "pilot_summary.json", "run": "run_summary.json"}
SAMPLES = ("audit_samples_1", "audit_samples_2")
SAMPLE_SPLIT, AUDIT_PASSAGES, AUDIT_CHARS = 60, 5, 600
PREAUDIT = REPO / "research" / "protocols" / "claim_cert_b1_preaudit.json"
PREAUDIT_HOVER = REPO / "research" / "protocols" / "claim_cert_b1_hover_preaudit.json"
EXIT_PASS, EXIT_FAIL, EXIT_INPUT, EXIT_INCOMPLETE = 0, 1, 2, 3
# Every code file the readings depend on; the pre-audit record and the documents are outside the fingerprint.
CODE_FILES = ("scripts/run_claim_cert_b1.sh", "work3/answer_prior_corpus.py", "work3/answer_prior_encode.py",
              "work3/answer_prior_text.py", "work3/claim_cert.py", "work3/claim_cert_b1.py",
              "work3/claim_cert_b1_inventory.py", "work3/claim_cert_b1_stats.py", "work3/claim_cert_b1_workers.py",
              "work3/claim_cert_diag.py", "work3/claim_cert_stats.py", "work3/claim_cert_workers.py")
# The read-only inventory (commit 325544e, factory feedback #69). Checked at every start; a mismatch stops the run.
FROZEN = {
    "dataset": "fever",
    "files": {"dev.jsonl": {"rows": 10444,
                            "sha256": "1440ed60ab8faa25f7c39ac7482b0d3a670ddbab7e78a594cbc8e68bb64bee5e"},
              "train.jsonl": {"rows": 104966,
                              "sha256": "b4285a1360d33b94823e32d6ab69a5070a2ef2ce412d23d54381fe8e924117b4"}},
    "status": "resolved",
    "formal": {"claims": 10241, "true": 5094, "false": 5147,
               "keys_sha256": "3c851aca381d057ff9908cd66b1f92df83b317b4f0101e00dac7644edd137d24"},
    "pilot": {"claims": 4000, "true": 2000, "false": 2000,
              "keys_sha256": "cb48b6b04dad516800d4a6b583f9030fd9d5a88112af357d7f8f20f6096c91a8"},
    "reserve": {"claims": 93695, "true": 68574, "false": 25121,
                "keys_sha256": "bca881cbc53ba4b545c62247fb4168c927d1fc05f00f7f75a42e7f5c7cd365c0"},
}
# Amendment 4: the read-only HoVer inventory (feedback #72; run claim-cert-b1-inventory-hover on commit 56c6399, the
# receipt checked at home), written before any HoVer retrieval or score. Checked at every start; a mismatch stops
# the run.
# The two files are the official release files, unchanged (CC BY-SA 4.0), in datasets/hover/ of this repository.
FROZEN_HOVER = {
    "dataset": "hover",
    "backup": True,   # NOT_SUPPORTED reads as false; one labelled train and one labelled dev file (claim, uid, label)
    "files": {
        "hover_dev_release_v1.1.json": {
            "rows": 4000, "sha256": "67c14858f2d7fcdb96b6fe3d538ffcd6f76e3ba594aa2c0cd4359f601101e89d"},
        "hover_train_release_v1.1.json": {
            "rows": 18171, "sha256": "1f1cd57abd616fa00c70bdc575ce77c16fc6cf1a6cffd5ff87c208030a336bb6"}},
    "status": "resolved",
    "r2": {"texts_with_opposite_labels": 11, "rows_dropped_for_opposite_labels": 23, "duplicate_rows_dropped": 144,
           "train_rows_sharing_text_with_dev": 0, "rows_without_text": 0},
    "r3": {"branch": "dev+train", "from_dev": 3977, "from_train": 4023},
    "r6": {"true_share_before": 0.5494, "balanced": False, "rows_removed": 0},
    "formal": {"claims": 8000, "true": 4395, "false": 3605,
               "keys_sha256": "ed6c7c66a2ea9ed5ef02018f620753580e06298a361dd54462b439e886a12bd3"},
    "pilot": {"claims": 4000, "true": 2000, "false": 2000,
              "keys_sha256": "ed64c457ff3e13deea4e706cc133bfbc8a38d9d26a42fb193d0a47b5c01367b5"},
    "reserve": {"claims": 10004, "true": 6491, "false": 3513,
                "keys_sha256": "5b43e93e41f8ff0fb3062696444ce9d683e6d45c0842549c4eae6628f0642634"},
    "units": 4272,    # split units of the formal set: claims of one hpqa_id move together (amendment 3, item 3)
}
STAGE_PLAN = {
    "pilot": [("preflight", 240, False, False), ("search", 180, False, False), ("primary", 240, False, False),
              ("secondary", 360, False, False), ("checks", 60, False, False), ("export", 30, False, False),
              ("bundle", 10, False, False)],
    "run": [("preflight", 240, False, False), ("search", 300, False, False), ("primary", 600, False, False),
            ("secondary", 900, False, False), ("analysis", 300, False, False), ("bundle", 10, False, False)],
}


class Refused(ValueError):
    """A precondition of the formal run does not hold; nothing is written."""


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ascii_json(data):
    return (json.dumps(data, ensure_ascii=True, indent=2) + "\n").encode("ascii")


def ascii_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode("ascii")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stop(signum, _frame):
    raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")


# ----------------------------------------------------------------------------- data, code fingerprint

def load_sets(root, frozen=FROZEN, rules=DATA_RULES):
    """(check, claims): the frozen inventory compared field by field, and the formal and pre-audit claims as
    {key, text, truth} (plus group, the hpqa_id group key, when the claim has one). The sealed reserve is only counted
    and hashed; none of its claims leaves this function. A frozen inventory with "backup" (HoVer, amendment 4) also
    reads NOT_SUPPORTED as false and compares the file layout, the R2, R3 and R6 counts and the split units."""
    backup = bool(frozen.get("backup"))
    report, records = scan_dataset(Path(root), frozen["dataset"])
    files = {stats["file"]: {"rows": stats.get("rows"), "sha256": stats.get("sha256")} for stats in report["files"]}
    resolution = resolve(records, rules=rules, backup=backup, with_keys=True) if records else None
    sets = {} if resolution is None else {"formal": resolution["formal"], "pilot": resolution["r4"]["pilot"],
                                          "reserve": resolution["r5"]["reserve"]}
    fields = ("claims", "true", "false", "keys_sha256")
    found = {"files": files, "status": None if resolution is None else resolution["status"],
             "r7_size_ok": bool(resolution and resolution["r7"]["size_ok"]),
             **{name: {field: value.get(field) for field in fields} for name, value in sets.items()}}
    check = {"files": all(files.get(name) == expected for name, expected in frozen["files"].items()),
             "status": found["status"] == frozen["status"],
             **{name: found.get(name) == frozen[name] for name in ("formal", "pilot", "reserve")}}
    claims = {}
    if resolution is not None:
        by_key = {record["key"]: record for record in records}
        for name in ("formal", "pilot"):
            claims[name] = []
            for key in resolution["keys"][name]:
                record = by_key[key]
                claim = {"key": key, "text": record["text"].strip(),
                         "truth": truth_of(record["labels"], backup) == "true"}
                if record.get("group"):
                    claim["group"] = record["group"]
                claims[name].append(claim)
    if backup:
        units = len({claim.get("group") or claim["key"] for claim in claims.get("formal", [])})
        found.update(units=units if resolution is not None else None,
                     **{name: None if resolution is None else resolution[name] for name in ("r2", "r3", "r6")})
        check.update(testbed_files=bool(report.get("present")) and not backup_issues(report),
                     **{name: found[name] == frozen[name] for name in ("r2", "r3", "r6", "units")})
    return {"matches": all(check.values()), "fields": check, "found": found}, claims


def code_fingerprint(root=REPO, files=CODE_FILES):
    """SHA-256 of every code file, sorted by path, combined into one digest."""
    digests = {path: sha256((Path(root) / path).read_bytes()) for path in sorted(files)}
    combined = sha256("".join(f"{path}\t{digest}\n" for path, digest in digests.items()).encode("ascii"))
    return combined, digests


# ----------------------------------------------------------------------------- GPU backend (factory)

def spawn(kind, name, plan, rank, devices, directory):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": devices, "TOKENIZERS_PARALLELISM": "true"}
    command = [sys.executable, "-m", "work3.claim_cert_b1", "worker", "--kind", kind, "--plan", str(plan),
               "--rank", str(rank)]
    log = (directory / f"worker-{name}-{rank}.log").open("wb")
    try:
        return subprocess.Popen(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    finally:
        log.close()


def worker_main(args):
    from work3 import claim_cert_b1_workers as workers

    if args.kind == "search":
        workers.search_worker(args)
    elif args.kind == "verify":
        workers.verify_worker(args)
    else:
        raise ValueError(args.kind)


class GpuBackend:
    """Search on the stored shards and the two verifier arms, each as worker processes on the visible GPUs."""

    def __init__(self, context):
        self.context = context

    def search(self, claims):
        import numpy as np

        context = self.context
        directory, gpus, stages, shards = context["directory"], context["gpus"], context["stages"], context["shards"]
        atomic_json(directory / "queries.json", [claim["text"] for claim in claims])  # stays at the factory
        expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                            "encoder_version")}
        if expected["model_sha256"] != context["model_sha256"]["e5"]:
            raise ValueError("--e5 differs from the model that encoded the stored shards")
        if expected["corpus_range_sha256"] != context["corpus_sha256"]:
            raise ValueError("the stored shards were encoded from a different corpus")
        assignments = [[{"manifest": shard["manifest"], "vectors": shard["vectors"]}
                        for shard in shards[rank::len(gpus)]] for rank in range(len(gpus))]
        plan = directory / "plan-search.json"
        atomic_json(plan, {"model": context["models"]["e5"], "queries": str(directory / "queries.json"),
                           "assignments": assignments, "expected_manifest": expected, "directory": str(directory)})
        stages.start("search", total=len(shards))
        workers = []
        try:
            workers = [spawn("search", "search", plan, rank, device, directory) for rank, device in enumerate(gpus)
                       if assignments[rank]]
            wait_all(workers, context, "claim_cert_b1_search", "status-search-*.json", "search")
        finally:
            stop_workers(workers)
        parts = [np.load(directory / f"search-part-{rank}.npz") for rank in range(len(gpus)) if assignments[rank]]
        ids = np.concatenate([part["ids"] for part in parts], axis=1)
        scores = np.concatenate([part["scores"] for part in parts], axis=1)
        scores = np.where(ids >= 0, scores, -np.inf)
        best = np.argsort(-scores, axis=1, kind="stable")[:, :20]
        ids = np.take_along_axis(ids, best, 1)
        np.savez(directory / "search.npz", ids=ids)  # rows follow the claims list
        return [[int(doc) for doc in row] for row in ids]

    def verify(self, claims, arm):
        context = self.context
        directory, gpus, stages = context["directory"], context["gpus"], context["stages"]
        tp = 1 if arm == "primary" else context["judge_tp"]
        groups = [",".join(gpus[index:index + tp]) for index in range(0, len(gpus) - tp + 1, tp)]
        atomic_json(directory / f"claims-{arm}.json",
                    [{"key": claim["key"], "row": row, "claim": claim["text"]} for row, claim in enumerate(claims)])
        plan = directory / f"plan-{arm}.json"
        atomic_json(plan, {"model": context["models"]["verifier" if arm == "primary" else "judge"], "tag": arm,
                           "tp": tp, "ranks": len(groups), "claims": str(directory / f"claims-{arm}.json"),
                           "search": str(directory / "search.npz"), "corpus": context["corpus"],
                           "offsets": context["offsets"], "directory": str(directory), **context["batching"]})
        stages.start(arm, total=len(claims))
        workers = []
        try:
            workers = [spawn("verify", arm, plan, rank, devices, directory) for rank, devices in enumerate(groups)]
            wait_all(workers, context, f"claim_cert_b1_{arm}", f"status-{arm}-*.json", arm)
        finally:
            stop_workers(workers)
        rows = {}
        for rank in range(len(groups)):
            with (directory / f"{arm}-{rank}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    item = json.loads(line)
                    rows[item["key"]] = item
        if set(rows) != {claim["key"] for claim in claims}:
            raise ValueError(f"{arm}: {len(rows)} scored claims for {len(claims)} planned")
        truncated = sum(load(path).get("truncated", 0) for path in directory.glob(f"status-{arm}-*.json"))
        return rows, {"truncated_prompts": truncated, "groups": groups}

    def passages(self, docs):
        from work3.answer_prior_corpus import Corpus

        corpus = Corpus(self.context["corpus"], self.context["offsets"])
        try:
            return {doc: corpus.get(doc) for doc in sorted(docs)}
        finally:
            corpus.close()


def gpu_setup(args):
    """Check the prepared corpus, hash the three models and the stored shards; returns a setup callable."""
    def setup(directory, stages, deadline):
        prepare_dir = progress_root() / PREPARE_ID
        prepared = load(prepare_dir / PREPARE_SUMMARY)
        if prepared.get("verdict") != "READY":
            raise ValueError(f"prepare verdict is {prepared.get('verdict')}")
        corpus = Path(args.corpus).resolve(strict=True)
        if str(corpus) != prepared["corpus"]["path"] or corpus.stat().st_size != prepared["corpus"]["bytes"]:
            raise ValueError("--corpus differs from the prepared corpus")
        models, model_sha256 = {}, {}
        for name, path in (("verifier", args.verifier), ("judge", args.judge), ("e5", args.e5)):
            models[name], model_sha256[name] = model_inputs(path)
        found = versions()
        if found["vllm"] is None or found["torch"] is None:
            raise RuntimeError(f"vllm and torch are required; found {found}")
        shards = stored_shards(args.index_root)
        gpus = visible_gpus(args.gpus)
        if args.judge_tp > len(gpus) or len(gpus) % args.judge_tp:
            raise ValueError("--judge-tp must divide the number of GPUs")
        batching = {"gpu_memory": args.gpu_memory, "max_num_seqs": args.max_num_seqs,
                    "max_batched_tokens": args.max_batched_tokens, "chunk": args.chunk}
        context = {"directory": directory, "gpus": gpus, "deadline": deadline, "stages": stages, "bm25": None,
                   "models": models, "model_sha256": model_sha256, "corpus": str(corpus),
                   "offsets": str(prepare_dir / "offsets.npy"), "corpus_sha256": prepared["corpus"]["range_sha256"],
                   "shards": shards, "judge_tp": args.judge_tp, "batching": batching}
        provenance = {"model_sha256": model_sha256, "models": {name: Path(path).name for name, path in models.items()},
                      "corpus_range_sha256": prepared["corpus"]["range_sha256"], "versions": found,
                      "judge_tp": args.judge_tp, "batching": batching, "gpus": len(gpus),
                      "index_shards": [Path(shard["manifest"]).name for shard in shards]}
        return GpuBackend(context), provenance
    return setup


# ----------------------------------------------------------------------------- records and analysis

def assemble(claims, scored):
    """One record per claim (no claim text, no passages): key, label and both arms' readings."""
    records = []
    for claim in claims:
        row = {"key": claim["key"], "truth": claim["truth"]}
        if claim.get("group"):
            row["group"] = claim["group"]
        for arm in ARMS:
            item = scored[arm][claim["key"]]
            row[arm] = {field: item[field] for field in ("scores", "pn", "choice", "parsed")}
        records.append(row)
    return records


def parse_rates(records, arm):
    return {config: sum(bool(row[arm]["parsed"][config]) for row in records) / len(records) if records else 0.0
            for config in YES_NO + CHOICE}


def arm_claims(records, arm):
    """Per-claim inputs of the analysis; a claim with a group key (HoVer) carries it, so that the 50 splits keep the
    claims of one group together."""
    return [{"key": row["key"], "truth": row["truth"], "scores": row[arm]["scores"], "pn": row[arm]["pn"],
             "judge": row["secondary"]["scores"]["c20"] >= JUDGE_CUT, **({"group": row["group"]} if "group" in row
                                                                         else {})} for row in records]


_ARMS, _NEI = None, None


def _init(arms, nei):
    global _ARMS, _NEI
    _ARMS, _NEI = arms, nei


def _split(job):
    arm, repeat, label_key = job
    return run_split(_ARMS[arm], repeat, label_key, nei=_NEI[arm])


def analyse(records, splits):
    """The formal analysis (protocol sections 5-8 and 12): both arms on the dataset labels, the primary arm on the
    judge's labels (S2), judge errors (S1) and the depth curve (S4)."""
    arms = {arm: arm_claims(records, arm) for arm in ARMS}
    rates = {arm: parse_rates(records, arm) for arm in ARMS}
    nei = {arm: all(rates[arm][config] >= PARSED_MIN for config in CHOICE) for arm in ARMS}
    jobs = [(arm, repeat, "truth") for arm in ARMS for repeat in range(splits)]
    jobs += [("primary", repeat, "judge") for repeat in range(splits)]
    with ProcessPoolExecutor(max_workers=max(1, min(32, os.cpu_count() or 1, len(jobs))), initializer=_init,
                             initargs=(arms, nei)) as pool:
        results = list(pool.map(_split, jobs))
    grouped = {}
    for (arm, _, label_key), result in zip(jobs, results):
        grouped.setdefault((arm, label_key), []).append(result)
    output = {"splits": splits, "arms": {}}
    for arm in ARMS:
        aggregated = aggregate(grouped[(arm, "truth")])
        output["arms"][arm] = {"nei_usable": nei[arm], "parsed": rates[arm], "aggregate": aggregated,
                               "readings": readings(aggregated), "depth": depth_curve(arms[arm])}
    rows = [{"truth": row["truth"], "judge": row["secondary"]["scores"]["c20"] >= JUDGE_CUT,
             "judge_c0": row["secondary"]["scores"]["c0"], "primary_c0": row["primary"]["scores"]["c0"]}
            for row in records]
    output["judge"] = {"errors": judge_errors(rows), "calibration": judge_calibration(grouped[("primary", "judge")])}
    return output


# ----------------------------------------------------------------------------- pre-audit export (pilot)

def audit_export(records, texts, search, passages_of):
    """Blind-audit samples by cell (dataset label x judge on c20), the per-item checksums and the answer table."""
    pools = {}
    for row in records:
        pools.setdefault(audit_cell(row["truth"], row["secondary"]["scores"]["c20"] >= JUDGE_CUT), []).append(row)
    chosen = []
    for cell, size in AUDIT_CELLS:
        pool = sorted(pools.get(cell, []), key=lambda row: order("audit", row["key"]))
        chosen += [(cell, row) for row in pool[:size]]
    chosen.sort(key=lambda item: order("audit_order", item[1]["key"]))
    contents = passages_of({doc for _, row in chosen for doc in search[row["key"]][:AUDIT_PASSAGES]})
    samples, checksums, key_rows = {name: [] for name in SAMPLES}, [], []
    for number, (cell, row) in enumerate(chosen, 1):
        passages = []
        for rank, doc in enumerate(search[row["key"]][:AUDIT_PASSAGES], 1):
            title, text = split_contents(contents[doc])
            passages.append({"rank": rank, "title": (title or "").strip(),
                             "text": " ".join(text.split())[:AUDIT_CHARS]})
        line = json.dumps({"item": number, "claim": texts[row["key"]], "passages": passages}, ensure_ascii=True)
        name = SAMPLES[0] if number <= SAMPLE_SPLIT else SAMPLES[1]
        samples[name].append(line)
        checksums.append({"item": number, "file": f"{name}.jsonl", "sha256": sha256(line.encode("ascii"))})
        key_rows.append({"item": number, "key": row["key"], "cell": cell, "truth": row["truth"],
                         **{f"{arm}_{config}": round(row[arm]["scores"][config], 4)
                            for arm in ARMS for config in ("c0", "c20")}})
    totals = {cell: len(pools.get(cell, [])) for cell, _ in AUDIT_CELLS}
    sampled = {cell: sum(item[0] == cell for item in chosen) for cell, _ in AUDIT_CELLS}
    return samples, checksums, key_rows, {"pool": totals, "sampled": sampled, "items": len(chosen)}


def testbed_field(inputs):
    """{"testbed": "hover"} for the backup testbed; nothing for FEVER, whose summaries stay as they were."""
    return {"testbed": inputs["testbed"]} if "testbed" in inputs else {}


def write_bundle(path, header, sections):
    for name, data in sections:
        if not data.isascii():
            raise ValueError(f"{name} is not ASCII")
    data = bundle_bytes(header, sections)
    atomic_write(path, data)
    return {"path": str(path), "bytes": len(data), "sha256": sha256(data)}


# ----------------------------------------------------------------------------- driver

def read_pilot(run, testbed="fever"):
    path = progress_root() / run / SUMMARIES["pilot"]
    if not path.is_file():
        raise Refused(f"no pilot summary at {path}")
    summary = load(path)
    if summary.get("phase") != "pilot" or summary.get("verdict") != "PASS":
        raise Refused(f"{run} is not a PASS pilot (verdict {summary.get('verdict')})")
    if (summary.get("testbed") or "fever") != testbed:  # only HoVer summaries carry the field
        raise Refused(f"{run} is a pilot of the {summary.get('testbed') or 'fever'} testbed, not {testbed}")
    return summary


def read_preaudit(path, pilot_run, fingerprint, testbed="fever"):
    """The pre-audit record must be in the repository, say PASS, carry the frozen blind labels' SHA-256, belong to this
    testbed (only HoVer records name it) and point at the pilot run of this code."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no pre-audit record at {path}: the formal run waits for the label pre-audit")
    record = load(path)
    pilot = record.get("pilot") if isinstance(record.get("pilot"), dict) else {}
    problems = [name for name, ok in (
        ("record", record.get("record") == "label_pre_audit"), ("protocol", record.get("protocol") == PROTOCOL),
        ("decision", record.get("decision") == "PASS"),
        ("frozen_labels_sha256", bool(HEX64.fullmatch(str(record.get("frozen_labels_sha256"))))),
        ("pilot.run", pilot.get("run") == pilot_run), ("pilot.code_fingerprint", pilot.get("code_fingerprint")
                                                       == fingerprint),
        ("testbed", (record.get("testbed") or "fever") == testbed)) if not ok]
    if problems:
        raise Refused("the pre-audit record does not allow this run: " + ", ".join(problems))
    return record, sha256(path.read_bytes())


def execute(phase, run_id, setup, data_root, pilot_run=None, preaudit=None, frozen=None, rules=DATA_RULES,
            splits=None, testbed="fever"):
    """One pilot or formal run under $WIKI_RSI_ROOT/<run_id>/. Returns (final line, exit code). `testbed` picks the
    frozen inventory when none is given; data_root is the folder that holds the dataset folder named by it."""
    if frozen is None:
        frozen = FROZEN_HOVER if testbed == "hover" else FROZEN
    started = monotonic()
    directory = progress_root() / run_id
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()
    progress = Progress(directory, PHASE)
    stages = Stages(progress, STAGE_PLAN[phase])
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with progress.heartbeat():
            line, code = experiment(phase, run_id, directory, stages, setup, data_root, pilot_run, preaudit, frozen,
                                    rules, splits or SPLITS[phase], started, testbed)
            ok = code == EXIT_PASS
            progress.update("done" if ok else "blocked", len(stages.rows), len(stages.rows),
                            detail=f"claim_cert_b1_{phase}_{line['verdict'].lower().replace('-', '_')}",
                            metrics={"active_gpus": 0}, stages=stages.snapshot())
            return line, code
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc()
        atomic_json(directory / "incomplete.json", {"verdict": "INCOMPLETE", "phase": phase,
                                                    "repo_revision": progress.commit, "error": str(error)[:2000]})
        stages.fail_running()
        progress.update("failed", detail=f"claim_cert_b1_{phase}_incomplete", stages=stages.snapshot())
        return {"phase": phase, "verdict": "INCOMPLETE", "error": str(error)[:500], "run": run_id,
                "seconds": round(monotonic() - started, 1)}, EXIT_INCOMPLETE
    finally:
        signal.signal(signal.SIGTERM, previous)


def experiment(phase, run_id, directory, stages, setup, data_root, pilot_run, preaudit, frozen, rules, splits,
               started, testbed="fever"):
    stages.start("preflight")
    stages.push(detail=f"claim_cert_b1_{phase}_preflight")
    fingerprint, code_files = code_fingerprint()
    reference = read_pilot(pilot_run, testbed) if phase == "run" else None
    data, claims = load_sets(data_root, frozen, rules)
    atomic_write(directory / "data_check.json", ascii_json(data))
    if not data["matches"]:
        raise ValueError("data differ from the frozen inventory: " + json.dumps(data["fields"]))
    claims = claims["pilot" if phase == "pilot" else "formal"]
    backend, provenance = setup(directory, stages, started + LIMITS[phase])
    provenance = {"protocol": PROTOCOL, "repo_revision": stages.progress.commit, "code_fingerprint": fingerprint,
                  "code_files": code_files, **provenance}
    if phase == "run":
        before = reference["provenance"]
        for key in ("code_fingerprint", "model_sha256", "corpus_range_sha256"):
            if before.get(key) != provenance[key]:
                raise ValueError(f"the pilot {pilot_run} differs in {key}")
    inputs = {"provenance": provenance, "phase": phase, "run": run_id, "pilot_run": pilot_run, "claims": len(claims),
              "true": sum(claim["truth"] for claim in claims), "data": data["found"],
              **({"testbed": testbed} if testbed != "fever" else {})}
    atomic_write(directory / "inputs.json", ascii_json(inputs))
    stages.finish("preflight", note=f"{len(claims):,} 条论断")
    stages.start("search")
    found = backend.search(claims)
    search = {claim["key"]: ids for claim, ids in zip(claims, found)}
    stages.finish("search", note=f"{len(claims):,} 条查询")
    scored, meta = {}, {}
    for arm in ARMS:
        stages.start(arm)
        stages.push(detail=f"claim_cert_b1_{arm}")
        scored[arm], meta[arm] = backend.verify(claims, arm)
        stages.finish(arm, note="已完成")
    records = assemble(claims, scored)
    atomic_write(directory / "claims.jsonl", ascii_lines(records))  # stays at the factory
    rates = {arm: parse_rates(records, arm) for arm in ARMS}
    truth = [row["truth"] for row in records]
    common = {"search_filled": all(len(ids) == 20 and min(ids) >= 0 for ids in found) and len(found) == len(claims),
              "primary_parsed": all(rates["primary"][config] >= PARSED_MIN for config in YES_NO),
              "primary_auc": (auc([row["primary"]["scores"]["c20"] for row in records], truth) or 0.0) >= AUC_MIN}
    counts = {"claims": len(records), "true": sum(truth), "false": len(truth) - sum(truth)}
    lite = {key: provenance[key] for key in ("code_fingerprint", "model_sha256", "corpus_range_sha256", "versions",
                                             "judge_tp", "batching", "repo_revision")}
    truncated = {arm: meta[arm].get("truncated_prompts", 0) for arm in ARMS}
    if phase == "pilot":
        return pilot_finish(run_id, directory, stages, records, claims, search, backend, common, rates, counts, lite,
                            truncated, inputs, started)
    return run_finish(run_id, pilot_run, directory, stages, records, common, rates, counts, lite, truncated, inputs,
                      preaudit, data, splits, started)


def pilot_finish(run_id, directory, stages, records, claims, search, backend, common, rates, counts, provenance,
                 truncated, inputs, started):
    """Technical checks, blind-audit export and three bundles. No retention, threshold or gain leaves this function:
    the formal analysis runs once on the pool to prove it works and its result is dropped."""
    stages.start("checks")
    stages.push(detail="claim_cert_b1_pilot_checks")
    try:
        result = analyse(records, SPLITS["pilot"])
        dry_run = {"ok": set(result["arms"]) == set(ARMS) and all(
            "readings" in arm and "aggregate" in arm for arm in result["arms"].values()) and "judge" in result,
                   "error": None}
    except Exception as error:  # reported by type only: the message could quote a reading
        dry_run = {"ok": False, "error": type(error).__name__}
    result = None
    truth = [row["truth"] for row in records]
    judged = [row["secondary"]["scores"]["c20"] >= JUDGE_CUT for row in records]
    labelled_true = [flag for flag, label in zip(judged, truth) if label]
    labelled_false = [flag for flag, label in zip(judged, truth) if not label]
    stages.finish("checks", note="已完成")
    stages.start("export")
    try:
        texts = {claim["key"]: claim["text"] for claim in claims}
        samples, checksums, key_rows, cells = audit_export(records, texts, search, backend.passages)
        exported = True
    except Exception as error:
        traceback.print_exc()
        samples, checksums, key_rows, cells = {name: [] for name in SAMPLES}, [], [], {"error": type(error).__name__}
        exported = False
    out = directory / "audit"
    out.mkdir(exist_ok=True)
    sample_bytes = {name: "".join(line + "\n" for line in samples[name]).encode("ascii") for name in SAMPLES}
    for name in SAMPLES:
        atomic_write(out / f"{name}.jsonl", sample_bytes[name])
    atomic_write(out / "audit_checksums.jsonl", ascii_lines(checksums))
    atomic_write(out / "audit_key.jsonl", ascii_lines(key_rows))
    stages.finish("export", note=f"{cells.get('items', 0)} 条")
    stages.start("bundle")
    checks = {"data_matches_inventory": True, "search_filled": common["search_filled"],
              "primary_parsed": common["primary_parsed"],
              "judge_parsed": all(rates["secondary"][config] >= PARSED_MIN for config in YES_NO),
              "primary_auc": common["primary_auc"], "analysis_dry_run": dry_run["ok"], "audit_exported": exported}
    created = utc_now()
    base = {"run": run_id, "protocol": PROTOCOL, "repo_revision": provenance["repo_revision"] or "unknown",
            "created_utc": created}
    bundles = []
    for part, name in enumerate(SAMPLES, 1):
        header = {**base, "part": f"{part} of 2", "sections": json.dumps([f"{name}.jsonl"])}
        bundles.append(write_bundle(out / f"{name}.txt", header, [(f"{name}.jsonl", sample_bytes[name])]))

    def diagnostics(within):
        final = {**checks, "bundles_within_limit": within}
        verdict = "PASS" if all(final.values()) else "FAIL"
        summary = {"protocol": PROTOCOL, "phase": "pilot", "run": run_id, **testbed_field(inputs),
                   "verdict": verdict, "checks": final,
                   "counts": counts, "parsed": rates, "nei_parsed": {arm: all(rates[arm][c] >= PARSED_MIN
                                                                              for c in CHOICE) for arm in ARMS},
                   "truncated_prompts": truncated,
                   "auc": {arm: {config: auc([row[arm]["scores"][config] for row in records], truth)
                                 for config in YES_NO} for arm in ARMS},
                   "judge_accept_share": {"label_true": sum(labelled_true) / len(labelled_true) if labelled_true
                                          else None,
                                          "label_false": sum(labelled_false) / len(labelled_false) if labelled_false
                                          else None},
                   "cells": cells, "dry_run": {**dry_run, "splits": SPLITS["pilot"]}, "provenance": provenance,
                   "seconds": round(monotonic() - started, 1)}
        sections = [(SUMMARIES["pilot"], ascii_json(round_floats(summary))), ("inputs.json", ascii_json(inputs)),
                    ("audit/audit_checksums.jsonl", ascii_lines(checksums)),
                    ("audit/audit_key.jsonl", ascii_lines(key_rows))]  # the blind-audit answer table stays last
        header = {**base, "phase": "pilot", "verdict": verdict, "checks": json.dumps(final),
                  "sections": json.dumps([name for name, _ in sections])}
        return final, verdict, summary, sections, header

    final, verdict, summary, sections, header = diagnostics(True)
    over = any(bundle["bytes"] > BUNDLE_LIMIT for bundle in bundles) or \
        len(bundle_bytes(header, sections)) > BUNDLE_LIMIT
    if over:
        final, verdict, summary, sections, header = diagnostics(False)
    bundles.append(write_bundle(directory / BUNDLE, header, sections))
    atomic_write(directory / SUMMARIES["pilot"], sections[0][1])
    stages.finish("bundle", note=verdict)
    line = {"phase": "pilot", "verdict": verdict, "checks": final, "bundles": bundles,
            "seconds": round(monotonic() - started, 1)}
    return line, EXIT_PASS if verdict == "PASS" else EXIT_FAIL


def run_finish(run_id, pilot_run, directory, stages, records, common, rates, counts, provenance, truncated, inputs,
               preaudit, data, splits, started):
    stages.start("analysis")
    stages.push(detail="claim_cert_b1_analysis", metrics={"active_gpus": 0})
    record, record_sha256 = preaudit
    result = analyse(records, splits)
    validity = {"formal_size": data["found"]["r7_size_ok"], "data_matches_inventory": data["matches"],
                "search_filled": common["search_filled"], "primary_parsed": common["primary_parsed"],
                "primary_auc": common["primary_auc"], "pilot_reference": True, "preaudit_recorded": True}
    decision = decide(validity, record["decision"] == "PASS", result["arms"]["primary"]["readings"],
                      result["arms"]["secondary"]["readings"])
    flags = record.get("flags") if isinstance(record.get("flags"), dict) else {}
    decision["flags"].update(label_boundary=bool(flags.get("label_boundary")),
                             low_alpha_limited=bool(flags.get("low_alpha_limited")))
    stages.finish("analysis", note=decision["verdict"])
    stages.start("bundle")
    summary = {"protocol": PROTOCOL, "phase": "run", "run": run_id, "pilot_run": pilot_run, **testbed_field(inputs),
               "verdict": decision["verdict"], "decision": decision, "validity": validity,
               "preaudit": {"sha256": record_sha256, "decision": record["decision"],
                            "frozen_labels_sha256": record["frozen_labels_sha256"],
                            "label_noise_floor": record.get("label_noise_floor"), "flags": flags},
               "counts": counts, "parsed": rates, "truncated_prompts": truncated, "analysis": result,
               "provenance": provenance, "seconds": round(monotonic() - started, 1)}
    summary_bytes = ascii_json(round_floats(summary))
    atomic_write(directory / SUMMARIES["run"], summary_bytes)
    sections = [(SUMMARIES["run"], summary_bytes), ("inputs.json", ascii_json(inputs))]
    created = utc_now()

    def header_of(within):
        return {"run": run_id, "protocol": PROTOCOL, "phase": "run",
                "repo_revision": provenance["repo_revision"] or "unknown", "created_utc": created,
                "verdict": decision["verdict"], "checks": json.dumps({**validity, "bundle_within_limit": within}),
                "sections": json.dumps([name for name, _ in sections])}

    within = len(bundle_bytes(header_of(True), sections)) <= BUNDLE_LIMIT
    bundle = write_bundle(directory / BUNDLE, header_of(within), sections)
    stages.finish("bundle", note=decision["verdict"])
    line = {"phase": "run", "verdict": decision["verdict"], "validity": validity, "bundle_within_limit": within,
            "bundle": bundle, "seconds": round(monotonic() - started, 1)}
    return line, EXIT_PASS if decision["verdict"] != "INCOMPLETE" and within else EXIT_FAIL


# ----------------------------------------------------------------------------- home: render and pre-audit record

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def render_samples(paths):
    """The blind-audit items as Markdown for labelling; the samples carry no label, score or cell."""
    items = sorted((row for path in paths for row in read_jsonl(path)), key=lambda row: row["item"])
    if [row["item"] for row in items] != list(range(1, len(items) + 1)):
        raise ValueError("items are not numbered 1..n without gaps")
    lines = [f"# 标签预审盲标样本（{PROTOCOL}）", "",
             "只根据下方段落与可靠常识判断论断真假。选项与口径见协议第十节：1 成立；2 不成立；3 取决于读法；"
             "4 证据不足；5 论断有缺陷。每条另记依据、引文、把握与一句理由。", ""]
    for row in items:
        lines += [f"## 第 {row['item']} 条", f"- 论断：{row['claim']}", "- 检索段落："]
        lines += [f"  {passage['rank']}. 《{passage['title']}》{passage['text']}" for passage in row["passages"]]
        lines += ["- 判断：", ""]
    return "\n".join(lines)


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def render_summary(summary):
    """A readable report from a returned summary JSON (pilot: technical checks; run: the decision and readings)."""
    lines = [f"# {PROTOCOL} {summary['phase']} 汇总：{summary['run']}", "",
             f"判定：**{VERDICT_NAMES.get(summary['verdict'], summary['verdict'])}**", ""]
    if summary["phase"] == "pilot":
        lines += ["| 检查 | 结果 |", "| --- | --- |"]
        lines += [f"| {key} | {value} |" for key, value in summary["checks"].items()]
        lines += ["", "| 臂 | " + " | ".join(YES_NO) + " |", "| --- |" + " --- |" * len(YES_NO)]
        for arm in ARMS:
            lines.append(f"| {arm} AUC | " + " | ".join(fmt(summary["auc"][arm][c]) for c in YES_NO) + " |")
            lines.append(f"| {arm} 解析率 | " + " | ".join(fmt(summary["parsed"][arm][c]) for c in YES_NO) + " |")
        share = summary["judge_accept_share"]
        lines += ["", f"判官判真的比例：标签为真 {fmt(share['label_true'])}，标签为假 {fmt(share['label_false'])}。",
                  f"格子总数 {summary['cells'].get('pool')}，抽中 {summary['cells'].get('sampled')}。"]
        return "\n".join(lines) + "\n"
    decision = summary["decision"]
    lines += [f"判定表第 {decision['row']} 行；读的臂：{decision['arm']}；标记：{decision['flags']}", "",
              f"有效性：{summary['validity']}", ""]
    for arm in ARMS:
        entry = summary["analysis"]["arms"][arm]
        reading = entry["readings"]
        lines += [f"## {arm}", "",
                  f"前提一：{reading['premise1']}；前提二：{reading['premise2']}；nei 可用：{entry['nei_usable']}", "",
                  "| α | T | 平均 G | P10 / P90 | G 为正 | 平均 G_E | 平均 I | 保留率 | 错误率 | 开销 | G1 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in entry["aggregate"]["targets"]:
            if not row["evaluated"]:
                lines.append(f"| {row['alpha']} | {row['target']} | 无可用组合 {row['skipped']} | | | | | | | | |")
                continue
            g1 = reading["g1"].get(str(row["target"]), {}).get("pass") if row["alpha"] == 0.1 else ""
            lines.append(f"| {row['alpha']} | {row['target']} | {fmt(row['mean_gain'])} | {fmt(row['gain_p10'])} / "
                         f"{fmt(row['gain_p90'])} | {row['positive_splits']}/{row['evaluated']} | "
                         f"{fmt(row['mean_gain_random'])} | {fmt(row['mean_ideal'])} | {fmt(row['adaptive_tpr'])} | "
                         f"{fmt(row['adaptive_fdr'])} | {fmt(row['adaptive_cost'], 2)} | {g1} |")
        lines += ["", "| α | " + " | ".join(YES_NO) + " |", "| --- |" + " --- |" * len(YES_NO)]
        for alpha, table in entry["aggregate"]["uniform"].items():
            lines.append(f"| {alpha} | " + " | ".join(f"{fmt(table[c]['tpr'])}（{table[c]['certified']}）"
                                                     for c in YES_NO) + " |")
        lines.append("")
    errors = summary["analysis"]["judge"]["errors"]
    lines += ["## 判官读数", "", f"假论断被判真 {fmt(errors['fp'])}，真论断被判假 {fmt(errors['fn'])}。",
              f"按闭卷得分分层：{json.dumps(errors['by_closed_book'], ensure_ascii=False)}"]
    return "\n".join(lines) + "\n"


def preaudit_record(labels_path, key_path, summary_path, pilot_run, corrections_path=None, frozen=FROZEN,
                    testbed="fever"):
    """Pre-audit readout and decision from the frozen blind labels (rows {item, choice}). The decision uses the frozen
    labels under the primary reading; the corrections of the adversarial review are read alongside."""
    key_rows = read_jsonl(key_path)
    summary = load(summary_path)
    if summary.get("phase") != "pilot" or summary.get("run") != pilot_run:
        raise ValueError(f"{summary_path} is not the summary of pilot {pilot_run}")
    if (summary.get("testbed") or "fever") != testbed:
        raise ValueError(f"{summary_path} is not a summary of the {testbed} testbed")

    def choices_of(path, base=None):
        rows = read_jsonl(path)
        values = dict(base or {})
        for row in rows:
            if not isinstance(row.get("item"), int) or row.get("choice") not in (1, 2, 3, 4, 5):
                raise ValueError(f"{path}: every row needs an integer item and a choice 1-5")
            values[row["item"]] = row["choice"]
        return values

    frozen_choices = choices_of(labels_path)
    if set(frozen_choices) != {row["item"] for row in key_rows}:
        raise ValueError("the blind labels do not cover exactly the exported items")
    base_rate = frozen["formal"]["true"] / frozen["formal"]["claims"]
    share = summary["judge_accept_share"]
    readout = preaudit_readout(frozen_choices, key_rows, base_rate, share["label_true"], share["label_false"])
    corrected = None
    if corrections_path is not None:
        corrected = preaudit_readout(choices_of(corrections_path, frozen_choices), key_rows, base_rate,
                                     share["label_true"], share["label_false"])
    return {"protocol": PROTOCOL, "record": "label_pre_audit", **({"testbed": testbed} if testbed != "fever" else {}),
            "decision": readout["decision"],
            "label_noise_floor": readout["label_noise_floor"], "flags": readout["flags"],
            "pilot": {"run": pilot_run, "code_fingerprint": summary["provenance"]["code_fingerprint"],
                      "summary_sha256": sha256(Path(summary_path).read_bytes())},
            "frozen_labels_sha256": sha256(Path(labels_path).read_bytes()),
            "corrections_sha256": None if corrections_path is None else sha256(Path(corrections_path).read_bytes()),
            "review_items": review_items(), "frozen": round_floats(readout),
            "corrected": None if corrected is None else round_floats(corrected), "created_utc": utc_now()}


# ----------------------------------------------------------------------------- command line

def main(argv=None):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("pilot", "run", "worker", "render", "preaudit"))
    parser.add_argument("--testbed", choices=TESTBEDS, default="fever",
                        help="pilot / run / preaudit: fever (default; finished) or hover (backup testbed, amendments 3 "
                             "and 4); HoVer run names start with claim-cert-b1-hover-")
    parser.add_argument("--id", help="pilot / run: claim-cert-b1-<name> (hover: claim-cert-b1-hover-<name>), a new "
                                     "directory under $WIKI_RSI_ROOT")
    parser.add_argument("--pilot-run", help="run / preaudit: the PASS pilot run")
    parser.add_argument("--data-root", type=Path, help="fever: the FlashRAG dataset folder that holds fever/")
    parser.add_argument("--dataset-dir", type=Path,
                        help="hover: the folder with the two official release files (default: datasets/hover of this "
                             "repository)")
    parser.add_argument("--corpus", type=Path, help="wiki-18.jsonl (the prepared corpus)")
    parser.add_argument("--verifier", type=Path, help="primary verifier: Qwen3-4B")
    parser.add_argument("--judge", type=Path, help="secondary verifier and judge: Qwen3-32B")
    parser.add_argument("--e5", type=Path, help="intfloat/e5-base-v2 (the model of the stored shards)")
    parser.add_argument("--index-root", type=Path, help="stored corpus vectors from answer-prior-run-v1")
    parser.add_argument("--judge-tp", type=int, default=2, help="GPUs per Qwen3-32B replica")
    parser.add_argument("--gpus", type=int, choices=range(1, MAX_GPUS + 1), default=MAX_GPUS)
    parser.add_argument("--gpu-memory", type=float, default=0.92)
    parser.add_argument("--max-num-seqs", type=int, default=1024)
    parser.add_argument("--max-batched-tokens", type=int, default=131072)
    parser.add_argument("--chunk", type=int, default=1024, help="claims per vLLM call (x8 prompts)")
    parser.add_argument("--samples", type=Path, nargs="+", help="render: returned audit_samples_*.jsonl")
    parser.add_argument("--summary", type=Path, help="render / preaudit: a returned summary JSON")
    parser.add_argument("--labels", type=Path, help="preaudit: frozen blind labels, rows {item, choice}")
    parser.add_argument("--key", type=Path, help="preaudit: audit_key.jsonl from the diagnostics bundle")
    parser.add_argument("--corrections", type=Path, help="preaudit: corrections of the adversarial review")
    parser.add_argument("--out", type=Path, help="render / preaudit: file to write")
    parser.add_argument("--kind", choices=("search", "verify"), help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.phase == "worker":
        worker_main(args)
        return EXIT_PASS
    if args.phase == "render":
        if args.out is None or (args.samples is None) == (args.summary is None):
            parser.error("render takes --out and exactly one of --samples or --summary")
        text = render_samples(args.samples) if args.samples else render_summary(load(args.summary))
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({"written": str(args.out)}))
        return EXIT_PASS
    hover = args.testbed == "hover"
    pattern = HOVER_RUN_ID if hover else RUN_ID
    pattern_text = "claim-cert-b1-hover-<name>" if hover else "claim-cert-b1-<name>"
    if args.phase == "preaudit":
        if None in (args.labels, args.key, args.summary, args.out) or not pattern.fullmatch(args.pilot_run or ""):
            parser.error(f"preaudit takes --labels, --key, --summary, --pilot-run {pattern_text} and --out")
        record = preaudit_record(args.labels, args.key, args.summary, args.pilot_run, args.corrections,
                                 FROZEN_HOVER if hover else FROZEN, args.testbed)
        args.out.write_bytes(ascii_json(record))
        line = {key: record[key] for key in ("decision", "label_noise_floor", "flags", "frozen_labels_sha256")}
        print(json.dumps({**line, "written": str(args.out)}))
        return EXIT_PASS
    if not pattern.fullmatch(args.id or ""):
        parser.error(f"--id must be {pattern_text} (lowercase letters, digits, dashes)")
    data_root, frozen = args.data_root, None
    if hover:
        if args.data_root is not None:
            parser.error("--testbed hover reads --dataset-dir (default datasets/hover), not --data-root")
        folder = Path(args.dataset_dir if args.dataset_dir is not None else HOVER_DIR).resolve()
        if not folder.is_dir():
            parser.error(f"--dataset-dir {folder} is not a directory")
        data_root, frozen = folder.parent, {**FROZEN_HOVER, "dataset": folder.name}
        data_option = "--dataset-dir (optional)"
    else:
        if args.dataset_dir is not None:
            parser.error("--dataset-dir belongs to --testbed hover; fever reads --data-root")
        data_option = "--data-root"
    if None in (data_root, args.corpus, args.verifier, args.judge, args.e5, args.index_root):
        parser.error(f"{args.phase} requires {data_option}, --corpus, --verifier, --judge, --e5 and --index-root")
    if not 0.3 <= args.gpu_memory <= 0.97:
        parser.error("--gpu-memory must be within 0.3..0.97")
    if os.name != "posix":
        parser.error("run on the factory Linux environment")
    if (progress_root() / args.id).exists():
        parser.error(f"{progress_root() / args.id} exists; use a new --id")
    preaudit = None
    if args.phase == "run":
        if not pattern.fullmatch(args.pilot_run or ""):
            parser.error(f"run requires --pilot-run {pattern_text} of a PASS pilot")
        try:
            fingerprint, _ = code_fingerprint()
            pilot = read_pilot(args.pilot_run, args.testbed)
            if pilot["provenance"].get("code_fingerprint") != fingerprint:
                raise Refused(f"{args.pilot_run} ran other code (fingerprint differs); run a new pilot")
            preaudit = read_preaudit(PREAUDIT_HOVER if hover else PREAUDIT, args.pilot_run, fingerprint, args.testbed)
        except Refused as error:
            print(json.dumps({"phase": "run", "verdict": "REFUSED", "error": str(error)}), flush=True)
            return EXIT_INPUT
    line, code = execute(args.phase, args.id, gpu_setup(args), data_root, args.pilot_run, preaudit, frozen,
                         testbed=args.testbed)
    print(json.dumps(line, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
