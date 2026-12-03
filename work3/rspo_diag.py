"""Retrieval-smoothing diagnostic (rspo_diag_v1): command line and orchestration.

    run       S0 inventory (CPU) -> S1 sampling -> sigma_0 calibration -> S2 rerun -> optional arm -> analysis, bundle
    s0        S0 only (no GPU work)
    worker    one GPU's share of a stage (started by `run`)
    selftest  the whole flow on a synthetic stand-in, six scenarios, no GPU
    unpack    join and verify a returned bundle into files
    render    a summary as a Markdown report

Exit codes of run and s0: 0 a research verdict (s0: the inventory passed), 1 a validity condition failed, 2 refused
(nothing written), 3 stopped by an error, 4 S0 failed (no GPU used). The last line printed is one JSON object.

Guide: docs/factory/rspo_diag.md; frozen protocol: research/protocols/rspo_diag_v1.md.
"""

import argparse
import functools
import gc
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from work3.answer_prior import Stages, model_inputs, stop_workers, versions, wait_all
from work3.rspo_analysis import (A2_MIN_DENOM, BOOTSTRAP, N_NONFAIL_SAMPLE, calibration_record, complete_rewards,
                                 decide, s2_groups, summarize)
from work3.rspo_bundle import PART_MAX, BundleError, build, join, parse, part_index, part_names, split
from work3.rspo_data import MIN_UNIQUE, resolve_train, sample_keys_sha256, sample_s1
from work3.rspo_episode import finalize, new_traj, record, rollout
from work3.rspo_inventory import (DEFAULT_MODELS_ROOT, GPUS_NEEDED, WORKSPACE, drzero_dir,
                                  parquet_candidates, pre_start_refusals, run_s0, stored_shards)
from work3.rspo_noise import (CAL_MAX_QUERIES, CAL_REPLICATES, CalEvaluator, build_cal_items, calibrate,
                              calibration_instances, make_pool)
from work3.rspo_text import (CAND_PER_PASS, DATASETS, G, N_PER_DATASET, PROTOCOL, item_key, prompt_question,
                             question_key, sha256_hex, user_message)
from work3.wiki_rsi_progress import REPO, Progress, atomic_json, progress_root

PHASE = "rspo_diag"
# (stage, prior seconds, runs in parallel, waits for the parallel stages); priors only seed the ETA.
STAGE_PLAN = [("s0", 300, False, False), ("s1", 1500, False, False), ("calibrate", 300, False, False),
              ("s2", 2100, False, False), ("s1opt", 900, False, False), ("analysis", 300, False, False),
              ("bundle", 30, False, False)]
LIMIT_SECONDS = 4 * 3600
OPTIONAL_START_LIMIT = 3 * 3600
ANALYSIS_RESERVE = 900  # the optional arm has to end this long before the limit
GPU_MEMORY, MAX_NUM_SEQS, MAX_BATCHED_TOKENS = 0.72, 1024, 131072
SEARCH_DOC_BLOCK, SEARCH_QUERY_BLOCK = 1 << 20, 2048
DEFAULT_INDEX_ROOT = WORKSPACE + "/answer-prior-index"
CONTENT_CACHE = 200000
EXIT_OK, EXIT_INVALID, EXIT_REFUSED, EXIT_STOPPED, EXIT_S0 = 0, 1, 2, 3, 4
# Every file the readings depend on, including the read-only imports; documents and tests are outside.
RSPO_CODE_FILES = ("scripts/run_rspo_diag.sh", "work3/answer_prior.py", "work3/answer_prior_corpus.py",
                   "work3/answer_prior_encode.py", "work3/answer_prior_text.py", "work3/rspo_analysis.py",
                   "work3/rspo_bundle.py", "work3/rspo_data.py", "work3/rspo_diag.py", "work3/rspo_episode.py",
                   "work3/rspo_inventory.py", "work3/rspo_noise.py", "work3/rspo_text.py", "work3/rspo_workers.py",
                   "work3/wiki_rsi_progress.py")
SCENARIOS = {"pass": ("PASS_TO_A4", 0), "noplateau": ("UNTESTABLE_NO_PLATEAU", 0),
             "nonearmiss": ("UNTESTABLE_NO_NEARMISS", 0), "nogo": ("NO-GO", 0), "invalid": ("INCOMPLETE", 1),
             "s0fail": ("INCOMPLETE", 4)}
PATH_ARGUMENTS = ("data_root", "corpus", "index_root", "policy", "e5", "searchr1_train", "searchr1_dir",
                  "searchr1_ckpt", "models_root")


@dataclass(frozen=True)
class Sizes:
    """Sample sizes of the protocol. Only the dry run and the tests use smaller ones."""

    n_per_dataset: int = N_PER_DATASET
    min_unique: int = MIN_UNIQUE
    cal_max: int = CAL_MAX_QUERIES
    cal_replicates: int = CAL_REPLICATES
    n_nonfail: int = N_NONFAIL_SAMPLE
    a2_min_denom: int = A2_MIN_DENOM
    replicates: int = BOOTSTRAP


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ascii_json(data):
    return (json.dumps(data, ensure_ascii=True, indent=1) + "\n").encode("ascii")


def ascii_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode("ascii")


def write_bytes(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def code_fingerprint(root=REPO, files=RSPO_CODE_FILES):
    """SHA-256 of every code file, sorted by path, combined into one digest."""
    digests = {path: sha256((Path(root) / path).read_bytes()) for path in sorted(files)}
    combined = sha256("".join(f"{path}\t{digest}\n" for path, digest in digests.items()).encode("ascii"))
    return combined, digests


def stop(signum, _frame):
    raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")


# ----------------------------------------------------------------------------- backends

def spawn(stage, plan, rank, device, directory):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "TOKENIZERS_PARALLELISM": "true"}
    command = [sys.executable, "-m", "work3.rspo_diag", "worker", "--plan", str(plan), "--rank", str(rank)]
    log = (directory / f"worker-{stage}-{rank}.log").open("wb")
    try:
        return subprocess.Popen(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    finally:
        log.close()


def _ordered(records, items, worlds):
    order = {entry["item"]: position for position, entry in enumerate(items)}
    return sorted(records, key=lambda row: (order[row["item"]], worlds.index(row["world"]), row["rollout"]))


class GpuBackend:
    """One worker process per GPU; the items of a stage are dealt out by their place in the sample order, and all
    rollouts and worlds of an item stay on one card."""

    def __init__(self, context):
        self.context = context
        self._contents = None

    def run(self, stage, items, worlds, sigma0, policy, deadline=None):
        if not items:
            return []
        context = self.context
        directory, stages, gpus = context["directory"], context["stages"], context["gpus"]
        model, chat_kwargs = context["policies"][policy]
        plans = []
        for rank, device in enumerate(gpus):
            mine = [entry for entry in items if entry["order"] % len(gpus) == rank]
            if not mine:
                continue
            plan = {"protocol": PROTOCOL, "stage": stage, "rank": rank, "worlds": list(worlds), "sigma0": sigma0,
                    "items": [{key: entry[key] for key in ("item", "dataset", "question", "golden")}
                              for entry in mine],
                    "policy": model, "chat_kwargs": chat_kwargs, "e5": context["e5"], "shards": context["shards"],
                    "expected_manifest": context["expected_manifest"], "corpus": context["corpus"],
                    "offsets": context["offsets"], "vllm": context["vllm"], "search": context["search"],
                    "out": str(directory / f"traj-{stage}-{rank}.jsonl"),
                    "status": str(directory / f"status-{stage}-{rank}.json")}
            path = directory / f"plan-{stage}-{rank}.json"
            atomic_json(path, plan)
            plans.append((rank, device, path, plan))
        workers = []
        try:
            workers = [spawn(stage, path, rank, device, directory) for rank, device, path, _ in plans]
            wait_all(workers, {"directory": directory, "stages": stages, "deadline": deadline or context["deadline"],
                               "bm25": None}, f"rspo_diag_{stage}", f"status-{stage}-*.json", stage)
        finally:
            stop_workers(workers)
        records = []
        for rank, _, _, plan in plans:
            with open(plan["out"], encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            expected = len(plan["items"]) * len(worlds) * G
            if len(rows) != expected:
                raise ValueError(f"{stage} rank {rank}: {len(rows)} trajectories for {expected} planned")
            records += rows
        return _ordered(records, items, list(worlds))

    def contents_of(self, doc):
        if self._contents is None:
            from work3.answer_prior_corpus import Corpus

            corpus = Corpus(self.context["corpus"], self.context["offsets"])
            self._contents = functools.lru_cache(maxsize=CONTENT_CACHE)(corpus.get)
        return self._contents(doc)


def gpu_backend(args, directory, stages, deadline, inventory):
    """Everything the workers need, taken from the passed inventory."""
    shards = stored_shards(args.index_root)
    expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                        "encoder_version")}
    policy = inventory["R4"]
    chat_kwargs = {"enable_thinking": False} if policy["thinking_switch"] == "hybrid" else {}
    policies = {"primary": (policy["path"], chat_kwargs)}
    if inventory["R7"].get("usable"):
        policies["optional"] = (str(Path(inventory["R7"]["selected"]).resolve()), {})
    return GpuBackend({
        "directory": directory, "stages": stages, "deadline": deadline, "policies": policies,
        "gpus": [gpu["device"] for gpu in inventory["R9"]["gpus"][:GPUS_NEEDED]], "e5": inventory["R5"]["path"],
        "shards": [{key: shard[key] for key in ("manifest", "vectors")} for shard in shards],
        "expected_manifest": expected, "corpus": inventory["R2"]["corpus"], "offsets": inventory["R2"]["offsets"],
        "vllm": {"gpu_memory_utilization": args.gpu_memory, "max_num_seqs": args.max_num_seqs,
                 "max_num_batched_tokens": args.max_batched_tokens},
        "search": {"doc_block": args.search_doc_block, "query_block": args.search_query_block,
                   "cand": CAND_PER_PASS}})


# ----------------------------------------------------------------------------- the run

def _data_hashes(stats):
    return {f"{source}/{name}": entry["sha256"]
            for source in ("flashrag", "parquet") if isinstance(stats.get(source), dict)
            for name, entry in stats[source].items() if isinstance(entry, dict) and entry.get("sha256")}


def _write_bundle(directory, header, sections):
    """(file records, whole-bundle SHA-256, every part ASCII and within the limit)."""
    data = build(header, sections)
    try:
        parts = split(data)
    except ValueError:
        parts = [data]
    written = []
    for name, part in zip(part_names(len(parts)), parts):
        write_bytes(directory / name, part)
        written.append({"path": str(directory / name), "bytes": len(part), "sha256": sha256(part)})
    return written, sha256(data), all(len(part) <= PART_MAX and part.isascii() for part in parts)


def _header(state, verdict):
    return {"run": state["run"], "repo_revision": state["commit"] or "unknown", "created_utc": utc_now(),
            "verdict": verdict}


def _skip(stages, keys, note=""):
    for key in keys:
        stages.finish(key, "skipped", note=note)


def _finish_s0(state, stages, inventory, passed, reasons):
    """The run ends after S0: a bundle with the inventory only."""
    _skip(stages, ("s1", "calibrate", "s2", "s1opt", "analysis"))
    verdict = "S0_PASS" if passed else "INCOMPLETE"
    stages.start("bundle")
    written, total, _ = _write_bundle(state["dir"], _header(state, verdict),
                                      [("s0_inventory.json", ascii_json(inventory))])
    stages.finish("bundle")
    code = EXIT_OK if passed else EXIT_S0
    return {"verdict": verdict, "exit_code": code, "run": state["run"], "stage": "S0", "passed": passed,
            "reasons": reasons, "code_fingerprint": state["fingerprint"], "bundle": written,
            "bundle_total_sha256": total, "seconds": state["seconds"]}, code


def _optional_arm(state, stages, backend, inventory, items, sigma0, deadline):
    """Section 4.9: the Search-R1 checkpoint on the same items. Whatever goes wrong here is only recorded."""
    checkpoint = inventory["R7"]
    reason = None
    if sigma0 is None:
        reason = "calibration failed"
    elif not checkpoint.get("usable"):
        reason = checkpoint.get("reason") or "no usable checkpoint"
    elif monotonic() - state["started"] >= OPTIONAL_START_LIMIT:
        reason = "more than 3 hours already used"
    if reason:
        stages.finish("s1opt", "skipped", note="未运行")
        return None, {"ran": False, "reason": reason}, None
    clock = monotonic()
    stages.start("s1opt", total=len(items) * G)
    stages.push(detail="rspo_diag_s1opt", metrics={"active_gpus": GPUS_NEEDED})
    try:
        records = backend.run("s1opt", items, ("det",), 0.0, "optional", deadline=deadline - ANALYSIS_RESERVE)
    except Exception as error:  # recorded only: the optional arm never changes the verdict
        traceback.print_exc()
        state["seconds"]["s1opt"] = round(monotonic() - clock, 1)
        stages.finish("s1opt", "failed", note="已记录，不影响判定")
        return None, {"ran": False, "reason": f"{type(error).__name__}: {error}"[:500]}, None
    files = None
    try:
        files = model_inputs(checkpoint["selected"])[1]
    except Exception as error:
        traceback.print_exc()
        files = {"error": f"{type(error).__name__}: {error}"[:500]}
    state["seconds"]["s1opt"] = round(monotonic() - clock, 1)
    stages.finish("s1opt", note="已完成")
    return records, {"ran": True, "checkpoint": Path(checkpoint["selected"]).name}, files


def _experiment(state, stages, args, backend_factory, sizes, s0_checks, cal_processes, s0_only):
    directory, deadline = state["dir"], state["started"] + LIMIT_SECONDS
    clock = monotonic()
    stages.start("s0")
    stages.push(detail="rspo_diag_s0", metrics={"active_gpus": 0})
    found, passed, reasons = run_s0(args, directory, sizes.n_per_dataset, sizes.min_unique, s0_checks)
    inventory = {"protocol": PROTOCOL, "stage": "S0", "created_utc": utc_now(), "repo_revision": state["commit"],
                 "code_fingerprint": state["fingerprint"], "code_files": state["code_files"], "passed": passed,
                 "reasons": reasons, **found}
    atomic_json(directory / "s0_inventory.json", inventory)
    state["seconds"]["s0"] = round(monotonic() - clock, 1)
    stages.finish("s0", "done" if passed else "failed", note="通过" if passed else "未通过")
    if not passed or s0_only:
        return _finish_s0(state, stages, inventory, passed, reasons)

    # ---- S1: re-read the training data and check it against the inventory, then sample the trajectories
    clock = monotonic()
    train = resolve_train(args.data_root, parquet_candidates(args.searchr1_train), sizes.min_unique)
    items = sample_s1(train["rows"], sizes.n_per_dataset)
    unchanged = (train["source"] == inventory["R1"]["source"]
                 and sample_keys_sha256(items) == inventory["sample"]["keys_sha256"]
                 and _data_hashes(train["stats"]) == _data_hashes(inventory["R1"]["stats"]))
    backend = backend_factory(args, directory, stages, deadline, inventory)
    stages.start("s1", total=len(items) * G)
    stages.push(detail="rspo_diag_s1", metrics={"active_gpus": GPUS_NEEDED})
    s1 = backend.run("s1", items, ("det",), 0.0, "primary")
    state["seconds"]["s1"] = round(monotonic() - clock, 1)
    stages.finish("s1", note=f"{len(s1):,} 条轨迹")

    # ---- sigma_0 (CPU, forked processes; no torch in this process)
    clock = monotonic()
    stages.start("calibrate")
    stages.push(detail="rspo_diag_calibrate", metrics={"active_gpus": 0})
    instances = calibration_instances(s1, sizes.cal_max)
    gc.freeze()  # keeps the forked processes' garbage collector from touching (and copying) the S1 records
    try:
        cal_items = build_cal_items(instances, sizes.cal_replicates, cal_processes)
        with CalEvaluator(cal_items, cal_processes) as evaluator:
            result = calibrate(evaluator.count, len(cal_items), sizes.cal_replicates)
    finally:
        gc.unfreeze()
    calibration = calibration_record(result, cal_items, instances)
    atomic_json(directory / "calibration.json", calibration)
    state["seconds"]["calibrate"] = round(monotonic() - clock, 1)
    stages.finish("calibrate", "done" if result["ok"] else "failed", note="已完成" if result["ok"] else "定标失败")
    sigma0 = result["sigma0"]

    # ---- S2: both worlds of every selected group, run to the end whatever S1 reads
    s2 = []
    if sigma0 is not None:
        clock = monotonic()
        wrong, others = s2_groups(items, complete_rewards(s1, "det", items), sizes.n_nonfail)
        groups = wrong + others
        stages.start("s2", total=len(groups) * 2 * G)
        stages.push(detail="rspo_diag_s2", metrics={"active_gpus": GPUS_NEEDED})
        s2 = backend.run("s2", groups, ("det", "sig"), sigma0, "primary")
        state["seconds"]["s2"] = round(monotonic() - clock, 1)
        stages.finish("s2", note="已完成")
    else:
        stages.finish("s2", "skipped", note="定标失败")

    optional, optional_status, optional_files = _optional_arm(state, stages, backend, inventory, items, sigma0,
                                                              deadline)

    # ---- analysis
    clock = monotonic()
    stages.start("analysis")
    stages.push(detail="rspo_diag_analysis", metrics={"active_gpus": 0})
    summary, examples, optional_summary = summarize(
        run_id=state["run"], code_fingerprint=state["fingerprint"], s0_passed=True, data_unchanged=unchanged,
        fingerprint_stable=True, within_time=True, items=items, s1_records=s1, s2_records=s2, calibration=calibration,
        contents_of=backend.contents_of, optional_records=optional, optional_status=optional_status,
        n_nonfail=sizes.n_nonfail, a2_min_denom=sizes.a2_min_denom, replicates=sizes.replicates)
    state["seconds"]["analysis"] = round(monotonic() - clock, 1)
    stages.finish("analysis", note="已完成")

    # ---- bundle: the last validity items are settled here
    stages.start("bundle")
    summary["validity"]["fingerprint_stable"] = code_fingerprint()[0] == state["fingerprint"]
    summary["validity"]["within_time"] = monotonic() <= deadline
    summary["seconds"] = dict(state["seconds"])
    inputs = {"protocol": PROTOCOL, "run": state["run"], "repo_revision": state["commit"],
              "code_fingerprint": state["fingerprint"], "code_files": state["code_files"],
              "args": {key: str(Path(value).resolve()) if key in PATH_ARGUMENTS and value is not None else value
                       for key, value in vars(args).items() if key != "command"},
              "batching": {"gpu_memory": args.gpu_memory, "max_num_seqs": args.max_num_seqs,
                           "max_batched_tokens": args.max_batched_tokens, "search_doc_block": args.search_doc_block,
                           "search_query_block": args.search_query_block},
              "versions": versions(),
              "model_sha256": {"primary": inventory["R4"].get("files"), "e5": inventory["R5"].get("files"),
                               "optional": optional_files},
              "s0": inventory, "sample": inventory["sample"], "calibration": calibration}

    def assemble(within_limit):
        summary["validity"]["bundle_ascii_within_limit"] = within_limit
        summary["verdict"], summary["exit_code"] = decide(True, summary["validity"], summary["gates"])
        sections = [("rspo_summary.json", ascii_json(summary)), ("inputs.json", ascii_json(inputs)),
                    ("examples.jsonl", ascii_lines(examples))]
        if optional_summary is not None:
            sections.append(("s1opt_summary.json", ascii_json(optional_summary)))
        for name, data in sections:
            write_bytes(directory / name, data)
        return _write_bundle(directory, _header(state, summary["verdict"]), sections)

    written, total, within = assemble(True)
    if not within:
        written, total, _ = assemble(False)
    state["seconds"]["total"] = round(monotonic() - state["started"], 1)
    stages.finish("bundle", note=f"{len(written)} 片")
    line = {"verdict": summary["verdict"], "exit_code": summary["exit_code"], "run": state["run"],
            "code_fingerprint": state["fingerprint"], "validity": summary["validity"],
            "gates": {name: {key: row[key] for key in ("num", "den", "pass")}
                      for name, row in summary["gates"].items()},
            "sigma0": summary["sigma0"]["repr"], "bundle": written, "bundle_total_sha256": total,
            "seconds": state["seconds"]}
    return line, summary["exit_code"]


def _incomplete(state, stages, error):
    """incomplete.json and a bundle of whatever exists; this path must not raise."""
    directory = state["dir"]
    report = {"verdict": "INCOMPLETE", "exit_code": EXIT_STOPPED, "run": state["run"], "protocol": PROTOCOL,
              "repo_revision": state["commit"], "code_fingerprint": state["fingerprint"],
              "error_type": type(error).__name__, "error": str(error)[:2000],
              "traceback": traceback.format_exc().splitlines()[-30:],
              "stages_done": [row["key"] for row in stages.rows if row["state"] == "done"],
              "seconds": state["seconds"]}
    line = {"verdict": "INCOMPLETE", "exit_code": EXIT_STOPPED, "run": state["run"], "error": str(error)[:500],
            "code_fingerprint": state["fingerprint"], "bundle": [], "bundle_total_sha256": None,
            "seconds": state["seconds"]}
    try:
        atomic_json(directory / "incomplete.json", report)
        sections = []
        for name in ("s0_inventory.json", "calibration.json", "rspo_summary.json", "inputs.json", "incomplete.json"):
            path = directory / name
            if path.is_file():
                sections.append((name, ascii_json(json.loads(path.read_text(encoding="utf-8")))))
        line["bundle"], line["bundle_total_sha256"], _ = _write_bundle(directory, _header(state, "INCOMPLETE"),
                                                                      sections)
    except Exception:
        traceback.print_exc()
    return line


def execute(run_id, run_dir, args, backend_factory=gpu_backend, sizes=Sizes(), s0_checks=None, cal_processes=None,
            s0_only=False):
    """One run under `run_dir`, which must not exist yet. Returns (final line, exit code)."""
    started = monotonic()
    directory = Path(run_dir)
    directory.mkdir(parents=True)
    progress = Progress(directory, PHASE)
    stages = Stages(progress, STAGE_PLAN)
    fingerprint, code_files = code_fingerprint()
    state = {"run": run_id, "dir": directory, "commit": progress.commit, "fingerprint": fingerprint,
             "code_files": code_files, "started": started, "seconds": {}}
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with progress.heartbeat():
            line, code = _experiment(state, stages, args, backend_factory, sizes, s0_checks, cal_processes, s0_only)
            progress.update("done" if code == EXIT_OK else "blocked", len(stages.rows), len(stages.rows),
                            detail=f"{PHASE}_{line['verdict'].lower().replace('-', '_')}",
                            metrics={"active_gpus": 0}, stages=stages.snapshot())
            return line, code
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc()
        stages.fail_running()
        line = _incomplete(state, stages, error)
        progress.update("failed", detail=f"{PHASE}_incomplete", stages=stages.snapshot())
        return line, EXIT_STOPPED
    finally:
        signal.signal(signal.SIGTERM, previous)


# ----------------------------------------------------------------------------- stand-in world of the dry run

class FakeWorld:
    """Synthetic training files, corpus, retriever and policy of one scenario. Every random choice comes from a hash
    or a request seed, so a scenario always produces the same records."""

    def __init__(self, scenario, rows_per_dataset=48):
        self.scenario = scenario
        self.rows = {name: [self._row(name, number) for number in range(rows_per_dataset)] for name in DATASETS}
        self.info, self.by_question, self.by_doc = {}, {}, {}
        for position, name in enumerate(DATASETS):
            for number, row in enumerate(self.rows[name]):
                question = prompt_question(row["question"])
                entry = {"question": question, "golden": row["golden_answers"], "kind": self._kind(question),
                         "doc": 1000 + position * rows_per_dataset + number}
                self.info[item_key(name, question_key(row["question"]))] = entry
                self.by_question[question] = self.by_doc[entry["doc"]] = entry

    @staticmethod
    def _row(name, number):
        if number % 17 == 3:
            question, golden = f"Is {name} project {number} still active?", ["yes"]
        elif number % 19 == 5:
            question, golden = f"Which country hosts {name} project {number}?", ["UK"]
        else:
            question = f"what is the code name of the café {name} project number {number}"
            golden = [f"zorvan{number}{name[0]}"]
        return {"id": f"{name}_{number}", "question": question, "golden_answers": golden}

    def _kind(self, question):
        draw = int(sha256_hex("stand-in|" + question)[:8], 16) / 2**32
        if self.scenario == "noplateau":
            return "direct" if draw < 0.85 else "hard"
        if draw >= 0.55:
            return "easy"
        return {"nonearmiss": "absent", "nogo": "deep"}.get(self.scenario, "hard")

    def write_data(self, root):
        root = Path(root)
        for name, rows in self.rows.items():
            if self.scenario == "s0fail" and name == "hotpotqa":
                continue
            (root / name).mkdir(parents=True)
            (root / name / "train.jsonl").write_bytes(ascii_lines(rows))
        return root

    @staticmethod
    def encode(text):
        return [0] * len(text.split())

    def _pool(self, query):
        entry = self.by_question[query.replace(" (more)", "")]
        digest = int(sha256_hex("pool|" + query)[:8], 16)
        cands = [(10_000_000 + (digest % 100_000) * 100 + j, 0.90 - 0.002 * j + ((digest >> (j % 16)) & 7) * 1e-5)
                 for j in range(60)]
        if entry["kind"] == "easy":  # rank 1, far ahead of the rest
            cands[0] = (entry["doc"], 0.99)
        elif entry["kind"] in ("hard", "direct"):  # rank 4, just behind rank 3
            cands[3] = (entry["doc"], cands[2][1] - 5e-5)
        elif entry["kind"] == "deep":  # rank 35 to 50
            place = 34 + digest % 16
            cands[place] = (entry["doc"], cands[place][1])
        return make_pool(cands)

    def pools(self, queries):
        return {query: self._pool(query) for query in queries}

    def contents_of(self, doc):
        entry = self.by_doc.get(doc)
        if entry is None:
            return f"Filler {doc}\nUnrelated notes about harbours and the weather."
        return f'"Registry {doc}"\nThe café archive lists {entry["golden"][0]} as the entry.'

    def _act(self, traj, t, seed):
        entry = self.info[traj.item]
        draw = random.Random(seed).random()
        right = entry["golden"][0]

        def answer(text):
            return f"<answer> {text} </answer>", 6, "stop", "</answer>"

        def search(query):
            return f"<think>look it up</think> <search> {query} </search>", 12, "stop", "</search>"

        if entry["kind"] == "direct" and t == 1 and draw < 0.95:
            return answer(right)
        if t == 1:
            return search(entry["question"])
        if any(entry["doc"] in (turn["shown"] or ()) for turn in traj.turns):
            return answer(right if draw < 0.9 else "unsure")
        if t == 2 and draw > 0.9:
            return "<think>not sure what to do</think>", 9, "stop", None
        if t <= 3 and draw < 0.6:
            return search(entry["question"] + " (more)")
        return answer("unsure")

    def generate(self, active, t, seeds, limits):
        return [self._act(traj, t, seed) for traj, seed in zip(active, seeds)]


class FakeBackend:
    """The GpuBackend interface in this process, through the same turn loop and record format."""

    def __init__(self, world):
        self.world, self.calls = world, []

    def run(self, stage, items, worlds, sigma0, policy, deadline=None):
        self.calls.append(stage)
        world = self.world
        trajs = [new_traj(stage, name, entry["item"], entry["dataset"], number,
                          world.encode(user_message(entry["question"])))
                 for entry in items for name in worlds for number in range(G)]
        rollout(trajs, world.generate, world.pools, world.contents_of, sigma0, world.encode)
        golden = {entry["item"]: entry["golden"] for entry in items}
        for traj in trajs:
            finalize(traj, golden[traj.item])
        records = json.loads(json.dumps([record(traj) for traj in trajs]))  # as read back from the worker files
        if world.scenario == "invalid" and stage == "s2":
            turn = next(turn for row in records for turn in row["turns"] if turn["pool"])
            turn["pool"][-1][0] = -1  # one pool that is not full
        return records

    def contents_of(self, doc):
        return self.world.contents_of(doc)


def _stand_in_checks(world, root):
    def passed(**extra):
        return lambda args, found, run_dir: {"ok": True, "stand_in": True, **extra}

    if world.scenario == "pass":  # a checkpoint directory for the optional arm, so that arm is exercised too
        folder = Path(root) / "stand-in-checkpoint"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"model_type": "qwen2"}\n', encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"stand-in")
        checkpoint = {"usable": True, "selected": str(folder)}
    else:
        checkpoint = {"usable": False, "selected": None, "reason": "stand-in without a checkpoint"}
    return {"R2": passed(range_sha256="0" * 64), "R3": passed(), "R4": passed(thinking_switch="hybrid", files={}),
            "R5": passed(files={}), "R6": passed(chain="none"), "R7": passed(**checkpoint),
            "R8": passed(second_backbone="none"), "R9": passed(gpus=[], versions={})}


def stand_in_sizes():
    return Sizes(n_per_dataset=40, min_unique=40, cal_max=120, cal_replicates=4, n_nonfail=20, a2_min_denom=5)


def run_scenario(scenario, root, run_id=None, sizes=None, processes=1):
    """One dry run of `scenario` below `root`. Returns (final line, exit code, backend)."""
    root = Path(root)
    world = FakeWorld(scenario)
    data_root = world.write_data(root / "data")
    run_id = run_id or f"rspo-diag-selftest-{scenario}"
    args = argparse.Namespace(
        id=run_id, data_root=data_root, corpus=root / "stand-in-corpus", index_root=root / "stand-in-index",
        policy=root / "stand-in-policy", e5=root / "stand-in-e5", searchr1_train=root / "stand-in.parquet",
        searchr1_dir=None, searchr1_ckpt=None, chain_python=[], models_root=None, gpu_memory=GPU_MEMORY,
        max_num_seqs=MAX_NUM_SEQS, max_batched_tokens=MAX_BATCHED_TOKENS, search_doc_block=SEARCH_DOC_BLOCK,
        search_query_block=SEARCH_QUERY_BLOCK, cal_processes=processes)
    backend = FakeBackend(world)
    line, code = execute(run_id, root / run_id, args, lambda *_: backend, sizes or stand_in_sizes(),
                         _stand_in_checks(world, root), processes)
    return line, code, backend


def check_scenario(scenario, line, code, backend, scratch):
    """The dry-run expectations of one scenario: verdict, exit code and a bundle that unpacks and verifies."""
    checks = {"verdict": (line["verdict"], code) == SCENARIOS[scenario]}
    parts = [Path(entry["path"]) for entry in line["bundle"]]
    checks["bundle_ascii_within_limit"] = bool(parts) and all(
        path.read_bytes().isascii() and path.stat().st_size <= PART_MAX for path in parts)
    report = unpack(parts, Path(scratch))
    checks["bundle_verifies"] = report["ok"]
    if scenario == "s0fail":
        checks["backend_never_called"] = backend.calls == []
        checks["inventory_only"] = [row["path"] for row in report["sections"]] == ["s0_inventory.json"]
    else:
        summary = json.loads((Path(scratch) / "rspo_summary.json").read_text(encoding="utf-8"))
        checks["summary_matches"] = (summary["verdict"], summary["exit_code"]) == (line["verdict"], code)
    return checks


def selftest(scenario, out):
    out = Path(out)
    names = list(SCENARIOS) if scenario == "all" else [scenario]
    results = {}
    for name in names:
        root = out / name
        if root.exists():
            print(f"rspo_diag selftest: {root} already exists", file=sys.stderr)
            return EXIT_REFUSED
        line, code, backend = run_scenario(name, root)
        print(json.dumps(line, ensure_ascii=False), flush=True)
        checks = check_scenario(name, line, code, backend, root / "unpacked")
        results[name] = {"verdict": line["verdict"], "exit_code": code, "expected": list(SCENARIOS[name]),
                         "checks": checks, "ok": all(checks.values())}
        print(json.dumps({"scenario": name, **results[name]}), flush=True)
    passed = all(result["ok"] for result in results.values())
    print(json.dumps({"selftest": "PASS" if passed else "FAIL",
                      "scenarios": {name: result["ok"] for name, result in results.items()}}), flush=True)
    return EXIT_OK if passed else EXIT_INVALID


# ----------------------------------------------------------------------------- home side: unpack and render

def unpack(paths, out):
    """Join the parts if the bundle was split, verify every checksum and write each section under `out`."""
    texts = [Path(path).read_text(encoding="utf-8-sig") for path in paths]
    if any(part_index(text) is not None for text in texts):
        data = join(sorted(texts, key=lambda text: part_index(text) or 0)).decode("ascii")
    elif len(texts) == 1:
        data = texts[0]
    else:
        raise BundleError("several files were given but none of them is a numbered part")
    header, sections = parse(data)
    out = Path(out)
    rows = []
    for section in sections:
        target = out / section["path"]
        if not section["ok"]:
            target = target.with_name(target.name + ".mismatch")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(section["content"])
        rows.append({**{key: section[key] for key in ("path", "bytes", "sha256_ok", "canonical_ok", "ok")},
                     "written": str(target)})
    listed = header.get("sections") if isinstance(header.get("sections"), list) else []
    missing = [name for name in listed if name not in {row["path"] for row in rows}]
    return {"ok": bool(rows) and all(row["ok"] for row in rows) and not missing, "header": header,
            "sections": rows, "missing_sections": missing}


def _cell(value):
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def render(summary):
    """A summary file as a Markdown report."""
    lines = [f"# 检索平滑诊断报告 `{summary['run']}`", "",
             f"协议 `{summary['protocol']}`；判定 **{summary['verdict']}**（退出码 {summary['exit_code']}）；"
             f"σ₀ = {summary['sigma0']['repr']}；代码指纹 `{summary['code_fingerprint']}`", "",
             "## 门槛", "", "| 判据 | 分子 | 分母 | 值 | 门槛 | 通过 |", "| --- | --- | --- | --- | --- | --- |"]
    for name, row in summary["gates"].items():
        lines.append(f"| {name} | {_cell(row['num'])} | {_cell(row['den'])} | {_cell(row['value'])} | "
                     f"{row['threshold']} | {'是' if row['pass'] else '否'} |")
    failed = [name for name, ok in summary["validity"].items() if not ok]
    lines += ["", "## 有效性", "", "全部通过" if not failed else "未通过：" + "、".join(failed), "",
              "## 计数", "", "```json", json.dumps(summary["counts"], ensure_ascii=False, indent=1), "```", "",
              "## 必报读数"]
    for name, value in summary["readings"].items():
        if name == "calibration" and value:
            value = {key: item for key, item in value.items() if key not in ("trace", "inclusion_by_rank")}
        lines += ["", f"### {name}", "", "```json", json.dumps(value, ensure_ascii=False, indent=1), "```"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- command line

def argument_refusals(args):
    reasons = []
    if not 0 < args.gpu_memory <= 1:
        reasons.append("--gpu-memory must lie in (0, 1]")
    for name in ("max_num_seqs", "max_batched_tokens", "search_doc_block", "search_query_block"):
        if getattr(args, name) < 1:
            reasons.append(f"--{name.replace('_', '-')} must be positive")
    if args.cal_processes is not None and args.cal_processes < 1:
        reasons.append("--cal-processes must be positive")
    return reasons


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m work3.rspo_diag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.required = True
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--id", required=True, help="run name rspo-diag-...")
    paths.add_argument("--data-root", type=Path, required=True, help="FlashRAG datasets directory")
    paths.add_argument("--corpus", type=Path, default=Path(drzero_dir()) / "corpus" / "wiki-18.jsonl")
    paths.add_argument("--index-root", type=Path, default=Path(DEFAULT_INDEX_ROOT), help="stored E5 shards (e5/)")
    paths.add_argument("--policy", type=Path, required=True, help="Qwen3-4B")
    paths.add_argument("--e5", type=Path, required=True, help="intfloat/e5-base-v2")
    paths.add_argument("--searchr1-train", type=Path, help="nq_hotpotqa_train/train.parquet")
    paths.add_argument("--searchr1-dir", type=Path, help="Search-R1 repository")
    paths.add_argument("--searchr1-ckpt", type=Path, help="trained Search-R1 v0.3 checkpoint (optional arm)")
    paths.add_argument("--chain-python", action="append", default=[], help="training interpreter (repeatable)")
    paths.add_argument("--models-root", type=Path, default=Path(DEFAULT_MODELS_ROOT))
    paths.add_argument("--gpu-memory", type=float, default=GPU_MEMORY, help="vLLM share; 0.65 after an OOM")
    paths.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    paths.add_argument("--max-batched-tokens", type=int, default=MAX_BATCHED_TOKENS)
    paths.add_argument("--search-doc-block", type=int, default=SEARCH_DOC_BLOCK)
    paths.add_argument("--search-query-block", type=int, default=SEARCH_QUERY_BLOCK, help="1024 after an OOM")
    paths.add_argument("--cal-processes", type=int, help="processes of the sigma_0 calibration")
    commands.add_parser("run", parents=[paths], help="the whole diagnostic")
    commands.add_parser("s0", parents=[paths], help="the inventory only")
    worker = commands.add_parser("worker", help="internal")
    worker.add_argument("--plan", type=Path, required=True)
    worker.add_argument("--rank", type=int, required=True)
    dry = commands.add_parser("selftest", help="dry run on a synthetic stand-in, no GPU")
    dry.add_argument("--scenario", choices=[*SCENARIOS, "all"], required=True)
    dry.add_argument("--out", type=Path, required=True)
    opened = commands.add_parser("unpack", help="verify and unpack a returned bundle")
    opened.add_argument("--bundle", type=Path, nargs="+", required=True)
    opened.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("render", help="summary to Markdown")
    report.add_argument("--summary", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    return parser


def main(argv=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      DO_NOT_TRACK="1")
    args = build_parser().parse_args(argv)
    if args.command == "worker":
        from work3.rspo_workers import rollout_worker

        rollout_worker(args)
        return EXIT_OK
    if args.command == "selftest":
        return selftest(args.scenario, args.out)
    if args.command == "unpack":
        try:
            report = unpack(args.bundle, args.out)
        except (BundleError, OSError, UnicodeError) as error:
            print(f"rspo_diag: {error}", file=sys.stderr)
            return EXIT_INVALID
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return EXIT_OK if report["ok"] else EXIT_INVALID
    if args.command == "render":
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        args.out.write_text(render(summary), encoding="utf-8")
        print(str(args.out))
        return EXIT_OK
    run_dir = progress_root() / args.id
    reasons = argument_refusals(args) + pre_start_refusals(args.id, run_dir, REPO)
    if reasons:
        print(json.dumps({"verdict": "REFUSED", "reasons": reasons}, ensure_ascii=False), flush=True)
        return EXIT_REFUSED
    line, code = execute(args.id, run_dir, args, cal_processes=args.cal_processes, s0_only=args.command == "s0")
    print(json.dumps(line, ensure_ascii=False), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
