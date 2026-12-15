"""reach_diag_v1: the orchestrator (protocol sections 2-6).

Subcommands: selftest, preflight, diag, probe, chain, describe, resume, status, unpack.
Exit codes: 0 a research verdict or REACH_STAGE1_PASS (or a finished descriptive run), 1 INVALID or INVALID_PROBE,
2 refused before starting, 3 stopped in a stage (partial bundle), 4 INFEASIBLE or INFEASIBLE_PROBE (and a chain whose
smoke test failed); the last line printed is one JSON object.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

from work3 import jia_diag, reach_core, reach_text, reach_train, sel_diag
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, Infeasible, InputsFailed,
                           Refused, StageFailed, Stages, ascii_clip, ascii_json, ascii_lines, code_fingerprint,
                           disk_free, json_lines, read_chunk, read_json, reset_claims, sha256_file,
                           spawn, utc_now, write_bundle, write_bytes, write_failure, write_json)
from work3.reach_core import PROTOCOL, sample_id
from work3.sel_diag import StallWatch, repo_head, run_untimed, wait_all

RUN_ID = re.compile(r"reach-(diag|probe|desc-[a-z0-9]+)-[a-z0-9][a-z0-9-]{0,40}")
REACH_FILES = ("scripts/run_reach_diag.sh", "work3/reach_text.py", "work3/reach_core.py", "work3/reach_gpu.py",
               "work3/reach_train.py", "work3/reach_diag.py", "work3/reach_selftest.py")
CODE_FILES = REACH_FILES + tuple(path for path in sel_diag.CODE_FILES if path not in REACH_FILES)
TEXT_FILE = "work3/reach_text.py"
# O5: jobs per unit at most UNIT_CAP; a unit is what one generate call sees (rsample: 5 trajectories per job, cont: 2
# continuations per job), so every call has about 2 x max_num_seqs sequences; BALANCED tasks are cut into equal units,
# a multiple of the four GPUs. O8: verify (retrieval only) reads the whole index once per unit, so its cap is 2,500
# samples (about 34,000 queries; the D1 verification is one unit per GPU)
UNIT_CAP = {"rsample": 500, "replaycheck": 200, "verify": 2500, "cont": 1250, "eval": 2500, "smokegen": 8}
BALANCED = ("rsample", "verify", "cont", "eval")
GPUS = 4
# O1, O2: the generation engine at 0.92 of the card; the searcher next to it with small blocks (and the small encoder
# batch of reach_gpu.ENCODE_BUDGET), without it (verify, replaycheck) with the large blocks 4,096 x 2M
DEFAULT_SETTINGS = {"gpu_memory": 0.92, "max_num_seqs": jia_diag.MAX_NUM_SEQS,
                    "max_batched_tokens": jia_diag.MAX_BATCHED_TOKENS, "search_doc_block": 1 << 17,
                    "search_query_block": 1024, "search_only_doc_block": 1 << 21, "search_only_query_block": 4096}
RESOURCE_KEYS = tuple(DEFAULT_SETTINGS)
GPU_QUERY = "timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,power.limit,clocks.sm"
MIN_FREE_BYTES = 60 * 2**30
STAGES = {"diag": ("R_INPUTS", "R_SMOKE", "R_SAMPLE", "R_VERIFY", "R_CONT", "R_READ"),
          "desc": ("R_INPUTS", "R_SAMPLE", "R_VERIFY", "R_CONT", "R_READ"),
          "probe": ("P_INPUTS", "P_SMOKE", "P_SAMPLE", "P_VERIFY", "P_CONT", "P_BUILD", "P_TRAIN", "P_EVAL",
                    "P_READ")}
INFEASIBLE = {"diag": "INFEASIBLE", "desc": "INFEASIBLE", "probe": "INFEASIBLE_PROBE"}
INVALID = {"diag": "INVALID", "desc": "INVALID", "probe": "INVALID_PROBE"}
DIAG_DONE = ("REACH_STOP", reach_core.STAGE1_PASS)
DESC_LABELS = {"base3b": {}, "q4b": {"enable_thinking": False}, "musique": {}}
SMOKE_TARGET = reach_text.relabel("the topic", "the topic")
EVAL_STATE_MODELS = ("BASE", "RET", "EGR", "EGRU")
LOG = sys.stderr


def say(text):
    print(f"reach_diag {utc_now()} {text}", file=LOG, flush=True)


@dataclass(frozen=True)
class Sizes:
    """The frozen sizes and floors; only the tests and the self-test use smaller ones."""

    d1_per_set: int = 1000
    d3_per_set: int = 2000
    d2_per_set: int = 10000
    p_per_set: int = 2000
    d1m: int = 1000
    samples: int = 5
    k_cont: int = 2
    k_hint: int = 2
    replay_check: int = 200
    q1_min: int = 100
    q1_min_desc: int = 50
    qe_min: int = 160
    np_min: int = 30
    yield_min: int = 300
    ns_min: int = 200
    per_question: int = 2
    arm_cap: int = 4000
    retain: int = 4000
    max_len: int = 4096
    steps: int = reach_train.STEPS
    warmup: int = reach_train.WARMUP
    half: int = reach_train.HALF_BATCH
    token_budget: int = reach_train.TOKEN_BUDGET
    reps: int = reach_core.BOOT_REPS
    examples: int = 30
    smoke_examples: int = 16
    smoke_steps: int = 2
    smoke_gen: int = 8
    check_hashes: bool = True


@dataclass
class Context:
    kind: str
    run: str
    directory: Path
    args: dict
    sizes: object
    fingerprint: str
    head: str
    code_files: dict
    stages: object = None
    cache: dict = field(default_factory=dict)

    @property
    def work(self):
        return self.directory / self.kind


def kind_of(run_id):
    return run_id.split("-")[1]


def desc_label(run_id):
    return run_id.split("-")[2] if kind_of(run_id) == "desc" else None


def write_lines(path, rows):
    write_bytes(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def load_lines(path):
    return json_lines(Path(path).read_text(encoding="utf-8"))


def say_progress(ctx, stage, state, **extra):
    write_json(ctx.directory / "progress.json", {"protocol": PROTOCOL, "kind": ctx.kind, "run": ctx.run,
                                                 "stage": stage, "state": state, "updated_utc": utc_now(), **extra})


# ----------------------------------------------------------------------------- units of GPU jobs

def unit_size(n, task, gpus=GPUS):
    """Jobs per unit (O5): UNIT_CAP[task]; for a BALANCED task the smallest equal cut into a multiple of `gpus` units
    that respects the cap (fewer jobs than GPUs: one job per unit)."""
    cap = UNIT_CAP[task]
    if task not in BALANCED or n <= 0:
        return cap
    units = max(gpus, -(-n // cap))
    units = -(-units // gpus) * gpus
    return max(1, -(-n // units))


def plan_units(directory, jobs, size):
    return [{"name": f"{Path(directory).name}-{index:04d}", "path": str(Path(directory) / f"chunk-{index:04d}.jsonl"),
             "ids": [job["id"] for job in jobs[start:start + size]]}
            for index, start in enumerate(range(0, len(jobs), size))]


def row_key(task, row):
    return row.get("item") if task == "rsample" else row.get("id")


def rows_per_job(task, extra):
    if task == "rsample":
        return extra["samples"] + (1 if extra.get("greedy") else 0)
    return 1


def collect(units, task, extra):
    """The rows of every unit; a missing or damaged chunk is UNIT_MISSING, a chunk whose rows are not exactly its
    planned jobs is moved aside (resume redoes it) and the stage stops with UNIT_MISMATCH (sel_diag_v1.2)."""
    rows = []
    for unit in units:
        found = read_chunk(unit["path"])
        if found is None:
            raise StageFailed("UNIT_MISSING", f"unit {unit['name']} is missing or damaged")
        counts, want = Counter(row_key(task, row) for row in found), rows_per_job(task, extra)
        if set(counts) != set(unit["ids"]) or any(counts[job] != want for job in unit["ids"]):
            path = Path(unit["path"])
            with suppress(OSError):
                path.replace(path.with_name(path.name + ".rejected"))
            raise StageFailed("UNIT_MISMATCH", f"unit {unit['name']}: rows of {len(counts)} jobs for "
                                               f"{len(unit['ids'])} planned ({want} rows each); moved aside")
        rows += found
    return rows


def checked(task, jobs, rows, extra):
    """Every planned job has exactly its rows (and, for sampling, exactly its rollouts); otherwise ROWS_MISMATCH:
    the run reads INCOMPLETE and writes no reading (V6 for the evaluation)."""
    by_job = defaultdict(list)
    for row in rows:
        by_job[row_key(task, row)].append(row)
    problems = []
    ids = [job["id"] for job in jobs]
    if len(set(ids)) != len(ids):
        problems.append("repeated job ids")
    foreign = set(by_job) - set(ids)
    if foreign:
        problems.append(f"{len(foreign)} rows of no planned job")
    want = rows_per_job(task, extra)
    for job in jobs:
        found = by_job.get(job["id"], [])
        if len(found) != want:
            problems.append(f"{job['id']}: {len(found)} rows, {want} expected")
        elif task == "rsample":
            rollouts = sorted(row["rollout"] for row in found)
            expected = sorted(list(range(extra["samples"])) + ([-1] if extra.get("greedy") else []))
            if rollouts != expected:
                problems.append(f"{job['id']}: rollouts {rollouts}")
        elif task == "cont" and job["kind"] == "relabel" and len(found[0].get("em", [])) != job["k"]:
            problems.append(f"{job['id']}: {len(found[0].get('em', []))} continuations")
        elif task == "cont" and job["kind"] == "hint" and len(found[0].get("outs", [])) != job["k"]:
            problems.append(f"{job['id']}: {len(found[0].get('outs', []))} hinted turns")
        if len(problems) > 8:
            break
    if problems:
        raise StageFailed("ROWS_MISMATCH", f"{task}: " + "; ".join(problems[:8]))
    return rows


def run_task(ctx, env, phase, task, jobs, extra=None, policy=None, chat_kwargs=None):
    extra = extra or {}
    if not jobs:
        return []
    say(f"{ctx.run} {phase}: {task}, {len(jobs)} jobs")
    policy = policy or ctx.cache["backend"]["policy"]
    chat = ctx.cache.get("chat_kwargs", {}) if chat_kwargs is None else chat_kwargs
    return checked(task, jobs, env.run_gpu(ctx, phase, task, jobs, extra, policy, chat), extra)


# ----------------------------------------------------------------------------- O7: GPU samples and throughput

class GpuSampler:
    """nvidia-smi once a second for every GPU while a GPU phase runs (O7), appended to `path`; without nvidia-smi
    nothing is written and nothing fails."""

    def __init__(self, path, interval_ms=1000):
        self.path, self.interval, self.process, self.stream = Path(path), interval_ms, None, None

    def __enter__(self):
        if shutil.which("nvidia-smi") is None:
            return self
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = open(self.path, "ab")
            self.process = subprocess.Popen(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits",
                                             "-lms", str(self.interval)], stdout=self.stream,
                                            stderr=subprocess.DEVNULL)
        except OSError:
            self.process = None
        return self

    def __exit__(self, *exc):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.stream is not None:
            self.stream.close()
        return False


def _number(cell):
    try:
        return float(cell)
    except ValueError:
        return None


def _middle(values):
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2] if ordered else None


def _mean(values):
    return round(math.fsum(values) / len(values), 1) if values else None


def gpu_summary(lines):
    """{GPU index: utilisation, power and memory} of nvidia-smi samples (GPU_QUERY, csv, no header, no units);
    unreadable fields ([N/A]) are skipped."""
    found = defaultdict(lambda: defaultdict(list))
    for line in lines:
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(GPU_QUERY.split(",")):
            continue
        for key, cell in zip(("util", "mem_used", "mem_total", "power", "power_limit", "sm_clock"), cells[2:]):
            value = _number(cell)
            if value is not None:
                found[cells[1]][key].append(value)
    out = {}
    for index, values in sorted(found.items()):
        util, power, limit = values["util"], values["power"], values["power_limit"]
        out[index] = {"samples": len(util), "util_mean": _mean(util), "util_p50": _middle(util),
                      "util_ge90_share": round(sum(1 for value in util if value >= 90) / len(util), 3) if util else None,
                      "power_mean_w": _mean(power), "power_p50_w": _middle(power),
                      "power_max_w": max(power) if power else None, "power_limit_w": max(limit) if limit else None,
                      "power_mean_share_of_limit": round(_mean(power) / max(limit), 3) if power and limit and max(limit)
                      else None, "mem_used_max_mib": max(values["mem_used"]) if values["mem_used"] else None,
                      "mem_total_mib": max(values["mem_total"]) if values["mem_total"] else None,
                      "sm_clock_mean_mhz": _mean(values["sm_clock"])}
    return out


def throughput_summary(rows):
    """One phase's per-unit timings (reach_gpu.worker): time in generation and in retrieval, generated tokens per
    second of generation, the retrieval share of the wall time, the retrieval settings seen and the fallbacks; O9 the
    workers' start-up (spawn until the backend is ready) and the retrieval time spent encoding queries, copying index
    rows into the host buffer and moving them to the GPU (sums over the units, like the other times); every generate
    call as [sequences, seconds, generated tokens, longest output] and the fill, generated tokens over sequences times
    the longest output summed over the calls (low: most sequences finish long before the last one)."""
    total = defaultdict(float)
    for row in rows:
        for key in ("wall_s", "gen_s", "search_s", "gen_tokens", "sequences", "queries", "jobs", "gen_calls",
                    "search_calls", "search_encode_s", "search_stage_s", "search_upload_s"):
            total[key] += row.get(key) or 0
    startup = [row["startup_s"] for row in rows if row.get("startup_s") is not None]
    calls = [call for row in rows for call in row.get("gen_log") or []]
    slots = sum(call[0] * call[3] for call in calls)
    settings = sorted({json.dumps(row["search"], sort_keys=True) for row in rows if row.get("search")})
    return {"units": len(rows), **{key: round(value, 1) for key, value in sorted(total.items())},
            "workers": len(startup), "startup_s_mean": round(sum(startup) / len(startup), 1) if startup else None,
            "startup_s_max": max(startup) if startup else None,
            "gen_fill": round(sum(call[2] for call in calls) / slots, 3) if slots else None, "gen_log": calls,
            "gen_tokens_per_gen_s": round(total["gen_tokens"] / total["gen_s"], 1) if total["gen_s"] else None,
            "search_share_of_wall": round(total["search_s"] / total["wall_s"], 3) if total["wall_s"] else None,
            "search_settings": [json.loads(text) for text in settings],
            "oom_fallbacks": sum(len(row.get("oom_fallbacks") or []) for row in rows)}


def read_timings(path):
    rows = []
    for line in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
        with suppress(ValueError):
            rows.append(json.loads(line))
    return rows


def write_usage(directory):
    """gpu_usage.json and throughput.json (O7) from logs/gpu-*.csv and status/*.timing.jsonl; neither without data."""
    directory = Path(directory)
    with suppress(Exception):
        usage = {path.stem[len("gpu-"):]: gpu_summary(path.read_text(encoding="ascii", errors="replace").splitlines())
                 for path in sorted((directory / "logs").glob("gpu-*.csv"))}
        if usage:
            write_json(directory / "gpu_usage.json", {"protocol": PROTOCOL, "interval_ms": 1000, "query": GPU_QUERY,
                                                      "phases": usage})
    with suppress(Exception):
        rows = defaultdict(list)
        for path in sorted((directory / "status").glob("*.timing.jsonl")):
            rows[path.name[:-len(".timing.jsonl")].rsplit("-", 1)[0]] += read_timings(path)
        if rows:
            write_json(directory / "throughput.json", {"protocol": PROTOCOL, "phases": {
                phase: throughput_summary(found) for phase, found in sorted(rows.items())}})


# ----------------------------------------------------------------------------- the factory environment

class RealEnv(sel_diag.RealEnv):
    """The inputs of sel_diag's environment, the reach_gpu workers and the reach_train trainers."""

    name = "factory"

    def run_gpu(self, ctx, phase, task, jobs, extra, policy, chat_kwargs):
        from work3 import reach_gpu

        directory = ctx.work / "units" / phase
        units = plan_units(directory, jobs, unit_size(len(jobs), task))
        jobs_path = directory / "jobs.jsonl"
        if not jobs_path.is_file():
            write_lines(jobs_path, jobs)
        if any(read_chunk(unit["path"]) is None for unit in units):
            backend, settings = ctx.cache["backend"], {**DEFAULT_SETTINGS, **ctx.args["settings"]}
            solo = reach_gpu.MODES[task] == "search"
            search = {"placement": "solo" if solo else "coresident",
                      "doc_block": settings["search_only_doc_block" if solo else "search_doc_block"],
                      "query_block": settings["search_only_query_block" if solo else "search_query_block"],
                      "encode_budget": reach_gpu.ENCODE_BUDGET["solo" if solo else "coresident"], "cand": 64}
            claims = directory / "claims"
            reset_claims(claims)
            processes = []
            for rank, device in enumerate(self.devices()):
                plan = {"protocol": PROTOCOL, "rank": rank, "task": task, "jobs": str(jobs_path), "units": units,
                        "claims": str(claims), "status": str(ctx.directory / "status" / f"{phase}-{rank}.json"),
                        "gpu_seed": reach_core.GPU_SEED, "policy": str(policy), "chat_kwargs": chat_kwargs or {},
                        "e5": backend["e5"], "shards": backend["shards"],
                        "expected_manifest": backend["expected_manifest"], "corpus": backend["corpus"],
                        "offsets": backend["offsets"],
                        "vllm": {"gpu_memory_utilization": settings["gpu_memory"],
                                 "max_num_seqs": settings["max_num_seqs"],
                                 "max_num_batched_tokens": settings["max_batched_tokens"]},
                        "search": search, **extra, "spawned_at": round(time.time(), 3)}  # O9: start-up time
                path = ctx.directory / "plans" / f"{phase}-{rank}.json"
                write_json(path, plan)
                processes.append(spawn("work3.reach_gpu", path, rank, device,
                                       ctx.directory / "logs" / f"worker-{phase}-{rank}.log"))
            with GpuSampler(ctx.directory / "logs" / f"gpu-{phase}.csv"):
                wait_all(processes, phase.upper(), StallWatch(phase.upper(), [directory, ctx.directory / "status"],
                                                              ctx.directory))
        return collect(units, task, extra)

    def train(self, ctx, plans):
        """Every plan on its own GPU, four at a time; a finished one (result.json and its merged checkpoint) is not
        run again. Returns {arm: result}."""
        devices = self.devices()
        todo = [plan for plan in plans if not (Path(plan["out"]) / "result.json").is_file() or
                not (Path(plan["merged"]) / reach_train.MERGED_MARK).is_file()]
        for wave, start in enumerate(range(0, len(todo), len(devices))):
            processes = []
            for plan, device in zip(todo[start:start + len(devices)], devices):
                path = ctx.directory / "plans" / f"train-{plan['arm']}.json"
                write_json(path, plan)
                processes.append(spawn("work3.reach_train", path, 0, device,
                                       ctx.directory / "logs" / f"train-{plan['arm']}.log"))
            with GpuSampler(ctx.directory / "logs" / f"gpu-train-{wave}.csv"):
                wait_all(processes, "TRAIN", StallWatch("TRAIN", [Path(plan["out"]) for plan in todo],
                                                        ctx.directory))
        return {plan["arm"]: read_json(Path(plan["out"]) / "result.json") for plan in plans}

    def merge(self, ctx, plan):
        path = ctx.directory / "plans" / f"merge-{plan['arm']}.json"
        write_json(path, {**plan, "action": "merge"})
        process = spawn("work3.reach_train", path, 0, self.devices()[0],
                        ctx.directory / "logs" / f"merge-{plan['arm']}.log")
        with GpuSampler(ctx.directory / "logs" / f"gpu-merge-{plan['arm'].lower()}.csv"):
            wait_all([process], "MERGE", StallWatch("MERGE", [Path(plan["merged"])], ctx.directory))

    def software(self):
        """The versions of the inference environment (CPU only); InputsFailed when one of them does not import."""
        code = ("import json, torch, transformers, vllm, safetensors, numpy; print(json.dumps({'torch': "
                "torch.__version__, 'transformers': transformers.__version__, 'vllm': vllm.__version__, "
                "'safetensors': safetensors.__version__, 'numpy': numpy.__version__}))")
        try:
            done = run_untimed([sys.executable, "-c", code], "SOFTWARE", env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        except OSError as error:
            raise InputsFailed("SOFTWARE", f"{type(error).__name__}: {error}") from error
        if done.returncode:
            raise InputsFailed("SOFTWARE", done.stderr[-800:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def checkpoint(self, policy):
        """The SHA-256 of every file of a checkpoint, its size and the stored precision of its weights."""
        root = Path(policy)
        files = {str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}
        size = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        return {"files": files, "bytes": size, "dtype": stored_dtype(root)}

    def alt_rows(self, path):
        from work3.rspo_data import dedupe, read_flashrag

        found = read_flashrag(path)
        return dedupe(found["rows"])[0], {key: value for key, value in found["stats"].items() if key != "samples"}, \
            {row["qkey"] for row in found["rows"]}


def stored_dtype(root):
    """The dtype of the first tensor of the first safetensors file (read from its header), else config.json's."""
    root = Path(root)
    files = sorted(root.glob("*.safetensors"))
    if files:
        with suppress(OSError, ValueError, KeyError, StopIteration):
            with open(files[0], "rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(size))
            name = next(key for key in header if key != "__metadata__")
            return header[name]["dtype"]
    with suppress(OSError, ValueError):
        return json.loads((root / "config.json").read_text(encoding="utf-8")).get("torch_dtype")
    return None


# ----------------------------------------------------------------------------- inputs and sets (2.2, 2.3)

def read_inputs(ctx, env):
    """The five data files, the rebuilt old sets and the four new sets (InputsFailed on any mismatch)."""
    args, sizes = ctx.args, ctx.sizes
    rows, files, qkeys = {}, {}, {}
    for dataset, split in reach_core.DATA_FILES:
        found, stats, keys = env.read_rows(args, dataset, split)
        label = f"{dataset}/{split}"
        rows[label], files[label], qkeys[label] = found, {k: v for k, v in stats.items() if k != "samples"}, keys
    from work3 import jia_g0

    changed = [label for label, digest in jia_g0.V1_DATA_SHA256.items() if files[label].get("sha256") != digest]
    if changed:
        raise InputsFailed("INPUTS_CHANGED", "data files differ: " + ", ".join(changed))
    train_rows = {name: rows[f"{name}/train"] for name in reach_core.TRAIN_DATASETS}
    eval_rows = {"nq": rows["nq/test"], "hotpotqa": rows["hotpotqa/dev"]}
    train_qkeys = qkeys["nq/train"] | qkeys["hotpotqa/train"]
    try:
        x_train, eval_exclude, old = reach_core.old_sets(eval_rows, train_rows, train_qkeys, sizes.check_hashes)
        p_rows = {dataset: rows[f"{dataset}/{split}"] for dataset, split in reach_core.P_FILES}
        sets, counts = reach_core.new_sets(train_rows, p_rows, x_train, eval_exclude, train_qkeys, sizes)
    except (reach_core.SetShort, reach_core.SetMismatch) as error:
        raise InputsFailed(error.code, str(error)) from error
    return {"files": files, "old_sets": old, "sets": sets, "counts": counts, "train_qkeys": train_qkeys}


def not_nfc(entries):
    """F1 (report only): the questions of a set with a gold alias that is not in Unicode NFC. Exact match compares
    the answer with the aliases without Unicode normalisation (Search-R1's rule, unchanged), and a generated answer
    comes from NFC token ids, so these are the questions where that rule can read a copied alias as different."""
    return sum(1 for entry in entries if any(isinstance(alias, str) and unicodedata.normalize("NFC", alias) != alias
                                             for alias in entry.get("golden") or []))


def set_record(sets, counts):
    return {label: {"questions": len(entries), "sha256": reach_core.set_sha256(label, entries),
                    "counts": counts.get(label), "golden_not_nfc": not_nfc(entries)}
            for label, entries in sets.items()}


def stage_inputs(ctx, env):
    """R_INPUTS: the checkpoint, the retrieval inputs, the software, the data files and every set."""
    work, args = ctx.work, ctx.args
    backend = env.backend(args)
    label = desc_label(ctx.run)
    if label in ("base3b", "q4b"):
        policy = args.get("policy")
        if not policy or not Path(policy).is_dir():
            raise InputsFailed("NA", f"descriptive run {label}: no --policy checkpoint (recorded as NA)")
        backend["policy"] = str(Path(policy).resolve())
    found = read_inputs(ctx, env)
    sets = found["sets"]
    if label == "musique":
        path = Path(args.get("alt_train") or Path(args["data_root"]) / "musique" / "train.jsonl")
        if not path.is_file():
            raise InputsFailed("NA", f"descriptive run musique: {path} does not exist (recorded as NA)")
        rows, stats, _keys = env.alt_rows(path)
        found["files"]["musique/train"] = stats
        try:
            entries, count = reach_core.d1m_set(rows, found["train_qkeys"], sets["p"], ctx.sizes.d1m)
        except reach_core.SetShort as error:
            raise InputsFailed(error.code, str(error)) from error
        sets["d1m"], found["counts"]["d1m"] = entries, count
    chat = args.get("chat_kwargs")
    chat = DESC_LABELS.get(label, {}) if chat is None else chat
    info = {"protocol": PROTOCOL, "backend": backend, "chat_kwargs": chat,
            "checkpoint": env.checkpoint(backend["policy"]), "software": env.software(), "files": found["files"],
            "old_sets": found["old_sets"], "sets": set_record(sets, found["counts"])}
    for name, entries in sets.items():
        write_lines(work / "sets" / f"{name}.jsonl", entries)
    write_json(work / "data_inputs.json", info)
    return ["data_inputs.json"] + [f"sets/{name}.jsonl" for name in sets]


def loaded(ctx, name):
    if name not in ctx.cache:
        ctx.cache[name] = load_lines(ctx.work / f"{name}.jsonl") if (ctx.work / f"{name}.jsonl").is_file() else None
    return ctx.cache[name]


def load_base(ctx, work=None):
    work = work or ctx.work
    info = read_json(work / "data_inputs.json")
    ctx.cache["backend"], ctx.cache["chat_kwargs"] = info["backend"], info.get("chat_kwargs", {})
    return info


def entries_of(work, name):
    return load_lines(Path(work) / "sets" / f"{name}.jsonl")


# ----------------------------------------------------------------------------- the smoke test (2.11)

def smoke_test(ctx, env, entries, label):
    """2 LoRA steps on 16 examples, merge, save, load the merged model in the generation engine and generate 8
    greedy turns; returns the record (never raises)."""
    sizes, out = ctx.sizes, ctx.work / "smoke"
    result = {"ok": False, "stage": label}
    try:
        examples = [{"arm": "SMOKE", "set": "d1", "item": entry["item"], "rollout": 0, "question": entry["question"],
                     "turns": [], "t": 1, "prefix_len": None, "target": SMOKE_TARGET, "length": 0}
                    for entry in entries[:sizes.smoke_examples]]
        write_lines(out / "examples.jsonl", examples)
        plan = train_plan(ctx, "SMOKE", "smoke", None, out / "examples.jsonl", out / "run", out / "model",
                          steps=sizes.smoke_steps)
        found = env.train(ctx, [plan])["SMOKE"]
        result.update(losses_finite=found.get("losses_finite"), first_loss=found.get("first_loss"),
                      last_loss=found.get("last_loss"), merged=(out / "model" / reach_train.MERGED_MARK).is_file())
        jobs = [{"id": f"smoke|{index}", "question": entry["question"]}
                for index, entry in enumerate(entries[:sizes.smoke_gen])]
        rows = run_task(ctx, env, f"{label.lower()}-smokegen", "smokegen", jobs, policy=out / "model")
        result.update(loaded=True, generated=sum(1 for row in rows if row["text"].strip()), requested=len(jobs))
        result["ok"] = bool(result["losses_finite"]) and result["merged"] and result["generated"] == len(jobs)
        if not result["ok"]:
            result["reason"] = "a loss is not finite, the merged checkpoint is missing or a generated turn is empty"
    except Exception as error:  # the record says what failed; the caller decides what it means
        result["reason"] = f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]
    finally:
        shutil.rmtree(out / "model", ignore_errors=True)
    write_json(ctx.work / "smoke.json", result)
    return result


def train_plan(ctx, arm, family, retain, target, out, merged, steps=None):
    backend, sizes = ctx.cache["backend"], ctx.sizes
    return {"action": "train", "arm": arm, "family": family, "policy": backend["policy"],
            "retain": str(retain) if retain else None, "target": str(target) if target else None, "out": str(out),
            "merged": str(merged), "steps": steps or sizes.steps, "warmup": min(sizes.warmup, steps or sizes.warmup),
            "half": sizes.half, "token_budget": sizes.token_budget, "lr": reach_train.PEAK_LR, "rank": reach_train.RANK,
            "alpha": reach_train.ALPHA, "clip": reach_train.CLIP, "seed": reach_core.reach_seed("lora"),
            "corpus": backend["corpus"], "offsets": backend["offsets"],
            "chat_kwargs": ctx.cache.get("chat_kwargs", {})}


# ----------------------------------------------------------------------------- jobs

def sample_jobs(entries):
    return [{"id": entry["item"], "item": entry["item"], "dataset": entry["dataset"], "question": entry["question"],
             "golden": entry["golden"]} for entry in entries]


def trajectory(label, entry, record):
    return {"set": label, "item": record["item"], "rollout": record["rollout"], "question": entry["question"],
            "golden": entry["golden"], "turns": record["turns"], "ctx_sha": record["ctx_sha"]}


def verify_jobs(label, entries, records, strict_too):
    """The ME samples (and, with strict_too, those that are ME with the strict aliases: 2.14's sensitivity)."""
    golden = {entry["item"]: entry for entry in entries}
    jobs = []
    for record in records:
        entry = golden[record["item"]]
        names = {reach_text.sample_class(record, entry["golden"])}
        if strict_too:
            names.add(reach_text.sample_class(record, entry["golden"], strict=True))
        if "ME" in names:
            jobs.append({"id": sample_id(label, record["item"], record["rollout"]), "item": record["item"],
                         "rollout": record["rollout"], "question": entry["question"], "golden": entry["golden"],
                         "turns": record["turns"]})
    return jobs


def relabel_job(label, entry, record, branch, t, entity, query, k):
    return {"id": sample_id(label, record["item"], record["rollout"]) + f"|{branch}", "kind": "relabel",
            "branch": branch, "t": t, "e": entity, "q": query, "k": k, **trajectory(label, entry, record)}


def hint_job(label, entry, record, hint, k):
    return {"id": sample_id(label, record["item"], record["rollout"]) + f"|{hint}", "kind": "hint", "hint": hint,
            "T": record["T"], "k": k, **trajectory(label, entry, record)}


def by_sample(rows):
    return {(row["item"], row["rollout"]): row for row in rows}


def by_id(rows):
    return {row["id"]: row for row in rows}


# ----------------------------------------------------------------------------- the diagnosis (2.4-2.10)

def stage_diag(ctx, env, stage):
    work, sizes = ctx.work, ctx.sizes
    label = "d1m" if desc_label(ctx.run) == "musique" else "d1"
    if stage == "R_INPUTS":
        return stage_inputs(ctx, env), None
    load_base(ctx)
    entries = entries_of(work, label)
    if stage == "R_SMOKE":
        found = smoke_test(ctx, env, entries_of(work, "d1"), "R_SMOKE")
        return ["smoke.json"], None
    if stage == "R_SAMPLE":
        rows = run_task(ctx, env, f"{label}-sample", "rsample", sample_jobs(entries),
                        {"label": label, "samples": sizes.samples, "greedy": False})
        write_lines(work / f"{label}_records.jsonl", rows)
        return [f"{label}_records.jsonl"], None
    records = loaded(ctx, f"{label}_records")
    if stage == "R_VERIFY":
        queries = sorted({turn["query"] for record in records for turn in record["turns"]
                          if turn.get("shown") is not None and turn.get("query")})
        chosen = random.Random(reach_core.reach_seed("replaycheck")).sample(queries, min(sizes.replay_check,
                                                                                        len(queries)))
        check = run_task(ctx, env, "replaycheck", "replaycheck",
                         [{"id": str(index), "query": query} for index, query in enumerate(chosen)])
        write_json(work / "v1.json", {"queries": len(check), "same": sum(1 for row in check if row["same"]),
                                      "pool_same": sum(1 for row in check if row.get("pool_same"))})
        rows = run_task(ctx, env, f"{label}-verify", "verify", verify_jobs(label, entries, records, True))
        write_lines(work / f"{label}_verify.jsonl", rows)
        return ["v1.json", f"{label}_verify.jsonl"], None
    verify = by_sample(loaded(ctx, f"{label}_verify"))
    if stage == "R_CONT":
        write_lines(work / f"{label}_cont.jsonl", run_task(ctx, env, f"{label}-cont", "cont",
                                                         diag_cont_jobs(label, entries, records, verify, sizes)))
        return [f"{label}_cont.jsonl"], None
    if stage == "R_READ":
        return read_diag(ctx, label, entries, records, verify, by_id(loaded(ctx, f"{label}_cont")))
    raise ValueError(stage)


def diag_cont_jobs(label, entries, records, verify, sizes):
    """2.7 and 2.8 on D1: q* and placebo continuations of the R1 samples, hinted turns of the R0E states."""
    golden = {entry["item"]: entry for entry in entries}
    classes = reach_core.classes_of(entries, records, verify)
    jobs = []
    for record in records:
        name, entry = classes[(record["item"], record["rollout"])], golden[record["item"]]
        if name == "R1":
            row = verify[(record["item"], record["rollout"])]
            star = row["star"]
            jobs.append(relabel_job(label, entry, record, "hqr", row["t_star"], star["e"], star["q"], sizes.k_cont))
            placebo = reach_core.placebo_of(row)
            if placebo is not None:
                jobs.append(relabel_job(label, entry, record, "pla", row["t_star"], placebo["e"], placebo["q"],
                                        sizes.k_cont))
        elif name == "R0E":
            jobs.append(hint_job(label, entry, record, "r0", sizes.k_hint))
    return jobs


def validity(ctx, records, cont, v1, descriptive):
    """V1-V4 (2.9); a descriptive run only reports V2."""
    turns = [turn for record in records for turn in record["turns"]]
    valid = sum(1 for turn in turns if turn["action"] in ("search", "answer"))
    hints = [row for row in cont.values() if row["kind"] == "hint"]
    out = {"V1": {"queries": v1["queries"], "same": v1["same"], "pass": v1["same"] == v1["queries"]},
           "V2": {"valid_turns": valid, "turns": len(turns), "pass": 100 * valid >= 95 * len(turns)},
           "V3": {"rebuilt": len(cont), "same": sum(1 for row in cont.values() if row["v3"]),
                  "pass": all(row["v3"] for row in cont.values())},
           "V4": {"hinted": len(hints), "intact": sum(1 for row in hints if row["v4"]),
                  "pass": all(row["v4"] for row in hints)}}
    if descriptive:
        out["V2"]["reported_only"] = True
    out["pass"] = all(out[name]["pass"] for name in ("V1", "V3", "V4")) and (descriptive or out["V2"]["pass"])
    return out


def read_diag(ctx, label, entries, records, verify, cont):
    work, sizes = ctx.work, ctx.sizes
    descriptive = ctx.kind == "desc"
    check = validity(ctx, records, cont, read_json(work / "v1.json"), descriptive)
    write_json(work / "validity.json", check)
    if not check["pass"]:
        failed = [name for name in ("V1", "V2", "V3", "V4") if not check[name]["pass"] and
                  not check[name].get("reported_only")]
        raise Infeasible(INVALID[ctx.kind], "VALIDITY", "validity checks failed: " + ", ".join(failed))
    counts = reach_core.stage1_counts(entries, records, verify, cont, sizes, label)
    gates = reach_core.stage1_gates(counts, sizes)
    hqr, egr = reach_core.stage1_states(gates)
    conclusion, alive = reach_core.stage1_conclusion(hqr, egr)
    summary = {"protocol": PROTOCOL, "run": ctx.run, "set": label, "counts": counts, "gates": gates,
               "states": {"HQR": hqr, "EGR": egr}, "readings": stage1_readings(ctx, label, entries, records, verify,
                                                                                cont)}
    if descriptive:
        summary.update(descriptive=True, label=desc_label(ctx.run))
        if desc_label(ctx.run) == "musique":
            summary["alt_testbed_eligible"] = reach_core.descriptive_eligible(counts, sizes)
        verdict = "DESCRIPTIVE"
    else:
        summary.update(conclusion=conclusion, alive=alive)
        verdict = conclusion
    write_json(work / "stage1.json", summary)
    write_lines(work / "examples.jsonl", stage1_examples(entries, records, verify, cont, sizes, label))
    smoke = read_json(work / "smoke.json") if (work / "smoke.json").is_file() else None
    write_json(ctx.directory / "verdict.json", {"protocol": PROTOCOL, "run": ctx.run, "kind": ctx.kind,
                                                "verdict": verdict, "states": summary["states"],
                                                "alive": alive if not descriptive else None,
                                                "smoke_ok": smoke.get("ok") if smoke else None,
                                                "alt_testbed_eligible": summary.get("alt_testbed_eligible"),
                                                "utc": utc_now()})
    return ["validity.json", "stage1.json", "examples.jsonl"], verdict


def stage1_readings(ctx, label, entries, records, verify, cont):
    """2.14, the readings of the first stage that are only reported."""
    sizes = ctx.sizes
    classes = reach_core.classes_of(entries, records, verify)
    wrong = reach_core.all_wrong(entries, records, sizes.samples)
    by_record = {(record["item"], record["rollout"]): record for record in records}
    dataset = {entry["item"]: entry["dataset"] for entry in entries}
    out = {"shares": reach_core.class_shares(entries, classes),
           "all_wrong": {"questions": len(wrong), "of": len(entries),
                         "classes": dict(Counter(name for (item, _r), name in classes.items() if item in wrong))}}
    r0e = [key for key, name in classes.items() if name == "R0E"]
    out["r0e_answer_in_docs"] = {"in_docs": sum(1 for key in r0e if by_record[key].get("ans_in_docs")),
                                 "of": len(r0e)}
    rows = [verify[key] for key, name in classes.items() if name in ("R1", "R2")]
    r1 = [verify[key] for key, name in classes.items() if name == "R1"]
    points = [point for row in rows for point in row["points"]]
    bits = [row["leak_bits"] for row in r1]
    out["r1_makeup"] = {"source": dict(Counter(row["star"]["source"] for row in r1)),
                        "template": dict(Counter(row["star"]["template"] for row in r1)),
                        "t_star_action": dict(Counter(row["t_star_action"] for row in r1)),
                        "mean_candidates": (sum(p["cands"] for p in points) / len(points)) if points else None,
                        "mean_queries": (sum(p["queries"] for p in points) / len(points)) if points else None,
                        "leak_bits_mean": (sum(bits) / len(bits)) if bits else None,
                        "leak_bits_max": max(bits) if bits else None,
                        "me_without_candidates": [sum(1 for row in rows if row["no_cands"]), len(rows)]}
    strict = reach_core.classes_of(entries, records, verify, strict=True)
    s_r1 = [key for key, name in strict.items() if name == "R1"]
    out["strict"] = {"n_ME": sum(1 for name in strict.values() if name in ("R1", "R2")), "n1": len(s_r1),
                     "Q1": len({item for item, _r in s_r1}),
                     "Q_E": len({item for (item, _r), name in strict.items() if name == "R0E" and item in wrong})}
    per = {}
    for name in sorted(set(dataset.values())):
        r1_keys = [key for key, cls in classes.items() if cls == "R1" and dataset[key[0]] == name]
        hqr = [cont.get(sample_id(label, *key) + "|hqr") for key in r1_keys]
        pla = [(cont.get(sample_id(label, *key) + "|hqr"), cont.get(sample_id(label, *key) + "|pla"))
               for key in r1_keys if cont.get(sample_id(label, *key) + "|pla")]
        hints = [cont.get(sample_id(label, *key) + "|r0") for key, cls in classes.items()
                 if cls == "R0E" and dataset[key[0]] == name]
        outs = [out_ for row in hints if row for out_ in row["outs"]]
        per[name] = {"n1": len(r1_keys), "A": sum(1 for row in hqr if row and any(row["em"])), "n_p": len(pla),
                     "A_p": sum(1 for a, _b in pla if any(a["em"])), "B_p": sum(1 for _a, b in pla if any(b["em"])),
                     "n0": len(hints), "V": sum(1 for row in hints if row and any(o["passed"] for o in row["outs"])),
                     "hinted_turns": len(outs), "answered_right": sum(1 for o in outs if o["action"] == "answer"
                                                                       and o["em"]),
                     "cites": sum(1 for o in outs if o["cites"]), "mentions_hint": sum(1 for o in outs
                                                                                      if o["mentions_hint"])}
    out["per_dataset"] = per
    units = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for key, name in classes.items():
        unit = units[key[0]]
        if name in ("R1", "R2"):
            unit[1] += 1
        if name == "R1":
            unit[0] += 1
            row = cont.get(sample_id(label, *key) + "|hqr")
            unit[2] += int(bool(row) and any(row["em"]))
        if name == "R0E":
            unit[4] += 1
            row = cont.get(sample_id(label, *key) + "|r0")
            unit[3] += int(bool(row) and any(o["passed"] for o in row["outs"]))
    values = list(units.values())
    out["intervals_95"] = {
        "H-P1 n1/n_ME": reach_core.ratio_interval([(u[0], u[1]) for u in values], "hp1", sizes.reps),
        "H-P2 A/n1": reach_core.ratio_interval([(u[2], u[0]) for u in values], "hp2", sizes.reps),
        "E-P2 V/n0": reach_core.ratio_interval([(u[3], u[4]) for u in values], "ep2", sizes.reps)}
    return out


def stage1_examples(entries, records, verify, cont, sizes, label):
    golden = {entry["item"]: entry for entry in entries}
    classes = reach_core.classes_of(entries, records, verify)
    by_record = {(record["item"], record["rollout"]): record for record in records}
    order = sorted(classes, key=lambda key: reach_core.reach_key("example", *key))
    out = []
    for key in [key for key in order if classes[key] == "R1"][:sizes.examples]:
        row, record = verify[key], by_record[key]
        turn = record["turns"][row["t_star"] - 1]
        found = cont.get(sample_id(label, *key) + "|hqr") or {"em": []}
        out.append({"class": "R1", "item": key[0], "rollout": key[1],
                    "question": ascii_clip(golden[key[0]]["question"], 300), "t_star": row["t_star"],
                    "original_action": turn["action"],
                    "original": ascii_clip(turn["query"] if turn["action"] == "search" else record["answer"], 200),
                    "e_star": ascii_clip(row["star"]["e"], 200), "q_star": ascii_clip(row["star"]["q"], 300),
                    "source": row["star"]["source"], "template": row["star"]["template"],
                    "continuations_right": found["em"]})
    for key in [key for key in order if classes[key] == "R0E"][:sizes.examples]:
        record = by_record[key]
        found = cont.get(sample_id(label, *key) + "|r0") or {"outs": []}
        good = next((o for o in found["outs"] if o["passed"]), None)
        out.append({"class": "R0E", "item": key[0], "rollout": key[1],
                    "question": ascii_clip(golden[key[0]]["question"], 300),
                    "wrong_answer": ascii_clip(record["answer"], 200), "gold_alias": ascii_clip(found.get("g"), 200),
                    "reasoning": ascii_clip(reach_text.head_of(good["text"]), 300) if good else None})
    return out


# ----------------------------------------------------------------------------- the probe (2.11-2.13)

def probe_upstream(ctx):
    return Path(ctx.args["root"]) / ctx.args["diag_run"]


def stage_probe(ctx, env, stage):
    work, sizes = ctx.work, ctx.sizes
    diag_dir = probe_upstream(ctx)
    if stage == "P_INPUTS":
        sel_diag.verify_upstream(diag_dir, STAGES["diag"])
        recorded = read_json(diag_dir / "inputs.json").get("code_files", {})
        if recorded.get(TEXT_FILE) != ctx.code_files.get(TEXT_FILE):
            raise InputsFailed("TEXT_RULES_CHANGED", f"{TEXT_FILE} differs from the one {ctx.args['diag_run']} ran with")
        verdict = read_json(diag_dir / "verdict.json")
        info = read_json(diag_dir / "diag" / "data_inputs.json")
        software = env.software()
        write_json(work / "data_inputs.json", {**info, "software": software})
        write_json(work / "probe_inputs.json", {"protocol": PROTOCOL, "diag_run": ctx.args["diag_run"],
                                                "diag_fingerprint": read_json(diag_dir / "inputs.json")["fingerprint"],
                                                "fingerprint": ctx.fingerprint, "alive": verdict["alive"],
                                                "stage1_states": verdict["states"], "software": software,
                                                "disk_free_gib": round(disk_free(work) / 2**30, 1)})
        return ["probe_inputs.json", "data_inputs.json"], None
    load_base(ctx)
    upstream = diag_dir / "diag"
    alive = read_json(work / "probe_inputs.json")["alive"]
    if stage == "P_SMOKE":
        found = smoke_test(ctx, env, entries_of(upstream, "d1"), "P_SMOKE")
        if not found["ok"]:
            raise InputsFailed("SMOKE_FAILED", found.get("reason") or "the smoke test failed")
        return ["smoke.json"], None
    d2, d3 = entries_of(upstream, "d2"), entries_of(upstream, "d3")
    if stage == "P_SAMPLE":
        for label, entries in (("d2", d2), ("d3", d3)):
            rows = run_task(ctx, env, f"{label}-sample", "rsample", sample_jobs(entries),
                            {"label": label, "samples": sizes.samples, "greedy": False})
            write_lines(work / f"{label}_records.jsonl", rows)
        return ["d2_records.jsonl", "d3_records.jsonl"], None
    r2, r3 = loaded(ctx, "d2_records"), loaded(ctx, "d3_records")
    if stage == "P_VERIFY":
        for label, entries, records in (("d2", d2, r2), ("d3", d3, r3)):
            write_lines(work / f"{label}_verify.jsonl", run_task(ctx, env, f"{label}-verify", "verify",
                                                                verify_jobs(label, entries, records, False)))
        return ["d2_verify.jsonl", "d3_verify.jsonl"], None
    v2, v3 = by_sample(loaded(ctx, "d2_verify")), by_sample(loaded(ctx, "d3_verify"))
    if stage == "P_CONT":
        rows = run_task(ctx, env, "d2-cont", "cont", probe_cont_jobs(d2, r2, v2, alive, sizes))
        write_lines(work / "d2_cont.jsonl", rows)
        bad = [row["id"] for row in rows if not row["v3"] or (row["kind"] == "hint" and not row["v4"])]
        if bad:  # V3 and V4 hold for every continuation (2.9)
            raise Infeasible("INVALID_PROBE", "V3_V4", f"{len(bad)} continuations not rebuilt or hinted intact, "
                                                       f"e.g. {bad[:3]}")
        return ["d2_cont.jsonl"], None
    cont = by_id(loaded(ctx, "d2_cont"))
    if stage == "P_BUILD":
        return build_sft(ctx, d2, r2, v2, cont, d3, r3, v3, alive), None
    counts = read_json(work / "sft_counts.json")
    trained = counts["train_arms"]
    if stage == "P_TRAIN":
        return train_arms(ctx, env, trained), None
    if stage == "P_EVAL":
        return evaluate(ctx, env, trained, counts, d3, r3, v3), None
    if stage == "P_READ":
        return read_probe(ctx, counts, d3, r3, v3)
    raise ValueError(stage)


def probe_cont_jobs(d2, records, verify, alive, sizes):
    """2.11: on D2, q* continuations of the R1 samples (HQR), hinted turns of the R0E states and the ungated hinted
    turns of the ME samples that end with an answer after at least one executed search (EGR)."""
    golden = {entry["item"]: entry for entry in d2}
    classes = reach_core.classes_of(d2, records, verify)
    jobs = []
    for record in records:
        name, entry = classes[(record["item"], record["rollout"])], golden[record["item"]]
        if "HQR" in alive and name == "R1":
            row = verify[(record["item"], record["rollout"])]
            jobs.append(relabel_job("d2", entry, record, "hqr", row["t_star"], row["star"]["e"], row["star"]["q"],
                                    sizes.k_cont))
        if "EGR" in alive:
            if name == "R0E":
                jobs.append(hint_job("d2", entry, record, "r0", sizes.k_hint))
            elif name in ("R1", "R2") and ends_with_answer(record, searched=True):
                jobs.append(hint_job("d2", entry, record, "me", sizes.k_hint))
    return jobs


def ends_with_answer(record, searched=False):
    """The trajectory's last turn is an `answer` (its turn T); with `searched`, also some earlier executed search (the
    ungated hint of 2.11 needs an observation block to hold the hint line)."""
    turns = record["turns"]
    if not turns or turns[-1]["action"] != "answer" or record.get("T") != turns[-1]["t"]:
        return False
    return not searched or any(turn.get("shown") is not None for turn in turns)


def first_usable(row):
    return next((out for out in (row or {}).get("outs", []) if out["usable"]), None)


def turn_of(record, t):
    return next(turn for turn in record["turns"] if turn["t"] == t)


def state_jobs(d3, records, verify):
    """The D3 states of 2.12: every R0E state and every R2 sample that ends with an answer, each at turn T."""
    golden = {entry["item"]: entry for entry in d3}
    classes = reach_core.classes_of(d3, records, verify)
    jobs = []
    for record in records:
        name = classes[(record["item"], record["rollout"])]
        if name == "R0E" or (name == "R2" and ends_with_answer(record)):
            jobs.append({"id": sample_id("d3", record["item"], record["rollout"]) + f"|{name}", "kind": "state",
                         "cls": name, "T": record["T"], **trajectory("d3", golden[record["item"]], record)})
    return jobs


def build_sft(ctx, d2, records, verify, cont, d3, r3, v3, alive):
    """P_BUILD: the examples of every arm (2.11) and the yield floors (2.12)."""
    work, sizes = ctx.work, ctx.sizes
    golden = {entry["item"]: entry for entry in d2}
    classes = reach_core.classes_of(d2, records, verify)
    by_record = {(record["item"], record["rollout"]): record for record in records}
    retain = []
    for key in classes:
        record = by_record[key]
        if record.get("em") == 1:  # every sample with EM 1 (2.11), whatever its class
            turn = reach_train.retain_turn(record)
            if turn is not None:
                retain.append(reach_train.example("RET", "d2", golden[key[0]], record, turn["t"], turn["text"],
                                                  turn["text_tokens"], turn["ctx_before"]))
    retain, counts = reach_train.choose(retain, reach_train.retain_key, sizes, cap=sizes.retain)
    arms, report = {}, {"RET": counts}
    if "HQR" in alive:
        gated, single = [], []
        for key, name in classes.items():
            if name != "R1":
                continue
            row, record = verify[key], by_record[key]
            star = row["star"]
            item = reach_train.example("HQR", "d2", golden[key[0]], record, row["t_star"],
                                       reach_text.relabel(star["e"], star["q"]), star["tokens"],
                                       turn_of(record, row["t_star"])["ctx_before"])
            single.append({**item, "arm": "HQR1G"})
            found = cont.get(sample_id("d2", *key) + "|hqr")
            if found and any(found["em"]):
                gated.append(item)
        arms["HQR"], report["HQR"] = reach_train.choose(gated, reach_train.sft_key("hqr"), sizes)
        pla, over = [], 0
        for item in arms["HQR"]:
            row = verify[(item["item"], item["rollout"])]
            found = reach_core.pla_of(row, item["item"], item["rollout"])
            length = item["prefix_len"] + found["tokens"]
            over += int(length > sizes.max_len)
            pla.append({**item, "arm": "PLA", "target": reach_text.relabel(found["e"], found["q"]), "length": length,
                        "pla_index": found["index"]})
        arms["PLA"], report["PLA"] = pla, {"kept": len(pla), "same_states_as": "HQR", "over_length": over}
        arms["HQR1G"], report["HQR1G"] = reach_train.choose(single, reach_train.sft_key("hqr1g"), sizes)
    n_s = sum(1 for job in state_jobs(d3, r3, v3) if job["cls"] == "R0E")
    if "EGR" in alive:
        gated, ungated = [], []
        for key, name in classes.items():
            record = by_record[key]
            if name == "R0E":
                good = first_usable(cont.get(sample_id("d2", *key) + "|r0"))
                if good:
                    gated.append(reach_train.example("EGR", "d2", golden[key[0]], record, record["T"], good["text"],
                                                     good["text_tokens"], turn_of(record, record["T"])["ctx_before"]))
            elif name in ("R1", "R2"):
                good = first_usable(cont.get(sample_id("d2", *key) + "|me"))
                if good:
                    ungated.append(reach_train.example("EGRU", "d2", golden[key[0]], record, record["T"],
                                                       good["text"], good["text_tokens"],
                                                       turn_of(record, record["T"])["ctx_before"]))
        arms["EGR"], report["EGR"] = reach_train.choose(gated, reach_train.sft_key("egr"), sizes)
        pool = [{**item, "arm": "EGRU"} for item in gated] + ungated
        arms["EGRU"], report["EGRU"] = reach_train.choose(pool, reach_train.sft_key("egru"), sizes,
                                                          cap=len(arms["EGR"]))
    yields = reach_core.yield_states(len(arms.get("HQR", [])), len(arms.get("EGR", [])), n_s, sizes, alive)
    trained = []
    for direction, names in (("HQR", ("HQR", "PLA", "HQR1G")), ("EGR", ("EGR", "EGRU"))):
        if yields.get(direction):
            trained += list(names)
    if trained:
        trained = ["RET"] + trained
    write_lines(work / "sft" / "retain.jsonl", retain)
    outputs = ["sft/retain.jsonl", "sft_counts.json"]
    for arm in trained[1:]:
        write_lines(work / "sft" / f"{arm}.jsonl", arms[arm])
        outputs.append(f"sft/{arm}.jsonl")
    write_json(work / "sft_counts.json", {"protocol": PROTOCOL, "alive": alive, "arms": report, "n_S": n_s,
                                          "yields": yields, "train_arms": trained})
    return outputs


def train_arms(ctx, env, trained):
    work = ctx.work
    if not trained:
        write_json(work / "train.json", {"protocol": PROTOCOL, "arms": {}, "note": "no direction reached its yield"})
        return ["train.json"]
    plans = [arm_plan(ctx, arm) for arm in trained]
    results = env.train(ctx, plans)
    summary = {}
    for arm in trained:
        result = results[arm]
        log = load_lines(work / "train" / arm / "train_log.jsonl") if (work / "train" / arm /
                                                                       "train_log.jsonl").is_file() else []
        summary[arm] = {**{key: result.get(key) for key in ("retain_examples", "target_examples", "first_loss",
                                                            "last_loss", "losses_finite", "changed_matrices",
                                                            "target_matrices", "L_b", "L_u", "L_m", "tolerance",
                                                            "merge_kept", "lora_sha256", "v5", "seconds")},
                        "losses": [round(row["loss"], 5) if row.get("loss") is not None and
                                   math.isfinite(row["loss"]) else None for row in log]}
    write_json(work / "train.json", {"protocol": PROTOCOL, "arms": summary})
    bad = [arm for arm in trained if not summary[arm]["v5"]]
    if bad:
        raise Infeasible("INVALID_PROBE", "V5", "training self-checks failed for " + ", ".join(bad))
    return ["train.json"] + [f"train/{arm}/result.json" for arm in trained]


def arm_plan(ctx, arm):
    work = ctx.work
    target = None if arm == "RET" else work / "sft" / f"{arm}.jsonl"
    family = "retain" if arm == "RET" else reach_core.FAMILY[arm]
    return train_plan(ctx, arm, family, work / "sft" / "retain.jsonl", target, work / "train" / arm,
                      work / "models" / arm)


def evaluate(ctx, env, trained, counts, d3, r3, v3):
    """P_EVAL: every model greedy on P and D3 (end to end) and, when EGR trained, greedy from the D3 states; a merged
    checkpoint is removed once its rows are complete (2.11)."""
    work, upstream = ctx.work, probe_upstream(ctx) / "diag"
    if not trained:  # no direction reached its yield floor: nothing is trained or evaluated (2.12)
        write_json(work / "eval" / "skipped.json", {"protocol": PROTOCOL, "models": []})
        return ["eval/skipped.json"]
    p = entries_of(upstream, "p")
    e2e = [{"id": f"{label}|{entry['item']}", "kind": "e2e", "item": entry["item"], "dataset": entry["dataset"],
            "question": entry["question"], "golden": entry["golden"]} for label, entries in (("p", p), ("d3", d3))
           for entry in entries]
    states = state_jobs(d3, r3, v3) if "EGR" in trained else []
    outputs = []
    for model in ["BASE"] + trained:
        jobs = e2e + (states if model in EVAL_STATE_MODELS else [])
        path = work / "eval" / f"{model}.jsonl"
        if not path.is_file():
            policy = None
            if model != "BASE":
                plan = arm_plan(ctx, model)
                if not (Path(plan["merged"]) / reach_train.MERGED_MARK).is_file():
                    env.merge(ctx, plan)
                policy = plan["merged"]
            try:
                rows = run_task(ctx, env, f"eval-{model.lower()}", "eval", jobs, policy=policy)
            except StageFailed as error:
                if error.code != "ROWS_MISMATCH":
                    raise
                raise Infeasible("INVALID_PROBE", "V6", f"{model}: {error}") from error  # 2.12, V6
            write_lines(path, rows)
        if model != "BASE":
            shutil.rmtree(work / "models" / model, ignore_errors=True)
        outputs.append(f"eval/{model}.jsonl")
    return outputs


def read_probe(ctx, counts, d3, r3, v3):
    work, sizes = ctx.work, ctx.sizes
    upstream = probe_upstream(ctx) / "diag"
    p = entries_of(upstream, "p")
    info = read_json(work / "probe_inputs.json")
    alive, stage1 = info["alive"], (info["stage1_states"]["HQR"], info["stage1_states"]["EGR"])
    trained = counts["train_arms"]
    rows = {model: load_lines(work / "eval" / f"{model}.jsonl") for model in ["BASE"] + trained} if trained else {}
    if any(not row.get("v3", True) for found in rows.values() for row in found):
        raise Infeasible("INVALID_PROBE", "V3", "a recorded state of D3 was not rebuilt exactly")
    e2e = {model: {row["item"]: row for row in found if row["kind"] == "e2e" and row["id"].startswith("p|")}
           for model, found in rows.items()}
    states = {model: [row for row in found if row["kind"] == "state"] for model, found in rows.items()}
    directions = [name for name in alive if counts["yields"].get(name)]
    repaired = {model: sum(1 for row in states[model] if row["cls"] == "R0E" and row["em"]) for model in states
                if model in EVAL_STATE_MODELS and "EGR" in trained}
    gates = reach_core.stage2_gates(p, e2e, counts["n_S"], repaired, sizes, directions) if directions else {}
    final = reach_core.stage2_states(gates, counts["yields"], stage1)
    verdict, row = reach_core.decision(stage1, final)
    summary = {"protocol": PROTOCOL, "run": ctx.run, "diag_run": ctx.args["diag_run"], "alive": alive,
               "yields": counts["yields"], "n_S": counts["n_S"], "gates": gates,
               "states": {"HQR": final[0], "EGR": final[1]}, "verdict": verdict, "decision_row": row,
               "V5": "train.json", "V6": {"pass": True, "models": sorted(rows),
                                          "rows": {model: len(found) for model, found in rows.items()}},
               "readings": probe_readings(ctx, p, d3, rows, e2e, states, trained)}
    d2 = entries_of(upstream, "d2")
    summary["readings"]["shares"] = {  # 2.14: the same shares on D2 and D3, to compare with D1
        "d2": reach_core.class_shares(d2, reach_core.classes_of(d2, loaded(ctx, "d2_records"),
                                                                by_sample(loaded(ctx, "d2_verify")))),
        "d3": reach_core.class_shares(d3, reach_core.classes_of(d3, r3, v3))}
    write_json(work / "stage2.json", summary)
    write_json(work / "eval.json", summary["readings"]["models"])
    write_json(ctx.directory / "verdict.json", {"protocol": PROTOCOL, "run": ctx.run, "kind": "probe",
                                                "verdict": verdict, "states": summary["states"],
                                                "decision_row": row, "utc": utc_now()})
    return ["stage2.json", "eval.json"], verdict


def probe_readings(ctx, p, d3, rows, e2e, states, trained):
    sizes = ctx.sizes
    eligible = {entry["item"] for entry in p + d3 if reach_core.classify_answers(entry["golden"])["eligible"]}
    dataset = {entry["item"]: entry["dataset"] for entry in p + d3}
    models = {}
    for model, found in rows.items():
        table = {}
        for row in found:
            if row["kind"] != "e2e":
                continue
            label = row["id"].split("|")[0]
            cell = table.setdefault(f"{label}/{dataset[row['item']]}", Counter())
            cell["questions"] += 1
            cell["em"] += row["em"]
            cell["answered"] += int(row["answered"])
            cell["searches"] += row["n_search"]
            cell["eligible"] += int(row["item"] in eligible)
            cell["hit"] += int(row["item"] in eligible and row["hit"])
            cell["answer_not_in_docs"] += int(row["answered"] and not row["ans_in_docs"])
        cells = {}
        for name, cell in sorted(table.items()):
            cells[name] = {"questions": cell["questions"], "em": cell["em"], "answered": cell["answered"],
                           "mean_searches": cell["searches"] / cell["questions"], "eligible": cell["eligible"],
                           "hit": cell["hit"], "answer_not_in_docs": cell["answer_not_in_docs"]}
        found_states = states.get(model, [])
        r2 = [row for row in found_states if row["cls"] == "R2"]
        models[model] = {"cells": cells, "states": {
            "R0E": [sum(1 for row in found_states if row["cls"] == "R0E" and row["em"]),
                    sum(1 for row in found_states if row["cls"] == "R0E")],
            "R2_answered_wrong": [sum(1 for row in r2 if row["answered"] and not row["em"]), len(r2)],
            "R2_searched_again": [sum(1 for row in r2 if row["first_action"] == "search"), len(r2)]}}
    out = {"models": models, "intervals_95": {}}
    items = [entry["item"] for entry in p if entry["item"] in eligible]
    for model, other in (("HQR", "RET"), ("HQR", "BASE"), ("HQR", "PLA")):
        if model in e2e and other in e2e:
            out["intervals_95"][f"hit {model}-{other}"] = reach_core.diff_interval(
                [(int(e2e[model][i]["hit"]), int(e2e[other][i]["hit"])) for i in items], f"hit-{model}-{other}",
                sizes.reps)
    for model, other in (("EGR", "RET"), ("EGR", "BASE")):
        if model in states and other in states:
            left = {row["id"]: row for row in states[model] if row["cls"] == "R0E"}
            right = {row["id"]: row for row in states[other] if row["cls"] == "R0E"}
            out["intervals_95"][f"repair {model}-{other}"] = reach_core.diff_interval(
                [(left[key]["em"], right[key]["em"]) for key in sorted(left)], f"repair-{model}-{other}", sizes.reps)
    return out


# ----------------------------------------------------------------------------- runs

STAGE_FUNCTIONS = {"diag": stage_diag, "desc": stage_diag, "probe": stage_probe}


def run_state(root, run_id):
    """(verdict written in verdict.json or None, directory) of a run."""
    directory = Path(root) / (run_id or "")
    if not run_id or not (directory / "verdict.json").is_file():
        return None, directory
    with suppress(OSError, ValueError):
        return read_json(directory / "verdict.json").get("verdict"), directory
    return None, directory


def written(root, prefix, verdicts):
    """The runs under root whose name starts with `prefix` and whose verdict.json holds one of `verdicts`."""
    out = []
    for directory in sorted(Path(root).glob(prefix + "*")):
        verdict, _ = run_state(root, directory.name)
        if verdict in verdicts:
            out.append((directory.name, verdict))
    return out


def precheck(kind, run_id, args, root, code_files):
    """Start conditions (2.11, 2.15, 2.16); Refused leaves nothing written."""
    if kind == "diag":
        done = written(root, "reach-diag-", DIAG_DONE) + written(root, "reach-probe-", reach_core.RESEARCH)
        if done:
            raise Refused(f"CONCLUDED: {done[0][0]} already wrote {done[0][1]}; reach_diag_v1 is not run again "
                          "(2.16)")
    if kind == "probe":
        verdict, diag_dir = run_state(root, args.get("diag_run"))
        if verdict != reach_core.STAGE1_PASS:
            raise Refused(f"NOT_PASSED: {args.get('diag_run')!r} read {verdict}; the probe needs "
                          f"{reach_core.STAGE1_PASS}")
        recorded = read_json(diag_dir / "inputs.json").get("code_files", {}).get(TEXT_FILE)
        if recorded != code_files.get(TEXT_FILE):
            raise Refused(f"TEXT_RULES_CHANGED: {TEXT_FILE} differs from the one {args['diag_run']} ran with "
                          "(2.11); the probe does not start")
        done = written(root, "reach-probe-", reach_core.RESEARCH)
        if done:
            raise Refused(f"CONCLUDED: {done[0][0]} already wrote {done[0][1]}; reach_diag_v1 is not run again "
                          "(2.16)")
    if kind == "desc" and desc_label(run_id) not in DESC_LABELS:
        raise Refused(f"unknown descriptive label {desc_label(run_id)!r} (one of {', '.join(DESC_LABELS)})")
    if kind == "desc" and args.get("label") not in (None, desc_label(run_id)):
        raise Refused(f"--label {args['label']!r} differs from the run name's label {desc_label(run_id)!r}")


def exit_for(kind, verdict):
    if verdict in reach_core.RESEARCH or verdict == reach_core.STAGE1_PASS or verdict == "DESCRIPTIVE":
        return EXIT_OK
    return EXIT_INVALID


def execute(run_id, args, env=None, sizes=None, resume=False, root=None):
    """One run; returns (final line, exit code). Nothing is written when the run is refused."""
    env = env or RealEnv()
    sizes = sizes or Sizes()
    root = Path(root) if root else jia_diag.run_root()
    if not RUN_ID.fullmatch(run_id or ""):
        raise Refused(f"run name {run_id!r} does not match reach-(diag|probe|desc-<label>)-<name>")
    kind = kind_of(run_id)
    args = {**args, "root": str(root)}
    directory = root / run_id
    fingerprint, code_files = code_fingerprint(files=CODE_FILES)
    if resume:
        if not (directory / "inputs.json").is_file():
            raise Refused(f"nothing to resume: {directory}/inputs.json is missing")
        if read_json(directory / "inputs.json").get("fingerprint") != fingerprint:
            raise Refused("CODE_CHANGED: the code fingerprint differs from the run's; start a new run name")
        verdict, _ = run_state(root, run_id)
        if verdict in reach_core.RESEARCH or verdict in DIAG_DONE or verdict == "DESCRIPTIVE":
            raise Refused(f"CONCLUDED: {run_id} already wrote {verdict}")
    else:
        if directory.exists():
            raise Refused(f"the run directory already exists: {directory} (use resume or a new name)")
        precheck(kind, run_id, args, root, code_files)
    reasons = env.gpu_refusals()
    if reasons:
        raise Refused("GPU_BUSY: " + "; ".join(reasons))
    if env.name == "factory" and disk_free(root) < MIN_FREE_BYTES:
        raise Refused(f"DISK_LOW: less than {MIN_FREE_BYTES >> 30} GiB free under {root}")
    directory.mkdir(parents=True, exist_ok=True)
    head = repo_head()
    started = time.time()
    ctx = Context(kind, run_id, directory, args, sizes, fingerprint, head, code_files)
    if not resume:
        write_json(directory / "inputs.json", {"protocol": PROTOCOL, "kind": kind, "run": run_id, "head": head,
                                               "fingerprint": fingerprint, "code_files": code_files,
                                               "created_utc": utc_now(), "environment": env.name, "args": args,
                                               "sizes": asdict(sizes)})
    ctx.stages = Stages(directory, fingerprint, head)
    ctx.work.mkdir(parents=True, exist_ok=True)
    verdict, reason, code, failure, current = None, None, None, None, None
    previous = signal.signal(signal.SIGTERM, jia_diag._terminate)
    try:
        for stage in STAGES[kind]:
            current = stage
            say_progress(ctx, stage, "running")
            say(f"{run_id} {stage} start")
            result = {}

            def call(stage=stage):
                outputs, note = STAGE_FUNCTIONS[kind](ctx, env, stage)
                result["note"] = note
                return [str(Path(ctx.kind) / path) for path in outputs], note

            ran = ctx.stages.run(stage, call)
            say(f"{run_id} {stage} {'done' if ran else 'already done'}")
            if stage.endswith("_READ"):
                verdict = result.get("note") if ran else read_json(directory / "verdict.json")["verdict"]
        code = exit_for(kind, verdict)
        reason = "all stages done"
        say_progress(ctx, None, "done", verdict=verdict)
    except Infeasible as error:
        verdict, reason, code = error.verdict, f"{error.code}: {error}", EXIT_INVALID
        write_json(directory / "verdict.json", {"protocol": PROTOCOL, "run": run_id, "kind": kind,
                                                "verdict": verdict, "reason": reason, "stage": current})
        say_progress(ctx, current, "done", verdict=verdict)
    except InputsFailed as error:
        verdict = "NA" if error.code == "NA" else INFEASIBLE[kind]
        reason, code = f"{error.code}: {error}", EXIT_INPUTS
        failure = (current, error.code, error)
        write_json(directory / "verdict.json", {"protocol": PROTOCOL, "run": run_id, "kind": kind,
                                                "verdict": verdict, "reason": reason, "stage": current})
    except (StageFailed, Exception, KeyboardInterrupt) as error:
        verdict, code = "INCOMPLETE", EXIT_STOPPED
        reason = f"{getattr(error, 'code', type(error).__name__)}: {error}"[:2000]
        failure = (current, getattr(error, "code", type(error).__name__.upper()), error)
    finally:
        signal.signal(signal.SIGTERM, previous)
        with suppress(Exception):
            env.stop_services()
    if failure is not None:
        stage, failure_code, error = failure
        write_failure(directory, stage or "START", failure_code, error)
        write_json(directory / "incomplete.json", {"verdict": verdict, "stage": stage, "reason": reason,
                                                   "exit_code": code})
        say_progress(ctx, stage, "failed", verdict=verdict)
    say(f"{run_id} finished: {verdict} (exit {code})")
    return finish(ctx, verdict, reason, code, started), code


def bundle_sections(ctx):
    work, names = ctx.work, [("inputs.json", ctx.directory / "inputs.json")]
    if ctx.kind in ("diag", "desc"):
        names += [("data_inputs.json", work / "data_inputs.json"), ("smoke.json", work / "smoke.json"),
                  ("v1.json", work / "v1.json"), ("validity.json", work / "validity.json"),
                  ("stage1.json", work / "stage1.json"), ("examples.jsonl", work / "examples.jsonl")]
    else:
        names += [("probe_inputs.json", work / "probe_inputs.json"), ("smoke.json", work / "smoke.json"),
                  ("sft_counts.json", work / "sft_counts.json"), ("train.json", work / "train.json"),
                  ("eval.json", work / "eval.json"), ("stage2.json", work / "stage2.json")]
    return names + [("verdict.json", ctx.directory / "verdict.json"), ("timings.json", ctx.directory / "timings.json"),
                    ("gpu_usage.json", ctx.directory / "gpu_usage.json"),
                    ("throughput.json", ctx.directory / "throughput.json"),
                    ("incomplete.json", ctx.directory / "incomplete.json"),
                    ("stall.json", ctx.directory / "stall.json")]


def finish(ctx, verdict, reason, code, started):
    """Write the bundle and return the final line; this path must not raise."""
    directory = ctx.directory
    try:
        write_json(directory / "timings.json", {"stages": ctx.stages.timings if ctx.stages else {},
                                                "seconds": round(time.time() - started, 1)})
        write_usage(directory)
        sections = []
        for name, path in bundle_sections(ctx):
            if not path.is_file():
                continue
            data = path.read_bytes()
            if name.endswith(".json"):
                data = ascii_json(json.loads(data.decode("utf-8")))
            elif not data.isascii():
                data = ascii_lines(json_lines(data.decode("utf-8")))
            sections.append((name, data))
        failures = sorted(directory.glob("FAILED_*.txt"))
        if failures:
            sections.append(("failures.txt", b"".join(path.read_bytes() for path in failures)))
        header = {"run": ctx.run, "protocol": PROTOCOL, "trial": ctx.kind, "repo_revision": ctx.head or "unknown",
                  "created_utc": utc_now(), "verdict": verdict}
        parts, total, ok = write_bundle(directory, header, sections)
    except Exception as error:
        parts, total, ok = [], None, False
        reason = f"{reason}; bundle failed: {type(error).__name__}: {error}"
    return {"run": ctx.run, "trial": ctx.kind, "verdict": verdict, "exit_code": code, "reason": reason,
            "code_fingerprint": ctx.fingerprint, "head": ctx.head, "parts": parts, "bundle_total_sha256": total,
            "bundle_ascii_within_limit": ok}


# ----------------------------------------------------------------------------- preflight (CPU only)

def preflight(namespace, env=None, sizes=None, root=None):
    """CPU only, no run directory: the checkpoint and retrieval inputs, the five data files, the rebuilt old sets,
    the four new sets, the software, the disk; the GPUs, the optional files and models are reported only."""
    env = env or RealEnv()
    sizes = sizes or Sizes()
    started = time.time()
    fingerprint, _ = code_fingerprint(files=CODE_FILES)
    args = build_args(namespace)
    result = {"protocol": PROTOCOL, "head": repo_head(), "code_fingerprint": fingerprint, "created_utc": utc_now(),
              "settings": args["settings"]}

    def part(name, function):
        try:
            result[name] = {"ok": True, **function()}
        except Exception as error:
            result[name] = {"ok": False, "error": f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]}

    def inputs():
        backend = env.backend(args)
        root_dir = Path(backend["policy"])
        size = sum(path.stat().st_size for path in root_dir.rglob("*") if path.is_file()) if root_dir.is_dir() else 0
        return {"policy": backend["policy"], "checkpoint_bytes": size, "checkpoint_dtype": stored_dtype(root_dir)}

    def sets():
        ctx = Context("diag", "preflight", Path("."), args, sizes, fingerprint, None, {})
        found = read_inputs(ctx, env)
        return {"files": found["files"], "old_sets": found["old_sets"],
                "sets": set_record(found["sets"], found["counts"])}

    part("inputs", inputs)
    part("sets", sets)
    part("software", env.software)
    reasons = env.gpu_refusals()
    result["gpus"] = {"idle": not reasons, "reasons": reasons, "note": "reported only; every run checks again"}
    root = Path(root) if root else jia_diag.run_root()
    free = disk_free(root)
    result["disk"] = {"root": str(root), "free_gib": round(free / 2**30, 1), "ok": free >= MIN_FREE_BYTES,
                      "needed_gib": MIN_FREE_BYTES >> 30}
    musique = Path(args.get("alt_train") or Path(args.get("data_root") or ".") / "musique" / "train.jsonl")
    result["optional"] = {"musique_train": musique.is_file(),
                          "desc_policies": {label: bool(path) and Path(path).is_dir()
                                            for label, path in (args.get("desc_policy") or {}).items()} or
                          "not given"}
    result["runs"] = {"diag": written(root, "reach-diag-", DIAG_DONE + ("INVALID", "INFEASIBLE")),
                      "probe": written(root, "reach-probe-", reach_core.RESEARCH)}
    result["seconds"] = round(time.time() - started, 1)
    result["ok"] = all(result[name]["ok"] for name in ("inputs", "sets", "software")) and result["disk"]["ok"]
    write_json(Path(namespace.out), result)
    return result, EXIT_OK if result["ok"] else EXIT_INPUTS


# ----------------------------------------------------------------------------- command line

def build_args(namespace):
    args = jia_diag.build_args(namespace)
    args["settings"] = {key: DEFAULT_SETTINGS[key] if getattr(namespace, key, None) is None else getattr(namespace, key)
                        for key in RESOURCE_KEYS}
    for key in ("diag_run", "label"):
        if hasattr(namespace, key):
            args[key] = getattr(namespace, key)
    for key in ("policy", "alt_train"):
        value = getattr(namespace, key, None)
        args[key] = str(Path(value).resolve()) if value else None
    chat = getattr(namespace, "chat_kwargs", None)
    args["chat_kwargs"] = json.loads(chat) if chat else None
    if args["chat_kwargs"] is not None and not isinstance(args["chat_kwargs"], dict):
        raise SystemExit("--chat-kwargs must be a JSON object")
    pairs = getattr(namespace, "desc_policy", None) or []
    args["desc_policy"] = dict(pair.split("=", 1) for pair in pairs if "=" in pair)
    return args


def add_paths(parser):
    jia_diag.add_paths(parser)
    parser.set_defaults(search_doc_block=DEFAULT_SETTINGS["search_doc_block"],
                        search_query_block=DEFAULT_SETTINGS["search_query_block"])
    for action in parser._actions:
        if action.dest == "gpu_memory":
            action.help = f"generation engine share of the card (default {DEFAULT_SETTINGS['gpu_memory']}, O1)"
        elif action.dest in ("search_doc_block", "search_query_block"):
            action.help = "retrieval next to the generation engine (O1)"
    gpu = parser.add_argument_group("retrieval without the generation engine (verify, replaycheck; O2)")
    gpu.add_argument("--search-only-doc-block", type=int, default=DEFAULT_SETTINGS["search_only_doc_block"])
    gpu.add_argument("--search-only-query-block", type=int, default=DEFAULT_SETTINGS["search_only_query_block"])
    extra = parser.add_argument_group("reach_diag_v1")
    extra.add_argument("--alt-train", type=Path, default=None,
                       help="MuSiQue training file (default <data-root>/musique/train.jsonl)")


def run_one(run_id, args, resume=False):
    try:
        return execute(run_id, args, resume=resume)
    except Refused as error:
        return {"run": run_id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED, "reason": str(error)}, EXIT_REFUSED


def resume_args(recorded, namespace, directory):
    """sel_diag.resume_args with this protocol's resource keys: only they can change on resume; every override is
    appended to resume_overrides.jsonl."""
    args = json.loads(json.dumps(recorded["args"]))
    overrides = {key: getattr(namespace, key) for key in RESOURCE_KEYS if getattr(namespace, key, None) is not None}
    if overrides:
        args["settings"] = {**args.get("settings", {}), **overrides}
        with open(Path(directory) / "resume_overrides.jsonl", "a", encoding="ascii") as stream:
            stream.write(json.dumps({"utc": utc_now(), "overrides": overrides}) + "\n")
    return args


def command_resume(namespace, execute_one=None):
    directory = jia_diag.run_root() / namespace.id
    try:
        recorded = read_json(directory / "inputs.json")
    except (OSError, ValueError):
        return {"run": namespace.id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                "reason": f"no inputs.json under {directory}"}, EXIT_REFUSED
    args = resume_args(recorded, namespace, directory)
    if execute_one:
        return execute_one(namespace.id, args, True)
    return run_one(namespace.id, args, resume=True)


def command_status(namespace, root=None):
    directory = Path(root or jia_diag.run_root()) / namespace.id
    result = {"run": namespace.id, "exists": directory.is_dir()}
    if directory.is_dir():
        result.update(stages_done=sorted(path.stem for path in (directory / "stages").glob("*.json")),
                      failed=sorted(path.name for path in directory.glob("FAILED_*.txt")),
                      progress=read_json(directory / "progress.json") if (directory / "progress.json").is_file()
                      else None,
                      verdict=run_state(directory.parent, namespace.id)[0],
                      workers=[read_json(path) for path in sorted((directory / "status").glob("*.json"))]
                      if (directory / "status").is_dir() else [],
                      stall=read_json(directory / "stall.json") if (directory / "stall.json").is_file() else None)
    return result, EXIT_OK


def chain(namespace, execute_one=None, root=None):
    """The diagnosis, then the probe when it reads REACH_STAGE1_PASS and its smoke test passed. A run that already
    exists is resumed (or, when it wrote its verdict, read again), so the same command continues after a crash."""
    root = Path(root or jia_diag.run_root())
    execute_one = execute_one or (lambda run_id, args, resume: run_one(run_id, args, resume=resume))
    diag_id = namespace.id or f"{namespace.id_prefix}-diag-run1"
    probe_id = namespace.probe_id or diag_id.replace("-diag-", "-probe-", 1)
    args = build_args(namespace)
    lines = []

    def step(run_id, run_args, finals):
        verdict, directory = run_state(root, run_id)
        if verdict in finals:
            line = {"run": run_id, "verdict": verdict, "exit_code": EXIT_OK, "reason": "already written; read again"}
            lines.append(line)
            return line, EXIT_OK
        line, code = execute_one(run_id, run_args, directory.exists())
        lines.append(line)
        return line, code

    line, code = step(diag_id, args, DIAG_DONE)
    if line.get("verdict") != reach_core.STAGE1_PASS:
        return {"chain": lines, "stopped_after": "diag"}, code
    smoke = read_json(root / diag_id / "diag" / "smoke.json") if (root / diag_id / "diag" / "smoke.json").is_file() \
        else {}
    if not smoke.get("ok"):
        return {"chain": lines, "stopped_after": "diag", "reason": "SMOKE_FAILED: the training side failed its smoke "
                "test in the diagnosis; fix it, then run probe --id " + probe_id + " --diag-run " + diag_id}, \
            EXIT_INPUTS
    line, code = step(probe_id, {**args, "diag_run": diag_id}, reach_core.RESEARCH)
    return {"chain": lines, "stopped_after": "probe"}, code


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.reach_diag")
    commands = parser.add_subparsers(dest="command", required=True)
    selftest = commands.add_parser("selftest")
    selftest.add_argument("--out", type=Path, required=True)
    pre = commands.add_parser("preflight")
    add_paths(pre)
    pre.add_argument("--out", type=Path, required=True)
    pre.add_argument("--desc-policy", action="append", default=None, help="<label>=<checkpoint>, may repeat")
    diag = commands.add_parser("diag")
    add_paths(diag)
    diag.add_argument("--id", required=True)
    probe = commands.add_parser("probe")
    add_paths(probe)
    probe.add_argument("--id", required=True)
    probe.add_argument("--diag-run", required=True)
    three = commands.add_parser("chain")
    add_paths(three)
    three.add_argument("--id", default=None, help="the diagnosis run name (default <prefix>-diag-run1)")
    three.add_argument("--probe-id", default=None, help="the probe run name (default: -diag- replaced by -probe-)")
    three.add_argument("--id-prefix", default="reach")
    describe = commands.add_parser("describe")
    add_paths(describe)
    describe.add_argument("--id", required=True)
    describe.add_argument("--label", required=True, choices=sorted(DESC_LABELS))
    describe.add_argument("--policy", type=Path, default=None, help="base3b and q4b: the checkpoint to describe")
    describe.add_argument("--chat-kwargs", default=None,
                          help='JSON for the chat template (default: q4b {"enable_thinking": false}, others {})')
    resume = commands.add_parser("resume")
    resume.add_argument("--id", required=True)
    resources = resume.add_argument_group("resource overrides (nothing else can change on resume)")
    resources.add_argument("--gpu-memory", type=float, default=None)
    resources.add_argument("--max-num-seqs", type=int, default=None)
    resources.add_argument("--max-batched-tokens", type=int, default=None)
    resources.add_argument("--search-doc-block", type=int, default=None)
    resources.add_argument("--search-query-block", type=int, default=None)
    resources.add_argument("--search-only-doc-block", type=int, default=None)
    resources.add_argument("--search-only-query-block", type=int, default=None)
    status = commands.add_parser("status")
    status.add_argument("--id", required=True)
    unpack = commands.add_parser("unpack")
    unpack.add_argument("--bundle", nargs="+", required=True)
    unpack.add_argument("--out", required=True)
    namespace = parser.parse_args(argv)
    if namespace.command == "selftest":
        from work3 import reach_selftest

        line, code = reach_selftest.run(namespace.out)
    elif namespace.command == "preflight":
        line, code = preflight(namespace)
    elif namespace.command in ("diag", "describe"):
        line, code = run_one(namespace.id, build_args(namespace))
    elif namespace.command == "probe":
        line, code = run_one(namespace.id, build_args(namespace))
    elif namespace.command == "chain":
        line, code = chain(namespace)
    elif namespace.command == "resume":
        line, code = command_resume(namespace)
    elif namespace.command == "status":
        line, code = command_status(namespace)
    else:
        line, code = jia_diag.command_unpack(namespace)
    print(json.dumps(line, ensure_ascii=True, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
