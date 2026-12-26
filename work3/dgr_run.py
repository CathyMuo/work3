"""Orchestrator of the DGR first batch on the factory machine (protocol research/protocols/dgr_p1_v1_2.md):

    python -m work3.dgr_run g0a --selftest   checks before any reading: the offline selftest, model fingerprints,
                                              trainer interface probe, retrieval server, panels (1.3), the prompt
                                              template of both parquet files and the chat template of INIT (1.2),
                                              the 256-question evaluation of INIT by the official greedy path
                                              (recorded means equal verl's per-source means, every engine decoded
                                              greedily), the F3 self-check of 5.2 (alpha 1 gives INIT, alpha 0 gives
                                              BASE0, tensor by tensor) and, last, the sampling module on the same
                                              questions (an evaluation by it and the census workers)
    python -m work3.dgr_run g0a              run A of section 8 in its order: G0-R (section 2: the choice of the
                                              evaluation tool, and R0), the learning-rate-0 dry run (4.6), G0-C
                                              (4.1 to 4.5 and the self-teacher premises of 7.2; work3.dgr_census)
                                              and F3 (section 5), then the three reference checkpoints of section 2
                                              (reported only); `--skip f3` ends after G0-C and leaves F3 and the
                                              references to a later call, `--skip refs` ends after F3
    python -m work3.dgr_run g0b              run B of section 8: G0-B (section 3); it needs G0-R and the dry run
    python -m work3.dgr_run selftest         offline checks on synthetic data (no GPU, verl or data)

Every GPU run is a subprocess of the Search-R1 interpreter (work3.dgr_train run) started from the Search-R1
directory, or a set of workers of the sampling module, one per GPU; finished runs and chunks are kept and reused, so
the same command resumes after an interruption. A technical stop ends the command with verdict STOP and the reason;
decision outcomes (a component that does not pass, a collapse) are results, not failures. The factory trainer skips
non-finite updates that would destroy the policy under the official code; every continued-training and dry run is
therefore audited for them, and a run that had one stops the command before its validation is read and is not
repeated. Resource readings are reported only. Screening summaries read TEST-S only; the full test set is summarised
only for the G0-R evaluations of the official checkpoints, and TEST-C is never summarised.

Evaluations decode greedily (section 2 of v1.2). The official validation as released does not: its agent loop drops
the greedy switch, and the workers sample. Its reading of INIT (P0, read under v1) is kept for the comparison with the
published rows and decides nothing. Two greedy evaluations write the same per-question records:
- the official greedy path: the official validation with its two dropped switches delivered to the GPU workers
  (work3.dgr_fast), a single process at batch 256; every such evaluation checks what its engines decoded with;
- the sampling module of G0-C at temperature 0 (work3.dgr_census_gpu, phase "evaluate"): it ends a turn at </search>
  where the official path generates to the length limit and cuts the text there, and is much faster.
G0-R chooses the standard one on INIT alone (eval_tool.json): the sampling module when it agrees with the official
greedy path on S-sub (4.2) and its two evaluations of INIT agree with each other, else the official greedy path. R0
is INIT by the standard tool, and every later evaluation uses that tool.

Engineering parameters only change how fast a run goes, and every one of them has a way back:
- evaluations by the official greedy path may run under an equivalent profile (section 2; work3.dgr_lanes): the work
  the official code repeats for nothing is left out and several checkpoints are evaluated side by side on the same
  GPUs, one complete single-process evaluation each. G0-R tries the candidates on the first batches of the test set
  and accepts one only when INIT's records on the whole test set equal those of the single process question by
  question; an evaluation under it that cannot be used is repeated by the single process;
- continued training runs at the level the dry run settled (work3.dgr_fast); a crash repeats the run one level lower.
A continued-training run saves its last checkpoint without validating; the checkpoint is then evaluated like any other
model directory. timeline.jsonl records the start and the end of every run and stage.
Standard library only at import time (pyarrow and torch are used by subprocesses); Python 3.9 compatible.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from work3 import dgr_census, dgr_census_gpu, dgr_lanes, dgr_panels, dgr_stats
from work3.asset_formats import redact
from work3.asset_inventory import code_fingerprint, gpu_facts, nearest, process_table, summarize_model, utc_now
from work3.dgr_train import FROZEN, compare_blobs
from work3.dgr_verl import is_under
from work3.mv_core import chunks_of, read_chunk, reset_claims, sha256_file, stop_processes
from work3.rspo_bundle import PART_MAX, build, join, parse, part_names, split

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = "research/protocols/dgr_p1_v1_2.md"
PROTOCOL_VERSION = "DGR-P1-v1.2"
PROTOCOL_SHA256 = "2caa2583fadca09b5b4482d05d33a44cbe4da9f47a4b3dc96e014e2a81342b9b"
CODE_FILES = ("scripts/dgr/run_g0a.sh", "scripts/dgr/run_g0b.sh", "work3/dgr_run.py", "work3/dgr_stats.py",
              "work3/dgr_panels.py", "work3/dgr_lanes.py", "work3/dgr_fast.py", "work3/dgr_verl.py",
              "work3/dgr_train.py", "work3/dgr_extrap.py",
              "work3/dgr_census.py", "work3/dgr_census_gpu.py", "work3/rspo_text.py", "work3/answer_prior_text.py",
              "work3/mv_core.py", "work3/mv_votes.py", "work3/sr1_reference.json", "work3/rspo_bundle.py",
              "work3/asset_inventory.py", "work3/asset_formats.py", "work3/wiki_rsi_progress.py", PROTOCOL)
OUT_NAME = "dgr-g0"
TIMELINE_FILE = "timeline.jsonl"
WORKSPACE = "/root/develop/workspace"
MODELS = {  # 1.1: directory under <workspace>/models and the digest16 of the asset inventory
    "INIT": ("SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo", "e39e052bb32c0685"),
    "BASE0": ("Qwen2.5-3B-Instruct", "a72cb172fedd4457"),
    "REF1": ("SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo", "a176c10ecfef4fec"),
    "REF2": ("SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo-v0.3", "b8b4e3d540b1f9bc"),
    "REF3": ("SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3", "9dd37a6564521274"),
}
DATA_DIR = "models/nq_hotpotqa_train"
RETRIEVER_FLAGS = {"--index_path": "e5_Flat.index", "--corpus_path": "wiki-18.jsonl", "--retriever_name": "e5",
                   "--retriever_model": "e5-base-v2"}
VAL_BATCH_OFFICIAL = 256
DRYRUN_STEPS = 16
TAU_STEPS = (6, 16)
PI_DEAD_PREMISE = 0.20
LR = {"normal": {"B0": 1e-6, "B1": 2e-6, "kl": 0.001}, "fallback": {"B0": 5e-7, "B1": 1e-6, "kl": 0.005}}
SEEDS_B0, SEEDS_B1, SEED_EXTRA = (1, 2, 3), (1, 2), 3
F3_ALPHAS = (1.15, 1.30, 1.50)
GPU_WAIT_SECONDS = 30
RESOURCE_SECONDS = 60
LOG_TAIL = 4000
LOG_TAIL_UNFINISHED = 20000
DISK_MIN_BYTES = 40 * 10 ** 9
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Ray forwards the lines of its workers as "(task pid=123) line" or "(task pid=123, ip=10.0.0.1) line".
STEP_LINE = re.compile(r"^(?:\([^()]*\bpid=\d+[^()]*\)\s*)?step:(\d+)\s+-\s+(.*)$")
GUARD_MARKERS = ("[dp_actor] non-finite", "[dead-policy-guard]")  # printed by the factory trainer's guards
SKIPPED_METRIC = "actor/skipped_micro_batch"
FINITE_METRICS = ("actor/grad_norm", "actor/pg_loss", "actor/kl_loss", "actor/entropy_loss")
KEEPALIVE_MODULE, KEEPALIVE_SCRIPT = "verl.trainer.main_ppo", "train_grpo_keep_latest.sh"
SHELLS = ("bash", "sh", "dash")
VALIDATION_TEXT = re.compile(r"validation metrics|val/test_score", re.IGNORECASE)
WITHHELD = "<validation metrics withheld>"
EXIT_PASS, EXIT_STOP, EXIT_USAGE = 0, 1, 2


class Stop(RuntimeError):
    """A technical stop (section 0.5): the reason is reported and the command ends."""


class RunFailed(Stop):
    """A run whose process ended with an error; engineering levels fall back on it."""


def dump(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, indent=1) + "\n"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(dump(value), encoding="ascii")
    os.replace(temporary, path)


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def say(**fields):
    print(json.dumps(dict(fields, time=utc_now()), ensure_ascii=True, sort_keys=True), flush=True)


def mark(out, **fields):
    """say(), and the same line in timeline.jsonl: when every run and stage started and ended."""
    say(**fields)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / TIMELINE_FILE, "a", encoding="ascii") as stream:
        stream.write(json.dumps(dict(fields, time=utc_now()), ensure_ascii=True, sort_keys=True) + "\n")


@contextlib.contextmanager
def staged(out, name):
    started = time.time()
    mark(out, event="stage_start", stage=name)
    try:
        yield
    finally:
        mark(out, event="stage_end", stage=name, seconds=round(time.time() - started, 1))


def protocol_digest(root=REPO):
    return hashlib.sha256((Path(root) / PROTOCOL).read_bytes()).hexdigest()


def withhold_validation(text):
    """The text without verl's printed validation metrics: they cover the whole test set, TEST-C included, which no
    summary may show. verl pretty-prints them over several lines, so everything up to the closing brace goes (at
    most 12 lines after the last one that names a metric)."""
    out, left = [], 0
    for line in text.splitlines():
        found = VALIDATION_TEXT.search(line)
        if found or left:
            closed = "}" in line or STEP_LINE.match(ANSI.sub("", line).strip())
            left = 0 if closed else 12 if found else left - 1
            if not out or out[-1] != WITHHELD:
                out.append(WITHHELD)
            continue
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def ascii_tail(path, limit=LOG_TAIL):
    """The last `limit` bytes of a log: validation metrics withheld, redacted, pure ASCII."""
    margin = 2000  # so that a metrics block cut by the window is still recognised
    try:
        with open(path, "rb") as stream:
            stream.seek(max(0, os.path.getsize(path) - limit - margin))
            text = stream.read().decode("utf-8", "replace")
    except OSError:
        return None
    text = redact(withhold_validation(text)).encode("utf-8")[-limit:].decode("utf-8", "replace")
    return text.encode("ascii", "backslashreplace").decode("ascii")[-3 * limit:]


def disk_free(path):
    usage = shutil.disk_usage(nearest(path))
    return {"path": str(path), "free_gb": round(usage.free / 1e9, 1), "total_gb": round(usage.total / 1e9, 1)}


def require_disk(config, purpose):
    """Checkpoints of about 14 GB are written next to the results; stop before a run that could fill the disk."""
    free = shutil.disk_usage(nearest(config.out)).free
    if free < DISK_MIN_BYTES:
        raise Stop(f"{purpose}: {free / 1e9:.1f} GB free at {config.out}, {DISK_MIN_BYTES / 1e9:.0f} GB needed")


# ----------------------------------------------------------------------------- configuration

TRAIN_LEVELS = ("resident", "light", "official")  # fastest first; work3.dgr_fast describes the first two
MAX_TOKENS = FROZEN["max_prompt_length"] + FROZEN["max_response_length"]  # the longest sequence an engine holds


def cache_needed(gpus):
    """Section 2 (v1.1): the cache blocks that hold an engine's share of an official batch at the longest sequence."""
    return dgr_lanes.blocks_needed(VAL_BATCH_OFFICIAL, gpus, MAX_TOKENS)


class Config:
    def __init__(self, args):
        from work3.wiki_rsi_progress import progress_root

        self.workspace = args.workspace
        self.sr1_root = os.path.abspath(args.sr1_root or os.path.join(self.workspace, "Search-R1-main"))
        self.python = args.python or sys.executable
        self.train_files = args.train_files or os.path.join(self.workspace, DATA_DIR, "train.parquet")
        self.test_files = args.test_files or os.path.join(self.workspace, DATA_DIR, "test.parquet")
        self.models = {key: os.path.join(self.workspace, "models", name) for key, (name, _) in MODELS.items()}
        self.retriever_url = args.retriever_url
        self.n_gpus = args.gpus
        self.val_batch_fast = args.val_batch_fast
        self.engineering = {"gpu_memory_utilization": args.gpu_memory_utilization,
                            "max_num_batched_tokens": args.max_num_batched_tokens,
                            "ppo_micro_batch_size": args.ppo_micro_batch_size}
        self.census = {"chunk": args.census_chunk, "score_tokens": args.census_score_tokens,
                       "stall_seconds": args.census_stall_minutes * 60.0,
                       "engine": {"gpu_memory_utilization": args.census_gpu_memory_utilization,
                                  "max_num_seqs": args.census_chunk,
                                  "max_num_batched_tokens": args.census_max_num_batched_tokens}}
        self.out = Path(args.out).resolve() if args.out else progress_root() / OUT_NAME
        self.profiles = dgr_lanes.candidates(args.eval_lanes, dgr_lanes.blocks_for(cache_needed(args.gpus)),
                                             args.gpu_memory_utilization)
        self.lane_ready_seconds = args.eval_ready_minutes * 60.0
        self.lane_stall_seconds = args.eval_stall_minutes * 60.0
        self.lane_failures = 0  # evaluation processes this command gave up; each one leaves a lane less
        self.train_level = args.train_level
        self.gpu_wait = not args.no_gpu_wait
        self.skip = tuple(getattr(args, "skip", None) or ())
        self.check_b0_fallback = getattr(args, "check_b0_fallback", False)
        self.resume_b0_fallback = getattr(args, "resume_b0_fallback", False)


def add_common(parser):
    parser.add_argument("--out", default=None, help="output directory (default $WIKI_RSI_ROOT/dgr-g0)")
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument("--sr1-root", default=None, help="Search-R1 directory (default <workspace>/Search-R1-main)")
    parser.add_argument("--python", default=None, help="Search-R1 interpreter (default: this one)")
    parser.add_argument("--train-files", default=None)
    parser.add_argument("--test-files", default=None)
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--val-batch-fast", type=int, default=1024,
                        help="not used since protocol v1.2 (the high-throughput batch of v1)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55, help="engineering")
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192, help="engineering")
    parser.add_argument("--ppo-micro-batch-size", type=int, default=64, help="engineering")
    parser.add_argument("--census-chunk", type=int, default=512,
                        help="engineering: trajectories per GPU at once in G0-C and in evaluations by the sampling "
                             "module; keep it the same for all evaluations of a batch")
    parser.add_argument("--census-gpu-memory-utilization", type=float, default=0.78, help="engineering")
    parser.add_argument("--census-max-num-batched-tokens", type=int, default=32768, help="engineering")
    parser.add_argument("--census-score-tokens", type=int, default=24576, help="engineering: fp32 batch, in tokens")
    parser.add_argument("--census-stall-minutes", type=float, default=CENSUS_STALL_SECONDS / 60.0,
                        help="engineering: stop a G0-C phase that finished no chunk for this long (0: never)")
    parser.add_argument("--eval-lanes", type=int, default=3,
                        help="engineering: under the official greedy path G0-R tries up to this many evaluation "
                             "processes side by side (0: single process only)")
    parser.add_argument("--eval-ready-minutes", type=float, default=15.0,
                        help="engineering: give an evaluation process up when its workers are not built by then "
                             "(about 80 s on the factory machine)")
    parser.add_argument("--eval-stall-minutes", type=float, default=30.0,
                        help="engineering: give an evaluation process up when it wrote nothing for this long")
    parser.add_argument("--train-level", choices=TRAIN_LEVELS, default=TRAIN_LEVELS[0],
                        help="engineering: the fastest level continued training may use; the dry run falls back to "
                             "the next one by itself (official: as the released trainer runs)")
    parser.add_argument("--no-gpu-wait", action="store_true", help="do not wait for the GPUs to be free")


# ----------------------------------------------------------------------------- environment (sections 0, 1.1, 1.2)

def retriever_processes(table=None):
    rows = []
    for row in table if table is not None else process_table():
        if "retrieval_server.py" not in " ".join(row["args"]):
            continue
        flags = {}
        for position, arg in enumerate(row["args"]):
            if arg == "--faiss_gpu":
                flags[arg] = True
            elif arg in RETRIEVER_FLAGS or arg == "--topk":
                flags[arg] = row["args"][position + 1] if position + 1 < len(row["args"]) else ""
        matches = all(os.path.basename(str(flags.get(flag, "")).rstrip("/")) == expected
                      for flag, expected in RETRIEVER_FLAGS.items() if flag != "--retriever_name")
        matches = matches and flags.get("--retriever_name") == RETRIEVER_FLAGS["--retriever_name"]
        rows.append({"pid": row["pid"], "cwd": row.get("cwd"), "flags": flags, "matches": matches})
    return rows


def post_json(url, payload, timeout=120):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def retriever_health(url, post=post_json):
    """The contract of 1.2 as generation.py reads it: three passages with contents for a query."""
    try:
        answer = post(url, {"queries": ["who wrote the novel war and peace"], "topk": 3, "return_scores": True})
        result = answer["result"][0]
        ok = len(result) == 3 and all(isinstance(item["document"]["contents"], str) for item in result)
        return {"ok": ok, "passages": len(result), "scored": all("score" in item for item in result),
                "first_title": result[0]["document"]["contents"].split("\n")[0][:80]}
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}


def child_env(config, cpu_only=False):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([config.sr1_root, str(REPO)] + (
        [env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "WANDB_MODE": "disabled", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
                "RAY_USAGE_STATS_ENABLED": "0", "TOKENIZERS_PARALLELISM": "true", "PYTHONDONTWRITEBYTECODE": "1"})
    env.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
    env.pop("INIT_GLOBAL_STEP", None)  # the factory trainer would start counting steps from it
    env["DGR_SR1_ROOT"] = config.sr1_root
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def check_environment(config, out, label):
    facts = {"label": label, "protocol": PROTOCOL, "protocol_version": PROTOCOL_VERSION,
             "protocol_sha256": protocol_digest(), "started_utc": utc_now(), "python": config.python,
             "sr1_root": config.sr1_root}
    facts["code_fingerprint"], _ = code_fingerprint(REPO, CODE_FILES)
    facts["disk"] = {"out": disk_free(config.out), "tmp": disk_free("/tmp")}
    if facts["protocol_sha256"] != PROTOCOL_SHA256:
        raise Stop(f"protocol file changed: {facts['protocol_sha256']} != {PROTOCOL_SHA256}")
    models = {}
    for key, (_, expected) in MODELS.items():
        path = config.models[key]
        if not os.path.isdir(path):
            models[key] = {"path": path, "exists": False, "ok": False}
            continue
        found = summarize_model(path)
        models[key] = {"path": path, "exists": True, "digest16": found["digest16"], "expected": expected,
                       "ok": found["digest16"] == expected, "dtype": found["dtype"], "params": found["params"]}
    facts["models"] = models
    write_json(out / "env" / f"env_{label}.json", facts)
    bad = [key for key, value in models.items() if not value["ok"]]
    if bad:
        raise Stop(f"model fingerprints do not match the protocol: {bad}")
    probe_path = out / "env" / f"probe_{label}.json"
    done = subprocess.run([config.python, "-B", "-m", "work3.dgr_train", "probe", "--out", str(probe_path)],
                          cwd=config.sr1_root, env=child_env(config, cpu_only=True), capture_output=True, text=True,
                          errors="replace")
    if not probe_path.is_file():
        raise Stop(f"interface probe did not run: {done.stderr[-1500:]}")
    probe = read_json(probe_path)
    facts["probe"] = {"verdict": probe["verdict"], "failed": [key for key, ok in probe["checks"].items() if not ok],
                      "verl_file": probe["verl_file"], "blobs_differ": probe["blobs"]["differ"],
                      "blobs_missing": probe["blobs"]["missing"], "blobs_unreviewed": probe["blobs"]["unreviewed"],
                      "python": probe["python"], "sr1_root": probe["sr1_root"],
                      "config_missing": probe.get("config_missing"),
                      "validation_decoding": probe.get("validation_decoding")}
    processes = retriever_processes()
    health = retriever_health(config.retriever_url)
    facts["retriever"] = {"url": config.retriever_url, "processes": processes, "health": health}
    facts["gpus"] = gpu_facts()
    write_json(out / "env" / f"env_{label}.json", facts)
    if facts["probe"]["failed"]:
        raise Stop(f"interface probe failed: {facts['probe']['failed']}")
    if os.path.realpath(probe["sr1_root"]) != os.path.realpath(config.sr1_root):
        raise Stop(f"verl is imported from {probe['sr1_root']}, not from {config.sr1_root}")
    if probe["verdict"] != "PASS":
        raise Stop(f"Search-R1 files without reviewed content: {tree_problem(probe['blobs'])}")
    if not any(row["matches"] for row in processes):
        raise Stop("no running retrieval server with the E5 Flat index, the wiki-18 corpus and e5-base-v2")
    if not health["ok"]:
        raise Stop(f"retrieval server at {config.retriever_url} does not answer the contract: {health}")
    return facts


def tree_problem(blobs):
    return f"changed {blobs['unreviewed'][:10]}, missing {blobs['missing'][:10]}"


def require_reviewed_tree(config):
    """The trainer's source is still the reviewed one (checked before every run: a batch takes days)."""
    blobs = compare_blobs(config.sr1_root)
    if not blobs["reviewed"]:
        raise Stop(f"Search-R1 files without reviewed content: {tree_problem(blobs)}")


def keepalive_processes(table):
    """Pids of the keep-alive training: a Python running the module verl.trainer.main_ppo, or a shell running its
    launcher script. This package's own runs use another module; viewing the script does not count."""
    found = []
    for row in table:
        args = row["args"]
        program = os.path.basename(args[0])
        trainer = program.startswith("python") and any(
            pair == ("-m", KEEPALIVE_MODULE) for pair in zip(args, args[1:]))
        launcher = program in SHELLS and any(os.path.basename(arg) == KEEPALIVE_SCRIPT for arg in args[1:])
        if trainer or launcher:
            found.append(row["pid"])
    return found


def busy_gpus(facts, table):
    """GPU processes that are not a retrieval server (unknown pids count as busy)."""
    servers = {row["pid"] for row in table if "retrieval_server.py" in " ".join(row["args"])}
    busy = []
    for gpu in facts.get("gpus", []):
        for app in gpu.get("processes", []):
            if app.get("pid") not in servers:
                busy.append({"gpu": gpu["index"], "pid": app.get("pid"), "name": app.get("name"),
                             "memory_mib": app.get("memory_mib")})
    return busy


def wait_for_gpus(config, label):
    """Wait until only retrieval servers use the GPUs (keep-alive paused). Reported only, never a verdict."""
    if not config.gpu_wait:
        return 0.0
    started = time.time()
    while True:
        facts = gpu_facts()
        busy = busy_gpus(facts, process_table()) if facts.get("ok") else []
        if not busy:
            return round(time.time() - started, 1)
        write_json(config.out / "gpu_wait.json", {"label": label, "busy": busy, "since_utc": utc_now(),
                                                  "waited_seconds": round(time.time() - started, 1),
                                                  "hint": "pause the keep-alive training; keep the retrieval server"})
        time.sleep(GPU_WAIT_SECONDS)


class ResourceSampler(threading.Thread):
    """Samples utilization, power and memory of every GPU while a run goes on (reported only), and looks for a
    keep-alive training that runs at the same time (it would make the dry run's step time meaningless)."""

    def __init__(self, seconds=RESOURCE_SECONDS, facts=gpu_facts, table=process_table):
        super().__init__(daemon=True)
        self.seconds, self.facts, self.table, self.samples = seconds, facts, table, {}
        self.keepalive = {"checks": 0, "hits": 0, "pids": [], "first_utc": None, "last_utc": None}
        self.halt = threading.Event()

    def look(self):
        try:
            pids = keepalive_processes(self.table())
        except Exception:  # a failed look must not end the sampling; "checks" shows how many succeeded
            return
        self.keepalive["checks"] += 1
        if pids:
            self.keepalive["hits"] += 1
            self.keepalive["pids"] = sorted(set(self.keepalive["pids"]) | set(pids))[:50]
            self.keepalive["first_utc"] = self.keepalive["first_utc"] or utc_now()
            self.keepalive["last_utc"] = utc_now()

    def run(self):
        self.look()
        while not self.halt.wait(self.seconds):
            self.look()
            found = self.facts()
            for gpu in found.get("gpus", []) if found.get("ok") else []:
                rows = self.samples.setdefault(str(gpu["index"]), [])
                rows.append((gpu.get("utilization_pct"), gpu.get("power_w"), gpu.get("memory_used_mib")))

    def stop(self):
        self.halt.set()
        self.join(timeout=5)
        out = {}
        for index, rows in sorted(self.samples.items()):
            entry = {"samples": len(rows)}
            for name, values in zip(("util_pct", "power_w", "mem_mib"), zip(*rows)):
                present = [value for value in values if value is not None]
                if present:
                    entry[name] = round(statistics.mean(present), 1)
            out[index] = entry
        return out


# ----------------------------------------------------------------------------- panels (1.3)

PANEL_SCRIPT = """import sys
from work3 import dgr_panels as p
test, train = p.build(sys.argv[1], sys.argv[2])
open(sys.argv[3] + '/test_panels.json', 'w').write(p.dump(test))
open(sys.argv[3] + '/train_panels.json', 'w').write(p.dump(train))
p.write_subset(sys.argv[2], test['smoke_rows'], sys.argv[3] + '/smoke.parquet')
rows = p.read_parquet_rows(sys.argv[3] + '/smoke.parquet')
open(sys.argv[3] + '/smoke.json', 'w').write(p.dump({'rows': len(rows), 'order_sha256': p.order_digest(rows),
                                                     'positions': test['smoke_rows']}))
"""


def build_panels(config, out):
    directory = out / "panels"
    names = ("test_panels.json", "train_panels.json", "smoke.json")
    if not all((directory / name).is_file() for name in names):
        directory.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([config.python, "-B", "-c", PANEL_SCRIPT, config.train_files, config.test_files,
                               str(directory)], cwd=str(REPO), env=child_env(config, cpu_only=True),
                              capture_output=True, text=True, errors="replace")
        if done.returncode != 0:
            raise Stop(f"panels: {done.stderr[-1500:]}")
    test, train, smoke = (read_json(directory / name) for name in names)
    write_json(directory / "summary.json", dgr_panels.summary(test, train))
    panels = {"ALL": dgr_panels.half_panel(test, "ALL"), "S": dgr_panels.half_panel(test, "S")}
    return test, panels, smoke


# ----------------------------------------------------------------------------- prompt template (1.2, v1.1)

TEMPLATE_SAMPLES = 64
TEMPLATE_SCRIPT = """import sys
from transformers import AutoTokenizer
from work3 import dgr_panels as p
from work3.rspo_text import TEMPLATE
train, test, init, base, out, count = sys.argv[1:7]
report, samples = {}, []
for name, path in (('test', test), ('train', train)):
    prompts = p.read_prompts(path)
    report[name] = p.template_report(prompts, TEMPLATE)
    samples += p.spread(prompts, int(count))
report['chat'] = p.chat_report(samples, {'INIT': AutoTokenizer.from_pretrained(init),
                                         'BASE0': AutoTokenizer.from_pretrained(base)})
open(out, 'w').write(p.dump(report))
"""


def stage_template(config, out):
    """Section 1.2 (v1.1): the prompts of both parquet files are the official template, and INIT's tokenizer renders
    and tokenizes them as BASE0's does (training used BASE0's). CPU only; a failure is a technical stop."""
    path = out / "template.json"
    if path.is_file():
        path.unlink()
    done = subprocess.run([config.python, "-B", "-c", TEMPLATE_SCRIPT, config.train_files, config.test_files,
                           config.models["INIT"], config.models["BASE0"], str(path), str(TEMPLATE_SAMPLES)],
                          cwd=str(REPO), env=child_env(config, cpu_only=True), capture_output=True, text=True,
                          errors="replace")
    if done.returncode != 0 or not path.is_file():
        raise Stop(f"template check did not run (1.2): {done.stderr[-1500:]}")
    report = read_json(path)
    failed = [name for name in ("test", "train", "chat") if not report[name]["ok"]]
    report["verdict"] = "FAIL" if failed else "PASS"
    write_json(path, report)
    if failed:
        raise Stop(f"template check failed (1.2) in {failed}: "
                   f"{json.dumps({name: report[name] for name in failed}, ensure_ascii=True)[:900]}")
    return report


# ----------------------------------------------------------------------------- one run

def run_settings(config, name, mode, model, val_files, val_batch, seed=1, steps=0, lr=0.0, kl=0.001,
                 skip_validation=False, greedy=False):
    settings = {"run": name, "mode": mode, "run_dir": str(config.out / "runs" / name), "model": model,
                "train_files": config.train_files, "val_files": val_files, "val_batch_size": int(val_batch),
                "seed": int(seed), "steps": int(steps), "lr": float(lr), "kl_coef": float(kl), "n_agent": 5,
                "n_gpus": config.n_gpus, "retriever_url": config.retriever_url, "method": "none",
                "skip_validation": bool(skip_validation), "val_keep_last": True,
                "engineering": dict(config.engineering)}
    if greedy:  # section 2 (v1.2): an evaluation by the official greedy path; the key is absent everywhere else
        settings["greedy"] = True
    return settings


def finished(settings):
    """The record of the finished run with exactly these settings, or None."""
    path = Path(settings["run_dir"]) / "run_done.json"
    done = read_json(path) if path.is_file() else {}
    return done if done.get("settings") == settings else None


def check_process(config, run_dir, required):
    """The trainer process imported verl from the chosen Search-R1 directory. Runs finished before this record
    existed have no such event (required=False)."""
    events = []
    if (run_dir / "events.jsonl").is_file():
        with open(run_dir / "events.jsonl", encoding="ascii") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
    found = [event["verl_file"] for event in events if event.get("event") == "process"]
    if (required and not found) or any(not is_under(path, config.sr1_root) for path in found):
        raise Stop(f"{run_dir.name}: the trainer process used verl from {found or 'an unrecorded place'}, "
                   f"expected under {config.sr1_root}")


def set_aside(run_dir):
    """Move the directory of an attempt that did not finish out of the way; it is kept for inspection."""
    stamp = time.strftime("%Y%m%d%H%M%S")
    target, count = run_dir.with_name(f"{run_dir.name}.failed-{stamp}"), 1
    while target.exists():
        count += 1
        target = run_dir.with_name(f"{run_dir.name}.failed-{stamp}-{count}")
    run_dir.rename(target)


def own_processes(settings_path, session=None, root="/proc"):
    """Pids that belong to one run: their environment names its settings file (the run's Ray services and workers
    inherit it), or they are in the session its process was started in. No other program matches either."""
    needle, found = os.fsencode(f"DGR_SETTINGS={settings_path}"), []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(os.path.join(root, name, "environ"), "rb") as stream:
                mine = needle in stream.read().split(b"\0")
            if mine or (session is not None and os.getsid(int(name)) == session):
                found.append(int(name))
        except OSError:  # it ended, or it is another user's
            continue
    return sorted(found)


def stop_leftovers(settings_path, session=None, grace=20.0, limit=60.0, poll=1.0, find=own_processes, kill=os.kill,
                   clock=time.time, sleep=time.sleep):
    """After a run's process ended: give its Ray services and GPU workers `grace` seconds to end by themselves, then
    kill what is left, so that the next run finds the GPU memory free. Returns the pids that had to be killed."""
    started, killed = clock(), set()
    while True:
        left, waited = find(settings_path, session), clock() - started
        if not left or waited > limit:
            return sorted(killed)
        if waited >= grace:
            for pid in left:
                with contextlib.suppress(OSError):
                    kill(pid, signal.SIGKILL)
                    killed.add(pid)
        sleep(poll)


def worker_records(run_dir):
    return [read_json(path) for path in sorted(Path(run_dir).glob("worker_*.json"))]


def reported(function, *args):
    """A record that is only reported: an error in it is written down and never ends a run or a command."""
    try:
        return function(*args)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:400]}


def run_timing(run_dir):
    """Where a run's time went (reported only): the medians of verl's timing_s/* over the steps, the agent loop
    (timing.json of work3.dgr_verl) and the GPU workers (worker_<rank>.json of work3.dgr_fast)."""
    run_dir, out = Path(run_dir), {}
    steps = read_step_log(run_dir) if (run_dir / "train.log").is_file() else {}
    names = sorted({name for metrics in steps.values() for name in metrics if name.startswith("timing_s/")})
    if names:
        out["steps"] = {name: round(statistics.median(metrics[name] for metrics in steps.values() if name in metrics),
                                    2) for name in names}
    if (run_dir / "timing.json").is_file():
        out["loop"] = read_json(run_dir / "timing.json")
    workers = worker_records(run_dir)
    if workers:
        out["workers"] = dgr_lanes.merge_workers(workers)
    return out


def launch(config, settings):
    """Run one verl job; a finished run with the same settings is reused. Returns the run directory. RunFailed when
    its process ended with an error."""
    run_dir = Path(settings["run_dir"])
    done_path = run_dir / "run_done.json"
    if finished(settings):
        check_process(config, run_dir, required=False)
        return run_dir
    require_reviewed_tree(config)
    trains = settings["mode"] in ("train", "dryrun")
    if trains:
        require_disk(config, settings["run"])
        if (run_dir / "train.log").is_file():  # an attempt that crashed or was killed
            refuse_nonfinite(run_dir, scan_run(run_dir, settings["steps"]))
    if run_dir.exists():
        set_aside(run_dir)
    run_dir.mkdir(parents=True)
    write_json(run_dir / "settings.json", settings)
    waited = wait_for_gpus(config, settings["run"])
    mark(config.out, event="run_start", run=settings["run"], mode=settings["mode"], gpu_wait_seconds=waited,
         level=(settings.get("fast") or {}).get("level", "official"))
    sampler = ResourceSampler()
    sampler.start()
    started = time.time()
    with open(run_dir / "train.log", "w", encoding="utf-8", errors="replace") as log:
        code = subprocess.run([config.python, "-B", "-m", "work3.dgr_train", "run", "--settings",
                               str(run_dir / "settings.json")], cwd=config.sr1_root, env=child_env(config),
                              stdout=log, stderr=subprocess.STDOUT).returncode
    seconds = round(time.time() - started, 1)
    resources = sampler.stop()
    stop_leftovers(run_dir / "settings.json")
    mark(config.out, event="run_end", run=settings["run"], returncode=code, seconds=seconds)
    if code != 0 or not (run_dir / "fit_done.json").is_file():
        if trains:
            refuse_nonfinite(run_dir, scan_run(run_dir, settings["steps"]))
        raise RunFailed(f"run {settings['run']} failed (exit {code}): {ascii_tail(run_dir / 'train.log', 2500)}")
    check_process(config, run_dir, required=True)
    if settings["mode"] == "dryrun" and sampler.keepalive["hits"]:  # not recorded as done: the next call reruns it
        write_json(run_dir / "keepalive.json", sampler.keepalive)
        raise Stop(f"the keep-alive training ran during {settings['run']} (pids {sampler.keepalive['pids'][:10]}): "
                   "its step time is not valid; stop the keep-alive and run the same command again")
    write_json(done_path, {"settings": settings, "seconds": seconds, "gpu_wait_seconds": waited,
                           "resources": resources, "keepalive": sampler.keepalive,
                           "timing": reported(run_timing, run_dir), "finished_utc": utc_now()})
    return run_dir


def read_records(path, expected_rows, expected_order):
    """EM vector of one validation call, checked against the row count and (data_source, index) order."""
    records = []
    with open(path, encoding="ascii") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    if len(records) != expected_rows:
        raise Stop(f"{path}: {len(records)} records, {expected_rows} rows expected")
    records.sort(key=lambda record: record["pos"])
    if [record["pos"] for record in records] != list(range(expected_rows)):
        raise Stop(f"{path}: record positions are not 0..{expected_rows - 1}")
    if dgr_panels.order_digest([(record["source"], None, record["index"]) for record in records]) != expected_order:
        raise Stop(f"{path}: the (data_source, index) order differs from the parquet rows")
    return [int(record["em"]) for record in records], records


def summarise_validation(run_dir, name, rows, order, panels, halves):
    """The run's single validation call: consistency with verl's metrics, EM bitmap, summaries on `halves`."""
    summaries = sorted((run_dir / "val").glob("val_*.summary.json"))
    if len(summaries) != 1:
        raise Stop(f"{name}: expected one validation call, found {len(summaries)}")
    check = read_json(summaries[0])
    if not check["consistent"]:
        raise Stop(f"{name}: recorded per-source means differ from verl's metrics: {check['mismatch'][:3]}")
    em, records = read_records(run_dir / "val" / summaries[0].name.replace(".summary.json", ".jsonl"), rows, order)
    out = {"run": name, "rows": rows, "em_bitmap": dgr_panels.pack_bits(em), "metric_check": True,
           "order_check": True, "searches_mean": statistics.mean(record["searches"] for record in records),
           "no_answer": sum(1 for record in records if record["answer"] is None),
           "response_tokens_mean": statistics.mean(record["response_tokens"] for record in records)}
    for half in halves:
        out[half] = dgr_stats.summary(em, panels[half])
    write_json(run_dir / "run.json", out)
    return dict(out, em=em)


# ----------------------------------------------------------------------------- equivalent evaluation (section 2, v1.1)

PROFILE_FILE = "eval_profile.json"
POOL_POLL_SECONDS = 5.0
FILLER_WINDOW_SECONDS = 600.0  # an evaluation taken from a later stage starts only next to one that just started
PROFILE_CHECKS = 2             # candidates that may be evaluated on the whole test set
PREFIX_ROWS = dgr_lanes.PREFIX_BLOCKS * dgr_lanes.BLOCK
FILLER_REFERENCES = ("REF1", "REF2")  # evaluated beside INIT while a profile is checked (3B; reported only)


def read_lines(path):
    if not Path(path).is_file():
        return []
    with open(path, encoding="utf-8", errors="replace") as stream:
        return stream.readlines()


def search_lock(url):
    return os.path.join(tempfile.gettempdir(), "dgr-search-" + dgr_census.digest(url)[:12] + ".lock")


def lane_target(config, name, model, profile, val_files=None):
    """What identifies an evaluation under a profile: the settings of the official greedy path and the profile."""
    return dict(run_settings(config, name, "eval", model, val_files or config.test_files, VAL_BATCH_OFFICIAL,
                             greedy=True), profile=profile)


class Lane:
    """One evaluation process of a pool: the single-process evaluation of the official greedy path with the profile's
    "fast" entry."""

    def __init__(self, config, name, model, profile, val_files=None, gate=None):
        self.config, self.name, self.profile = config, name, profile
        self.target = lane_target(config, name, model, profile, val_files)
        self.run_dir = Path(self.target["run_dir"])
        self.settings = {key: value for key, value in self.target.items() if key != "profile"}
        self.settings["engineering"] = dict(self.settings["engineering"], gpu_memory_utilization=profile["memory"])
        self.settings["fast"] = {"level": profile["level"], "blocks": profile["blocks"],
                                 "search_lock": search_lock(config.retriever_url)}
        if gate is not None:
            self.settings["start_gate"] = str(gate)
        self.process, self.ready, self.seen, self.sampler = None, False, None, None
        self.started = self.progress = 0.0

    def start(self):
        if self.run_dir.exists():
            set_aside(self.run_dir)
        self.run_dir.mkdir(parents=True)
        write_json(self.run_dir / "settings.json", self.settings)
        mark(self.config.out, event="run_start", run=self.name, mode="eval", level=self.profile["level"],
             lanes=self.profile["lanes"])
        self.started = self.progress = time.time()
        self.sampler = ResourceSampler()
        self.sampler.start()
        with open(self.run_dir / "train.log", "wb") as log:
            self.process = subprocess.Popen(
                [self.config.python, "-B", "-m", "work3.dgr_train", "run", "--settings",
                 str(self.run_dir / "settings.json")], cwd=self.config.sr1_root,
                env=dict(child_env(self.config), PYTHONUNBUFFERED="1"), stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)

    def activity(self):
        """The files the process and its workers write, as they are now: it changes with every generation call."""
        try:
            with os.scandir(self.run_dir) as entries:
                return sorted((entry.name, entry.stat().st_size, entry.stat().st_mtime_ns) for entry in entries
                              if entry.is_file())
        except FileNotFoundError:  # a file was replaced between the two looks
            return time.time()

    def check(self):
        """True once the process ended well, False while it works; dgr_lanes.Failure when it cannot be used."""
        code, now = self.process.poll(), time.time()
        self.ready = self.ready or dgr_lanes.has_event(read_lines(self.run_dir / "events.jsonl"))
        if code == 0:
            return True
        if code is not None:
            raise dgr_lanes.Failure(f"exit code {code}: {ascii_tail(self.run_dir / 'train.log', 1500)}")
        state = self.activity()
        if state != self.seen:
            self.seen, self.progress = state, now
        if not self.ready and now - self.started > self.config.lane_ready_seconds:
            raise dgr_lanes.Failure(f"not ready after {now - self.started:.0f} s")
        if now - self.progress > self.config.lane_stall_seconds:
            raise dgr_lanes.Failure(f"nothing written for {now - self.progress:.0f} s")
        return False

    def end(self, returncode):
        """Stop what is left of the process and its Ray services; returns (seconds, resources)."""
        stop_processes([self.process] if self.process is not None else [])
        stop_leftovers(self.run_dir / "settings.json", self.process.pid if self.process is not None else None,
                       grace=20.0 if returncode == 0 else 0.0)
        seconds = round(time.time() - self.started, 1)
        mark(self.config.out, event="run_end", run=self.name, returncode=returncode, seconds=seconds)
        return seconds, self.sampler.stop() if self.sampler is not None else {}

    def fail(self, reason):
        seconds, _ = self.end("lane failed")
        write_json(self.run_dir / "profile_failed.json", {"profile": self.profile, "reason": str(reason)[:1500],
                                                          "seconds": seconds, "ready": self.ready})

    def finish(self, rows, order):
        """Section 2 for a process that ended well: reviewed trainer, the engine's cache held its share of a batch,
        nothing was preempted, every worker reported and its engine decoded greedily, one validation call that agrees
        with verl's metrics, and its records are the expected rows in order. Then the run is recorded as done."""
        log = read_lines(self.run_dir / "train.log")
        try:
            check_process(self.config, self.run_dir, required=True)
            if not (self.run_dir / "fit_done.json").is_file():
                raise dgr_lanes.Failure("no fit_done.json")
            if any(dgr_lanes.PREEMPTED in line for line in log):
                raise dgr_lanes.Failure("the engine preempted a sequence (not enough cache)")
            problem = dgr_lanes.greedy_problem(worker_records(self.run_dir), self.config.n_gpus)
            if problem:  # a worker that did not report is one too
                raise dgr_lanes.Failure(f"not a greedy evaluation: {problem}")
            blocks = dgr_lanes.parse_blocks(log) or self.profile["blocks"]
            if self.profile["blocks"] and not dgr_lanes.blocks_enough(blocks, cache_needed(self.config.n_gpus)):
                raise dgr_lanes.Failure(f"the engine reported a cache of {blocks} blocks")
            summaries = sorted((self.run_dir / "val").glob("val_*.summary.json"))
            if len(summaries) != 1 or not read_json(summaries[0])["consistent"]:
                raise dgr_lanes.Failure(f"{len(summaries)} validation calls, or one that differs from verl's metrics")
            read_records(self.run_dir / "val" / summaries[0].name.replace(".summary.json", ".jsonl"), rows, order)
        except Stop as error:  # the official single process that follows decides whether it is a technical stop
            raise dgr_lanes.Failure(str(error)) from None
        seconds, resources = self.end(0)
        write_json(self.run_dir / "run_done.json", {
            "settings": self.target, "seconds": seconds, "resources": resources, "cache_blocks": blocks,
            "keepalive": self.sampler.keepalive if self.sampler is not None else None,
            "validation_seconds": event_value(self.run_dir, "validation", "seconds"),
            "timing": reported(run_timing, self.run_dir), "finished_utc": utc_now()})


def event_value(run_dir, name, key):
    """One field of the first event of that name in the run's events.jsonl, or None."""
    for line in read_lines(Path(run_dir) / "events.jsonl"):
        if line.endswith("\n"):
            event = json.loads(line)
            if event.get("event") == name:
                return event.get(key)
    return None


def run_pool(config, profile, required, fillers, rows, order, val_files=None, gate=None):
    """Evaluate the `required` [(run name, model directory)] side by side, profile["lanes"] at a time; the next
    process starts once the one before has built its workers. `fillers` (evaluations a later stage needs anyway) take
    a free lane only beside a required one that just started. A process that cannot be used is given up and leaves one
    lane less for the rest of this command. With `gate` the processes wait for each other before they evaluate, and
    one failure ends them all. Returns {run name: reason} of the evaluations that have no usable result."""
    require_reviewed_tree(config)
    wait_for_gpus(config, required[0][0])
    waiting, spare, needed = list(required), list(fillers), {name for name, _ in required}
    active, failures, opened = [], {}, gate is None
    try:
        while waiting or active:
            room = profile["lanes"] - config.lane_failures - len(active)
            if room > 0 and all(lane.ready for lane in active):
                recent = any(lane.name in needed and time.time() - lane.started < FILLER_WINDOW_SECONDS
                             for lane in active)
                queue = waiting if waiting else spare if recent and gate is None else []
                if queue:
                    name, model = queue.pop(0)
                    lane = Lane(config, name, model, profile, val_files, gate)
                    active.append(lane)
                    lane.start()
            elif not active:  # every lane was given up
                failures.update({name: "no lane left after earlier failures" for name, _ in waiting})
                break
            if not opened and not waiting and all(lane.ready for lane in active):
                Path(gate).write_text("go\n", encoding="ascii")
                opened = True
            for lane in list(active):
                try:
                    if not lane.check():
                        continue
                    lane.finish(rows, order)
                    active.remove(lane)
                except dgr_lanes.Failure as error:
                    active.remove(lane)
                    lane.fail(error)
                    failures[lane.name] = str(error)
                    if gate is not None:
                        failures.update({name: "a process of the same probe failed" for name, _ in waiting})
                        return failures
                    config.lane_failures += 1
                    say(event="lane_failed", run=lane.name, reason=str(error)[:300],
                        lanes_given_up=config.lane_failures)
            if active:
                time.sleep(POOL_POLL_SECONDS)
    finally:
        for lane in active:
            lane.fail("the pool ended")
    return failures


# ----------------------------------------------------------------------------- choosing and using the profile

PREFIX_SCRIPT = """import sys
from work3 import dgr_panels as p
source, count, target, manifest = sys.argv[1:5]
p.write_subset(source, range(int(count)), target)
rows = p.read_parquet_rows(target)
open(manifest, 'w').write(p.dump({'file': target, 'rows': len(rows), 'order_sha256': p.order_digest(rows)}))
"""


def profile_state(out):
    path = Path(out) / PROFILE_FILE
    return read_json(path) if path.is_file() else {}


def usable_profile(config):
    """The accepted profile, while this command still lists it among its candidates (--eval-lanes 0 lists none, so
    that it can be left without touching what G0-R recorded) and has a lane left."""
    state = profile_state(config.out)
    profile = state.get("accepted") if state.get("decided") else None
    return profile if profile in config.profiles and profile["lanes"] > config.lane_failures else None


def note_fallback(out, name, reason):
    """An evaluation that left the accepted profile: the reason is kept where the return bundle carries it (the
    attempt's own directory is set aside by the run that follows)."""
    state = profile_state(out)
    state.setdefault("fallbacks", []).append({"run": name, "reason": str(reason)[:600], "utc": utc_now()})
    write_json(Path(out) / PROFILE_FILE, state)


def finished_evaluation(config, official):
    """The record of a finished evaluation with these official settings, or None. One that ran under a profile counts
    only when INIT passed the full check under that profile."""
    path = Path(official["run_dir"]) / "run_done.json"
    done = read_json(path) if path.is_file() else {}
    settings = dict(done.get("settings") or {})
    profile = settings.pop("profile", None)
    known = profile is None or profile in profile_state(config.out).get("verified", [])
    return done if known and settings == official else None


def unfinished(config, specs, val_batch=VAL_BATCH_OFFICIAL):
    return [(name, model) for name, model in specs if not finished_evaluation(
        config, run_settings(config, name, "eval", model, config.test_files, val_batch, greedy=True))]


def require_greedy(config, run_dir):
    """Section 2 (v1.2): the GPU workers of an evaluation by the official greedy path recorded what their engines
    decoded with; anything but temperature 0 and top_p 1 on every call is a technical stop."""
    problem = dgr_lanes.greedy_problem(worker_records(run_dir), config.n_gpus)
    if problem:
        raise Stop(f"{Path(run_dir).name}: the evaluation did not decode greedily ({problem})")


def evaluations(config, specs, val_batch, test, panels, halves=("S",), fillers=(), equivalent=True, tool=None):
    """Greedy evaluations of model directories on the whole test set by the standard tool of section 2 (v1.2),
    {name: summary}; specs: [(run name, model directory)]; `tool` names the tool while G0-R is still choosing. The
    sampling module evaluates them one after another. The official greedy path runs them side by side under the
    accepted equivalent profile when there is one (equivalent=False: never, for models it was not checked for), free
    lanes take `fillers`, evaluations of a later stage that are not read here, and whatever has no usable result then
    runs as the single process. Every evaluation by that path must show that its engines decoded greedily."""
    tool = tool or chosen_tool(config)
    if tool == "sampler":
        return {name: sampler_evaluation(config, name, model, test, panels, halves) for name, model in specs}
    missing = unfinished(config, specs, val_batch)
    profile = usable_profile(config) if equivalent and val_batch == VAL_BATCH_OFFICIAL else None
    if missing and profile:
        try:
            failures = run_pool(config, profile, missing, unfinished(config, fillers), test["rows"],
                                test["order_sha256"])
        except Stop:
            raise
        except Exception as error:  # the faster way must never be the reason a command ends
            failures = {"pool": f"{type(error).__name__}: {error} | {traceback.format_exc()[-500:]}"}
        for name, reason in failures.items():
            mark(config.out, event="profile_fallback", run=name, reason=str(reason)[:300])
            note_fallback(config.out, name, reason)
    out = {}
    for name, model in specs:
        official = run_settings(config, name, "eval", model, config.test_files, val_batch, greedy=True)
        if finished_evaluation(config, official):
            check_process(config, Path(official["run_dir"]), required=False)
        else:
            launch(config, official)
        require_greedy(config, Path(official["run_dir"]))
        out[name] = summarise_validation(Path(official["run_dir"]), name, test["rows"], test["order_sha256"], panels,
                                         halves)
    return out


def evaluation(config, name, model, val_batch, test, panels, halves=("S",), equivalent=True, tool=None):
    return evaluations(config, [(name, model)], val_batch, test, panels, halves, equivalent=equivalent,
                       tool=tool)[name]


# ----------------------------------------------------------------------------- evaluation by the sampling module

SAMPLER_PHASE = "sampler"


def testset_items(config, out, test):
    """Every question of the test set as the sampling module reads it (panels/test_items.jsonl), written once and
    checked against the rows of the panels. Returns the path."""
    path, manifest = out / "panels" / "test_items.jsonl", out / "panels" / "test_items.json"
    known = read_json(manifest) if manifest.is_file() else {}
    if not path.is_file() or (known.get("rows"), known.get("order_sha256")) != (test["rows"], test["order_sha256"]) \
            or known.get("sha256") != sha256_file(path):
        census_command(config, ["testset", "--test", config.test_files, "--out", path], "test questions")
        items = read_chunk(path) or []
        order = dgr_panels.order_digest([(item["source"], None, item["index"]) for item in items])
        if [item["row"] for item in items] != list(range(test["rows"])) or order != test["order_sha256"]:
            raise Stop("the questions written for the sampling module are not the rows of the test set")
        write_json(manifest, {"rows": len(items), "sha256": sha256_file(path), "order_sha256": order})
    return path


def sampler_options(config):
    """How the sampling module evaluates: the trajectories a GPU takes at once and its engine's limits. They decide
    which sequences are computed together, so the ones the tool was chosen with are kept for every later evaluation,
    whatever the command line says then; until the choice the command line's are used."""
    kept = tool_state(config.out).get("sampler_options")
    return kept or {"chunk": int(config.census["chunk"]), "engine": dict(config.census["engine"])}


def sampler_settings(config, name, model, items_path, count):
    """What identifies an evaluation by the sampling module."""
    options = sampler_options(config)
    return {"run": name, "tool": "sampler", "run_dir": str(config.out / "runs" / name), "model": model,
            "items": str(items_path), "items_sha256": sha256_file(items_path), "questions": int(count),
            "chunk": options["chunk"], "engine": options["engine"], "retriever_url": config.retriever_url,
            "contract": dgr_census.CONTRACT_VERSION}


def sampler_run(config, name, model, items_path, count):
    """One greedy evaluation by the sampling module (section 2, v1.2): one engine per GPU plays the first `count`
    questions of the items file in chunks, a finished chunk is kept, and the records are written in question order
    where the official path writes them (val/val_1.jsonl). A finished evaluation with the same settings is reused.
    Returns the run directory."""
    settings = sampler_settings(config, name, model, items_path, count)
    run_dir = Path(settings["run_dir"])
    if finished(settings):
        return run_dir
    kept = run_dir / "settings.json"
    if run_dir.exists() and not (kept.is_file() and read_json(kept) == settings):
        set_aside(run_dir)  # an attempt by the other tool, or with other settings
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(kept, settings)
    chunks = [{"name": f"chunk-{number:04d}", "jobs": [[position, dgr_census.GREEDY] for position in part]}
              for number, part in enumerate(chunks_of(list(range(count)), settings["chunk"]))]
    plan = dict(census_base(config, items_path), model=model, engine=settings["engine"], phase="evaluate",
                label=SAMPLER_PHASE, chunks=chunks)
    mark(config.out, event="run_start", run=name, mode="eval", level="sampler")
    started = time.time()
    try:
        files, facts = census_phase(config, config.out, plan, root=run_dir)
    except Stop:
        mark(config.out, event="run_end", run=name, returncode="stop", seconds=round(time.time() - started, 1))
        raise
    mark(config.out, event="run_end", run=name, returncode=0, seconds=round(time.time() - started, 1))
    records = sorted((row for source in files for row in read_chunk(source)), key=lambda row: row["pos"])
    if [row["pos"] for row in records] != list(range(count)):
        raise Stop(f"{name}: the sampling module returned {len(records)} records for {count} questions")
    totals = {}
    for row in records:
        total = totals.setdefault(row["source"], [0, 0])
        total[0] += row["em"]
        total[1] += 1
    (run_dir / "val").mkdir(exist_ok=True)
    temporary = run_dir / "val" / "val_1.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in records),
                         encoding="ascii")
    os.replace(temporary, run_dir / "val" / "val_1.jsonl")
    write_json(run_dir / "val" / "val_1.summary.json", {
        "consistent": True, "mismatch": [], "tool": "sampler", "rows": count,
        "means": {source: total[0] / total[1] for source, total in totals.items()}})
    write_json(run_dir / "run_done.json", {"settings": settings, "seconds": facts.get("seconds"), "phase": facts,
                                           "finished_utc": utc_now()})
    return run_dir


def sampler_evaluation(config, name, model, test, panels, halves):
    """A model directory on the whole test set by the sampling module; the summary of its records."""
    require_selftest(config.out, census=True)
    run_dir = sampler_run(config, name, model, testset_items(config, config.out, test), test["rows"])
    return summarise_validation(run_dir, name, test["rows"], test["order_sha256"], panels, halves)


def prefix_file(config, out, reference):
    """The first whole batches of the test set as a parquet file of their own, checked against the official records."""
    directory, count = out / "prefix", min(PREFIX_ROWS, len(reference))
    manifest = directory / f"prefix-{count}.json"
    if not manifest.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([config.python, "-B", "-c", PREFIX_SCRIPT, config.test_files, str(count),
                               str(directory / f"prefix-{count}.parquet"), str(manifest)], cwd=str(REPO),
                              env=child_env(config, cpu_only=True), capture_output=True, text=True, errors="replace")
        if done.returncode != 0 or not manifest.is_file():
            raise dgr_lanes.Failure(f"prefix file: {done.stderr[-600:]}")
    prefix = read_json(manifest)
    expected = dgr_panels.order_digest([(record["source"], None, record["index"]) for record in reference[:count]])
    if (prefix["rows"], prefix["order_sha256"]) != (count, expected):
        raise dgr_lanes.Failure("the prefix file does not hold the first rows of the test set")
    return prefix


def profile_name(profile):
    return f"{profile['level']}{profile['lanes']}"


def run_probe(config, out, profile, reference, prefix):
    """One candidate on the first whole batches of the test set: every lane evaluates INIT on them, all starting at
    the same moment, and each must give the official records. The rate is questions per second over all lanes."""
    label = "probe-" + profile_name(profile)
    names = [f"{label}-{number}" for number in range(1, profile["lanes"] + 1)]
    gate = out / "prefix" / (label + ".gate")
    if gate.exists():
        gate.unlink()
    entry = {"profile": profile, "runs": names, "identical": False}
    failures = run_pool(config, profile, [(name, config.models["INIT"]) for name in names], (), prefix["rows"],
                        prefix["order_sha256"], val_files=prefix["file"], gate=gate)
    if failures:
        return dict(entry, failed={name: reason[:600] for name, reason in failures.items()})
    entry["checks"], seconds = [], []
    for name in names:
        run_dir = out / "runs" / name
        _, records = read_records(run_dir / "val" / "val_1.jsonl", prefix["rows"], prefix["order_sha256"])
        entry["checks"].append(dgr_lanes.records_equal(reference[:prefix["rows"]], records))
        seconds.append(read_json(run_dir / "run_done.json")["validation_seconds"])
    entry["identical"] = all(check["identical"] for check in entry["checks"])
    entry.update(seconds=max(seconds), rate=round(len(names) * prefix["rows"] / max(seconds), 4))
    return entry


def check_profile(config, out, profile, reference, test):
    """The enabling condition of section 2: INIT on the whole test set under the profile, while the free lanes
    evaluate reference checkpoints. Their records count only if INIT's are all identical to those of the single
    process (`reference`)."""
    name = "eval-init-" + profile_name(profile)
    entry = {"profile": profile, "run": name, "check": {"identical": False}}
    if not finished(lane_target(config, name, config.models["INIT"], profile)):
        fillers = unfinished(config, [("eval-" + key.lower(), config.models[key]) for key in FILLER_REFERENCES])
        failures = run_pool(config, profile, [(name, config.models["INIT"])], fillers, test["rows"],
                            test["order_sha256"])
        if failures:
            entry["failed"] = {run: reason[:600] for run, reason in failures.items()}
        if name in failures:
            return entry
    run_dir = out / "runs" / name
    _, records = read_records(run_dir / "val" / "val_1.jsonl", test["rows"], test["order_sha256"])
    done = read_json(run_dir / "run_done.json")
    return dict(entry, check=dgr_lanes.records_equal(reference, records), seconds=done["seconds"],
                validation_seconds=done["validation_seconds"])


def stage_profile(config, out, test, official):
    """Section 2 (v1.1; since v1.2 for the official greedy path, `official` being its single-process evaluation of
    INIT): the fastest usable way to run the evaluations that follow. Candidates are tried on the first batches of
    the test set; the fastest ones that gave the records of the single process are then checked on all of it, and the
    first that passes is used. Every step is kept, so an interrupted command goes on from there. A failure in here
    does not end the command: without a profile the evaluations run as the single process."""
    path = out / PROFILE_FILE
    state = profile_state(out)
    if state.get("reference_run") not in (None, official["run"]):  # checked against another evaluation: nothing counts
        state = {}
    if state.get("candidates") != config.profiles:
        state = {"candidates": config.profiles, "probes": [], "checks": [], "accepted": None, "decided": False,
                 "verified": state.get("verified", []), "fallbacks": state.get("fallbacks", [])}
    if state["decided"]:
        return state
    write_json(path, state)
    require_reviewed_tree(config)
    try:
        if config.profiles:
            reference_dir = out / "runs" / official["run"]
            _, reference = read_records(reference_dir / "val" / "val_1.jsonl", test["rows"], test["order_sha256"])
            state.update(reference_run=official["run"], reference_cache={  # reported only
                "blocks": dgr_lanes.parse_blocks(read_lines(reference_dir / "train.log")),
                "blocks_needed": cache_needed(config.n_gpus)},
                         reference_validation_seconds=event_value(reference_dir, "validation", "seconds"))
            prefix = prefix_file(config, out, reference)
            while True:
                profile = dgr_lanes.next_probe(config.profiles, state["probes"])
                if profile is None:
                    break
                config.lane_failures = 0  # a failed probe says nothing about the smaller candidates
                state["probes"].append(run_probe(config, out, profile, reference, prefix))
                write_json(path, state)
            for profile in dgr_lanes.ranked(state["probes"])[:PROFILE_CHECKS]:
                if profile in [entry["profile"] for entry in state["checks"]]:
                    continue
                config.lane_failures = 0
                state["checks"].append(check_profile(config, out, profile, reference, test))
                if state["checks"][-1]["check"]["identical"]:
                    state["accepted"] = profile
                    if profile not in state["verified"]:
                        state["verified"].append(profile)
                    break
                write_json(path, state)
        state["decided"] = True
        state.pop("error", None)
    except Exception as error:  # not decided: the next call goes on from the steps that are kept
        state["error"] = f"{type(error).__name__}: {error}"[:900]
        mark(out, event="profile_error", reason=state["error"][:300])
    config.lane_failures = 0
    write_json(path, state)
    return state


# ----------------------------------------------------------------------------- what the validation decodes with

REPEATS_SCRIPT = """import sys
from work3 import dgr_panels as p
open(sys.argv[2], 'w').write(p.dump(p.repeats(p.read_parquet_rows(sys.argv[1]))))
"""


def decoding_facts(config, out, run_name, test):
    """Whether the official validation decoded greedily, read from the finished evaluation of INIT (no GPU, reported
    only): the test set asks some questions twice word for word, and greedy decoding would nearly always give both
    rows the same response. Together with the rollout's sampling parameters as verl printed them."""
    run_dir, path = out / "runs" / run_name, out / "panels" / "repeats.json"
    if not path.is_file():
        done = subprocess.run([config.python, "-B", "-c", REPEATS_SCRIPT, config.test_files, str(path)],
                              cwd=str(REPO), env=child_env(config, cpu_only=True), capture_output=True, text=True,
                              errors="replace")
        if done.returncode != 0:
            return {"error": done.stderr[-400:]}
    _, records = read_records(run_dir / "val" / "val_1.jsonl", test["rows"], test["order_sha256"])
    return dict(dgr_lanes.repeat_agreement(records, read_json(path)), run=run_name,
                rollout_parameters=dgr_lanes.parse_sampling(read_lines(run_dir / "train.log")))


def strip(summary):
    return {key: value for key, value in summary.items() if key != "em"}


def em_of(run):
    return dgr_panels.unpack_bits(run["em_bitmap"], run["rows"])


# ----------------------------------------------------------------------------- selftest stages

SMOKE_RUN = "smoke-init-greedy"          # the official greedy path on the 256 questions of the selftest
SMOKE_SAMPLER_RUN = "smoke-init-sampler"  # the sampling module on the same questions


def stage_smoke(config, out, smoke):
    """256 TEST-S questions of INIT through the whole official greedy path (single process, official batch): the
    per-question records align with the subset's rows, their per-source means equal verl's, and every GPU worker shows
    that its engine decoded greedily (section 2, v1.2)."""
    settings = run_settings(config, SMOKE_RUN, "eval", config.models["INIT"], str(out / "panels" / "smoke.parquet"),
                            VAL_BATCH_OFFICIAL, greedy=True)
    run_dir = launch(config, settings)
    require_greedy(config, run_dir)
    result = summarise_validation(run_dir, SMOKE_RUN, smoke["rows"], smoke["order_sha256"], {}, ())
    workers = dgr_lanes.merge_workers(worker_records(run_dir))
    summary = {"verdict": "PASS", "run": SMOKE_RUN, "rows": result["rows"],
               "em_mean": sum(result["em"]) / len(result["em"]),
               "metric_check": True, "order_check": True, "no_answer": result["no_answer"],
               "searches_mean": result["searches_mean"], "seconds": read_json(run_dir / "run_done.json")["seconds"],
               "decoding": {key: workers.get(key) for key in ("used", "token_ranks", "do_sample_received",
                                                              "sampling")}}
    write_json(out / "smoke.json", summary)
    return summary


def stage_f3_selfcheck(config, out):
    directory = out / "f3"
    directory.mkdir(parents=True, exist_ok=True)
    check_path = directory / "selfcheck.json"
    if not check_path.is_file() or not read_json(check_path).get("pass"):
        require_disk(config, "F3 self-check")
        subprocess.run([config.python, "-B", "-m", "work3.dgr_extrap", "selfcheck", "--init", config.models["INIT"],
                        "--base", config.models["BASE0"], "--scratch", str(directory / "scratch"), "--result",
                        str(check_path)], cwd=str(REPO), env=child_env(config, cpu_only=True))
    if not check_path.is_file():
        raise Stop("F3 self-check did not run")
    check = read_json(check_path)
    if not check.get("pass"):
        raise Stop(f"F3 self-check failed (5.2): {json.dumps(check)[:800]}")
    return check


# ----------------------------------------------------------------------------- G0-R (section 2)

TOOL_FILE = "eval_tool.json"
TOOLS = ("sampler", "verl")  # the sampling module; the official greedy path
P0_RUN = "eval-init-b256"    # INIT by the official validation as released (it samples), read under v1
R0_RUNS = {"sampler": "eval-init-sampler", "verl": "eval-init-verl"}
SSUB_RUN = "census-greedy"   # S-sub by the official greedy path (4.2)
PROFILE_KEYS = ("accepted", "probes", "checks", "reference_cache", "reference_validation_seconds", "error")


def tool_state(out):
    path = Path(out) / TOOL_FILE
    return read_json(path) if path.is_file() else {}


def standard_tool(out):
    """The evaluation tool G0-R settled on (section 2, v1.2)."""
    state = tool_state(out)
    if not state.get("decided") or state.get("tool") not in TOOLS:
        raise Stop("no evaluation tool is chosen yet (section 2): run A (run_g0a.sh) first")
    return state["tool"]


def evaluation_identity(config, tool):
    """What an evaluation depends on beside its model and the tool. The engine limits of the official greedy path
    decide which sequences its engine computes together; those of the sampling module are kept by sampler_options."""
    identity = {"test_files": config.test_files, "retriever_url": config.retriever_url, "n_gpus": config.n_gpus}
    if tool == "verl":
        identity["engine"] = {key: config.engineering.get(key) for key in ("gpu_memory_utilization",
                                                                          "max_num_batched_tokens")}
    return identity


def chosen_tool(config):
    """The standard tool, for an evaluation that follows the choice. Every arm is evaluated the way R0 was (section
    2, v1.2), so a command line that changes what R0 was evaluated with is a technical stop."""
    tool = standard_tool(config.out)
    kept, now = tool_state(config.out).get("identity"), evaluation_identity(config, tool)
    if kept is not None and kept != now:
        changed = ", ".join(sorted(key for key in now if kept.get(key) != now[key]))
        raise Stop(f"this command would not evaluate the way R0 was evaluated (section 2): {changed} changed since "
                   f"the evaluation tool was chosen; use the settings of that call ({json.dumps(kept)[:400]})")
    return tool


def sampler_problem(out):
    """Why the sampling module cannot be used with this code (its sample in the selftest did not pass), or None."""
    try:
        require_selftest(out, census=True)
    except Stop as error:
        return str(error)
    return None


def official_script(config, test, panels, halves):
    """P0 (section 2, v1.2): INIT by the official validation as released, which samples. It was read under v1; the
    finished run is reused, and only the comparison with the published rows reads it."""
    settings = run_settings(config, P0_RUN, "eval", config.models["INIT"], config.test_files, VAL_BATCH_OFFICIAL)
    return summarise_validation(launch(config, settings), P0_RUN, test["rows"], test["order_sha256"], panels, halves)


def stage_tool(config, out, test, panels):
    """Section 2 (v1.2): the standard evaluation tool, chosen on INIT alone, and R0 by it. The sampling module is
    taken when it agrees with the official greedy path on S-sub (4.2) and its two evaluations of INIT flip at most
    1.0% of the questions. When one of the two fails, or the module cannot run, the official greedy path is taken,
    and it must be reproducible itself: an accepted equivalent profile shows that, else the single process is
    repeated. Nothing is recorded as decided before R0 is there, so a command that stopped on the way takes the same
    steps again from the runs and chunks that are kept."""
    state = tool_state(out)
    if state.get("decided"):
        return state
    init, both = config.models["INIT"], ("ALL", "S")
    state = {"decided": False, "tool": None, "protocol": PROTOCOL_VERSION}
    rejected = sampler_problem(out)
    if rejected is None:
        items_path, items = census_items(config, out, test)
        census_verl_greedy(config, out, census_base(config, items_path), items)  # this path has to work: it may stop
        try:
            state["retriever"] = census_retriever(config.retriever_url)
            state["path"], _, _ = path_consistency(config, out, test)
            if not state["path"]["consistent"]:
                rejected = "4.2 does not hold on S-sub"
            else:
                first = sampler_evaluation(config, R0_RUNS["sampler"], init, test, panels, both)
                second = sampler_evaluation(config, R0_RUNS["sampler"] + "-repeat", init, test, panels, both)
                state["repeat"] = dict(dgr_stats.repeat_consistent(first["em"], second["em"], panels["ALL"]),
                                       runs=[first["run"], second["run"]])
                if not state["repeat"]["ok"]:
                    rejected = "its two evaluations of INIT differ (phi > 1.0%)"
        except Stop as error:
            rejected = f"it could not run: {error}"[:900]
    tool = "sampler" if rejected is None else "verl"
    if tool == "verl":
        state["sampler_rejected"] = rejected
        mark(out, event="eval_tool", tool=tool, reason=rejected[:300])
        official = evaluation(config, R0_RUNS["verl"], init, VAL_BATCH_OFFICIAL, test, panels, both, tool="verl")
        with staged(out, "profile"):
            profile = stage_profile(config, out, test, official)
        if not profile.get("accepted"):  # no profile reproduced the records: the single process is repeated
            again = evaluation(config, R0_RUNS["verl"] + "-repeat", init, VAL_BATCH_OFFICIAL, test, panels, both,
                               equivalent=False, tool="verl")
            state["repeat"] = dict(dgr_stats.repeat_consistent(official["em"], again["em"], panels["ALL"]),
                                   runs=[official["run"], again["run"]])
            if not state["repeat"]["ok"]:
                write_json(out / TOOL_FILE, state)
                raise Stop("evaluation is not reproducible (phi > 1.0%)")
    state.update(decided=True, tool=tool, r0_run=R0_RUNS[tool], sampler_options=sampler_options(config),
                 identity=evaluation_identity(config, tool), decided_utc=utc_now())
    write_json(out / TOOL_FILE, state)
    mark(out, event="eval_tool", tool=tool, r0_run=state["r0_run"])
    return state


def stage_g0r(config, out, test, panels):
    """Section 2 (v1.2): P0 with its post-hoc comparison, the choice of the standard greedy evaluation, and R0."""
    both = ("ALL", "S")
    script = official_script(config, test, panels, both)
    # P0 was read under v1, so its comparison with the published rows is a post-hoc record, not a verdict
    result = {"p0_run": script["run"], "p0": strip(script),
              "reproduction": dgr_stats.reproduction(script["ALL"]["rates"]),
              "decoding": {"p0": reported(decoding_facts, config, out, script["run"], test)},
              "val_batch": VAL_BATCH_OFFICIAL}
    try:
        with staged(out, "tool"):
            tool = stage_tool(config, out, test, panels)
    except Stop:
        write_json(out / "g0r.json", dict(result, tool=tool_state(out), verdict="STOP"))
        raise
    chosen_tool(config)  # a later call must evaluate the way the call that chose the tool did
    if tool["tool"] == "verl":  # a profile search that an error interrupted goes on here
        with staged(out, "profile"):
            profile = stage_profile(config, out, test, {"run": tool["r0_run"]})
        result["profile"] = {key: profile.get(key) for key in PROFILE_KEYS}
    r0 = read_json(out / "runs" / tool["r0_run"] / "run.json")
    result.update(tool=tool, r0_run=tool["r0_run"], r0={half: r0[half] for half in both})
    result["decoding"]["r0"] = reported(decoding_facts, config, out, tool["r0_run"], test)
    result["references"] = "evaluated at the end of run A (refs.json)"
    result["verdict"] = "DONE"
    write_json(out / "g0r.json", result)
    return result


def stage_refs(config, out, test, panels, val_batch):
    """Section 2: the three reference checkpoints, one evaluation each by the standard tool, reported only. Nothing
    depends on them, so they come last in run A (under the official greedy path REF1 and REF2 may have been evaluated
    before, beside INIT; its profile is checked for the 3B checkpoints, and the 7B reference always runs as the
    single process)."""
    result = {"val_batch": val_batch, "tool": tool_state(out).get("tool"), "references": {}}
    for keys, equivalent in ((("REF1", "REF2"), True), (("REF3",), False)):
        runs = evaluations(config, [("eval-" + key.lower(), config.models[key]) for key in keys], val_batch, test,
                           panels, ("ALL", "S"), equivalent=equivalent)
        for key in keys:
            result["references"][key] = strip(runs["eval-" + key.lower()])
        write_json(out / "refs.json", dict(result, verdict="RUNNING"))
    result["verdict"] = "DONE"
    write_json(out / "refs.json", result)
    return result


# ----------------------------------------------------------------------------- dry run (4.6)

def parse_step_line(line):
    """(step, {metric: value}) of one of verl's console lines "step:N - key:value - ...", as printed or as Ray
    forwards it (task prefix, colours); None for any other line."""
    match = STEP_LINE.match(ANSI.sub("", line).strip())
    if not match:
        return None
    values = {}
    for part in match.group(2).split(" - "):
        key, colon, value = part.rpartition(":")
        if colon:
            try:
                values[key.strip()] = float(value)
            except ValueError:
                pass
    return int(match.group(1)), values


def parse_step_log(lines):
    """{step: {metric: value}} of a log given as text or as an iterable of lines."""
    found = (parse_step_line(line) for line in (lines.splitlines() if isinstance(lines, str) else lines))
    return dict(item for item in found if item)


def read_step_log(run_dir):
    with open(Path(run_dir) / "train.log", encoding="utf-8", errors="replace") as stream:
        return parse_step_log(stream)


def scan_updates(lines, steps):
    """What a continued-training log says about non-finite updates: the lines of the trainer's guards (any worker),
    and the per-step metrics (worker 0). `steps_missing` are the steps whose metrics the log does not show."""
    markers = {marker: 0 for marker in GUARD_MARKERS}
    samples, hits, seen, total = [], [], set(), 0
    for line in lines:
        total += 1
        present = [marker for marker in GUARD_MARKERS if marker in line]
        for marker in present:
            markers[marker] += 1
        if present and len(samples) < 20:
            samples.append(redact(ANSI.sub("", line).strip())[:300].encode("ascii", "backslashreplace").decode("ascii"))
        parsed = parse_step_line(line)
        if not parsed:
            continue
        step, metrics = parsed
        if all(name in metrics for name in FINITE_METRICS):
            seen.add(step)
        hits += [{"step": step, "metric": name, "value": repr(metrics[name])} for name in FINITE_METRICS
                 if name in metrics and not math.isfinite(metrics[name])]
        if metrics.get(SKIPPED_METRIC, 0.0) != 0.0:
            hits.append({"step": step, "metric": SKIPPED_METRIC, "value": repr(metrics[SKIPPED_METRIC])})
    missing = [step for step in range(1, steps + 1) if step not in seen]
    return {"lines": total, "guard_lines": markers, "guard_samples": samples, "metric_hits": hits[:100],
            "metric_hit_count": len(hits), "steps_expected": steps, "steps_missing": missing[:50],
            "steps_missing_count": len(missing), "nonfinite": bool(hits or any(markers.values()))}


def scan_run(run_dir, steps):
    """scan_updates of a run's whole log, with the step count of fit(), written to log_scan.json."""
    run_dir = Path(run_dir)
    try:
        with open(run_dir / "train.log", encoding="utf-8", errors="replace") as stream:
            scan = scan_updates(stream, steps)
    except OSError as error:
        raise Stop(f"{run_dir.name}: the check for non-finite updates needs the run's log: {error}")
    done = run_dir / "fit_done.json"
    scan["global_steps"] = read_json(done).get("global_steps") if done.is_file() else None
    scan["global_steps_expected"] = steps + 1
    write_json(run_dir / "log_scan.json", scan)
    return scan


def refuse_nonfinite(run_dir, scan):
    """Technical stop when the run had a non-finite update. The official code would have destroyed the policy there;
    the factory's guards skip the update and go on, so this is not a run of the frozen configuration. An attempt that
    broke off is refused too: repeating it would quietly drop the event."""
    if scan["nonfinite"]:
        raise Stop(f"{Path(run_dir).name}: non-finite updates were skipped by the trainer's guards "
                   f"({sum(scan['guard_lines'].values())} guard lines, {scan['metric_hit_count']} step metrics; "
                   "log_scan.json). No reading is taken from this run; return the bundle and do not rerun")


def audit_updates(run_dir, steps):
    """The check of a finished continued-training or dry run before anything of it is read: no non-finite update, all
    steps done, and a log that shows the step metrics this check needs (if it does not, the run itself is kept)."""
    name, scan = Path(run_dir).name, scan_run(run_dir, steps)
    refuse_nonfinite(run_dir, scan)
    if scan["global_steps"] != steps + 1:
        raise Stop(f"{name}: training ended at global step {scan['global_steps']}, {steps + 1} expected")
    if scan["steps_missing_count"]:
        raise Stop(f"{name}: the log shows no actor metrics for {scan['steps_missing_count']} of {steps} steps, so "
                   "non-finite updates cannot be ruled out; the run is kept, return the bundle")
    return scan


def read_steps(run_dir):
    path = Path(run_dir) / "steps.jsonl"
    if not path.is_file():
        return []
    with open(path, encoding="ascii") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def step_time(run_dir, first, last):
    """tau: median of verl's timing_s/step over steps first..last; the hook's cycle times when the log lacks them."""
    metrics = read_step_log(run_dir)
    values = [metrics[step]["timing_s/step"] for step in range(first, last + 1)
              if "timing_s/step" in metrics.get(step, {})]
    if len(values) == last - first + 1:
        return statistics.median(values), "timing_s/step", metrics
    cycles = [line["cycle_seconds"] for line in read_steps(run_dir)
              if first <= line["step"] <= last and line.get("cycle_seconds")]
    if not cycles:
        raise Stop("the dry run has no step times")
    return statistics.median(cycles), "hook_cycle_seconds", metrics


def compact_step(line):
    keep = ("step", "score_mean", "dead_fraction", "groups", "dead_groups", "all_right_groups", "odd_size_groups",
            "logprob_absdiff_mean", "response_tokens_mean", "cycle_seconds", "hook_seconds", "questions_sha256")
    return {key: line.get(key) for key in keep}


def settled_tau(out, before):
    """tau is read once: when this dry run had already finished and been read, its tau stays, because T follows from
    it and is fixed for every arm and batch (3.2). `before` is the run's record from before this command."""
    path = out / "dryrun.json"
    if not before or not path.is_file():
        return None
    earlier = read_json(path)
    if earlier.get("run_finished_utc", before.get("finished_utc")) != before.get("finished_utc"):
        return None  # read from another execution of the dry run
    return earlier["tau"], earlier["tau_source"]


LEVEL_FILE = "train_level.json"
HEADROOM_MIB = 8 * 1024  # what the dry run must leave free on every GPU at the "resident" level


def leveled(settings, level):
    """A training run's settings at an engineering level (3.1); "official" leaves them as they are. "resident" also
    keeps the policy's weights, gradients and optimizer state on the GPU; the reference policy still moves."""
    if level == "official":
        return settings
    out = dict(settings, fast={"level": level, "blocks": None, "search_lock": None})
    if level == "resident":
        out["engineering"] = dict(out["engineering"], param_offload=False, grad_offload=False, optimizer_offload=False)
    return out


def level_state(out):
    path = Path(out) / LEVEL_FILE
    return read_json(path) if path.is_file() else {"level": TRAIN_LEVELS[0], "lowered": []}


def train_levels(config):
    """The levels a new training run may use, in the order they are tried."""
    first = max(TRAIN_LEVELS.index(config.train_level), TRAIN_LEVELS.index(level_state(config.out)["level"]))
    return TRAIN_LEVELS[first:]


def lower_level(config, run, level, reason):
    state = level_state(config.out)
    state["level"] = TRAIN_LEVELS[TRAIN_LEVELS.index(level) + 1]
    state["lowered"].append({"run": run, "from": level, "to": state["level"], "reason": str(reason)[:900],
                             "utc": utc_now()})
    write_json(Path(config.out) / LEVEL_FILE, state)
    mark(config.out, event="train_level", run=run, level=state["level"], reason=str(reason)[:300])


def finished_training(settings):
    """The record of the finished training run with these settings at any level, or None."""
    for level in TRAIN_LEVELS:
        record = finished(leveled(settings, level))
        if record:
            return dict(record, level=level)
    return None


def headroom_of(run_dir):
    """MiB the run left free on the fullest GPU in its tightest phase, or None."""
    workers = worker_records(run_dir)
    values = dgr_lanes.merge_workers(workers)["headroom_mib"].values() if workers else ()
    return min(values) if values else None


def launch_training(config, settings, headroom=None):
    """launch() for a training run at the fastest level that holds. A finished run is kept whatever its level. After a
    crash the run is repeated one level lower, and later runs start there; with `headroom` (the dry run) so is a run
    at "resident" that left less memory free than that. The levels change the speed, not what is computed."""
    levels = train_levels(config)
    for level in TRAIN_LEVELS:
        if level != levels[0] and finished(leveled(settings, level)):
            return launch(config, leveled(settings, level))
    for level in levels:
        try:
            run_dir = launch(config, leveled(settings, level))
        except RunFailed as error:
            if level == TRAIN_LEVELS[-1]:
                raise
            lower_level(config, settings["run"], level, error)
            continue
        left = headroom_of(run_dir) if headroom is not None and level == "resident" else None
        if left is None or left >= headroom:
            return run_dir
        lower_level(config, settings["run"], level, f"{left} MiB left free on a GPU, {headroom} wanted")
        set_aside(run_dir)
    raise Stop(f"run {settings['run']}: no level is left")


def stage_dryrun(config, out, val_batch):
    settings = run_settings(config, "dryrun-init", "dryrun", config.models["INIT"], config.test_files, val_batch,
                            seed=1, steps=DRYRUN_STEPS, lr=0.0, skip_validation=True)
    before = finished_training(settings)
    run_dir = launch_training(config, settings, headroom=HEADROOM_MIB)
    audit_updates(run_dir, DRYRUN_STEPS)
    lines = read_steps(run_dir)
    if len(lines) != DRYRUN_STEPS:
        raise Stop(f"the dry run logged {len(lines)} steps, {DRYRUN_STEPS} expected")
    tau, source, metrics = step_time(run_dir, *TAU_STEPS)
    settled = settled_tau(out, before)
    if settled:
        tau, source = settled
    checkpoint = run_dir / "ckpt" / "actor" / f"global_step_{DRYRUN_STEPS}"
    compare_path = run_dir / "weights_vs_init.json"
    if compare_path.is_file() and checkpoint.is_dir() and not read_json(compare_path).get("equal"):
        compare_path.unlink()  # a comparison that failed left the checkpoint in place: compare again with this code
    if not compare_path.is_file():
        if not checkpoint.is_dir():
            raise Stop(f"the dry run saved no checkpoint at {checkpoint}")
        subprocess.run([config.python, "-B", "-m", "work3.dgr_extrap", "compare", "--a", config.models["INIT"],
                        "--b", str(checkpoint), "--result", str(compare_path)], cwd=str(REPO),
                       env=child_env(config, cpu_only=True))
    if not compare_path.is_file():
        raise Stop("the dry-run weight comparison did not run")
    weights = read_json(compare_path)
    if not weights.get("equal"):
        raise Stop(f"learning rate 0 changed the weights or their names: {json.dumps(weights)[:800]}")
    if checkpoint.is_dir():
        shutil.rmtree(checkpoint)
    groups = sum(line["groups"] for line in lines)
    dead = sum(line["dead_groups"] for line in lines)
    pi_dead = dead / groups if groups else None
    record = finished_training(settings) or {}
    result = {"tau": tau, "tau_source": source, "level": record.get("level"), "headroom_mib": headroom_of(run_dir),
              "run_finished_utc": record.get("finished_utc"),
              "keepalive": record.get("keepalive"), "steps_rule": dgr_stats.step_rule(tau, gpus=config.n_gpus),
              "pi_dead_train": pi_dead, "premise_pi_dead": pi_dead is not None and pi_dead >= PI_DEAD_PREMISE,
              "dead_groups": dead, "groups": groups,
              "odd_size_groups": sum(line["odd_size_groups"] for line in lines),
              "questions": sum(line.get("questions") or 0 for line in lines),
              "weights_equal_init": True, "weights_compare": {key: weights.get(key) for key in ("tensors", "dtype")},
              "logprob_absdiff_max": max((line["logprob_absdiff_mean"] or 0.0) for line in lines),
              "kl_loss": [metrics.get(step, {}).get("actor/kl_loss") for step in range(1, DRYRUN_STEPS + 1)],
              "timing_s_step": [metrics.get(step, {}).get("timing_s/step") for step in range(1, DRYRUN_STEPS + 1)],
              "steps": [compact_step(line) for line in lines]}
    write_json(out / "dryrun.json", result)
    return result


# ----------------------------------------------------------------------------- G0-C (sections 4.1 to 4.5 and 7.2)

CENSUS_MODULE = "work3.dgr_census_gpu"
CENSUS_POLL_SECONDS = 5.0
CENSUS_STALL_SECONDS = 3600.0  # a phase in which no chunk is finished for this long is stopped (its chunks are kept)
REPLAY_QUESTIONS = 50


def census_command(config, arguments, label):
    """One CPU step of the census (reading or writing parquet files) in the Search-R1 interpreter."""
    done = subprocess.run([config.python, "-B", "-m", CENSUS_MODULE] + [str(item) for item in arguments],
                          cwd=str(REPO), env=child_env(config, cpu_only=True), capture_output=True, text=True,
                          errors="replace")
    if done.returncode != 0:
        raise Stop(f"G0-C {label}: {done.stderr[-1500:]}")
    return done.stdout


def census_items(config, out, test, name="items.jsonl"):
    """The questions with their gold answers, kept once written: S-sub and TRAIN-P (items.jsonl), or the 256
    questions of the smoke evaluation and a few of TRAIN-P (smoke.jsonl). Returns (path, items)."""
    directory = out / "g0c"
    trainp = sorted(read_json(out / "panels" / "train_panels.json")["trainp_rows"])
    if name == "items.jsonl":
        expected = [("ssub", row) for row in sorted(test["ssub_rows"])] + [("trainp", row) for row in trainp]
    else:
        expected = [("smoke", row) for row in test["smoke_rows"]] + [
            ("trainp", row) for row in trainp[:dgr_census_gpu.SMOKE_TRAINP]]
    items = read_chunk(directory / name)
    if items is None:
        directory.mkdir(parents=True, exist_ok=True)
        census_command(config, ["items", "--test", config.test_files, "--train", config.train_files, "--panels",
                                out / "panels", "--out", directory], "questions")
        items = read_chunk(directory / name) or []
    if [(item["panel"], item["row"]) for item in items] != expected:
        raise Stop(f"G0-C: {name} does not hold the panels of 1.3")
    return directory / name, items


def census_base(config, items_path):
    """What every phase plan shares."""
    lock = os.path.join(tempfile.gettempdir(), "dgr-census-" + dgr_census.digest(config.retriever_url)[:12] + ".lock")
    return {"model": config.models["INIT"], "items": str(items_path), "items_sha256": sha256_file(items_path),
            "retriever_url": config.retriever_url, "lock": lock, "engine": config.census["engine"],
            "score_tokens": config.census["score_tokens"]}


def census_scores(config, out, base, label, files):
    """The scoring phase over trajectory chunks: (rank rows, teacher rows, what the phase cost)."""
    chunks = [{"name": f"score-{number:03d}", "source": str(source)} for number, source in enumerate(files)]
    files, facts = census_phase(config, out, dict(base, phase="score", label=label, chunks=chunks))
    rows = [row for source in files for row in read_chunk(source)]
    ranks = {row["row"]: row for row in rows if row["kind"] == "rank"}
    return ranks, [row for row in rows if row["kind"] == "teacher"], facts


def stage_census_smoke(config, out, test, smoke):
    """The sampling module on the 256 questions of the smoke evaluation, before any reading. First an evaluation by it
    (section 2, v1.2), held against the records of the official greedy path. Then the whole census path: those
    questions greedy and 16 of TRAIN-P with five samples each, through the questions, retrieval, sampling and scoring
    workers. Both comparisons are reported; 4.2 decides on S-sub."""
    items_path, items = census_items(config, out, test, "smoke.jsonl")
    retriever = census_retriever(config.retriever_url)
    run_dir = sampler_run(config, SMOKE_SAMPLER_RUN, config.models["INIT"], items_path, smoke["rows"])
    summarise_validation(run_dir, SMOKE_SAMPLER_RUN, smoke["rows"], smoke["order_sha256"], {}, ())
    _, ours = read_records(run_dir / "val" / "val_1.jsonl", smoke["rows"], smoke["order_sha256"])
    _, theirs = read_records(out / "runs" / SMOKE_RUN / "val" / "val_1.jsonl", smoke["rows"], smoke["order_sha256"])
    evaluation_check = dict(dgr_lanes.records_equal(theirs, ours), run=SMOKE_SAMPLER_RUN, reference=SMOKE_RUN,
                            seconds=read_json(run_dir / "run_done.json")["seconds"])
    base = census_base(config, items_path)
    chunks = census_jobs(items, (dgr_census.GREEDY,), 64, "smoke", "greedy") + census_jobs(
        items, tuple(range(dgr_census.SAMPLES)), 20, "trainp", "sampled")
    files, sampling = census_phase(config, out, dict(base, phase="sample", label="smoke", chunks=chunks))
    ranks, teacher, scoring = census_scores(config, out, base, "smoke-score", files)
    records = census_records(files)
    greedy = {record["row"]: record for record in records if record["sample"] == dgr_census.GREEDY}
    verl = {test["smoke_rows"][record["pos"]]: record for record in theirs}
    if set(verl) != set(greedy):
        raise Stop("G0-C smoke: the smoke evaluation covers other questions")
    pairs = [(greedy[row], verl[row]) for row in sorted(verl)]
    tokenizer = Path(config.models["INIT"], "tokenizer_config.json")
    result = {"questions": len(pairs), "flips": sum(ours["em"] != theirs["em"] for ours, theirs in pairs),
              "same_answer": sum((ours["answer"] or "")[:200] == (theirs["answer"] or "") for ours, theirs in pairs),
              "same_length": sum(ours["response_tokens"] == theirs["response_tokens"] for ours, theirs in pairs),
              "reference": SMOKE_RUN, "evaluation": evaluation_check,
              "retriever": retriever, "counts": dgr_census.record_counts(records),
              # generation.py pads observations before it cuts them at 500 tokens; right padding is assumed
              "padding_side": read_json(tokenizer).get("padding_side", "right") if tokenizer.is_file() else None,
              "position_check": dgr_census.position_check(ranks), "teacher_rows": len(teacher),
              "span_decodes_to_answer": sum(row["span_ok"] for row in teacher),
              "phases": {"sample": sampling, "score": scoring}}
    write_json(out / "g0c" / "smoke.json", result)
    if not result["position_check"]["ok"] or not teacher:
        raise Stop(f"G0-C smoke: the scoring step is not usable: {json.dumps(result['position_check'])}, "
                   f"{len(teacher)} scored answers")
    return result


def census_retriever(url, post=post_json):
    """The server returns the first 50 passages with id, text and descending scores, and its first three are the
    three it returns to verl."""
    queries = ["who wrote the novel war and peace", "capital of the country where the danube ends"]
    pools = []
    try:
        for count in (dgr_census.POOL, dgr_census.SHOWN):
            answer = post(url, {"queries": queries, "topk": count, "return_scores": True})
            pools.append([[(str(item["document"]["id"]), str(item["document"]["contents"]), float(item["score"]))
                           for item in row] for row in answer["result"]])
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise Stop(f"G0-C: the retrieval server did not answer a top-50 request as expected "
                   f"({type(error).__name__}: {error})"[:400]) from None
    large, small = pools
    facts = {"passages": [len(row) for row in large],
             "descending": all(a[2] >= b[2] for row in large for a, b in zip(row, row[1:])),
             "distinct_ids": all(len({item[0] for item in row}) == len(row) for row in large),
             "same_top3": [[item[:2] for item in row[:dgr_census.SHOWN]] for row in large] == [
                 [item[:2] for item in row] for row in small]}
    facts["ok"] = facts["passages"] == [dgr_census.POOL] * len(queries) and all(
        facts[key] for key in ("descending", "distinct_ids", "same_top3"))
    if not facts["ok"]:
        raise Stop(f"G0-C: the top-50 answer of the retrieval server is not usable: {json.dumps(facts)}")
    return facts


def missing_chunks(directory, chunks):
    return [chunk["name"] for chunk in chunks if read_chunk(directory / "chunks" / (chunk["name"] + ".jsonl")) is None]


def chunk_state(directory):
    """The chunk files of a phase as they are now (name, size, time): it changes whenever a chunk is finished."""
    try:
        with os.scandir(directory) as entries:
            return sorted((entry.name, entry.stat().st_size, entry.stat().st_mtime_ns) for entry in entries
                          if entry.name.endswith(".jsonl"))
    except FileNotFoundError:
        return []


def census_phase(config, out, plan, cpu_only=False, root=None):
    """Run one phase of the sampling module: one worker per GPU (or CPU worker) takes the plan's chunks in turn.
    Finished chunks of the same plan are kept. The phase is finished when its chunks are: a worker that does not exit
    after that is stopped, and so are all of them when no chunk was finished for config.census["stall_seconds"] (the
    command then stops and the next call goes on from the finished chunks). `root`: where the phase keeps its
    directory (the census: out/g0c; an evaluation: its run directory). Returns (chunk files in order, what the phase
    cost)."""
    root = out / "g0c" if root is None else Path(root)
    owner = "G0-C" if root == out / "g0c" else root.name
    identity = {key: plan[key] for key in ("phase", "model", "items_sha256", "chunks")}
    key = dgr_census.digest([dgr_census.CONTRACT_VERSION, identity])[:12]
    directory = root / f"{plan['label']}-{key}"
    files = [directory / "chunks" / (chunk["name"] + ".jsonl") for chunk in plan["chunks"]]
    done_path = directory / "phase.json"
    missing = missing_chunks(directory, plan["chunks"])
    if not missing:
        return files, read_json(done_path) if done_path.is_file() else {}
    reset_claims(directory / "claims")
    plan_path = directory / "plan.json"
    write_json(plan_path, dict(plan, chunks_dir=str(directory / "chunks"), claims_dir=str(directory / "claims")))
    waited = 0.0 if cpu_only else wait_for_gpus(config, plan["label"])
    say(event="census_start", phase=plan["label"], chunks=len(plan["chunks"]), missing=len(missing),
        gpu_wait_seconds=waited)
    visible = [item for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    devices = visible or [str(index) for index in range(config.n_gpus)]
    count = min(config.n_gpus, len(devices), len(missing))
    logs = [directory / "logs" / f"worker-{rank}.log" for rank in range(count)]
    logs[0].parent.mkdir(parents=True, exist_ok=True)
    sampler = ResourceSampler()
    sampler.start()
    limit = config.census.get("stall_seconds", CENSUS_STALL_SECONDS)
    started, processes, stalled = time.time(), [], False
    try:
        for rank, log_path in enumerate(logs):
            env = dict(child_env(config, cpu_only=cpu_only), VLLM_HOST_IP="127.0.0.1")
            if not cpu_only:
                env["CUDA_VISIBLE_DEVICES"] = devices[rank]
            with open(log_path, "wb") as log:
                processes.append(subprocess.Popen(
                    [config.python, "-B", "-m", CENSUS_MODULE, "worker", "--plan", str(plan_path), "--rank",
                     str(rank)], cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        seen, progress = None, time.time()
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes) or None not in codes:
                break
            state = chunk_state(directory / "chunks")
            if state != seen:
                seen, progress = state, time.time()
                if len(state) >= len(files) and not missing_chunks(directory, plan["chunks"]):
                    break  # every chunk is written
            elif limit and time.time() - progress > limit:
                stalled = True
                break
            time.sleep(CENSUS_POLL_SECONDS)
    finally:
        stop_processes(processes)
        resources = sampler.stop()
    seconds = round(time.time() - started, 1)
    missing = missing_chunks(directory, plan["chunks"])
    say(event="census_end", phase=plan["label"], returncodes=codes, seconds=seconds, missing=len(missing),
        stalled=stalled)
    if missing or any(codes):
        failed = next((rank for rank, code in enumerate(codes) if code), 0)
        tail = ascii_tail(logs[failed], LOG_TAIL_UNFINISHED) or ""
        (root / "worker_tail.txt").write_text(tail, encoding="ascii")
        what = f"stalled (no chunk finished in {limit:.0f} seconds)" if stalled else "failed"
        raise Stop(f"{owner} phase {plan['label']} {what} (exit codes {codes}, {len(missing)} chunks missing): "
                   f"{tail[-2500:]}")
    if (root / "worker_tail.txt").is_file():  # of an earlier attempt
        (root / "worker_tail.txt").unlink()
    facts = {"seconds": seconds, "gpu_wait_seconds": waited, "chunks": len(files), "resources": resources,
             "keepalive": sampler.keepalive, "finished_utc": utc_now()}
    write_json(done_path, facts)
    return files, facts


def census_jobs(items, samples, size, panel=None, prefix="chunk"):
    """Chunks of (item position, sample) pairs in question order."""
    jobs = [[position, sample] for position, item in enumerate(items) if panel in (None, item["panel"])
            for sample in samples]
    return [{"name": f"{prefix}-{number:03d}", "jobs": part} for number, part in enumerate(chunks_of(jobs, size))]


def census_records(files):
    """The trajectories without the token ids and pools, which only the workers need."""
    records = []
    for path in files:
        for record in read_chunk(path):
            record.pop("segments")
            for query in record["queries"]:
                query.pop("ids"), query.pop("scores")
            records.append(record)
    return records


def census_verl_inputs(config, out, base):
    """The parquet files of the questions for verl (the directory and what they hold), written once."""
    directory = out / "g0c" / "verl"
    if not (directory / "parquet.json").is_file():
        facts = json.loads(census_command(config, ["parquet", "--items", base["items"], "--out", directory],
                                          "verl inputs").strip().splitlines()[-1])
        write_json(directory / "parquet.json", facts)
    return directory, read_json(directory / "parquet.json")


def census_verl_greedy(config, out, base, items):
    """4.2 (v1.2): S-sub by the official greedy path, one single-process evaluation at the official batch. The token
    ids of its responses are kept: the verl route of the census rebuilds its greedy trajectories from them. Returns
    (run directory, the EM of the questions in S-sub order)."""
    directory, _ = census_verl_inputs(config, out, base)
    settings = dict(run_settings(config, SSUB_RUN, "eval", config.models["INIT"], str(directory / "greedy.parquet"),
                                 VAL_BATCH_OFFICIAL, greedy=True), record_responses=True)
    run_dir = launch(config, settings)
    require_greedy(config, run_dir)
    ssub = [item for item in items if item["panel"] == "ssub"]
    order = dgr_panels.order_digest([(item["source"], None, position) for position, item in enumerate(ssub)])
    return run_dir, summarise_validation(run_dir, SSUB_RUN, len(ssub), order, {}, ())["em"]


def path_consistency(config, out, test):
    """4.2 (v1.2) on INIT: the greedy answers of the sampling module to the 2,100 questions of S-sub against those
    of the official greedy path. Both are kept and reused: G0-R chooses the evaluation tool by this check and G0-C
    its route. Returns (the check, the chunk files of the module's greedy trajectories, what their phase cost)."""
    items_path, items = census_items(config, out, test)
    options = sampler_options(config)  # after the choice of the tool: the ones the check was made with
    base = dict(census_base(config, items_path), engine=options["engine"])
    _, verl = census_verl_greedy(config, out, base, items)
    files, facts = census_phase(config, out, dict(base, phase="sample", label="greedy", chunks=census_jobs(
        items, (dgr_census.GREEDY,), options["chunk"], "ssub")))
    ssub = [item for item in items if item["panel"] == "ssub"]
    ours = {record["row"]: record["em"] for record in census_records(files)}
    path = dgr_census.path_check(ours, {item["row"]: em for item, em in zip(ssub, verl)},
                                 {item["row"]: item["source"] for item in ssub})
    return dict(path, reference_run=SSUB_RUN), files, facts


def census_verl_route(config, out, base, items, val_batch):
    """4.2 when the paths disagree: the same questions through verl itself. A learning-rate-0 run samples five
    responses of every question and the evaluation by the official greedy path gives the greedy ones; both record
    the token ids, from which the trajectories are rebuilt, with the pools from searching the recorded queries
    again."""
    directory, facts = census_verl_inputs(config, out, base)
    steps = facts["steps"]
    greedy_dir, _ = census_verl_greedy(config, out, base, items)
    sampled = dict(run_settings(config, "census-sample", "dryrun", config.models["INIT"],
                                str(directory / "greedy.parquet"), val_batch, seed=1, steps=steps, lr=0.0,
                                skip_validation=True), record_responses=True,
                   train_files=str(directory / "train.parquet"))
    sampled_dir = launch_training(config, sampled)
    audit_updates(sampled_dir, steps)
    if (sampled_dir / "ckpt").is_dir():  # the weights are those of INIT (checked by the dry run of 4.6)
        shutil.rmtree(sampled_dir / "ckpt")
    chunks = [{"name": f"replay-{number:03d}", "jobs": [[position, sample] for position in part for sample in (
        ([dgr_census.GREEDY] if items[position]["panel"] == "ssub" else []) + list(range(dgr_census.SAMPLES)))]}
        for number, part in enumerate(chunks_of(list(range(len(items))), REPLAY_QUESTIONS))]
    return census_phase(config, out, dict(base, phase="replay", label="replay", chunks=chunks,
                                          greedy=str(greedy_dir / "val" / "responses_1.jsonl"),
                                          sampled=str(sampled_dir / "responses.jsonl")), cpu_only=True)


def census_examples(records, ranks, items, per_class=5):
    """A few wrong greedy answers of each class with their queries, for reading by eye."""
    by_row, out = {item["row"]: item for item in items if item["panel"] == "ssub"}, []
    greedy = sorted((record for record in records if record["sample"] == dgr_census.GREEDY and not record["em"]),
                    key=lambda record: dgr_census.request_seed("example", record["row"], 0, 0))
    for name in dgr_census.CLASSES:
        for record in [record for record in greedy if dgr_census.evidence_class([record]) == name][:per_class]:
            item, rank = by_row[record["row"]], ranks.get(record["row"]) or {}
            out.append({"class": name, "row": record["row"], "source": record["source"],
                        "question": item["content"].split("Question: ")[-1].strip()[:300], "golds": item["golds"][:5],
                        "answer": (record["answer"] or "")[:200], "kinds": record["kinds"],
                        "queries": [{"q": query["q"][:200], "hits": query["hits"][:8], "seen": query["seen"]}
                                    for query in record["queries"]],
                        **{key: rank.get(key) for key in ("rank", "rank_plain", "rank_any", "rank_strict", "top")}})
    return out


def stage_g0c(config, out, test, g0r, dry):
    """4.1 to 4.5 and 7.2. Writes g0c.json (rates, bounds, premises), g0c_rows.json (per question) and
    g0c_examples.json. A premise that does not hold is a result, not a stop."""
    items_path, items = census_items(config, out, test)
    base = census_base(config, items_path)
    # the file's digest: changed statistics are computed again, from the chunks CONTRACT_VERSION keeps valid
    key = dgr_census.digest([sha256_file(dgr_census.__file__), base["model"], base["items_sha256"], g0r["r0_run"],
                             config.census["chunk"]])
    if (out / "g0c.json").is_file():
        earlier = read_json(out / "g0c.json")
        if earlier.get("verdict") == "DONE" and earlier.get("key") == key:
            return earlier
    retriever = census_retriever(config.retriever_url)
    size, phases = config.census["chunk"], {}

    def sample(label, samples, panel):
        files, phases[label] = census_phase(config, out, dict(
            base, phase="sample", label=label, chunks=census_jobs(items, samples, size, panel)))
        return files

    path, files, phases["greedy"] = path_consistency(config, out, test)  # the runs and chunks G0-R left are reused
    r0 = em_of(read_json(out / "runs" / g0r["r0_run"] / "run.json"))
    sources = {item["row"]: item["source"] for item in items if item["panel"] == "ssub"}
    official = {row: r0[row] for row in sources}
    path["r0_run"] = g0r["r0_run"]
    result = {"key": key, "path": path, "route": "sampler" if path["consistent"] else "verl", "retriever": retriever}
    say(event="census_path", route=result["route"], phi=path["phi"], em_difference=path["em_difference"])
    if path["consistent"]:
        files = files + sample("sampled", tuple(range(dgr_census.SAMPLES)), None)
    else:
        files, phases["replay"] = census_verl_route(config, out, base, items, g0r["val_batch"])
    ranks, teacher, phases["score"] = census_scores(config, out, base, "score-" + result["route"], files)
    records = census_records(files)
    result.update(dgr_census.analyse(records, ranks, {(row["row"], row["sample"]): row["s"] for row in teacher},
                                     dry["pi_dead_train"]))
    result["teacher"].update(
        span_tokens_mean=statistics.mean(row["tokens"] for row in teacher) if teacher else None,
        span_decodes_to_answer=statistics.mean(row["span_ok"] for row in teacher) if teacher else None)
    if result["route"] == "verl":  # reported: the rebuilt greedy trajectories against the same questions of R0
        greedy = {record["row"]: record["em"] for record in records if record["sample"] == dgr_census.GREEDY}
        result["path_verl"] = dgr_census.path_check(greedy, official, sources)
    if not result["position_check"]["ok"]:
        # the technical check comes before every reading (section 8): nothing worked out with these scores is kept
        for name in ("g0c_rows.json", "g0c_examples.json"):
            if (out / name).is_file():
                (out / name).unlink()
        kept = ("key", "path", "path_verl", "route", "retriever", "position_check", "counts")
        write_json(out / "g0c.json", dict({name: result[name] for name in kept if name in result}, phases=phases,
                                          verdict="STOP", finished_utc=utc_now(),
                                          readings="withheld: the scoring positions failed their check"))
        raise Stop(f"G0-C: the scored answer positions do not line up with the generated tokens: "
                   f"{json.dumps(result['position_check'])}")
    result.update(phases=phases, verdict="DONE", finished_utc=utc_now())
    write_json(out / "g0c_rows.json", dgr_census.question_rows(records))
    write_json(out / "g0c_examples.json", census_examples(records, ranks, items))
    write_json(out / "g0c.json", result)
    return result


# ----------------------------------------------------------------------------- F3 (section 5)

def f3_run(alpha):
    return f"eval-f3-{alpha:.2f}"


def f3_model(config, out, alpha):
    """The extrapolated checkpoint of one alpha (5.1), written once."""
    directory = out / "f3"
    model_dir, manifest = directory / f"alpha_{alpha:.2f}", directory / f"alpha_{alpha:.2f}.json"
    if not model_dir.is_dir():
        require_disk(config, f"F3 extrapolation alpha={alpha}")
        done = subprocess.run([config.python, "-B", "-m", "work3.dgr_extrap", "extrapolate", "--init",
                               config.models["INIT"], "--base", config.models["BASE0"], "--alpha", repr(alpha),
                               "--out", str(model_dir), "--result", str(manifest)], cwd=str(REPO),
                              env=child_env(config, cpu_only=True))
        if done.returncode != 0:
            detail = read_json(manifest) if manifest.is_file() else {}
            raise Stop(f"F3 extrapolation alpha={alpha} failed: {json.dumps(detail)[:600]}")
    return str(model_dir)


def f3_fillers(config, out, running, val_batch):
    """F3 evaluations for the lanes that `running` evaluations leave free. They are recorded as finished runs and read
    by the F3 stage only; a checkpoint that cannot be written here is left to that stage."""
    lanes = tool_state(out).get("tool") == "verl" and val_batch == VAL_BATCH_OFFICIAL
    profile = usable_profile(config) if lanes else None
    free = profile["lanes"] - config.lane_failures - running if profile else 0
    specs = []
    for alpha in F3_ALPHAS:
        name = f3_run(alpha)
        if len(specs) < free and unfinished(config, [(name, str(out / "f3" / f"alpha_{alpha:.2f}"))]):
            try:
                specs.append((name, f3_model(config, out, alpha)))
            except Stop as error:
                say(event="filler_skipped", run=name, reason=str(error)[:300])
                break
    return specs


def stage_f3(config, out, test, panels, r0, val_batch):
    stage_f3_selfcheck(config, out)
    specs = [(f3_run(alpha), f3_model(config, out, alpha)) for alpha in F3_ALPHAS]
    fillers = [("eval-" + key.lower(), config.models[key]) for key in FILLER_REFERENCES]
    found = evaluations(config, specs, val_batch, test, panels, fillers=fillers)
    runs = {alpha: found[f3_run(alpha)] for alpha in F3_ALPHAS}
    decision = dgr_stats.f3_decision({alpha: run["em"] for alpha, run in runs.items()}, r0, panels["S"])
    result = {"verdict": decision["verdict"], "decision": decision,
              "runs": {f"{alpha:.2f}": strip(run) for alpha, run in runs.items()}}
    write_json(out / "f3.json", result)
    return result


# ----------------------------------------------------------------------------- G0-B (section 3)

def train_checkpoint(config, name, lr, kl, seed, steps, val_batch):
    """One continued-training run up to its saved last checkpoint (3.1); it does not validate. A run with non-finite
    updates is stopped by the audit before any evaluation of it starts. Returns (run directory, checkpoint)."""
    settings = run_settings(config, name, "train", config.models["INIT"], config.test_files, val_batch, seed=seed,
                            steps=steps, lr=lr, kl=kl, skip_validation=True)
    run_dir = launch_training(config, settings)
    audit_updates(run_dir, steps)
    lines = read_steps(run_dir)
    if len(lines) != steps:
        raise Stop(f"{name}: {len(lines)} steps logged, {steps} expected")
    checkpoint = run_dir / "ckpt" / "actor" / f"global_step_{steps}"
    if not checkpoint.is_dir():
        raise Stop(f"{name}: no checkpoint of step {steps}")
    return run_dir, checkpoint


def train_runs(config, out, specs, steps, val_batch, test, panels):
    """Continued-training runs one after another, then the evaluations of their last checkpoints together, the way
    INIT was evaluated for R0 (val_only of the saved directory, run `<name>-eval`); lanes that stay free take F3
    evaluations. specs: [(run name, learning rate, KL coefficient, seed)]. Returns {run name: summary}."""
    trained = {name: train_checkpoint(config, name, lr, kl, seed, steps, val_batch) for name, lr, kl, seed in specs}
    models = [(name + "-eval", str(checkpoint)) for name, (_, checkpoint) in trained.items()]
    missing = unfinished(config, models, val_batch)
    found = evaluations(config, models, val_batch, test, panels,
                        fillers=f3_fillers(config, out, len(missing), val_batch) if missing else ())
    return {name: training_summary(config, name, run_dir, steps, found[name + "-eval"])
            for name, (run_dir, _) in trained.items()}


def training_summary(config, name, run_dir, steps, summary):
    summary["eval_seconds"] = read_json(config.out / "runs" / (name + "-eval") / "run_done.json").get("seconds")
    lines = read_steps(run_dir)
    metrics = read_step_log(run_dir)
    summary.update(train_em=[line["score_mean"] for line in lines],
                   dead_fraction=[line["dead_fraction"] for line in lines],
                   all_right_fraction=[line["all_right_groups"] / line["groups"] if line["groups"] else None
                                       for line in lines],
                   step_seconds=[metrics.get(step, {}).get("timing_s/step") for step in range(1, steps + 1)],
                   pairing=[line.get("questions_sha256") for line in lines[:20]],
                   seconds=read_json(run_dir / "run_done.json")["seconds"])
    return summary


def stage_g0b(config, out, test, panels, *, fallback_source=None):
    dry, g0r = read_json(out / "dryrun.json"), read_json(out / "g0r.json")
    steps, val_batch = dry["steps_rule"]["steps"], g0r["val_batch"]
    r0 = read_json(out / "runs" / g0r["r0_run"] / "run.json")
    r0_m6 = r0["S"]["M6"]
    result = {"steps": steps, "val_batch": val_batch, "r0_run": g0r["r0_run"], "r0_m6_S": r0_m6, "configs": []}
    runs = {}
    result_path = out / "g0b.json"
    configs = (("", "normal"), ("f", "fallback"))
    if fallback_source is not None:
        result_path = out / "g0b_fallback.json"
        result["fallback_source"] = fallback_source
        configs = configs[1:]  # the normal arm stopped before it could produce a score
    for tag, label in configs:
        rates, runs, collapse, b0_collapsed, skipped = LR[label], {}, {}, False, []
        for arm, seeds in (("B0", SEEDS_B0), ("B1", SEEDS_B1)):
            if b0_collapsed:  # 3.4: B0 alone sends the whole configuration down
                skipped = [f"{arm}-s{seed}" for seed in seeds]
                break
            names = {seed: f"train-{arm.lower()}{tag}-s{seed}" for seed in seeds}
            found = train_runs(config, out, [(names[seed], rates[arm], rates["kl"], seed) for seed in seeds], steps,
                               val_batch, test, panels)
            for seed in seeds:
                run = runs[(arm, seed)] = found[names[seed]]
                collapse[f"{arm}-s{seed}"] = dgr_stats.collapsed(run["S"]["M6"], r0_m6, run["train_em"])
            b0_collapsed = any(collapse[f"B0-s{seed}"]["collapsed"] for seed in SEEDS_B0)
        result["configs"].append({"config": label, "rates": rates, "collapse": collapse, "b0_collapsed": b0_collapsed,
                                  "skipped": skipped,
                                  "runs": {f"{arm}-s{seed}": strip(run) for (arm, seed), run in runs.items()}})
        if not b0_collapsed:
            break
    else:
        result["verdict"] = "STOP"
        write_json(result_path, result)
        raise Stop("continued training collapsed under both configurations (3.4)")
    final = result["configs"][-1]
    choice = dgr_stats.strong_baseline([runs[("B0", seed)]["S"]["M6"] for seed in SEEDS_B0],
                                       [runs[("B1", seed)]["S"]["M6"] for seed in SEEDS_B1])
    result["strong_baseline"] = choice
    arm = choice["choice"]
    tag = "f" if final["config"] == "fallback" else ""
    if arm == "B1":
        name = f"train-b1{tag}-s{SEED_EXTRA}"
        extra = train_runs(config, out, [(name, final["rates"]["B1"], final["rates"]["kl"], SEED_EXTRA)], steps,
                           val_batch, test, panels)[name]
        runs[("B1", SEED_EXTRA)] = extra
        final["runs"][f"B1-s{SEED_EXTRA}"] = strip(extra)
        final["collapse"][f"B1-s{SEED_EXTRA}"] = dgr_stats.collapsed(extra["S"]["M6"], r0_m6, extra["train_em"])
    seeds = (1, 2, 3)
    plan = dgr_stats.compare([runs[(arm, 1)]["em"]], [runs[(arm, 2)]["em"]], panels["S"])
    result["seed_count"] = dgr_stats.seed_count(plan["se_items"], [runs[(arm, seed)]["S"]["M6"] for seed in seeds])
    result["bstar"] = {"arm": arm, "lr": final["rates"][arm], "kl": final["rates"]["kl"], "config": final["config"],
                       "runs": [f"{arm}-s{seed}" for seed in seeds],
                       "any_collapsed": any(final["collapse"][f"{arm}-s{seed}"]["collapsed"] for seed in seeds)}
    vs_r0 = dgr_stats.compare([runs[(arm, seed)]["em"] for seed in seeds], [em_of(r0)], panels["S"])
    result["bstar_vs_r0"] = {key: vs_r0.get(key) for key in ("kind", "dbar", "se_items", "sigma_hat", "sigma_u",
                                                             "se_u")}
    result["pairing"] = {f"B0-B1-s{seed}": runs[("B0", seed)]["pairing"] == runs[("B1", seed)]["pairing"]
                         for seed in SEEDS_B1}
    result["pairing"]["B0-s1-vs-s2-differ"] = runs[("B0", 1)]["pairing"] != runs[("B0", 2)]["pairing"]
    result["verdict"] = "UNDERPOWERED" if result["seed_count"]["underpowered"] else "DONE"
    write_json(result_path, result)
    return result


# ----------------------------------------------------------------------------- bundle

def git_head():
    try:
        done = subprocess.run(["git", "--no-optional-locks", "-c", "safe.directory=*", "-C", str(REPO), "rev-parse",
                               "HEAD"], capture_output=True, text=True, timeout=30)
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def bundle(out, experiment, verdict, reason, names, runs=()):
    """The pure-ASCII return bundle: the named result files, and per run its summary, settings, steps, timing and the
    tail of its log."""
    sections = []
    for name in names:
        if (out / name).is_file():
            sections.append((name.replace("/", "_"), (out / name).read_bytes()))
    for name in runs:
        run_dir = out / "runs" / name
        for part in ("run.json", "run_done.json", "events.jsonl", "fit_done.json", "log_scan.json", "keepalive.json",
                     "profile_failed.json", "timing.json", "worker_tail.txt"):
            if (run_dir / part).is_file():
                sections.append((f"{name}_{part}", (run_dir / part).read_bytes()))
        steps = read_steps(run_dir)
        if steps:
            sections.append((f"{name}_steps.json", dump([compact_step(line) for line in steps]).encode("ascii")))
        tail = ascii_tail(run_dir / "train.log",
                          LOG_TAIL if (run_dir / "run_done.json").is_file() else LOG_TAIL_UNFINISHED)
        if tail is not None:
            sections.append((f"{name}_train_log_tail.txt", tail.encode("ascii")))
    fingerprint, _ = code_fingerprint(REPO, CODE_FILES)
    reason = (reason or "none")[:300].replace("\n", " ").encode("ascii", "backslashreplace").decode("ascii")
    header = {"experiment": experiment, "verdict": verdict, "reason": reason,
              "head": git_head(), "fingerprint": fingerprint, "protocol": PROTOCOL_VERSION,
              "protocol_sha256": PROTOCOL_SHA256}
    data = build(header, sections)
    directory = out / ("bundle_" + experiment)
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("return_bundle*.txt"):
        old.unlink()
    parts = split(data)
    names_written = part_names(len(parts))
    for name, part in zip(names_written, parts):
        (directory / name).write_bytes(part)
    return [str(directory / name) for name in names_written], all(len(part) <= PART_MAX for part in parts)


def run_names(out, prefixes):
    if not (out / "runs").is_dir():
        return []
    return sorted(item.name for item in (out / "runs").iterdir()
                  if item.is_dir() and ".failed-" not in item.name and item.name.startswith(prefixes))


def finish(out, experiment, verdict, reason, stages, names, prefixes):
    summary = {"experiment": experiment, "verdict": verdict, "reason": reason, "stages": stages,
               "protocol": PROTOCOL_VERSION, "finished_utc": utc_now()}
    write_json(out / f"{experiment}.json", summary)
    files, within = bundle(out, experiment, verdict, reason, [f"{experiment}.json"] + list(names),
                           run_names(out, prefixes))
    summary.update(bundle=files, bundle_parts_within_limit=within)
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return EXIT_PASS if verdict == "PASS" and within else EXIT_STOP


def guarded(function):
    try:
        return "PASS", None, function()
    except Stop as error:
        return "STOP", str(error), None
    except Exception as error:  # unexpected: reported with the trace
        return "FAIL", f"{type(error).__name__}: {error} | {traceback.format_exc()[-1200:]}", None


# ----------------------------------------------------------------------------- commands

def run_g0a_selftest(config):
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    stages = {}
    # A changed fingerprint requires a new selftest. Preserve the pre-adjudication return in place.
    experiment = "dgr_g0a_selftest_fallback" if normal_training_stop(out) else "dgr_g0a_selftest"

    def body():
        passed, checks = selftest()
        stages["offline"] = "PASS" if passed else {key: value for key, value in checks.items() if not value}
        if not passed:
            raise Stop(f"offline selftest failed: {stages['offline']}")
        env = check_environment(config, out, "selftest")
        stages["env"] = {"probe": env["probe"]["verdict"], "blobs_differ": env["probe"]["blobs_differ"],
                         "blobs_unreviewed": env["probe"]["blobs_unreviewed"], "disk": env["disk"],
                         "retriever": env["retriever"]["health"].get("first_title")}
        test, _, smoke = build_panels(config, out)
        stages["panels"] = {"rows": test["rows"], "duplicates": test["duplicates"], "smoke": smoke["rows"]}
        template = stage_template(config, out)
        stages["template"] = {"verdict": template["verdict"], "test_rows": template["test"]["rows"],
                              "train_rows": template["train"]["rows"], "chat_samples": template["chat"]["samples"]}
        stages["smoke"] = stage_smoke(config, out, smoke)
        check = stage_f3_selfcheck(config, out)
        stages["f3_selfcheck"] = {"pass": check["pass"], "tensors": check["tensors"]}
        fingerprint, _ = code_fingerprint(REPO, CODE_FILES)

        def record(census):
            write_json(out / "selftest.json", {"verdict": "PASS", "fingerprint": fingerprint, "census": census,
                                               "stages": stages, "finished_utc": utc_now()})

        # G0-R, the dry run, F3 and run B depend on nothing below: they may run even when the census sample stops
        stages["core"] = "PASS"
        record(False)
        census = stage_census_smoke(config, out, test, smoke)
        stages["g0c_smoke"] = {name: census[name] for name in ("questions", "flips", "same_answer", "same_length",
                                                               "position_check", "teacher_rows")}
        stages["g0c_smoke"]["evaluation"] = {name: census["evaluation"][name] for name in (
            "identical", "different", "em_different", "seconds")}
        record(True)

    verdict, reason, _ = guarded(body)
    return finish(out, experiment, verdict, reason, stages,
                  ["env/env_selftest.json", "env/probe_selftest.json", "panels/summary.json", "template.json",
                   "smoke.json", "g0c/smoke.json", "g0c/worker_tail.txt", "f3/selfcheck.json", "gpu_wait.json"],
                  ("smoke-",))


def require_selftest(out, census=False):
    """The selftest passed with this code; census=True: its G0-C sample too, which only G0-C needs."""
    path = out / "selftest.json"
    record = read_json(path) if path.is_file() else {}
    if record.get("verdict") != "PASS":
        raise Stop("run the selftest first (run_g0a.sh --selftest) in this output directory")
    fingerprint, _ = code_fingerprint(REPO, CODE_FILES)
    if record.get("fingerprint") != fingerprint:
        raise Stop("the code changed since the selftest passed; run the selftest again")
    if census and not record.get("census"):
        raise Stop("G0-C: its sample in the selftest (run_g0a.sh --selftest) did not pass with this code")


def run_g0a(config):
    """Run A in the order of section 8. Run B needs only the dry run of it: `--skip f3` ends this call after G0-C,
    so that run B can come before F3; a later call without it finds G0-C done and runs F3, then the reference
    checkpoints of G0-R (reported only; `--skip refs` leaves them to one more call, so that F3 is returned first)."""
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    stages = {}
    skip = tuple(getattr(config, "skip", ()) or ())

    def body():
        require_selftest(out)
        check_environment(config, out, "g0a")
        test, panels, _ = build_panels(config, out)
        with staged(out, "g0r"):
            g0r = stage_g0r(config, out, test, panels)
        tool = g0r["tool"]
        stages["g0r"] = {"tool": tool["tool"], "r0_run": g0r["r0_run"], "r0_m6_S": g0r["r0"]["S"]["M6"],
                         "sampler_rejected": tool.get("sampler_rejected"),
                         "path": {key: (tool.get("path") or {}).get(key) for key in ("phi", "em_difference",
                                                                                     "consistent")},
                         "repeat_phi": (tool.get("repeat") or {}).get("phi"),
                         "profile": (g0r.get("profile") or {}).get("accepted"),
                         "p0_reproduction": g0r["reproduction"]["verdict"],
                         "published": {key: {"class": row["class"], "delta_m7": round(row["delta_m7"], 4)}
                                       for key, row in g0r["reproduction"].get("rows", {}).items()},
                         "repeated_questions_same_response_pct": {
                             key: (facts or {}).get("same_response_pct") for key, facts in g0r["decoding"].items()}}
        with staged(out, "dryrun"):
            dry = stage_dryrun(config, out, g0r["val_batch"])
        stages["dryrun"] = {"tau": dry["tau"], "level": dry["level"], "steps": dry["steps_rule"]["steps"],
                            "pi_dead": dry["pi_dead_train"],
                            "premise_pi_dead": dry["premise_pi_dead"]}
        require_selftest(out, census=True)
        with staged(out, "g0c"):
            census = stage_g0c(config, out, test, g0r, dry)
        stages["g0c"] = {"route": census["route"], "phi": census["path"]["phi"], "premises": census["premises"],
                         "U_QTA": census["bounds"]["U_QTA"], "U_DGA": census["bounds"]["U_DGA"],
                         "teacher_auc": census["teacher"]["auc"],
                         "teacher_negative": census["teacher"]["read_dead_negative"]}
        if "f3" in skip:
            stages["f3"] = stages["refs"] = "left to a later call (--skip f3)"
            return
        r0 = read_json(out / "runs" / g0r["r0_run"] / "run.json")
        with staged(out, "f3"):
            f3 = stage_f3(config, out, test, panels, em_of(r0), g0r["val_batch"])
        stages["f3"] = {"verdict": f3["verdict"], "alpha_star": f3["decision"]["alpha_star"]}
        if "refs" in skip:
            stages["refs"] = "left to a later call (--skip refs)"
            return
        with staged(out, "refs"):
            refs = stage_refs(config, out, test, panels, g0r["val_batch"])
        stages["refs"] = {key: round(run["ALL"]["M7"], 4) for key, run in refs["references"].items()}

    verdict, reason, _ = guarded(body)
    return finish(out, "dgr_g0a", verdict, reason, stages,
                  ["env/env_g0a.json", "env/probe_g0a.json", "panels/summary.json", "template.json", "g0r.json",
                   TOOL_FILE, PROFILE_FILE, LEVEL_FILE, TIMELINE_FILE, "dryrun.json", "g0c.json", "g0c_rows.json",
                   "g0c_examples.json",
                   "g0c/worker_tail.txt", "f3/selfcheck.json", "f3.json", "refs.json", "gpu_wait.json"],
                  ("eval-", "probe-", "dryrun-", "census-"))


FALLBACK_SOURCE = "g0b_fallback_source.json"
FALLBACK_RUNS = ("train-b0f-", "train-b1f-")


def normal_training_stop(out):
    path = out / "dgr_g0b.json"
    if not path.is_file():
        return False
    reason = read_json(path).get("reason") or ""
    return reason.startswith("train-") and ": non-finite updates were skipped " in reason


def b0_diagnostics(out):
    """Only optimizer diagnostics, never model outputs, evaluation rows or text from the console."""
    metrics = FINITE_METRICS + (SKIPPED_METRIC, "actor/ppo_kl", "actor/pg_clipfrac")
    diagnostics = {}
    for seed in SEEDS_B0:
        run = out / "runs" / f"train-b0-s{seed}"
        if not run.is_dir():
            continue
        try:
            logged = read_step_log(run) if (run / "train.log").is_file() else {}
            gaps = {item["step"]: item.get("logprob_absdiff_mean") for item in read_steps(run)}
            rows = {}
            for step in range(90, 101):
                values = {k: logged[step][k] for k in metrics if k in logged.get(step, {})}
                if isinstance(gaps.get(step), (int, float)):
                    values["logprob_absdiff_mean"] = gaps[step]
                rows[str(step)] = {k: v if math.isfinite(v) else repr(v) for k, v in values.items()}
            diagnostics[run.name] = rows
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            diagnostics[run.name] = "unavailable"
    return diagnostics


def original_stop_bundle(out, run):
    """Check the original return in place. In particular, do not call finish() or scan_run() on the source."""
    directory = out / "bundle_dgr_g0b"
    count = len(list(directory.glob("return_bundle*.txt")))
    if not count:
        raise Stop("missing original bundle_dgr_g0b")
    parts = [(directory / name).read_text(encoding="ascii") for name in part_names(count)]
    data = join(parts) if count > 1 else parts[0].encode("ascii")
    header, sections = parse(data.decode("ascii"))
    if (header.get("experiment") != "dgr_g0b" or header.get("verdict") != "STOP" or
            header.get("protocol") != PROTOCOL_VERSION or header.get("protocol_sha256") != PROTOCOL_SHA256 or
            header.get("sections") != [s["path"] for s in sections] or
            not all(s["sha256_ok"] and s["canonical_ok"] and len(s["content"]) == s["bytes"] for s in sections)):
        raise Stop("original G0-B bundle: wrong experiment, protocol, verdict or section checksums")
    kept = {s["path"]: s["content"] for s in sections}
    for path in (out / "dgr_g0b.json", out / TOOL_FILE, run / "log_scan.json"):
        key = path.name if path.parent == out else run.name + "_" + path.name
        if kept.get(key) != path.read_bytes():
            raise Stop(f"original G0-B bundle does not match {key}")
    return hashlib.sha256(data).hexdigest()


def fallback_evidence(config):
    """Read-only admission for the one adjudicated non-finite B0 branch (decision of 2026-12-22, section 3.4)."""
    out = config.out
    summary = read_json(out / "dgr_g0b.json")
    match = re.match(r"^train-b0-s([123]): non-finite updates were skipped ", summary.get("reason") or "")
    if (not match or summary.get("experiment") != "dgr_g0b" or summary.get("protocol") != PROTOCOL_VERSION or
            summary.get("verdict") != "STOP" or summary.get("stages") != {} or (out / "g0b.json").exists()):
        raise Stop("expected the original normal B0 non-finite STOP without a G0-B reading")
    seed = int(match.group(1))
    name = f"train-b0-s{seed}"
    run = out / "runs" / name
    if (run / "run_done.json").exists() or (run / "run.json").exists() or run.with_name(name + "-eval").exists():
        raise Stop(f"{name}: conflicting completion or evaluation record")
    digest = original_stop_bundle(out, run)
    dry, g0r = read_json(out / "dryrun.json"), read_json(out / "g0r.json")
    if (dry["steps_rule"]["steps"] != 200 or dry.get("weights_equal_init") is not True or
            config.n_gpus != 4 or protocol_digest() != PROTOCOL_SHA256):
        raise Stop("fallback requires the frozen protocol, four GPUs and the unchanged INIT dry run with T=200")
    tool = chosen_tool(config)
    r0_name = R0_RUNS[tool]
    r0_path = out / "runs" / r0_name / "run.json"
    r0 = read_json(r0_path)
    if (g0r.get("verdict") != "DONE" or g0r["tool"] != tool_state(out) or g0r["tool"]["r0_run"] != r0_name
            or g0r["val_batch"] != VAL_BATCH_OFFICIAL or g0r["r0_run"] != r0_name or r0["run"] != r0_name
            or r0["S"] != g0r["r0"]["S"] or not r0["order_check"] or not r0["metric_check"]
            or not math.isfinite(r0["S"]["M6"]) or not r0["em_bitmap"] or not r0["rows"]):
        raise Stop("the selected tool, G0-R and R0 must agree")
    settings = read_json(run / "settings.json")
    expected = run_settings(config, name, "train", config.models["INIT"], config.test_files, VAL_BATCH_OFFICIAL,
                            seed=seed, steps=200, lr=LR["normal"]["B0"], kl=LR["normal"]["kl"], skip_validation=True)
    if not any(settings == leveled(expected, level) for level in TRAIN_LEVELS):
        raise Stop(f"{name}: expected the original normal B0 settings (seed, INIT, LR, KL, T, paths and engineering)")
    recorded = read_json(run / "log_scan.json")
    with (run / "train.log").open(encoding="utf-8", errors="replace") as stream:
        scan = scan_updates(stream, 200)
    if (not scan["nonfinite"] or recorded.get("nonfinite") is not True or
            any(scan[k] != recorded[k] for k in ("steps_expected", "guard_lines", "metric_hits", "metric_hit_count"))):
        raise Stop(f"{name}: train.log does not confirm the recorded non-finite updates")
    return {"protocol": PROTOCOL_VERSION, "run": name, "decision": "B0_NONFINITE_AS_COLLAPSE",
            "bundle_sha256": digest, "log_sha256": sha256_file(run / "train.log"),
            "settings_sha256": sha256_file(run / "settings.json"), "dryrun_sha256": sha256_file(out / "dryrun.json"),
            "r0_sha256": sha256_file(r0_path), "r0_run": r0_name, "tool": tool, "steps": 200,
            "guard_lines": scan["guard_lines"], "metric_hits": scan["metric_hits"]}


def check_g0b_restart(config, fallback):
    out = config.out
    source = out / FALLBACK_SOURCE
    if not fallback:
        if source.exists() or normal_training_stop(out):
            raise Stop("previous training non-finite STOP or fallback admission: keep the original G0-B return; "
                       "do not restart normal training")
        return None
    evidence = fallback_evidence(config)
    if source.exists():
        if read_json(source) != evidence:
            raise Stop("fallback source changed since admission; preserve both attempts")
    elif run_names(out, FALLBACK_RUNS) or (out / "g0b_fallback.json").exists():
        raise Stop("existing fallback runs without their source record")
    previous = out / "dgr_g0b_fallback.json"
    if previous.is_file():
        record = read_json(previous)
        reason = record.get("reason") or ""
        if record["verdict"] == "STOP" and ("non-finite updates were skipped" in reason or
                                            "collapsed under both configurations" in reason):
            raise Stop("terminal fallback STOP; preserve the return and do not rerun: " + reason)
    for name in run_names(out, FALLBACK_RUNS):
        run = out / "runs" / name
        if run.is_symlink():
            raise Stop(f"{name}: expected a separate fallback directory")
        if (run / "log_scan.json").is_file():
            refuse_nonfinite(run, read_json(run / "log_scan.json"))
    return evidence


def run_g0b(config):
    out = config.out
    stages = {}
    check_only = getattr(config, "check_b0_fallback", False)
    fallback = check_only or getattr(config, "resume_b0_fallback", False)
    label = "g0b_fallback" if fallback else "g0b"
    try:
        evidence = check_g0b_restart(config, fallback)
    except (Stop, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        # Never replace an earlier STOP (including a terminal failure in the fallback arm).
        say(experiment="dgr_" + label, verdict="STOP", reason=f"G0-B admission: {error}")
        return EXIT_STOP
    if check_only:
        say(experiment="dgr_g0b_fallback_check", verdict="PASS", source=evidence,
            diagnostics_90_100=b0_diagnostics(out))
        return EXIT_PASS

    def body():
        require_selftest(out, census=fallback and standard_tool(out) == "sampler")
        for name in ("g0r.json", "dryrun.json"):
            if not (out / name).is_file():
                raise Stop(f"{name} is missing: run A (run_g0a.sh) first")
        if read_json(out / "g0r.json").get("verdict") != "DONE":  # one that stopped, left by an earlier call
            raise Stop("g0r.json is not a finished G0-R: run A (run_g0a.sh) first")
        chosen_tool(config)
        audit_updates(out / "runs" / "dryrun-init", DRYRUN_STEPS)  # it may have run before this check existed
        check_environment(config, out, label)
        test, panels, _ = build_panels(config, out)
        if fallback and not (out / FALLBACK_SOURCE).exists():
            write_json(out / FALLBACK_SOURCE, evidence)
        with staged(out, label):
            result = stage_g0b(config, out, test, panels, fallback_source=evidence)
        stages.update(g0b=result["verdict"], bstar=result["bstar"], seeds=result["seed_count"]["seeds"])

    verdict, reason, _ = guarded(body)
    names = [f"env/env_{label}.json", "runs/dryrun-init/log_scan.json", label + ".json", TOOL_FILE,
             PROFILE_FILE, LEVEL_FILE, TIMELINE_FILE, "gpu_wait.json"]
    if fallback:
        names.append(FALLBACK_SOURCE)
    return finish(out, "dgr_" + label, verdict, reason, stages, names, FALLBACK_RUNS if fallback else ("train-",))


# ----------------------------------------------------------------------------- offline selftest

class _Tensor:
    """List-backed stand-in for the parts of the tensor API the hooks use on non-torch values."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def tolist(self):
        return [list(row) for row in self.rows]


class _Data:
    def __init__(self, batch, non_tensor):
        self.batch, self.non_tensor_batch = batch, non_tensor


class _Tokenizer:
    def batch_decode(self, rows):
        return ["".join(chr(token) for token in row) for row in rows]


def _codes(text, width):
    values = [ord(char) for char in text][:width]
    keep = min(len(text), width)
    return values + [0] * (width - len(values)), [1] * keep + [0] * (width - keep)


def selftest():
    """Offline checks of the pieces every factory stage depends on."""
    from work3 import dgr_extrap, dgr_train, dgr_verl

    checks = {}
    checks["protocol_sha256"] = protocol_digest() == PROTOCOL_SHA256
    checks["f_factors"] = [round(dgr_stats.f_factor(count), 3) for count in (3, 5, 8)] == [2.117, 1.558, 1.353]
    stats = dgr_stats.compare([[1, 0, 1, 1]], [[0, 0, 1, 0]], {"a": [0, 1], "b": [2, 3]}, sources=("a", "b"))
    checks["deterministic_pair"] = abs(stats["dbar"] - 50.0) < 1e-9 and abs(stats["se_items"] - 35.355339) < 1e-5
    checks["step_rule"] = dgr_stats.step_rule(110.0)["steps"] == 150 and dgr_stats.step_rule(250.0)["steps"] == 100
    rows = []
    for source in dgr_stats.SOURCES7:
        rows += [(source, f"question {source} {position}", position) for position in range(800)]
    rows.append(("nq", "question nq 5", 800))
    test = dgr_panels.test_panels(rows, expected_rows=None)
    halves = {half: dgr_panels.half_panel(test, half) for half in ("S", "C", "ALL")}
    size = {half: sum(len(value) for value in panel.values()) for half, panel in halves.items()}
    checks["panels"] = test["duplicates"] == 1 and len(test["ssub_rows"]) == 2100 and len(test["smoke_rows"]) == 256
    checks["halves_partition"] = size["S"] + size["C"] == size["ALL"] == len(rows) - 1
    settings = {"run": "x", "mode": "train", "run_dir": "/tmp/x", "model": "/m", "train_files": "/t",
                "val_files": "/v", "val_batch_size": 256, "steps": 150, "lr": 1e-6, "kl_coef": 0.001,
                "retriever_url": "http://h/r"}
    overrides = dict(item.split("=", 1) for item in dgr_train.compose(settings))
    total = int(overrides["trainer.total_training_steps"])
    warm = int(float(overrides["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"]) * total)
    checks["overrides_train"] = total == 151 and warm == 10 and overrides["trainer.save_freq"] == "150" and \
        overrides["max_turns"] == "4" and overrides["retriever.topk"] == "3" and \
        overrides["+trainer.val_before_train"] == "false"
    dry = dict(item.split("=", 1) for item in dgr_train.compose(dict(settings, mode="dryrun", steps=16)))
    checks["overrides_dryrun"] = dry["actor_rollout_ref.actor.optim.lr"] == "0.0" and \
        dry["trainer.total_training_steps"] == "17" and dry["trainer.save_freq"] == "16"
    with tempfile.TemporaryDirectory(prefix="dgr-selftest-") as scratch:
        width = 48
        texts = ["<answer>a</answer>", "<answer>b</answer>", "x", "<search>q</search><answer>c</answer>"]
        responses, masks = [], []
        for text in texts:
            codes, mask = _codes(text, width)
            responses.append(codes)
            masks.append([1, 1] + mask)
        scores = [[0.0] * width for _ in texts]
        scores[0][3] = 1.0
        batch = {"responses": _Tensor(responses), "attention_mask": _Tensor(masks),
                 "prompts": _Tensor([[7, 8]] * len(texts)), "token_level_scores": _Tensor(scores),
                 "old_log_probs": _Tensor([[0.5] * width for _ in texts]),
                 "ref_log_prob": _Tensor([[0.25] * width for _ in texts])}
        log = os.path.join(scratch, "steps.jsonl")
        hook = dgr_verl.AdvantageHook(lambda value, *a, **k: value, log, n_agent=2)
        hook(_Data(batch, {"uid": ["u1", "u1", "u2", "u2"]}))
        line = json.loads(Path(log).read_text(encoding="ascii"))
        checks["advantage_hook"] = line["dead_groups"] == 1 and line["live_groups"] == 1 and \
            abs(line["logprob_absdiff_mean"] - 0.25) < 1e-12 and line["questions"] == 1
        recorder = dgr_verl.ValRecorder(lambda value: _Tensor(scores), _Tokenizer(), scratch)
        recorder.begin()
        recorder(_Data(batch, {"data_source": ["nq", "nq", "popqa", "popqa"], "index": [0, 1, 0, 1]}))
        result = recorder.end({"val/test_score/nq": 0.5, "val/test_score/popqa": 0.0})
        records = [json.loads(item) for item in Path(result["path"]).read_text(encoding="ascii").splitlines()]
        checks["val_recorder"] = result["consistent"] and [record["answer"] for record in records] == \
            ["a", "b", None, "c"] and records[3]["searches"] == 1 and [r["em"] for r in records] == [1, 0, 0, 0]
        recorder.begin()
        recorder(_Data(batch, {"data_source": ["nq", "nq", "popqa", "popqa"], "index": [0, 1, 0, 1]}))
        checks["val_recorder_mismatch"] = not recorder.end({"val/test_score/nq": 0.75})["consistent"]
    checks["extrap_exact_ends"] = all(dgr_extrap.value_at(t0, t1, 1.0) == t1 and dgr_extrap.value_at(t0, t1, 0.0) == t0
                                      for t0, t1 in ((0.1, 0.7), (-3.3e-3, 2.9e-2), (1e-8, -5.0)))
    pairs, problems = dgr_extrap.plan({"lm_head.weight": [4, 2], "model.embed_tokens.weight": [4, 2]},
                                      {"model.embed_tokens.weight": [4, 2]}, base_tied=True)
    checks["extrap_tied_mapping"] = not problems and dict(pairs)["lm_head.weight"] == "model.embed_tokens.weight"
    header, sections = parse(build({"experiment": "selftest"}, [("a.json", b'{"x": 1}\n')]).decode("ascii"))
    checks["bundle_roundtrip"] = header["experiment"] == "selftest" and sections[0]["ok"]
    checks["step_log_parse"] = parse_step_log("step:3 - timing_s/step:101.500 - actor/kl_loss:0.000\n")[3][
        "timing_s/step"] == 101.5
    good = " - ".join(f"{name}:0.010" for name in FINITE_METRICS)
    prefix = "\x1b[36m(dgr_task pid=41)\x1b[0m "
    clean = [f"{prefix}step:{step} - {good} - {SKIPPED_METRIC}:0.000\n" for step in (1, 2)]
    other_rank = "(WorkerDict pid=43) [dp_actor] non-finite grad_norm (nan), skipping optimizer step\n"
    scans = {"clean": scan_updates(clean, 2), "upstream": scan_updates([f"step:1 - {good}\n"], 1),
             "other_rank": scan_updates(clean + [other_rank], 2),
             "skipped": scan_updates([clean[0], clean[1].replace(":0.000", ":0.100")], 2),
             "nan": scan_updates([clean[0], clean[1].replace("grad_norm:0.010", "grad_norm:nan")], 2),
             "blind": scan_updates(clean[:1], 2)}
    checks["nonfinite_scan"] = {key: scan["nonfinite"] for key, scan in scans.items()} == {
        "clean": False, "upstream": False, "other_rank": True, "skipped": True, "nan": True, "blind": False}
    checks["nonfinite_scan_blind"] = [scans[key]["steps_missing"] for key in ("clean", "upstream", "blind")] == \
        [[], [], [2]]
    held = withhold_validation("a\n(\"Final validation metrics: {'val/test_score/nq': 0.4, \"\n ' 0.5}')\nb\n")
    checks["validation_withheld"] = held == f"a\n{WITHHELD}\nb\n"
    checks["keepalive_seen"] = keepalive_processes([
        {"pid": 1, "args": ["/e/bin/python3", "-m", "verl.trainer.main_ppo", "x=1"]},
        {"pid": 2, "args": ["bash", "/o/train_grpo_keep_latest.sh"]},
        {"pid": 3, "args": ["/e/bin/python3", "-B", "-m", "work3.dgr_train", "run"]},
        {"pid": 4, "args": ["tail", "-n", "5", "/o/train_grpo_keep_latest.sh"]}]) == [1, 2]
    with tempfile.TemporaryDirectory(prefix="dgr-selftest-") as scratch:
        for name, data in (("a.py", b"a\n"), ("b.py", b"reviewed\n")):
            Path(scratch, name).write_bytes(data)
        blob = dgr_train.blob_sha1
        reference = Path(scratch, "reference.json")
        reference.write_text(json.dumps({"commit": "c", "key_files": [], "files": {
            "a.py": {"blob": blob(b"a\n")}, "b.py": {"blob": blob(b"upstream\n")}}}), encoding="ascii")
        reviewed = compare_blobs(scratch, reference, {"b.py": blob(b"reviewed\n")})
        Path(scratch, "a.py").write_bytes(b"drifted\n")
        drifted = compare_blobs(scratch, reference, {"b.py": blob(b"reviewed\n")})
        checks["tree_reviewed"] = reviewed["reviewed"] and reviewed["differ"] == ["b.py"] and \
            not drifted["reviewed"] and drifted["unreviewed"] == ["a.py"]
    saved = os.environ.get("INIT_GLOBAL_STEP")
    os.environ["INIT_GLOBAL_STEP"] = "50"
    try:
        checks["start_step_cleared"] = "INIT_GLOBAL_STEP" not in child_env(argparse.Namespace(sr1_root="/r"))
    finally:
        os.environ.pop("INIT_GLOBAL_STEP") if saved is None else os.environ.update(INIT_GLOBAL_STEP=saved)
    table = [{"pid": 7, "args": ["python", "search_r1/search/retrieval_server.py", "--index_path", "/w/e5_Flat.index",
                                 "--corpus_path", "/w/wiki-18.jsonl", "--topk", "3", "--retriever_name", "e5",
                                 "--retriever_model", "/w/e5-base-v2/", "--faiss_gpu"], "cwd": "/r"},
             {"pid": 9, "args": ["python", "train.py"], "cwd": "/r"}]
    found = retriever_processes(table)
    gpus = {"gpus": [{"index": 0, "processes": [{"pid": 7}, {"pid": 9}]}]}
    checks["gpu_gate"] = found[0]["matches"] and [row["pid"] for row in busy_gpus(gpus, table)] == [9]
    checks.update(selftest_v11())
    checks.update(selftest_v12())
    checks.update(selftest_census())
    return all(checks.values()), checks


def selftest_v11():
    """The parts added by protocol v1.1: the post-hoc record of section 2, the template check of 1.2 and the
    equivalent evaluation profile."""
    from work3 import dgr_verl
    from work3.rspo_text import TEMPLATE

    checks = {}
    record = dgr_stats.reproduction(dgr_stats.PUBLISHED_ROWS["B"]["rates"])
    checks["published_rows"] = record["verdict"] == "posthoc" and record["rows"]["B"]["class"] == "reproduced" and \
        record["rows"]["A"]["class"] == "measured" and dgr_stats.PUBLISHED_MAIN == "A"
    good = [{"content": TEMPLATE.format(question="who?"), "role": "user"}]
    prompts = [good, [{"content": "Question: who?\n", "role": "user"}], good + good,
               [{"content": TEMPLATE.format(question=""), "role": "user"}], [dict(good[0], role="system")]]
    checks["template_report"] = dgr_panels.template_report([good] * 3, TEMPLATE)["ok"] and \
        dgr_panels.template_report(prompts, TEMPLATE)["bad"] == 4 and not dgr_panels.template_report([], TEMPLATE)["ok"]
    whole = [{"pos": row, "source": "nq", "index": row, "em": row % 2, "answer": "a", "searches": 1,
              "response_tokens": 9} for row in range(6)]
    changed = [dict(record, answer="b") if record["pos"] == 3 else record for record in whole]
    checks["records_equal"] = dgr_lanes.records_equal(whole, list(whole))["identical"] and \
        dgr_lanes.records_equal(whole, changed)["different"] == 1 and \
        not dgr_lanes.records_equal(whole, whole[:-1])["identical"]
    needed = cache_needed(4)  # 64 sequences of 4596 tokens on every GPU
    checks["cache_blocks"] = (needed, MAX_TOKENS, dgr_lanes.blocks_for(needed)) == (18496, 4596, 19057) and \
        dgr_lanes.blocks_enough(19057, needed) and not dgr_lanes.blocks_enough(18681, needed) and \
        not dgr_lanes.blocks_enough(None, needed) and \
        dgr_lanes.parse_blocks(["(WorkerDict pid=7) INFO spmd_gpu_executor.py:140] # GPU blocks: 20110, "
                                "# CPU blocks: 0\n", "x # GPU blocks: 20100, # CPU blocks: 0\n"]) == 20100 and \
        dgr_lanes.parse_blocks(["nothing"]) is None
    checks["profile_search"] = profile_search_check(needed)
    settings = {"run": "x", "mode": "train", "engineering": {"gpu_memory_utilization": 0.55}}
    checks["train_levels"] = leveled(settings, "official") is settings and \
        leveled(settings, "light")["engineering"] == settings["engineering"] and \
        leveled(settings, "resident")["engineering"]["param_offload"] is False and "fast" not in settings
    greedy = [{"answer": answer, "searches": 1, "response_tokens": 9} for answer in "abab"]
    checks["repeat_agreement"] = dgr_lanes.repeat_agreement(greedy, [[0, 2], [0, 1]])["same_answer_pct"] == 50.0 and \
        dgr_panels.repeats([("nq", "q", 0), ("nq", "p", 1), ("nq", "q", 2)]) == [[0, 2]]
    ticks = iter(range(100))
    seen = iter([False, False, True])
    waited = dgr_verl.wait_for_gate("/gate", limit=50, clock=lambda: next(ticks), sleep=lambda _: None,
                                    exists=lambda _: next(seen))
    checks["start_gate"] = waited > 0 and dgr_lanes.has_event(['{"event": "ready", "time": 1.0}\n']) and \
        not dgr_lanes.has_event(['{"event": "ready", "time"'])
    return checks


def selftest_v12():
    """The parts added by protocol v1.2: the greedy switch of the official path, the check of what the engines
    decoded with, and the evaluation record of the sampling module."""
    from work3 import dgr_fast, dgr_train

    class Codec:
        def decode_raw(self, ids):
            return "".join(chr(token) for token in ids)

    checks = {}
    cfg = argparse.Namespace(out=Path("/o"), train_files="/t", n_gpus=4, retriever_url="http://h/r", engineering={})
    plain, greedy = (run_settings(cfg, "x", "eval", "/m", "/v", 256, greedy=flag) for flag in (False, True))
    checks["greedy_settings"] = "greedy" not in plain and greedy == dict(plain, greedy=True)
    base = {"run": "x", "mode": "eval", "run_dir": "/tmp/x", "model": "/m", "train_files": "/t", "val_files": "/v",
            "val_batch_size": 256, "retriever_url": "http://h/r"}
    library = "actor_rollout_ref.model.external_lib=work3.dgr_fast"
    checks["greedy_worker_patch"] = library in dgr_train.compose(dict(base, greedy=True)) and \
        library not in dgr_train.compose(base)
    worker = {"rank": 0, "greedy": True, "used": {"0|1": 5}}
    four = [dict(worker, rank=rank) for rank in range(4)]
    checks["greedy_records"] = dgr_lanes.greedy_problem(four, 4) is None and all(
        dgr_lanes.greedy_problem(records, 4) is not None for records in (
            four[:3], [dict(record, used={"0|1": 4, "1|0.95": 1}) for record in four],
            [dict(record, used={}) for record in four], [dict(record, greedy=False) for record in four]))
    checks["greedy_key"] = dgr_fast.used_key(argparse.Namespace(temperature=0, top_p=1.0)) == \
        dgr_lanes.GREEDY_USED == dgr_fast.GREEDY_USED and dgr_fast.used_key(None) == "absent" and \
        dgr_fast.used_key(argparse.Namespace(temperature=1.0, top_p=0.95)) == "1|0.95"
    text = "<search>q</search><information>d</information><answer> a </answer>"
    record = {"source": "nq", "em": 1, "response_tokens": len(text),
              "segments": [[1, [ord(char) for char in text[:17]]], [0, [ord(char) for char in text[17:]]]]}
    checks["evaluation_row"] = dgr_census.evaluation_row(record, 7, 3, Codec()) == {
        "pos": 7, "source": "nq", "index": 3, "score": 1.0, "em": 1, "answer": "a", "searches": 1,
        "response_tokens": len(text)}
    return checks


def profile_search_check(needed):
    """The order in which candidates are tried: more lanes while they are usable and faster, "light" only when
    "resident" cannot be used at all, nothing with --eval-lanes 0; the fastest usable one is checked first."""
    profiles = dgr_lanes.candidates(3, dgr_lanes.blocks_for(needed), 0.55)

    def search(rates):  # {(level, lanes): questions per second, None: not usable}
        probes = []
        while True:
            profile = dgr_lanes.next_probe(profiles, probes)
            if profile is None:
                return probes
            rate = rates[(profile["level"], profile["lanes"])]
            probes.append({"profile": profile, "identical": rate is not None, "rate": rate})

    def order(rates):
        return [(profile["level"], profile["lanes"]) for profile in dgr_lanes.ranked(search(rates))]

    one, two, three, light = ("resident", 1), ("resident", 2), ("resident", 3), ("light", 1)
    return order({one: 8.0, two: 13.0, three: 15.0}) == [three, two, one] and \
        order({one: 8.0, two: 13.0, three: None}) == [two, one] and len(search({one: 8.0, two: 8.1})) == 2 and \
        order({one: 8.0, two: 8.1}) == [one, two] and order({one: None, light: 5.0}) == [light] and \
        order({one: None, light: None}) == [] and dgr_lanes.candidates(0, 1, 0.55) == []


def selftest_census():
    """G0-C on trajectories small enough to work out by hand."""
    def query(hits=(), seen=()):
        return {"q": "q", "hits": list(hits), "seen": list(seen), "whole": [], "seen_whole": [], "obs_tokens": 9}

    kinds = {"right": (1, query((1,), (1,))), "read": (0, query((2,), (2,))), "near": (0, query((3, 50)))}
    greedy = {}
    for source in dgr_stats.SOURCES6:  # per source: 3 right, 1 READ, 1 NEAR
        for kind in ("right", "right", "right", "read", "near"):
            em, found = kinds[kind]
            greedy[len(greedy)] = {"source": source, "em": em, "queries": [found], "searches": 1, "answer": "x"}
    ranks = {row: {"rank": 3 if row < 15 else 4} for row in greedy if row % 5 == 3}
    out = dgr_census.bounds(greedy, ranks)  # a_vis 3/4, near 20%, READ 20%, half of them within rank 3
    checks = {"census_bounds": abs(out["U_QTA"] - 15.0) < 1e-9 and abs(out["U_DGA"] - 10.0) < 1e-9}
    checks["census_classes"] = [dgr_census.evidence_class([greedy[row]]) for row in (3, 4)] == ["READ", "NEAR"] and \
        dgr_census.evidence_class([greedy[4], greedy[3]]) == "READ" and \
        dgr_census.group_state([greedy[3], greedy[4]]) == "dead"
    checks["census_teacher"] = dgr_census.auc([0.5, 0.2], [0.2, -1.0]) == 0.875 and \
        dgr_census.teacher_score([-1.0, -6.0], [-2.0, -1.0]) == -0.25
    contents = ['"A"\nfirst', '"B"\nsecond']
    text, spans = dgr_census.observation(contents)
    checks["census_observation"] = text == ('\n\n<information>Doc 1(Title: "A") first\nDoc 2(Title: "B") second'
                                            '</information>\n\n') and text[slice(*spans[1])] == '"B") second'
    checks["census_turn_rule"] = dgr_census.cut_generated("<answer>a</answer><search>q</search>z") == \
        "<answer>a</answer><search>q</search>" and dgr_census.official_answer("<answer>a</answer>") is None
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("g0a")
    add_common(one)
    one.add_argument("--selftest", action="store_true", help="the checks before any reading")
    one.add_argument("--skip", action="append", choices=("f3", "refs"), default=None,
                     help="f3: end run A after G0-C and leave F3 and the reference checkpoints to a later call; "
                          "refs: end it after F3 and leave the reference checkpoints (it does not change any result)")
    two = sub.add_parser("g0b", allow_abbrev=False)
    add_common(two)
    restart = two.add_mutually_exclusive_group()
    restart.add_argument("--check-b0-fallback", action="store_true",
                         help="read-only check of the evidence for a normal B0 non-finite STOP")
    restart.add_argument("--resume-b0-fallback", action="store_true",
                         help="after adjudication, run only the section 3.4 fallback from INIT")
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        passed, checks = selftest()
        print(json.dumps({"selftest": "PASS" if passed else "FAIL", "checks": checks}))
        return EXIT_PASS if passed else EXIT_STOP
    config = Config(args)
    if not config.check_b0_fallback and not os.path.isdir(config.sr1_root):
        print(json.dumps({"verdict": "REFUSED", "reason": f"{config.sr1_root} is not a directory"}))
        return EXIT_USAGE
    if args.command == "g0b":
        if not config.resume_b0_fallback:
            return run_g0b(config)
        # A second invocation must not treat the active training directory as an interrupted run.
        try:
            lock = (config.out / ".g0b_fallback.lock").open("a", encoding="ascii")
        except OSError as error:
            say(experiment="dgr_g0b_fallback", verdict="STOP", reason=f"cannot open fallback run lock: {error}")
            return EXIT_STOP
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                say(experiment="dgr_g0b_fallback", verdict="STOP", reason=f"cannot acquire fallback run lock: {error}")
                return EXIT_STOP
            return run_g0b(config)
    return run_g0a_selftest(config) if args.selftest else run_g0a(config)


if __name__ == "__main__":
    sys.exit(main())
