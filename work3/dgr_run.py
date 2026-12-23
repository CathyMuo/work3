"""Orchestrator of the DGR first batch on the factory machine (protocol research/protocols/dgr_p1_v1_1.md):

    python -m work3.dgr_run g0a --selftest   checks before any reading: the offline selftest, model fingerprints,
                                              trainer interface probe, retrieval server, panels (1.3), the prompt
                                              template of both parquet files and the chat template of INIT (1.2),
                                              the 256-question evaluation of INIT (recorded means equal verl's
                                              per-source means), the F3 self-check of 5.2 (alpha 1 gives INIT,
                                              alpha 0 gives BASE0, tensor by tensor) and, last, the census workers
                                              on the same questions (only G0-C needs that last check)
    python -m work3.dgr_run g0a              run A of section 8 in its order: G0-R (section 2), the
                                              learning-rate-0 dry run (4.6), G0-C (4.1 to 4.5 and the self-teacher
                                              premises of 7.2; work3.dgr_census) and F3 (section 5), then the
                                              three reference checkpoints of section 2 (reported only); `--skip f3`
                                              ends after G0-C and leaves F3 and the references to a later call,
                                              `--skip refs` ends after F3
    python -m work3.dgr_run g0b              run B of section 8: G0-B (section 3); it needs G0-R and the dry run
    python -m work3.dgr_run selftest         offline checks on synthetic data (no GPU, verl or data)

Every GPU run is a subprocess of the Search-R1 interpreter (work3.dgr_train run) started from the Search-R1
directory, or a set of census workers, one per GPU; finished runs and census chunks are kept and reused, so the same
command resumes after an interruption. A technical stop ends the command with verdict STOP and the reason; decision
outcomes (a component that does not pass, a collapse) are results, not failures. The factory trainer skips non-finite
updates that would destroy the policy under the official code; every continued-training and dry run is therefore
audited for them, and a run that had one stops the command before its validation is read and is not repeated. Resource
readings are reported only. Screening summaries read TEST-S only; the full test set is summarised only for the G0-R
evaluations of the official checkpoints, and TEST-C is never summarised.
Evaluations at the official batch may run under an equivalent profile (section 2 of v1.1, an engineering parameter;
work3.dgr_shards): several processes on the same GPUs, each on whole 256-row blocks of the test set, or one process
that keeps the weights on the GPU. G0-R accepts a profile only when INIT's records under it equal the official ones
question by question; an evaluation under it that cannot be used is repeated by the official single process. A
continued-training run saves its last checkpoint without validating; the checkpoint is then evaluated like any
other model directory.
Standard library only at import time (pyarrow and torch are used by subprocesses); Python 3.9 compatible.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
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

from work3 import dgr_census, dgr_census_gpu, dgr_panels, dgr_shards, dgr_stats
from work3.asset_formats import redact
from work3.asset_inventory import code_fingerprint, gpu_facts, nearest, process_table, summarize_model, utc_now
from work3.dgr_train import FROZEN, compare_blobs
from work3.dgr_verl import is_under
from work3.mv_core import chunks_of, read_chunk, reset_claims, sha256_file, stop_processes
from work3.rspo_bundle import PART_MAX, build, parse, part_names, split

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = "research/protocols/dgr_p1_v1_1.md"
PROTOCOL_VERSION = "DGR-P1-v1.1"
PROTOCOL_SHA256 = "2a917a455dc64c55d2d061763899001f6ed1865bf9bc048a2e4cb10751c8f240"
CODE_FILES = ("scripts/dgr/run_g0a.sh", "scripts/dgr/run_g0b.sh", "work3/dgr_run.py", "work3/dgr_stats.py",
              "work3/dgr_panels.py", "work3/dgr_shards.py", "work3/dgr_verl.py", "work3/dgr_train.py",
              "work3/dgr_extrap.py",
              "work3/dgr_census.py", "work3/dgr_census_gpu.py", "work3/rspo_text.py", "work3/answer_prior_text.py",
              "work3/mv_core.py", "work3/mv_votes.py", "work3/sr1_reference.json", "work3/rspo_bundle.py",
              "work3/asset_inventory.py", "work3/asset_formats.py", "work3/wiki_rsi_progress.py", PROTOCOL)
OUT_NAME = "dgr-g0"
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
        self.profiles = dgr_shards.candidates(args.eval_shards, args.eval_shard_memory,
                                              args.gpu_memory_utilization, not args.eval_offload_weights)
        self.shard_reserve_gib = args.eval_shard_reserve_gib
        self.shard_ready_seconds = args.eval_shard_ready_minutes * 60.0
        self.gpu_wait = not args.no_gpu_wait
        self.skip = tuple(getattr(args, "skip", None) or ())


def add_common(parser):
    parser.add_argument("--out", default=None, help="output directory (default $WIKI_RSI_ROOT/dgr-g0)")
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument("--sr1-root", default=None, help="Search-R1 directory (default <workspace>/Search-R1-main)")
    parser.add_argument("--python", default=None, help="Search-R1 interpreter (default: this one)")
    parser.add_argument("--train-files", default=None)
    parser.add_argument("--test-files", default=None)
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--val-batch-fast", type=int, default=1024, help="engineering: the high-throughput batch")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55, help="engineering")
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192, help="engineering")
    parser.add_argument("--ppo-micro-batch-size", type=int, default=64, help="engineering")
    parser.add_argument("--census-chunk", type=int, default=512, help="engineering: G0-C trajectories per GPU at once")
    parser.add_argument("--census-gpu-memory-utilization", type=float, default=0.78, help="engineering")
    parser.add_argument("--census-max-num-batched-tokens", type=int, default=32768, help="engineering")
    parser.add_argument("--census-score-tokens", type=int, default=24576, help="engineering: fp32 batch, in tokens")
    parser.add_argument("--census-stall-minutes", type=float, default=CENSUS_STALL_SECONDS / 60.0,
                        help="engineering: stop a G0-C phase that finished no chunk for this long (0: never)")
    parser.add_argument("--eval-shards", type=int, default=2,
                        help="engineering: processes of the equivalent evaluation profile G0-R tries first "
                             "(1: one process with the weights kept on the GPU; 0: official evaluation only)")
    parser.add_argument("--eval-shard-memory", default="auto",
                        help="engineering: GPU memory fraction of each of those processes, in starting order "
                             "(auto: worked out from the free memory when each one starts)")
    parser.add_argument("--eval-offload-weights", action="store_true",
                        help="engineering: the profile's processes move the weights off the GPU between calls")
    parser.add_argument("--eval-shard-reserve-gib", type=float, default=None,
                        help="engineering: GiB every GPU must keep free per process beyond the weights and caches "
                             "of the processes (default 2)")
    parser.add_argument("--eval-shard-ready-minutes", type=float, default=15.0,
                        help="engineering: give a profile up when one of its processes is not ready by then "
                             "(an evaluation process was ready after about 80 s on the factory machine)")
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
                      "config_missing": probe.get("config_missing")}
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
                 skip_validation=False):
    return {"run": name, "mode": mode, "run_dir": str(config.out / "runs" / name), "model": model,
            "train_files": config.train_files, "val_files": val_files, "val_batch_size": int(val_batch),
            "seed": int(seed), "steps": int(steps), "lr": float(lr), "kl_coef": float(kl), "n_agent": 5,
            "n_gpus": config.n_gpus, "retriever_url": config.retriever_url, "method": "none",
            "skip_validation": bool(skip_validation), "val_keep_last": True, "engineering": dict(config.engineering)}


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


def launch(config, settings):
    """Run one verl job; a finished run with the same settings is reused. Returns the run directory."""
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
    say(event="run_start", run=settings["run"], mode=settings["mode"], gpu_wait_seconds=waited)
    sampler = ResourceSampler()
    sampler.start()
    started = time.time()
    with open(run_dir / "train.log", "w", encoding="utf-8", errors="replace") as log:
        code = subprocess.run([config.python, "-B", "-m", "work3.dgr_train", "run", "--settings",
                               str(run_dir / "settings.json")], cwd=config.sr1_root, env=child_env(config),
                              stdout=log, stderr=subprocess.STDOUT).returncode
    seconds = round(time.time() - started, 1)
    resources = sampler.stop()
    say(event="run_end", run=settings["run"], returncode=code, seconds=seconds)
    if code != 0 or not (run_dir / "fit_done.json").is_file():
        if trains:
            refuse_nonfinite(run_dir, scan_run(run_dir, settings["steps"]))
        raise Stop(f"run {settings['run']} failed (exit {code}): {ascii_tail(run_dir / 'train.log', 2500)}")
    check_process(config, run_dir, required=True)
    if settings["mode"] == "dryrun" and sampler.keepalive["hits"]:  # not recorded as done: the next call reruns it
        write_json(run_dir / "keepalive.json", sampler.keepalive)
        raise Stop(f"the keep-alive training ran during {settings['run']} (pids {sampler.keepalive['pids'][:10]}): "
                   "its step time is not valid; stop the keep-alive and run the same command again")
    write_json(done_path, {"settings": settings, "seconds": seconds, "gpu_wait_seconds": waited,
                           "resources": resources, "keepalive": sampler.keepalive, "finished_utc": utc_now()})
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
PROFILE_POLL_SECONDS = 5.0
BLOCKS_WAIT_SECONDS = 180.0  # the engine's line may reach the log a little after the process reports it is ready
MAX_TOKENS = FROZEN["max_prompt_length"] + FROZEN["max_response_length"]  # the longest sequence an engine holds
SHARD_SCRIPT = """import json, sys
from work3 import dgr_panels as p
source, plan_path = sys.argv[1:3]
plan = json.load(open(plan_path))
for item in plan['shards']:
    p.write_subset(source, item['positions'], item['file'])
    rows = p.read_parquet_rows(item['file'])
    item.update(rows=len(rows), order_sha256=p.order_digest(rows))
    del item['positions']
open(plan['manifest'], 'w').write(p.dump(plan))
"""


def shard_files(config, test, shards):
    """The parquet file and row positions of every shard (work3.dgr_shards.plan), written once per shard count. One
    shard is the test set itself."""
    positions = dgr_shards.plan(test["rows"], shards)
    if shards == 1:
        return [{"file": config.test_files, "rows": test["rows"], "order_sha256": test["order_sha256"]}], positions
    directory = config.out / "shards" / str(shards)
    manifest = directory / "manifest.json"
    wanted = {"source": config.test_files, "source_order_sha256": test["order_sha256"], "block": dgr_shards.BLOCK,
              "positions_sha256": [dgr_shards.positions_digest(rows) for rows in positions]}
    if manifest.is_file():
        found = read_json(manifest)
        if all(found.get(key) == value for key, value in wanted.items()) and all(
                os.path.isfile(item["file"]) and item["rows"] == len(rows)
                for item, rows in zip(found["shards"], positions)):
            return found["shards"], positions
    directory.mkdir(parents=True, exist_ok=True)
    plan = dict(wanted, manifest=str(manifest), shards=[{"file": str(directory / f"shard-{number}.parquet"),
                                                         "positions": rows} for number, rows in enumerate(positions)])
    write_json(directory / "plan.json", plan)
    done = subprocess.run([config.python, "-B", "-c", SHARD_SCRIPT, config.test_files, str(directory / "plan.json")],
                          cwd=str(REPO), env=child_env(config, cpu_only=True), capture_output=True, text=True,
                          errors="replace")
    if done.returncode != 0 or not manifest.is_file():
        raise dgr_shards.Failure(f"shard files: {done.stderr[-800:]}")
    return read_json(manifest)["shards"], positions


def read_lines(path):
    if not Path(path).is_file():
        return []
    with open(path, encoding="utf-8", errors="replace") as stream:
        return stream.readlines()


def wait_ready(process, shard_dir, seconds, poll=PROFILE_POLL_SECONDS, clock=time.time, sleep=time.sleep):
    """Until the shard's process built its workers and waits at the gate; Failure when it ended or took too long."""
    deadline = clock() + seconds
    while not dgr_shards.has_event(read_lines(shard_dir / "events.jsonl")):
        if process.poll() is not None:
            raise dgr_shards.Failure(f"{shard_dir.name}: the process ended before it was ready "
                                     f"(exit {process.poll()}): {ascii_tail(shard_dir / 'train.log', 1200)}")
        if clock() > deadline:
            raise dgr_shards.Failure(f"{shard_dir.name}: not ready after {seconds:.0f} s")
        sleep(poll)


def wait_blocks(shard_dir, seconds=BLOCKS_WAIT_SECONDS, poll=PROFILE_POLL_SECONDS, clock=time.time, sleep=time.sleep):
    """The cache blocks the engine of a ready process reported in its log, or None when the line does not come."""
    deadline = clock() + seconds
    while True:
        blocks = dgr_shards.parse_blocks(read_lines(shard_dir / "train.log"))
        if blocks is not None or clock() > deadline:
            return blocks
        sleep(poll)


def cache_block_mib(model):
    """MiB of one cache block of the model directory (from its config.json)."""
    try:
        return dgr_shards.block_bytes(read_json(Path(model) / "config.json")) / 2 ** 20
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise dgr_shards.Failure(f"cache block size of {model}: {error!r}")


def wait_exit(processes, poll=PROFILE_POLL_SECONDS, sleep=time.sleep):
    """Until every process ended; the first non-zero exit is a Failure (the caller stops the others)."""
    while True:
        codes = [process.poll() for process in processes]
        if any(code not in (None, 0) for code in codes):
            raise dgr_shards.Failure(f"process exit codes {codes} (None: still running)")
        if all(code == 0 for code in codes):
            return
        sleep(poll)


def shard_records(config, shard_dir, item, number):
    """One finished shard: it used the reviewed trainer, its engine preempted nothing, its single validation call is
    consistent with verl's metrics and its records are the rows of its file in order."""
    if not (shard_dir / "fit_done.json").is_file():
        raise dgr_shards.Failure(f"shard {number}: no fit_done.json")
    check_process(config, shard_dir, required=True)
    if any(dgr_shards.PREEMPTED in line for line in read_lines(shard_dir / "train.log")):
        raise dgr_shards.Failure(f"shard {number}: the engine preempted a sequence (not enough cache)")
    summaries = sorted((shard_dir / "val").glob("val_*.summary.json"))
    if len(summaries) != 1 or not read_json(summaries[0])["consistent"]:
        raise dgr_shards.Failure(f"shard {number}: {len(summaries)} validation calls, or one that differs from verl")
    try:
        _, records = read_records(shard_dir / "val" / summaries[0].name.replace(".summary.json", ".jsonl"),
                                  item["rows"], item["order_sha256"])
    except Stop as error:
        raise dgr_shards.Failure(f"shard {number}: {error}")
    return records


def collect_logs(run_dir, shards, limit):
    """The run's train.log: the tail of every shard's log (validation metrics withheld), for the return bundle."""
    with open(run_dir / "train.log", "w", encoding="utf-8") as log:
        for settings in shards:
            log.write(f"==== {settings['run']} ====\n{ascii_tail(Path(settings['run_dir']) / 'train.log', limit)}\n")


def profile_failed(run_dir, shards, profile, error, memory, seconds):
    collect_logs(run_dir, shards, 6000)
    write_json(run_dir / "profile_failed.json", {"profile": profile, "reason": str(error)[:1500], "memory": memory,
                                                 "seconds": seconds})


def launch_profile(config, name, model, profile, test):
    """One evaluation under an equivalent profile; a finished one with the same settings is reused. Returns the run
    directory, which then holds the merged records in the layout of a single run. Raises dgr_shards.Failure when
    the attempt cannot be used; nothing of it is recorded as done."""
    target = dict(run_settings(config, name, "eval", model, config.test_files, VAL_BATCH_OFFICIAL), profile=profile)
    run_dir = Path(target["run_dir"])
    if finished(target):
        return run_dir
    require_reviewed_tree(config)
    items, positions = shard_files(config, test, profile["shards"])
    if run_dir.exists():
        set_aside(run_dir)
    run_dir.mkdir(parents=True)
    several = profile["shards"] > 1
    gate = run_dir / "gate" if several else None
    shards = []
    for number, item in enumerate(items):
        settings = run_settings(config, f"{name}.s{number}", "eval", model, item["file"], VAL_BATCH_OFFICIAL)
        settings["run_dir"] = str(run_dir / "shards" / str(number))
        settings["engineering"] = dict(settings["engineering"], param_offload=not profile["keep_weights"])
        if not several:
            settings["engineering"]["gpu_memory_utilization"] = profile["memory"][number]
        else:  # its share of the GPU memory is set when it starts
            settings["start_gate"] = str(gate)
        shards.append(settings)
    waited = wait_for_gpus(config, name)
    say(event="run_start", run=name, mode="eval", profile=profile, gpu_wait_seconds=waited)
    memory = {"before_mib": dgr_shards.used_mib(gpu_facts().get("gpus", [])), "ready_mib": []}
    sampler = ResourceSampler()
    sampler.start()
    started = time.time()
    processes, logs = [], []
    try:
        if several:  # every engine must hold its whole share of a batch at the longest sequence (work3.dgr_shards)
            needed = dgr_shards.blocks_needed(VAL_BATCH_OFFICIAL, config.n_gpus, MAX_TOKENS)
            block_mib = cache_block_mib(model)
            memory["cache"] = {"blocks_needed": needed, "block_mib": round(block_mib, 4),
                               "target_mib": round(dgr_shards.blocks_for(needed) * block_mib, 1), "processes": []}
            footprint = dgr_shards.FOOTPRINT_GIB * 1024
        for number, settings in enumerate(shards):
            shard_dir = Path(settings["run_dir"])
            shard_dir.mkdir(parents=True)
            if several:
                free = dgr_shards.min_free_mib(gpu_facts().get("gpus", []))
                fraction = profile["memory"][number] if profile["memory"] != dgr_shards.AUTO else \
                    dgr_shards.auto_fraction(free, footprint, memory["cache"]["target_mib"])
                settings["engineering"]["gpu_memory_utilization"] = fraction
                entry = {"run": settings["run"], "free_mib": free, "fraction": fraction,
                         "footprint_assumed_mib": round(footprint, 1)}
                memory["cache"]["processes"].append(entry)
            write_json(shard_dir / "settings.json", settings)
            logs.append(open(shard_dir / "train.log", "w", encoding="utf-8", errors="replace"))
            processes.append(subprocess.Popen(
                [config.python, "-B", "-m", "work3.dgr_train", "run", "--settings", str(shard_dir / "settings.json")],
                cwd=config.sr1_root, env=dict(child_env(config), PYTHONUNBUFFERED="1"), stdout=logs[-1],
                stderr=subprocess.STDOUT, start_new_session=True))
            if several:  # the next process starts when this one holds its memory
                wait_ready(processes[-1], shard_dir, config.shard_ready_seconds)
                entry["blocks"] = wait_blocks(shard_dir, min(BLOCKS_WAIT_SECONDS, config.shard_ready_seconds))
                memory["ready_mib"].append(dgr_shards.used_mib(gpu_facts().get("gpus", [])))
                if not dgr_shards.blocks_enough(entry["blocks"], needed):
                    raise dgr_shards.Failure(f"{settings['run']}: its engine reports a cache of {entry['blocks']} "
                                             f"blocks, {needed} are needed beside the share kept free")
                if free is not None:
                    seen = dgr_shards.observed_footprint(free, entry["blocks"], fraction, block_mib)
                    entry["footprint_mib"] = round(seen, 1)
                    if 1024 <= seen <= 48 * 1024:  # the next process is sized with what this one was seen to hold
                        footprint = seen + 512
        if several:
            entries = memory["cache"]["processes"]
            held = [entry["footprint_mib"] + entry["blocks"] * block_mib if "footprint_mib" in entry else None
                    for entry in entries]
            memory["gate"] = dgr_shards.gate_memory(gpu_facts().get("gpus", []), entries[0]["free_mib"], held,
                                                    config.shard_reserve_gib)
            if not memory["gate"]["ok"]:
                raise dgr_shards.Failure(f"not enough free GPU memory to start validating: {memory['gate']}")
            gate.write_text("go\n", encoding="ascii")
        wait_exit(processes)
    except dgr_shards.Failure as error:
        stop_processes(processes)
        for log in logs:
            log.close()
        say(event="run_end", run=name, returncode="profile failed", seconds=round(time.time() - started, 1))
        profile_failed(run_dir, shards, profile, error, memory, round(time.time() - started, 1))
        raise
    except BaseException:
        stop_processes(processes)
        raise
    finally:
        resources = sampler.stop()
        for log in logs:
            log.close()
    seconds = round(time.time() - started, 1)
    say(event="run_end", run=name, returncode=0, seconds=seconds)
    try:
        parts = [shard_records(config, Path(settings["run_dir"]), item, number)
                 for number, (settings, item) in enumerate(zip(shards, items))]
        records = dgr_shards.merge_records(parts, positions)
    except dgr_shards.Failure as error:
        profile_failed(run_dir, shards, profile, error, memory, seconds)
        raise
    (run_dir / "val").mkdir()
    with open(run_dir / "val" / "val_1.jsonl", "w", encoding="ascii") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    write_json(run_dir / "val" / "val_1.summary.json", {"consistent": True, "mismatch": [], "records": len(records),
                                                        "shards": [len(part) for part in parts]})
    with open(run_dir / "events.jsonl", "w", encoding="ascii") as events:
        for settings in shards:
            events.writelines(line for line in read_lines(Path(settings["run_dir"]) / "events.jsonl")
                              if line.endswith("\n"))
    collect_logs(run_dir, shards, 1800)
    write_json(run_dir / "run_done.json", {
        "settings": target, "seconds": seconds, "gpu_wait_seconds": waited, "resources": resources,
        "keepalive": sampler.keepalive, "memory": memory, "finished_utc": utc_now(),
        "shards": [{"run": settings["run"], "rows": item["rows"],
                    "gpu_memory_utilization": settings["engineering"]["gpu_memory_utilization"],
                    "cache_blocks": dgr_shards.parse_blocks(read_lines(Path(settings["run_dir"]) / "train.log")),
                    "validation_seconds": next((json.loads(line).get("seconds") for line in read_lines(
                        Path(settings["run_dir"]) / "events.jsonl") if '"event": "validation"' in line), None)}
                   for settings, item in zip(shards, items)]})
    return run_dir


def accepted_profile(out):
    """The equivalent profile G0-R accepted in this output directory, or None."""
    path = Path(out) / PROFILE_FILE
    state = read_json(path) if path.is_file() else {}
    return state.get("accepted") if state.get("decided") else None


def usable_profile(config):
    """The accepted profile, while this call still lists it among its candidates (--eval-shards 0 lists none, so
    that a profile can be left without touching what G0-R recorded)."""
    profile = accepted_profile(config.out)
    return profile if profile is not None and profile in config.profiles else None


def note_fallback(out, name, error):
    """An evaluation that left the accepted profile: the reason is kept where the return bundle carries it (the
    attempt's own directory is set aside by the official run that follows)."""
    path = Path(out) / PROFILE_FILE
    state = read_json(path) if path.is_file() else {}
    state.setdefault("fallbacks", []).append({"run": name, "reason": str(error)[:600], "utc": utc_now()})
    write_json(path, state)


def finished_evaluation(official):
    """The record of a finished evaluation with these official settings, run by the official single process or
    under an equivalent profile, or None."""
    path = Path(official["run_dir"]) / "run_done.json"
    done = read_json(path) if path.is_file() else {}
    settings = dict(done.get("settings") or {})
    settings.pop("profile", None)
    return done if settings == official else None


def evaluation(config, name, model, val_batch, test, panels, halves=("S",), equivalent=True):
    """One evaluation of a model directory on the whole test set. At the official batch it runs under the accepted
    equivalent profile when there is one (equivalent=False: never, for models the profile was not sized for); an
    attempt that cannot be used is repeated by the official single process."""
    official = run_settings(config, name, "eval", model, config.test_files, val_batch)
    run_dir = None
    if finished_evaluation(official):
        run_dir = Path(official["run_dir"])
        check_process(config, run_dir, required=False)
    elif equivalent and val_batch == VAL_BATCH_OFFICIAL and usable_profile(config):
        try:
            run_dir = launch_profile(config, name, model, usable_profile(config), test)
        except dgr_shards.Failure as error:
            say(event="profile_fallback", run=name, reason=str(error)[:400])
            note_fallback(config.out, name, error)
    if run_dir is None:
        run_dir = launch(config, official)
    return summarise_validation(run_dir, name, test["rows"], test["order_sha256"], panels, halves)


def stage_profile(config, out, test, panels, official):
    """Section 2 (v1.1): try the candidate profiles on INIT in order and accept the first whose records equal the
    official evaluation's question by question. Decided once per list of candidates; the outcome only says how later
    evaluations are run."""
    path = out / PROFILE_FILE
    state = read_json(path) if path.is_file() else {}
    if state.get("decided") and state.get("candidates") == config.profiles:
        return state
    state = {"candidates": config.profiles, "decided": False, "accepted": None, "reference_run": official["run"],
             "tried": [], "fallbacks": state.get("fallbacks", [])}
    write_json(path, state)  # no profile is in use while the candidates are tried
    reference, reference_seconds = None, None
    if config.profiles:
        reference_dir = out / "runs" / official["run"]
        _, reference = read_records(reference_dir / "val" / "val_1.jsonl", test["rows"], test["order_sha256"])
        reference_seconds = read_json(reference_dir / "run_done.json").get("seconds")
        state["reference_cache"] = {  # reported only: the official engine's cache against the worst case of a batch
            "blocks": dgr_shards.parse_blocks(read_lines(reference_dir / "train.log")),
            "blocks_needed": dgr_shards.blocks_needed(VAL_BATCH_OFFICIAL, config.n_gpus, MAX_TOKENS)}
    for number, profile in enumerate(config.profiles, 1):
        name = f"eval-init-profile{number}"
        entry = {"profile": profile, "run": name}
        state["tried"].append(entry)
        try:
            run_dir = launch_profile(config, name, config.models["INIT"], profile, test)
            summarise_validation(run_dir, name, test["rows"], test["order_sha256"], panels, ("ALL", "S"))
            _, records = read_records(run_dir / "val" / "val_1.jsonl", test["rows"], test["order_sha256"])
        except dgr_shards.Failure as error:
            entry["failed"] = str(error)[:600]
            say(event="profile_rejected", run=name, reason=entry["failed"][:300])
            continue
        entry["check"] = dgr_shards.records_equal(reference, records)
        entry["seconds"] = read_json(run_dir / "run_done.json")["seconds"]
        entry["official_seconds"] = reference_seconds
        if entry["check"]["identical"]:
            state["accepted"] = profile
            break
    state["decided"] = True
    write_json(path, state)
    return state


def strip(summary):
    return {key: value for key, value in summary.items() if key != "em"}


def em_of(run):
    return dgr_panels.unpack_bits(run["em_bitmap"], run["rows"])


# ----------------------------------------------------------------------------- selftest stages

def stage_smoke(config, out, smoke):
    """256 TEST-S questions of INIT at the official batch through the whole path; the per-question records align
    with the subset's rows and their per-source means equal verl's."""
    settings = run_settings(config, "smoke-init", "eval", config.models["INIT"], str(out / "panels" / "smoke.parquet"),
                            VAL_BATCH_OFFICIAL)
    run_dir = launch(config, settings)
    result = summarise_validation(run_dir, "smoke-init", smoke["rows"], smoke["order_sha256"], {}, ())
    summary = {"verdict": "PASS", "rows": result["rows"], "em_mean": sum(result["em"]) / len(result["em"]),
               "metric_check": True, "order_check": True, "no_answer": result["no_answer"],
               "searches_mean": result["searches_mean"], "seconds": read_json(run_dir / "run_done.json")["seconds"]}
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

def stage_g0r(config, out, test, panels):
    init = config.models["INIT"]
    both = ("ALL", "S")
    official = evaluation(config, "eval-init-b256", init, VAL_BATCH_OFFICIAL, test, panels, both)
    fast = evaluation(config, "eval-init-fast", init, config.val_batch_fast, test, panels, both)
    consistency = dgr_stats.eval_consistency(official["em"], fast["em"], panels["ALL"])
    result = {"official": strip(official), "fast": strip(fast), "consistency": consistency,
              "fast_batch": config.val_batch_fast}
    if consistency["fast_ok"]:
        batch, r0 = config.val_batch_fast, fast
    else:
        repeat = evaluation(config, "eval-init-b256-repeat", init, VAL_BATCH_OFFICIAL, test, panels, both)
        result["repeat"] = strip(repeat)
        result["repeat_check"] = dgr_stats.repeat_consistent(official["em"], repeat["em"], panels["ALL"])
        if not result["repeat_check"]["ok"]:
            result["verdict"] = "STOP"
            write_json(out / "g0r.json", result)
            raise Stop("evaluation is not reproducible at the official batch (phi > 1.0%)")
        batch, r0 = VAL_BATCH_OFFICIAL, official
    # v1.1: R0 was read under v1, so its comparison with the published rows is a post-hoc record, not a verdict
    result.update(val_batch=batch, r0_run=r0["run"], reproduction=dgr_stats.reproduction(r0["ALL"]["rates"]))
    if batch == VAL_BATCH_OFFICIAL:
        profile = stage_profile(config, out, test, panels, official)
        result["profile"] = {"accepted": profile["accepted"], "tried": profile["tried"],
                             "reference_cache": profile.get("reference_cache")}
    result["references"] = "evaluated at the end of run A (refs.json)"
    result["verdict"] = "DONE"
    write_json(out / "g0r.json", result)
    return result


def stage_refs(config, out, test, panels, val_batch):
    """Section 2: the three reference checkpoints, one evaluation each, reported only. Nothing depends on them, so
    they come last in run A. The profile is sized for the 3B checkpoints; the 7B reference always runs as the
    official single process."""
    result = {"val_batch": val_batch, "references": {}}
    for key in ("REF1", "REF2", "REF3"):
        result["references"][key] = strip(evaluation(config, "eval-" + key.lower(), config.models[key], val_batch,
                                                     test, panels, ("ALL", "S"), equivalent=key != "REF3"))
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


def stage_dryrun(config, out, val_batch):
    settings = run_settings(config, "dryrun-init", "dryrun", config.models["INIT"], config.test_files, val_batch,
                            seed=1, steps=DRYRUN_STEPS, lr=0.0, skip_validation=True)
    before = finished(settings)
    run_dir = launch(config, settings)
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
    record = finished(settings) or {}
    result = {"tau": tau, "tau_source": source, "run_finished_utc": record.get("finished_utc"),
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


def stage_census_smoke(config, out, test):
    """The whole census path on the 256 questions of the smoke evaluation (greedy) and 16 of TRAIN-P (five samples
    each), before any reading: questions, retrieval, sampling and scoring workers. The greedy trajectories are held
    against the records of verl's smoke evaluation; the comparison is reported, 4.2 decides on S-sub."""
    items_path, items = census_items(config, out, test, "smoke.jsonl")
    retriever = census_retriever(config.retriever_url)
    base = census_base(config, items_path)
    chunks = census_jobs(items, (dgr_census.GREEDY,), 64, "smoke", "greedy") + census_jobs(
        items, tuple(range(dgr_census.SAMPLES)), 20, "trainp", "sampled")
    files, sampling = census_phase(config, out, dict(base, phase="sample", label="smoke", chunks=chunks))
    ranks, teacher, scoring = census_scores(config, out, base, "smoke-score", files)
    records = census_records(files)
    greedy = {record["row"]: record for record in records if record["sample"] == dgr_census.GREEDY}
    with open(out / "runs" / "smoke-init" / "val" / "val_1.jsonl", encoding="ascii") as stream:
        verl = {test["smoke_rows"][record["pos"]]: record for record in map(json.loads, filter(str.strip, stream))}
    if set(verl) != set(greedy):
        raise Stop("G0-C smoke: the smoke evaluation covers other questions")
    pairs = [(greedy[row], verl[row]) for row in sorted(verl)]
    tokenizer = Path(config.models["INIT"], "tokenizer_config.json")
    result = {"questions": len(pairs), "flips": sum(ours["em"] != theirs["em"] for ours, theirs in pairs),
              "same_answer": sum((ours["answer"] or "")[:200] == (theirs["answer"] or "") for ours, theirs in pairs),
              "same_length": sum(ours["response_tokens"] == theirs["response_tokens"] for ours, theirs in pairs),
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


def census_phase(config, out, plan, cpu_only=False):
    """Run one phase of the census: one worker per GPU (or CPU worker) takes the plan's chunks in turn. Finished
    chunks of the same plan are kept. The phase is finished when its chunks are: a worker that does not exit after
    that is stopped, and so are all of them when no chunk was finished for config.census["stall_seconds"] (the
    command then stops and the next call goes on from the finished chunks). Returns (chunk files in order, what the
    phase cost)."""
    identity = {key: plan[key] for key in ("phase", "model", "items_sha256", "chunks")}
    key = dgr_census.digest([dgr_census.CONTRACT_VERSION, identity])[:12]
    directory = out / "g0c" / f"{plan['label']}-{key}"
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
        (out / "g0c" / "worker_tail.txt").write_text(tail, encoding="ascii")
        what = f"stalled (no chunk finished in {limit:.0f} seconds)" if stalled else "failed"
        raise Stop(f"G0-C phase {plan['label']} {what} (exit codes {codes}, {len(missing)} chunks missing): "
                   f"{tail[-2500:]}")
    if (out / "g0c" / "worker_tail.txt").is_file():  # of an earlier attempt
        (out / "g0c" / "worker_tail.txt").unlink()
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


def census_verl_route(config, out, base, items, val_batch):
    """4.2 when the paths disagree: the same questions through verl itself. A learning-rate-0 run samples five
    responses of every question and an evaluation run gives the greedy ones; both record the token ids, from which
    the trajectories are rebuilt, with the pools from searching the recorded queries again."""
    directory = out / "g0c" / "verl"
    if not (directory / "parquet.json").is_file():
        facts = json.loads(census_command(config, ["parquet", "--items", base["items"], "--out", directory],
                                          "verl inputs").strip().splitlines()[-1])
        write_json(directory / "parquet.json", facts)
    steps = read_json(directory / "parquet.json")["steps"]
    init = config.models["INIT"]
    greedy = dict(run_settings(config, "census-greedy", "eval", init, str(directory / "greedy.parquet"), val_batch),
                  record_responses=True)
    sampled = dict(run_settings(config, "census-sample", "dryrun", init, str(directory / "greedy.parquet"), val_batch,
                                seed=1, steps=steps, lr=0.0, skip_validation=True), record_responses=True,
                   train_files=str(directory / "train.parquet"))
    greedy_dir, ssub = launch(config, greedy), [item for item in items if item["panel"] == "ssub"]
    order = dgr_panels.order_digest([(item["source"], None, position) for position, item in enumerate(ssub)])
    summarise_validation(greedy_dir, "census-greedy", len(ssub), order, {}, ())
    sampled_dir = launch(config, sampled)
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

    files = sample("greedy", (dgr_census.GREEDY,), "ssub")
    r0 = em_of(read_json(out / "runs" / g0r["r0_run"] / "run.json"))
    sources = {item["row"]: item["source"] for item in items if item["panel"] == "ssub"}
    official = {row: r0[row] for row in sources}
    path = dgr_census.path_check({record["row"]: record["em"] for record in census_records(files)}, official, sources)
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
    if result["route"] == "verl":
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

def stage_f3(config, out, test, panels, r0, val_batch):
    stage_f3_selfcheck(config, out)
    directory = out / "f3"
    runs = {}
    for alpha in F3_ALPHAS:
        model_dir = directory / f"alpha_{alpha:.2f}"
        manifest = directory / f"alpha_{alpha:.2f}.json"
        if not model_dir.is_dir():
            require_disk(config, f"F3 extrapolation alpha={alpha}")
            done = subprocess.run([config.python, "-B", "-m", "work3.dgr_extrap", "extrapolate", "--init",
                                   config.models["INIT"], "--base", config.models["BASE0"], "--alpha", repr(alpha),
                                   "--out", str(model_dir), "--result", str(manifest)], cwd=str(REPO),
                                  env=child_env(config, cpu_only=True))
            if done.returncode != 0:
                detail = read_json(manifest) if manifest.is_file() else {}
                raise Stop(f"F3 extrapolation alpha={alpha} failed: {json.dumps(detail)[:600]}")
        runs[alpha] = evaluation(config, f"eval-f3-{alpha:.2f}", str(model_dir), val_batch, test, panels)
    decision = dgr_stats.f3_decision({alpha: run["em"] for alpha, run in runs.items()}, r0, panels["S"])
    result = {"verdict": decision["verdict"], "decision": decision,
              "runs": {f"{alpha:.2f}": strip(run) for alpha, run in runs.items()}}
    write_json(out / "f3.json", result)
    return result


# ----------------------------------------------------------------------------- G0-B (section 3)

def train_run(config, name, lr, kl, seed, steps, val_batch, test, panels):
    """One continued-training run and the evaluation of its last checkpoint (3.1). The trainer saves the checkpoint
    and does not validate; the saved directory is then evaluated the way INIT was for R0 (val_only of a model
    directory, run `<name>-eval`), which lets it use the accepted equivalent profile. A run with non-finite updates
    is stopped by the audit before any evaluation of it starts."""
    settings = run_settings(config, name, "train", config.models["INIT"], config.test_files, val_batch, seed=seed,
                            steps=steps, lr=lr, kl=kl, skip_validation=True)
    run_dir = launch(config, settings)
    audit_updates(run_dir, steps)
    lines = read_steps(run_dir)
    if len(lines) != steps:
        raise Stop(f"{name}: {len(lines)} steps logged, {steps} expected")
    checkpoint = run_dir / "ckpt" / "actor" / f"global_step_{steps}"
    if not checkpoint.is_dir():
        raise Stop(f"{name}: no checkpoint of step {steps}")
    summary = evaluation(config, name + "-eval", str(checkpoint), val_batch, test, panels, ("S",))
    summary["eval_seconds"] = read_json(config.out / "runs" / (name + "-eval") / "run_done.json").get("seconds")
    metrics = read_step_log(run_dir)
    summary.update(train_em=[line["score_mean"] for line in lines],
                   dead_fraction=[line["dead_fraction"] for line in lines],
                   all_right_fraction=[line["all_right_groups"] / line["groups"] if line["groups"] else None
                                       for line in lines],
                   step_seconds=[metrics.get(step, {}).get("timing_s/step") for step in range(1, steps + 1)],
                   pairing=[line.get("questions_sha256") for line in lines[:20]],
                   seconds=read_json(run_dir / "run_done.json")["seconds"])
    return summary


def stage_g0b(config, out, test, panels):
    dry, g0r = read_json(out / "dryrun.json"), read_json(out / "g0r.json")
    steps, val_batch = dry["steps_rule"]["steps"], g0r["val_batch"]
    r0 = read_json(out / "runs" / g0r["r0_run"] / "run.json")
    r0_m6 = r0["S"]["M6"]
    result = {"steps": steps, "val_batch": val_batch, "r0_run": g0r["r0_run"], "r0_m6_S": r0_m6, "configs": []}
    runs = {}
    for tag, label in (("", "normal"), ("f", "fallback")):
        rates = LR[label]
        runs = {}
        for arm, seeds in (("B0", SEEDS_B0), ("B1", SEEDS_B1)):
            for seed in seeds:
                runs[(arm, seed)] = train_run(config, f"train-{arm.lower()}{tag}-s{seed}", rates[arm], rates["kl"],
                                              seed, steps, val_batch, test, panels)
        collapse = {f"{arm}-s{seed}": dgr_stats.collapsed(run["S"]["M6"], r0_m6, run["train_em"])
                    for (arm, seed), run in runs.items()}
        b0_collapsed = any(collapse[f"B0-s{seed}"]["collapsed"] for seed in SEEDS_B0)
        result["configs"].append({"config": label, "rates": rates, "collapse": collapse, "b0_collapsed": b0_collapsed,
                                  "runs": {f"{arm}-s{seed}": strip(run) for (arm, seed), run in runs.items()}})
        if not b0_collapsed:
            break
    else:
        result["verdict"] = "STOP"
        write_json(out / "g0b.json", result)
        raise Stop("continued training collapsed under both configurations (3.4)")
    final = result["configs"][-1]
    choice = dgr_stats.strong_baseline([runs[("B0", seed)]["S"]["M6"] for seed in SEEDS_B0],
                                       [runs[("B1", seed)]["S"]["M6"] for seed in SEEDS_B1])
    result["strong_baseline"] = choice
    arm = choice["choice"]
    tag = "f" if final["config"] == "fallback" else ""
    if arm == "B1":
        extra = train_run(config, f"train-b1{tag}-s{SEED_EXTRA}", final["rates"]["B1"], final["rates"]["kl"],
                          SEED_EXTRA, steps, val_batch, test, panels)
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
    write_json(out / "g0b.json", result)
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
                     "profile_failed.json"):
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
    header = {"experiment": experiment, "verdict": verdict, "reason": (reason or "none")[:300].replace("\n", " "),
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
        census = stage_census_smoke(config, out, test)
        stages["g0c_smoke"] = {name: census[name] for name in ("questions", "flips", "same_answer", "same_length",
                                                               "position_check", "teacher_rows")}
        record(True)

    verdict, reason, _ = guarded(body)
    return finish(out, "dgr_g0a_selftest", verdict, reason, stages,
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
        g0r = stage_g0r(config, out, test, panels)
        stages["g0r"] = {"reproduction": g0r["reproduction"]["verdict"], "val_batch": g0r["val_batch"],
                         "phi": g0r["consistency"]["phi"],
                         "published": {key: {"class": row["class"], "delta_m7": round(row["delta_m7"], 4)}
                                       for key, row in g0r["reproduction"].get("rows", {}).items()},
                         "profile": (g0r.get("profile") or {}).get("accepted")}
        dry = stage_dryrun(config, out, g0r["val_batch"])
        stages["dryrun"] = {"tau": dry["tau"], "steps": dry["steps_rule"]["steps"], "pi_dead": dry["pi_dead_train"],
                            "premise_pi_dead": dry["premise_pi_dead"]}
        require_selftest(out, census=True)
        census = stage_g0c(config, out, test, g0r, dry)
        stages["g0c"] = {"route": census["route"], "phi": census["path"]["phi"], "premises": census["premises"],
                         "U_QTA": census["bounds"]["U_QTA"], "U_DGA": census["bounds"]["U_DGA"],
                         "teacher_auc": census["teacher"]["auc"],
                         "teacher_negative": census["teacher"]["read_dead_negative"]}
        if "f3" in skip:
            stages["f3"] = stages["refs"] = "left to a later call (--skip f3)"
            return
        r0 = read_json(out / "runs" / g0r["r0_run"] / "run.json")
        f3 = stage_f3(config, out, test, panels, em_of(r0), g0r["val_batch"])
        stages["f3"] = {"verdict": f3["verdict"], "alpha_star": f3["decision"]["alpha_star"]}
        if "refs" in skip:
            stages["refs"] = "left to a later call (--skip refs)"
            return
        refs = stage_refs(config, out, test, panels, g0r["val_batch"])
        stages["refs"] = {key: round(run["ALL"]["M7"], 4) for key, run in refs["references"].items()}

    verdict, reason, _ = guarded(body)
    return finish(out, "dgr_g0a", verdict, reason, stages,
                  ["env/env_g0a.json", "env/probe_g0a.json", "panels/summary.json", "template.json", "g0r.json",
                   PROFILE_FILE, "dryrun.json", "g0c.json", "g0c_rows.json", "g0c_examples.json",
                   "g0c/worker_tail.txt", "f3/selfcheck.json", "f3.json", "refs.json", "gpu_wait.json"],
                  ("eval-", "dryrun-", "census-"))


def run_g0b(config):
    out = config.out
    stages = {}

    def body():
        require_selftest(out)
        for name in ("g0r.json", "dryrun.json"):
            if not (out / name).is_file():
                raise Stop(f"{name} is missing: run A (run_g0a.sh) first")
        if read_json(out / "g0r.json").get("verdict") != "DONE":  # one that stopped, left by an earlier call
            raise Stop("g0r.json is not a finished G0-R: run A (run_g0a.sh) first")
        audit_updates(out / "runs" / "dryrun-init", DRYRUN_STEPS)  # it may have run before this check existed
        check_environment(config, out, "g0b")
        test, panels, _ = build_panels(config, out)
        result = stage_g0b(config, out, test, panels)
        stages.update(g0b=result["verdict"], bstar=result["bstar"], seeds=result["seed_count"]["seeds"])

    verdict, reason, _ = guarded(body)
    return finish(out, "dgr_g0b", verdict, reason, stages,
                  ["env/env_g0b.json", "runs/dryrun-init/log_scan.json", "g0b.json", PROFILE_FILE, "gpu_wait.json"],
                  ("train-",))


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
    positions = dgr_shards.plan(dgr_panels.TEST_ROWS, 2)
    checks["shard_plan"] = [len(rows) for rows in positions] == [25857, 25856] and positions[0][-1] == 51712 and \
        positions[1][:2] == [256, 257] and sorted(positions[0] + positions[1]) == list(range(dgr_panels.TEST_ROWS))
    small = dgr_shards.plan(600, 2)  # blocks 0 and 2 (the short one) in shard 0, block 1 in shard 1
    whole = [{"pos": row, "source": "nq", "index": row, "em": row % 2, "answer": "a", "searches": 1,
              "response_tokens": 9} for row in range(600)]
    parts = [[dict(whole[row], pos=local) for local, row in enumerate(rows)] for rows in small]
    merged = dgr_shards.merge_records(parts, small)
    changed = [dict(record, answer="b") if record["pos"] == 300 else record for record in merged]
    checks["shard_merge"] = merged == whole and dgr_shards.records_equal(whole, merged)["identical"] and \
        dgr_shards.records_equal(whole, changed)["different"] == 1 and \
        not dgr_shards.records_equal(whole, merged[:-1])["identical"]
    try:
        dgr_shards.merge_records([parts[0][:-1], parts[1]], small)
        checks["shard_merge_incomplete"] = False
    except dgr_shards.Failure:
        checks["shard_merge_incomplete"] = True
    gpus = [{"memory_total_mib": 81559, "memory_used_mib": used} for used in (57000, 62000)]
    held = [18000 + 11600, 18000 + 11600]  # per process: weights (both copies) and cache
    checks["gate_memory"] = dgr_shards.gate_memory(gpus[:1], 70000, held)["ok"] and \
        not dgr_shards.gate_memory(gpus[:1], 62000, held)["ok"] and \
        not dgr_shards.gate_memory(gpus, 70000, held, reserve_gib=10.0)["ok"] and \
        not dgr_shards.gate_memory([], 70000, held)["ok"] and \
        not dgr_shards.gate_memory(gpus[:1], 70000, [held[0], None])["ok"]
    checks["profiles"] = dgr_shards.candidates(2, "auto", 0.55) == [
        {"shards": 2, "memory": "auto", "keep_weights": True},
        {"shards": 1, "memory": [0.55], "keep_weights": True}] and dgr_shards.candidates(0, "", 0.55) == [] and \
        dgr_shards.candidates(2, "0.23,0.42", 0.55)[0]["memory"] == [0.23, 0.42]
    qwen3b = {"num_hidden_layers": 36, "num_attention_heads": 16, "num_key_value_heads": 2, "hidden_size": 2048}
    needed = dgr_shards.blocks_needed(VAL_BATCH_OFFICIAL, 4, MAX_TOKENS)  # 64 sequences of 4596 tokens
    fraction = dgr_shards.auto_fraction(70000, 20480, 11000.0)
    checks["cache_blocks"] = (needed, dgr_shards.block_bytes(qwen3b), MAX_TOKENS) == (18496, 589824, 4596) and \
        dgr_shards.blocks_enough(18682, needed) and not dgr_shards.blocks_enough(18681, needed) and \
        not dgr_shards.blocks_enough(None, needed) and dgr_shards.blocks_for(needed) == 20552 and \
        dgr_shards.parse_blocks(["(WorkerDict pid=7) INFO spmd_gpu_executor.py:140] # GPU blocks: 20110, "
                                 "# CPU blocks: 0\n", "x # GPU blocks: 20100, # CPU blocks: 0\n"]) == 20100 and \
        dgr_shards.parse_blocks(["nothing"]) is None and abs(fraction - 0.2222) < 1e-9 and \
        abs(dgr_shards.observed_footprint(70000, 19556, 0.2222, 0.5625) - 20493.2) < 1.0
    ticks = iter(range(100))
    seen = iter([False, False, True])
    waited = dgr_verl.wait_for_gate("/gate", limit=50, clock=lambda: next(ticks), sleep=lambda _: None,
                                    exists=lambda _: next(seen))
    checks["start_gate"] = waited > 0 and dgr_shards.has_event(['{"event": "ready", "time": 1.0}\n']) and \
        not dgr_shards.has_event(['{"event": "ready", "time"'])
    return checks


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
    add_common(sub.add_parser("g0b"))
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        passed, checks = selftest()
        print(json.dumps({"selftest": "PASS" if passed else "FAIL", "checks": checks}))
        return EXIT_PASS if passed else EXIT_STOP
    config = Config(args)
    if not os.path.isdir(config.sr1_root):
        print(json.dumps({"verdict": "REFUSED", "reason": f"{config.sr1_root} is not a directory"}))
        return EXIT_USAGE
    if args.command == "g0b":
        return run_g0b(config)
    return run_g0a_selftest(config) if args.selftest else run_g0a(config)


if __name__ == "__main__":
    sys.exit(main())
