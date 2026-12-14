"""sel_diag_v1: the orchestrator (protocol sections 2-5).

Subcommands: selftest, preflight, diag, main, train, chain, resume, status, unpack.
Exit codes as in jia_diag: 0 a research verdict, 1 validity or feasibility not met (still a reading), 2 refused before
starting, 3 stopped in a stage (partial bundle), 4 inputs missing or not matching; the last line is one JSON.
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
import tempfile
import time
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from work3 import jia_diag, jia_g0, sel_core, sel_prompts, sel_train
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, MIN_FREE_BYTES,
                           Infeasible, InputsFailed, Refused, StageFailed, Stages, ascii_json, ascii_lines,
                           code_fingerprint, disk_free, gpu_devices, gpu_refusals, json_lines, read_chunk, read_json,
                           reset_claims, sha256_file, spawn, stop_processes, utc_now, write_bundle, write_bytes,
                           write_failure, write_json)
from work3.mv_votes import credit, number
from work3.sel_core import PROTOCOL, plain

RUN_ID = re.compile(r"sel-(diag|(chs|sa|egs)-main|(chs|sa)-train)-[a-z0-9][a-z0-9-]{0,40}")
KINDS = ("diag", "main", "train")
STALL_AFTER = 12 * 3600  # v1.1 (operational): no wall-clock limit ends anything; this long without output is reported
CLOCK, SLEEP = time.time, time.sleep  # replaced by the tests
UNIT = {"sample": 250, "closed": 1000, "replay": 2000, "replay_check": 200, "adjudicate": 500, "score": 100,
        "build": 1000, "retrieve": 20000}
SEL_FILES = ("scripts/run_sel_diag.sh", "work3/sel_core.py", "work3/sel_prompts.py", "work3/sel_gpu.py",
             "work3/sel_train.py", "work3/sel_diag.py", "work3/sel_selftest.py")
CODE_FILES = SEL_FILES + tuple(path for path in jia_diag.CODE_FILES if path not in SEL_FILES)
EXTRA_PATHS = ("jia_runs", "backbone2", "ext_judge")
JIA_RUNS = {"v1": "jia-g0-run1b", "v2": "jia-g0-v2-run1"}
RESEARCH = set(sel_core.DIAG_VERDICTS[3:]) | {f"{d}_MAIN_{x}" for d in ("CHS", "SA", "EGS") for x in ("PASS", "FAIL")} \
    | {"CHS_TRAIN_GO", "CHS_TRAIN_NOSEARCH", "CHS_TRAIN_FAIL", "SA_TRAIN_GO", "SA_TRAIN_NOADV", "SA_TRAIN_FAIL"}
CHS_ARMS = ("chsrl", "nosearch")
SA_ARMS = ("sa", "ttrl")
CHECK_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Sizes:
    """The frozen sizes; only the tests and the self-test use smaller ones."""

    judge_per_set: int = 1000
    t0pp_per_set: int = sel_core.T0PP_PER_SET
    mt_cap: int = sel_core.MT_CAP
    tq_per_set: int = sel_core.TQ_PER_SET
    reps: int = sel_core.BOOT_REPS
    mc_subsets: int = sel_core.MC_SUBSETS
    replay_check: int = 100
    batch: int = sel_core.TRAIN_BATCH
    steps: int = sel_core.TRAIN_STEPS
    train_samples: int = sel_core.GROUP
    smoke_steps: int = sel_core.SMOKE_STEPS
    save_every: int = sel_core.SAVE_EVERY
    val_rows: int = sel_core.VAL_ROWS
    check_hashes: bool = True

    @property
    def episodes_needed(self):
        return self.batch * self.steps + self.val_rows


@dataclass
class Context:
    kind: str
    run: str
    directory: Path
    args: dict
    sizes: object
    fingerprint: str
    head: str
    stages: object = None
    files: dict = field(default_factory=dict)

    @property
    def work(self):
        return self.directory / self.kind


def kind_of(run_id):
    if run_id.startswith("sel-diag-"):
        return "diag", None
    direction = run_id.split("-")[1]
    return ("main" if "-main-" in run_id else "train"), direction


# ----------------------------------------------------------------------------- no wall-clock limit (v1.1)

def output_state(paths):
    """(entries, newest modification time in ns) of the files and directories under paths; missing ones are skipped."""
    count, newest = 0, 0
    for path in paths:
        path = Path(path)
        items = [path]
        if path.is_dir():
            with suppress(OSError):
                items += list(path.rglob("*"))
        for item in items:
            try:
                newest = max(newest, item.stat().st_mtime_ns)
            except OSError:
                continue
            count += 1
    return count, newest


class StallWatch:
    """Report-only hang detection (v1.1, operational). Progress is any change in the files under `paths`. After
    `after` seconds without progress a STALL warning goes to stderr and, given a run directory, to logs/stall.log and
    stall.json; again after every further `after` seconds while it lasts. It never stops a process, never fails or
    skips a stage and never changes a result."""

    def __init__(self, label, paths=(), directory=None, after=None):
        self.label, self.paths = label, [Path(path) for path in paths]
        self.directory = Path(directory) if directory else None
        self.after = STALL_AFTER if after is None else after
        self.state, self.last, self.warnings = output_state(self.paths), CLOCK(), 0

    def check(self):
        now, state = CLOCK(), output_state(self.paths)
        idle = now - self.last
        if state != self.state:
            if self.warnings:
                self.report("RESUMED", idle)
            self.state, self.last, self.warnings = state, now, 0
        elif idle >= self.after * (self.warnings + 1):
            self.warnings += 1
            self.report("STALL", idle)

    def report(self, state, idle):
        utc = utc_now()
        if state == "STALL":
            text = (f"{utc} STALL {self.label}: no new output for {int(idle)} s (threshold {self.after} s, warning "
                    f"{self.warnings}); nothing is stopped, the stage keeps running")
        else:
            text = f"{utc} RESUMED {self.label}: new output after {int(idle)} s without any"
        print("sel_diag: " + text, file=sys.stderr, flush=True)
        if self.directory is None:
            return
        with suppress(OSError, ValueError):
            log = self.directory / "logs" / "stall.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="ascii", errors="replace") as stream:
                stream.write(text + "\n")
            path = self.directory / "stall.json"
            found = read_json(path) if path.is_file() else {}
            labels = found.get("labels", {})
            total = labels.get(self.label, {}).get("warnings_total", 0) + (state == "STALL")
            labels[self.label] = {"state": state, "stalled": state == "STALL", "utc": utc,
                                  "seconds_without_output": int(idle), "threshold_seconds": self.after,
                                  "warnings_total": total, "action": "none (reported only)"}
            write_json(path, {"protocol": PROTOCOL, "updated_utc": utc, "labels": labels})


def wait_all(processes, label, watch=None, poll=5.0):
    """mv_core.wait_processes without its time limit (v1.1): wait for every process however long it takes. A non-zero
    exit stops the others and raises StageFailed; a stall is only reported."""
    try:
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes):
                raise StageFailed("WORKER_CRASH", f"{label}: worker exit codes {codes} (None: still running); "
                                                  "see logs/worker-*.log")
            if all(code == 0 for code in codes):
                return
            if watch is not None:
                watch.check()
            SLEEP(poll)
    finally:
        stop_processes(processes)


def run_untimed(command, label, directory=None, watch=(), poll=1.0, **options):
    """subprocess.run(capture_output=True, text=True) without a time limit (v1.1); a stall is only reported."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, **options)
        stall, delay = StallWatch(label, watch, directory), 0.01
        try:
            while process.poll() is None:
                stall.check()
                SLEEP(delay)
                delay = min(poll, delay * 2)
        finally:
            if process.poll() is None:  # only when this process itself is interrupted
                with suppress(ProcessLookupError):
                    process.kill()
                process.wait()
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(command, process.returncode, out.read().decode("utf-8", errors="replace"),
                                           err.read().decode("utf-8", errors="replace"))


def untimed_gpu_query():
    """rspo_inventory.query_gpus without its 60 s limit (v1.1)."""
    def run(*arguments):
        done = run_untimed(["nvidia-smi", *arguments, "--format=csv,noheader,nounits"], "nvidia-smi")
        if done.returncode:
            raise subprocess.CalledProcessError(done.returncode, done.args)
        return done.stdout

    return {"gpus": run("--query-gpu=index,name,memory.total,memory.used"),
            "apps": run("--query-compute-apps=pid,used_memory,gpu_uuid"),
            "uuids": run("--query-gpu=index,uuid"),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}


def repo_head():
    """mv_core.git_head without its 10 s limit (v1.1)."""
    try:
        done = run_untimed(["git", "rev-parse", "HEAD"], "git rev-parse", cwd=str(jia_diag.REPO))
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


# ----------------------------------------------------------------------------- the factory environment

class RealEnv(jia_diag.RealEnv):
    """Inputs, the GPU workers of sel_gpu, the Search-R1 trainer, its retriever and the empty stub server."""

    name = "factory"

    def __init__(self):
        super().__init__()
        self.stub, self.stub_level = None, None

    # v1.1: the inherited checks without their time limits ----------------------
    def gpu_refusals(self):
        return gpu_refusals(untimed_gpu_query)

    def devices(self):
        return gpu_devices(untimed_gpu_query)

    def probe(self, args, directory, train=True):
        """jia_diag.RealEnv.probe without its time limits: jia_train probe under the Search-R1 interpreter (CPU only,
        no GPU visible); returns the facts."""
        missing = [key for key in jia_diag.G1_PATHS if not args.get(key) or not Path(args[key]).exists()]
        if missing:
            raise Infeasible("INFEASIBLE_G1", "MISSING_G1_INPUTS", "missing: " + ", ".join(missing))
        script = args.get("searchr1_script") or str(Path(args["searchr1_repo"]) / "train_grpo.sh")
        out = Path(directory) / "trainer_probe.json"
        command = [args["searchr1_python"], "-m", "work3.jia_train", "probe", "--repo", args["searchr1_repo"],
                   "--script", script, "--out", str(out)]
        if args.get("retriever_python"):
            command += ["--server-python", args["retriever_python"]]
        environment = jia_diag.searchr1_env(args, directory, {"CUDA_VISIBLE_DEVICES": ""})
        done = run_untimed(command, "TRAINER-PROBE", watch=[out], cwd=str(directory), env=environment)
        if done.returncode or not out.is_file():
            raise Infeasible("INFEASIBLE_G1", "PROBE_FAILED",
                             f"jia_train probe exited {done.returncode}: {(done.stderr or done.stdout)[-1500:]}")
        facts = read_json(out)
        facts["server_imports"] = self._server_imports(args)
        if train:
            facts["train_data"] = self._train_rows(args, directory)
        return facts

    def _server_imports(self, args):
        python = args.get("retriever_python") or args["searchr1_python"]
        try:
            done = run_untimed([python, "-c", "import faiss, uvicorn, fastapi, torch, transformers; "
                                              "print(faiss.__version__)"], "SERVER-IMPORTS",
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        except (OSError, subprocess.SubprocessError) as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}
        return {"ok": done.returncode == 0, "python": python,
                "detail": (done.stdout.strip() if done.returncode == 0 else done.stderr[-500:])}

    def _train_rows(self, args, directory):
        code = ("import json,sys,pyarrow.parquet as pq; f=pq.ParquetFile(sys.argv[1]); "
                "print(json.dumps({'rows': f.metadata.num_rows, 'columns': f.schema_arrow.names}))")
        try:
            done = run_untimed([args["searchr1_python"], "-c", code, args["searchr1_train"]], "TRAIN-ROWS")
            return {"ok": done.returncode == 0, **json.loads(done.stdout.strip().splitlines()[-1])} \
                if done.returncode == 0 else {"ok": False, "error": done.stderr[-500:]}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}

    def ensure_retriever(self, ctx):
        """jia_diag.RealEnv.ensure_retriever without its 30-minute limit: wait until the server answers or exits."""
        if self.retriever is not None and self.retriever.poll() is None:
            return self.port
        reasons = self.gpu_refusals()
        if reasons:
            raise StageFailed("GPU_BUSY", "; ".join(reasons))
        plan, args = ctx.files["g1"]["plan"], ctx.args
        self.port = jia_diag.free_port()
        command = [args.get("retriever_python") or args["searchr1_python"], "-m", "work3.p0_launch", "serve",
                   "--port", str(self.port), "--", plan["server"], "--index_path", args["retriever_index"],
                   "--corpus_path", args["retriever_corpus"], "--topk", "3", "--retriever_name",
                   plan["retriever_name"], "--retriever_model", ctx.files["g1"]["backend"]["e5"]]
        if plan["faiss_gpu"]:
            command.append("--faiss_gpu")
        log = ctx.directory / "logs" / "retriever.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        environment = jia_diag.searchr1_env(args, ctx.directory / "g1",
                                            {"CUDA_VISIBLE_DEVICES": ",".join(self.devices())})
        with open(log, "ab") as stream:
            self.retriever = subprocess.Popen(command, cwd=str(Path(plan["server"]).parent), env=environment,
                                              stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        watch = StallWatch("RETRIEVER-START", [log], ctx.directory)
        while not jia_diag.retriever_ready(self.port):  # each attempt is one request; a slow answer is retried
            if self.retriever.poll() is not None:
                raise StageFailed("RETRIEVER_FAILED", f"the retrieval server exited {self.retriever.returncode}; "
                                                      "see logs/retriever.log")
            watch.check()
            SLEEP(10)
        return self.port

    def backend(self, args):
        from work3.rspo_inventory import r2_corpus, r3_shards, r5_e5, r7_checkpoints, stored_shards

        found = {}
        checks = {"R2": lambda: r2_corpus(args["corpus"]), "R5": lambda: r5_e5(args["e5"]),
                  "R7": lambda: r7_checkpoints(args.get("searchr1_ckpt"))}
        for name, check in checks.items():
            try:
                found[name] = check()
            except Exception as error:
                found[name] = {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
        if found["R2"].get("ok") and found["R5"].get("ok"):
            try:
                found["R3"] = r3_shards(args["index_root"], found["R5"]["files"], found["R2"]["range_sha256"])
            except Exception as error:
                found["R3"] = {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
        else:
            found["R3"] = {"ok": False, "error": "needs R2 and R5"}
        found["R7"]["ok"] = bool(found["R7"].get("usable"))
        failed = [name for name, value in found.items() if not value.get("ok")]
        if failed:
            raise InputsFailed("MISSING_INPUTS", "inputs not usable: " + ", ".join(failed))
        shards = stored_shards(args["index_root"])
        expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                            "encoder_version")}
        return {"policy": str(Path(found["R7"]["selected"]).resolve()), "e5": found["R5"]["path"],
                "corpus": found["R2"]["corpus"], "offsets": found["R2"]["offsets"],
                "shards": [{key: shard[key] for key in ("manifest", "vectors")} for shard in shards],
                "expected_manifest": expected}

    def read_rows(self, args, dataset, split):
        """(de-duplicated rows, read statistics, question keys of every valid row) of one FlashRAG file."""
        try:
            return jia_diag.read_set_all(args["data_root"], dataset, split)
        except ValueError as error:
            raise InputsFailed(getattr(error, "code", "DATA"), getattr(error, "detail", str(error))) from error

    def jia_run(self, args, label):
        """The entries, records and summary of one jia G0 run directory (v1 or v2)."""
        directory = Path(args.get("jia_runs") or jia_diag.run_root()) / JIA_RUNS[label]
        g0 = directory / "g0"
        if not (g0 / "e0.jsonl").is_file():
            raise InputsFailed(f"{label.upper()}_RUN_MISMATCH", f"{g0}/e0.jsonl is missing")
        e0, t0 = jia_g0.read_entries(g0 / "e0.jsonl"), jia_g0.read_entries(g0 / "t0.jsonl")
        try:
            records = jia_g0.collect(jia_g0.plan_units(g0, "g0a", e0))
        except StageFailed as error:
            raise InputsFailed(f"{label.upper()}_RUN_MISMATCH", str(error)) from error
        return {"e0": e0, "t0": t0, "records": records, "summary": read_json(g0 / "summary.json")}

    def run_gpu(self, ctx, phase, task, jobs, extra, policy):
        directory = ctx.work / "units" / phase
        units = plan_units(directory, jobs, UNIT[task])
        jobs_path = directory / "jobs.jsonl"
        if not jobs_path.is_file():
            write_bytes(jobs_path, "".join(json.dumps(job) + "\n" for job in jobs).encode("utf-8"))
        pending = [unit for unit in units if read_chunk(unit["path"]) is None]
        if pending:
            backend, settings = ctx.files["backend"], ctx.args["settings"]
            claims = directory / "claims"
            reset_claims(claims)
            processes = []
            for rank, device in enumerate(self.devices()):
                plan = {"protocol": PROTOCOL, "rank": rank, "task": task, "jobs": str(jobs_path), "units": units,
                        "claims": str(claims), "status": str(ctx.directory / "status" / f"{phase}-{rank}.json"),
                        "gpu_seed": sel_core.GPU_SEED, "policy": str(policy), "chat_kwargs": {},
                        "e5": backend["e5"], "shards": backend["shards"],
                        "expected_manifest": backend["expected_manifest"], "corpus": backend["corpus"],
                        "offsets": backend["offsets"],
                        "vllm": {"gpu_memory_utilization": settings["gpu_memory"],
                                 "max_num_seqs": settings["max_num_seqs"],
                                 "max_num_batched_tokens": settings["max_batched_tokens"]},
                        "search": {"doc_block": settings["search_doc_block"],
                                   "query_block": settings["search_query_block"], "cand": 64}, **extra}
                path = ctx.directory / "plans" / f"{phase}-{rank}.json"
                write_json(path, plan)
                processes.append(spawn("work3.sel_gpu", path, rank, device,
                                       ctx.directory / "logs" / f"worker-{phase}-{rank}.log"))
            watch = StallWatch(phase.upper(), [directory, ctx.directory / "status"], ctx.directory)
            wait_all(processes, phase.upper(), watch)
        return collect(units, task, extra)

    # training ---------------------------------------------------------------
    def prepare(self, ctx, rows, out_dir, seed, count, val_rows):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_path, result = out_dir / "rows.jsonl", out_dir / "prepare.json"
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        command = [ctx.args["searchr1_python"], "-m", "work3.sel_train", "prepare", "--template",
                   ctx.args["searchr1_train"], "--rows", str(rows_path), "--out", str(out_dir), "--seed", str(seed),
                   "--count", str(count), "--val-rows", str(val_rows), "--result", str(result)]
        done = run_untimed(command, "PREPARE", ctx.directory, [out_dir], cwd=str(jia_diag.REPO),
                           env=jia_diag.searchr1_env(ctx.args, ctx.work, {"CUDA_VISIBLE_DEVICES": ""}))
        if done.returncode or not result.is_file():
            raise Infeasible("INFEASIBLE_TRAIN", "DATA_SCHEMA", (done.stdout + done.stderr)[-1500:])
        return read_json(result)

    def ensure_stub(self, ctx, level):
        if self.stub is not None and self.stub.poll() is None and self.stub_level == level:
            return self.stub_port
        self.stop_stub()
        self.stub_port, self.stub_level = jia_diag.free_port(), level
        log = ctx.directory / "logs" / "stub.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as stream:
            self.stub = subprocess.Popen([sys.executable, "-m", "work3.sel_train", "stub", "--port",
                                          str(self.stub_port), "--level", str(level)], cwd=str(jia_diag.REPO),
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        watch = StallWatch("STUB-START", [log], ctx.directory)
        while not jia_diag.retriever_ready(self.stub_port, timeout=2):  # one request per attempt, then retried
            if self.stub.poll() is not None:
                raise StageFailed("STUB_FAILED", "the empty retrieval stub exited; see logs/stub.log")
            watch.check()
            SLEEP(1)
        return self.stub_port

    def stop_stub(self):
        if self.stub is not None:
            jia_diag.stop_processes([self.stub])
            self.stub = None

    def stop_services(self):
        super().stop_services()
        self.stop_stub()

    def train(self, ctx, label, data_dir, seed, extras, smoke, stub_level=None):
        """One launch of the Search-R1 GRPO trainer (objective grpo: jia's wrapper returns the advantages
        unchanged); resumes from its latest checkpoint after an interruption."""
        info, sizes = ctx.files["g1"], ctx.sizes
        directory = ctx.work / label
        ckpt, log = directory / "ckpt", directory / "advantage_log.txt"
        steps = sizes.smoke_steps if smoke else sizes.steps
        start = 0
        latest = max(jia_diag.checkpoint_steps(ckpt), default=0) if ckpt.is_dir() else 0
        if not smoke and latest >= steps and len(jia_diag.read_log(log)) >= steps:
            found = jia_diag.checkpoint_steps(ckpt)
            return {"rows": jia_diag.read_log(log), "nan": jia_diag.nan_lines(ctx.directory / "logs" / f"{label}.log"),
                    "checkpoint": str(found[steps]) if steps in found else None, "steps": sorted(found),
                    "overrides": [], "start_step": steps}
        if not smoke and info["plan"]["resume"] and latest:
            jia_diag.truncate_log(log, latest)
            start = latest
        else:
            shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        port = self.ensure_stub(ctx, stub_level) if stub_level else self.ensure_retriever(ctx)
        overrides = jia_diag.compose_overrides(info["plan"], model=info["start_model"], data_dir=data_dir,
                                               ckpt_dir=ckpt, hydra_dir=directory / "hydra", port=port, smoke=smoke,
                                               experiment=f"{ctx.run}-{label}", sizes=sizes)
        overrides = sel_train.adapt_overrides(overrides, info["plan"], seed=seed, extras=extras)
        settings = {"objective": "grpo", "tokenizer": info["start_model"], "log": str(log),
                    "epsilon": info["plan"]["epsilon"], "unbiased": info["plan"]["unbiased"], "start_step": start,
                    "overrides": overrides}
        settings_path = directory / f"settings-{start}.json"
        write_json(settings_path, settings)
        output = ctx.directory / "logs" / f"{label}.log"
        output.parent.mkdir(parents=True, exist_ok=True)
        environment = jia_diag.searchr1_env(ctx.args, ctx.work,
                                            {**jia_diag.script_environment(info["plan"]["assignments"]),
                                             "CUDA_VISIBLE_DEVICES": ",".join(self.devices())})
        with open(output, "ab") as stream:
            process = subprocess.Popen([ctx.args["searchr1_python"], "-m", "work3.jia_train", "train", "--settings",
                                        str(settings_path)], cwd=str(directory), env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        try:
            watch = StallWatch(label.upper(), [log, ckpt], ctx.directory)
            wait_all([process], label.upper(), watch, poll=15.0)
        except StageFailed as error:
            if smoke:
                raise Infeasible("INFEASIBLE_TRAIN", "SMOKE", f"{error}; see logs/{label}.log") from error
            raise
        finally:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            time.sleep(jia_diag.TRAINER_SETTLE)
        found = jia_diag.checkpoint_steps(ckpt)
        return {"rows": jia_diag.read_log(log), "nan": jia_diag.nan_lines(output),
                "checkpoint": str(found[steps]) if steps in found else None, "steps": sorted(found),
                "overrides": overrides, "start_step": start}

    def export(self, ctx, label):
        """The Hugging Face directory of the label's last checkpoint (merged when sharded)."""
        info, steps = ctx.files["g1"], ctx.sizes.steps
        directory = ctx.work / label
        found = jia_diag.checkpoint_steps(directory / "ckpt")
        if steps not in found:
            raise Infeasible("UNTESTABLE_TRAIN", "NO_CHECKPOINT", f"{label} has no checkpoint at step {steps}")
        source, plan = found[steps], info["plan"]
        if plan["checkpoint"] == "hf" and jia_diag.hf_ready(source):
            target = source
        else:
            actor = source / "actor" if (source / "actor").is_dir() else source
            target = directory / f"hf_step_{steps}"
            if not jia_diag.hf_ready(target):
                shutil.rmtree(target, ignore_errors=True)
                python = ctx.args["searchr1_python"]
                if plan["merge"] == "module":
                    command = [python, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--local_dir",
                               str(actor), "--target_dir", str(target)]
                else:
                    command = [python, plan["merger_script"], "--backend", "fsdp", "--local_dir", str(actor),
                               "--target_dir", str(target)]
                    if (actor / "huggingface").is_dir():
                        command += ["--hf_model_path", str(actor / "huggingface")]
                done = run_untimed(command, "MERGE", ctx.directory, [target], cwd=str(directory),
                                   env=jia_diag.searchr1_env(ctx.args, ctx.work, {"CUDA_VISIBLE_DEVICES": ""}))
                if done.returncode or not jia_diag.hf_ready(target):
                    raise StageFailed("MERGE_FAILED", (done.stderr or done.stdout)[-1500:])
        jia_diag.fill_tokenizer(target, info["start_model"])
        return str(target)


# ----------------------------------------------------------------------------- units

def plan_units(directory, jobs, size):
    return [{"name": f"{Path(directory).name}-{index:04d}", "path": str(Path(directory) / f"chunk-{index:04d}.jsonl"),
             "ids": [job["id"] for job in jobs[start:start + size]]}
            for index, start in enumerate(range(0, len(jobs), size))]


def row_key(task, row):
    """The job id a row belongs to: sample and closed rows carry the item (the job id of those tasks), the others
    their id."""
    return row.get("item") if task in ("sample", "closed") else row.get("id")


def rows_per_job(task, extra):
    if task == "sample":
        return (extra or {}).get("samples", 0) + (1 if (extra or {}).get("greedy") else 0)
    return 1


def collect(units, task=None, extra=None):
    """The rows of every unit; a missing or damaged chunk is UNIT_MISSING. v1.2: with `task`, a chunk whose rows are
    not exactly its planned jobs (an id missing, repeated or foreign, or the wrong number of rows per job) is moved
    aside as *.rejected, so that resume redoes the unit, and the stage stops with UNIT_MISMATCH."""
    rows = []
    for unit in units:
        found = read_chunk(unit["path"])
        if found is None:
            raise StageFailed("UNIT_MISSING", f"unit {unit['name']} is missing or damaged")
        if task is not None:
            counts, want = Counter(row_key(task, row) for row in found), rows_per_job(task, extra)
            planned = unit["ids"]
            if len(set(planned)) != len(planned) or set(counts) != set(planned) or \
                    any(counts[job] != want for job in planned):
                path = Path(unit["path"])
                with suppress(OSError):
                    path.replace(path.with_name(path.name + ".rejected"))
                raise StageFailed("UNIT_MISMATCH", f"unit {unit['name']}: {len(found)} rows of {len(counts)} jobs for "
                                                   f"{len(planned)} planned jobs ({want} rows each); moved aside")
        rows += found
    return rows


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def searched_trajectories(job):
    """The trajectories of a score job with at least one executed search (2.6: the t of mean_t)."""
    return sum(1 for traj in job["trajs"]
               if any(turn.get("action") == "search" and turn.get("query") for turn in traj["turns"]))


def row_problems(task, job, found, extra):
    """v1.2: what is wrong with the rows of one job (an empty list when nothing is)."""
    if task == "sample":
        out = []
        rollouts = sorted(row.get("rollout") for row in found if not row.get("greedy"))
        if rollouts != list(range(extra["samples"])):
            out.append(f"rollouts {rollouts[:4]}... of {extra['samples']}")
        if sum(1 for row in found if row.get("greedy")) != (1 if extra.get("greedy") else 0):
            out.append("greedy rows")
        return out
    row = found[0]
    if task == "closed":
        return [] if "answer" in row and "em" in row else ["no answer or em"]
    if task == "replay":
        out = [] if len(row.get("shown") or []) == len(job["queries"]) else ["observations differ from the searches"]
        if job.get("golden") is not None and "hit" not in row:
            out.append("no J4 hit")
        return out
    if task == "retrieve":
        return [] if row.get("query") == job["query"] and isinstance(row.get("docs"), list) else ["query or docs"]
    if task == "adjudicate":
        return [] if all(key in row for key in ("answer", "answered", "em")) else ["no answer"]
    if task == "score":
        deltas, keys = row.get("deltas"), sorted(cand["key"] for cand in job["cands"])
        if not isinstance(deltas, dict) or sorted(deltas) != keys:
            return ["scores of other candidates than planned"]
        want, out = searched_trajectories(job), []
        for key in keys:
            values = deltas[key]
            if not isinstance(values, list) or len(values) != want:
                out.append(f"{key}: {len(values) if isinstance(values, list) else None} deltas for {want} "
                           "trajectories with a search")
            elif not all(finite(value) for value in values):
                out.append(f"{key}: a non-finite delta")
        return out
    return []


def checked_rows(task, jobs, rows, extra):
    """v1.2: the rows of one GPU task are exactly its planned jobs, each complete (2.2-2.6); otherwise the stage stops
    with ROWS_MISMATCH (the run reads INCOMPLETE and writes no reading)."""
    by_job = {}
    for row in rows:
        by_job.setdefault(row_key(task, row), []).append(row)
    ids = [job["id"] for job in jobs]
    problems = [] if len(set(ids)) == len(ids) else ["repeated job ids"]
    foreign = sorted((str(key) for key in set(by_job) - set(ids)))
    if foreign:
        problems.append(f"{len(foreign)} rows of no planned job, e.g. {foreign[:3]}")
    want = rows_per_job(task, extra)
    for job in jobs:
        if len(problems) > 20:
            break
        found = by_job.get(job["id"], [])
        if len(found) != want:
            problems.append(f"{job['id']}: {len(found)} rows, {want} expected")
            continue
        problems += [f"{job['id']}: {text}" for text in row_problems(task, job, found, extra)]
    if problems:
        raise StageFailed("ROWS_MISMATCH", f"{task}: " + "; ".join(problems[:8]))
    return rows


def run_task(ctx, env, phase, task, jobs, extra, policy):
    """env.run_gpu, then checked_rows (v1.2: every stage reads only complete, planned rows)."""
    return checked_rows(task, jobs, env.run_gpu(ctx, phase, task, jobs, extra, policy), extra)


def verify_upstream(run_dir, stages, code="UPSTREAM_CHANGED"):
    """v1.2: the outputs that the stages of an earlier run recorded (stages/<STAGE>.json, with their SHA-256) are
    still there and unchanged; otherwise InputsFailed (a technical stop, no reading)."""
    run_dir = Path(run_dir)
    for stage in stages:
        try:
            data = read_json(run_dir / "stages" / f"{stage}.json")
        except (OSError, ValueError) as error:
            raise InputsFailed(code, f"{run_dir.name}: no readable marker of stage {stage}") from error
        if data.get("status") != "DONE":
            raise InputsFailed(code, f"{run_dir.name}: stage {stage} is not done")
        for relative, digest in data.get("outputs", {}).items():
            target = run_dir / relative
            if not target.is_file() or sha256_file(target) != digest:
                raise InputsFailed(code, f"{run_dir.name}/{relative} differs from what stage {stage} recorded")


def data_files(env, args, pairs):
    """(rows by dataset/split, statistics without the samples) of FlashRAG files."""
    rows, files = {}, {}
    for dataset, split in pairs:
        found, stats, _keys = env.read_rows(args, dataset, split)
        label = f"{dataset}/{split}"
        rows[label], files[label] = found, {key: value for key, value in stats.items() if key != "samples"}
    return rows, files


def check_v1_files(files, recorded=None):
    """2.2: the four FlashRAG files have the frozen SHA-256 (and, v1.2, the one an earlier run recorded)."""
    changed = [label for label, digest in jia_g0.V1_DATA_SHA256.items()
               if files.get(label, {}).get("sha256") != digest or
               (recorded is not None and recorded.get(label, {}).get("sha256") != digest)]
    if changed:
        raise InputsFailed("INPUTS_CHANGED", "data files differ: " + ", ".join(changed))


def recheck_files(env, args, recorded):
    """v1.2 (2.2: "此后各阶段必须一致"): every data file the main table recorded is read again and must be unchanged:
    the four files of 2.2 (INPUTS_CHANGED) and the five further evaluation files (MT_INPUTS_CHANGED)."""
    rows, files = data_files(env, args, sel_core.TRAIN_FILES + sel_core.MT_DATASETS)
    check_v1_files(files, recorded)
    changed = [label for label, stats in files.items() if label not in jia_g0.V1_DATA_SHA256 and
               stats != recorded.get(label)]
    if changed:
        raise InputsFailed("MT_INPUTS_CHANGED", "evaluation files differ from the main table's: " + ", ".join(changed))
    return rows


# ----------------------------------------------------------------------------- small helpers

def write_lines(path, rows):
    write_bytes(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def load_lines(path):
    return json_lines(Path(path).read_text(encoding="utf-8"))


def job_id(*parts):
    return "|".join(str(part) for part in parts)


def compact(record, collection):
    return {"collection": collection, "item": record["item"], "dataset": record["dataset"],
            "rollout": record["rollout"], "greedy": bool(record.get("greedy")), "answer": record.get("answer"),
            "key": record.get("key"), "em": record.get("em", 0), "closing_answer": bool(record.get("closing_answer")),
            "mean_logprob": record.get("mean_logprob"), "gen_tokens": record.get("gen_tokens"),
            "turns": [{"action": turn.get("action"), "query": turn.get("query")} for turn in record.get("turns", [])]}


def queries_of(record):
    return [turn["query"] for turn in record.get("turns", []) if turn.get("action") == "search" and turn.get("query")]


def group(records):
    out = {}
    for row in records:
        if not row.get("greedy"):
            out.setdefault(row["item"], []).append(row)
    return out


def correct_of(entry):
    return sel_core.gold_keys(entry["golden"])


def shown_table(replay_rows):
    return {(row["item"], row["rollout"]): row for row in replay_rows}


def docs_for_key(pool, shown, key, limit):
    """POOL evidence: documents shown to the trajectories voting `key`, by rollout, turn and rank, de-duplicated."""
    docs, seen = [], set()
    for row in pool:
        if sel_core.vote_of(row) != key:
            continue
        for turn in (shown.get((row["item"], row["rollout"])) or {}).get("shown", []):
            for doc in turn:
                if doc not in seen:
                    seen.add(doc)
                    docs.append(doc)
    return docs[:limit]


def all_docs(pool, shown, limit=sel_prompts.NOCAND_DOCS):
    docs, seen = [], set()
    for row in pool:
        for turn in (shown.get((row["item"], row["rollout"])) or {}).get("shown", []):
            for doc in turn:
                if doc not in seen:
                    seen.add(doc)
                    docs.append(doc)
    return docs[:limit]


def shuffled(cands, collection, item, arm):
    found = list(cands)
    random.Random(sel_core.sel_seed("order", collection, item, arm)).shuffle(found)
    return found


def arm_jobs(collection, entry, pool, cands, shown, arms, pool_limit=3, nosearch=False):
    jobs = []
    for arm in arms:
        base = {"id": job_id(arm, entry["item"]), "item": entry["item"], "arm": arm, "question": entry["question"],
                "golden": entry["golden"]}
        if arm == "USC":
            base.update(mode="usc", answers=[row["answer"].strip() for row in pool if sel_core.vote_of(row)])
        elif not cands:
            base.update(mode="nocand", nocand_docs=all_docs(pool, shown))
        elif arm.startswith("chs"):
            use = shuffled(cands, collection, entry["item"], "chs")
            base.update(mode="chs", cands=use, hyp=False, nosearch=nosearch,
                        pool_docs={cand["key"]: docs_for_key(pool, shown, cand["key"], sel_prompts.POOL_DOCS_CHS)
                                   for cand in use})
        else:
            use = shuffled(cands[:1] if arm == "VERIFY" else cands, collection, entry["item"], arm)
            evidence = arm in ("POOL", "BOTH", "VERIFY", "EXT")
            base.update(mode="adj", cands=use, hyp=arm in ("HYP", "BOTH", "VERIFY", "EXT"),
                        pool_docs={cand["key"]: docs_for_key(pool, shown, cand["key"], pool_limit) for cand in use}
                        if evidence else {})
        jobs.append(base)
    return jobs


def score_job(entry, pool, cands, shown):
    """v1.1: every trajectory carries its replayed observations, so scoring never searches."""
    return {"id": job_id("EGS", entry["item"]), "item": entry["item"], "question": entry["question"],
            "cands": [{"key": cand["key"], "surface": cand["surface"]} for cand in cands],
            "trajs": [{"rollout": row["rollout"], "turns": row["turns"],
                       "shown": (shown.get((row["item"], row["rollout"])) or {}).get("shown", [])} for row in pool]}


def fill_hyp(ctx, env, phase, jobs, policy):
    """v1.1: the HYP template queries of all jobs retrieved in one batched task; each job gets hyp_docs."""
    queries = sorted({sel_prompts.hyp_query(job["question"], cand["surface"])
                      for job in jobs if job.get("hyp") for cand in job["cands"]})
    found = {}
    if queries:
        rows = run_task(ctx, env, phase, "retrieve", [{"id": f"{index:07d}", "query": query}
                                                    for index, query in enumerate(queries)], {}, policy)
        found = {row["query"]: row["docs"] for row in rows}
    for job in jobs:
        if job.get("hyp"):
            job["hyp_docs"] = {cand["key"]: found[sel_prompts.hyp_query(job["question"], cand["surface"])]
                               for cand in job["cands"]}
    return jobs


def replay_job(collection, record, golden=None):
    job = {"id": job_id(collection, record["item"], record["rollout"]), "item": record["item"],
           "rollout": record["rollout"], "answer": record.get("answer"), "queries": queries_of(record)}
    if golden is not None:
        job["golden"] = golden
    return job


def pools_of(entries, records, k):
    grouped = group(records)
    return {entry["item"]: sel_core.pool_records(grouped.get(entry["item"], []), k) for entry in entries}


def em_table(rows):
    return {(row["arm"], row["item"]): row for row in rows}


def egs_em(entry, pool, cands, deltas, lam, nocand_row):
    """(em, answered) of EGS. v1.2: missing scores are never read as "no evidence" (2.6 keeps S(h) = ln v(h) only for
    the pools without a trajectory that searched, whose score rows hold empty lists): they stop the reading."""
    if not sel_core.is_triggered(pool):
        return sel_core.em_of(sel_core.majority_answer(pool), set(correct_of(entry))), True
    if not cands:
        if nocand_row is None:
            raise StageFailed("ROWS_MISMATCH", f"{entry['item']}: no NOCAND answer for EGS")
        return nocand_row["em"], nocand_row["answered"]
    if deltas is None or any(cand["key"] not in deltas for cand in cands):
        raise StageFailed("SCORES_MISSING", f"{entry['item']}: EGS scores are missing")
    chosen = sel_core.egs_choice(cands, deltas, lam)
    return sel_core.em_of(chosen["surface"], set(correct_of(entry))), True


def arm_row(table, arm, item):
    """The adjudication row of a triggered question; v1.2: a missing row stops the reading."""
    row = table.get((arm, item))
    if row is None:
        raise StageFailed("ROWS_MISMATCH", f"{arm} {item}: no adjudication row")
    return row


def arm_em(entry, pool, table, arm):
    """(em, answered) of an adjudication arm; untriggered pools answer with the majority key."""
    if not sel_core.is_triggered(pool):
        return sel_core.em_of(sel_core.majority_answer(pool), set(correct_of(entry))), True
    row = arm_row(table, arm, entry["item"])
    return row["em"], row["answered"]


def gpu_ready(env):
    reasons = env.gpu_refusals()
    if reasons:
        raise StageFailed("GPU_BUSY", "; ".join(reasons))


# ----------------------------------------------------------------------------- diag (2.2-2.10)

def same_number(mine, recorded):
    if isinstance(recorded, dict) and "exact" in recorded:
        return f"{mine.numerator}/{mine.denominator}" == recorded["exact"]
    if isinstance(recorded, (int, float)):
        return round(float(mine), 6) == round(float(recorded), 6)
    return False


def find_reading(summary, questions):
    """The reading dict of all questions (keys pass@64 and maj@64) anywhere in a jia G0 summary."""
    stack = [summary]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("questions") == questions and "pass@64" in node and "maj@64" in node:
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def recheck_run(run, label):
    """Pass@64 and Maj@64 recomputed from the run's records (its own votes: closing answers count) against its
    summary; the records must also keep every turn's query."""
    code = f"{label.upper()}_RUN_MISMATCH"
    grouped = group(run["records"])
    total_pass, total_maj = Fraction(0), Fraction(0)
    for entry in run["e0"]:
        rows = sorted(grouped.get(entry["item"], []), key=lambda row: row["rollout"])
        if [row["rollout"] for row in rows] != list(range(sel_core.K_FULL)):
            raise InputsFailed(code, f"{entry['item']}: rollouts {len(rows)} of {sel_core.K_FULL}")
        correct = set(correct_of(entry))
        keys = [row.get("key") for row in rows]
        total_pass += int(any(key is not None and key in correct for key in keys))
        total_maj += credit(keys, correct)
    n = len(run["e0"])
    reading = find_reading(run["summary"], n)
    if reading is None:
        raise InputsFailed(code, "the run summary has no all-question reading of pass@64 and maj@64")
    mine = {"pass@64": total_pass / n, "maj@64": total_maj / n}
    if not (same_number(mine["pass@64"], reading["pass@64"]) and same_number(mine["maj@64"], reading["maj@64"])):
        raise InputsFailed(code, f"recomputed {plain(mine)} differ from the summary")
    if any("query" not in turn for row in run["records"] for turn in row.get("turns", [])):
        raise InputsFailed("NO_QUERIES", f"the {label} records do not keep the queries of the turns")
    return {"questions": n, "pass@64": plain(mine["pass@64"]), "maj@64": plain(mine["maj@64"])}


def stage_diag(ctx, env, stage):
    work, sizes, args = ctx.work, ctx.sizes, ctx.args
    info_path = work / "inputs.json"
    if stage == "D_INPUTS":
        backend = env.backend(args)
        files, train_rows = {}, {}
        for dataset, split in (("nq", "test"), ("nq", "train"), ("hotpotqa", "dev"), ("hotpotqa", "train")):
            rows, stats, _keys = env.read_rows(args, dataset, split)
            files[f"{dataset}/{split}"] = {key: value for key, value in stats.items() if key != "samples"}
            if split == "train":
                train_rows[dataset] = rows
        changed = [label for label, digest in jia_g0.V1_DATA_SHA256.items() if files[label].get("sha256") != digest]
        if changed:
            raise InputsFailed("INPUTS_CHANGED", "data files differ: " + ", ".join(changed))
        judge, records, rechecks, t0_qkeys = [], [], {}, set()
        for label in ("v1", "v2"):
            run = env.jia_run(args, label)
            code = f"{label.upper()}_RUN_MISMATCH"
            hashing = jia_g0.set_sha256_v1 if label == "v1" else jia_g0.set_sha256
            wants = (sel_core.E0_SHA256, sel_core.T0_SHA256) if label == "v1" else (sel_core.E0P_SHA256,
                                                                                    sel_core.T0P_SHA256)
            if sizes.check_hashes and (hashing("e0", run["e0"]) != wants[0] or hashing("t0", run["t0"]) != wants[1]):
                raise InputsFailed(code, f"the {label} E0 or T0 set hash differs from the frozen value")
            for dataset in sel_core.JUDGE_DATASETS:
                count = sum(1 for entry in run["e0"] if entry["dataset"] == dataset)
                if count != sizes.judge_per_set:
                    raise InputsFailed(code, f"{label} {dataset}: {count} questions, {sizes.judge_per_set} expected")
            rechecks[label] = recheck_run(run, label)
            judge += [{**entry, "collection": label, "cell": f"{label}-{entry['dataset']}"} for entry in run["e0"]]
            records += [compact(row, label) for row in run["records"]]
            t0_qkeys |= {entry["qkey"] for entry in run["t0"]}
        if len({entry["item"] for entry in judge}) != len(judge):
            raise InputsFailed("SET_COLLISION", "an item is in both v1 E0 and v2 E0'")
        try:
            t0pp, counts = sel_core.build_t0pp(train_rows, t0_qkeys, sizes.t0pp_per_set)
        except sel_core.SetShort as error:
            raise Infeasible("INFEASIBLE_DIAG", "SET_SHORT", str(error)) from error
        write_lines(work / "judge.jsonl", judge)
        write_lines(work / "judge_records.jsonl", records)
        write_lines(work / "t0pp.jsonl", t0pp)
        write_json(work / "t0_qkeys.json", sorted(t0_qkeys))
        info = {"backend": backend, "files": files, "rechecks": rechecks, "t0pp_counts": counts,
                "sets": {"judge": {"questions": len(judge), "sha256": sel_core.set_sha256("judge", judge)},
                         "t0pp": {"questions": len(t0pp), "sha256": sel_core.set_sha256("t0pp", t0pp)}}}
        write_json(info_path, info)
        ctx.files["diag"] = info
        return ["diag/inputs.json", "diag/judge.jsonl", "diag/judge_records.jsonl", "diag/t0pp.jsonl",
                "diag/t0_qkeys.json"], None
    info = ctx.files.setdefault("diag", read_json(info_path))
    ctx.files["backend"] = info["backend"]
    policy = info["backend"]["policy"]
    judge = load_lines(work / "judge.jsonl")
    t0pp = load_lines(work / "t0pp.jsonl")
    if stage == "D_SAMPLE":
        gpu_ready(env)
        rows = run_task(ctx, env, "t0pp-sample", "sample", [{**entry, "id": entry["item"]} for entry in t0pp],
                           {"collection": "t0pp", "samples": sel_core.K_POOL, "greedy": False}, policy)
        write_lines(work / "t0pp_records.jsonl", [compact(row, "t0pp") for row in rows])
        jobs = [{**entry, "id": entry["item"]} for entry in judge]
        greedy = run_task(ctx, env, "judge-greedy", "sample", jobs,
                          {"collection": "judge", "samples": 0, "greedy": True}, policy)
        write_lines(work / "greedy.jsonl", [compact(row, "judge") for row in greedy])
        closed = run_task(ctx, env, "judge-closed", "closed", jobs, {}, policy)
        write_lines(work / "closed.jsonl", closed)
        return ["diag/t0pp_records.jsonl", "diag/greedy.jsonl", "diag/closed.jsonl"], None
    records = load_lines(work / "judge_records.jsonl")
    t0pp_records = load_lines(work / "t0pp_records.jsonl")
    if stage == "D_REPLAY":
        gpu_ready(env)
        queries = sorted({query for row in records for query in queries_of(row)})
        chosen = random.Random(sel_core.sel_seed("replaycheck")).sample(queries, min(sizes.replay_check, len(queries)))
        check = run_task(ctx, env, "replay-check", "replay_check",
                            [{"id": str(index), "query": query} for index, query in enumerate(chosen)], {}, policy)
        write_json(work / "replay_check.json", {"queries": len(check), "same": sum(1 for row in check if row["same"])})
        if not all(row["same"] for row in check):
            raise InputsFailed("REPLAY_NONDETERMINISTIC", "a replayed top 3 differed between two searches")
        gap = sgap_items(judge, records)
        golden = {entry["item"]: entry["golden"] for entry in judge}
        jobs = [replay_job("judge", row, golden[row["item"]]) for row in records
                if row["rollout"] < sel_core.K_POOL or row["item"] in gap]
        jobs += [replay_job("t0pp", row) for row in t0pp_records if row["rollout"] < sel_core.K_POOL]
        rows = run_task(ctx, env, "replay", "replay", jobs, {}, policy)
        write_lines(work / "replay.jsonl", rows)
        return ["diag/replay_check.json", "diag/replay.jsonl"], None
    replay = load_lines(work / "replay.jsonl")
    shown_judge = shown_table([row for row in replay if row["id"].startswith("judge|")])
    shown_t0pp = shown_table([row for row in replay if row["id"].startswith("t0pp|")])
    if stage == "D_LAMBDA":
        gpu_ready(env)
        pools = pools_of(t0pp, t0pp_records, sel_core.K_POOL)
        jobs, scores = [], []
        for entry in t0pp:
            pool = pools[entry["item"]]
            if not sel_core.is_triggered(pool):
                continue
            cands = sel_core.candidates(pool)
            jobs += arm_jobs("t0pp", entry, pool, cands, shown_t0pp, ("POOL",))
            if cands:
                scores.append(score_job(entry, pool, cands, shown_t0pp))
        adjudicated = run_task(ctx, env, "t0pp-adjudicate", "adjudicate", jobs, {}, policy)
        scored = run_task(ctx, env, "t0pp-score", "score", scores, {}, policy)
        write_lines(work / "t0pp_arms.jsonl", adjudicated)
        write_lines(work / "t0pp_egs.jsonl", scored)
        table, deltas = em_table(adjudicated), {row["item"]: row["deltas"] for row in scored}
        means = {}
        for lam in sel_core.LAMBDAS:
            total = 0
            for entry in t0pp:
                pool = pools[entry["item"]]
                cands = sel_core.candidates(pool)
                row = table.get(("POOL", entry["item"]))
                total += egs_em(entry, pool, cands, deltas.get(entry["item"]), lam, row)[0]
            means[lam] = Fraction(total, len(t0pp))
        lam = sel_core.choose_lambda(means)
        write_json(work / "lambda.json", {"lambda": str(lam), "scores": {str(key): plain(value)
                                                                          for key, value in means.items()}})
        return ["diag/t0pp_arms.jsonl", "diag/t0pp_egs.jsonl", "diag/lambda.json"], None
    lam = Fraction(read_json(work / "lambda.json")["lambda"])
    if stage == "D_ARMS":
        gpu_ready(env)
        pools = pools_of(judge, records, sel_core.K_POOL)
        jobs, scores = [], []
        for entry in judge:
            pool = pools[entry["item"]]
            if not sel_core.is_triggered(pool):
                continue
            cands = sel_core.candidates(pool)
            jobs += arm_jobs(entry["collection"], entry, pool, cands, shown_judge, ("POOL", "HYP", "BOTH", "VERIFY"))
            if cands:
                scores.append(score_job(entry, pool, cands, shown_judge))
        fill_hyp(ctx, env, "judge-retrieve", jobs, policy)
        write_lines(work / "arms.jsonl", run_task(ctx, env, "judge-adjudicate", "adjudicate", jobs, {}, policy))
        write_lines(work / "egs.jsonl", run_task(ctx, env, "judge-score", "score", scores, {}, policy))
        return ["diag/arms.jsonl", "diag/egs.jsonl"], None
    if stage == "D_READ":
        summary, verdict, reason = read_diag(ctx, judge, records, t0pp, t0pp_records, replay, lam)
        summary.update(protocol=PROTOCOL, trial="diag", verdict=verdict, reason=reason, sets=info["sets"],
                       rechecks=info["rechecks"], **{"lambda": str(lam)})
        write_json(work / "summary.json", plain(summary))
        return ["diag/summary.json", "diag/examples.jsonl"], verdict
    if stage == "D_B2":
        write_json(work / "backbone2.json", backbone2_reading(ctx, env, judge))
        return ["diag/backbone2.json"], None
    raise ValueError(stage)


def sgap_items(judge, records):
    grouped = group(records)
    gap = set()
    for entry in judge:
        rows = sorted(grouped.get(entry["item"], []), key=lambda row: row["rollout"])
        keys, correct = [sel_core.vote_of(row) for row in rows], set(correct_of(entry))
        if any(key is not None and key in correct for key in keys) and credit(keys, correct) < 1:
            gap.add(entry["item"])
    return gap


DECOMPOSITION_CLASSES = ("untriggered", "no_candidates", "gold_in_h", "gold_lost", "no_gold")


def pool_class(pool, cands, correct):
    """v1.2 (descriptive): untriggered; triggered without candidates; a gold key in H; a gold vote in P8 but not in H
    (lost to the top 3); no gold vote in P8."""
    correct = set(correct)
    if not sel_core.is_triggered(pool):
        return "untriggered"
    if not cands:
        return "no_candidates"
    if any(cand["key"] in correct for cand in cands):
        return "gold_in_h"
    return "gold_lost" if sel_core.pass_indicator(pool, correct) else "no_gold"


def outside_h(answer, cands):
    """Whether an adjudication answer is none of the candidates of H (2.6 allows a new answer)."""
    key = sel_core.normalize_answer(answer) if answer else ""
    return bool(key) and key not in {cand["key"] for cand in cands}


def decomposition(rows, arms):
    """v1.2, descriptive only (never in a gate or the decision): per arm and class of question, the questions, the sum
    of em - MAJ@8 credit and its share of the mean, the answers outside H, and how often a question whose MAJ@8 credit
    is 1 becomes wrong or one whose credit is 0 becomes right. The class sums add up to the arm's mean difference."""
    out, n = {}, len(rows)
    for arm in arms:
        classes = {}
        for row in rows:
            part = classes.setdefault(row["class"], {"questions": 0, "sum_minus_maj8": Fraction(0), "outside_h": 0,
                                                     "right_made_wrong": 0, "wrong_made_right": 0})
            difference = row["em"][arm] - row["maj8"]
            part["questions"] += 1
            part["sum_minus_maj8"] += difference
            part["outside_h"] += int(bool(row["outside"].get(arm)))
            part["right_made_wrong"] += int(row["maj8"] == 1 and row["em"][arm] == 0)
            part["wrong_made_right"] += int(row["maj8"] == 0 and row["em"][arm] == 1)
        total = sum((part["sum_minus_maj8"] for part in classes.values()), Fraction(0))
        for part in classes.values():
            part["share_of_mean"] = part["sum_minus_maj8"] / n
        out[arm] = {"mean_minus_maj8": total / n if n else None,
                    "classes": {name: classes[name] for name in DECOMPOSITION_CLASSES if name in classes}}
    return out


def forced_counts(table, arms):
    """v1.2 (descriptive): per arm, the adjudications, how many needed the forced turn and how many forced turns gave
    a search instead of an answer (read as bottom)."""
    out = {}
    for (arm, _item), row in table.items():
        if arm in arms:
            part = out.setdefault(arm, {"jobs": 0, "forced": 0, "forced_invalid": 0, "unanswered": 0})
            part["jobs"] += 1
            part["forced"] += int(bool(row.get("forced")))
            part["forced_invalid"] += int(bool(row.get("forced_invalid")))
            part["unanswered"] += int(not row.get("answered"))
    return out


def read_diag(ctx, judge, records, t0pp, t0pp_records, replay, lam):
    """(summary, verdict, reason) of D_READ: validity first, then H8, J1-J5, G1-G3 and the decision table."""
    work, sizes = ctx.work, ctx.sizes
    pools = pools_of(judge, records, sel_core.K_POOL)
    arms = em_table(load_lines(work / "arms.jsonl"))
    deltas = {row["item"]: row["deltas"] for row in load_lines(work / "egs.jsonl")}
    closed = {row["item"]: row for row in load_lines(work / "closed.jsonl")}
    missing = [entry["item"] for entry in judge if entry["item"] not in closed]
    if missing:  # v1.2: a missing closed-book answer is never read as a wrong one
        raise StageFailed("ROWS_MISMATCH", f"{len(missing)} judge questions have no closed-book answer, "
                                           f"e.g. {missing[:3]}")
    rows, answers, examples = [], {arm: [] for arm in ("POOL", "HYP", "BOTH")}, []
    for entry in judge:
        pool, correct = pools[entry["item"]], correct_of(entry)
        cands = sel_core.candidates(pool)
        triggered = sel_core.is_triggered(pool)
        em, outside = {}, {}
        for arm in ("POOL", "HYP", "BOTH", "VERIFY"):
            em[arm], ok = arm_em(entry, pool, arms, arm)
            if arm in answers:
                answers[arm].append(ok)
            if triggered and cands:
                outside[arm] = outside_h(arm_row(arms, arm, entry["item"]).get("answer"), cands)
        em["EGS"], _ok = egs_em(entry, pool, cands, deltas.get(entry["item"]), lam, arms.get(("POOL", entry["item"])))
        rows.append({"item": entry["item"], "dataset": entry["dataset"], "cell": entry["cell"], "em": em,
                     "maj8": sel_core.maj_credit(pool, correct), "pass8": sel_core.pass_indicator(pool, correct),
                     "triggered": triggered,
                     "s2": triggered and any(cand["key"] in correct for cand in cands),
                     "closed_correct": bool(closed[entry["item"]]["em"]),
                     "class": pool_class(pool, cands, correct), "outside": outside})
        if triggered and len(examples) < 20:
            examples.append({"item": entry["item"], "candidates": [cand["surface"] for cand in cands],
                             "gold": correct[:3], "answers": {arm: arms.get((arm, entry["item"]), {}).get("answer")
                                                              for arm in ("POOL", "HYP", "BOTH", "VERIFY")},
                             "em": em})
    n = len(rows)
    rates = {arm: Fraction(sum(1 for ok in values if ok), n) for arm, values in answers.items()}
    summary = {"questions": n, "triggered": sum(1 for row in rows if row["triggered"]), "answer_rates": rates,
               "means": {arm: sum((row["em"][arm] for row in rows), Fraction(0)) / n
                         for arm in ("POOL", "HYP", "BOTH", "VERIFY", "EGS")},
               "maj8": sum((row["maj8"] for row in rows), Fraction(0)) / n}
    if not all(1000 * sum(1 for ok in values if ok) >= 995 * n for values in answers.values()):
        (work / "examples.jsonl").write_bytes(b"")  # 2.7: no reading is written when validity fails
        return {"questions": n, "answer_rates": rates}, "UNTESTABLE_DIAG", "METHOD_ANSWER_RATE"
    (work / "examples.jsonl").write_bytes(ascii_lines(plain(examples)))
    value, ok = sel_core.headroom(rows)
    summary["h8"] = value
    if not ok:
        return summary, "UNTESTABLE_NO_HEADROOM", "H8_BELOW_0.08"
    summary["readings"] = readings_j(ctx, judge, records, replay)
    summary["decomposition"] = decomposition(rows, ("POOL", "HYP", "BOTH", "VERIFY", "EGS"))  # v1.2, descriptive
    summary["forced_turns"] = forced_counts(arms, ("POOL", "HYP", "BOTH", "VERIFY"))  # v1.2, descriptive
    t0pools = pools_of(t0pp, t0pp_records, sel_core.K_POOL)
    t0arms = em_table(load_lines(work / "t0pp_arms.jsonl"))
    t0rows = [{"em": {"POOL": arm_em(entry, t0pools[entry["item"]], t0arms, "POOL")[0]},
               "maj8": sel_core.maj_credit(t0pools[entry["item"]], correct_of(entry))} for entry in t0pp]
    gates = {"G2": sel_core.gate_g2(rows, sizes.reps), "G3": sel_core.gate_g3(rows, t0rows, sizes.reps),
             "G1": sel_core.gate_g1(rows, sizes.reps)}
    summary["gates"] = gates
    verdict, reason = sel_core.decide(gates["G1"], gates["G2"], gates["G3"])
    summary["readings"]["J5"] = {"value": gates["G3"]["s2_mean"], "passed": gates["G3"]["b"]}
    return summary, verdict, reason


def readings_j(ctx, judge, records, replay):
    grouped = group(records)
    keys64, corrects = {}, {}
    for entry in judge:
        rows = sorted(grouped[entry["item"]], key=lambda row: row["rollout"])
        keys64[entry["item"]] = [sel_core.vote_of(row) for row in rows]
        corrects[entry["item"]] = correct_of(entry)
    out = {}
    sg = sel_core.sg16(keys64, corrects, "judge", ctx.sizes.mc_subsets)
    ub = sel_core.sg16(keys64, corrects, "judge", ctx.sizes.mc_subsets, fill_bottom=True)
    out["J1"] = {"sg16": sg, "sg16_upper": ub, "overturned": ub < Fraction(8, 100)}
    out["J2"] = sel_core.j2_share(keys64, corrects)
    greedy = {row["item"]: row for row in load_lines(ctx.work / "greedy.jsonl")}
    missing = [entry["item"] for entry in judge if entry["item"] not in greedy]
    if missing:  # v1.2: a missing greedy trajectory is never read as a wrong one
        raise StageFailed("ROWS_MISMATCH", f"{len(missing)} judge questions have no greedy trajectory")
    greedy_em, maj64 = {}, {}
    for dataset in sel_core.JUDGE_DATASETS:
        items = [entry for entry in judge if entry["dataset"] == dataset]
        greedy_em[dataset] = Fraction(sum(greedy[entry["item"]].get("em", 0) for entry in items), len(items))
        maj64[dataset] = sum((credit(keys64[entry["item"]], set(corrects[entry["item"]])) for entry in items),
                             Fraction(0)) / len(items)
    out["J3"] = sel_core.j3(greedy_em, maj64)
    hits = {(row["item"], row["rollout"]): row for row in replay if row["id"].startswith("judge|")}
    gap = sgap_items(judge, records)
    counts, full = {"U": 0, "I": 0}, {"U": 0, "I": 0}
    for entry in judge:
        if entry["item"] not in gap:
            continue
        correct = set(corrects[entry["item"]])
        for row in grouped[entry["item"]]:
            key = sel_core.vote_of(row)
            if key is None or key in correct:
                continue
            found = hits.get((row["item"], row["rollout"]))
            if found is None:  # v1.2: every wrong valid sample of S_gap was replayed
                raise StageFailed("ROWS_MISMATCH", f"{row['item']} rollout {row['rollout']}: not replayed")
            if not found.get("eligible"):
                continue
            counts["U" if found.get("hit") else "I"] += 1
            full["U" if found.get("hit_full") else "I"] += 1
    out["J4"] = sel_core.j4(counts)  # v1.2: on what the agent saw (each observation cut to 500 tokens)
    judged = [row for row in replay if row["id"].startswith("judge|")]
    out["J4"]["descriptive"] = {"on_whole_documents": sel_core.j4(full),
                                "observations": sum(len(row.get("shown") or []) for row in judged),
                                "observations_cut": sum(row.get("turns_cut", 0) for row in judged)}
    return out


def backbone2_reading(ctx, env, judge):
    """2.14: descriptive only, after the verdict; failures are recorded, never raised."""
    try:
        gpu_ready(env)
        policy = ctx.args["backbone2"]
        entries = [entry for entry in judge if entry["collection"] == "v2"]
        records = [compact(row, "b2") for row in run_task(
            ctx, env, "b2-sample", "sample", [{**entry, "id": entry["item"]} for entry in entries],
            {"collection": "b2", "samples": sel_core.K_POOL, "greedy": False}, policy)]
        replay = run_task(ctx, env, "b2-replay", "replay", [replay_job("b2", row) for row in records], {}, policy)
        shown = shown_table(replay)
        pools = pools_of(entries, records, sel_core.K_POOL)
        jobs = []
        for entry in entries:
            pool = pools[entry["item"]]
            if sel_core.is_triggered(pool):
                jobs += arm_jobs("b2", entry, pool, sel_core.candidates(pool), shown, ("POOL", "HYP", "BOTH"))
        fill_hyp(ctx, env, "b2-retrieve", jobs, policy)
        table = em_table(run_task(ctx, env, "b2-adjudicate", "adjudicate", jobs, {}, policy))
        means = {"MAJ8": Fraction(0), "POOL": Fraction(0), "HYP": Fraction(0), "BOTH": Fraction(0)}
        for entry in entries:
            pool = pools[entry["item"]]
            means["MAJ8"] += sel_core.maj_credit(pool, correct_of(entry))
            for arm in ("POOL", "HYP", "BOTH"):
                means[arm] += arm_em(entry, pool, table, arm)[0]
        return plain({"descriptive": True, "questions": len(entries),
                      "means": {arm: value / len(entries) for arm, value in means.items()}})
    except Exception as error:  # descriptive: never changes the run
        return {"descriptive": True, "error": f"{type(error).__name__}: {error}"[:1500]}


# ----------------------------------------------------------------------------- main tables (2.11)

MAIN_ARMS = ("POOL", "HYP", "BOTH", "VERIFY", "USC")
DIAG_UPSTREAM = ("D_INPUTS", "D_LAMBDA", "D_READ")
MAIN_UPSTREAM = ("M_INPUTS", "M_READ")


def run_state(root, run_id):
    """(verdict, directory) of a finished sel run, or (None, directory)."""
    directory = Path(root) / str(run_id)
    for kind in KINDS:
        path = directory / kind / "summary.json"
        if path.is_file():
            with suppress(ValueError, OSError):
                return read_json(path).get("verdict"), directory
    return None, directory


def stage_main(ctx, env, stage):
    work, sizes, args = ctx.work, ctx.sizes, ctx.args
    direction = args["direction"]
    diag_dir = ctx.directory.parent / args["diag_run"]
    info_path = work / "inputs.json"
    if stage == "M_INPUTS":
        verify_upstream(diag_dir, DIAG_UPSTREAM)  # v1.2: the diagnosis read is the one its stages recorded
        diag = read_json(diag_dir / "diag" / "inputs.json")
        judge = load_lines(diag_dir / "diag" / "judge.jsonl")
        exclude = {entry["qkey"] for entry in judge}
        files, eval_rows = {}, {}
        for dataset, split in sel_core.TRAIN_FILES:
            _rows, stats, keys = env.read_rows(args, dataset, split)
            files[f"{dataset}/{split}"] = {key: value for key, value in stats.items() if key != "samples"}
            exclude |= keys
        for dataset, split in sel_core.MT_DATASETS:
            rows, stats, _keys = env.read_rows(args, dataset, split)
            files[f"{dataset}/{split}"] = {key: value for key, value in stats.items() if key != "samples"}
            eval_rows[dataset] = rows
        check_v1_files(files, diag["files"])  # v1.2: 2.2 holds for the main table too
        try:
            mt, counts = sel_core.build_mt(eval_rows, exclude, sizes.mt_cap)
        except sel_core.SetShort as error:
            raise Infeasible("INFEASIBLE_MAIN", "SET_SHORT", str(error)) from error
        write_lines(work / "mt.jsonl", mt)
        info = {"backend": diag["backend"], "files": files, "counts": counts, "diag_run": args["diag_run"],
                "lambda": read_json(diag_dir / "diag" / "lambda.json")["lambda"],
                "sets": {"mt": {"questions": len(mt), "sha256": sel_core.set_sha256("mt", mt)}}}
        write_json(info_path, info)
        ctx.files["main"] = info
        return ["main/inputs.json", "main/mt.jsonl"], None
    info = ctx.files.setdefault("main", read_json(info_path))
    ctx.files["backend"] = info["backend"]
    policy = info["backend"]["policy"]
    mt = load_lines(work / "mt.jsonl")
    if stage == "M_SAMPLE":
        gpu_ready(env)
        rows = run_task(ctx, env, "mt-sample", "sample", [{**entry, "id": entry["item"]} for entry in mt],
                           {"collection": "mt", "samples": sel_core.K_MAIN, "greedy": False, "logprobs": True}, policy)
        write_lines(work / "records.jsonl", [compact(row, "mt") for row in rows])
        return ["main/records.jsonl"], None
    records = load_lines(work / "records.jsonl")
    if stage == "M_REPLAY":
        gpu_ready(env)
        rows = run_task(ctx, env, "mt-replay", "replay", [replay_job("mt", row) for row in records
                                                         if row["rollout"] < sel_core.K_POOL], {}, policy)
        write_lines(work / "replay.jsonl", rows)
        return ["main/replay.jsonl"], None
    replay = load_lines(work / "replay.jsonl")
    shown = shown_table(replay)
    pools = pools_of(mt, records, sel_core.K_POOL)
    if stage == "M_ARMS":
        gpu_ready(env)
        jobs, scores, ext = [], [], []
        for entry in mt:
            pool = pools[entry["item"]]
            if not sel_core.is_triggered(pool):
                continue
            cands = sel_core.candidates(pool)
            jobs += arm_jobs("mt", entry, pool, cands, shown, MAIN_ARMS)
            if direction == "egs" and cands:
                scores.append(score_job(entry, pool, cands, shown))
            if args.get("ext_judge"):
                ext += arm_jobs("mt", entry, pool, cands, shown, ("EXT",))
        fill_hyp(ctx, env, "mt-retrieve", jobs + ext, policy)
        outputs = ["main/arms.jsonl"]
        write_lines(work / "arms.jsonl", run_task(ctx, env, "mt-adjudicate", "adjudicate", jobs, {}, policy))
        if scores:
            write_lines(work / "egs.jsonl", run_task(ctx, env, "mt-score", "score", scores, {}, policy))
            outputs.append("main/egs.jsonl")
        if ext:
            write_lines(work / "ext.jsonl", run_task(ctx, env, "mt-ext", "adjudicate", ext, {}, args["ext_judge"]))
            outputs.append("main/ext.jsonl")
        return outputs, None
    if stage == "M_READ":
        summary, verdict, reason = read_main(ctx, mt, records, replay, Fraction(info["lambda"]))
        summary.update(protocol=PROTOCOL, trial="main", direction=direction, verdict=verdict, reason=reason,
                       sets=info["sets"], counts=info["counts"], diag_run=args["diag_run"])
        write_json(work / "summary.json", plain(summary))
        return ["main/summary.json", "main/examples.jsonl", "main/pools.jsonl"], verdict
    if stage == "M_B2":
        write_json(work / "backbone2.json", backbone2_main(ctx, env, mt))
        return ["main/backbone2.json"], None
    raise ValueError(stage)


def rgv_from_replay(pool, shown, correct):
    """The RGV-weighted vote over P8 (weights from the replay, v1.2: on what each trajectory saw)."""
    keys = [sel_core.vote_of(row) for row in pool]
    weights = []
    for row, key in zip(pool, keys):
        found = shown.get((row["item"], row["rollout"]))
        if found is None:  # v1.2: a missing replay row is never read as weight 0
            raise StageFailed("ROWS_MISMATCH", f"{row['item']} rollout {row['rollout']}: not replayed")
        weights.append(Fraction(*found["rgv"]) if key is not None else Fraction(0))
    value = sel_core.weighted_credit(keys, weights, set(correct))
    return credit(keys, set(correct)) if value is None else value


def baseline_credits(pool, shown, correct):
    """v1.2 (2.4: on an untriggered question every method outputs the top key, exactly MAJ@8): RGV@8 and CONF@8 of the
    frozen gate (rgv8, conf8) follow the trigger rule; the always-weighted votes are kept as descriptive columns."""
    rgv_all, conf_all = rgv_from_replay(pool, shown, correct), sel_core.conf_credit(pool, correct)
    if sel_core.is_triggered(pool):
        return {"rgv8": rgv_all, "conf8": conf_all, "rgv8_all": rgv_all, "conf8_all": conf_all}
    majority = sel_core.maj_credit(pool, correct)
    return {"rgv8": majority, "conf8": majority, "rgv8_all": rgv_all, "conf8_all": conf_all}


def main_costs(mt, pools, records, arms, egs_rows, method_arms):
    """v1.2 (2.11, descriptive): per data set and arm the logical cost of running that method alone: adjudications,
    prompt and generated tokens, forced turns and HYP template searches (one per candidate of H for HYP and BOTH, one
    for VERIFY); EGS's teacher-forced scorings; MAJ@16's extra trajectories over P8. Beside them the searches the
    shared batch actually ran (distinct template queries)."""
    by_item = {entry["item"]: entry for entry in mt}
    out = {}

    def cell(dataset, arm):
        return out.setdefault(dataset, {}).setdefault(arm, {"adjudications": 0, "prompt_tokens": 0, "gen_tokens": 0,
                                                             "forced": 0, "hyp_searches": 0})

    for (arm, item), row in arms.items():
        if arm not in method_arms:
            continue
        part = cell(by_item[item]["dataset"], arm)
        part["adjudications"] += 1
        part["prompt_tokens"] += row.get("prompt_tokens", 0)
        part["gen_tokens"] += row.get("gen_tokens", 0)
        part["forced"] += int(bool(row.get("forced")))
    shared = {}
    for entry in mt:
        pool = pools[entry["item"]]
        cands = sel_core.candidates(pool) if sel_core.is_triggered(pool) else []
        for arm, count in (("HYP", len(cands)), ("BOTH", len(cands)), ("VERIFY", min(1, len(cands)))):
            if arm in method_arms and count:
                cell(entry["dataset"], arm)["hyp_searches"] += count
        shared.setdefault(entry["dataset"], set()).update(sel_prompts.hyp_query(entry["question"], cand["surface"])
                                                          for cand in cands)
    for row in egs_rows:
        dataset = by_item[row["item"]]["dataset"]
        part = out.setdefault(dataset, {}).setdefault("EGS", {"scored_questions": 0, "scorings": 0})
        part["scored_questions"] += 1
        part["scorings"] += sum(len(values) for values in (row.get("logprobs") or {}).values())
    for row in records:
        if sel_core.K_POOL <= row.get("rollout", -1) < sel_core.K_MAIN:
            part = out.setdefault(by_item[row["item"]]["dataset"], {}).setdefault(
                "MAJ16_extra", {"trajectories": 0, "gen_tokens": 0, "searches": 0})
            part["trajectories"] += 1
            part["gen_tokens"] += row.get("gen_tokens") or 0
            part["searches"] += len(queries_of(row))
    for dataset, queries in shared.items():
        out.setdefault(dataset, {})["shared_hyp_searches_run"] = len(queries)
    return {name: out[name] for name in sorted(out)}


def read_main(ctx, mt, records, replay, lam):
    work, direction = ctx.work, ctx.args["direction"]
    shown = shown_table(replay)
    pools = pools_of(mt, records, sel_core.K_POOL)
    pools16 = pools_of(mt, records, sel_core.K_MAIN)
    arms = em_table(load_lines(work / "arms.jsonl"))
    egs = {row["item"]: row["deltas"] for row in load_lines(work / "egs.jsonl")} if (work / "egs.jsonl").is_file() \
        else {}
    ext = em_table(load_lines(work / "ext.jsonl")) if (work / "ext.jsonl").is_file() else {}
    method = sel_core.METHOD_ARM[direction]
    rows, answered, saved, examples = [], [], [], []
    for entry in mt:
        pool, correct = pools[entry["item"]], correct_of(entry)
        cands = sel_core.candidates(pool)
        em, outside = {}, {}
        for arm in MAIN_ARMS:
            em[arm], ok = arm_em(entry, pool, arms, arm)
            if arm == method:
                answered.append(ok)
            if sel_core.is_triggered(pool) and cands:
                outside[arm] = outside_h(arm_row(arms, arm, entry["item"]).get("answer"), cands)
        if direction == "egs":
            em["EGS"], ok = egs_em(entry, pool, cands, egs.get(entry["item"]), lam, arms.get(("POOL", entry["item"])))
            answered.append(ok)
        if ext:
            em["EXT"], _ok = arm_em(entry, pool, ext, "EXT")
        row = {"item": entry["item"], "dataset": entry["dataset"], "em": em,
               "maj8": sel_core.maj_credit(pool, correct), "maj16": sel_core.maj_credit(pools16[entry["item"]], correct),
               **baseline_credits(pool, shown, correct), "triggered": sel_core.is_triggered(pool),
               "class": pool_class(pool, cands, correct), "outside": outside}
        rows.append(row)
        pool_row = arms.get(("POOL", entry["item"]))
        saved.append({"item": entry["item"], "dataset": entry["dataset"], "question": entry["question"],
                      "golden": entry["golden"], "triggered": row["triggered"], "cands": cands,
                      "majority": sel_core.majority_answer(pool) if not row["triggered"] else
                      (cands[0]["surface"] if cands else None),
                      "pool_answer": pool_row["answer"] if pool_row else None, "both_em": em["BOTH"],
                      "pool_docs": {cand["key"]: docs_for_key(pool, shown, cand["key"], sel_prompts.POOL_DOCS_CHS)
                                    for cand in cands}, "nocand_docs": all_docs(pool, shown),
                      "records": [{"item": item_row["item"], "rollout": item_row["rollout"],
                                   "answer": item_row["answer"], "key": item_row["key"],
                                   "closing_answer": False} for item_row in pool]})
    write_lines(work / "pools.jsonl", saved)
    n = len(rows)
    valid = 1000 * sum(1 for ok in answered if ok) >= 995 * n
    if not valid:
        (work / "examples.jsonl").write_bytes(b"")
        return {"questions": n, "answer_rate": Fraction(sum(1 for ok in answered if ok), n)}, \
            *sel_core.main_verdict(direction, False, None)
    table = {}
    names = sorted({row["dataset"] for row in rows})
    columns = ["maj8", "maj16", "rgv8", "conf8", "rgv8_all", "conf8_all"] + sorted(rows[0]["em"]) if rows else []
    for name in names:
        part = [row for row in rows if row["dataset"] == name]
        table[name] = {"questions": len(part), "triggered": sum(1 for row in part if row["triggered"])}
        for column in columns:
            values = [row[column] if column in row else row["em"][column] for row in part]
            table[name][column] = sum((Fraction(value) for value in values), Fraction(0)) / len(part)
    gate = sel_core.gate_main(rows, method, ctx.sizes.reps)
    verdict, reason = sel_core.main_verdict(direction, True, gate)
    examples = [{"item": row["item"], "em": row["em"], "maj8": row["maj8"]} for row in rows if row["triggered"]][:20]
    (work / "examples.jsonl").write_bytes(ascii_lines(plain(examples)))
    egs_rows = load_lines(work / "egs.jsonl") if (work / "egs.jsonl").is_file() else []
    costs = main_costs(mt, pools, records, arms, egs_rows, MAIN_ARMS)
    notes = {"rgv8_conf8": "rgv8 and conf8 (in M3) equal MAJ@8 on untriggered questions (2.4); rgv8_all and conf8_all "
                           "weight every question (descriptive)",
             "maj16": "MAJ@16 votes over all 16 samples of every question, with no trigger rule (2.4, descriptive)",
             "decomposition": "descriptive only (v1.2), never in a gate"}
    return {"questions": n, "method": method, "table": table, "gate": gate, "costs": costs,
            "decomposition": decomposition(rows, sorted(rows[0]["em"]) if rows else []),
            "forced_turns": forced_counts(arms, MAIN_ARMS), "notes": notes}, verdict, reason


def backbone2_main(ctx, env, mt):
    try:
        gpu_ready(env)
        policy = ctx.args["backbone2"]
        records = [compact(row, "b2") for row in run_task(
            ctx, env, "b2-sample", "sample", [{**entry, "id": entry["item"]} for entry in mt],
            {"collection": "b2", "samples": sel_core.K_MAIN, "greedy": False, "logprobs": True}, policy)]
        replay = run_task(ctx, env, "b2-replay", "replay", [replay_job("b2", row) for row in records
                                                           if row["rollout"] < sel_core.K_POOL], {}, policy)
        shown = shown_table(replay)
        pools = pools_of(mt, records, sel_core.K_POOL)
        jobs = []
        for entry in mt:
            pool = pools[entry["item"]]
            if sel_core.is_triggered(pool):
                jobs += arm_jobs("b2", entry, pool, sel_core.candidates(pool), shown, MAIN_ARMS)
        fill_hyp(ctx, env, "b2-retrieve", jobs, policy)
        table = em_table(run_task(ctx, env, "b2-adjudicate", "adjudicate", jobs, {}, policy))
        out = {}
        for entry in mt:
            pool, part = pools[entry["item"]], out.setdefault(entry["dataset"], {"questions": 0})
            part["questions"] += 1
            part["MAJ8"] = part.get("MAJ8", Fraction(0)) + sel_core.maj_credit(pool, correct_of(entry))
            for arm in MAIN_ARMS:
                part[arm] = part.get(arm, Fraction(0)) + arm_em(entry, pool, table, arm)[0]
        for part in out.values():
            for key in list(part):
                if key != "questions":
                    part[key] = part[key] / part["questions"]
        return plain({"descriptive": True, "datasets": out})
    except Exception as error:
        return {"descriptive": True, "error": f"{type(error).__name__}: {error}"[:1500]}


# ----------------------------------------------------------------------------- training (2.12, 2.13)

def train_labels(direction, sizes):
    if direction == "chs":
        return [(arm, seed) for arm in CHS_ARMS for seed in sel_core.SEEDS]
    return [(arm, seed) for arm in SA_ARMS for seed in sel_core.SEEDS] + [("gold", 1)]


def train_stages(direction):
    prefix = "C" if direction == "chs" else "S"
    first = ("C_POOLS", "C_PREP", "C_SMOKE") if direction == "chs" else ("S_LABELS", "S_PREP", "S_SMOKE")
    middle = tuple(f"{prefix}_TRAIN_{arm}_{seed}" for arm, seed in train_labels(direction, None))
    return first + middle + (f"{prefix}_EVAL", f"{prefix}_READ")


CURVE_KEYS = ("reward_mean", "response_length_mean")


def log_problems(label, rows):
    """v1.2 (section 4, train_curves.json): every logged step carries a finite mean reward and response length."""
    for row in rows:
        for key in CURVE_KEYS:
            if not finite(row.get(key)):
                return [f"{label} step {row.get('step')}: {key} is {row.get(key)!r}"]
    return []


def smoke_problems(logs, sizes):
    problems = []
    for label, rows in logs.items():
        if [row.get("step") for row in rows] != list(range(1, sizes.smoke_steps + 1)):
            problems.append(f"{label}: steps {[row.get('step') for row in rows]}")
            continue
        problems += log_problems(label, rows)
        for row in rows:
            if not row.get("grpo_check") or row.get("grpo_max_abs_diff", 1.0) > CHECK_TOLERANCE:
                problems.append(f"{label} step {row['step']}: grpo recomputation differs")
            if not row.get("adv_finite"):
                problems.append(f"{label} step {row['step']}: non-finite advantages")
            if row.get("groups") != sizes.batch:
                problems.append(f"{label} step {row['step']}: {row.get('groups')} groups")
    hashes = {label: [row.get("questions_sha256") for row in rows] for label, rows in logs.items()}
    if not problems and len({json.dumps(value) for value in hashes.values()}) > 1:
        problems.append("the arms saw different questions in the smoke steps")
    return problems


def trainer_inventory(ctx, env, need_turns):
    facts = env.probe(ctx.args, ctx.work)
    plan, reasons, warnings = jia_diag.trainer_plan(facts, ctx.sizes)
    if not facts.get("server_imports", {}).get("ok"):
        reasons.append("the retriever interpreter cannot import faiss, uvicorn and fastapi")
    extras = {}
    if need_turns:
        script = [f"{key}={jia_diag.resolve(value, plan['assignments'])}" for key, value in plan["script_overrides"]]
        extras, more = sel_train.chs_extras(plan, script)
        reasons += more
    write_json(ctx.work / "trainer_inventory.json", jia_diag.inventory_record(facts, plan, reasons, warnings))
    if reasons:
        raise Infeasible("INFEASIBLE_TRAIN", "TRAINER_KEYS", "; ".join(reasons)[:1500])
    return plan, warnings, extras


def stage_train(ctx, env, stage):
    work, sizes, args = ctx.work, ctx.sizes, ctx.args
    direction = args["direction"]
    main_dir = ctx.directory.parent / args["main_run"]
    main_info = read_json(main_dir / "main" / "inputs.json")
    diag_dir = ctx.directory.parent / main_info["diag_run"]
    info_path = work / "inputs.json"
    ctx.files["backend"] = main_info["backend"]
    policy = main_info["backend"]["policy"]
    verify_upstream(main_dir, MAIN_UPSTREAM)  # v1.2: pools, MT and the main verdict as the main table recorded them
    verify_upstream(diag_dir, ("D_INPUTS",))
    pools = load_lines(main_dir / "main" / "pools.jsonl")
    if stage == "C_POOLS":
        gpu_ready(env)
        exclude = set(read_json(diag_dir / "diag" / "t0_qkeys.json"))
        exclude |= {entry["qkey"] for entry in load_lines(diag_dir / "diag" / "t0pp.jsonl")}
        exclude |= {entry["qkey"] for entry in load_lines(diag_dir / "diag" / "judge.jsonl")}
        exclude |= {entry["qkey"] for entry in load_lines(main_dir / "main" / "mt.jsonl")}
        rows_by_file = recheck_files(env, args, main_info["files"])  # v1.2: the statistics are checked, not dropped
        train_rows = {dataset: rows_by_file[f"{dataset}/{split}"] for dataset, split in sel_core.TRAIN_FILES}
        try:
            tq, _counts = sel_core.build_tq(train_rows, exclude, sizes.tq_per_set)
        except sel_core.SetShort as error:
            raise Infeasible("INFEASIBLE_TRAIN", "SET_SHORT", str(error)) from error
        write_lines(work / "tq.jsonl", tq)
        records = [compact(row, "tq") for row in run_task(
            ctx, env, "tq-sample", "sample", [{**entry, "id": entry["item"]} for entry in tq],
            {"collection": "tq", "samples": sel_core.K_POOL, "greedy": False}, policy)]
        replay = run_task(ctx, env, "tq-replay", "replay", [replay_job("tq", row) for row in records], {}, policy)
        shown, grouped = shown_table(replay), pools_of(tq, records, sel_core.K_POOL)
        episodes = []
        for entry in sorted(tq, key=lambda entry: sel_core.sel_key("ep", entry["item"])):
            pool = grouped[entry["item"]]
            cands = sel_core.candidates(pool)
            if len(cands) >= 2:
                episodes += arm_jobs("tq", entry, pool, cands, shown, ("chs",))
        built = run_task(ctx, env, "tq-build", "build", episodes, {}, policy) if episodes else []
        kept = [row for row in built if row["tokens"] <= sel_train.CHS_START]
        if len(kept) < sizes.episodes_needed:
            raise Infeasible("INFEASIBLE_TRAIN", "EPISODES_SHORT",
                             f"{len(kept)} episodes fit, {sizes.episodes_needed} needed")
        write_lines(work / "episodes.jsonl", [{"item": row["item"], "prompt": row["prompt"], "target": row["golden"]}
                                              for row in kept])
        return ["train/tq.jsonl", "train/episodes.jsonl"], None
    if stage == "S_LABELS":
        recheck_files(env, args, main_info["files"])  # v1.2: the data files are those of the main table
        labels, excluded = [], {"no_valid_votes": 0, "empty_sa_label": 0}
        for row in pools:
            ttrl = row["cands"][0]["surface"] if row["cands"] else None
            if ttrl is None:  # 2.13: questions without a valid vote leave both arms
                excluded["no_valid_votes"] += 1
                continue
            sa = row["pool_answer"] if row["triggered"] else row["majority"]
            if not sa:  # no pseudo-label to train on; left out of both arms (same questions)
                excluded["empty_sa_label"] += 1
                continue
            labels.append({"item": row["item"], "dataset": row["dataset"], "question": row["question"],
                           "golden": row["golden"], "sa": sa, "ttrl": ttrl})
        write_lines(work / "labels.jsonl", labels)
        # v1.2: the filter is for training only; S_EVAL and S_READ use the whole MT (2.13)
        write_json(work / "labels_counts.json", {"mt_questions": len(pools), "training_questions": len(labels),
                                                  "excluded_from_training": excluded,
                                                  "evaluation": "the whole MT (2.13)"})
        return ["train/labels.jsonl", "train/labels_counts.json"], None
    if stage in ("C_PREP", "S_PREP"):
        plan, warnings, extras = trainer_inventory(ctx, env, direction == "chs")
        count = sizes.batch * (sizes.steps + 4)
        data = {}
        if direction == "chs":
            rows = [{"prompt": row["prompt"], "target": row["target"]} for row in load_lines(work / "episodes.jsonl")]
            for seed in sel_core.SEEDS:
                data[f"s{seed}"] = env.prepare(ctx, rows, work / "data" / f"s{seed}",
                                               sel_core.sel_seed("order", "chs", seed), count, sizes.val_rows)
        else:
            labels = load_lines(work / "labels.jsonl")
            for arm, seed in train_labels("sa", sizes):
                target = (lambda row: row["golden"]) if arm == "gold" else (lambda row, arm=arm: [row[arm]])
                rows = [{"prompt": sel_prompts.agent_prompt(row["question"]), "target": target(row)} for row in labels]
                data[f"{arm}-s{seed}"] = env.prepare(ctx, rows, work / "data" / f"{arm}-s{seed}",
                                                     sel_core.sel_seed("order", "sa", seed), count, sizes.val_rows)
        info = {"plan": plan, "warnings": warnings, "extras": extras, "data": data, "backend": main_info["backend"],
                "start_model": policy, "main_run": args["main_run"]}
        write_json(info_path, info)
        ctx.files["g1"] = info
        return ["train/inputs.json", "train/trainer_inventory.json"], None
    info = ctx.files.setdefault("g1", read_json(info_path))
    extras = info["extras"]
    if stage in ("C_SMOKE", "S_SMOKE"):
        gpu_ready(env)
        logs, record = {}, {}
        if direction == "chs":
            logs["chsrl"] = env.train(ctx, "smoke-chsrl", work / "data" / "s1", sel_core.trainer_seed("chs", "chsrl", 1),
                                      extras, True)["rows"]
            level, problems = None, ["not run"]
            for level in (1, 2):
                try:
                    rows = env.train(ctx, f"smoke-nosearch-{level}", work / "data" / "s1",
                                     sel_core.trainer_seed("chs", "nosearch", 1), extras, True, stub_level=level)["rows"]
                except Infeasible:
                    rows = []
                problems = smoke_problems({"chsrl": logs["chsrl"], "nosearch": rows}, sizes)
                if not problems:
                    logs["nosearch"] = rows
                    break
            record["stub_level"] = level if not problems else None
        else:
            for arm, seed in (("sa", 1), ("ttrl", 1), ("gold", 1)):
                logs[arm] = env.train(ctx, f"smoke-{arm}", work / "data" / f"{arm}-s{seed}",
                                      sel_core.trainer_seed("sa", arm, seed), {}, True)["rows"]
            problems = smoke_problems(logs, sizes)
        record.update(problems=problems, logs=logs)
        write_json(work / "smoke.json", record)
        if problems:
            raise Infeasible("INFEASIBLE_TRAIN", "SMOKE", "; ".join(problems)[:1500])
        return ["train/smoke.json"], None
    if "_TRAIN_" in stage:
        _prefix, _train, arm, seed = stage.split("_")
        seed = int(seed)
        label = f"train-{arm}-{seed}"
        if direction == "chs":
            data_dir = work / "data" / f"s{seed}"
            level = read_json(work / "smoke.json").get("stub_level") if arm == "nosearch" else None
            result = env.train(ctx, label, data_dir, sel_core.trainer_seed("chs", arm, seed), extras, False,
                               stub_level=level)
        else:
            result = env.train(ctx, label, work / "data" / f"{arm}-s{seed}", sel_core.trainer_seed("sa", arm, seed),
                               {}, False)
        problems = jia_diag.train_check(result["rows"], result["nan"], result["checkpoint"], sizes)
        problems += log_problems(label, result["rows"])  # v1.2
        (work / f"train_log_{arm}_{seed}.txt").write_bytes(ascii_lines(result["rows"]))
        write_json(work / f"train_{arm}_{seed}.json", {"label": label, "problems": problems, "nan": result["nan"],
                                                        "checkpoints": result["steps"],
                                                        "start_step": result["start_step"],
                                                        "overrides": result.get("overrides")})  # v1.2 (section 4)
        if problems:
            raise Infeasible("UNTESTABLE_TRAIN", "TRAIN_INVALID", f"{label}: " + "; ".join(problems))
        jia_diag.prune_checkpoints(work / label / "ckpt", sizes.steps)
        return [f"train/train_{arm}_{seed}.json", f"train/train_log_{arm}_{seed}.txt"], None
    if stage == "C_EVAL":
        env.stop_services()
        gpu_ready(env)
        outputs = []
        for arm, seed in train_labels("chs", sizes):
            model = env.export(ctx, f"train-{arm}-{seed}")
            jobs = []
            for row in pools:
                if not row["triggered"]:
                    continue
                entry = {"item": row["item"], "question": row["question"], "golden": row["golden"]}
                cands = row["cands"]
                if cands:
                    use = shuffled(cands, "mt", row["item"], "chs")
                    jobs.append({"id": job_id(f"{arm}-{seed}", row["item"]), "item": row["item"],
                                 "arm": f"{arm}-{seed}", "question": row["question"], "golden": row["golden"],
                                 "mode": "chs", "cands": use, "hyp": False, "nosearch": arm == "nosearch",
                                 "pool_docs": row["pool_docs"]})
                else:
                    jobs.append({**entry, "id": job_id(f"{arm}-{seed}", row["item"]), "arm": f"{arm}-{seed}",
                                 "mode": "nocand", "nocand_docs": row["nocand_docs"]})
            name = f"eval_{arm}_{seed}.jsonl"
            write_lines(work / name, run_task(ctx, env, f"eval-{arm}-{seed}", "adjudicate", jobs, {}, model))
            outputs.append(f"train/{name}")
        return outputs, None
    if stage == "S_EVAL":
        env.stop_services()
        gpu_ready(env)
        # v1.2 (2.13): every model answers the whole MT, not only the questions with training labels
        entries = [{"id": row["item"], "item": row["item"], "dataset": row["dataset"], "question": row["question"],
                    "golden": row["golden"]} for row in pools]
        outputs = []
        for arm, seed in [("init", 0)] + train_labels("sa", sizes):
            model = policy if arm == "init" else env.export(ctx, f"train-{arm}-{seed}")
            rows = run_task(ctx, env, f"eval-{arm}-{seed}", "sample", entries,
                               {"collection": f"eval-{arm}", "samples": 0, "greedy": True}, model)
            name = f"eval_{arm}_{seed}.jsonl"
            write_lines(work / name, [compact(row, arm) for row in rows])
            outputs.append(f"train/{name}")
        return outputs, None
    if stage in ("C_READ", "S_READ"):
        summary, verdict, reason = read_train(ctx, pools)
        summary.update(protocol=PROTOCOL, trial="train", direction=direction, verdict=verdict, reason=reason,
                       main_run=args["main_run"], warnings=info.get("warnings"))
        write_json(work / "summary.json", plain(summary))
        return ["train/summary.json"], verdict
    raise ValueError(stage)


def read_train(ctx, pools):
    work, direction = ctx.work, ctx.args["direction"]
    rows, rates = [], {}
    if direction == "chs":
        results = {f"{arm}-{seed}": em_table(load_lines(work / f"eval_{arm}_{seed}.jsonl"))
                   for arm, seed in train_labels("chs", ctx.sizes)}
        for row in pools:
            em = {"BOTH": row["both_em"]}
            correct = set(sel_core.gold_keys(row["golden"]))
            for name, table in results.items():
                if row["triggered"]:
                    found = arm_row(table, name, row["item"])
                    em[name] = found["em"]
                    rates.setdefault(name, []).append(found["answered"])
                else:
                    em[name] = sel_core.em_of(row["majority"], correct)
                    rates.setdefault(name, []).append(True)
            rows.append({"dataset": row["dataset"], "em": em})
        valid = all(1000 * sum(1 for ok in values if ok) >= 995 * len(values) for values in rates.values())
        if not valid:
            return {"answer_rates": {name: Fraction(sum(1 for ok in values if ok), len(values))
                                     for name, values in rates.items()}}, "UNTESTABLE_TRAIN", "METHOD_ANSWER_RATE"
        gate, verdict = sel_core.gate_chs_train(rows)
        return {"questions": len(rows), "gate": gate}, verdict, "T_GATES"
    # v1.2 (2.13): the denominators are the whole MT; a bottom answer counts as wrong, a missing record stops
    items = [row["item"] for row in pools]
    tables = {}
    for arm, seed in [("init", 0)] + train_labels("sa", ctx.sizes):
        name = arm if arm == "init" else f"{arm}-{seed}"
        tables[name] = {row["item"]: row["em"] for row in load_lines(work / f"eval_{arm}_{seed}.jsonl")}
        if set(tables[name]) != set(items):
            raise StageFailed("ROWS_MISMATCH", f"{name}: answers for {len(set(tables[name]) & set(items))} of "
                                               f"{len(set(items))} MT questions")
    for row in pools:
        rows.append({"dataset": row["dataset"], "em": {name: table[row["item"]] for name, table in tables.items()}})
    gate, verdict = sel_core.gate_sa_train(rows)
    descriptive = {"gold-1": sel_core.macro_of(rows, lambda row: Fraction(row["em"]["gold-1"]))}
    per_dataset = dict(sorted(Counter(row["dataset"] for row in rows).items()))
    return {"questions": len(rows), "questions_by_dataset": per_dataset, "gate": gate,
            "gold_reference": descriptive}, verdict, "T_GATES"


# ----------------------------------------------------------------------------- one run

STAGE_FUNCTIONS = {"diag": stage_diag, "main": stage_main, "train": stage_train}
INFEASIBLE = {"diag": "INFEASIBLE_DIAG", "main": "INFEASIBLE_MAIN", "train": "INFEASIBLE_TRAIN"}


def stages_for(kind, args):
    if kind == "diag":
        return ("D_INPUTS", "D_SAMPLE", "D_REPLAY", "D_LAMBDA", "D_ARMS", "D_READ") + \
            (("D_B2",) if args.get("backbone2") else ())
    if kind == "main":
        return ("M_INPUTS", "M_SAMPLE", "M_REPLAY", "M_ARMS", "M_READ") + (("M_B2",) if args.get("backbone2") else ())
    return train_stages(args["direction"])


def exit_for(verdict):
    return EXIT_OK if verdict in RESEARCH else EXIT_INVALID


def precheck(kind, direction, args, root):
    """Section 2.11-2.13 start conditions; Refused leaves nothing written."""
    if kind == "main":
        verdict, _ = run_state(root, args.get("diag_run"))
        if verdict not in sel_core.GO_FOR[direction]:
            raise Refused(f"NOT_SELECTED: {args.get('diag_run')!r} read {verdict}; {direction} needs "
                          f"{' or '.join(sel_core.GO_FOR[direction])}")
        if verdict == "CHS_GO_NOMECH" and not args.get("approve_nomech"):
            raise Refused("NOMECH_NOT_APPROVED: CHS_GO_NOMECH needs --approve-nomech (the user's decision)")
    if kind == "train":
        if direction not in ("chs", "sa"):
            raise Refused("NO_TRAINING: direction egs has no training stage")
        verdict, main_dir = run_state(root, args.get("main_run"))
        if verdict != f"{direction.upper()}_MAIN_PASS":
            raise Refused(f"MAIN_NOT_PASSED: {args.get('main_run')!r} read {verdict}; training needs "
                          f"{direction.upper()}_MAIN_PASS")
        # v1.2 (2.10 row 5): after CHS_GO_NOMECH every stage of direction two needs --approve-nomech, training too
        with suppress(OSError, ValueError):
            diag_run = read_json(main_dir / "main" / "inputs.json").get("diag_run")
            diag_verdict, _ = run_state(root, diag_run)
            if diag_verdict == "CHS_GO_NOMECH" and not args.get("approve_nomech"):
                raise Refused(f"NOMECH_NOT_APPROVED: {diag_run!r} read CHS_GO_NOMECH; training needs --approve-nomech "
                              "(the user's decision)")


def execute(run_id, args, env=None, sizes=None, resume=False, root=None):
    """One run; returns (final line, exit code). Nothing is written when the run is refused."""
    env = env or RealEnv()
    sizes = sizes or Sizes()
    root = Path(root) if root else jia_diag.run_root()
    if not RUN_ID.fullmatch(run_id or ""):
        raise Refused(f"run name {run_id!r} does not match sel-(diag|<dir>-main|<dir>-train)-<name>")
    kind, direction = kind_of(run_id)
    args = {**args, "direction": direction}
    directory = root / run_id
    fingerprint, code_files = code_fingerprint(files=CODE_FILES)
    if resume:
        if not (directory / "inputs.json").is_file():
            raise Refused(f"nothing to resume: {directory}/inputs.json is missing")
        if read_json(directory / "inputs.json").get("fingerprint") != fingerprint:
            raise Refused("CODE_CHANGED: the code fingerprint differs from the run's; start a new run name")
    elif directory.exists():
        raise Refused(f"the run directory already exists: {directory} (use resume or a new name)")
    precheck(kind, direction, args, root)
    reasons = env.gpu_refusals()
    if reasons:
        raise Refused("GPU_BUSY: " + "; ".join(reasons))
    if env.name == "factory" and disk_free(directory) < MIN_FREE_BYTES:
        raise Refused(f"DISK_LOW: less than {MIN_FREE_BYTES >> 30} GiB free under {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    head = repo_head()
    started = time.time()
    ctx = Context(kind, run_id, directory, args, sizes, fingerprint, head)
    if not resume:
        write_json(directory / "inputs.json", {"protocol": PROTOCOL, "kind": kind, "run": run_id, "head": head,
                                               "fingerprint": fingerprint, "code_files": code_files,
                                               "created_utc": utc_now(), "environment": env.name, "args": args,
                                               "sizes": asdict(sizes)})
    ctx.stages = Stages(directory, fingerprint, head)
    verdict, reason, code, failure, current = None, None, None, None, None
    previous = signal.signal(signal.SIGTERM, jia_diag._terminate)
    try:
        for stage in stages_for(kind, args):
            current = stage
            write_progress(directory, kind, run_id, stage, "running")
            result = {}

            def call(stage=stage):
                outputs, note = STAGE_FUNCTIONS[kind](ctx, env, stage)
                result["note"] = note
                return outputs, note

            ran = ctx.stages.run(stage, call)
            if stage.endswith("_READ"):
                verdict = result.get("note") if ran else read_json(ctx.work / "summary.json")["verdict"]
        reason = read_json(ctx.work / "summary.json").get("reason")
        code = exit_for(verdict)
        write_progress(directory, kind, run_id, None, "done", verdict=verdict)
    except Infeasible as error:
        verdict, reason, code = error.verdict, f"{error.code}: {error}", EXIT_INVALID
        write_json(ctx.work / "summary.json", {"protocol": PROTOCOL, "trial": kind, "verdict": verdict,
                                               "reason": reason, "stage": current})
        write_progress(directory, kind, run_id, current, "done", verdict=verdict)
    except InputsFailed as error:
        verdict, reason, code = INFEASIBLE[kind], f"{error.code}: {error}", EXIT_INPUTS
        failure = (current, error.code, error)
        write_json(ctx.work / "summary.json", {"protocol": PROTOCOL, "trial": kind, "verdict": verdict,
                                               "reason": reason, "stage": current})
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
        write_progress(directory, kind, run_id, stage, "failed", verdict=verdict)
    return finish(ctx, verdict, reason, code, started), code


def write_progress(directory, kind, run, stage, state, **extra):
    write_json(Path(directory) / "progress.json", {"protocol": PROTOCOL, "kind": kind, "run": run, "stage": stage,
                                                    "state": state, "updated_utc": utc_now(), **extra})


def bundle_sections(ctx):
    work = ctx.work
    names = [("inputs.json", ctx.directory / "inputs.json")]
    if ctx.kind == "diag":
        names += [("diag_inputs.json", work / "inputs.json"), ("lambda.json", work / "lambda.json"),
                  ("replay_check.json", work / "replay_check.json"), ("diag_summary.json", work / "summary.json"),
                  ("diag_examples.jsonl", work / "examples.jsonl"), ("backbone2.json", work / "backbone2.json")]
    elif ctx.kind == "main":
        names += [("main_inputs.json", work / "inputs.json"), ("main_summary.json", work / "summary.json"),
                  ("main_examples.jsonl", work / "examples.jsonl"), ("backbone2.json", work / "backbone2.json")]
    else:
        names += [("train_inputs.json", work / "inputs.json"), ("trainer_inventory.json",
                                                                work / "trainer_inventory.json"),
                  ("labels_counts.json", work / "labels_counts.json"),
                  ("smoke.json", work / "smoke.json"), ("eval_summary.json", work / "summary.json")]
        for arm, seed in train_labels(ctx.args["direction"], ctx.sizes):
            names += [(f"train_{arm}_{seed}.json", work / f"train_{arm}_{seed}.json"),
                      (f"train_curve_{arm}_{seed}.jsonl", work / f"train_log_{arm}_{seed}.txt")]
    return names + [("timings.json", ctx.directory / "timings.json"),
                    ("incomplete.json", ctx.directory / "incomplete.json"), ("stall.json", ctx.directory / "stall.json")]


def curve(data):
    """Every 10th step of a training log (step, reward, score, response length), ASCII JSON lines."""
    rows = json_lines(data.decode("utf-8", errors="replace"))
    keep = [{key: row.get(key) for key in ("step", "reward_mean", "score_mean", "response_length_mean", "groups",
                                           "adv_finite")}
            for row in rows if row.get("step") and (row["step"] % 10 == 0 or row["step"] == 1)]
    return ascii_lines(keep)


TAIL_LINES = 200


def log_tails(directory):
    """v1.2 (section 4, train_log_tail.txt): the last 200 lines of every trainer log of a training run, ASCII."""
    parts = []
    for path in sorted((Path(directory) / "logs").glob("*.log")):
        if not (path.name.startswith("train-") or path.name.startswith("smoke-")):
            continue
        lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()[-TAIL_LINES:]
        parts.append(f"== logs/{path.name} (last {len(lines)} lines) ==\n" + "\n".join(lines) + "\n")
    return "".join(parts).encode("ascii", errors="backslashreplace")


def finish(ctx, verdict, reason, code, started):
    """Write the bundle and return the final line; this path must not raise."""
    directory = ctx.directory
    try:
        write_json(directory / "timings.json", {"stages": ctx.stages.timings if ctx.stages else {},
                                                "seconds": round(time.time() - started, 1)})
        sections = []
        for name, path in bundle_sections(ctx):
            if not path.is_file():
                continue
            data = path.read_bytes()
            if name.startswith("train_curve_"):
                data = curve(data)
            elif name.endswith(".json"):
                data = ascii_json(json.loads(data.decode("utf-8")))
            elif not data.isascii():
                data = ascii_lines(json_lines(data.decode("utf-8")))
            sections.append((name, data))
        if ctx.kind == "train":
            tails = log_tails(directory)
            if tails:
                sections.append(("train_log_tail.txt", tails))
        failures = sorted(directory.glob("FAILED_*.txt"))
        if failures:
            sections.append(("failures.txt", b"".join(path.read_bytes() for path in failures)))
        header = {"run": ctx.run, "protocol": PROTOCOL, "trial": ctx.kind, "repo_revision": ctx.head or "unknown",
                  "created_utc": utc_now(), "verdict": verdict}
        written, total, ok = write_bundle(directory, header, sections)
    except Exception as error:
        written, total, ok = [], None, False
        reason = f"{reason}; bundle failed: {type(error).__name__}: {error}"
    return {"run": ctx.run, "trial": ctx.kind, "verdict": verdict, "exit_code": code, "reason": reason,
            "code_fingerprint": ctx.fingerprint, "head": ctx.head, "parts": written, "bundle_total_sha256": total,
            "bundle_ascii_within_limit": ok}


# ----------------------------------------------------------------------------- preflight

def preflight(namespace, env=None, sizes=None):
    """CPU only and no run directory: the backend inventory, the data files, both jia runs (set hashes, the recheck,
    the kept queries), T0'', the seven evaluation files and, when the Search-R1 paths are given, the trainer."""
    env = env or RealEnv()
    sizes = sizes or Sizes()
    started = time.time()
    fingerprint, _ = code_fingerprint(files=CODE_FILES)
    args = build_args(namespace)
    result = {"protocol": PROTOCOL, "head": repo_head(), "code_fingerprint": fingerprint, "created_utc": utc_now()}

    def part(name, function):
        try:
            result[name] = {"ok": True, **function()}
        except Exception as error:
            result[name] = {"ok": False, "error": f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]}

    def inputs():
        backend = env.backend(args)
        return {"policy": backend["policy"]}

    def runs():
        out, t0_qkeys, train_rows = {}, set(), {}
        for dataset, split in sel_core.TRAIN_FILES:
            train_rows[dataset] = env.read_rows(args, dataset, split)[0]
        for label in ("v1", "v2"):
            run = env.jia_run(args, label)
            out[label] = recheck_run(run, label)
            t0_qkeys |= {entry["qkey"] for entry in run["t0"]}
        t0pp, counts = sel_core.build_t0pp(train_rows, t0_qkeys, sizes.t0pp_per_set)
        out["t0pp"] = {"counts": counts, "sha256": sel_core.set_sha256("t0pp", t0pp)}
        return out

    def evaluation():
        out = {}
        for dataset, split in sel_core.MT_DATASETS:
            _rows, stats, _keys = env.read_rows(args, dataset, split)
            out[f"{dataset}/{split}"] = {key: value for key, value in stats.items() if key != "samples"}
        return out

    def trainer():
        if not args.get("searchr1_python"):
            return {"skipped": "no --searchr1-python: the trainer inventory runs before training instead"}
        with tempfile.TemporaryDirectory(prefix="sel-preflight-") as scratch:
            facts = env.probe(args, Path(scratch))
        plan, reasons, warnings = jia_diag.trainer_plan(facts, sizes)
        script = [f"{key}={jia_diag.resolve(value, plan['assignments'])}" for key, value in plan["script_overrides"]]
        extras, more = sel_train.chs_extras(plan, script)
        return {"train_ready": not reasons, "chs_ready": not (reasons or more), "reasons": reasons + more,
                "warnings": warnings, "chs_extras": extras}

    part("inputs", inputs)
    part("jia_runs", runs)
    part("evaluation_files", evaluation)
    part("trainer", trainer)
    reasons = env.gpu_refusals()
    result["gpus"] = {"idle": not reasons, "reasons": reasons, "note": "reported only; the runs check again"}
    free = disk_free(jia_diag.run_root())
    result["disk"] = {"free_gib": round(free / 2**30, 1), "ok": free >= MIN_FREE_BYTES}
    result["optional"] = {name: bool(args.get(name)) and Path(args[name]).exists() for name in ("backbone2",
                                                                                                 "ext_judge")}
    result["seconds"] = round(time.time() - started, 1)
    result["ok"] = all(result[name]["ok"] for name in ("inputs", "jia_runs", "evaluation_files")) and \
        result["disk"]["ok"]
    write_json(Path(namespace.out), result)
    return result, EXIT_OK if result["ok"] else EXIT_INPUTS


# ----------------------------------------------------------------------------- command line

def build_args(namespace):
    args = jia_diag.build_args(namespace)
    for key in EXTRA_PATHS:
        value = getattr(namespace, key, None)
        args[key] = str(Path(value).resolve()) if value else None
    for key in ("diag_run", "main_run", "approve_nomech"):
        if hasattr(namespace, key):
            args[key] = getattr(namespace, key)
    return args


def add_paths(parser):
    jia_diag.add_paths(parser)
    extra = parser.add_argument_group("sel_diag_v1")
    extra.add_argument("--jia-runs", type=Path, default=None,
                       help="directory holding jia-g0-run1b and jia-g0-v2-run1 (default: the run root)")
    extra.add_argument("--backbone2", type=Path, default=None, help="optional second backbone (descriptive only)")
    extra.add_argument("--ext-judge", type=Path, default=None, help="optional external judge (main tables only)")


def run_one(run_id, args, resume=False):
    try:
        return execute(run_id, args, resume=resume)
    except Refused as error:
        return {"run": run_id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED, "reason": str(error)}, EXIT_REFUSED


RESOURCE_KEYS = jia_diag.SETTING_KEYS  # gpu_memory, max_num_seqs, max_batched_tokens, search blocks


def resume_args(recorded, namespace, directory):
    """v1.1: resume may override the resource settings only (never a path or a protocol value); every override is
    appended to resume_overrides.jsonl."""
    args = json.loads(json.dumps(recorded["args"]))
    overrides = {key: getattr(namespace, key) for key in RESOURCE_KEYS if getattr(namespace, key, None) is not None}
    if overrides:
        args["settings"] = {**args.get("settings", {}), **overrides}
        with open(Path(directory) / "resume_overrides.jsonl", "a", encoding="ascii") as stream:
            stream.write(json.dumps({"utc": utc_now(), "overrides": overrides}) + "\n")
    return args


def command_resume(namespace):
    directory = jia_diag.run_root() / namespace.id
    try:
        recorded = read_json(directory / "inputs.json")
    except (OSError, ValueError):
        return {"run": namespace.id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                "reason": f"no inputs.json under {directory}"}, EXIT_REFUSED
    return run_one(namespace.id, resume_args(recorded, namespace, directory), resume=True)


def command_status(namespace):
    directory = jia_diag.run_root() / namespace.id
    result = {"run": namespace.id, "exists": directory.is_dir()}
    if directory.is_dir():
        result.update(stages_done=sorted(path.stem for path in (directory / "stages").glob("*.json")),
                      failed=sorted(path.name for path in directory.glob("FAILED_*.txt")),
                      progress=read_json(directory / "progress.json") if (directory / "progress.json").is_file()
                      else None,
                      workers=[read_json(path) for path in sorted((directory / "status").glob("*.json"))]
                      if (directory / "status").is_dir() else [],
                      stall=read_json(directory / "stall.json") if (directory / "stall.json").is_file() else None,
                      train_steps={path.parent.name: len(jia_diag.read_log(path))
                                   for path in sorted((directory / "train").glob("train-*/advantage_log.txt"))})
    return result, EXIT_OK


def chain(namespace, execute_one=None):
    """diag -> the chosen direction's main table -> its training, each only when the previous gate passed."""
    execute_one = execute_one or (lambda run_id, args: run_one(run_id, args))
    prefix, stop = namespace.id_prefix, namespace.stop_after
    lines = []
    args = build_args(namespace)
    diag_id = getattr(namespace, "diag_id", None) or f"{prefix}-diag-run4"  # v1.2: run1-run3 stay as they are
    line, code = execute_one(diag_id, args)
    lines.append(line)
    verdict = line.get("verdict")
    direction = next((name for name, verdicts in sel_core.GO_FOR.items() if verdict in verdicts), None)
    if stop == "diag" or direction is None or verdict == "CHS_GO_NOMECH":
        return {"chain": lines, "stopped_after": "diag"}, code
    main_args = {**args, "diag_run": diag_id}
    line, code = execute_one(f"{prefix}-{direction}-main-run1", main_args)
    lines.append(line)
    if stop == "main" or direction == "egs" or line.get("verdict") != f"{direction.upper()}_MAIN_PASS":
        return {"chain": lines, "stopped_after": "main"}, code
    train_args = {**args, "main_run": f"{prefix}-{direction}-main-run1"}
    line, code = execute_one(f"{prefix}-{direction}-train-run1", train_args)
    lines.append(line)
    return {"chain": lines, "stopped_after": "train"}, code


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.sel_diag")
    commands = parser.add_subparsers(dest="command", required=True)
    selftest = commands.add_parser("selftest")
    selftest.add_argument("--out", type=Path, required=True)
    pre = commands.add_parser("preflight")
    add_paths(pre)
    pre.add_argument("--out", type=Path, required=True)
    diag = commands.add_parser("diag")
    add_paths(diag)
    diag.add_argument("--id", required=True)
    one = commands.add_parser("main")
    add_paths(one)
    one.add_argument("--id", required=True)
    one.add_argument("--diag-run", required=True)
    one.add_argument("--approve-nomech", action="store_true")
    two = commands.add_parser("train")
    add_paths(two)
    two.add_argument("--id", required=True)
    two.add_argument("--main-run", required=True)
    two.add_argument("--approve-nomech", action="store_true")  # v1.2: 2.10 row 5 holds for training too
    three = commands.add_parser("chain")
    add_paths(three)
    three.add_argument("--id-prefix", default="sel")
    three.add_argument("--stop-after", choices=("diag", "main"), default=None)
    three.add_argument("--diag-id", default=None, help="the diagnosis run name (default <prefix>-diag-run4)")
    resume = commands.add_parser("resume")
    resume.add_argument("--id", required=True)
    resources = resume.add_argument_group("resource overrides (v1.1; nothing else can change on resume)")
    resources.add_argument("--gpu-memory", type=float, default=None)
    resources.add_argument("--max-num-seqs", type=int, default=None)
    resources.add_argument("--max-batched-tokens", type=int, default=None)
    resources.add_argument("--search-doc-block", type=int, default=None)
    resources.add_argument("--search-query-block", type=int, default=None)
    status = commands.add_parser("status")
    status.add_argument("--id", required=True)
    unpack = commands.add_parser("unpack")
    unpack.add_argument("--bundle", nargs="+", required=True)
    unpack.add_argument("--out", required=True)
    namespace = parser.parse_args(argv)
    if namespace.command == "selftest":
        from work3 import sel_selftest

        line, code = sel_selftest.run(namespace.out)
    elif namespace.command == "preflight":
        line, code = preflight(namespace)
        line = jia_diag.compact(line)
    elif namespace.command in ("diag", "main", "train"):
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
