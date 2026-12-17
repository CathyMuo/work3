"""mixread_v2: the orchestrator (protocol sections 2-5).

Subcommands: selftest, preflight, prep, cap, score, pilot, main, read, chain, resume, status, unpack. One run goes
through the stages M_INPUTS, M_PREP (prep), M_CAP (cap), M_SCORE (score), M_PILOT (pilot), M_MAIN (main), M_READ
(read); `chain` runs all of them, a stage subcommand runs the stages up to and including that one. Every GPU job is
its own process on one card (mix_gpu); a card runs k job slots of one kind at a time (2.9, 2.13).

Fewer than four GPUs or less than 40 GiB free refuse the start; a busy card (the keep-alive training) does not: every
GPU phase first waits until the four cards are idle (2.2).

Full load (2.13): F1 chooses the job slots and the caps; F2 and F3 are reported only and never stop a run. Only an
F1 that finds no configuration that runs at all (every candidate out of memory) stops it: FULL_LOAD_FAIL.

Exit codes: 0 a research verdict or MIX_UNTESTABLE, 1 INVALID, 2 refused before starting (nothing written), 3 a stage
stopped (INCOMPLETE, resume continues), 4 INFEASIBLE, 5 FULL_LOAD_FAIL (v2: only when F1 finds no configuration that
runs), 6 waiting for an answer (the main trial is estimated above 96 hours: resume with --accept-long-main once it is
answered). The last line printed is one JSON object.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from array import array
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from work3 import jia_diag, mix_core, mix_text, reach_core, reach_diag, sel_core, sel_diag
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, REPO, InputsFailed,
                           Refused, StageFailed, Stages, ascii_json, ascii_lines, code_fingerprint, disk_free,
                           json_lines, read_chunk, read_json, run_root, sha256_bytes, sha256_file, stop_processes,
                           utc_now, write_bundle, write_bytes, write_failure, write_json)
from work3.mix_core import PROTOCOL, REVISION, TRAIN_DATASETS
from work3.sel_diag import StallWatch, repo_head

EXIT_FULL_LOAD, EXIT_WAIT = 5, 6
RUN_ID = re.compile(r"mixread-run[1-3]")
MIX_FILES = ("scripts/run_mixread.sh", "work3/mix_text.py", "work3/mix_core.py", "work3/mix_gpu.py",
             "work3/mix_run.py", "work3/mix_selftest.py")
CODE_FILES = MIX_FILES + tuple(path for path in reach_diag.CODE_FILES if path not in MIX_FILES)
STAGES = ("M_INPUTS", "M_PREP", "M_CAP", "M_SCORE", "M_PILOT", "M_MAIN", "M_READ")
STAGE_OF = {"prep": "M_PREP", "cap": "M_CAP", "score": "M_SCORE", "pilot": "M_PILOT", "main": "M_MAIN",
            "read": "M_READ", "chain": "M_READ"}
REUSE = ("prep", "score", "pilot", "train")
MIN_FREE_BYTES = 40 * 2**30
MAIN_HOURS_LIMIT = 96
# 2.13: 600 s of training and 360 s of decoding (the model loading stays a small part of F3, both F2 windows well
# above 180 s)
REHEARSE_SECONDS = {"train": 600, "eval": 360}
# 2.2: a busy card (the keep-alive training) makes the next GPU phase wait, checked every 30 s
GPU_WAIT_POLL = 30
CAP_TRAIN_PASSES = 20
CAP_EVAL_BATCHES = 3
CAP_PROMPTS = 6000
EVAL_UNITS_PER_SLOT = 3
RETRIEVAL = {"doc_block": 1 << 21, "query_block": 4096, "encode_budget": 262144}
VISIBLE_CHUNK = 200000
GPU_STAGE_MIN = 300
NA_KEY = "tgt|__NA__"
LOG = sys.stderr


def say(text):
    print(f"mix_run {utc_now()} {text}", file=LOG, flush=True)


class Verdict(Exception):
    """A verdict of the decision table reached after a stage (2.16); exit_code goes with it."""

    def __init__(self, verdict, code, message, exit_code):
        super().__init__(message)
        self.verdict, self.code, self.exit_code = verdict, code, exit_code


class Wait(Exception):
    """3: the main trial is estimated above 96 hours; the run waits for an answer (resume --accept-long-main)."""


@dataclass
class Context:
    run: str
    directory: Path
    args: dict
    sizes: object
    fingerprint: str
    head: str
    code_files: dict
    stages: object = None
    cache: dict = field(default_factory=dict)

    def path(self, *parts):
        return self.directory.joinpath(*parts)


def write_lines(path, rows):
    """JSON lines written to a temporary file, then renamed (rows may be a generator; large files stream)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def load_lines(path):
    return json_lines(Path(path).read_text(encoding="utf-8"))


def say_progress(ctx, stage, state, **extra):
    write_json(ctx.path("progress.json"), {"protocol": PROTOCOL, "run": ctx.run, "stage": stage, "state": state,
                                           "updated_utc": utc_now(), **extra})


def validity_part(ctx, name, result):
    write_json(ctx.path("validity", f"{name}.json"), {"check": name, **result})


def validity_gate(ctx, names):
    """INVALID when a check of `names` failed (2.11); a check after a failed one was not run."""
    parts = validity_parts(ctx.directory)
    failed = [name for name in names if name in parts and not parts[name].get("pass")]
    missing = [name for name in names if name not in parts]
    if failed or missing:
        raise Verdict("INVALID", "VALIDITY", "failed: " + ", ".join(failed or ["-"]) +
                      (f"; not run: {', '.join(missing)}" if missing else ""), EXIT_INVALID)


def validity_parts(directory):
    out = {}
    for path in sorted(Path(directory, "validity").glob("*.json")):
        with suppress(OSError, ValueError):
            out[path.stem] = read_json(path)
    return out


# ----------------------------------------------------------------------------- the factory environment

class RealEnv:
    """The factory machine: data files, retrieval inputs, the tokenizer, the corpus and the GPU job processes."""

    name = "factory"

    def __init__(self):
        self.sel = sel_diag.RealEnv()
        self._tokenizer = None

    def gpu_check(self):
        """(refusals, busy) now (2.2): fewer than four GPUs or nvidia-smi failing refuses the start; a card with more
        than 1,024 MiB used or a compute process (the keep-alive training) only makes the next GPU phase wait."""
        from work3.mv_core import GPUS_NEEDED, MAX_USED_MIB, gpu_state

        try:
            gpus = gpu_state(sel_diag.untimed_gpu_query)
        except (OSError, subprocess.SubprocessError) as error:
            return [f"nvidia-smi failed: {type(error).__name__}"], []
        refusals = [] if len(gpus) >= GPUS_NEEDED else [f"{len(gpus)} visible GPUs, {GPUS_NEEDED} are needed"]
        busy = [f"GPU {gpu['index']} ({gpu['memory_used']} MiB used, {len(gpu['apps'])} processes)"
                for gpu in gpus[:GPUS_NEEDED]
                if gpu["memory_used"] is None or gpu["memory_used"] > MAX_USED_MIB or gpu["apps"]]
        return refusals, busy

    def sleep(self, seconds):
        time.sleep(seconds)

    def devices(self):
        return self.sel.devices()

    def card_names(self):
        """{device token: nvidia-smi index}: the sampler records indices, the jobs see tokens (indices or UUIDs)."""
        from work3.mv_core import gpu_state

        return {gpu["device"]: str(gpu["index"]) for gpu in gpu_state(sel_diag.untimed_gpu_query)[:4]}

    def read_rows(self, args, dataset, split):
        return self.sel.read_rows(args, dataset, split)

    def old_sets(self, rows, qkeys, check):
        return rebuild_old_sets(rows, qkeys, check)

    def backend(self, args):
        from work3.rspo_inventory import r2_corpus, r3_shards, r5_e5, stored_shards

        found = {}
        for name, check in (("R2", lambda: r2_corpus(args["corpus"])), ("R5", lambda: r5_e5(args["e5"]))):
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
        model = args.get("model")
        found["MODEL"] = {"ok": bool(model) and (Path(model) / "config.json").is_file(), "path": model}
        failed = [name for name, value in found.items() if not value.get("ok")]
        if failed:
            raise InputsFailed("MISSING_INPUTS", "inputs not usable: " + ", ".join(
                f"{name} ({found[name].get('error', 'missing')})" for name in failed))
        shards = stored_shards(args["index_root"])
        expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                            "encoder_version")}
        return {"model": str(Path(model).resolve()), "e5": found["R5"]["path"], "corpus": found["R2"]["corpus"],
                "offsets": found["R2"]["offsets"],
                "shards": [{key: shard[key] for key in ("manifest", "vectors")} for shard in shards],
                "expected_manifest": expected}

    def checkpoint(self, model):
        root = Path(model)
        files = {str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}
        return {"files": files, "bytes": sum(path.stat().st_size for path in root.rglob("*") if path.is_file()),
                "dtype": reach_diag.stored_dtype(root)}

    def tokenizer(self, model):
        if self._tokenizer is None:
            from work3 import mix_gpu

            self._tokenizer = mix_gpu.load_tokenizer(model)
        return self._tokenizer

    def tokenizer_facts(self, model):
        from work3 import mix_gpu

        return mix_gpu.tokenizer_facts(model)

    def software(self):
        code = ("import json, torch, transformers, safetensors, numpy; print(json.dumps({'torch': torch.__version__, "
                "'transformers': transformers.__version__, 'safetensors': safetensors.__version__, "
                "'numpy': numpy.__version__}))")
        try:
            done = sel_diag.run_untimed([sys.executable, "-c", code], "SOFTWARE",
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        except OSError as error:
            raise InputsFailed("SOFTWARE", f"{type(error).__name__}: {error}") from error
        if done.returncode:
            raise InputsFailed("SOFTWARE", done.stderr[-800:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def contents(self, backend, docs):
        from work3.answer_prior_corpus import Corpus

        corpus = Corpus(backend["corpus"], backend["offsets"])
        try:
            return corpus.many(docs)
        finally:
            corpus.close()

    def visible(self, model, contents):
        from work3 import mix_gpu

        return mix_gpu.visible_parts(contents, self.tokenizer(model))

    def encode(self, model, texts):
        from work3 import mix_gpu

        return mix_gpu.encode_many(self.tokenizer(model), texts)

    def neighbors(self, keys, vectors, count):
        from work3 import mix_gpu

        return mix_gpu.neighbors(keys, vectors, count)

    def load_vectors(self, path):
        import numpy as np

        return np.load(path)

    def launch(self, plan, plan_path, card, log_path):
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(card), "TOKENIZERS_PARALLELISM": "false",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DO_NOT_TRACK": "1",
                       "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")}
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log:
            return subprocess.Popen([sys.executable, "-m", "work3.mix_gpu", "job", "--plan", str(plan_path)],
                                    cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)

    def wait_any(self, handles, watch=None):
        """The handles that have finished (at least one; polls once a second)."""
        while True:
            done = [handle for handle in handles if handle.poll() is not None]
            if done:
                return done
            if watch is not None:
                watch.check()
            time.sleep(1.0)

    def stop(self, handles):
        stop_processes(handles)

    def now(self):
        return time.time()

    def sampler(self, path):
        return reach_diag.GpuSampler(path)

    def mps(self):
        """Whether the GPU multi-process service runs (recorded only, 2.13)."""
        found = []
        for entry in Path("/proc").glob("[0-9]*/comm"):
            with suppress(OSError):
                name = entry.read_text().strip()
                if name.startswith("nvidia-cuda-mps"):
                    found.append(name)
        return {"running": bool(found), "processes": sorted(set(found))}


def rebuild_old_sets(rows, qkeys, check, reach_sizes=mix_core.REACH_SIZES):
    """2.3: E0, T0, E0', T0', T0'' and S1 (reach_core.old_sets), D1 and P (reach_core.new_sets, with their frozen
    hashes), MT rebuilt per file by sel_diag_v1's rule (recorded only). Returns (old question keys, record);
    SetMismatch or SetShort on a difference."""
    eval_rows = {"nq": rows["nq/test"], "hotpotqa": rows["hotpotqa/dev"]}
    train_rows = {name: rows[f"{name}/train"] for name in TRAIN_DATASETS}
    train_qkeys = set(qkeys["nq/train"]) | set(qkeys["hotpotqa/train"])
    x_train, e0, record = reach_core.old_sets(eval_rows, train_rows, train_qkeys, check)
    p_rows = {dataset: rows[f"{dataset}/{split}"] for dataset, split in reach_core.P_FILES}
    sets, _counts = reach_core.new_sets(train_rows, p_rows, x_train, e0, train_qkeys, reach_sizes)
    found = mix_core.old_record({"d1": (reach_core.set_sha256("d1", sets["d1"]), mix_core.D1_SHA256),
                                 "p": (reach_core.set_sha256("p", sets["p"]), mix_core.P_SHA256)})
    record.update(found)
    if check and not all(value["same"] for value in found.values()):
        raise reach_core.SetMismatch("D1 or P differ from their recorded hashes: " +
                                     ", ".join(name for name, value in found.items() if not value["same"]))
    mt, mt_counts, exclude = [], {}, set(e0) | train_qkeys
    for dataset, split in mix_core.MT_FILES:
        entries, available = sel_core.select("mt", dataset, rows[f"{dataset}/{split}"], exclude, None,
                                             mix_core.MT_CAP)
        mt += entries
        mt_counts[dataset] = {"available": available, "chosen": len(entries)}
    record["mt"] = {"sha256": sel_core.set_sha256("mt", mt), "counts": mt_counts, "recorded_only": True}
    old = {"x_train": set(x_train), "e0": set(e0), "d1": {entry["qkey"] for entry in sets["d1"]},
           "p": {entry["qkey"] for entry in sets["p"]}, "mt": {entry["qkey"] for entry in mt}}
    return old, record


# ----------------------------------------------------------------------------- GPU samples and full-load readings

def parse_time(text):
    text = text.strip()
    for form in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        with suppress(ValueError):
            return datetime.strptime(text, form).timestamp()
    return None


def read_samples(path):
    """{card index: [(t, util, mem used MiB, mem total MiB, power W, power limit W)]} from a GpuSampler file."""
    out = defaultdict(list)
    if not Path(path).is_file():
        return out
    for line in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(reach_diag.GPU_QUERY.split(",")):
            continue
        t = parse_time(cells[0])
        values = []
        for cell in cells[2:7]:
            try:
                values.append(float(cell))
            except ValueError:
                values.append(None)
        if t is None or values[0] is None:
            continue
        util, used, total, power, limit = values
        out[cells[1]].append((t, util, used or 0.0, total or 0.0, power or 0.0, limit or 0.0))
    for rows in out.values():
        rows.sort()
    return out


def read_tokens(path):
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
            with suppress(ValueError, TypeError):
                t, count = json.loads(line)
                out.append((float(t), int(count)))
    return out


def card_name(card, events):
    """The nvidia-smi index of a device token (the sampler's key)."""
    return str(events.get("names", {}).get(card, card))


def segment_readings(samples, events, tokens_of, kind, reference):
    """F2 and F3 of one segment (2.13; reported only, never a stop): events = {"cards", "names", "jobs": [{"job",
    "card", "slot", "start", "end"}], "queue_empty"}; tokens_of(job) -> [(t, tokens)]. A card whose slot finds the
    queue empty is under-slotted from then on: its later samples leave its F2 window and stay in F3. lines_met: every
    line of F2 and F3 met (a report)."""
    jobs = [event for event in events["jobs"] if event.get("end") is not None]
    if not jobs:
        return {"jobs": 0, "lines_met": None, "report_only": True, "note": "no job ran in this invocation"}
    begin, end = min(event["start"] for event in jobs), max(event["end"] for event in jobs)
    readings, utils, underslot = {}, {}, {}
    for card in events["cards"]:
        name = card_name(card, events)
        rows = [row for row in samples.get(name, []) if begin <= row[0] <= end]
        utils[name] = [row[1] for row in rows]
        idle = [entry["t"] for entry in events.get("idle", []) if entry["card"] == card]
        underslot[name] = min(idle) if idle else None
        tokens = [item for event in jobs if event["card"] == card for item in tokens_of(event["job"])]
        readings[name] = mix_core.steady(samples.get(name, []), tokens, begin, end, underslot[name])
    out = {"begin": begin, "end": end, "seconds": end - begin, "kind": kind, "underslot_from": underslot,
           "report_only": True}
    f3_ok, out["f3"] = mix_core.f3(utils)
    out["f3"]["lines_met"] = f3_ok
    if end - begin >= GPU_STAGE_MIN:
        f2_ok, per_card = mix_core.f2(readings, kind if kind == "train" else "eval", reference)
        out["f2"] = {"lines_met": f2_ok, "cards": per_card}
        for name, value in per_card.items():
            share = None
            if underslot.get(name) is not None:
                share = max(0.0, end - underslot[name]) / (end - begin) if end > begin else None
            value["underslot_share"] = share
    else:
        out["f2"] = {"lines_met": None, "skipped": f"segment of {round(end - begin, 1)} s < {GPU_STAGE_MIN} s: F3 only",
                     "cards": readings}
    out["lines_met"] = f3_ok and out["f2"]["lines_met"] is not False
    return out


# ----------------------------------------------------------------------------- GPU jobs on slots (2.9, 2.13)

def job_done(job):
    plan = job["plan"]
    return Path(plan["done"]).is_file() and all(Path(path).exists() for path in plan.get("outputs", []))


def wait_for_gpus(ctx, env, phase):
    """Before a GPU phase (none of this run's processes is on the cards): while a card is busy (more than 1,024 MiB
    used or a compute process, the keep-alive training), wait, checking every 30 s, and say so; go on once the four
    are idle (2.2). The wait is not a refusal and is outside every F2 and F3 reading (the sampler starts after it);
    it is logged (logs/gpu_wait.jsonl, gpu_wait.json) and returned in seconds. Fewer than four GPUs stops the stage."""
    refusals, busy = env.gpu_check()
    if refusals:
        raise StageFailed("GPUS", f"{phase}: " + "; ".join(refusals))
    if not busy:
        return 0
    started, checks = env.now(), 1
    state = {"protocol": PROTOCOL, "run": ctx.run, "phase": phase, "state": "waiting", "since_utc": utc_now(),
             "busy": busy, "note": "stop the keep-alive training; the run goes on by itself once the GPUs are idle"}
    write_json(ctx.path("gpu_wait.json"), state)
    say(f"{ctx.run} {phase}: GPUs busy, waiting (stop the keep-alive training): {'; '.join(busy)}")
    while busy:
        env.sleep(GPU_WAIT_POLL)
        refusals, busy = env.gpu_check()
        checks += 1
        if refusals:
            raise StageFailed("GPUS", f"{phase}: " + "; ".join(refusals))
        if busy and checks % 20 == 0:
            say(f"{ctx.run} {phase}: still waiting for the GPUs ({round(env.now() - started)} s): {'; '.join(busy)}")
    waited = round(env.now() - started, 1)
    write_json(ctx.path("gpu_wait.json"), dict(state, state="done", seconds=waited, checks=checks,
                                               done_utc=utc_now()))
    with open(ctx.path("logs", "gpu_wait.jsonl"), "a", encoding="ascii") as stream:
        stream.write(json.dumps({"phase": phase, "seconds": waited, "checks": checks, "busy_first": state["busy"]})
                     + "\n")
    say(f"{ctx.run} {phase}: GPUs idle after {waited} s, going on")
    return waited


def run_jobs(ctx, env, phase, jobs, k, kind, linked=False):
    """Every job not yet done on the slots of the four cards (k per card, memory share 0.92 / k each), a free slot
    taking the head of the queue (largest predicted tokens first). A job that fails does not stop the others (2.9);
    the phase then stops (StageFailed) and resume redoes the failed and the unfinished jobs from scratch. linked: the
    jobs meet at barriers (capacity, rehearsal), so one failure stops all of them. Returns the events of this
    invocation (for F2 and F3)."""
    devices = env.devices()
    todo = [job for job in jobs if not job_done(job)]
    events = {"phase": phase, "kind": kind, "k": k, "cards": devices, "names": env.card_names(), "jobs": [],
              "idle": [], "queued": len(todo), "slots": len(devices) * k, "skipped_done": len(jobs) - len(todo)}
    if not todo:
        return events
    ctx.path("logs").mkdir(parents=True, exist_ok=True)
    events["gpu_wait_seconds"] = wait_for_gpus(ctx, env, phase)
    say(f"{ctx.run} {phase}: {len(todo)} jobs ({len(jobs) - len(todo)} already done), {k} per card")
    queue = mix_core.lpt_queue(todo)
    slots = mix_core.slot_list(devices, k)
    running, failed = {}, []
    share = float(mix_core.MEMORY_SHARE / k)
    watch = StallWatch(phase.upper(), [ctx.path("logs", phase)] + sorted({str(Path(job["plan"]["done"]).parent)
                                                                         for job in todo}), ctx.directory)
    with env.sampler(ctx.path("logs", f"gpu-{phase}.csv")):
        try:
            idle = set()
            while queue or running:
                for slot in slots:
                    if slot in running:
                        continue
                    if not queue:  # under-slotted from now on (2.13): the slot finds the queue empty
                        if slot not in idle:
                            idle.add(slot)
                            events["idle"].append({"card": slot[0], "slot": slot[1], "t": env.now()})
                        continue
                    job = queue.pop(0)
                    plan = {**job["plan"], "memory_fraction": share, "card": slot[0], "slot": slot[1],
                            "predicted_tokens": job["tokens"]}
                    with suppress(OSError):  # the token log is kept: its lines carry their times (F2 per invocation)
                        Path(plan["done"]).unlink()
                    path = ctx.path("plans", phase, f"{job['id']}.json")
                    write_json(path, plan)
                    handle = env.launch(plan, path, slot[0], ctx.path("logs", phase, f"{job['id']}.log"))
                    event = {"job": job["id"], "card": slot[0], "slot": slot[1], "start": env.now(), "end": None}
                    events["jobs"].append(event)
                    running[slot] = (job, handle, event)
                if not running:
                    break
                finished = env.wait_any([value[1] for value in running.values()], watch)
                for slot, (job, handle, event) in list(running.items()):
                    if handle in finished:
                        event["end"] = env.now()
                        event["code"] = handle.returncode
                        if handle.returncode != 0 or not job_done(job):
                            failed.append(job["id"])
                        del running[slot]
                if failed and linked:
                    queue.clear()
                    break
        finally:
            if running:
                env.stop([value[1] for value in running.values()])
            with open(ctx.path("logs", f"events-{phase}.jsonl"), "a", encoding="ascii") as stream:
                stream.write(json.dumps(events) + "\n")  # every invocation, also one that stops
    if failed:
        raise StageFailed("JOB_FAILED", f"{phase}: {len(failed)} jobs failed ({', '.join(failed[:6])}); see "
                                        f"logs/{phase}/; resume redoes them")
    return events


def tokens_reader(jobs):
    paths = {job["id"]: job["plan"].get("tokens") for job in jobs}
    return lambda job_id: read_tokens(paths[job_id]) if paths.get(job_id) else []


def phase_events(ctx, phase):
    path = ctx.path("logs", f"events-{phase}.jsonl")
    return load_lines(path) if path.is_file() else []


def phase_readings(ctx, phase, jobs, kind, reference, last_only=False):
    """F2 and F3 of a phase over every invocation of it (a resumed phase has several; each is its own segment),
    reported only (2.13). full_starts: the invocations that started with at least as many jobs as slots; an
    invocation that started with fewer (the remainder of a resumed phase) cannot fill the cards by construction
    (partial_starts). lines_met summarises the full starts (all invocations when none started full). last_only: only
    the last invocation (capacity and rehearsal launches, which are run again as a whole)."""
    samples = read_samples(ctx.path("logs", f"gpu-{phase}.csv"))
    reader = tokens_reader(jobs)
    found = [events for events in phase_events(ctx, phase) if events.get("jobs")]
    if last_only:
        found = found[-1:]
    invocations = []
    for events in found:
        reading = segment_readings(samples, events, reader, kind, reference)
        reading.update(queued=events.get("queued"), slots=events.get("slots"), k=events.get("k"))
        invocations.append(reading)
    full = [index for index, events in enumerate(found) if events.get("queued", 0) >= events.get("slots", 0)]
    summarised = full or list(range(len(invocations)))
    return {"phase": phase, "report_only": True, "invocations": invocations, "full_starts": full,
            "partial_starts": [index for index in range(len(invocations)) if index not in full],
            "lines_met": bool(invocations) and all(invocations[index]["lines_met"] is not False
                                                   for index in summarised)}


# ----------------------------------------------------------------------------- inputs (2.2, 2.3)

def read_data(ctx, env):
    """The six FlashRAG files: rows, read statistics and question keys; the first five against their hashes."""
    from work3 import jia_g0

    rows, files, qkeys = {}, {}, {}
    for dataset, split in mix_core.DATA_FILES:
        found, stats, keys = env.read_rows(ctx.args, dataset, split)
        label = f"{dataset}/{split}"
        rows[label], files[label], qkeys[label] = found, {k: v for k, v in stats.items() if k != "samples"}, keys
    frozen = {**jia_g0.V1_DATA_SHA256, "2wikimultihopqa/dev": mix_core.WIKI2_SHA256}
    if ctx.sizes.check_hashes:
        changed = [label for label, digest in frozen.items() if files[label].get("sha256") != digest]
        if changed:
            raise InputsFailed("INPUTS_CHANGED", "data files differ from their frozen hashes: " + ", ".join(changed))
    return rows, files, qkeys


def set_files(ctx):
    return ctx.path("inputs", "sets")


def write_sets(ctx, sets):
    """Training-side sets with their gold answers; evaluation sets without them (2.3)."""
    for label, entries in sets.items():
        name = label.replace("/", "-")
        if label in mix_core.EVAL_SETS:
            entries = [{key: value for key, value in entry.items() if key != "golden"} for entry in entries]
        write_lines(set_files(ctx) / f"{name}.jsonl", entries)
    return [str(Path("inputs", "sets", label.replace("/", "-") + ".jsonl")) for label in sets]


def load_set(ctx, label):
    key = f"set:{label}"
    if key not in ctx.cache:
        ctx.cache[key] = load_lines(set_files(ctx) / (label.replace("/", "-") + ".jsonl"))
    return ctx.cache[key]


def stage_inputs(ctx, env):
    sizes = ctx.sizes
    backend = env.backend(ctx.args)
    facts = env.tokenizer_facts(backend["model"])
    if not facts.get("ok"):
        raise InputsFailed("SPECIAL_TOKENS", f"a ChatML symbol is not one token: {facts.get('special_tokens')}")
    software = env.software()
    checkpoint = env.checkpoint(backend["model"])
    rows, files, qkeys = read_data(ctx, env)
    try:
        old, record = env.old_sets(rows, qkeys, sizes.check_hashes)
        sets, counts, premises, keys = mix_core.build_sets(rows, qkeys, old, sizes)
    except (reach_core.SetMismatch, reach_core.SetShort, sel_core.SetShort, mix_core.SetMismatch) as error:
        raise InputsFailed(getattr(error, "code", "SET_MISMATCH"), str(error)) from error
    outputs = write_sets(ctx, sets)
    v1a = mix_core.v1_sets(sets, {}, keys, all(value.get("same", True) for name, value in record.items()
                                               if isinstance(value, dict) and "same" in value))
    validity_part(ctx, "V1a", v1a)
    info = {"protocol": PROTOCOL, "backend": backend, "tokenizer": facts, "software": software,
            "checkpoint": checkpoint, "files": files, "old_sets": record}
    write_json(ctx.path("inputs", "inputs_data.json"), info)
    summary = {"protocol": PROTOCOL, "sets": {label: {"questions": len(entries),
                                                       "sha256": mix_core.set_sha256(label, entries)}
                                               for label, entries in sets.items()},
               "counts": counts, "premises": premises,
               "intersections": mix_core.intersections(sets, old, keys)}
    write_json(ctx.path("inputs", "sets.json"), summary)
    return outputs + ["inputs/inputs_data.json", "inputs/sets.json", "validity/V1a.json"], None


def after_inputs(ctx):
    summary = read_json(ctx.path("inputs", "sets.json"))
    premises = summary["premises"]
    if not mix_core.premise_pass(premises, "P1") or not mix_core.premise_pass(premises, "P3"):
        raise Verdict("MIX_UNTESTABLE", "PREMISE", "P1 or P3 does not hold: " + json.dumps(premises), EXIT_OK)


# ----------------------------------------------------------------------------- prep (2.4-2.7)

def training_entries(ctx):
    out = []
    for dataset in TRAIN_DATASETS:
        for name in ("devn", "u", "pairpool"):
            out += load_set(ctx, f"{name}/{dataset}")
    return out


def evaluation_entries(ctx):
    return [entry for label in mix_core.EVAL_SETS for entry in load_set(ctx, label)]


def balanced_units(items, count):
    """`count` consecutive slices of nearly equal size (at least one item each)."""
    count = max(1, min(count, len(items)))
    size = -(-len(items) // count)
    return [items[start:start + size] for start in range(0, len(items), size)]


def run_retrieval(ctx, env, backend, entries):
    """2.4: the first 12 passages and the query vector of every question; one unit per card."""
    directory = ctx.path("prep", "retrieval")
    queries = [{"item": entry["item"], "question": entry["question"]} for entry in entries]
    jobs = []
    for index, unit in enumerate(balanced_units(queries, ctx.sizes.gpus)):
        name = f"retrieve-{index:02d}"
        write_lines(directory / f"{name}.queries.jsonl", unit)
        plan = {"kind": "retrieve", "queries": str(directory / f"{name}.queries.jsonl"),
                "out": str(directory / f"{name}.jsonl"), "vectors": str(directory / f"{name}.npy"),
                "e5": backend["e5"], "shards": backend["shards"], "expected_manifest": backend["expected_manifest"],
                "top": ctx.sizes.top, **RETRIEVAL, "done": str(directory / f"{name}.done.json"),
                "outputs": [str(directory / f"{name}.jsonl"), str(directory / f"{name}.npy")],
                "tokens": None}
        jobs.append({"id": name, "tokens": len(unit), "plan": plan})
    run_jobs(ctx, env, "prep-retrieve", jobs, 1, "retrieve")
    found, vectors = {}, {}
    for job in jobs:
        rows = read_chunk(job["plan"]["out"])
        if rows is None:
            raise StageFailed("UNIT_MISSING", f"{job['id']}: retrieval output missing or damaged")
        matrix = env.load_vectors(job["plan"]["vectors"])
        if len(matrix) != len(rows):
            raise StageFailed("UNIT_MISMATCH", f"{job['id']}: {len(matrix)} vectors for {len(rows)} rows")
        for row, vector in zip(rows, matrix):
            found[row["item"]] = row["docs"]
            vectors[row["item"]] = vector
    missing = [entry["item"] for entry in entries if entry["item"] not in found]
    if missing:
        raise StageFailed("RETRIEVAL_MISSING", f"{len(missing)} questions without passages")
    write_lines(ctx.path("prep", "retrieval.jsonl"), [{"item": item, "docs": found[item]} for item in sorted(found)])
    return found, vectors


def build_visible(ctx, env, backend, docs):
    """{doc: (title, cut body)} for every passage in a first-12 list, written to prep/visible.jsonl."""
    model = backend["model"]
    ordered_docs, out = sorted(docs), {}
    for start in range(0, len(ordered_docs), VISIBLE_CHUNK):
        part = ordered_docs[start:start + VISIBLE_CHUNK]
        found = env.visible(model, env.contents(backend, part))
        for doc in part:
            out[doc] = tuple(found[doc])
        say(f"{ctx.run} prep: visible parts {min(start + VISIBLE_CHUNK, len(ordered_docs))}/{len(ordered_docs)}")
    write_lines(ctx.path("prep", "visible.jsonl"), ({"doc": doc, "title": out[doc][0], "body": out[doc][1]}
                                                    for doc in ordered_docs))
    return out


def question_record(entry, top, text_of):
    target = mix_text.target_string(entry["golden"])
    top12 = [doc for doc, _score in top]
    record = {"item": entry["item"], "dataset": entry["dataset"], "qkey": entry["qkey"], "golden": entry["golden"],
              "question": entry["question"], "target": target,
              "type": mix_text.answer_type(target) if target is not None else None,
              "top3_ids": top12[:3], "top12_ids": top12}
    return record


def mine_pairs(ctx, env, records, vectors):
    """2.6 per set: G, the neighbours, the greedy pairing, the packs and the split. Returns (pairs by set and split,
    the kept pairs with their split, summary counts)."""
    sizes = ctx.sizes
    text_of = ctx.cache["text_of"]
    out, kept_all, summary = {}, [], {}
    for dataset in TRAIN_DATASETS:
        pool = [records[entry["item"]] for entry in load_set(ctx, f"pairpool/{dataset}")]
        reasons, group = Counter(), {}
        for record in pool:
            ok, reason = mix_text.pairable(record["golden"], record["target"],
                                           [text_of(doc) for doc in record["top3_ids"]])
            if ok:
                group[record["qkey"]] = {**record, "top3": [text_of(doc) for doc in record["top3_ids"]]}
            else:
                reasons[reason] += 1
        keys = sorted(group)
        near = env.neighbors(keys, [vectors[group[key]["item"]] for key in keys], sizes.neighbors)
        pairs, mining = mix_core.mine(dataset, group, near)
        fill_pool = sorted({doc for record in group.values() for doc in record["top3_ids"]})
        kept, dropped = [], Counter()
        for qkey_1, qkey_2 in pairs:
            one, two = group[qkey_1], group[qkey_2]
            pair_id = mix_core.pair_id_of(dataset, qkey_1, qkey_2)
            packs, reason = mix_core.build_packs(pair_id, one, two, fill_pool, text_of, sizes.pack, sizes.fill_tries)
            if packs is None:
                dropped[reason] += 1
                continue
            kept.append({"pair_id": pair_id, "dataset": dataset, "q1": one["item"], "q2": two["item"],
                         "qkey1": qkey_1, "qkey2": qkey_2, "type": one["type"], **packs})
        split = mix_core.split_pairs(dataset, kept, sizes)
        out[dataset] = split
        labels = {pair["pair_id"]: name for name, found in split.items() for pair in found}
        for pair in kept:
            kept_all.append({**pair, "split": labels.get(pair["pair_id"], "unused")})
        summary[dataset] = {"pairpool": len(pool), "pairable": len(group), "not_pairable": dict(reasons),
                            "paired": len(pairs), "mining": mining, "kept": len(kept), "dropped": dict(dropped),
                            "fill_pool": len(fill_pool), "types": dict(Counter(pair["type"] for pair in kept)),
                            "split": {name: len(found) for name, found in split.items()},
                            "P2": {"kept": len(kept), "min": sizes.pairs_min, "pass": len(kept) >= sizes.pairs_min}}
    return out, kept_all, summary


class StoreWriter:
    """prep/store: ids.bin (int32) and index.jsonl {key, offset, length, sha256 of the text, docs}."""

    def __init__(self):
        self.ids, self.rows, self.offset = array("i"), [], 0

    def add(self, key, ids, text=None, docs=None):
        self.ids.extend(ids)
        row = {"key": key, "offset": self.offset, "length": len(ids)}
        if text is not None:
            row["sha256"] = sha256_bytes(text.encode("utf-8"))
        if docs is not None:
            row["docs"] = list(docs)
        self.rows.append(row)
        self.offset += len(ids)

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.ids.itemsize != 4:
            raise ValueError("array('i') is not 32-bit here")
        data = self.ids.tobytes() if sys.byteorder == "little" else _swapped(self.ids)
        write_bytes(directory / "ids.bin", data)
        write_lines(directory / "index.jsonl", self.rows)


def _swapped(values):
    copy = array("i", values)
    copy.byteswap()
    return copy.tobytes()


def build_prompts(ctx, env, backend, records, retrieval, split, facts):
    """Every prompt the stages need (natural, RAFT, mixed and solo packs) and every target, tokenised once."""
    sizes, visible = ctx.sizes, ctx.cache["visible"]
    text_of = ctx.cache["text_of"]
    prompts = {}

    def natural(item, question):
        docs = [doc for doc, _score in retrieval[item][:sizes.pack]]
        prompts[f"nat|{item}"] = (mix_text.chat_prompt([visible[doc] for doc in docs], question), docs)

    for entry in training_entries(ctx):
        if entry["item"] in ctx.cache["natural_items"]:
            natural(entry["item"], entry["question"])
    for entry in evaluation_entries(ctx):
        natural(entry["item"], entry["question"])
    raft_items = []
    for item in sorted(ctx.cache["raft_candidates"]):
        record = records[item]
        docs = mix_core.raft_pack(record["dataset"], record["qkey"], record["golden"], record["top12_ids"], text_of,
                                  sizes.pack)
        if docs is not None:
            prompts[f"raft|{item}"] = (mix_text.chat_prompt([visible[doc] for doc in docs], record["question"]), docs)
            raft_items.append(item)
    for dataset in TRAIN_DATASETS:
        for name in ("ptrain", "pdiag", "pfall"):
            for pair in split[dataset][name]:
                for index, item in ((1, pair["q1"]), (2, pair["q2"])):
                    question = records[item]["question"]
                    prompts[mix_core.mix_key_of(pair["pair_id"], index)] = (
                        mix_text.chat_prompt([visible[doc] for doc in pair["mix"]], question), pair["mix"])
                    solo = pair["solo1"] if index == 1 else pair["solo2"]
                    prompts[mix_core.solo_key_of(pair["pair_id"], index)] = (
                        mix_text.chat_prompt([visible[doc] for doc in solo], question), solo)
    keys = sorted(prompts)
    writer = StoreWriter()
    say(f"{ctx.run} prep: tokenising {len(keys)} prompts")
    encoded = env.encode(backend["model"], [prompts[key][0] for key in keys])
    for key, ids in zip(keys, encoded):
        writer.add(key, ids, prompts[key][0], prompts[key][1])
    stop = facts["special_tokens"][mix_text.IM_END]["ids"][0]
    targets = sorted(item for item, record in records.items() if record["target"] is not None)
    encoded = env.encode(backend["model"], [records[item]["target"] for item in targets] + ["N/A"])
    for item, ids in zip(targets, encoded[:-1]):
        writer.add(mix_core.target_key(item), list(ids) + [stop], records[item]["target"])
    writer.add(NA_KEY, list(encoded[-1]) + [stop], "N/A")
    writer.write(ctx.path("prep", "store"))
    lengths = {row["key"]: row["length"] for row in writer.rows}
    return raft_items, lengths, {row["key"]: row for row in writer.rows}


def stage_prep(ctx, env):
    if "prep" in ctx.args.get("reuse", []):
        return reuse_stage(ctx, "M_PREP", "prep", check=reuse_prep_check), "reused"
    sizes = ctx.sizes
    info = read_json(ctx.path("inputs", "inputs_data.json"))
    backend, facts = info["backend"], info["tokenizer"]
    entries = training_entries(ctx) + evaluation_entries(ctx)
    retrieval, vectors = run_retrieval(ctx, env, backend, entries)
    docs = {doc for found in retrieval.values() for doc, _score in found}
    visible = build_visible(ctx, env, backend, docs)
    ctx.cache["visible"] = visible
    ctx.cache["text_of"] = lambda doc: mix_text.visible_text(visible[doc])
    records = {entry["item"]: question_record(entry, retrieval[entry["item"]], ctx.cache["text_of"])
               for entry in training_entries(ctx)}
    ctx.cache["eval_questions"] = {entry["item"]: entry["question"] for entry in evaluation_entries(ctx)}
    split, kept, summary = mine_pairs(ctx, env, records, vectors)
    write_lines(ctx.path("prep", "pairs.jsonl"), kept)
    write_lines(ctx.path("prep", "questions.jsonl"), [records[item] for item in sorted(records)])
    natural_items = set()
    for dataset in TRAIN_DATASETS:
        natural_items |= {entry["item"] for name in ("devn", "u") for entry in load_set(ctx, f"{name}/{dataset}")}
        for name in ("ptrain", "pdiag", "pfall"):
            natural_items |= {item for pair in split[dataset][name] for item in (pair["q1"], pair["q2"])}
    ctx.cache["natural_items"] = natural_items
    ctx.cache["raft_candidates"] = {entry["item"] for dataset in TRAIN_DATASETS
                                    for entry in load_set(ctx, f"u/{dataset}")} | \
        {item for dataset in TRAIN_DATASETS for pair in split[dataset]["ptrain"] for item in (pair["q1"], pair["q2"])}
    raft_items, lengths, index = build_prompts(ctx, env, backend, records, retrieval, split, facts)
    for stage in ("pilot", "main"):
        write_json(ctx.path("prep", f"data-{stage}.json"), stage_data_file(ctx, split, records, raft_items, stage))
    write_json(ctx.path("prep", "pairs_summary.json"), pairs_summary(ctx, summary, split, index))
    write_lines(ctx.path("prep", "audit_pairs.jsonl"), audit_rows(ctx, split, records))
    check_prep(ctx, split, records, retrieval, index)
    outputs = ["prep/retrieval.jsonl", "prep/visible.jsonl", "prep/pairs.jsonl", "prep/questions.jsonl",
               "prep/store/ids.bin", "prep/store/index.jsonl", "prep/data-pilot.json", "prep/data-main.json",
               "prep/pairs_summary.json", "prep/audit_pairs.jsonl", "validity/V1b.json", "validity/V3.json",
               "validity/V4.json"]
    return outputs, None


def stage_data_file(ctx, split, records, raft_items, stage):
    us = {dataset: [{"item": entry["item"], "qkey": entry["qkey"]} for entry in load_set(ctx, f"u/{dataset}")]
          for dataset in TRAIN_DATASETS}
    pairs = {dataset: [{"pair_id": pair["pair_id"], "q1": pair["q1"], "q2": pair["q2"]}
                       for pair in split[dataset]["ptrain"]] for dataset in TRAIN_DATASETS}
    pairs, us = mix_core.stage_data(pairs, us, stage, ctx.sizes)
    items = {entry["item"] for found in us.values() for entry in found} | \
        {item for found in pairs.values() for pair in found for item in (pair["q1"], pair["q2"])}
    return {"stage": stage, "pairs": pairs, "u": us, "raft": sorted(set(raft_items) & items),
            "has_target": sorted(item for item in items if records[item]["target"] is not None),
            "no_target_u": sorted(entry["item"] for found in us.values() for entry in found
                                  if records[entry["item"]]["target"] is None)}


def pairs_summary(ctx, summary, split, index):
    def mean_length(keys):
        values = [index[key]["length"] for key in keys if key in index]
        return round(sum(values) / len(values), 1) if values else None

    lengths = {}
    for dataset in TRAIN_DATASETS:
        pairs = [pair for name in ("ptrain", "pdiag", "pfall") for pair in split[dataset][name]]
        lengths[dataset] = {
            "mix": mean_length([mix_core.mix_key_of(pair["pair_id"], i) for pair in pairs for i in (1, 2)]),
            "solo": mean_length([mix_core.solo_key_of(pair["pair_id"], i) for pair in pairs for i in (1, 2)]),
            "natural": mean_length([f"nat|{item}" for pair in pairs for item in (pair["q1"], pair["q2"])])}
    return {"protocol": PROTOCOL, "sets": summary, "prompt_tokens_mean": lengths}


def audit_rows(ctx, split, records):
    """2.17: per set the first 100 PTRAIN pairs by mix_key("audit", pair_id) with questions, gold answers and the
    visible parts of the three packs."""
    visible = ctx.cache["visible"]
    out = []
    for dataset in TRAIN_DATASETS:
        chosen = sorted(split[dataset]["ptrain"], key=lambda pair: mix_core.mix_key("audit", pair["pair_id"]))
        for pair in chosen[:ctx.sizes.audit]:
            row = {"dataset": dataset, "pair_id": pair["pair_id"]}
            for name, item in (("q1", pair["q1"]), ("q2", pair["q2"])):
                record = records[item]
                row[name] = {"question": record["question"], "golden": record["golden"], "target": record["target"],
                             "type": record["type"]}
            for kind in ("mix", "solo1", "solo2"):
                row[kind] = [{"doc": doc, "text": mix_text.visible_text(visible[doc])} for doc in pair[kind]]
            out.append(row)
    return out


def check_prep(ctx, split, records, retrieval, index):
    """V1 (the pairs), V3 and V4 from what was written."""
    text_of = ctx.cache["text_of"]
    keys = {"q_eval": set(), "excludes": {label: set() for label in mix_core.EVAL_SETS}}
    v1b = mix_core.v1_sets({}, split, keys, True)
    validity_part(ctx, "V1b", v1b)
    problems = []
    for dataset in TRAIN_DATASETS:
        for name in ("ptrain", "pdiag", "pfall"):
            for pair in split[dataset][name]:
                found = mix_core.check_pair(pair, records[pair["q1"]], records[pair["q2"]], text_of, ctx.sizes.pack)
                problems += [f"{pair['pair_id']}: {problem}" for problem in found]
    validity_part(ctx, "V3", {"pass": not problems, "problems": problems[:50], "count": len(problems)})
    visible = ctx.cache["visible"]
    bad = []
    for key, row in index.items():
        if not key.startswith("nat|"):
            continue
        item = key[4:]
        docs = [doc for doc, _score in retrieval[item][:ctx.sizes.pack]]
        question = records[item]["question"] if item in records else ctx.cache["eval_questions"][item]
        text = mix_text.chat_prompt([visible[doc] for doc in docs], question)
        if row.get("docs") != docs or row.get("sha256") != sha256_bytes(text.encode("utf-8")):
            bad.append(item)
    validity_part(ctx, "V4", {"pass": not bad, "problems": bad[:50], "count": len(bad)})


def after_prep(ctx):
    summary = read_json(ctx.path("prep", "pairs_summary.json"))
    p2 = {dataset: value["P2"] for dataset, value in summary["sets"].items()}
    if not all(value["pass"] for value in p2.values()):
        raise Verdict("MIX_UNTESTABLE", "PREMISE", "P2 does not hold: " + json.dumps(p2), EXIT_OK)
    validity_gate(ctx, ("V1a", "V1b", "V3", "V4"))


# ----------------------------------------------------------------------------- shared readers

def store_index(ctx):
    if "index" not in ctx.cache:
        ctx.cache["index"] = {row["key"]: row for row in load_lines(ctx.path("prep", "store", "index.jsonl"))}
    return ctx.cache["index"]


def length_of(ctx):
    index = store_index(ctx)
    return lambda prompt, target: index[prompt]["length"] + index[target]["length"]


def model_info(ctx):
    return read_json(ctx.path("inputs", "inputs_data.json"))["backend"]


def capacity(ctx):
    return read_json(ctx.path("cap", "capacity.json"))


def questions(ctx):
    if "questions" not in ctx.cache:
        ctx.cache["questions"] = {row["item"]: row for row in load_lines(ctx.path("prep", "questions.jsonl"))}
    return ctx.cache["questions"]


def pairs_of(ctx, name):
    """The pairs of one split, NQ first then HotpotQA, each in the split order."""
    key = f"pairs:{name}"
    if key not in ctx.cache:
        found = [pair for pair in load_lines(ctx.path("prep", "pairs.jsonl")) if pair["split"] == name]
        found.sort(key=lambda pair: (TRAIN_DATASETS.index(pair["dataset"]),
                                     mix_core.mix_key("split", pair["dataset"], pair["pair_id"])))
        ctx.cache[key] = found
    return ctx.cache[key]


def visible_map(ctx):
    if "visible" not in ctx.cache:
        ctx.cache["visible"] = {row["doc"]: (row["title"], row["body"])
                                for row in load_lines(ctx.path("prep", "visible.jsonl"))}
    return ctx.cache["visible"]


def texts_of(ctx, prompt_key):
    visible = visible_map(ctx)
    return [mix_text.visible_text(visible[doc]) for doc in store_index(ctx)[prompt_key]["docs"]]


# ----------------------------------------------------------------------------- job lists

def job_tokens(ctx, arm, seed, stage, data, targets):
    length = length_of(ctx)
    has = set(data["has_target"])
    total = 0
    for spec in mix_core.job_updates(arm, seed, stage, data["pairs"], data["u"], set(data["raft"]), targets,
                                     ctx.sizes, has_target=lambda item: item in has):
        total += mix_core.spec_tokens(spec, length)[1]
    return total


def check_rows(ctx):
    """V5's first questions (DEVN by mix_key("v5", item)) that have a target: (natural prompt, target)."""
    entries = [entry for dataset in TRAIN_DATASETS for entry in load_set(ctx, f"devn/{dataset}")]
    entries.sort(key=lambda entry: mix_core.mix_key("v5", entry["item"]))
    chosen = entries[:ctx.sizes.v5]
    records = questions(ctx)
    return chosen, [(f"nat|{entry['item']}", mix_core.target_key(entry["item"])) for entry in chosen
                    if records[entry["item"]]["target"] is not None]


def train_jobs(ctx, stage, seeds, k=None, cap=None):
    data = read_json(ctx.path("prep", f"data-{stage}.json"))
    targets_path = ctx.path("score", "targets.jsonl")
    targets = {row["item"]: row["t"] for row in load_lines(targets_path)} if targets_path.is_file() else \
        defaultdict(float)
    backend = model_info(ctx)
    _chosen, rows = check_rows(ctx)
    jobs = []
    for seed in seeds:
        for arm in mix_core.ARMS:
            name = f"{stage}-{arm}-{seed}"
            out = ctx.path(stage, "jobs", name)
            plan = {"kind": "train", "arm": arm, "seed": seed, "stage": stage, "model": backend["model"],
                    "store": str(ctx.path("prep", "store")), "data": str(ctx.path("prep", f"data-{stage}.json")),
                    "targets": str(targets_path), "sizes": asdict(ctx.sizes), "lora_seed": mix_core.mix_seed("lora", seed),
                    "cap": cap, "check_rows": rows[:ctx.sizes.v6_check], "out": str(out),
                    "tokens": str(out / "tokens.jsonl"), "done": str(out / "done.json"),
                    "outputs": [str(out / "result.json"), str(out / "lora.safetensors")]}
            jobs.append({"id": name, "arm": arm, "seed": seed, "tokens": job_tokens(ctx, arm, seed, stage, data,
                                                                                   targets), "plan": plan})
    return jobs


def eval_sets(stage):
    return ("devn", "pdiag") if stage == "pilot" else ("th", "tw", "tt", "nqr", "pfall", "pdiag", "devn")


def set_prompts(ctx, name):
    """The prompt keys of one evaluation set in its fixed order: natural sets by their set order; a pair set per
    pair (split order), per question, the mixed, solo and natural packs."""
    if name == "devn":
        return [f"nat|{entry['item']}" for dataset in TRAIN_DATASETS for entry in load_set(ctx, f"devn/{dataset}")]
    if name in mix_core.EVAL_SETS:
        return [f"nat|{entry['item']}" for entry in load_set(ctx, name)]
    out = []
    for pair in pairs_of(ctx, name):
        for index, item in ((1, pair["q1"]), (2, pair["q2"])):
            out += [mix_core.mix_key_of(pair["pair_id"], index), mix_core.solo_key_of(pair["pair_id"], index),
                    f"nat|{item}"]
    return out


def decode_jobs(ctx, stage, models, k, cap):
    """models: [(name, LoRA path or None)]. Each model's prompts of one set are cut into consecutive parts of at most
    the phase's tokens over (slots x EVAL_UNITS_PER_SLOT), so that the queue ends in small jobs and the cards finish
    close together (2.9, 2.13: the queueing is engineering); V2 and the readings join the parts again."""
    backend, index = model_info(ctx), store_index(ctx)
    lists = []
    for model, lora in models:
        for name in eval_sets(stage):
            keys = set_prompts(ctx, name)
            lists.append((model, lora, name, keys, sum(index[key]["length"] + mix_core.MAX_NEW_TOKENS
                                                       for key in keys)))
    limit = -(-sum(item[4] for item in lists) // (ctx.sizes.gpus * k * EVAL_UNITS_PER_SLOT))
    jobs = []
    for model, lora, name, keys, tokens in lists:
        if not keys:
            continue
        parts = max(1, min(len(keys), -(-tokens // max(1, limit))))
        size = -(-len(keys) // parts)
        for part, begin in enumerate(range(0, len(keys), size)):
            chunk = keys[begin:begin + size]
            out = ctx.path(stage, "eval", model, name)
            plan = {"kind": "decode", "model": backend["model"], "lora": lora, "store": str(ctx.path("prep", "store")),
                    "prompts": chunk, "cap": cap, "out": str(out / f"pred-{part:02d}.jsonl"),
                    "tokens": str(out / f"tokens-{part:02d}.jsonl"), "done": str(out / f"done-{part:02d}.json"),
                    "outputs": [str(out / f"pred-{part:02d}.jsonl")]}
            jobs.append({"id": f"{stage}-eval-{model}-{name}-{part:02d}", "model": model, "set": name, "part": part,
                         "tokens": sum(index[key]["length"] + mix_core.MAX_NEW_TOKENS for key in chunk),
                         "plan": plan})
    return jobs


def predictions(job):
    rows = read_chunk(job["plan"]["out"])
    if rows is None:
        raise StageFailed("UNIT_MISSING", f"{job['id']}: predictions missing or damaged")
    return rows


def check_v2(ctx, jobs):
    """V2: per set, every model's answers (its parts joined in order) cover the set's prompts exactly once, and every
    model recorded the same prompt hash for the same prompt."""
    problems, joined = [], defaultdict(list)
    for job in sorted(jobs, key=lambda job: (job["set"], job["model"], job.get("part", 0))):
        joined[(job["set"], job["model"])] += predictions(job)
    reference = {}
    for (name, model), rows in sorted(joined.items()):
        keys = [row["p"] for row in rows]
        if len(keys) != len(set(keys)):
            problems.append(f"{model}/{name}: repeated prompts")
        if keys != set_prompts(ctx, name):
            problems.append(f"{model}/{name}: the answered prompts differ from the set's")
        shas = {row["p"]: row["sha"] for row in rows}
        if name not in reference:
            reference[name] = shas
        elif shas != reference[name]:
            problems.append(f"{model}/{name}: prompt hashes differ from the other models'")
    return {"pass": not problems, "problems": problems[:50], "count": len(problems),
            "models_by_set": dict(Counter(name for name, _model in joined))}


# ----------------------------------------------------------------------------- cap (2.13)

def probe_prompts(ctx):
    data = read_json(ctx.path("prep", "data-pilot.json"))
    keys = []
    for dataset in TRAIN_DATASETS:
        for pair in data["pairs"][dataset]:
            keys += [mix_core.mix_key_of(pair["pair_id"], i) for i in (1, 2)] + \
                [mix_core.solo_key_of(pair["pair_id"], i) for i in (1, 2)]
        keys += [f"nat|{entry['item']}" for entry in data["u"][dataset]]
    keys.sort(key=lambda key: mix_core.mix_key("cap", key))
    return keys[:CAP_PROMPTS]


def window_mean(rows, begin, end, column):
    values = [row[column] for row in rows if begin <= row[0] <= end]
    return sum(values) / len(values) if values else None


def cap_launch(ctx, env, k, keys):
    """One capacity launch: 4 x k probe processes, every candidate measured together on all of them."""
    devices, backend = env.devices(), model_info(ctx)
    directory = ctx.path("cap", f"k{k}")
    slots = mix_core.slot_list(devices, k)
    jobs = []
    for rank, (_card, _slot) in enumerate(slots):
        out = directory / f"rank-{rank:02d}.json"
        plan = {"kind": "cap", "model": backend["model"], "store": str(ctx.path("prep", "store")),
                "probe_prompts": keys, "barrier": str(directory / "barrier"), "rank": rank, "size": len(slots),
                "lora_seed": mix_core.mix_seed("lora", "cap"), "train_passes": CAP_TRAIN_PASSES,
                "eval_batches": CAP_EVAL_BATCHES, "out": str(out), "done": str(directory / f"rank-{rank:02d}.done"),
                "outputs": [str(out)], "tokens": None}
        jobs.append({"id": f"cap-k{k}-r{rank:02d}", "tokens": 1, "plan": plan})
    if not all(job_done(job) for job in jobs):  # a launch is all or nothing: the slots meet at every candidate
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
    events = run_jobs(ctx, env, f"cap-k{k}", jobs, k, "cap", linked=True)
    results = [read_json(job["plan"]["out"]) for job in jobs]
    samples = read_samples(ctx.path("logs", f"gpu-cap-k{k}.csv"))
    out = {}
    for kind in ("train", "eval"):
        caps = sorted({int(cap) for result in results for cap in result[kind]})
        out[kind] = {}
        for cap in caps:
            rows = [result[kind].get(str(cap)) for result in results]
            if any(row is None for row in rows):
                continue
            cards = {}
            for card in devices:
                mine = [row for row in rows if row["card"] == card]
                name = card_name(card, events)
                begin, end = max(row["begin"] for row in mine), min(row["end"] for row in mine)
                overflow = any(row["overflow"] for row in mine)
                cards[name] = {"tps": None if overflow else sum(row["tps"] for row in mine), "overflow": overflow,
                               "peak_mib_process_max": max(row["peak_mib"] for row in mine),
                               "util_mean": window_mean(samples.get(name, []), begin, end, 1),
                               "mem_used_max_mib": max((row[2] for row in samples.get(name, [])
                                                        if begin <= row[0] <= end), default=None),
                               "power_mean_w": window_mean(samples.get(name, []), begin, end, 4),
                               "power_limit_w": max((row[5] for row in samples.get(name, [])), default=None)}
            overflow = any(value["overflow"] for value in cards.values())
            tps = None if overflow else sum(value["tps"] for value in cards.values()) / len(cards)
            out[kind][cap] = {"tps": tps, "overflow": overflow, "cards": cards}
    return out


def rehearse(ctx, env, mode, k, cap, keys, label=None):
    """The rehearsal (2.13) of `mode` (train or eval) at (k, cap); `label` names it (train-pilot: the pilot's own
    training configuration when it differs from the main trial's)."""
    label = label or mode
    devices, backend = env.devices(), model_info(ctx)
    directory = ctx.path("cap", f"rehearse-{label}")
    slots = mix_core.slot_list(devices, k)
    jobs = []
    for rank, _slot in enumerate(slots):
        out = directory / f"rank-{rank:02d}.json"
        plan = {"kind": "rehearse", "mode": mode, "model": backend["model"], "store": str(ctx.path("prep", "store")),
                "probe_prompts": keys, "barrier": str(directory / "barrier"), "rank": rank, "size": len(slots),
                "lora_seed": mix_core.mix_seed("lora", "cap"), "cap": cap, "seconds": REHEARSE_SECONDS[mode],
                "out": str(out), "tokens": str(directory / f"rank-{rank:02d}.tokens.jsonl"),
                "done": str(directory / f"rank-{rank:02d}.done"), "outputs": [str(out)]}
        jobs.append({"id": f"rehearse-{label}-r{rank:02d}", "tokens": 1, "plan": plan})
    if not all(job_done(job) for job in jobs):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
    events = run_jobs(ctx, env, f"cap-rehearse-{label}", jobs, k, mode, linked=True)
    return jobs, events


def steady_reference(ctx, phase, jobs):
    """The capacity steady state of one rehearsal (its last complete launch): per card, the samples and tokens from
    60 s after its first busy sample."""
    samples = read_samples(ctx.path("logs", f"gpu-{phase}.csv"))
    reader = tokens_reader(jobs)
    found = [events for events in phase_events(ctx, phase) if events.get("jobs")][-1:]
    out = {}
    for events in found:
        for card in events["cards"]:
            mine = [event for event in events["jobs"] if event["card"] == card and event.get("end") is not None]
            if not mine:
                continue
            begin, end = min(event["start"] for event in mine), max(event["end"] for event in mine)
            tokens = [item for event in mine for item in reader(event["job"])]
            out[card_name(card, events)] = mix_core.steady(samples.get(card_name(card, events), []), tokens, begin,
                                                           end)
    return out


def estimate_hours(ctx, devices, train, k_eval, eval_tps):
    """Predicted wall clock (hours) of the pilot and the main trial from the measured throughput: the list schedule
    of the training jobs on the slots, then the evaluation tokens over the four cards. train = {stage: (k, per-card
    throughput)}."""
    out = {}
    for stage, seeds, models in (("pilot", (mix_core.PILOT_SEED,), len(mix_core.ARMS)),
                                 ("main", mix_core.MAIN_SEEDS, len(mix_core.ARMS) * 3 + 1)):
        k_train, train_tps = train[stage]
        jobs = train_jobs(ctx, stage, seeds)
        per_slot = train_tps / k_train if train_tps else None
        if not per_slot:
            out[stage] = None
            continue
        _placed, makespan = mix_core.simulate_slots(jobs, devices, k_train, speed=lambda job: job["tokens"] / per_slot)
        index = store_index(ctx)
        eval_tokens = models * sum(index[key]["length"] + mix_core.MAX_NEW_TOKENS
                                   for name in eval_sets(stage) for key in set_prompts(ctx, name))
        eval_seconds = eval_tokens / (eval_tps * len(devices)) if eval_tps else None
        out[stage] = {"train_hours": makespan / 3600, "eval_hours": eval_seconds / 3600 if eval_seconds else None,
                      "total_hours": (makespan + (eval_seconds or 0)) / 3600,
                      "train_tokens": sum(job["tokens"] for job in jobs), "eval_tokens": eval_tokens}
    return out


def stage_cap(ctx, env):
    devices = env.devices()
    keys = probe_prompts(ctx)
    measured = {"train": {}, "eval": {}}
    for k in mix_core.SLOTS:
        found = cap_launch(ctx, env, k, keys)
        measured["train"][k] = found["train"]
        measured["eval"][k] = found["eval"]
    k_train, cap_train, best_train = mix_core.choose_train(measured["train"])
    k_eval, cap_eval, best_eval = mix_core.choose_eval(measured["eval"])
    pilot_jobs = len(mix_core.ARMS)  # one seed
    k_pilot = mix_core.phase_k(k_train, pilot_jobs, len(devices)) if k_train else None
    cap_pilot, best_pilot = mix_core.cap_at(measured["train"], k_pilot) if k_pilot else (None, None)
    result = {"protocol": PROTOCOL, "candidates": {"train": list(mix_core.TRAIN_CAPS), "eval": list(mix_core.EVAL_CAPS)},
              "measured": mix_core.plain(measured), "mps": env.mps(), "gradient_checkpointing": True,
              "memory_share_per_card": float(mix_core.MEMORY_SHARE)}
    f1_ok = k_train is not None and k_eval is not None
    result["f1"] = {"pass": f1_ok, "train": {"k": k_train, "cap": cap_train, "tps_per_card": best_train},
                    "pilot_train": {"k": k_pilot, "cap": cap_pilot, "tps_per_card": best_pilot, "jobs": pilot_jobs,
                                    "rule": "k = min(k_train, max(1, jobs // 4)); cap as F1 at that k"},
                    "eval": {"k": k_eval, "cap": cap_eval, "tps_per_card": best_eval},
                    "k_tolerance": float(mix_core.K_TOLERANCE)}
    if f1_ok:
        rehearsal, references = {}, {}
        runs = [("train", "train", k_train, cap_train), ("eval", "eval", k_eval, cap_eval)]
        if k_pilot != k_train:  # the pilot's own training configuration gets its own capacity steady state
            runs.insert(1, ("train-pilot", "train", k_pilot, cap_pilot))
        for label, mode, k, cap in runs:
            table = measured[mode]
            jobs, _events = rehearse(ctx, env, mode, k, cap, keys, label)
            steady = steady_reference(ctx, f"cap-rehearse-{label}", jobs)
            per_card_tps = {name: value["tps"] for name, value in table[k][cap]["cards"].items()}
            reference = {"power": {name: value["power_mean_w"] for name, value in steady.items() if value},
                         "tps": per_card_tps}
            readings = phase_readings(ctx, f"cap-rehearse-{label}", jobs, mode, reference, last_only=True)
            rehearsal[label] = {"mode": mode, "k": k, "cap": cap, "seconds": REHEARSE_SECONDS[mode],
                                "steady": steady, "readings": readings}
            references[label] = reference
        result["rehearsal"] = rehearsal
        result["reference"] = references
        result["f2_f3_lines_met"] = all(value["readings"]["lines_met"] for value in rehearsal.values())
        result["f2_f3_report_only"] = True
        result["estimate_hours"] = estimate_hours(ctx, devices, {"pilot": (k_pilot, best_pilot),
                                                                 "main": (k_train, best_train)}, k_eval, best_eval)
        main = (result["estimate_hours"].get("main") or {}).get("total_hours")
        result["main_over_limit"] = main is None or main > MAIN_HOURS_LIMIT
    result["pass"] = f1_ok  # v2: F2 and F3 are reported only (2.13)
    write_json(ctx.path("cap", "capacity.json"), result)
    return ["cap/capacity.json"], None


def after_cap(ctx):
    found = capacity(ctx)
    if not found["pass"]:
        raise Verdict("FULL_LOAD_FAIL", "CAP_NO_CONFIG", "F1 found no configuration that runs: for training or for "
                      "evaluation every candidate of every k ran out of memory (2.13, 2.16 row 5)", EXIT_FULL_LOAD)
    if found.get("main_over_limit") and not ctx.args.get("accept_long_main"):
        raise Wait(f"the main trial is estimated at {found['estimate_hours']['main']} hours (> {MAIN_HOURS_LIMIT}); "
                   "return capacity.json and wait for the answer, then resume with --accept-long-main")


def chosen(ctx, stage="main"):
    """(k, cap) of the training of `stage` (the pilot's from F1 at its own k, 2.13) and of the evaluation."""
    found = capacity(ctx)["f1"]
    train = found["pilot_train"] if stage == "pilot" else found["train"]
    return train["k"], train["cap"], found["eval"]["k"], found["eval"]["cap"]


# ----------------------------------------------------------------------------- score (2.8, V5)

def stage_score(ctx, env):
    """2.8 and V5 on the initial model: the solo and mixed packs of PTRAIN scored (24,000 rows each), DEVN decoded
    (4,000 prompts, report only), V5; three GPU segments (scoring, decoding, V5), each read on its own (report
    only: the verdict reads the full load of cap and of the pilot)."""
    if "score" in ctx.args.get("reuse", []):
        return reuse_stage(ctx, "M_SCORE", "score", check=reuse_score_check), "reused"
    _k_train, _cap_train, k_eval, cap_eval = chosen(ctx)
    backend = model_info(ctx)
    store = str(ctx.path("prep", "store"))
    rows_solo, rows_mix = [], []
    for pair in pairs_of(ctx, "ptrain"):
        pid, one, two = pair["pair_id"], pair["q1"], pair["q2"]
        for rows, key_of in ((rows_solo, mix_core.solo_key_of), (rows_mix, mix_core.mix_key_of)):
            rows += [[key_of(pid, 1), mix_core.target_key(one)], [key_of(pid, 1), mix_core.target_key(two)],
                     [key_of(pid, 2), mix_core.target_key(two)], [key_of(pid, 2), mix_core.target_key(one)]]
    units = ctx.sizes.gpus * k_eval
    length, index_rows = length_of(ctx), store_index(ctx)
    directory = ctx.path("score")

    def unit(name, kind, tokens, **fields):
        out = directory / "units" / name
        result = {"score": "scores.jsonl", "decode": "pred.jsonl", "v5": "v5.json"}[kind]
        return {"id": name, "tokens": tokens, "plan": {
            "kind": kind, "model": backend["model"], "lora": None, "store": store, "cap": cap_eval, **fields,
            "out": str(out / result), "tokens": None if kind == "v5" else str(out / "tokens.jsonl"),
            "done": str(out / "done.json"), "outputs": [str(out / result)]}}

    scoring = [unit(f"score-{index:02d}", "score", sum(length(p, t) for p, t in part), rows=part)
               for index, part in enumerate(balanced_units(rows_solo + rows_mix, units))]
    decoding = [unit(f"decode-{index:02d}", "decode", sum(index_rows[key]["length"] + mix_core.MAX_NEW_TOKENS
                                                          for key in part), prompts=part)
                for index, part in enumerate(balanced_units(set_prompts(ctx, "devn"), units))]
    for job in decoding:
        job["set"] = "devn"
    chosen_entries, v5_rows = check_rows(ctx)
    check = [unit("v5", "v5", 1, prompts=[f"nat|{entry['item']}" for entry in chosen_entries], rows=v5_rows)]
    readings = {}
    for phase, jobs, k in (("score-score", scoring, k_eval), ("score-decode", decoding, k_eval),
                           ("score-v5", check, 1)):
        run_jobs(ctx, env, phase, jobs, k, "eval")
        readings[phase] = phase_readings(ctx, phase, jobs, "eval", full_load_reference(ctx).get("eval", {}))
    write_json(directory / "score_gpu.json", {"report_only": True, "readings": readings})
    scores = {}
    for job in scoring:
        found = read_chunk(job["plan"]["out"])
        if found is None:
            raise StageFailed("UNIT_MISSING", f"{job['id']}: scores missing or damaged")
        for row in found:
            scores[(row["p"], row["t"])] = row["s"]
    write_targets(ctx, scores)
    preds = {}
    for job in decoding:
        for row in predictions(job):
            preds[row["p"]] = row["pred"]
    base = natural_readings(ctx, "devn", preds)
    write_json(directory / "base_devn.json", {key: value for key, value in base.items() if key != "bits"})
    v5 = read_json(check[0]["plan"]["out"])
    sizes = ctx.sizes
    agree = sum(1 for a, b in zip(v5["batched"], v5["single"]) if a == b)
    diffs = [abs(a - b) for a, b in zip(v5["s_batched"], v5["s_single"])]
    ok = len(v5["batched"]) == len(v5["single"]) == sizes.v5 and agree >= sizes.v5_agree and \
        len(diffs) == len(v5_rows) and all(value <= sizes.v5_tolerance for value in diffs)
    largest = sorted(range(len(diffs)), key=lambda index: -diffs[index])[:5]
    validity_part(ctx, "V5", {"pass": bool(ok), "questions": len(v5["batched"]), "agree": agree,
                              "needed": sizes.v5_agree, "scored": len(diffs),
                              "max_abs_s_diff": max(diffs) if diffs else None, "tolerance": sizes.v5_tolerance,
                              "differ_at": [index for index, (a, b) in enumerate(zip(v5["batched"], v5["single"]))
                                            if a != b][:20],
                              "over_tolerance": sum(1 for value in diffs if value > sizes.v5_tolerance),
                              "largest_s_diffs": [[index, diffs[index]] for index in largest],
                              "revision": v5.get("revision"), "dtype": v5.get("dtype")})
    return ["score/targets.jsonl", "score/targets_summary.json", "score/base_devn.json", "score/score_gpu.json",
            "validity/V5.json"], None


def write_targets(ctx, scores):
    """t_i = clip(m_i(solo pack i), 0, 2) for every PTRAIN question, with the report-only readings of 2.17."""
    rows, clipped_low, clipped_high, both_positive, active = [], 0, 0, 0, 0
    pairs = pairs_of(ctx, "ptrain")
    for pair in pairs:
        pid, one, two = pair["pair_id"], pair["q1"], pair["q2"]
        t1, t2 = mix_core.target_key(one), mix_core.target_key(two)
        solo = [[scores[(mix_core.solo_key_of(pid, 1), t1)], scores[(mix_core.solo_key_of(pid, 1), t2)]],
                [scores[(mix_core.solo_key_of(pid, 2), t1)], scores[(mix_core.solo_key_of(pid, 2), t2)]]]
        mix = [[scores[(mix_core.mix_key_of(pid, 1), t1)], scores[(mix_core.mix_key_of(pid, 1), t2)]],
               [scores[(mix_core.mix_key_of(pid, 2), t1)], scores[(mix_core.mix_key_of(pid, 2), t2)]]]
        m_solo, m_mix = mix_core.margins(solo), mix_core.margins(mix)
        targets = (mix_core.isolation_target(m_solo[0]), mix_core.isolation_target(m_solo[1]))
        for item, t, ms, mm in ((one, targets[0], m_solo[0], m_mix[0]), (two, targets[1], m_solo[1], m_mix[1])):
            rows.append({"item": item, "pair_id": pid, "t": t, "m_solo": ms, "m_mix": mm})
            clipped_low += int(ms <= 0)
            clipped_high += int(ms >= mix_core.TARGET_HIGH)
        both_positive += int(m_solo[0] > 0 and m_solo[1] > 0)
        active += int(mix_core.pair_term("ISO", mix, targets, mix_core.FloatOps) > 0)
    write_lines(ctx.path("score", "targets.jsonl"), rows)
    n = len(rows)
    write_json(ctx.path("score", "targets_summary.json"), {
        "protocol": PROTOCOL, "questions": n, "pairs": len(pairs),
        "clipped_to_0_share": clipped_low / n if n else None, "clipped_to_2_share": clipped_high / n if n else None,
        "both_initial_margins_positive_share": both_positive / len(pairs) if pairs else None,
        "initial_iso_term_positive_share": active / len(pairs) if pairs else None,
        "t_mean": sum(row["t"] for row in rows) / n if n else None})


def after_score(ctx):
    validity_gate(ctx, ("V5",))


# ----------------------------------------------------------------------------- readings of answers (2.10)

def golden_of(ctx, item):
    found = questions(ctx).get(item)
    if found is not None:
        return found["golden"]
    return ctx.cache["eval_golden"][item]


def natural_readings(ctx, name, preds):
    """EM, F1 and the capture counts of one natural set; preds: {prompt key: prediction}."""
    keys = set_prompts(ctx, name)
    right, f1_sum, e_count, k_count, visible_gold, empty = 0, 0.0, 0, 0, 0, 0
    bits = []
    for key in keys:
        item = key[4:]
        golden = golden_of(ctx, item)
        pred = preds[key]
        hit = mix_text.em(pred, golden)
        bits.append(hit)
        right += hit
        f1_sum += mix_text.f1(pred, golden)
        texts = texts_of(ctx, key)
        e, k = mix_text.capture(pred, golden, texts)
        e_count += int(e)
        k_count += int(k)
        visible_gold += int(mix_text.gold_in_pack(golden, texts))
        empty += int(not pred)
    n = len(keys)
    return {"set": name, "questions": n, "right": right, "em": 100 * right / n if n else None,
            "f1": 100 * f1_sum / n if n else None, "E": e_count, "K": k_count,
            "gold_visible_share": visible_gold / n if n else None, "empty_share": empty / n if n else None,
            "bits": bits}


def pair_readings(ctx, name, preds):
    """One pair set: per pair both questions on the mixed, solo and natural packs; crossings on the mixed pack."""
    by_dataset = defaultdict(list)
    cross, mix_answers, right = 0, 0, Counter()
    for pair in pairs_of(ctx, name):
        pid = pair["pair_id"]
        g1, g2 = golden_of(ctx, pair["q1"]), golden_of(ctx, pair["q2"])
        m1, m2 = preds[mix_core.mix_key_of(pid, 1)], preds[mix_core.mix_key_of(pid, 2)]
        e1, e2 = mix_text.em(m1, g1), mix_text.em(m2, g2)
        cross += int(mix_text.crossed(m1, g2)) + int(mix_text.crossed(m2, g1))
        mix_answers += 2
        right["mix"] += e1 + e2
        right["solo"] += mix_text.em(preds[mix_core.solo_key_of(pid, 1)], g1) + \
            mix_text.em(preds[mix_core.solo_key_of(pid, 2)], g2)
        right["natural"] += mix_text.em(preds[f"nat|{pair['q1']}"], g1) + mix_text.em(preds[f"nat|{pair['q2']}"], g2)
        by_dataset[pair["dataset"]].append(int(e1 and e2))
    n = mix_answers
    both = {dataset: by_dataset.get(dataset, []) for dataset in TRAIN_DATASETS}
    return {"set": name, "pairs": n // 2, "mix_answers": n, "crossings": cross, "crossing_rate": cross / n if n else None,
            "right": dict(right), "accuracy": {key: value / n for key, value in right.items()} if n else {},
            "both_right": {dataset: sum(values) for dataset, values in both.items()},
            "both_right_share": sum(sum(values) for values in both.values()) / (n // 2) if n else None,
            "pair_bits": both}


def collect_preds(jobs):
    out = defaultdict(dict)
    for job in jobs:
        for row in predictions(job):
            out[(job["model"], job["set"])][row["p"]] = row["pred"]
    return out


# ----------------------------------------------------------------------------- pilot (2.14)

def v6_check(jobs, sizes):
    problems = {}
    for job in jobs:
        path = Path(job["plan"]["out"]) / "result.json"
        result = read_json(path) if path.is_file() else {}
        found = mix_core.v6_job(result, mix_core.update_count(job["arm"], job["plan"]["stage"], sizes),
                                bool(result.get("check_differs")))
        if found:
            problems[job["id"]] = found
    return {"pass": not problems, "problems": problems}


def full_load_reference(ctx):
    found = capacity(ctx)
    return found.get("reference", {})


def stage_pilot(ctx, env):
    if "pilot" in ctx.args.get("reuse", []):
        return reuse_stage(ctx, "M_PILOT", "pilot", check=reuse_pilot_check), "reused"
    k_train, cap_train, k_eval, cap_eval = chosen(ctx, "pilot")
    jobs = train_jobs(ctx, "pilot", (mix_core.PILOT_SEED,), k_train, cap_train)
    for job in jobs:
        job["plan"]["cap"] = cap_train
    run_jobs(ctx, env, "pilot-train", jobs, k_train, "train")
    v6 = v6_check(jobs, ctx.sizes)
    validity_part(ctx, "V6-pilot", v6)
    references = full_load_reference(ctx)
    full = {"train": phase_readings(ctx, "pilot-train", jobs, "train",
                                    references.get("train-pilot", references.get("train", {})))}
    if not v6["pass"]:
        write_json(ctx.path("pilot", "full_load.json"), full)
        return ["validity/V6-pilot.json", "pilot/full_load.json"], "V6"
    models = [(f"{job['arm']}-{job['seed']}", str(Path(job["plan"]["out"]) / "lora.safetensors")) for job in jobs]
    evals = decode_jobs(ctx, "pilot", models, k_eval, cap_eval)
    run_jobs(ctx, env, "pilot-eval", evals, k_eval, "eval")
    full["eval"] = phase_readings(ctx, "pilot-eval", evals, "eval", references.get("eval", {}))
    write_json(ctx.path("pilot", "full_load.json"), full)
    v2 = check_v2(ctx, evals)
    validity_part(ctx, "V2-pilot", v2)
    if not v2["pass"]:
        return ["validity/V6-pilot.json", "validity/V2-pilot.json", "pilot/full_load.json"], "V2"
    preds = collect_preds(evals)
    arms = {}
    for job in jobs:
        model = f"{job['arm']}-{job['seed']}"
        devn = natural_readings(ctx, "devn", preds[(model, "devn")])
        pdiag = pair_readings(ctx, "pdiag", preds[(model, "pdiag")])
        arms[job["arm"]] = {"devn": {key: value for key, value in devn.items() if key != "bits"},
                            "pdiag": {key: value for key, value in pdiag.items() if key != "pair_bits"}}
    nat, iso = arms["NAT"], arms["ISO"]
    lines = mix_core.stop_lines(nat["devn"]["K"], nat["devn"]["questions"], nat["pdiag"]["crossings"],
                                iso["pdiag"]["crossings"], nat["pdiag"]["mix_answers"], iso["devn"]["right"],
                                nat["devn"]["right"])
    stop = any(line["stop"] for line in lines.values())
    full_ok = all(value.get("lines_met", False) for value in full.values())
    write_json(ctx.path("pilot", "pilot.json"), {
        "protocol": PROTOCOL, "seed": mix_core.PILOT_SEED, "stop_lines": lines,
        "decision": "MIX_PILOT_STOP" if stop else "PILOT_CONTINUE", "arms": arms,
        "full_load": {"report_only": True, "lines_met": full_ok, "readings": full},
        "report_only": "every reading except S1-S3"})
    return ["validity/V6-pilot.json", "validity/V2-pilot.json", "pilot/full_load.json", "pilot/pilot.json"], None


def after_pilot(ctx):
    validity_gate(ctx, ("V6-pilot", "V2-pilot"))
    pilot = read_json(ctx.path("pilot", "pilot.json"))
    if pilot["decision"] == "MIX_PILOT_STOP":
        raise Verdict("MIX_PILOT_STOP", "STOP_LINE", "a stop line of 2.14 holds", EXIT_OK)
    # v2: the pilot's full-load readings are reported only (2.13)


# ----------------------------------------------------------------------------- main (2.15)

def stage_main(ctx, env):
    k_train, cap_train, k_eval, cap_eval = chosen(ctx)
    jobs = train_jobs(ctx, "main", mix_core.MAIN_SEEDS, k_train, cap_train)
    for job in jobs:
        job["plan"]["cap"] = cap_train
    if "train" in ctx.args.get("reuse", []):
        reuse_jobs(ctx, jobs)
    run_jobs(ctx, env, "main-train", jobs, k_train, "train")
    v6 = v6_check(jobs, ctx.sizes)
    validity_part(ctx, "V6-main", v6)
    references = full_load_reference(ctx)
    full = {"train": phase_readings(ctx, "main-train", jobs, "train", references.get("train", {}))}
    if not v6["pass"]:
        write_json(ctx.path("main", "full_load.json"), full)
        return ["validity/V6-main.json", "main/full_load.json"], "V6"
    models = [(f"{job['arm']}-{job['seed']}", str(Path(job["plan"]["out"]) / "lora.safetensors")) for job in jobs]
    models.append(("BASE", None))
    evals = decode_jobs(ctx, "main", models, k_eval, cap_eval)
    run_jobs(ctx, env, "main-eval", evals, k_eval, "eval")
    full["eval"] = phase_readings(ctx, "main-eval", evals, "eval", references.get("eval", {}))
    write_json(ctx.path("main", "full_load.json"), full)
    v2 = check_v2(ctx, evals)
    validity_part(ctx, "V2-main", v2)
    manifest = {job["id"]: {"model": job["model"], "set": job["set"], "out": job["plan"]["out"],
                            "sha256": sha256_file(job["plan"]["out"])} for job in evals}
    write_json(ctx.path("main", "eval_manifest.json"), {"jobs": manifest,
                                                        "train": {job["id"]: job["plan"]["out"] for job in jobs}})
    return ["validity/V6-main.json", "validity/V2-main.json", "main/full_load.json", "main/eval_manifest.json"], None


def after_main(ctx):
    validity_gate(ctx, ("V6-main", "V2-main"))


# ----------------------------------------------------------------------------- read (2.10, 2.15, 2.16)

def eval_golden(ctx, env):
    """The gold answers of the evaluation sets, read again from the data files only now (2.3), with the files'
    hashes checked against those of M_INPUTS."""
    recorded = read_json(ctx.path("inputs", "inputs_data.json"))["files"]
    out = {}
    for label, (dataset, split) in mix_core.EVAL_FILES.items():
        rows, stats, _keys = env.read_rows(ctx.args, dataset, split)
        if stats.get("sha256") != recorded[f"{dataset}/{split}"].get("sha256"):
            raise InputsFailed("INPUTS_CHANGED", f"{dataset}/{split} changed since M_INPUTS")
        by_key = {row["qkey"]: row["golden"] for row in rows}
        for entry in load_set(ctx, label):
            out[entry["item"]] = by_key[entry["qkey"]]
    return out


def run_comparisons(env, needed, bits, pair_bits, reps):
    tasks = []
    for kind, a, b in needed:
        source = bits if kind == "natural" else pair_bits
        strata = mix_core.MAIN_SETS if kind == "natural" else TRAIN_DATASETS
        tasks.append((kind, a, b, {key: source[key] for key in source if key[0] in (a, b)}, strata, reps))
    if env.name == "factory" and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 1)) as pool:
            found = list(pool.map(_comparison, tasks))
    else:
        found = [_comparison(task) for task in tasks]
    return {(kind, a, b): value for (kind, a, b, *_rest), value in zip(tasks, found)}


def _comparison(task):
    kind, a, b, bits, strata, reps = task
    return mix_core.comparison(bits, a, b, mix_core.MAIN_SEEDS, strata, reps)


def stage_read(ctx, env):
    ctx.cache["eval_golden"] = eval_golden(ctx, env)
    manifest = read_json(ctx.path("main", "eval_manifest.json"))
    jobs = []
    for job_id, value in manifest["jobs"].items():
        if sha256_file(value["out"]) != value["sha256"]:
            raise StageFailed("PREDICTIONS_CHANGED", f"{job_id}: predictions changed since M_MAIN")
        jobs.append({"id": job_id, "model": value["model"], "set": value["set"], "plan": {"out": value["out"]}})
    preds = collect_preds(jobs)
    models = sorted({job["model"] for job in jobs})
    natural, pairs = {}, {}
    for model in models:
        for name in ("th", "tw", "tt", "nqr", "devn"):
            natural[(model, name)] = natural_readings(ctx, name, preds[(model, name)])
        for name in ("pfall", "pdiag"):
            pairs[(model, name)] = pair_readings(ctx, name, preds[(model, name)])
    bits = {(arm, seed): {name: natural[(f"{arm}-{seed}", name)]["bits"] for name in mix_core.MAIN_SETS}
            for arm in mix_core.ARMS for seed in mix_core.MAIN_SEEDS}
    pair_bits = {(arm, seed): pairs[(f"{arm}-{seed}", "pfall")]["pair_bits"]
                 for arm in mix_core.ARMS for seed in mix_core.MAIN_SEEDS}
    table = mix_core.em_table(bits, mix_core.ARMS, mix_core.MAIN_SEEDS, mix_core.MAIN_SETS)
    bc = mix_core.bc_table(pair_bits, mix_core.ARMS, mix_core.MAIN_SEEDS)
    comps = run_comparisons(env, mix_core.comparisons_needed(), bits, pair_bits, ctx.sizes.reps)
    main_gate = mix_core.main_gates(table, comps, 1)
    minor_gate = mix_core.main_gates(table, comps, Fraction(1, 2))
    narrow = mix_core.narrow_gates(table, bc, comps)
    attribution = mix_core.attribution(table, bc, comps)
    verdict, row = mix_core.decide({"main": main_gate["pass"], "minor": minor_gate["pass"], "narrow": narrow["pass"]})
    write_read_files(ctx, natural, pairs, table, bc, comps, main_gate, minor_gate, narrow, attribution, preds)
    pilot = read_json(ctx.path("pilot", "pilot.json"))
    found = capacity(ctx)
    full = {"report_only": True, "f1": found.get("pass"), "rehearsal_lines_met": found.get("f2_f3_lines_met"),
            "pilot": pilot["full_load"], "main": read_json(ctx.path("main", "full_load.json"))}
    full["main_lines_met"] = all(value.get("lines_met", False) for value in full["main"].values())
    write_json(ctx.path("verdict.json"), {
        "protocol": PROTOCOL, "run": ctx.run, "verdict": verdict, "decision_row": row,
        "stop_lines": pilot["stop_lines"], "main_gate": mix_core.plain(main_gate),
        "minor_gate": mix_core.plain(minor_gate), "narrow": mix_core.plain(narrow),
        "attribution": {name: value.get("pass") for name, value in attribution.items() if "pass" in value},
        "full_load": mix_core.plain(full), "claims_limited_by_attribution": True})
    return ["main.json", "attribution.json", "main_bits.json", "train_summary.json", "examples.jsonl",
            "verdict.json"], verdict


def write_read_files(ctx, natural, pairs, table, bc, comps, main_gate, minor_gate, narrow, attribution, preds):
    models = sorted({model for model, _name in natural})
    out = {"protocol": PROTOCOL, "models": {}}
    for model in models:
        out["models"][model] = {name: {key: value for key, value in natural[(model, name)].items() if key != "bits"}
                                for name in ("th", "tw", "tt", "nqr", "devn")}
        for name in ("pfall", "pdiag"):
            out["models"][model][name] = {key: value for key, value in pairs[(model, name)].items()
                                          if key != "pair_bits"}
    out["em"] = {"cell": {f"{arm}/{seed}/{name}": value for (arm, seed, name), value in table["cell"].items()},
                 "arm_set": {f"{arm}/{name}": value for (arm, name), value in table["arm_set"].items()},
                 "arm": table["arm"], "seed": {f"{arm}/{seed}": value for (arm, seed), value in table["seed"].items()}}
    out["bc_pfall"] = bc
    out["comparisons"] = {f"{kind}:{a}-{b}": value for (kind, a, b), value in comps.items()}
    out["main_gate"], out["minor_gate"], out["narrow"] = main_gate, minor_gate, narrow
    out["reused_evaluation"] = {"nqr": "the NQ test questions were used by earlier protocols (report only)"}
    write_json(ctx.path("main.json"), mix_core.plain(out))
    write_json(ctx.path("attribution.json"), mix_core.plain({"protocol": PROTOCOL, **attribution}))
    bits_out = {"protocol": PROTOCOL, "order": "the fixed order of each set (inputs/sets, pairs.jsonl)", "models": {}}
    for model in models:
        entry = {name: mix_core.bits_hex(natural[(model, name)]["bits"]) for name in ("th", "tw", "tt", "nqr", "devn")}
        for name in ("pfall", "pdiag"):
            keys = set_prompts(ctx, name)
            entry[name] = mix_core.bits_hex([mix_text.em(preds[(model, name)][key], golden_of(ctx, item_of(key, ctx)))
                                             for key in keys])
        bits_out["models"][model] = entry
    write_json(ctx.path("main_bits.json"), bits_out)
    write_json(ctx.path("train_summary.json"), train_summary(ctx))
    write_lines(ctx.path("examples.jsonl"), examples(ctx, preds, models))


def item_of(key, ctx):
    kind, rest = key.split("|", 1)
    if kind in ("nat", "raft"):
        return rest
    pair_id, index = rest.rsplit("|", 1)
    pair = ctx.cache.setdefault("pair_by_id", {pair["pair_id"]: pair for pair in load_lines(ctx.path("prep",
                                                                                                   "pairs.jsonl"))})
    return pair[pair_id]["q1"] if index == "1" else pair[pair_id]["q2"]


def train_summary(ctx):
    out = {"protocol": PROTOCOL, "jobs": {}}
    for stage in ("pilot", "main"):
        for path in sorted(ctx.path(stage, "jobs").glob("*/result.json")):
            result = read_json(path)
            losses = result.get("losses") or []
            every = max(1, len(losses) // 50)
            tokens = sum(count for _t, count in read_tokens(path.parent / "tokens.jsonl"))
            active = [value for value in result.get("active") or [] if value is not None]
            out["jobs"][path.parent.name] = {
                "updates": result.get("updates"), "planned": result.get("planned"),
                "loss_samples": [[index + 1, losses[index]] for index in range(0, len(losses), every)],
                "pair_term_active_share_mean": sum(active) / len(active) if active else None,
                "tokens": tokens, "seconds": result.get("seconds"), "fallbacks": result.get("fallbacks")}
    jobs = out["jobs"]
    ratios = {}
    for seed in mix_core.MAIN_SEEDS:
        natx, iso = jobs.get(f"main-NATX-{seed}"), jobs.get(f"main-ISO-{seed}")
        if natx and iso and iso["tokens"] and iso["seconds"]:
            ratios[str(seed)] = {"tokens": natx["tokens"] / iso["tokens"], "seconds": natx["seconds"] / iso["seconds"]}
    out["natx_over_iso"] = ratios
    return out


def examples(ctx, preds, models):
    out = []
    count = ctx.sizes.examples
    for name in ("th", "tw", "tt", "devn", "pfall"):
        keys = set_prompts(ctx, name)
        chosen_keys = sorted(keys, key=lambda key: mix_core.mix_key("example", key))[:count * (3 if name == "pfall"
                                                                                               else 1)]
        index = store_index(ctx)
        for key in chosen_keys:
            row = {"set": name, "prompt_key": key, "docs": index[key].get("docs"),
                   "prompt_sha256": index[key].get("sha256"), "golden": golden_of(ctx, item_of(key, ctx)),
                   "predictions": {model: preds[(model, name)][key] for model in models}}
            out.append(row)
    return out


# ----------------------------------------------------------------------------- reuse of an earlier run (2.11, 2.13, 2.18)

def marker_ok(directory, stage):
    """A stage of another run is done: its marker says DONE and every output still has its recorded hash."""
    path = Path(directory) / "stages" / f"{stage}.json"
    if not path.is_file():
        return False
    data = read_json(path)
    if data.get("status") != "DONE":
        return False
    return all((Path(directory) / name).is_file() and sha256_file(Path(directory) / name) == digest
               for name, digest in data.get("outputs", {}).items())


def link_tree(source, target):
    """Hard links (copies across file systems) of every file under source."""
    for path in sorted(Path(source).rglob("*")):
        if path.is_file():
            destination = Path(target) / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                destination.unlink()
            try:
                os.link(path, destination)
            except OSError:
                shutil.copy2(path, destination)


def source_dir(ctx):
    return ctx.directory.parent / ctx.args["reuse_run"]


def same_inputs(ctx):
    mine = read_json(ctx.path("inputs", "inputs_data.json"))
    theirs = read_json(source_dir(ctx) / "inputs" / "inputs_data.json")
    keys = ("files", "checkpoint", "old_sets")
    return all(json.dumps(mine.get(key), sort_keys=True) == json.dumps(theirs.get(key), sort_keys=True)
               for key in keys) and \
        read_json(ctx.path("inputs", "sets.json"))["sets"] == read_json(source_dir(ctx) / "inputs" / "sets.json")["sets"]


def reuse_prep_check(ctx):
    source = source_dir(ctx)
    parts = validity_parts(source)
    if not same_inputs(ctx):
        return "the inputs or the sets differ from the earlier run's"
    if not all(parts.get(name, {}).get("pass") for name in ("V1a", "V1b", "V3", "V4")):
        return "the earlier run's prep did not pass V1, V3 and V4"
    return None


def reuse_score_check(ctx):
    source = source_dir(ctx)
    if sha256_file(source / "prep" / "store" / "index.jsonl") != sha256_file(ctx.path("prep", "store", "index.jsonl")):
        return "the prompt store differs from the earlier run's"
    if not validity_parts(source).get("V5", {}).get("pass"):
        return "the earlier run's score stage did not pass V5"
    return None


def reuse_pilot_check(ctx):
    source = source_dir(ctx)
    problem = reuse_score_check(ctx)
    if problem:
        return problem
    parts = validity_parts(source)
    if not all(parts.get(name, {}).get("pass") for name in ("V6-pilot", "V2-pilot")):
        return "the earlier run's pilot did not pass V6 and V2"
    pilot = source / "pilot" / "pilot.json"
    if not pilot.is_file() or read_json(pilot)["decision"] != "PILOT_CONTINUE":
        return "the earlier run's pilot has no PILOT_CONTINUE reading"
    return None


def reuse_stage(ctx, stage, folder, check):
    """Take a finished, valid stage of the earlier run (2.11 and 2.18: valid stage products are kept). The validity
    parts it passed are taken with it."""
    source = source_dir(ctx)
    if not marker_ok(source, stage):
        raise StageFailed("REUSE_NOT_DONE", f"{ctx.args['reuse_run']}: {stage} is not done or its files changed")
    problem = check(ctx)
    if problem:
        raise StageFailed("REUSE_MISMATCH", f"{ctx.args['reuse_run']}: {problem}")
    marker = read_json(source / "stages" / f"{stage}.json")
    link_tree(source / folder, ctx.path(folder))
    outputs = []
    for name in marker["outputs"]:
        if name.startswith("validity/"):
            target = ctx.path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        outputs.append(name)
    write_json(ctx.path(folder, "REUSED.json"), {"from": ctx.args["reuse_run"], "stage": stage, "utc": utc_now(),
                                                 "outputs": marker["outputs"]})
    return outputs + [f"{folder}/REUSED.json"]


def reuse_jobs(ctx, jobs):
    """2.18: main training jobs of the earlier run that are complete and passed V6, with the same plan except the
    paths and the pass cap, are linked instead of run again."""
    source = source_dir(ctx)
    if not validity_parts(source).get("V6-main", {}).get("pass"):
        return []
    taken = []
    for job in jobs:
        theirs = source / "main" / "jobs" / job["id"]
        plan_path = source / "plans" / "main-train" / f"{job['id']}.json"
        if not (theirs / "done.json").is_file() or not plan_path.is_file():
            continue
        if job_identity(read_json(plan_path)) != job_identity(job["plan"]):
            continue
        if sha256_file(Path(read_json(plan_path)["data"])) != sha256_file(job["plan"]["data"]):
            continue
        link_tree(theirs, job["plan"]["out"])
        taken.append(job["id"])
    write_json(ctx.path("main", "REUSED_JOBS.json"), {"from": ctx.args["reuse_run"], "jobs": taken})
    return taken


def job_identity(plan):
    keep = ("kind", "arm", "seed", "stage", "sizes", "lora_seed", "check_rows")
    return json.dumps({key: plan.get(key) for key in keep}, sort_keys=True)


# ----------------------------------------------------------------------------- runs

STAGE_FUNCTIONS = {"M_INPUTS": stage_inputs, "M_PREP": stage_prep, "M_CAP": stage_cap, "M_SCORE": stage_score,
                   "M_PILOT": stage_pilot, "M_MAIN": stage_main, "M_READ": stage_read}
AFTER = {"M_INPUTS": after_inputs, "M_PREP": after_prep, "M_CAP": after_cap, "M_SCORE": after_score,
         "M_PILOT": after_pilot, "M_MAIN": after_main}


def run_state(root, run_id):
    directory = Path(root) / (run_id or "")
    if not run_id or not (directory / "verdict.json").is_file():
        return None, directory
    with suppress(OSError, ValueError):
        return read_json(directory / "verdict.json").get("verdict"), directory
    return None, directory


def precheck(run_id, args, root):
    """Start conditions (2.1, 2.18); Refused leaves nothing written."""
    for name in mix_core.RUN_NAMES:
        verdict, _ = run_state(root, name)
        if verdict in mix_core.FINAL:
            raise Refused(f"CONCLUDED: {name} wrote {verdict}; {PROTOCOL} is not run again under any name (2.18)")
    number = mix_core.RUN_NAMES.index(run_id)
    if number:
        previous = mix_core.RUN_NAMES[number - 1]
        verdict, _ = run_state(root, previous)
        if verdict not in mix_core.TECHNICAL:
            raise Refused(f"SEQUENCE: {run_id} follows {previous} only after a technical stop "
                          f"({', '.join(mix_core.TECHNICAL)}); {previous} reads {verdict}")
    reuse_run = args.get("reuse_run")
    if args.get("reuse"):
        if not reuse_run or not (Path(root) / reuse_run / "inputs.json").is_file():
            raise Refused(f"REUSE: --reuse needs --reuse-run naming an earlier run of this root ({reuse_run!r})")
        verdict, _ = run_state(root, reuse_run)
        if verdict not in mix_core.TECHNICAL:
            raise Refused(f"REUSE: {reuse_run} reads {verdict}; only a run that stopped for a technical reason is "
                          "taken from")
        unknown = [name for name in args["reuse"] if name not in REUSE]
        if unknown:
            raise Refused(f"REUSE: unknown parts {unknown} (choose from {', '.join(REUSE)})")


def exit_for(verdict):
    if verdict in mix_core.FINAL:
        return EXIT_OK
    if verdict == "INVALID":
        return EXIT_INVALID
    if verdict == "INFEASIBLE":
        return EXIT_INPUTS
    if verdict == "FULL_LOAD_FAIL":
        return EXIT_FULL_LOAD
    return EXIT_STOPPED


def execute(run_id, args, env=None, sizes=None, resume=False, root=None, until="M_READ"):
    """One run up to stage `until`; returns (final line, exit code). Nothing is written when the run is refused."""
    env = env or RealEnv()
    sizes = sizes or mix_core.Sizes()
    root = Path(root) if root else run_root()
    if not RUN_ID.fullmatch(run_id or ""):
        raise Refused(f"run name {run_id!r} is not one of {', '.join(mix_core.RUN_NAMES)}")
    directory = root / run_id
    fingerprint, code_files = code_fingerprint(files=CODE_FILES)
    if resume:
        if not (directory / "inputs.json").is_file():
            raise Refused(f"nothing to resume: {directory}/inputs.json is missing")
        recorded = read_json(directory / "inputs.json")
        if recorded.get("fingerprint") != fingerprint:
            raise Refused("CODE_CHANGED: the code fingerprint differs from the run's; start the next run name")
        verdict, _ = run_state(root, run_id)
        if verdict is not None:
            raise Refused(f"CONCLUDED: {run_id} already wrote {verdict}")
    else:
        if directory.exists():
            raise Refused(f"the run directory already exists: {directory} (use resume)")
        precheck(run_id, args, root)
    refusals, _busy = env.gpu_check()  # a busy card is no refusal: the GPU phases wait for it (2.2)
    if refusals:
        raise Refused("GPUS: " + "; ".join(refusals))
    if env.name == "factory" and disk_free(root) < MIN_FREE_BYTES:
        raise Refused(f"DISK_LOW: less than {MIN_FREE_BYTES >> 30} GiB free under {root}")
    directory.mkdir(parents=True, exist_ok=True)
    head = repo_head()
    started = time.time()
    ctx = Context(run_id, directory, args, sizes, fingerprint, head, code_files)
    if not resume:
        write_json(directory / "inputs.json", {"protocol": PROTOCOL, "revision": REVISION, "run": run_id, "head": head,
                                               "fingerprint": fingerprint, "code_files": code_files,
                                               "created_utc": utc_now(), "environment": env.name, "args": args,
                                               "sizes": asdict(sizes)})
    from work3.mv_core import Stages

    ctx.stages = Stages(directory, fingerprint, head)
    verdict, reason, code, failure, current = None, None, None, None, None
    previous = signal.signal(signal.SIGTERM, jia_diag._terminate)
    try:
        for stage in STAGES[:STAGES.index(until) + 1]:
            current = stage
            say_progress(ctx, stage, "running")
            say(f"{run_id} {stage} start")
            result = {}

            def call(stage=stage):
                outputs, note = STAGE_FUNCTIONS[stage](ctx, env)
                result["note"] = note
                return outputs, note

            ran = ctx.stages.run(stage, call)
            say(f"{run_id} {stage} {'done' if ran else 'already done'}")
            if stage in AFTER:
                AFTER[stage](ctx)
            if stage == "M_READ":
                verdict = read_json(directory / "verdict.json")["verdict"]
        if verdict is None:
            reason, code = f"stopped after {until} as asked", EXIT_OK
            say_progress(ctx, until, "paused")
        else:
            reason, code = "all stages done", EXIT_OK
            say_progress(ctx, None, "done", verdict=verdict)
    except Verdict as error:
        verdict, reason, code = error.verdict, f"{error.code}: {error}", error.exit_code
        write_json(directory / "verdict.json", {"protocol": PROTOCOL, "run": run_id, "verdict": verdict,
                                                "reason": reason, "stage": current, **stop_record(ctx, verdict)})
        say_progress(ctx, current, "done", verdict=verdict)
    except Wait as error:
        verdict, reason, code = "WAITING", str(error), EXIT_WAIT
        write_json(directory / "wait.json", {"protocol": PROTOCOL, "run": run_id, "reason": reason,
                                             "utc": utc_now(), "resume": f"resume --id {run_id} --accept-long-main"})
        say_progress(ctx, current, "waiting")
    except InputsFailed as error:
        verdict, reason, code = "INFEASIBLE", f"{error.code}: {error}", EXIT_INPUTS
        failure = (current, error.code, error)
        write_json(directory / "verdict.json", {"protocol": PROTOCOL, "run": run_id, "verdict": verdict,
                                                "reason": reason, "stage": current})
    except (StageFailed, Exception, KeyboardInterrupt) as error:
        verdict, code = "INCOMPLETE", EXIT_STOPPED
        reason = f"{getattr(error, 'code', type(error).__name__)}: {error}"[:2000]
        failure = (current, getattr(error, "code", type(error).__name__.upper()), error)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if failure is not None:
        stage, failure_code, error = failure
        write_failure(directory, stage or "START", failure_code, error)
        write_json(directory / "incomplete.json", {"verdict": verdict, "stage": stage, "reason": reason,
                                                   "exit_code": code})
        say_progress(ctx, stage, "failed", verdict=verdict)
    say(f"{run_id} finished: {verdict} (exit {code})")
    return finish(ctx, verdict, reason, code, started), code


def stop_record(ctx, verdict):
    """What verdict.json holds besides the verdict for a stop before M_READ (2.16: the stop lines when read)."""
    out = {}
    if verdict == "MIX_UNTESTABLE":
        with suppress(OSError, ValueError):
            out["premises"] = read_json(ctx.path("inputs", "sets.json"))["premises"]
        with suppress(OSError, ValueError):
            out["P2"] = {dataset: value["P2"] for dataset, value in
                         read_json(ctx.path("prep", "pairs_summary.json"))["sets"].items()}
            out["elimination"] = read_json(ctx.path("prep", "pairs_summary.json"))["sets"]
    if verdict == "MIX_PILOT_STOP":
        out["stop_lines"] = read_json(ctx.path("pilot", "pilot.json"))["stop_lines"]
    if verdict == "FULL_LOAD_FAIL":  # v2: only F1 without any configuration that runs (2.13)
        found = read_json(ctx.path("cap", "capacity.json")) if ctx.path("cap", "capacity.json").is_file() else {}
        out["full_load"] = {"f1": found.get("f1"), "report_only": "F2 and F3 do not decide this verdict"}
    return out


def merged_inputs(ctx):
    data = read_json(ctx.path("inputs.json"))
    with suppress(OSError, ValueError):
        data["inputs"] = read_json(ctx.path("inputs", "inputs_data.json"))
    return data


def merged_sets(ctx):
    data = read_json(ctx.path("inputs", "sets.json"))
    with suppress(OSError, ValueError):
        data["P2"] = {dataset: value["P2"] for dataset, value in
                      read_json(ctx.path("prep", "pairs_summary.json"))["sets"].items()}
    return data


def write_usage(ctx):
    """gpu_usage.json (every GPU phase, nvidia-smi summary) and throughput.json (the F2 and F3 readings of every
    segment, the power and its share of the limit, the job slots, the under-slot shares)."""
    usage = {}
    for path in sorted(ctx.path("logs").glob("gpu-*.csv")):
        with suppress(Exception):
            usage[path.stem[len("gpu-"):]] = reach_diag.gpu_summary(path.read_text(encoding="ascii",
                                                                                   errors="replace").splitlines())
    readings = {}
    for name, path in (("prep", ctx.path("prep", "prep_gpu.json")), ("score", ctx.path("score", "score_gpu.json")),
                       ("pilot", ctx.path("pilot", "full_load.json")), ("main", ctx.path("main", "full_load.json"))):
        if path.is_file():
            with suppress(OSError, ValueError):
                readings[name] = read_json(path)
    if ctx.path("cap", "capacity.json").is_file():
        with suppress(OSError, ValueError):
            found = read_json(ctx.path("cap", "capacity.json"))
            readings["cap"] = {"rehearsal": found.get("rehearsal"), "f1": found.get("f1")}
    if readings:
        write_json(ctx.path("throughput.json"), {"protocol": PROTOCOL, "report_only": True,
                                                 "segments": mix_core.plain(readings)})
    if usage or readings:  # v2 (2.13): utilisation, memory, power and throughput with their F2, F3 lines, reported only
        write_json(ctx.path("gpu_usage.json"), {"protocol": PROTOCOL, "interval_ms": 1000,
                                                "query": reach_diag.GPU_QUERY, "report_only": True,
                                                "note": "no resource reading stops a run or decides a verdict",
                                                "phases": usage, "full_load": mix_core.plain(readings)})


def bundle_sections(ctx, verdict):
    """2.4: the returned files; after INVALID no reading of a threshold is returned (2.11)."""
    names = [("sets.json", None), ("pairs_summary.json", ctx.path("prep", "pairs_summary.json")),
             ("capacity.json", ctx.path("cap", "capacity.json")), ("gpu_usage.json", ctx.path("gpu_usage.json")),
             ("throughput.json", ctx.path("throughput.json")),
             ("targets_summary.json", ctx.path("score", "targets_summary.json")),
             ("validity.json", ctx.path("validity.json"))]
    if verdict != "INVALID":
        names += [("pilot.json", ctx.path("pilot", "pilot.json")), ("main.json", ctx.path("main.json")),
                  ("attribution.json", ctx.path("attribution.json")), ("main_bits.json", ctx.path("main_bits.json")),
                  ("train_summary.json", ctx.path("train_summary.json")),
                  ("examples.jsonl", ctx.path("examples.jsonl"))]
    return names + [("verdict.json", ctx.path("verdict.json")), ("timings.json", ctx.path("timings.json")),
                    ("incomplete.json", ctx.path("incomplete.json")), ("wait.json", ctx.path("wait.json")),
                    ("gpu_wait.json", ctx.path("gpu_wait.json")), ("stall.json", ctx.path("stall.json"))]


def finish(ctx, verdict, reason, code, started):
    """Write validity.json, the usage files and the return bundle; this path must not raise."""
    directory = ctx.directory
    try:
        parts = validity_parts(directory)
        if parts:
            write_json(directory / "validity.json", {"protocol": PROTOCOL, "checks": parts,
                                                     "pass": all(part.get("pass") for part in parts.values())})
        waits = load_lines(ctx.path("logs", "gpu_wait.jsonl")) if ctx.path("logs", "gpu_wait.jsonl").is_file() else []
        write_json(directory / "timings.json", {"stages": ctx.stages.timings if ctx.stages else {},
                                                "seconds": round(time.time() - started, 1),
                                                "gpu_wait": {"seconds": round(sum(row["seconds"] for row in waits), 1),
                                                             "phases": waits}})
        write_usage(ctx)
        sections = [("inputs.json", ascii_json(merged_inputs(ctx)))]
        for name, path in bundle_sections(ctx, verdict):
            if name == "sets.json":
                if ctx.path("inputs", "sets.json").is_file():
                    sections.append((name, ascii_json(merged_sets(ctx))))
                continue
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
        header = {"run": ctx.run, "protocol": PROTOCOL, "trial": "mixread", "repo_revision": ctx.head or "unknown",
                  "created_utc": utc_now(), "verdict": verdict}
        parts_written, total, ok = write_bundle(directory, header, sections)
        audit = audit_bundle(ctx)
    except Exception as error:
        parts_written, total, ok, audit = [], None, False, None
        reason = f"{reason}; bundle failed: {type(error).__name__}: {error}"
    return {"run": ctx.run, "verdict": verdict, "exit_code": code, "reason": reason,
            "code_fingerprint": ctx.fingerprint, "head": ctx.head, "parts": parts_written,
            "bundle_total_sha256": total, "bundle_ascii_within_limit": ok, "audit_bundle": audit}


def audit_bundle(ctx):
    """audit_pairs.jsonl as its own bundle (audit_bundle*.txt), returned on request (2.4)."""
    from work3.rspo_bundle import build, split

    path = ctx.path("prep", "audit_pairs.jsonl")
    if not path.is_file():
        return None
    for old in ctx.directory.glob("audit_bundle*.txt"):
        old.unlink()
    data = build({"run": ctx.run, "protocol": PROTOCOL, "trial": "mixread-audit", "created_utc": utc_now()},
                 [("audit_pairs.jsonl", ascii_lines(load_lines(path)))])
    parts = split(data)
    names = ["audit_bundle.txt"] if len(parts) == 1 else [f"audit_bundle.part{index}of{len(parts)}.txt"
                                                          for index in range(1, len(parts) + 1)]
    for name, part in zip(names, parts):
        write_bytes(ctx.path(name), part)
    return {"parts": len(parts), "sha256": sha256_bytes(data)}


# ----------------------------------------------------------------------------- preflight (CPU only)

def preflight(namespace, env=None, sizes=None, root=None):
    """CPU only, no run directory: the checkpoint, the tokenizer's special symbols, the retrieval inputs, the six data
    files, the old sets, the new sets and P1, P3, the software, the disk; the GPUs are reported only."""
    env = env or RealEnv()
    sizes = sizes or mix_core.Sizes()
    started = time.time()
    fingerprint, _ = code_fingerprint(files=CODE_FILES)
    args = build_args(namespace)
    result = {"protocol": PROTOCOL, "revision": REVISION, "head": repo_head(), "code_fingerprint": fingerprint,
              "created_utc": utc_now()}

    def part(name, function):
        try:
            result[name] = {"ok": True, **function()}
        except Exception as error:
            result[name] = {"ok": False, "error": f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]}

    def inputs():
        backend = env.backend(args)
        facts = env.tokenizer_facts(backend["model"])
        if not facts.get("ok"):
            raise InputsFailed("SPECIAL_TOKENS", f"a ChatML symbol is not one token: {facts}")
        return {"backend": backend, "tokenizer": facts, "checkpoint": env.checkpoint(backend["model"])}

    def sets():
        ctx = Context("preflight", Path("."), args, sizes, fingerprint, None, {})
        rows, files, qkeys = read_data(ctx, env)
        old, record = env.old_sets(rows, qkeys, sizes.check_hashes)
        found, counts, premises, keys = mix_core.build_sets(rows, qkeys, old, sizes)
        return {"files": files, "old_sets": record, "counts": counts, "premises": premises,
                "sets": {label: {"questions": len(entries), "sha256": mix_core.set_sha256(label, entries)}
                         for label, entries in found.items()},
                "intersections": mix_core.intersections(found, old, keys)}

    part("inputs", inputs)
    part("sets", sets)
    part("software", env.software)
    refusals, busy = env.gpu_check()
    result["gpus"] = {"idle": not refusals and not busy, "refusals": refusals, "busy": busy,
                      "note": "reported only; a run refuses fewer than four GPUs and waits for busy ones (2.2)"}
    root = Path(root) if root else run_root()
    free = disk_free(root)
    result["disk"] = {"root": str(root), "free_gib": round(free / 2**30, 1), "ok": free >= MIN_FREE_BYTES,
                      "needed_gib": MIN_FREE_BYTES >> 30}
    result["runs"] = {name: run_state(root, name)[0] for name in mix_core.RUN_NAMES if (root / name).exists()}
    result["seconds"] = round(time.time() - started, 1)
    result["ok"] = all(result[name]["ok"] for name in ("inputs", "sets", "software")) and result["disk"]["ok"]
    write_json(Path(namespace.out), result)
    return result, EXIT_OK if result["ok"] else EXIT_INPUTS


# ----------------------------------------------------------------------------- command line

PATH_KEYS = ("model", "e5", "data_root", "corpus", "index_root")


def build_args(namespace):
    args = {}
    for key in PATH_KEYS:
        value = getattr(namespace, key, None)
        args[key] = str(Path(value).resolve()) if value else None
    args["accept_long_main"] = bool(getattr(namespace, "accept_long_main", False))
    args["reuse_run"] = getattr(namespace, "reuse_run", None)
    reuse = getattr(namespace, "reuse", None)
    args["reuse"] = [part.strip() for part in reuse.split(",") if part.strip()] if reuse else []
    return args


def add_paths(parser):
    from work3.rspo_diag import DEFAULT_INDEX_ROOT
    from work3.rspo_inventory import drzero_dir

    paths = parser.add_argument_group("paths")
    paths.add_argument("--model", type=Path, help="Qwen2.5-3B-Instruct checkpoint")
    paths.add_argument("--e5", type=Path, help="e5-base-v2 (as reach_diag_v1)")
    paths.add_argument("--data-root", type=Path, help="FlashRAG data directory")
    paths.add_argument("--corpus", type=Path, default=Path(drzero_dir()) / "corpus" / "wiki-18.jsonl")
    paths.add_argument("--index-root", type=Path, default=Path(DEFAULT_INDEX_ROOT))


def add_run(parser):
    add_paths(parser)
    parser.add_argument("--id", required=True, help="mixread-run1, mixread-run2 or mixread-run3")
    parser.add_argument("--accept-long-main", action="store_true",
                        help="go on although the main trial is estimated above 96 hours (only after the answer)")
    parser.add_argument("--reuse-run", default=None, help="an earlier run that stopped for a technical reason")
    parser.add_argument("--reuse", default=None, help=f"comma list of {', '.join(REUSE)}: the parts taken from it")


def run_one(run_id, args, resume=False, until="M_READ", **options):
    try:
        return execute(run_id, args, resume=resume, until=until, **options)
    except Refused as error:
        return {"run": run_id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED, "reason": str(error)}, EXIT_REFUSED


def resume_args(recorded, namespace, directory):
    """Only --accept-long-main can change on resume; it is appended to resume_overrides.jsonl."""
    args = json.loads(json.dumps(recorded["args"]))
    if getattr(namespace, "accept_long_main", False) and not args.get("accept_long_main"):
        args["accept_long_main"] = True
        with open(Path(directory) / "resume_overrides.jsonl", "a", encoding="ascii") as stream:
            stream.write(json.dumps({"utc": utc_now(), "overrides": {"accept_long_main": True}}) + "\n")
    return args


def command_run(namespace, until, root=None, **options):
    """chain and the stage subcommands: a new run, or the run that exists resumed (its recorded arguments)."""
    root = Path(root or run_root())
    directory = root / namespace.id
    verdict, _ = run_state(root, namespace.id)
    if verdict is not None:
        return {"run": namespace.id, "verdict": verdict, "exit_code": exit_for(verdict),
                "reason": "already written; read again"}, exit_for(verdict)
    if (directory / "inputs.json").is_file():
        args = resume_args(read_json(directory / "inputs.json"), namespace, directory)
        return run_one(namespace.id, args, resume=True, until=until, root=root, **options)
    return run_one(namespace.id, build_args(namespace), until=until, root=root, **options)


def command_resume(namespace, root=None, **options):
    root = Path(root or run_root())
    directory = root / namespace.id
    try:
        recorded = read_json(directory / "inputs.json")
    except (OSError, ValueError):
        return {"run": namespace.id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                "reason": f"no inputs.json under {directory}"}, EXIT_REFUSED
    return run_one(namespace.id, resume_args(recorded, namespace, directory), resume=True, root=root, **options)


def command_status(namespace, root=None):
    directory = Path(root or run_root()) / namespace.id
    result = {"run": namespace.id, "exists": directory.is_dir()}
    if directory.is_dir():
        jobs = {}
        for stage in ("pilot", "main"):
            for path in sorted(directory.glob(f"{stage}/jobs/*/progress.json")):
                with suppress(OSError, ValueError):
                    jobs[path.parent.name] = read_json(path)
        result.update(stages_done=sorted(path.stem for path in (directory / "stages").glob("*.json")),
                      failed=sorted(path.name for path in directory.glob("FAILED_*.txt")),
                      progress=read_json(directory / "progress.json") if (directory / "progress.json").is_file()
                      else None, verdict=run_state(directory.parent, namespace.id)[0],
                      waiting=(directory / "wait.json").is_file(), training=jobs,
                      gpu_wait=read_json(directory / "gpu_wait.json") if (directory / "gpu_wait.json").is_file()
                      else None,
                      stall=read_json(directory / "stall.json") if (directory / "stall.json").is_file() else None)
    return result, EXIT_OK


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.mix_run")
    commands = parser.add_subparsers(dest="command", required=True)
    selftest = commands.add_parser("selftest")
    selftest.add_argument("--out", type=Path, required=True)
    pre = commands.add_parser("preflight")
    add_paths(pre)
    pre.add_argument("--out", type=Path, required=True)
    for name in ("prep", "cap", "score", "pilot", "main", "read", "chain"):
        add_run(commands.add_parser(name))
    resume = commands.add_parser("resume")
    resume.add_argument("--id", required=True)
    resume.add_argument("--accept-long-main", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("--id", required=True)
    unpack = commands.add_parser("unpack")
    unpack.add_argument("--bundle", nargs="+", required=True)
    unpack.add_argument("--out", required=True)
    namespace = parser.parse_args(argv)
    if namespace.command == "selftest":
        from work3 import mix_selftest

        line, code = mix_selftest.selftest(namespace.out)
    elif namespace.command == "preflight":
        line, code = preflight(namespace)
    elif namespace.command in STAGE_OF:
        line, code = command_run(namespace, STAGE_OF[namespace.command])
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
