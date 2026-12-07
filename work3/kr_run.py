"""Orchestrator of the knowledge-randomisation experiment (kr_h1_v2): fixed stage table, resumable stage markers,
retries, hang and out-of-memory handling, the soft deadline, STATUS.txt and the ASCII return bundle. Standard
library only; every GPU or training step runs as a subprocess of the stage code in `work3.kr_stages`.

    run       a new run: every stage in order        resume    continue an existing run, skipping finished stages
    s0        the CPU inventory only                 status    print STATUS.txt
    preflight S0, VOCAB and LENSCHECK on the real corpus (CPU only, the GPUs may be busy); `resume` the same run next
    selftest  every verdict branch on stand-in stages (CPU only)

Exit codes: 0 the whole flow ended, 1 a validity condition failed (INCOMPLETE or PENDING), 2 refused before the start,
3 a critical stage still failed after its retries (the run stopped and was bundled), 4 S0 failed (no GPU used);
>= 70 only for an abnormal end of the orchestrator itself. The last line printed is one JSON object.
Guide: docs/factory/kr_h1.md; frozen protocol: research/protocols/kr_h1_v2.md.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from work3 import kr_analysis
from work3.rspo_bundle import PART_MAX, build, part_names, split

PROTOCOL = "kr_h1_v2"
REPO = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r"kr-h1-[a-z0-9][a-z0-9-]{0,40}")
EXIT_OK, EXIT_INVALID, EXIT_REFUSED, EXIT_STOPPED, EXIT_S0 = 0, 1, 2, 3, 4
EXIT_ABNORMAL = 70
MAX_RETRIES = 2
MAX_MEMORY_FALLBACKS = 2
MAX_RESTARTS = 3
RETRYABLE_CODE, SELFCHECK_CODE = 3, 5
HANG_INFERENCE, HANG_TRAIN = 45 * 60, 60 * 60
DEFAULT_SOFT_DEADLINE = "2026-12-07T08:00+08:00"
OOM_PATTERN = re.compile(r"CUDA out of memory|OutOfMemoryError")
CPU_STAGES = ("S0", "VOCAB", "LENSCHECK")
STAGE_SKIPPED = ("SKIPPED_PROTOCOL", "SKIPPED_DEADLINE")
STAGE_FILE_LIMIT = 64 << 20
INFERENCE_MEMORY = (0.72, 0.65, 0.60)
INFERENCE_QUERY_BLOCK = (2048, 1024, 1024)
FAILURE_CODES = ("GPU_BUSY DISK_LOW MISSING ENV UNITTEST_FAIL LENS_BIJECTION_FAIL LENS_ROUNDTRIP_FAIL "
                 "IDENTITY_PARITY_FAIL TOOL_PARITY_FAIL TEMPLATE_PARITY_FAIL REWARD_PARITY_FAIL CONFIG_DIFF_FAIL "
                 "SMOKE_FAIL OOM_AFTER_FALLBACK HANG_TIMEOUT NAN_LOSS CKPT_MISSING CONVERT_FAIL SGLANG_START_FAIL "
                 "RETRIEVER_START_FAIL RA_TOOLCOUNT_UNAVAILABLE STAGE_ERROR").split()


class Spec:
    """One row of the stage table (section 5.3)."""

    def __init__(self, name, critical, optional=False, est=600, hang=None, g2=False, blocks=()):
        self.name, self.critical, self.optional, self.est, self.hang, self.g2 = name, critical, optional, est, hang, g2
        self.blocks = blocks  # names of the stages whose measured time prices an optional stage


STAGES = (Spec("S0", True, est=600), Spec("VOCAB", True, est=2400), Spec("LENSCHECK", True, est=600),
          Spec("G1_SMOKE", True, est=900, hang=HANG_INFERENCE), Spec("G1_MAIN", True, est=4 * 3600, hang=HANG_INFERENCE),
          Spec("J1A", True, est=300), Spec("G1_SCORE", False, est=5400, hang=HANG_INFERENCE),
          Spec("J1", True, est=300), Spec("PREP", True, est=2700, hang=HANG_INFERENCE, g2=True),
          Spec("G2_SMOKE", True, est=2700, hang=HANG_TRAIN, g2=True),
          Spec("TRAIN_GRPO_50", True, est=6 * 3600, hang=HANG_TRAIN, g2=True),
          Spec("TRAIN_KR_50", True, est=6 * 3600, hang=HANG_TRAIN, g2=True),
          Spec("EVAL_50", True, est=3 * 3600, hang=HANG_INFERENCE, g2=True),
          Spec("J2_INTERIM", False, est=300, g2=True),
          Spec("TRAIN_GRPO_100", True, est=6 * 3600, hang=HANG_TRAIN, g2=True),
          Spec("TRAIN_KR_100", True, est=6 * 3600, hang=HANG_TRAIN, g2=True),
          Spec("EVAL_100", True, est=3 * 3600, hang=HANG_INFERENCE, g2=True),
          Spec("J2", True, est=300, g2=True),
          Spec("TRAIN_RA", False, optional=True, est=13 * 3600, hang=HANG_TRAIN, g2=True,
               blocks=("TRAIN_GRPO_50", "TRAIN_GRPO_100", "EVAL_100")),
          Spec("G1_OPTIONAL", False, optional=True, est=3 * 3600, hang=HANG_INFERENCE, blocks=("G1_MAIN",)),
          Spec("BUNDLE", True, est=120))
NAMES = tuple(spec.name for spec in STAGES)
SPECS = {spec.name: spec for spec in STAGES}


class StageError(Exception):
    """A stage failed. `code` is a reason code; `retry` asks for a retry (runtime error), `selfcheck` forbids it."""

    def __init__(self, code, message, retry=False, selfcheck=False, exit_code=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.retry, self.selfcheck, self.exit_code = code, message, retry, selfcheck, exit_code


class Interrupted(Exception):
    """The orchestrator was told to stop (signal)."""


def utc(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def ascii_text(text):
    return text.encode("ascii", "backslashreplace").decode("ascii")


def ascii_json(data, indent=1):
    return (json.dumps(data, ensure_ascii=True, indent=indent, sort_keys=True, default=str) + "\n").encode("ascii")


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(temporary, path)


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def parse_deadline(text):
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("the soft deadline needs a UTC offset, e.g. 2026-12-07T08:00+08:00")
    return value.timestamp()


# ----------------------------------------------------------------------------- processes

class Executor:
    """Runs a stage subprocess in its own process group with its output going straight to a log file (no pipe).
    Kills the whole group when it ends, on a hang, and on an interrupt."""

    def __init__(self, clock=time.time, poll=5.0):
        self.clock, self.poll = clock, poll

    def run(self, name, argv, env, cwd, log, hang=None, watch=(), timeout=None):
        """Returns the exit code, or -9 for a hang (no growth of the log or the watched files within `hang`)."""
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as stream:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        started = last_change = self.clock()
        marks = None
        try:
            while True:
                try:
                    return process.wait(timeout=self.poll)
                except subprocess.TimeoutExpired:
                    pass
                now = self.clock()
                if hang is not None:
                    current = _marks(log, watch)
                    if current != marks:
                        marks, last_change = current, now
                    elif now - last_change > hang:
                        return -9
                if timeout is not None and now - started > timeout:
                    return -9
        finally:
            _kill_group(process)


def _marks(log, watch):
    found = []
    for path in [log, *watch]:
        try:
            info = os.stat(path)
            found.append((str(path), info.st_size, info.st_mtime_ns))
        except OSError:
            continue
    return tuple(found)


def _kill_group(process):
    """SIGTERM to the whole process group, two seconds of grace, then SIGKILL to what is left; the child is reaped."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


# ----------------------------------------------------------------------------- run context

class Ctx:
    """Everything a stage needs: paths, the recorded inputs, the clock and the executor."""

    def __init__(self, root, args, executor=None, clock=time.time, canned=None, selftest=False):
        self.root, self.args, self.executor = Path(root), args, executor or Executor(clock)
        self.clock, self.canned, self.selftest = clock, canned, selftest
        self.started = clock()
        self.inputs = load_json(self.root / "inputs.json", {})
        self.memory_level = {}
        self.note = {}

    def path(self, *parts):
        return self.root.joinpath(*parts)

    def save_inputs(self):
        write_atomic(self.path("inputs.json"), ascii_json(self.inputs))

    def log_path(self, name):
        return self.path("logs", f"{name}.log")

    def exec(self, stage, argv, env=None, cwd=None, hang="stage", watch=(), timeout=None, tag=None):
        """Runs one command of a stage; returns the exit code (-9 hang). The log is logs/<tag or stage>.log."""
        spec = SPECS.get(stage)
        limit = (spec.hang if spec else None) if hang == "stage" else hang
        environment = {**os.environ, **(env or {})}
        return self.executor.run(stage, [str(item) for item in argv], environment, str(cwd or REPO),
                                 self.log_path(tag or stage), limit, watch, timeout)

    def oom_in_log(self, tag):
        try:
            return bool(OOM_PATTERN.search(Path(self.log_path(tag)).read_text(encoding="utf-8", errors="replace")))
        except OSError:
            return False


# ----------------------------------------------------------------------------- stage markers

def marker_path(ctx, name):
    return ctx.path("stages", f"{name}.json")


def read_marker(ctx, name):
    return load_json(marker_path(ctx, name), {"name": name, "status": "PENDING", "attempts": 0, "exit_codes": []})


def write_marker(ctx, marker):
    write_atomic(marker_path(ctx, marker["name"]), ascii_json(marker))
    write_status(ctx)


def hash_outputs(ctx, relpaths):
    out = {}
    for rel in relpaths:
        path = ctx.path(rel)
        if path.is_file() and path.stat().st_size <= STAGE_FILE_LIMIT:
            out[rel] = sha256_file(path)
        elif path.is_file():
            out[rel] = f"size:{path.stat().st_size}"
    return out


def marker_done(ctx, name, outputs):
    """A finished stage is skipped on resume only when every recorded output still has its recorded digest."""
    marker = read_marker(ctx, name)
    if marker.get("status") != "DONE":
        return False
    recorded = marker.get("outputs", {})
    return all(ctx.path(rel).is_file() for rel in outputs) and all(
        hash_outputs(ctx, [rel]).get(rel) == digest for rel, digest in recorded.items())


# ----------------------------------------------------------------------------- failures

def tail_lines(path, count=200):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-count:]


def write_failure(ctx, name, code, message, attempts, exit_codes):
    """FAILED_<stage>.txt: reason code first, then one sentence, the attempts and the last 200 log lines (ASCII)."""
    body = [code, ascii_text(message)[:1000], f"attempts: {attempts}", f"exit codes: {exit_codes}",
            f"stage: {name}", "---- last 200 log lines ----"]
    body += [ascii_text(line)[:500] for line in tail_lines(ctx.log_path(name))]
    write_atomic(ctx.path(f"FAILED_{name}.txt"), "\n".join(body) + "\n")


# ----------------------------------------------------------------------------- STATUS

def stage_line(ctx, spec, progress):
    marker = read_marker(ctx, spec.name)
    start, end = marker.get("started"), marker.get("ended")
    seconds = marker.get("seconds")
    if seconds is None and start and marker.get("status") == "RUNNING":
        seconds = int(ctx.clock() - start)
    text = (f"{spec.name:<15} {marker['status']:<17} start={utc(start) if start else '-'} "
            f"end={utc(end) if end else '-'} dur={'-' if seconds is None else str(int(seconds)) + 's'} "
            f"tries={marker.get('attempts', 0)}")
    note = progress(ctx, spec.name) if marker["status"] in ("RUNNING", "DONE", "FAILED") else ""
    log = ctx.log_path(spec.name)
    last = utc(log.stat().st_mtime) if log.is_file() else "-"
    return text + (f" progress={note}" if note else "") + f" log={last}"


def headline(ctx, name):
    """The DECISION / G1 / G2 lines of STATUS.txt from the verdict files."""
    g1 = load_json(ctx.path("g1", "verdict.json"))
    g2 = load_json(ctx.path("g2", "verdict.json"))
    interim = load_json(ctx.path("g2", "interim.json"))
    decision = load_json(ctx.path("decision.json"))
    lens = load_json(ctx.path("g1", "lens.json"))
    return {
        "DECISION": (f"{decision.get('decision')} | next: {decision.get('next')}" if decision else "not reached"),
        "G1": (g1.get("summary", "?") if g1 else (f"lens={lens.get('lens')} (J1A only)" if lens else "not reached")),
        "G2": (g2.get("summary", "?") if g2 else (f"interim: {interim.get('summary', '?')}" if interim
                                                   else "not reached"))}


def write_status(ctx, progress=None):
    from work3 import kr_stages

    progress = progress or kr_stages.stage_progress
    inputs = ctx.inputs
    lines = [f"{inputs.get('run', ctx.root.name)} HEAD={inputs.get('head', '?')} fingerprint="
             f"{inputs.get('fingerprint', '?')[:16]} updated={utc(ctx.clock())}"]
    head = headline(ctx, ctx.root.name)
    lines += [f"DECISION: {head['DECISION']}", f"G1: {head['G1']}", f"G2: {head['G2']}", "STAGES"]
    states = {}
    for spec in STAGES:
        lines.append("  " + stage_line(ctx, spec, progress))
        states[spec.name] = read_marker(ctx, spec.name)["status"]
    failures = sorted(path.name for path in ctx.root.glob("FAILED_*.txt"))
    lines.append("FAILURES: " + (", ".join(failures) if failures else "none"))
    decision = load_json(ctx.path("decision.json"))
    lines.append("NEXT: " + (decision["next"] if decision else "wait for the run to finish; see the stage table"))
    text = ascii_text("\n".join(lines) + "\n")
    write_atomic(ctx.path("STATUS.txt"), text)
    write_atomic(ctx.path("progress.json"), ascii_json({"run": inputs.get("run"), "head": inputs.get("head"),
                                                        "updated": utc(ctx.clock()), "headline": head,
                                                        "stages": states, "failures": failures}))
    return text


# ----------------------------------------------------------------------------- the stage loop

def stage_estimate(ctx, spec):
    """Seconds an optional stage is expected to take: the measured time of its reference stages, else the prior."""
    measured = [read_marker(ctx, name).get("seconds") for name in spec.blocks]
    return int(sum(measured)) if spec.blocks and all(measured) else spec.est


def run_stage(ctx, spec, implementation):
    """Runs one stage with retries. Returns (status, error). `implementation(ctx, spec)` returns {"outputs": [...],
    "note": ...} and raises StageError. A retry resumes the same stage (the implementation skips finished work)."""
    marker = read_marker(ctx, spec.name)
    marker.update(status="RUNNING", started=ctx.clock(), ended=None, outputs={})
    attempts, codes, fallbacks = 0, [], 0
    while True:
        attempts += 1
        marker.update(attempts=attempts, exit_codes=codes)
        write_marker(ctx, marker)
        try:
            result = implementation(ctx, spec) or {}
            status, error = "DONE", None
            marker["outputs"] = hash_outputs(ctx, result.get("outputs", []))
            marker["note"] = result.get("note", "")
            break
        except Interrupted:
            raise
        except Exception as problem:  # noqa: BLE001 - any bug of a stage is a recorded failure, never a crash
            failure = problem if isinstance(problem, StageError) else StageError("STAGE_ERROR", repr(problem)[:500])
            codes.append(failure.exit_code)
            if failure.code == "OOM" and fallbacks < MAX_MEMORY_FALLBACKS:
                fallbacks += 1
                family = spec.name
                ctx.memory_level[family] = ctx.memory_level.get(family, 0) + 1
                ctx.inputs.setdefault("fallbacks", []).append({"stage": spec.name, "level": ctx.memory_level[family]})
                ctx.save_inputs()
                continue
            if failure.code == "OOM":
                failure = StageError("OOM_AFTER_FALLBACK", failure.message, exit_code=failure.exit_code)
            if failure.retry and not failure.selfcheck and attempts <= MAX_RETRIES:
                continue
            status, error = "FAILED", failure
            break
    marker.update(status=status, ended=ctx.clock(), seconds=int(ctx.clock() - marker["started"]),
                  attempts=attempts, exit_codes=codes)
    if error is not None:
        marker["note"] = f"{error.code}: {error.message}"[:500]
        write_failure(ctx, spec.name, error.code, error.message, attempts, codes)
    write_marker(ctx, marker)
    return status, error


def skip_stage(ctx, name, status, why):
    marker = read_marker(ctx, name)
    marker.update(status=status, note=why, started=None, ended=None, outputs={})
    write_marker(ctx, marker)


def past_deadline(ctx, spec):
    if not spec.optional:
        return False
    deadline = ctx.inputs.get("soft_deadline_ts")
    return deadline is not None and ctx.clock() + stage_estimate(ctx, spec) > deadline


def execute(ctx, implementations, stop_after=None):
    """Runs the stage table in order. Returns (exit code, stopped stage or None).

    BUNDLE always runs last, whatever happened before. A critical failure stops the run (exit 3); the G-H1-2 stages
    are skipped when J1 says there is no main lens (section 2.9); optional stages are skipped when they would end after
    the soft deadline. `stop_after` ends the loop after the named stage (operations only; recorded in inputs.json)."""
    code, protocol_skip, stopped = EXIT_OK, False, None
    for spec in STAGES:
        if spec.name == "BUNDLE":
            continue
        if protocol_skip and spec.g2:
            skip_stage(ctx, spec.name, "SKIPPED_PROTOCOL", "no main lens or the run is incomplete")
            continue
        if past_deadline(ctx, spec):
            skip_stage(ctx, spec.name, "SKIPPED_DEADLINE", "would end after the soft deadline")
            continue
        outputs = implementations.outputs(ctx, spec.name)
        if marker_done(ctx, spec.name, outputs):
            pass
        else:
            status, error = run_stage(ctx, spec, implementations.stage(spec.name))
            if status == "FAILED" and spec.critical:
                code = EXIT_S0 if spec.name == "S0" else EXIT_STOPPED
                stopped = spec.name
                break
        if spec.name == "J1":
            verdict = (load_json(ctx.path("g1", "verdict.json")) or {}).get("verdict")
            protocol_skip = not kr_analysis.g2_should_run(verdict or "G1_INCOMPLETE")
        if stop_after and spec.name == stop_after:
            stopped = spec.name
            break
    run_stage(ctx, SPECS["BUNDLE"], implementations.stage("BUNDLE"))
    if code == EXIT_OK:
        decision = load_json(ctx.path("decision.json"))
        if stopped is None and (decision is None or decision["decision"] in ("INCOMPLETE", "PENDING")):
            code = EXIT_INVALID
    write_status(ctx)
    return code, stopped


# ----------------------------------------------------------------------------- bundle

BUNDLE_SECTIONS = ("inputs", "s0", "vocab", "lenscheck", "g1_readouts", "g1_verdict", "g2_checks", "g2_interim",
                   "g2_readouts", "g2_verdict", "decision", "timings", "failures", "examples")
SECTION_FILES = {"inputs": "inputs.json", "s0": "s0.json", "vocab": "vocab/vocab.json",
                 "lenscheck": "lenscheck.json", "g1_readouts": "g1/readouts.json", "g1_verdict": "g1/verdict.json",
                 "g2_checks": "g2/checks.json", "g2_interim": "g2/interim.json", "g2_readouts": "g2/readouts.json",
                 "g2_verdict": "g2/verdict.json", "decision": "decision.json", "examples": "examples.json"}
FAILURE_EXCERPT = 60


def bundle_sections(ctx):
    """[(name, ASCII bytes)] of the return bundle; a missing file gives a one-line placeholder."""
    sections = []
    for name in BUNDLE_SECTIONS:
        if name == "timings":
            data = ascii_json({spec.name: {key: read_marker(ctx, spec.name).get(key)
                                           for key in ("status", "seconds", "attempts", "exit_codes")}
                               for spec in STAGES})
        elif name == "failures":
            parts = []
            for path in sorted(ctx.root.glob("FAILED_*.txt")):
                lines = path.read_text(encoding="ascii", errors="replace").splitlines()
                parts.append(f"## {path.name}\n" + "\n".join(lines[:FAILURE_EXCERPT]))
            data = ("\n".join(parts) + "\n" if parts else "none\n").encode("ascii")
        else:
            path = ctx.path(SECTION_FILES[name])
            raw = path.read_bytes() if path.is_file() else b""
            if not raw:
                data = b"{}\n" if SECTION_FILES[name].endswith(".json") else b"not produced\n"
            else:
                text = raw.decode("utf-8", errors="replace")
                data = text.encode("ascii", "backslashreplace")
                if SECTION_FILES[name].endswith(".json"):
                    try:
                        data = ascii_json(json.loads(text))
                    except ValueError:
                        data = text.encode("ascii", "backslashreplace")
        sections.append(("failures.txt" if name == "failures" else f"{name}.json", data))
    return sections


def write_bundle(ctx):
    inputs = ctx.inputs
    header = {"protocol": PROTOCOL, "run": inputs.get("run", ctx.root.name), "head": inputs.get("head", "unknown"),
              "created_utc": utc(ctx.clock())}
    data = build(header, bundle_sections(ctx))
    for old in ctx.root.glob("return_bundle*.txt"):
        old.unlink()
    parts = split(data)
    files = []
    for name, part in zip(part_names(len(parts)), parts):
        write_atomic(ctx.path(name), part)
        files.append({"file": name, "bytes": len(part), "sha256": sha256_bytes(part),
                      "ok": len(part) <= PART_MAX and part.isascii()})
    return files


def final_line(ctx, code, stopped, bundle):
    states = {spec.name: read_marker(ctx, spec.name)["status"] for spec in STAGES}
    g1 = (load_json(ctx.path("g1", "verdict.json")) or {}).get("verdict")
    g2 = (load_json(ctx.path("g2", "verdict.json")) or {}).get("verdict")
    decision = (load_json(ctx.path("decision.json")) or {}).get("decision")
    return json.dumps({"run": ctx.inputs.get("run"), "head": ctx.inputs.get("head"),
                       "fingerprint": ctx.inputs.get("fingerprint"), "exit": code, "stopped_after": stopped,
                       "decision": decision, "g1": g1, "g2": g2, "stages": states, "bundle": bundle},
                      sort_keys=True, ensure_ascii=True)


# ----------------------------------------------------------------------------- command line

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "resume", "s0", "preflight"):
        one = sub.add_parser(name)
        one.add_argument("--id", required=True)
        if name != "resume":
            for option in ("data-root", "corpus", "index-root", "faiss-index", "e5", "base", "a1", "a2", "teacher",
                           "qwen3-4b", "a4", "train-parquet"):
                one.add_argument(f"--{option}")
        one.add_argument("--soft-deadline", default=None if name == "resume" else DEFAULT_SOFT_DEADLINE)
        one.add_argument("--stop-after", choices=NAMES)
        one.add_argument("--gpu-memory", type=float, default=INFERENCE_MEMORY[0])
        one.add_argument("--retriever-port", type=int, default=8200)
        one.add_argument("--retriever-port-2", type=int, default=8201)
    for name in ("status",):
        sub.add_parser(name).add_argument("--id", required=True)
    sub.add_parser("selftest")
    return parser


def kr_root():
    return Path(os.environ.get("KR_ROOT") or REPO / "outputs" / "kr_h1").resolve()


def install_signals():
    def stop(signum, _frame):
        raise Interrupted(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)


def main(argv=None):
    from work3 import kr_stages

    args = build_parser().parse_args(argv)
    if args.command == "selftest":
        return kr_stages.selftest()
    root = kr_root() / args.id
    if args.command == "status":
        print((root / "STATUS.txt").read_text(encoding="ascii") if (root / "STATUS.txt").is_file()
              else "no STATUS.txt yet")
        return EXIT_OK
    install_signals()
    if args.command in ("run", "s0", "preflight"):
        reasons = kr_stages.pre_start_refusals(args, root)
        if reasons:
            print(json.dumps({"exit": EXIT_REFUSED, "refused": reasons}))
            return EXIT_REFUSED
    elif not (root / "inputs.json").is_file():
        print(json.dumps({"exit": EXIT_REFUSED, "refused": [f"{root} has no inputs.json"]}))
        return EXIT_REFUSED
    if not kr_stages.acquire_lock(root):
        print(json.dumps({"exit": EXIT_REFUSED, "refused": ["another orchestrator holds the lock of this run"]}))
        return EXIT_REFUSED
    if args.command in ("run", "s0", "preflight"):
        kr_stages.initialise(args, root)
    ctx = Ctx(root, args)
    if args.command == "resume" and read_marker(ctx, "G1_SMOKE")["status"] == "PENDING" \
            and args.stop_after not in CPU_STAGES:  # the GPU stages are about to start: the cards must be free
        reasons = kr_stages.gpu_refusals(args)
        if reasons:
            print(json.dumps({"exit": EXIT_REFUSED, "refused": reasons}))
            return EXIT_REFUSED
    if args.command == "resume":
        ctx.inputs["resumed_at"] = utc()
        if args.soft_deadline:
            ctx.inputs["soft_deadline_ts"] = parse_deadline(args.soft_deadline)
        ctx.save_inputs()
    stop_after = {"s0": "S0", "preflight": "LENSCHECK"}.get(args.command, args.stop_after)
    if stop_after:
        ctx.inputs["stop_after"] = stop_after
        ctx.save_inputs()
    try:
        code, stopped = execute(ctx, kr_stages.Implementations(), stop_after)
        bundle = ctx.note.get("bundle", [])
    except Interrupted as stop:
        print(json.dumps({"exit": EXIT_ABNORMAL, "interrupted": str(stop)}))
        return EXIT_ABNORMAL
    print(final_line(ctx, code, stopped, bundle))
    return code


if __name__ == "__main__":
    sys.exit(main())
