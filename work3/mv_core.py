"""Run machinery of the majority-vote diagnostic (mv_diag_v1): run names, stage markers that resume can trust, chunk
files with a verified footer, failure files, the ASCII return bundle, the code fingerprint, the GPU idle check and the
GPU worker processes. Standard library only (the GPU check calls nvidia-smi).

Frozen protocol: research/protocols/mv_diag_v1.md (section 6).
"""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from work3.mv_votes import PROTOCOL
from work3.rspo_bundle import PART_MAX, build, part_names, split
from work3.wiki_rsi_progress import REPO, progress_root

RUN_ID = re.compile(r"mv-t[013]-[a-z0-9][a-z0-9-]{0,40}")
EXIT_OK, EXIT_INVALID, EXIT_REFUSED, EXIT_STOPPED, EXIT_INPUTS = 0, 1, 2, 3, 4
LIMITS = {"t0": 1800, "t1": 14400, "t3": 28800}
GPUS_NEEDED, MAX_USED_MIB = 4, 1024
MIN_FREE_BYTES = 30 * 2**30
# Every file the readings depend on, including the read-only imports; documents and tests are outside.
CODE_FILES = ("scripts/run_mv_diag.sh", "work3/mv_core.py", "work3/mv_diag.py", "work3/mv_t0.py", "work3/mv_t1.py",
              "work3/mv_t1_merge.py", "work3/mv_t1_train.py", "work3/mv_t3.py", "work3/mv_t3_corrupt.py",
              "work3/mv_votes.py", "work3/answer_prior.py", "work3/answer_prior_corpus.py",
              "work3/answer_prior_encode.py", "work3/answer_prior_text.py", "work3/continual_rlvr_data.py",
              "work3/continual_rlvr_engine.py", "work3/continual_rlvr_protocol.py", "work3/continual_rlvr_run.py",
              "work3/kr_data.py", "work3/kr_lens.py", "work3/rspo_bundle.py", "work3/rspo_data.py",
              "work3/rspo_episode.py", "work3/rspo_inventory.py", "work3/rspo_noise.py", "work3/rspo_text.py",
              "work3/rspo_workers.py", "work3/wiki_rsi_progress.py")


class Refused(Exception):
    """Refuse before anything is written (exit 2)."""


class InputsFailed(Exception):
    """An input is missing or does not match its frozen checksum (exit 4); `code` is the reason code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Infeasible(Exception):
    """A feasibility or validity condition of the protocol does not hold; `verdict` is the protocol's label (exit 1,
    with a bundle). The definitions are never changed to make it hold."""

    def __init__(self, verdict, code, message):
        super().__init__(message)
        self.verdict, self.code = verdict, code


class StageFailed(Exception):
    """A stage stopped (exit 3); `code` is the reason code written to FAILED_<stage>.txt."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ascii_json(data):
    return (json.dumps(data, ensure_ascii=True, indent=1, sort_keys=False) + "\n").encode("ascii")


def ascii_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode("ascii")


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_json(path, data):
    write_bytes(path, ascii_json(data))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ascii_clip(text, limit):
    """ASCII-escaped text cut to `limit` characters (for examples in the bundle)."""
    if text is None:
        return None
    escaped = json.dumps(str(text), ensure_ascii=True)[1:-1]
    return escaped if len(escaped) <= limit else escaped[:limit - 3] + "..."


def code_fingerprint(root=REPO, files=CODE_FILES):
    """SHA-256 of every code file, sorted by path, combined into one digest (as in rspo_diag and kr_h1)."""
    digests = {path: sha256_bytes((Path(root) / path).read_bytes()) for path in sorted(files)}
    combined = sha256_bytes("".join(f"{path}\t{digest}\n" for path, digest in digests.items()).encode("ascii"))
    return combined, digests


def git_head(root=REPO):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=10,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


# ----------------------------------------------------------------------------- chunks with a footer

def write_chunk(path, rows):
    """Rows as JSON lines plus a footer {"chunk_done": true, "rows": n, "body_sha256": ...}; atomic."""
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    footer = json.dumps({"chunk_done": True, "rows": len(rows), "body_sha256": sha256_bytes(body)}) + "\n"
    write_bytes(path, body + footer.encode("ascii"))


def json_lines(text):
    """The JSON values of a JSON Lines text. Lines end only at "\n": str.splitlines() also cuts at U+0085, U+2028 and
    U+2029, which json.dumps(ensure_ascii=False) leaves unescaped inside strings (write_chunk writes that way)."""
    return [json.loads(line) for line in text.split("\n") if line]


def read_chunk(path):
    """The rows of a complete chunk, or None when the file is missing, cut short or altered."""
    path = Path(path)
    if not path.is_file():
        return None
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        return None
    cut = data.rstrip(b"\n").rfind(b"\n") + 1
    try:
        footer = json.loads(data[cut:])
    except ValueError:
        return None
    body = data[:cut]
    if not isinstance(footer, dict) or not footer.get("chunk_done") or footer.get("body_sha256") != sha256_bytes(body):
        return None
    rows = json_lines(body.decode("utf-8"))
    return rows if len(rows) == footer.get("rows") else None


def chunks_of(items, size):
    return [items[start:start + size] for start in range(0, len(items), size)]


# ----------------------------------------------------------------------------- stage markers

class Stages:
    """stages/<STAGE>.json markers. A stage counts as done only when its marker says DONE and every output it lists
    still has the recorded SHA-256, so resume never trusts a half-written stage."""

    def __init__(self, directory, fingerprint, head):
        self.directory = Path(directory)
        self.fingerprint, self.head = fingerprint, head
        self.timings = {}

    def marker(self, stage):
        return self.directory / "stages" / f"{stage}.json"

    def done(self, stage):
        path = self.marker(stage)
        if not path.is_file():
            return False
        try:
            data = read_json(path)
        except ValueError:
            return False
        if data.get("status") != "DONE" or data.get("fingerprint") != self.fingerprint:
            return False
        for relative, digest in data.get("outputs", {}).items():
            target = self.directory / relative
            if not target.is_file() or sha256_file(target) != digest:
                return False
        return True

    def finish(self, stage, outputs, seconds, note=None):
        record = {"status": "DONE", "stage": stage, "seconds": round(seconds, 1), "head": self.head,
                  "fingerprint": self.fingerprint, "finished_utc": utc_now(),
                  "outputs": {relative: sha256_file(self.directory / relative) for relative in outputs}}
        if note is not None:
            record["note"] = note
        write_json(self.marker(stage), record)
        self.timings[stage] = round(seconds, 1)

    def run(self, stage, function, progress=None):
        """Run function() -> (outputs, note) unless the stage is done; returns whether it ran."""
        if self.done(stage):
            self.timings.setdefault(stage, read_json(self.marker(stage)).get("seconds"))
            return False
        failed = self.directory / f"FAILED_{stage}.txt"
        if failed.exists():
            failed.unlink()
        if progress:
            progress(stage, "running")
        started = time.monotonic()
        outputs, note = function()
        self.finish(stage, outputs, time.monotonic() - started, note)
        if progress:
            progress(stage, "done")
        return True


def write_failure(directory, stage, code, error):
    """FAILED_<stage>.txt: the reason code, then the last 40 lines of the traceback, ASCII-escaped."""
    lines = traceback.format_exception(type(error), error, error.__traceback__)
    tail = "".join(lines).splitlines()[-40:]
    text = code + "\n" + "\n".join(ascii_clip(line, 400) for line in tail) + "\n"
    write_bytes(Path(directory) / f"FAILED_{stage}.txt", text.encode("ascii"))


def write_progress(directory, kind, run, stage, state, **extra):
    write_json(Path(directory) / "progress.json", {"protocol": PROTOCOL, "kind": kind, "run": run, "stage": stage,
                                                    "state": state, "updated_utc": utc_now(), **extra})


# ----------------------------------------------------------------------------- the return bundle

def write_bundle(directory, header, sections):
    """(written parts, whole-bundle SHA-256, every part ASCII and within PART_MAX). Old parts are removed first."""
    directory = Path(directory)
    for old in list(directory.glob("return_bundle*.txt")):
        old.unlink()
    data = build(header, sections)
    try:
        parts = split(data)
    except ValueError:
        parts = [data]
    written = []
    for name, part in zip(part_names(len(parts)), parts):
        write_bytes(directory / name, part)
        written.append({"name": name, "bytes": len(part), "sha256": sha256_bytes(part)})
    return written, sha256_bytes(data), all(len(part) <= PART_MAX and part.isascii() for part in parts)


# ----------------------------------------------------------------------------- GPUs and workers

def gpu_state(gpu_query=None):
    """The visible GPUs with their memory use and processes (rspo_inventory's reading of nvidia-smi)."""
    from work3.rspo_inventory import visible_gpu_state

    return visible_gpu_state(gpu_query)


def gpu_refusals(gpu_query=None):
    """Reasons the four GPUs are not usable now (empty when they are idle)."""
    try:
        gpus = gpu_state(gpu_query)
    except (OSError, subprocess.SubprocessError) as error:
        return [f"nvidia-smi failed: {type(error).__name__}"]
    reasons = []
    if len(gpus) < GPUS_NEEDED:
        reasons.append(f"{len(gpus)} visible GPUs, {GPUS_NEEDED} are needed")
    busy = [f"GPU {gpu['index']} ({gpu['memory_used']} MiB used, {len(gpu['apps'])} processes)"
            for gpu in gpus[:GPUS_NEEDED]
            if gpu["memory_used"] is None or gpu["memory_used"] > MAX_USED_MIB or gpu["apps"]]
    if busy:
        reasons.append("GPUs are not idle (pause the keep-alive training and the GPU retrieval service): " +
                       ", ".join(busy))
    return reasons


def gpu_devices(gpu_query=None):
    return [gpu["device"] for gpu in gpu_state(gpu_query)[:GPUS_NEEDED]]


def disk_free(path):
    probe = Path(path)
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def spawn(module, plan_path, rank, device, log_path, python=None):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "TOKENIZERS_PARALLELISM": "true",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                   "DO_NOT_TRACK": "1"}
    command = [python or sys.executable, "-m", module, "worker", "--plan", str(plan_path), "--rank", str(rank)]
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as log:
        return subprocess.Popen(command, cwd=REPO, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def stop_processes(processes):
    for process in processes:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    for process in processes:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)


def wait_processes(processes, deadline, label, poll=5.0, on_poll=None):
    """Wait for every process; any non-zero exit or the deadline stops all of them and raises StageFailed."""
    try:
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes):
                raise StageFailed("WORKER_CRASH", f"{label}: worker exit codes {codes} (None: still running); "
                                                  "see logs/worker-*.log")
            if all(code == 0 for code in codes):
                return
            if time.time() > deadline:
                raise StageFailed("TIMEOUT", f"{label}: the time limit was reached")
            if on_poll:
                on_poll()
            time.sleep(poll)
    finally:
        stop_processes(processes)


def reset_claims(directory):
    shutil.rmtree(directory, ignore_errors=True)
    Path(directory).mkdir(parents=True, exist_ok=True)


def claim(directory, name):
    """True for exactly one caller per name (atomic mkdir), as in kr_g1."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(Path(directory) / name)
        return True
    except FileExistsError:
        return False


def run_root():
    return progress_root()
