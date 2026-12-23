#!/usr/bin/env python3
"""Stand-in for the Search-R1 interpreter in the tests of work3.dgr_run. It is started with the same command lines and
leaves the files of a run behind. <STUB_PLAN> (a JSON file) says how each run behaves: {run name or its prefix:
{"act": ..., "seconds": reported validation seconds, "work": seconds it really takes}}. Acts:
ok, wrong (one record differs), crash, preempt, small_cache, few_workers, two_validations, hang (never ready, with a
child process in its session), stall (ready, then writes nothing), sampled (the engines of a greedy evaluation
received sampling parameters), not_first (they took tokens that were not the most probable ones)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROWS = 600
SOURCES = ("nq", "popqa")
WORKERS = 4


def rows():
    return [(SOURCES[row * 2 // ROWS], f"question {row}", row) for row in range(ROWS)]


def records(count=ROWS):
    return [{"pos": row, "source": source, "index": index, "score": float(row % 3 == 0), "em": int(row % 3 == 0),
             "answer": f"a{row}" if row % 5 else None, "searches": row % 4, "response_tokens": 100 + row}
            for row, (source, _, index) in enumerate(rows()[:count])]


def write_prefix(arguments):
    from work3 import dgr_panels

    _, count, target, manifest = arguments
    Path(target).write_text("prefix")
    Path(manifest).write_text(json.dumps({"file": target, "rows": int(count),
                                          "order_sha256": dgr_panels.order_digest(rows()[:int(count)])}))


def behaviour(name):
    plan = json.loads(Path(os.environ["STUB_PLAN"]).read_text())
    keys = [key for key in plan if name.startswith(key)]
    return plan[max(keys, key=len)] if keys else {}


def train(settings_path):
    settings = json.loads(Path(settings_path).read_text())
    run_dir, plan = Path(settings["run_dir"]), behaviour(settings["run"])
    act, events = plan.get("act", "ok"), run_dir / "events.jsonl"

    def event(**fields):
        with open(events, "a") as stream:
            stream.write(json.dumps(fields) + "\n")

    event(event="process", verl_file=os.path.join(os.environ["DGR_SR1_ROOT"], "verl", "__init__.py"), pid=os.getpid())
    fast = settings.get("fast") or {}
    blocks = 100 if act == "small_cache" else fast.get("blocks") or 60000
    print(f"(WorkerDict pid=7) INFO spmd_gpu_executor.py:140] # GPU blocks: {blocks}, # CPU blocks: 0", flush=True)
    if act == "crash":
        print("torch.OutOfMemoryError: CUDA out of memory")
        sys.exit(3)
    if act == "hang":
        child = subprocess.Popen(["sleep", "600"])
        (run_dir / "child.pid").write_text(str(child.pid))
        time.sleep(600)
    if fast or settings.get("start_gate"):
        event(event="ready")
    while settings.get("start_gate") and not os.path.exists(settings["start_gate"]):
        time.sleep(0.01)
    event(event="working", time=time.time())
    if act == "stall":
        time.sleep(600)
    time.sleep(plan.get("work", 0.05))
    if act == "preempt":
        print("(WorkerDict pid=7) WARNING scheduler.py:1489] Sequence group 12 is preempted by "
              "PreemptionMode.RECOMPUTE mode because there is not enough KV cache space.")
    found = records(ROWS if "prefix" not in settings["val_files"] else
                    json.loads(Path(settings["val_files"]).with_suffix(".json").read_text())["rows"])
    if act == "wrong":
        found[5] = dict(found[5], answer="another")
    (run_dir / "val").mkdir()
    (run_dir / "val" / "val_1.jsonl").write_text("".join(json.dumps(record) + "\n" for record in found))
    for number in range(1, 3 if act == "two_validations" else 2):
        (run_dir / "val" / f"val_{number}.summary.json").write_text(json.dumps({"consistent": True, "mismatch": []}))
    greedy = bool(settings.get("greedy"))
    if fast or greedy:  # what work3.dgr_fast leaves in every GPU worker
        for rank in range(WORKERS - (act == "few_workers")):
            (run_dir / f"worker_{rank}.json").write_text(json.dumps({
                "rank": rank, "level": fast.get("level", "official"), "blocks": fast.get("blocks"),
                "calls": {"generate": 3}, "seconds": {"generate": 1.5}, "syncs": 1, "peak_mib": {"generate": 50000},
                "headroom_mib": {"generate": plan.get("headroom", 20000)}, "greedy": greedy,
                "used": {"0|1": 3} if greedy and act != "sampled" else {"1|0.95": 3},
                "token_ranks": {"first": 900, "other": 4 if act == "not_first" or not greedy else 0, "unknown": 0}}))
    if fast:
        (run_dir / "timing.json").write_text(json.dumps({"seconds": {"loop": 2.0}}))
    event(event="validation", seconds=plan.get("seconds", 100.0))
    event(event="finished", time=time.time())
    (run_dir / "fit_done.json").write_text(json.dumps({"global_steps": 1}))


if __name__ == "__main__":
    if "--nothing" in sys.argv:
        sys.exit(0)
    if "-c" in sys.argv:
        write_prefix(sys.argv[sys.argv.index("-c") + 2:])
    else:
        train(sys.argv[sys.argv.index("--settings") + 1])
