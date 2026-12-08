"""CPU-only preflight of the majority-vote diagnostic (mv_diag_v1, section 6.2): every input of trials 0, 1 and 3 is
checked and the samples are built exactly as the runs will build them, without writing a run directory. Safe to run
while the keep-alive training holds the GPUs. Prints (and writes to --out) one ASCII JSON object.
"""

import subprocess
import time
from pathlib import Path

from work3.mv_core import (EXIT_INPUTS, EXIT_OK, MIN_FREE_BYTES, Infeasible, InputsFailed, code_fingerprint, disk_free,
                           git_head, gpu_refusals, run_root, utc_now, write_json)
from work3.mv_votes import PROTOCOL


class _Context:
    def __init__(self, args, sizes):
        self.args, self.sizes, self.files = args, sizes, {}


def _error(error):
    code = getattr(error, "code", type(error).__name__)
    return {"ok": False, "error": f"{code}: {error}"[:1500]}


def check_t0(args):
    from work3.mv_t0 import stage_files

    try:
        files = stage_files(args["rspo_run"])
    except Infeasible as error:
        return _error(error)
    lines = {}
    for stage, entries in files.items():
        total = 0
        for _rank, _plan, traj in entries:
            with open(traj, "rb") as stream:
                total += sum(1 for _ in stream)
        lines[stage] = total
    return {"ok": all(value == 10000 for value in lines.values()), "trajectory_lines": lines,
            "ranks": {stage: [entry[0] for entry in entries] for stage, entries in files.items()}}


def check_t1(args):
    from work3.mv_diag import RealEnv
    from work3.mv_t1 import Sizes, ids_sha256

    try:
        info = RealEnv().t1_inputs(_Context(args, Sizes()))
    except (Infeasible, InputsFailed, OSError, ValueError, ImportError) as error:
        return _error(error)
    result = {"ok": True, "eval_questions": len(info["cases"]), "eval_ids_sha256": ids_sha256(info["cases"]),
              "pool_size": info["pool_size"], "a_dev": len(info["adev"]), "adapter": info["adapter"],
              "parquet_sha256": info["parquet_sha256"], "bundle_sha256": info["bundle_sha256"], "stops": info["stops"]}
    if info["adapter"]["source"] == "retrain":
        result["continual_python"] = check_continual(args.get("continual_python"))
        result["ok"] = result["continual_python"]["ok"]
    return result


def check_continual(python):
    if not python or not Path(python).exists():
        return {"ok": False, "error": "--continual-python (or CONTINUAL_PYTHON) is not set or does not exist"}
    try:
        output = subprocess.check_output(
            [python, "-c", "import torch, transformers, peft; print(transformers.__version__, peft.__version__, "
                           "torch.__version__)"], text=True, timeout=300, stderr=subprocess.STDOUT)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
    transformers_version, peft_version, torch_version = output.split()[-3:]
    return {"ok": transformers_version == "4.56.2" and peft_version == "0.17.1", "transformers": transformers_version,
            "peft": peft_version, "torch": torch_version}


def check_t3(args):
    from work3.mv_diag import RealEnv
    from work3.mv_t3 import Sizes, sample_sha256

    try:
        info = RealEnv().t3_inputs(_Context(args, Sizes()))
    except (Infeasible, InputsFailed, OSError, ValueError, ImportError) as error:
        return _error(error)
    return {"ok": info["identity"]["ok"] and all(value["chosen"] == Sizes().per_set for value in info["counts"].values()),
            "counts": info["counts"], "sample_size": len(info["sample"]), "sample_sha256": sample_sha256(info["sample"]),
            "identity": info["identity"], "inventory": info["inventory"],
            "policies": {name: value[0] for name, value in info["policies"].items()}}


def preflight(namespace, args_for):
    started = time.time()
    fingerprint, _ = code_fingerprint()
    result = {"protocol": PROTOCOL, "head": git_head(), "code_fingerprint": fingerprint, "created_utc": utc_now()}
    for kind, check in (("t0", check_t0), ("t1", check_t1), ("t3", check_t3)):
        try:
            result[kind] = check(args_for(kind, namespace))
        except Exception as error:  # every trial is reported, whatever fails
            result[kind] = _error(error)
    reasons = gpu_refusals()
    result["gpus"] = {"idle": not reasons, "reasons": reasons, "note": "reported only; the runs check again"}
    free = disk_free(run_root())
    result["disk"] = {"free_gib": round(free / 2**30, 1), "ok": free >= MIN_FREE_BYTES}
    result["seconds"] = round(time.time() - started, 1)
    result["ok"] = all(result[kind].get("ok") for kind in ("t0", "t1", "t3")) and result["disk"]["ok"]
    write_json(Path(namespace.out), result)
    return result, EXIT_OK if result["ok"] else EXIT_INPUTS
