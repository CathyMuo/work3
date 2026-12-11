"""Test experiment jia_test_v2 (majority-vote objective on search agents): command line and orchestration.

    selftest   every verdict row of G0 and G1, resume after a crash and the bundle on synthetic stand-ins, no GPU
    preflight  CPU-only check of every G0 input: the four data files, the rebuilt v1 sets, the pools and hashes of
               E0' and T0' (safe while the keep-alive training runs); no trainer inventory, G1 is not frozen in v2
    g0         G0: premise and objective feasibility (inference only, four GPUs), with the closing answer turn in G0a
    g1         G1: refused, because jia_test_v2 freezes G0 only (G1 needs its own frozen increment)
    chain      g0 only, for the same reason
    diagnose   CPU-only, read-only breakdown of the unanswered trajectories of an existing G0 run (v1 or v2)
    resume     continue a run from its last completed stage
    status     stages and progress of a run
    unpack     join and verify a returned bundle into files

Exit codes: 0 a research verdict, 1 a validity or feasibility condition does not hold (still a reading), 2 refused
before anything was written, 3 a stage stopped (partial bundle), 4 an input is missing or does not match its
checksum. The last line printed is one JSON object.

Guide: docs/factory/jia_test.md (v2 section); frozen protocols: research/protocols/jia_test_v2.md on top of
research/protocols/jia_test_v1.md.
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import OrderedDict
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

from work3 import jia_g0
from work3.jia_g0 import ARMS, Sizes
from work3.jia_train import resolve
from work3.jia_votes import PROTOCOL, jia_seed
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, MIN_FREE_BYTES, REPO,
                           Infeasible, InputsFailed, Refused, StageFailed, Stages, ascii_json, ascii_lines,
                           code_fingerprint, disk_free, git_head, gpu_devices, gpu_refusals, json_lines, read_chunk,
                           read_json, reset_claims, run_root, sha256_file, spawn, stop_processes, utc_now,
                           wait_processes, write_bundle, write_failure, write_json)

RUN_ID = re.compile(r"jia-g[01]-[a-z0-9][a-z0-9-]{0,40}")
STAGES = {"g0": ("G0_INPUTS", "G0_SAMPLE", "G0_TRAINDIST", "G0_READ"),
          "g1": ("G1_PREP", "G1_SMOKE", "G1_TRAIN_A", "G1_TRAIN_B", "G1_EVAL", "G1_READ")}
RESEARCH = {"PASS_G0", "FAIL_G0", "PASS_G1", "WEAK_G1", "FAIL_G1"}
LIMITS = {"g0": 4 * 3600, "g1": 48 * 3600}
GPU_MEMORY, MAX_NUM_SEQS, MAX_BATCHED_TOKENS = 0.65, 1024, 131072  # v2 section 2.1: 0.72 ran out of memory in v1
G1_FROZEN = False  # v2 section 2.7: G1 needs its own frozen increment; until then g1 is refused and chain runs G0 only
SEARCH_DOC_BLOCK, SEARCH_QUERY_BLOCK = 1 << 20, 2048
GPU_SEED = 20261209
PATH_KEYS = ("searchr1_ckpt", "e5", "data_root", "corpus", "index_root", "searchr1_repo", "searchr1_python",
             "searchr1_train", "searchr1_script", "retriever_index", "retriever_corpus", "retriever_python")
PYTHON_KEYS = ("searchr1_python", "retriever_python")  # interpreters keep their path (no symlink resolution)
SETTING_KEYS = ("gpu_memory", "max_num_seqs", "max_batched_tokens", "search_doc_block", "search_query_block")
G1_PATHS = ("searchr1_repo", "searchr1_python", "searchr1_train", "retriever_index", "retriever_corpus")
JIA_FILES = ("scripts/run_jia_test.sh", "work3/jia_diag.py", "work3/jia_g0.py", "work3/jia_selftest.py",
             "work3/jia_train.py", "work3/jia_verl.py", "work3/jia_votes.py")
# The modules the readings and runs import (checked by tests/test_jia_run.py); documents and tests are outside.
REUSED_FILES = ("work3/mv_core.py", "work3/mv_votes.py", "work3/mv_t3.py", "work3/mv_t3_corrupt.py",
                "work3/answer_prior.py", "work3/answer_prior_corpus.py", "work3/answer_prior_encode.py",
                "work3/answer_prior_stats.py", "work3/answer_prior_text.py", "work3/kr_data.py", "work3/kr_lens.py",
                "work3/kr_reward.py", "work3/kr_vocab.py", "work3/p0_launch.py",
                "work3/rspo_bundle.py", "work3/rspo_data.py", "work3/rspo_episode.py", "work3/rspo_inventory.py",
                "work3/rspo_noise.py", "work3/rspo_text.py", "work3/rspo_workers.py", "work3/wiki_rsi_progress.py")
CODE_FILES = JIA_FILES + REUSED_FILES
SCRIPT_ENV = re.compile(r"(VLLM|NCCL|PYTORCH|TORCH|CUDA_DEVICE|TOKENIZERS|HYDRA|OMP|MKL|RAY_DEDUP)[A-Z0-9_]*")
NAN_LINE = re.compile(r"(?i)\b[\w/]*(loss|grad_norm|entropy)[\w/]*\s*[:=]\s*[-+]?nan\b")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "generation_config.json")
CHECK_TOLERANCE = 1e-4
RETRIEVER_WAIT = 1800
TRAINER_SETTLE = 30  # seconds for the GPUs to be released after a training process ends
LONG_TEXTS = (("advantage", "grpo_source"), ("advantage", "compute_advantage_source"), ("script", "text"))


@dataclass
class Context:
    kind: str
    run: str
    directory: Path
    args: dict
    sizes: object
    fingerprint: str
    head: str
    deadline: float
    stages: object = None
    files: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- the trainer plan (section 3.4)

def _int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def trainer_plan(facts, sizes=Sizes()):
    """(plan, reasons, warnings) from the inventory facts of jia_train probe. A reason makes G1 INFEASIBLE_G1; the
    plan holds what the overrides need (group-size key, shuffle key, seed keys, the step rule, epsilon, std)."""
    reasons, warnings = [], []
    keys = set(facts.get("config", {}).get("keys") or [])
    script = facts.get("script") or {}
    overrides = [(key, value) for key, value in script.get("overrides") or []]
    bare = OrderedDict((key.lstrip("+"), value) for key, value in overrides)
    assignments = script.get("assignments") or {}
    known = keys | set(bare)
    if facts.get("entry_kind") not in ("remote_function", "plain_function", "actor_class", "plain_class"):
        reasons.append(f"main_ppo runs the trainer in an unknown way ({facts.get('entry_kind')})")
    advantage = facts.get("advantage") or {}
    if not advantage.get("compute_advantage"):
        reasons.append("ray_trainer.compute_advantage not found")
    elif not advantage.get("grpo_branch_uses_uid"):
        reasons.append("compute_advantage has no grpo branch grouped by uid")
    if not advantage.get("grpo_function"):
        reasons.append("core_algos.compute_grpo_outcome_advantage not found")
    if advantage.get("epsilon") is None:
        reasons.append("the epsilon of the grpo advantage could not be read")
    if advantage.get("std") not in ("unbiased", "biased"):
        reasons.append("the standard deviation of the grpo advantage could not be read")
    if not script.get("exists") or not script.get("found"):
        reasons.append(f"no `python -m verl.trainer.main_ppo` command in the GRPO script {script.get('path')}")
    elif str(bare.get("algorithm.adv_estimator", "")).strip("'\"").lower() != "grpo":
        reasons.append(f"the script's algorithm.adv_estimator is {bare.get('algorithm.adv_estimator')!r}, not grpo")
    group_key = next((key for key in ("actor_rollout_ref.rollout.n_agent", "actor_rollout_ref.rollout.n")
                      if key in known), None)
    if group_key is None:
        reasons.append("no group-size key (actor_rollout_ref.rollout.n_agent or .n)")
    shuffle_key = next((key for key in ("data.shuffle_train_dataloader", "data.shuffle") if key in known), None)
    if shuffle_key is None:
        reasons.append("no key that turns the training data shuffle off")
    seed_keys = sorted(key for key in keys if key == "seed" or key.endswith(".seed"))
    if not seed_keys:
        warnings.append("the config has no seed key; the trainer seeds itself")
    if "retriever.url" not in known:
        reasons.append("no retriever.url key: not the Search-R1 interaction contract")
    if str(bare.get("algorithm.norm_adv_by_std_in_grpo", "true")).lower() in ("false", "0"):
        reasons.append("the script turns off the std normalisation of grpo")
    trainer = facts.get("trainer") or {}
    if trainer.get("step_rule") not in ("inclusive", "exclusive"):
        reasons.append("the trainer's last-step rule could not be read from fit()")
    checkpoint = trainer.get("checkpoint_format")
    merger = facts.get("merger") or {}
    merge = None
    if checkpoint == "sharded":
        if merger.get("module"):
            merge = "module"
        elif merger.get("script") and {"--local_dir", "--target_dir"} <= set(merger.get("script_flags") or []):
            merge = "script"
        else:
            reasons.append("sharded checkpoints and no usable model merger")
    elif checkpoint != "hf":
        reasons.append("the checkpoint save function was not found")
    server = facts.get("server") or {}
    if not server.get("path"):
        reasons.append("Search-R1's retrieval_server.py was not found")
    else:
        missing = [flag for flag, present in (server.get("flags") or {}).items()
                   if not present and flag != "--faiss_gpu"]
        if missing:
            reasons.append("retrieval_server.py lacks " + ", ".join(missing))
    ours = set(OVERRIDDEN) | {group_key, shuffle_key} | set(seed_keys)
    for key, value in overrides:
        if key.lstrip("+") not in ours and resolve(value, assignments) is None:
            reasons.append(f"the script value of {key} cannot be resolved ({value})")
    mini = _int(resolve(bare.get("actor_rollout_ref.actor.ppo_mini_batch_size", ""), assignments) or "")
    if mini is not None and mini > sizes.batch:
        warnings.append(f"ppo_mini_batch_size {mini} exceeds the batch of {sizes.batch}; capped to {sizes.batch}")
    val_rows = _int(resolve(bare.get("data.val_batch_size", ""), assignments) or "") or 256
    launch = server.get("launch") or {}
    plan = {"entry_kind": facts.get("entry_kind"), "group_key": group_key, "shuffle_key": shuffle_key,
            "seed_keys": seed_keys, "step_rule": trainer.get("step_rule"), "checkpoint": checkpoint, "merge": merge,
            "merger_script": merger.get("script"), "epsilon": advantage.get("epsilon"),
            "unbiased": advantage.get("std") != "biased", "resume": "trainer.resume_mode" in keys,
            "keep_key": "trainer.max_actor_ckpt_to_keep" if "trainer.max_actor_ckpt_to_keep" in keys else None,
            "val_before_train": "trainer.val_before_train" in known, "config_keys": sorted(keys),
            "mini_batch": mini, "val_rows": val_rows, "server": server.get("path"),
            "faiss_gpu": bool(launch.get("faiss_gpu", True)),
            "retriever_name": launch.get("retriever_name") or "e5",
            "script_overrides": overrides, "assignments": assignments}
    return plan, reasons, warnings


OVERRIDDEN = ("data.train_files", "data.val_files", "data.train_batch_size", "trainer.total_training_steps",
              "trainer.save_freq", "trainer.test_freq", "trainer.val_before_train", "trainer.default_local_dir",
              "trainer.project_name", "trainer.experiment_name", "trainer.logger", "trainer.n_gpus_per_node",
              "trainer.nnodes", "actor_rollout_ref.model.path", "critic.model.path", "retriever.url",
              "retriever.topk", "algorithm.adv_estimator", "actor_rollout_ref.actor.ppo_mini_batch_size",
              "trainer.resume_mode", "trainer.max_actor_ckpt_to_keep", "hydra.run.dir", "trainer.default_hdfs_dir")


def compose_overrides(plan, *, model, data_dir, ckpt_dir, hydra_dir, port, smoke, experiment, sizes=Sizes()):
    """The Hydra overrides of one launch: the GRPO script's own, unchanged, except the items of section 2.5 (group
    size 8, 128 questions a step, 100 steps, the fixed data order, one seed, no validation during training,
    checkpoints at 25/50/75/100) and the run's paths, four GPUs, console logging and our retriever port."""
    steps = sizes.smoke_steps if smoke else sizes.steps
    ours = OrderedDict([
        ("data.train_files", str(Path(data_dir) / "train.parquet")),
        ("data.val_files", str(Path(data_dir) / "val.parquet")),
        ("data.train_batch_size", str(sizes.batch)),
        (plan["group_key"], str(sizes.train_samples)),
        (plan["shuffle_key"], "False"),
        ("trainer.total_training_steps", str(steps + (1 if plan["step_rule"] == "exclusive" else 0))),
        ("trainer.save_freq", "-1" if smoke else str(sizes.save_every)),
        ("trainer.test_freq", "-1"),
        ("trainer.default_local_dir", str(ckpt_dir)),
        ("trainer.project_name", PROTOCOL),
        ("trainer.experiment_name", experiment),
        ("trainer.logger", "[console]"),
        ("trainer.n_gpus_per_node", "4"),
        ("trainer.nnodes", "1"),
        ("actor_rollout_ref.model.path", str(model)),
        ("retriever.url", f"http://127.0.0.1:{port}/retrieve"),
        ("retriever.topk", "3"),
        ("algorithm.adv_estimator", "grpo"),
        ("hydra.run.dir", str(hydra_dir)),
    ])
    seed = jia_seed("g1") & 0x7FFFFFFF
    for key in plan["seed_keys"]:
        ours[key] = str(seed)
    if plan["val_before_train"]:
        ours["trainer.val_before_train"] = "False"
    if plan["mini_batch"] is not None and plan["mini_batch"] > sizes.batch:
        ours["actor_rollout_ref.actor.ppo_mini_batch_size"] = str(sizes.batch)
    if plan["resume"]:
        ours["trainer.resume_mode"] = "auto"
    if plan["keep_key"]:
        ours[plan["keep_key"]] = "1"
    keys = set(plan["config_keys"])
    script = plan["script_overrides"]
    named = {key.lstrip("+") for key, _ in script}
    if "critic.model.path" in named:
        ours["critic.model.path"] = str(model)
    if "trainer.default_hdfs_dir" in keys | named:
        ours["trainer.default_hdfs_dir"] = "null"
    result, seen = [], set()
    for key, value in script:
        name = key.lstrip("+")
        if name in ours:
            result.append(f"{key}={ours[name]}")
            seen.add(name)
        else:
            result.append(f"{key}={resolve(value, plan['assignments'])}")
    for name, value in ours.items():
        if name in seen:
            continue
        result.append(f"{name}={value}" if name in keys or name.startswith("hydra.") else f"++{name}={value}")
    return result


def script_environment(assignments):
    """Environment settings of the GRPO script that the trainer needs (VLLM_*, NCCL_*, ...); never the GPUs, Ray's
    address or any logging service."""
    return {name: value for name, value in assignments.items() if SCRIPT_ENV.fullmatch(name)}


# ----------------------------------------------------------------------------- checkpoints

def checkpoint_steps(ckpt_dir):
    """{step: directory} of the global_step_* directories (old layout actor/global_step_N, new global_step_N)."""
    found = {}
    for pattern in ("global_step_*", "actor/global_step_*"):
        for path in Path(ckpt_dir).glob(pattern):
            step = _int(path.name.rsplit("_", 1)[-1])
            if path.is_dir() and step is not None:
                found[step] = path
    return found


def hf_ready(path):
    path = Path(path)
    return (path / "config.json").is_file() and (any(path.glob("*.safetensors")) or any(path.glob("*.bin")))


def prune_checkpoints(ckpt_dir, keep):
    for step, path in checkpoint_steps(ckpt_dir).items():
        if step != keep:
            shutil.rmtree(path, ignore_errors=True)


def fill_tokenizer(target, source):
    """Copy the tokenizer files the checkpoint lacks from the starting checkpoint (section 3.4, item 6)."""
    copied = []
    for name in TOKENIZER_FILES:
        if (Path(source) / name).is_file() and not (Path(target) / name).is_file():
            shutil.copy2(Path(source) / name, Path(target) / name)
            copied.append(name)
    return copied


# ----------------------------------------------------------------------------- the train log and checks

def read_log(path):
    path = Path(path)
    if not path.is_file():
        return []
    return json_lines(path.read_text(encoding="ascii", errors="replace"))


def truncate_log(path, keep):
    rows = read_log(path)[:keep]
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows),
                          encoding="ascii")


def nan_lines(path, limit=5):
    path = Path(path)
    if not path.is_file():
        return []
    found = []
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if NAN_LINE.search(line):
                found.append(line.strip()[:300])
                if len(found) >= limit:
                    break
    return found


def smoke_check(logs, sizes=Sizes()):
    """Section 2.5 feasibility: each arm ran exactly the smoke steps, the step question sets agree between the arms,
    and both arms' grpo recomputation matches verl's own advantages (arm A's wrapper returns them unchanged)."""
    problems = []
    for arm, _ in ARMS:
        rows = logs.get(arm, [])
        if [row.get("step") for row in rows] != list(range(1, sizes.smoke_steps + 1)):
            problems.append(f"arm {arm}: steps {[row.get('step') for row in rows]}, "
                            f"expected 1..{sizes.smoke_steps}")
            continue
        for row in rows:
            if not row.get("grpo_check") or row.get("grpo_max_abs_diff", 1.0) > CHECK_TOLERANCE:
                problems.append(f"arm {arm} step {row['step']}: grpo recomputation differs by "
                                f"{row.get('grpo_max_abs_diff')}")
            if not row.get("adv_finite"):
                problems.append(f"arm {arm} step {row['step']}: non-finite advantages")
            if row.get("groups") != sizes.batch:
                problems.append(f"arm {arm} step {row['step']}: {row.get('groups')} groups, {sizes.batch} expected")
    a, b = logs.get("a", []), logs.get("b", [])
    if not problems and [row["questions_sha256"] for row in a] != [row["questions_sha256"] for row in b]:
        problems.append("the two arms saw different questions in the smoke steps")
    return problems


def train_check(rows, nan_found, checkpoint, sizes=Sizes()):
    """Section 2.5 validity of one arm: all 100 steps, a checkpoint at step 100, no NaN."""
    problems = []
    if [row.get("step") for row in rows] != list(range(1, sizes.steps + 1)):
        problems.append(f"{len(rows)} logged steps, {sizes.steps} expected")
    if any(not row.get("adv_finite") for row in rows) or nan_found:
        problems.append("NaN in the advantages or the training metrics")
    if checkpoint is None:
        problems.append(f"no checkpoint at step {sizes.steps}")
    return problems


# ----------------------------------------------------------------------------- the factory environment

def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def retriever_ready(port, timeout=10):
    body = json.dumps({"queries": ["test"], "topk": 1, "return_scores": True}).encode("ascii")
    request = urllib.request.Request(f"http://127.0.0.1:{port}/retrieve", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def shim(directory):
    """A directory whose only entry is a link to this repository's work3 package, for PYTHONPATH (the repository root
    itself has directories such as datasets/ that must not shadow installed packages)."""
    path = Path(directory) / "pyshim"
    path.mkdir(parents=True, exist_ok=True)
    link = path / "work3"
    if not link.exists():
        link.symlink_to(Path(REPO) / "work3", target_is_directory=True)
    return path


def searchr1_env(args, directory, extra=None):
    environment = {**os.environ, **(extra or {})}
    environment.pop("RAY_ADDRESS", None)
    pieces = [str(shim(directory)), args["searchr1_repo"]] + \
        ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    environment.update(PYTHONPATH=":".join(pieces), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
                       DO_NOT_TRACK="1", RAY_USAGE_STATS_ENABLED="0", WANDB_MODE="disabled",
                       WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="true")
    return environment


class RealEnv:
    """Inputs, GPU workers, the Search-R1 trainer and its retriever on the factory machine."""

    name = "factory"

    def __init__(self):
        self.retriever = None
        self.port = None

    def gpu_refusals(self):
        return gpu_refusals()

    def devices(self):
        return gpu_devices()

    # G0 ---------------------------------------------------------------------
    def g0_inputs(self, ctx):
        from work3.rspo_inventory import r2_corpus, r3_shards, r5_e5, r7_checkpoints, stored_shards

        args = ctx.args
        found = {}
        checks = {"R2": lambda: r2_corpus(args["corpus"]), "R5": lambda: r5_e5(args["e5"]),
                  "R7": lambda: r7_checkpoints(args.get("searchr1_ckpt"))}
        for name, check in checks.items():
            try:
                found[name] = check()
            except Exception as error:  # an unreadable input is reported, not raised here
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
            raise InputsFailed("MISSING_INPUTS", "inputs not usable: " + ", ".join(
                f"{name} ({found[name].get('error') or found[name].get('reason') or 'checks failed'})" for name in failed))
        eval_rows, train_rows, train_qkeys, files = {}, {}, set(), {}
        try:
            for name, eval_split, train_split in jia_g0.DATASETS:
                eval_rows[name], stats, _keys = read_set_all(args["data_root"], name, eval_split)
                files[f"{name}/{eval_split}"] = {key: value for key, value in stats.items() if key != "samples"}
                train_rows[name], stats, keys = read_set_all(args["data_root"], name, train_split)
                files[f"{name}/{train_split}"] = {key: value for key, value in stats.items() if key != "samples"}
                train_qkeys |= keys
            changed = [label for label, digest in jia_g0.V1_DATA_SHA256.items()
                       if files[label].get("sha256") != digest]
            if changed:
                raise InputsFailed("INPUTS_CHANGED", "data files differ from those v1 read: " + ", ".join(changed))
            sets, counts = jia_g0.build_sets(eval_rows, train_rows, train_qkeys, ctx.sizes)
        except ValueError as error:
            raise InputsFailed(getattr(error, "code", "DATA"), getattr(error, "detail", str(error))) from error
        shards = stored_shards(args["index_root"])
        expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                            "encoder_version")}
        return {"sets": sets, "counts": counts, "files": files,
                "backend": {"policy": str(Path(found["R7"]["selected"]).resolve()), "e5": found["R5"]["path"],
                            "corpus": found["R2"]["corpus"], "offsets": found["R2"]["offsets"],
                            "shards": [{key: shard[key] for key in ("manifest", "vectors")} for shard in shards],
                            "expected_manifest": expected},
                "inventory": {name: {key: value.get(key) for key in ("ok", "checks", "path", "selected", "candidates")
                                     if key in value} for name, value in found.items()}}

    def run_units(self, ctx, phase, tag, samples, greedy, entries_path, units, policy, closing=False):
        pending = [unit for unit in units if read_chunk(unit["path"]) is None]
        if not pending:
            return
        backend = ctx.files["backend"]
        claims = ctx.directory / "claims" / phase
        reset_claims(claims)
        settings = ctx.args["settings"]
        processes = []
        for rank, device in enumerate(self.devices()):
            plan = {"protocol": PROTOCOL, "rank": rank, "tag": tag, "samples": samples, "greedy": greedy,
                    "closing": closing,
                    "policy": str(policy), "chat_kwargs": {}, "e5": backend["e5"], "shards": backend["shards"],
                    "expected_manifest": backend["expected_manifest"], "corpus": backend["corpus"],
                    "offsets": backend["offsets"], "entries": str(entries_path), "units": units, "claims": str(claims),
                    "status": str(ctx.directory / "status" / f"{phase}-{rank}.json"), "gpu_seed": GPU_SEED,
                    "vllm": {"gpu_memory_utilization": settings["gpu_memory"], "max_num_seqs": settings["max_num_seqs"],
                             "max_num_batched_tokens": settings["max_batched_tokens"]},
                    "search": {"doc_block": settings["search_doc_block"], "query_block": settings["search_query_block"],
                               "cand": 64}}
            path = ctx.directory / "plans" / f"{phase}-{rank}.json"
            write_json(path, plan)
            processes.append(spawn("work3.jia_g0", path, rank, device,
                                   ctx.directory / "logs" / f"worker-{phase}-{rank}.log"))
        wait_processes(processes, ctx.deadline, phase.upper())

    # G1 ---------------------------------------------------------------------
    def probe(self, args, directory, train=True):
        """jia_train probe under the Search-R1 interpreter (CPU only, no GPU visible); returns the facts."""
        missing = [key for key in G1_PATHS if not args.get(key) or not Path(args[key]).exists()]
        if missing:
            raise Infeasible("INFEASIBLE_G1", "MISSING_G1_INPUTS", "missing: " + ", ".join(missing))
        script = args.get("searchr1_script") or str(Path(args["searchr1_repo"]) / "train_grpo.sh")
        out = Path(directory) / "trainer_probe.json"
        command = [args["searchr1_python"], "-m", "work3.jia_train", "probe", "--repo", args["searchr1_repo"],
                   "--script", script, "--out", str(out)]
        if args.get("retriever_python"):
            command += ["--server-python", args["retriever_python"]]
        environment = searchr1_env(args, directory, {"CUDA_VISIBLE_DEVICES": ""})
        done = subprocess.run(command, cwd=str(directory), env=environment, capture_output=True, text=True,
                              timeout=900)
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
            done = subprocess.run([python, "-c", "import faiss, uvicorn, fastapi, torch, transformers; "
                                                 "print(faiss.__version__)"], capture_output=True, text=True,
                                  timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        except (OSError, subprocess.SubprocessError) as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}
        return {"ok": done.returncode == 0, "python": python,
                "detail": (done.stdout.strip() if done.returncode == 0 else done.stderr[-500:])}

    def _train_rows(self, args, directory):
        code = ("import json,sys,pyarrow.parquet as pq; f=pq.ParquetFile(sys.argv[1]); "
                "print(json.dumps({'rows': f.metadata.num_rows, 'columns': f.schema_arrow.names}))")
        try:
            done = subprocess.run([args["searchr1_python"], "-c", code, args["searchr1_train"]], capture_output=True,
                                  text=True, timeout=300)
            return {"ok": done.returncode == 0, **json.loads(done.stdout.strip().splitlines()[-1])} \
                if done.returncode == 0 else {"ok": False, "error": done.stderr[-500:]}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}

    def g1_prepare_data(self, ctx, plan):
        directory = ctx.directory / "g1" / "data"
        result = directory / "prepare.json"
        rows = ctx.sizes.batch * (ctx.sizes.steps + 4)  # four spare steps in case the trainer drops long prompts
        command = [ctx.args["searchr1_python"], "-m", "work3.jia_train", "prepare", "--train",
                   ctx.args["searchr1_train"], "--out", str(directory), "--rows", str(rows), "--val-rows",
                   str(plan["val_rows"]), "--seed", str(jia_seed("g1order")), "--result", str(result)]
        done = subprocess.run(command, cwd=str(ctx.directory), env=searchr1_env(ctx.args, ctx.directory / "g1",
                                                                                {"CUDA_VISIBLE_DEVICES": ""}),
                              capture_output=True, text=True, timeout=1800)
        if done.returncode or not result.is_file():
            raise Infeasible("INFEASIBLE_G1", "DATA_PREPARE_FAILED", (done.stderr or done.stdout)[-1500:])
        return read_json(result)

    def ensure_retriever(self, ctx):
        if self.retriever is not None and self.retriever.poll() is None:
            return self.port
        reasons = self.gpu_refusals()
        if reasons:
            raise StageFailed("GPU_BUSY", "; ".join(reasons))
        plan, args = ctx.files["g1"]["plan"], ctx.args
        self.port = free_port()
        command = [args.get("retriever_python") or args["searchr1_python"], "-m", "work3.p0_launch", "serve",
                   "--port", str(self.port), "--", plan["server"], "--index_path", args["retriever_index"],
                   "--corpus_path", args["retriever_corpus"], "--topk", "3", "--retriever_name",
                   plan["retriever_name"], "--retriever_model", ctx.files["g1"]["backend"]["e5"]]
        if plan["faiss_gpu"]:
            command.append("--faiss_gpu")
        log = ctx.directory / "logs" / "retriever.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        environment = searchr1_env(args, ctx.directory / "g1", {"CUDA_VISIBLE_DEVICES": ",".join(self.devices())})
        with open(log, "ab") as stream:
            self.retriever = subprocess.Popen(command, cwd=str(Path(plan["server"]).parent), env=environment,
                                              stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.time()
        while not retriever_ready(self.port):
            if self.retriever.poll() is not None:
                raise StageFailed("RETRIEVER_FAILED", f"the retrieval server exited {self.retriever.returncode}; "
                                                      "see logs/retriever.log")
            if time.time() - started > RETRIEVER_WAIT:
                self.stop_services()
                raise StageFailed("RETRIEVER_TIMEOUT", f"the retrieval server was not ready in {RETRIEVER_WAIT} s")
            time.sleep(10)
        return self.port

    def stop_services(self):
        if self.retriever is not None:
            stop_processes([self.retriever])
            self.retriever = None

    def g1_train(self, ctx, arm, objective, smoke):
        info, sizes = ctx.files["g1"], ctx.sizes
        label = f"smoke-{arm}" if smoke else f"train-{arm}"
        directory = ctx.directory / "g1" / label
        ckpt, log = directory / "ckpt", directory / "advantage_log.txt"
        steps = sizes.smoke_steps if smoke else sizes.steps
        start = 0
        latest = max(checkpoint_steps(ckpt), default=0) if ckpt.is_dir() else 0
        if not smoke and latest >= steps and len(read_log(log)) >= steps:
            found = checkpoint_steps(ckpt)  # finished before an interruption: never train past step 100
            return {"rows": read_log(log), "nan": nan_lines(ctx.directory / "logs" / f"{label}.log"),
                    "checkpoint": str(found[steps]) if steps in found else None, "steps": sorted(found),
                    "overrides": [], "start_step": steps}
        if not smoke and info["plan"]["resume"] and latest:
            truncate_log(log, latest)
            start = latest
        else:
            shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        port = self.ensure_retriever(ctx)
        overrides = compose_overrides(info["plan"], model=info["start_model"],
                                      data_dir=ctx.directory / "g1" / "data", ckpt_dir=ckpt,
                                      hydra_dir=directory / "hydra", port=port, smoke=smoke,
                                      experiment=f"{ctx.run}-{label}", sizes=sizes)
        settings = {"objective": objective, "tokenizer": info["start_model"], "log": str(log),
                    "epsilon": info["plan"]["epsilon"], "unbiased": info["plan"]["unbiased"], "start_step": start,
                    "overrides": overrides}
        settings_path = directory / f"settings-{start}.json"
        write_json(settings_path, settings)
        output = ctx.directory / "logs" / f"{label}.log"
        output.parent.mkdir(parents=True, exist_ok=True)
        environment = searchr1_env(ctx.args, ctx.directory / "g1",
                                   {**script_environment(info["plan"]["assignments"]),
                                    "CUDA_VISIBLE_DEVICES": ",".join(self.devices())})
        with open(output, "ab") as stream:
            process = subprocess.Popen([ctx.args["searchr1_python"], "-m", "work3.jia_train", "train", "--settings",
                                        str(settings_path)], cwd=str(directory), env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_processes([process], ctx.deadline, label.upper(), poll=15.0)
        except StageFailed as error:
            if smoke:
                raise Infeasible("INFEASIBLE_G1", "SMOKE_CRASH", f"{error}; see logs/{label}.log") from error
            raise
        finally:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)  # whatever the trainer left in its process group
            time.sleep(TRAINER_SETTLE)
        found = checkpoint_steps(ckpt)
        return {"rows": read_log(log), "nan": nan_lines(output), "checkpoint": str(found[steps]) if steps in found
                else None, "steps": sorted(found), "overrides": overrides, "start_step": start}

    def g1_export(self, ctx, arm):
        """The Hugging Face directory of the arm's step-100 checkpoint (merged first when sharded)."""
        info, steps = ctx.files["g1"], ctx.sizes.steps
        directory = ctx.directory / "g1" / f"train-{arm}"
        found = checkpoint_steps(directory / "ckpt")
        if steps not in found:
            raise Infeasible("INVALID_G1", "NO_CHECKPOINT", f"arm {arm} has no checkpoint at step {steps}")
        source = found[steps]
        plan = info["plan"]
        if plan["checkpoint"] == "hf" and hf_ready(source):
            target = source
        else:
            actor = source / "actor" if (source / "actor").is_dir() else source
            target = directory / f"hf_step_{steps}"
            if not hf_ready(target):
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
                done = subprocess.run(command, cwd=str(directory), capture_output=True, text=True, timeout=7200,
                                      env=searchr1_env(ctx.args, ctx.directory / "g1", {"CUDA_VISIBLE_DEVICES": ""}))
                if done.returncode or not hf_ready(target):
                    raise StageFailed("MERGE_FAILED", (done.stderr or done.stdout)[-1500:])
        copied = fill_tokenizer(target, info["start_model"])
        return target, copied


# ----------------------------------------------------------------------------- stages

def load_lines(path):
    return json_lines(Path(path).read_text(encoding="utf-8"))


def stage_g0(ctx, env, stage):
    directory, sizes = ctx.directory, ctx.sizes
    g0 = directory / "g0"
    info_path = g0 / "inputs.json"
    if stage == "G0_INPUTS":
        info = env.g0_inputs(ctx)
        sets = info.pop("sets")
        for label, entries in sets.items():
            jia_g0.write_entries(g0 / f"{label}.jsonl", entries)
        info["sets"] = {label: {"questions": len(entries), "sha256": jia_g0.set_sha256(label, entries),
                                "items_sha256": sha256_file(g0 / f"{label}.jsonl")} for label, entries in sets.items()}
        write_json(info_path, info)
        ctx.files["g0"] = info
        return ["g0/inputs.json"] + [f"g0/{label}.jsonl" for label in sets], None
    info = ctx.files.setdefault("g0", read_json(info_path))
    ctx.files["backend"] = info["backend"]
    if stage == "G0_SAMPLE":
        e0 = load_lines(g0 / "e0.jsonl")
        units = jia_g0.plan_units(g0, "g0a", e0)
        env.run_units(ctx, "g0a", "g0", sizes.samples, False, g0 / "e0.jsonl", units, info["backend"]["policy"],
                      closing=True)  # v2 section 3.1: the closing answer turn in G0a only
        jia_g0.collect(units)
        return [], None
    if stage == "G0_TRAINDIST":
        t0 = load_lines(g0 / "t0.jsonl")
        units = jia_g0.plan_units(g0, "g0b", t0)
        env.run_units(ctx, "g0b", "g0train", sizes.train_samples, False, g0 / "t0.jsonl", units,
                      info["backend"]["policy"])
        jia_g0.collect(units)
        return [], None
    sets = {label: load_lines(g0 / f"{label}.jsonl") for label in ("e0", "t0")}
    records_a = jia_g0.collect(jia_g0.plan_units(g0, "g0a", sets["e0"]))
    records_b = jia_g0.collect(jia_g0.plan_units(g0, "g0b", sets["t0"]))
    summary, verdict, reason = jia_g0.analyse_g0(sets, records_a, records_b, ctx.run, sizes)
    summary.update(protocol=PROTOCOL, trial="g0", verdict=verdict, reason=reason, counts=info["counts"],
                   sets=info["sets"])
    write_json(g0 / "summary.json", summary)
    return ["g0/summary.json"], verdict


def read_set_all(data_root, name, split):
    """kr_data.read_set (the de-duplicated rows and the read statistics, exactly as v1 read them) plus the question keys
    of every valid row before de-duplication (v2 section 2.3), from one read of the file."""
    from work3.kr_data import DataError
    from work3.rspo_data import dedupe, read_flashrag

    path = Path(data_root) / name / f"{split}.jsonl"
    if not path.is_file():
        raise DataError(f"MISSING_{name.upper()}", f"{path} does not exist")
    found = read_flashrag(path)
    return dedupe(found["rows"])[0], found["stats"], {row["qkey"] for row in found["rows"]}


def g0_run_state(root, g0_run):
    """(verdict, directory) of a finished G0 run, or (None, directory)."""
    directory = Path(root) / g0_run
    try:
        return read_json(directory / "g0" / "summary.json").get("verdict"), directory
    except (OSError, ValueError):
        return None, directory


def stage_g1(ctx, env, stage):
    directory, sizes = ctx.directory, ctx.sizes
    g1 = directory / "g1"
    info_path = g1 / "inputs.json"
    if stage == "G1_PREP":
        verdict, g0_dir = g0_run_state(directory.parent, ctx.args["g0_run"])
        if verdict != "PASS_G0":
            raise InputsFailed("G0_NOT_PASSED", f"{ctx.args['g0_run']} read {verdict}, not PASS_G0")
        g0_info = read_json(g0_dir / "g0" / "inputs.json")
        v1 = load_lines(g0_dir / "g0" / "v1.jsonl")
        if jia_g0.set_sha256("v1", v1) != g0_info["sets"]["v1"]["sha256"]:
            raise InputsFailed("SET_HASH_MISMATCH", "the G0 run's v1.jsonl does not match its recorded hash")
        start = g0_info["backend"]["policy"]
        if ctx.args.get("searchr1_ckpt") and str(Path(ctx.args["searchr1_ckpt"]).resolve()) != start:
            raise InputsFailed("CHECKPOINT_MISMATCH", f"--searchr1-ckpt differs from the G0 run's checkpoint {start}")
        g1.mkdir(parents=True, exist_ok=True)
        jia_g0.write_entries(g1 / "v1.jsonl", v1)
        facts = env.probe(ctx.args, g1)
        plan, reasons, warnings = g1_decision(facts, sizes)
        write_json(g1 / "trainer_inventory.json", inventory_record(facts, plan, reasons, warnings))
        if reasons:
            raise Infeasible("INFEASIBLE_G1", "TRAINER_INVENTORY", "; ".join(reasons))
        data = env.g1_prepare_data(ctx, plan)
        info = {"g0_run": ctx.args["g0_run"], "v1_sha256": g0_info["sets"]["v1"]["sha256"], "plan": plan,
                "warnings": warnings, "data": data, "backend": g0_info["backend"], "start_model": start}
        write_json(info_path, info)
        ctx.files["g1"] = info
        return ["g1/inputs.json", "g1/v1.jsonl", "g1/trainer_inventory.json"], None
    info = ctx.files.setdefault("g1", read_json(info_path))
    ctx.files["backend"] = info["backend"]
    if stage == "G1_SMOKE":
        logs, runs = {}, {}
        for arm, objective in ARMS:
            result = env.g1_train(ctx, arm, objective, smoke=True)
            logs[arm] = result["rows"]
            runs[arm] = {key: result[key] for key in ("nan", "steps", "overrides")}
        problems = smoke_check(logs, sizes)
        write_json(g1 / "smoke.json", {"problems": problems, "logs": logs, "runs": runs})
        if problems:
            raise Infeasible("INFEASIBLE_G1", "SMOKE_FAIL", "; ".join(problems)[:1500])
        return ["g1/smoke.json"], None
    if stage in ("G1_TRAIN_A", "G1_TRAIN_B"):
        arm = stage[-1].lower()
        objective = dict(ARMS)[arm]
        result = env.g1_train(ctx, arm, objective, smoke=False)
        problems = train_check(result["rows"], result["nan"], result["checkpoint"], sizes)
        record = {"arm": arm, "objective": objective, "problems": problems, "nan": result["nan"],
                  "checkpoints": result["steps"], "start_step": result["start_step"], "overrides": result["overrides"]}
        (g1 / f"train_log_{arm}.txt").write_bytes(ascii_lines(result["rows"]))
        write_json(g1 / f"train_{arm}.json", record)
        if problems:
            raise Infeasible("INVALID_G1", "TRAIN_INVALID", f"arm {arm}: " + "; ".join(problems))
        prune_checkpoints(g1 / f"train-{arm}" / "ckpt", sizes.steps)
        return [f"g1/train_{arm}.json", f"g1/train_log_{arm}.txt"], None
    if stage == "G1_EVAL":
        env.stop_services()
        reasons = env.gpu_refusals()
        if reasons:
            raise StageFailed("GPU_BUSY", "; ".join(reasons))
        v1 = load_lines(g1 / "v1.jsonl")
        models = {}
        for arm, _objective in ARMS:
            model, copied = env.g1_export(ctx, arm)
            models[arm] = {"path": str(model), "tokenizer_files_copied": copied}
            units = jia_g0.plan_units(g1, f"eval-{arm}", v1)
            env.run_units(ctx, f"eval-{arm}", "g1eval", sizes.eval_samples, True, g1 / "v1.jsonl", units, model)
            jia_g0.collect(units)
        write_json(g1 / "eval_models.json", models)
        return ["g1/eval_models.json"], None
    v1 = load_lines(g1 / "v1.jsonl")
    records = {arm: jia_g0.collect(jia_g0.plan_units(g1, f"eval-{arm}", v1)) for arm, _ in ARMS}
    summary, verdict, reason = jia_g0.analyse_g1(v1, records, ctx.run, sizes)
    summary.update(protocol=PROTOCOL, trial="g1", verdict=verdict, reason=reason, g0_run=info["g0_run"],
                   warnings=info["warnings"], data=info["data"],
                   training={arm: read_json(g1 / f"train_{arm}.json") for arm, _ in ARMS})
    for arm, _ in ARMS:
        summary["training"][arm].pop("overrides", None)
    write_json(g1 / "summary.json", summary)
    (g1 / "examples.jsonl").write_bytes(ascii_lines(jia_g0.g1_examples(v1, records)))
    return ["g1/summary.json", "g1/examples.jsonl"], verdict


def g1_decision(facts, sizes=Sizes()):
    """trainer_plan plus the two inputs outside the trainer: the retriever interpreter and the training data size."""
    plan, reasons, warnings = trainer_plan(facts, sizes)
    if not facts.get("server_imports", {}).get("ok"):
        reasons.append("the retriever interpreter cannot import faiss, uvicorn and fastapi")
    data = facts.get("train_data") or {}
    if not data.get("ok") or data.get("rows", 0) < sizes.batch * (sizes.steps + 4) + plan["val_rows"]:
        reasons.append("the Search-R1 training data is missing or too small")
    return plan, reasons, warnings


def inventory_record(facts, plan, reasons, warnings):
    """The trainer inventory for the bundle: the facts without the full key list, the plan, and the decision."""
    keys = facts.get("config", {}).get("keys") or []
    trimmed = {**facts, "config": {**facts.get("config", {}), "keys": len(keys),
                                   "relevant": sorted(key for key in keys if any(
                                       part in key for part in ("seed", "shuffle", "n_agent", "rollout.n",
                                                                "retriever", "resume", "ckpt", "val_before")))}}
    compact_plan = {key: value for key, value in plan.items() if key not in ("config_keys", "assignments")}
    return {"g1_ready": not reasons, "reasons": reasons, "warnings": warnings, "plan": compact_plan,
            "facts": trimmed}


STAGE_FUNCTIONS = {"g0": stage_g0, "g1": stage_g1}


# ----------------------------------------------------------------------------- one run

def exit_for(verdict):
    return EXIT_OK if verdict in RESEARCH else EXIT_INVALID


def execute(kind, run_id, args, env=None, sizes=None, resume=False, root=None, allow_g1=False):
    """One run; returns (final line, exit code). Nothing is written when the run is refused. G1 is refused while
    G1_FROZEN is False (v2 section 2.7); `allow_g1` lets the self-test and the unit tests exercise the G1 code."""
    env = env or RealEnv()
    sizes = sizes or Sizes()
    root = Path(root) if root else run_root()
    if kind == "g1" and not (G1_FROZEN or allow_g1):
        raise Refused("G1_NOT_FROZEN: jia_test_v2 freezes G0 only; G1 needs its own frozen increment first")
    if not RUN_ID.fullmatch(run_id or "") or not run_id.startswith(f"jia-{kind}-"):
        raise Refused(f"run name {run_id!r} does not match jia-{kind}-[a-z0-9][a-z0-9-]{{0,40}}")
    directory = root / run_id
    fingerprint, code_files = code_fingerprint(files=CODE_FILES)
    if resume:
        if not (directory / "inputs.json").is_file():
            raise Refused(f"nothing to resume: {directory}/inputs.json is missing")
        recorded = read_json(directory / "inputs.json")
        if recorded.get("fingerprint") != fingerprint:
            raise Refused("CODE_CHANGED: the code fingerprint differs from the run's; start a new run name")
    elif directory.exists():
        raise Refused(f"the run directory already exists: {directory} (use resume or a new name)")
    if kind == "g1":
        verdict, _ = g0_run_state(root, args.get("g0_run") or "")
        if verdict != "PASS_G0":
            raise Refused(f"G0_NOT_PASSED: the G0 run {args.get('g0_run')!r} read {verdict}, G1 needs PASS_G0")
    reasons = env.gpu_refusals()
    if reasons:
        raise Refused("GPU_BUSY: " + "; ".join(reasons))
    if env.name == "factory" and disk_free(directory) < MIN_FREE_BYTES:
        raise Refused(f"DISK_LOW: less than {MIN_FREE_BYTES >> 30} GiB free under {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    head = git_head()
    started = time.time()
    ctx = Context(kind, run_id, directory, args, sizes, fingerprint, head, started + LIMITS[kind])
    if not resume:
        write_json(directory / "inputs.json", {"protocol": PROTOCOL, "kind": kind, "run": run_id, "head": head,
                                               "fingerprint": fingerprint, "code_files": code_files,
                                               "created_utc": utc_now(), "environment": env.name, "args": args,
                                               "sizes": sizes_record(sizes)})
    ctx.stages = Stages(directory, fingerprint, head)
    verdict, reason, code, failure = None, None, None, None
    previous = signal.signal(signal.SIGTERM, _terminate)
    current = None
    try:
        for stage in STAGES[kind]:
            current = stage
            write_progress(directory, kind, run_id, stage, "running")
            result = {}

            def call(stage=stage):
                outputs, note = STAGE_FUNCTIONS[kind](ctx, env, stage)
                result["note"] = note
                return outputs, note

            ran = ctx.stages.run(stage, call)
            if stage.endswith("_READ"):
                verdict = result.get("note") if ran else read_json(directory / kind / "summary.json")["verdict"]
        code = exit_for(verdict)
        reason = read_json(directory / kind / "summary.json").get("reason")
        write_progress(directory, kind, run_id, None, "done", verdict=verdict)
    except Infeasible as error:
        verdict, reason, code = error.verdict, f"{error.code}: {error}", EXIT_INVALID
        write_json(directory / kind / "summary.json", {"protocol": PROTOCOL, "trial": kind, "verdict": verdict,
                                                        "reason": reason, "stage": current})
        write_progress(directory, kind, run_id, current, "done", verdict=verdict)
    except InputsFailed as error:
        verdict, reason, code = ("INFEASIBLE_G0" if kind == "g0" else "INPUTS_FAILED"), f"{error.code}: {error}", \
            EXIT_INPUTS
        failure = (current, error.code, error)
        if kind == "g0":
            write_json(directory / kind / "summary.json", {"protocol": PROTOCOL, "trial": kind, "verdict": verdict,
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
    line = finish(ctx, verdict, reason, code, started)
    return line, code


def write_progress(directory, kind, run, stage, state, **extra):
    write_json(Path(directory) / "progress.json", {"protocol": PROTOCOL, "kind": kind, "run": run, "stage": stage,
                                                    "state": state, "updated_utc": utc_now(), **extra})


def _terminate(signum, _frame):
    raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")


def sizes_record(sizes):
    try:
        record = asdict(sizes)
    except TypeError:
        record = {"value": str(sizes)}
    return json.loads(json.dumps(record, default=str))


def bundle_sections(ctx):
    directory = ctx.directory
    names = [("inputs.json", directory / "inputs.json")]
    if ctx.kind == "g0":
        names += [("g0_summary.json", directory / "g0" / "summary.json"),
                  ("g0_inputs.json", directory / "g0" / "inputs.json")]
    else:
        g0_dir = directory.parent / str(ctx.args.get("g0_run"))
        names += [("g1_summary.json", directory / "g1" / "summary.json"),
                  ("g0_summary.json", g0_dir / "g0" / "summary.json"),
                  ("trainer_inventory.json", directory / "g1" / "trainer_inventory.json"),
                  ("g1_smoke.json", directory / "g1" / "smoke.json"),
                  ("train_a.json", directory / "g1" / "train_a.json"),
                  ("train_b.json", directory / "g1" / "train_b.json"),
                  ("train_log_a.txt", directory / "g1" / "train_log_a.txt"),
                  ("train_log_b.txt", directory / "g1" / "train_log_b.txt"),
                  ("g1_examples.jsonl", directory / "g1" / "examples.jsonl")]
    return names + [("timings.json", directory / "timings.json"), ("incomplete.json", directory / "incomplete.json")]


def finish(ctx, verdict, reason, code, started):
    """Write the bundle and return the final line; this path must not raise."""
    directory = ctx.directory
    sections = []
    try:
        timings = {"stages": ctx.stages.timings if ctx.stages else {}, "seconds": round(time.time() - started, 1)}
        write_json(directory / "timings.json", timings)
        for name, path in bundle_sections(ctx):
            if path.is_file():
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
        written, total, ok = write_bundle(directory, header, sections)
    except Exception as error:  # report, never raise from here
        written, total, ok = [], None, False
        reason = f"{reason}; bundle failed: {type(error).__name__}: {error}"
    return {"run": ctx.run, "trial": ctx.kind, "verdict": verdict, "exit_code": code, "reason": reason,
            "code_fingerprint": ctx.fingerprint, "head": ctx.head, "parts": written, "bundle_total_sha256": total,
            "bundle_ascii_within_limit": ok}


# ----------------------------------------------------------------------------- preflight

def preflight(namespace, env=None):
    """CPU only: the G0 inputs and sets exactly as the run builds them (the data-file hashes, the rebuilt v1 sets, the
    pools and hashes of E0' and T0'); the trainer inventory of G1 only once G1 is frozen. No run directory is written.
    Safe while the keep-alive training runs."""
    env = env or RealEnv()
    started = time.time()
    fingerprint, _ = code_fingerprint(files=CODE_FILES)
    args = build_args(namespace)
    result = {"protocol": PROTOCOL, "head": git_head(), "code_fingerprint": fingerprint, "created_utc": utc_now()}

    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.args, ctx.sizes, ctx.files = args, Sizes(), {}
    try:
        info = env.g0_inputs(ctx)
        sets = info.pop("sets")
        result["g0"] = {"ok": True, "counts": info["counts"], "inventory": info["inventory"],
                        "policy": info["backend"]["policy"],
                        "sets": {label: {"questions": len(entries), "sha256": jia_g0.set_sha256(label, entries)}
                                 for label, entries in sets.items()}}
    except Exception as error:  # every part is reported, whatever fails
        result["g0"] = {"ok": False, "error": f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]}
    if not G1_FROZEN:
        result["g1"] = {"g1_ready": False, "frozen": False,
                        "note": "G1 is not frozen in jia_test_v2; no trainer inventory (protocol section 2.7)"}
    else:
        try:
            with tempfile.TemporaryDirectory(prefix="jia-preflight-") as scratch:
                facts = env.probe(args, Path(scratch))
            plan, reasons, warnings = g1_decision(facts, Sizes())
            result["g1"] = inventory_record(facts, plan, reasons, warnings)
        except Exception as error:
            result["g1"] = {"g1_ready": False,
                            "reasons": [f"{getattr(error, 'code', type(error).__name__)}: {error}"[:1500]]}
    result["g1_ready"] = bool(result["g1"].get("g1_ready"))
    reasons = env.gpu_refusals()
    result["gpus"] = {"idle": not reasons, "reasons": reasons, "note": "reported only; the runs check again"}
    free = disk_free(run_root())
    result["disk"] = {"free_gib": round(free / 2**30, 1), "ok": free >= MIN_FREE_BYTES}
    result["seconds"] = round(time.time() - started, 1)
    result["ok"] = bool(result["g0"].get("ok")) and result["disk"]["ok"]
    write_json(Path(namespace.out), result)
    return compact(result), EXIT_OK if result["ok"] else EXIT_INPUTS


def compact(result):
    """The printed copy of a preflight result: the long source texts of the inventory are left to the --out file."""
    line = json.loads(json.dumps(result))
    facts = (line.get("g1") or {}).get("facts") or {}
    for section, key in LONG_TEXTS:
        if isinstance(facts.get(section), dict) and facts[section].get(key):
            facts[section][key] = f"<{len(facts[section][key])} characters, see the --out file>"
    launch = (facts.get("server") or {}).get("launch")
    if isinstance(launch, dict) and launch.get("text"):
        launch["text"] = f"<{len(launch['text'])} characters, see the --out file>"
    return line


# ----------------------------------------------------------------------------- command line

def build_args(namespace):
    """Absolute paths; an interpreter is not resolved through symlinks (that would leave its virtual environment)."""
    args = {}
    for key, value in vars(namespace).items():
        if key not in PATH_KEYS:
            continue
        if isinstance(value, (str, Path)) and str(value):
            args[key] = os.path.abspath(value) if key in PYTHON_KEYS else str(Path(value).resolve())
        else:
            args[key] = value
    args["settings"] = {key: getattr(namespace, key, None) for key in SETTING_KEYS}
    if args["settings"]["gpu_memory"] is None:
        args["settings"]["gpu_memory"] = GPU_MEMORY
    return args


def add_paths(parser):
    from work3.rspo_diag import DEFAULT_INDEX_ROOT
    from work3.rspo_inventory import drzero_dir

    paths = parser.add_argument_group("paths")
    paths.add_argument("--searchr1-ckpt", type=Path, help="Search-R1 v0.3 3B GRPO (the starting checkpoint)")
    paths.add_argument("--e5", type=Path, help="e5-base-v2")
    paths.add_argument("--data-root", type=Path, help="FlashRAG data directory (nq, hotpotqa)")
    paths.add_argument("--corpus", type=Path, default=Path(drzero_dir()) / "corpus" / "wiki-18.jsonl")
    paths.add_argument("--index-root", type=Path, default=Path(DEFAULT_INDEX_ROOT))
    paths.add_argument("--searchr1-repo", type=Path, help="G1: the Search-R1 code used by the keep-alive training")
    paths.add_argument("--searchr1-python", type=Path, help="G1: its interpreter")
    paths.add_argument("--searchr1-train", type=Path, help="G1: its training data (train.parquet)")
    paths.add_argument("--searchr1-script", type=Path, default=None,
                       help="G1: its GRPO script (default <repo>/train_grpo.sh)")
    paths.add_argument("--retriever-index", type=Path, help="G1: the E5 Flat index of its retrieval server")
    paths.add_argument("--retriever-corpus", type=Path, help="G1: the corpus of its retrieval server")
    paths.add_argument("--retriever-python", type=Path, default=None,
                       help="G1: interpreter of the retrieval server (default --searchr1-python)")
    gpu = parser.add_argument_group("GPU settings")
    gpu.add_argument("--gpu-memory", type=float, default=None, help="default 0.65 (jia_test_v2)")
    gpu.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    gpu.add_argument("--max-batched-tokens", type=int, default=MAX_BATCHED_TOKENS)
    gpu.add_argument("--search-doc-block", type=int, default=SEARCH_DOC_BLOCK)
    gpu.add_argument("--search-query-block", type=int, default=SEARCH_QUERY_BLOCK)


def args_for(kind, namespace, g0_run=None):
    args = build_args(namespace)
    if kind == "g1":
        args["g0_run"] = g0_run or getattr(namespace, "g0_run", None)
    return args


def run_one(kind, run_id, namespace, g0_run=None):
    try:
        line, code = execute(kind, run_id, args_for(kind, namespace, g0_run))
    except Refused as error:
        line, code = {"run": run_id, "trial": kind, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                      "reason": str(error)}, EXIT_REFUSED
    return line, code


def command_resume(namespace):
    directory = run_root() / namespace.id
    try:
        recorded = read_json(directory / "inputs.json")
    except (OSError, ValueError):
        return {"run": namespace.id, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                "reason": f"no inputs.json under {directory}"}, EXIT_REFUSED
    kind = recorded["kind"]
    try:
        return execute(kind, namespace.id, recorded["args"], resume=True)
    except Refused as error:
        return {"run": namespace.id, "trial": kind, "verdict": "REFUSED", "exit_code": EXIT_REFUSED,
                "reason": str(error)}, EXIT_REFUSED


def command_status(namespace):
    directory = run_root() / namespace.id
    result = {"run": namespace.id, "exists": directory.is_dir()}
    if directory.is_dir():
        result.update(stages_done=sorted(path.stem for path in (directory / "stages").glob("*.json"))
                      if (directory / "stages").is_dir() else [],
                      failed=sorted(path.name for path in directory.glob("FAILED_*.txt")),
                      progress=read_json(directory / "progress.json") if (directory / "progress.json").is_file()
                      else None,
                      workers=[read_json(path) for path in sorted((directory / "status").glob("*.json"))]
                      if (directory / "status").is_dir() else [],
                      train_steps={arm: len(read_log(directory / "g1" / f"train-{arm}" / "advantage_log.txt"))
                                   for arm, _ in ARMS})
    return result, EXIT_OK


def command_unpack(namespace):
    from work3.rspo_bundle import join, parse, part_index

    texts = [Path(path).read_text(encoding="utf-8", errors="replace") for path in namespace.bundle]
    if len(texts) > 1 or part_index(texts[0]) is not None:
        text = join(sorted(texts, key=lambda text: part_index(text) or 0)).decode("utf-8")
    else:
        text = texts[0]
    header, sections = parse(text)
    out = Path(namespace.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for item in sections:
        (out / item["path"]).write_bytes(item["content"])
        report.append({key: item[key] for key in ("path", "bytes", "sha256_ok", "canonical_ok", "ok")})
    ok = all(item["ok"] for item in report)
    return {"header": header, "sections": report, "all_ok": ok}, EXIT_OK if ok else EXIT_INVALID


def command_chain(namespace):
    line, code = run_one("g0", namespace.g0_id, namespace)
    print(json.dumps(line, ensure_ascii=True), flush=True)
    lines = [{key: line.get(key) for key in ("run", "verdict", "exit_code")}]
    if not G1_FROZEN:
        return {"chain": lines, "g1": "not started: G1 is not frozen in jia_test_v2"}, \
            EXIT_OK if code in (EXIT_OK, EXIT_INVALID) else code
    if line.get("verdict") != "PASS_G0":
        return {"chain": lines, "g1": "not started: G0 did not read PASS_G0"}, \
            EXIT_OK if code in (EXIT_OK, EXIT_INVALID) else code
    line, code = run_one("g1", namespace.g1_id, namespace, g0_run=namespace.g0_id)
    print(json.dumps(line, ensure_ascii=True), flush=True)
    lines.append({key: line.get(key) for key in ("run", "verdict", "exit_code")})
    return {"chain": lines}, EXIT_OK if code in (EXIT_OK, EXIT_INVALID) else code


def command_diagnose(namespace, root=None):
    """CPU only and read only: the breakdown of the unanswered trajectories of an existing G0 run (v2 section 2.4 and
    section 4), from its verified chunk files, written to --out (never inside the run directory). Descriptive only: it
    takes part in no verdict and changes no reading of the run."""
    directory = (Path(root) if root else run_root()) / namespace.run
    out = Path(namespace.out).resolve()
    if directory.resolve() in out.parents:
        return {"run": namespace.run, "error": "OUT_INSIDE_RUN: --out must be outside the run directory"}, \
            EXIT_REFUSED
    g0 = directory / "g0"
    try:
        sets = {label: load_lines(g0 / f"{label}.jsonl") for label in ("e0", "t0")}
    except OSError as error:
        return {"run": namespace.run, "error": f"MISSING_SETS: {error}"[:500]}, EXIT_INPUTS
    records, missing = {}, []
    for phase, label in (("g0a", "e0"), ("g0b", "t0")):
        records[phase] = []
        for unit in jia_g0.plan_units(g0, phase, sets[label]):
            found = read_chunk(unit["path"])
            if found is None:
                missing.append(unit["name"])
            else:
                records[phase] += found
    if missing:
        return {"run": namespace.run, "error": "MISSING_CHUNKS: " + ", ".join(missing)}, EXIT_INPUTS
    try:
        protocol = read_json(directory / "inputs.json").get("protocol")
    except (OSError, ValueError):
        protocol = None
    result = {"run": namespace.run, "run_protocol": protocol, "created_utc": utc_now(),
              "parse": {phase: list(jia_g0.parse_rate(rows)) for phase, rows in records.items()},
              "unanswered": {phase: jia_g0.unanswered_breakdown(rows) for phase, rows in records.items()}}
    write_json(out, result)
    return {"run": namespace.run, "out": str(out), "parse": result["parse"],
            "unanswered": {phase: value["all"]["final"] for phase, value in result["unanswered"].items()}}, EXIT_OK


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("g0")
    one.add_argument("--id", required=True)
    add_paths(one)
    one = sub.add_parser("g1")
    one.add_argument("--id", required=True)
    one.add_argument("--g0-run", required=True)
    add_paths(one)
    chain = sub.add_parser("chain")
    chain.add_argument("--g0-id", required=True)
    chain.add_argument("--g1-id", default=None, help="used only once G1 is frozen")
    add_paths(chain)
    pre = sub.add_parser("preflight")
    add_paths(pre)
    pre.add_argument("--out", type=Path, required=True)
    one = sub.add_parser("resume")
    one.add_argument("--id", required=True)
    one = sub.add_parser("status")
    one.add_argument("--id", required=True)
    one = sub.add_parser("unpack")
    one.add_argument("--bundle", nargs="+", required=True)
    one.add_argument("--out", required=True)
    one = sub.add_parser("diagnose")
    one.add_argument("--run", required=True)
    one.add_argument("--out", required=True)
    one = sub.add_parser("selftest")
    one.add_argument("--out", type=Path, required=True)
    namespace = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    if namespace.command in ("g0", "g1"):
        line, code = run_one(namespace.command, namespace.id, namespace)
    elif namespace.command == "chain":
        line, code = command_chain(namespace)
    elif namespace.command == "preflight":
        line, code = preflight(namespace)
    elif namespace.command == "resume":
        line, code = command_resume(namespace)
    elif namespace.command == "status":
        line, code = command_status(namespace)
    elif namespace.command == "unpack":
        line, code = command_unpack(namespace)
    elif namespace.command == "diagnose":
        line, code = command_diagnose(namespace)
    else:
        from work3.jia_selftest import selftest

        line, code = selftest(namespace.out)
    print(json.dumps(line, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
