"""Majority-vote diagnostic (mv_diag_v1): command line and orchestration of trials 0, 1 and 3.

    selftest   every verdict row of the three trials, resume and the bundle on synthetic stand-ins, no GPU
    preflight  CPU-only check of every input of the three trials (safe while the keep-alive training runs)
    t0         trial 0: majority vote on the retained rspo-diag-run1 trajectories (CPU)
    t1         trial 1: majority-vote phenomenon before and after RL (four GPUs)
    t3         trial 3: reliance on corrupted tool returns (four GPUs)
    chain      t0, then t1, then t3, whatever each one reads
    resume     continue a run from its last completed stage
    status     stages and progress of a run
    unpack     join and verify a returned bundle into files

Exit codes: 0 a research verdict, 1 a validity or feasibility condition does not hold (still a reading), 2 refused
before anything was written, 3 a stage stopped (partial bundle), 4 an input is missing or does not match its
checksum. The last line printed is one JSON object.

Guide: docs/factory/mv_diag.md; frozen protocol: research/protocols/mv_diag_v1.md.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from work3 import mv_t0, mv_t1, mv_t3
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, LIMITS, MIN_FREE_BYTES,
                           RUN_ID, Infeasible, InputsFailed, Refused, StageFailed, Stages, ascii_json, ascii_lines,
                           code_fingerprint, disk_free, git_head, gpu_devices, gpu_refusals, read_chunk, read_json,
                           reset_claims, run_root, sha256_file, spawn, utc_now, wait_processes, write_bundle,
                           write_failure, write_json, write_progress)
from work3.mv_votes import PROTOCOL

STAGES = {"t0": ("T0_INPUTS", "T0_READ"),
          "t1": ("T1_INPUTS", "T1_TRAIN", "T1_MERGE", "T1_VMERGE", "T1_GEN", "T1_READ"),
          "t3": ("T3_INPUTS", "T3_RUN", "T3_READ")}
RESEARCH = {"PASS_T0", "FAIL_T0", "PASS_T1", "FAIL_T1", "PASS_T3", "FAIL_T3", "STOP_PROMPT_T3"}
GPU_MEMORY = {"t1": 0.92, "t3": 0.72}
MAX_NUM_SEQS, MAX_BATCHED_TOKENS = 1024, 131072
SEARCH_DOC_BLOCK, SEARCH_QUERY_BLOCK = 1 << 20, 2048
TRAIN_SECONDS = 3600
IDENTITY_PASSAGES = 2000
PATH_KEYS = ("rspo_run", "model", "math_parquet", "bundle", "continual_python", "policy", "searchr1_ckpt", "e5",
             "data_root", "corpus", "index_root", "models_root")
SETTING_KEYS = ("gpu_memory", "max_num_seqs", "max_batched_tokens", "search_doc_block", "search_query_block")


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


# ----------------------------------------------------------------------------- the factory environment

class RealEnv:
    """Inputs, training, merging and GPU workers on the factory machine."""

    name = "factory"

    def gpu_refusals(self):
        return gpu_refusals()

    def devices(self):
        return gpu_devices()

    # trial 1 ----------------------------------------------------------------
    def t1_inputs(self, ctx):
        from work3.continual_rlvr_data import load_bundle, load_prompt_tokenizer, prompt_ids

        args = ctx.args
        for key in ("model", "math_parquet", "bundle"):
            if not args.get(key) or not Path(args[key]).exists():
                raise Infeasible("INFEASIBLE_T1", f"MISSING_{key.upper()}", f"--{key.replace('_', '-')} not found")
        parquet_sha = mv_t1.check_parquet(args["math_parquet"])
        mv_t1.check_base(args["model"])
        try:
            bundle = load_bundle(args["bundle"])
        except (ValueError, KeyError) as error:
            raise Infeasible("INFEASIBLE_T1", "BUNDLE_INVALID", str(error)) from error
        tokenizer = load_prompt_tokenizer(args["model"])
        rows = mv_t1.read_math_rows(args["math_parquet"])
        mv_t1.check_bundle(rows, bundle, tokenizer)
        pool = mv_t1.build_pool(rows)
        cases = mv_t1.eval_set(pool, bundle, lambda case: len(prompt_ids(tokenizer, case)), ctx.sizes.n_eval)
        adev = [{key: case[key] for key in ("id", "prompt", "target", "task")} for case in bundle["splits"]["a_dev"]]
        adapter = mv_t1.find_adapter(run_root())
        if adapter["source"] == "retrain" and not (args.get("continual_python") and
                                                   Path(args["continual_python"]).exists()):
            raise Infeasible("INVALID_T1", "NO_CONTINUAL_PYTHON",
                             "the C1 adapter is not reusable and --continual-python is not given")
        return {"parquet_sha256": parquet_sha, "bundle_sha256": sha256_file(args["bundle"]),
                "pool_size": len(pool), "adapter": adapter, "stops": mv_t1.stop_ids(args["model"]),
                "base_files": {path.name: sha256_file(path) for path in sorted(Path(args["model"]).glob("*.safetensors"))},
                "cases": cases, "adev": adev}

    def t1_train(self, ctx):
        directory = ctx.directory / "t1" / "train"
        directory.mkdir(parents=True, exist_ok=True)
        for leftover in ("TRAIN_DONE",):
            if (directory / leftover).exists():
                (directory / leftover).unlink()
        write_json(directory / "inputs.json", {"protocol": PROTOCOL, "purpose": "C1 first-stage retraining",
                                               "model": ctx.args["model"], "bundle": ctx.args["bundle"]})
        command = [ctx.args["continual_python"], "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
                   "--max-restarts=0", "--module", "work3.mv_t1_train", str(directory), ctx.args["model"],
                   ctx.args["bundle"], str(TRAIN_SECONDS)]
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(self.devices()), "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        log = ctx.directory / "logs" / "train.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as stream:
            process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        wait_processes([process], min(ctx.deadline, time.time() + TRAIN_SECONDS + 600), "T1_TRAIN")
        adapter = directory / "stage_a_adapter"
        if not (directory / "TRAIN_DONE").is_file():
            raise StageFailed("TRAIN_FAILED", "the retraining did not finish; see logs/train.log")
        usable, reason = mv_t1.adapter_ok(adapter)
        if not usable:
            raise StageFailed("ADAPTER_INVALID", f"retrained adapter: {reason}")
        return adapter

    def t1_merge(self, ctx, adapter):
        from work3.mv_t1_merge import merge

        out = ctx.directory / "t1" / "merged"
        if out.exists():
            import shutil

            shutil.rmtree(out)
        return merge(ctx.args["model"], adapter, out)

    def t1_generate(self, ctx, mode, model, cases, units):
        pending = [unit for unit in units if read_chunk(unit["path"]) is None]
        if not pending:
            return
        claims = ctx.directory / "claims" / f"{mode}-{model}"
        reset_claims(claims)
        cases_file = ctx.directory / "t1" / f"{mode}_cases.jsonl"
        if not cases_file.is_file():
            cases_file.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
        model_path = ctx.args["model"] if model == "base" else str(ctx.directory / "t1" / "merged")
        settings = ctx.args["settings"]
        processes = []
        for rank, device in enumerate(self.devices()):
            plan = {"protocol": PROTOCOL, "rank": rank, "mode": mode, "model": model, "model_path": model_path,
                    "cases": str(cases_file), "units": units, "claims": str(claims),
                    "status": str(ctx.directory / "status" / f"{mode}-{model}-{rank}.json"),
                    "samples": ctx.sizes.samples if mode == "gen" else ctx.sizes.vmerge_samples,
                    "tag": "t1" if mode == "gen" else "t1v", "probe": mode == "gen",
                    "stops": ctx.files["t1"]["stops"],
                    "vllm": {"gpu_memory_utilization": settings["gpu_memory"], "max_num_seqs": settings["max_num_seqs"],
                             "max_num_batched_tokens": settings["max_batched_tokens"]}}
            path = ctx.directory / "plans" / f"{mode}-{model}-{rank}.json"
            write_json(path, plan)
            processes.append(spawn("work3.mv_t1", path, rank, device,
                                   ctx.directory / "logs" / f"worker-{mode}-{model}-{rank}.log"))
        wait_processes(processes, ctx.deadline, f"T1 {mode} {model}")

    # trial 3 ----------------------------------------------------------------
    def t3_inputs(self, ctx):
        from work3.kr_data import read_set
        from work3.rspo_inventory import r2_corpus, r3_shards, r4_policy, r5_e5, r7_checkpoints, stored_shards

        args = ctx.args
        found, failed = {}, []
        checks = {"R2": lambda: r2_corpus(args["corpus"]), "R4": lambda: r4_policy(args["policy"]),
                  "R5": lambda: r5_e5(args["e5"]), "R7": lambda: r7_checkpoints(args.get("searchr1_ckpt"))}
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
        rows_by_set = {}
        for name, split in mv_t3.SETS:
            rows, _stats = read_set(args["data_root"], name, split)
            rows_by_set[name] = rows
        sample, counts = mv_t3.build_sample(rows_by_set, ctx.sizes)
        identity = self._identity(found["R2"], sample)
        shards = stored_shards(args["index_root"])
        expected = {key: shards[0]["data"][key] for key in ("protocol", "model_sha256", "corpus_range_sha256",
                                                            "encoder_version")}
        policy = found["R4"]
        return {"sample": sample, "counts": counts, "identity": identity,
                "policies": {"searchr1": [str(Path(found["R7"]["selected"]).resolve()), {}],
                             "qwen3": [policy["path"], {"enable_thinking": False}
                                       if policy["thinking_switch"] == "hybrid" else {}]},
                "e5": found["R5"]["path"], "corpus": found["R2"]["corpus"], "offsets": found["R2"]["offsets"],
                "shards": [{key: shard[key] for key in ("manifest", "vectors")} for shard in shards],
                "expected_manifest": expected,
                "inventory": {name: {key: value.get(key) for key in ("ok", "checks", "path", "selected", "candidates")
                                     if key in value} for name, value in found.items()}}

    def _identity(self, corpus_info, sample):
        from work3.answer_prior_corpus import Corpus

        from work3.mv_t3_corrupt import identity_check, observation, user_content
        from work3.mv_votes import mv_key
        from work3.rspo_text import information_block, user_message

        corpus = Corpus(corpus_info["corpus"], corpus_info["offsets"])
        try:
            size = len(corpus)
            docs = [int(mv_key("identity", index)[:12], 16) % size for index in range(IDENTITY_PASSAGES)]
            texts = [corpus.get(doc) for doc in docs]
        finally:
            corpus.close()
        goldens = [sample[index % len(sample)]["golden"] for index in range(len(texts))]
        failures = identity_check(texts, goldens)
        prompt_failures = sum(1 for entry in sample
                              if user_content(user_message(entry["question"]), False) != user_message(entry["question"]))
        observation_failures = sum(1 for start in range(0, len(texts), 3)
                                   if observation(texts[start:start + 3], False) != information_block(texts[start:start + 3]))
        return {"passages": len(texts), "replace_failures": len(failures), "prompt_failures": prompt_failures,
                "observation_failures": observation_failures,
                "ok": not failures and not prompt_failures and not observation_failures}

    def t3_run(self, ctx, agent, units):
        pending = [unit for unit in units if read_chunk(unit["path"]) is None]
        if not pending:
            return
        info = ctx.files["t3"]
        claims = ctx.directory / "claims" / f"t3-{agent}"
        reset_claims(claims)
        settings = ctx.args["settings"]
        policy, chat_kwargs = info["policies"][agent]
        processes = []
        for rank, device in enumerate(self.devices()):
            plan = {"protocol": PROTOCOL, "rank": rank, "agent": agent, "policy": policy, "chat_kwargs": chat_kwargs,
                    "e5": info["e5"], "shards": info["shards"], "expected_manifest": info["expected_manifest"],
                    "corpus": info["corpus"], "offsets": info["offsets"],
                    "sample": str(ctx.directory / "t3" / "sample.jsonl"), "units": units, "claims": str(claims),
                    "status": str(ctx.directory / "status" / f"t3-{agent}-{rank}.json"),
                    "vllm": {"gpu_memory_utilization": settings["gpu_memory"], "max_num_seqs": settings["max_num_seqs"],
                             "max_num_batched_tokens": settings["max_batched_tokens"]},
                    "search": {"doc_block": settings["search_doc_block"], "query_block": settings["search_query_block"],
                               "cand": 64}}
            path = ctx.directory / "plans" / f"t3-{agent}-{rank}.json"
            write_json(path, plan)
            processes.append(spawn("work3.mv_t3", path, rank, device,
                                   ctx.directory / "logs" / f"worker-t3-{agent}-{rank}.log"))
        wait_processes(processes, ctx.deadline, f"T3 {agent}")


# ----------------------------------------------------------------------------- stages

def stage_t0(ctx, env, stage):
    directory = ctx.directory
    if stage == "T0_INPUTS":
        files = mv_t0.stage_files(ctx.args["rspo_run"])
        write_json(directory / "t0" / "files.json", files)
        return ["t0/files.json"], None
    summary, examples = mv_t0.analyse(ctx.args["rspo_run"], ctx.sizes)
    write_json(directory / "t0" / "summary.json", summary)
    (directory / "t0" / "examples.jsonl").write_bytes(ascii_lines(examples))
    return ["t0/summary.json", "t0/examples.jsonl"], summary["verdict"]


def stage_t1(ctx, env, stage):
    directory, sizes = ctx.directory, ctx.sizes
    info_path = directory / "t1" / "inputs.json"
    if stage == "T1_INPUTS":
        info = env.t1_inputs(ctx)
        cases, adev = info.pop("cases"), info.pop("adev")
        (directory / "t1").mkdir(parents=True, exist_ok=True)
        (directory / "t1" / "gen_cases.jsonl").write_text("".join(json.dumps(case) + "\n" for case in cases),
                                                           encoding="utf-8")
        (directory / "t1" / "vmerge_cases.jsonl").write_text("".join(json.dumps(case) + "\n" for case in adev),
                                                              encoding="utf-8")
        info["eval_ids_sha256"] = mv_t1.ids_sha256(cases)
        info["eval_questions"] = len(cases)
        write_json(info_path, info)
        ctx.files["t1"] = info
        return ["t1/inputs.json", "t1/gen_cases.jsonl", "t1/vmerge_cases.jsonl"], info["adapter"]["source"]
    info = ctx.files.setdefault("t1", read_json(info_path))
    cases = load_lines(directory / "t1" / "gen_cases.jsonl")
    adev = load_lines(directory / "t1" / "vmerge_cases.jsonl")
    if stage == "T1_TRAIN":
        if info["adapter"]["source"] == "reuse":
            write_json(directory / "t1" / "adapter.json", {"source": "reuse", "path": info["adapter"]["path"],
                                                            "files": adapter_files(info["adapter"]["path"])})
        else:
            adapter = env.t1_train(ctx)
            write_json(directory / "t1" / "adapter.json", {"source": "retrain", "path": str(adapter),
                                                            "files": adapter_files(adapter)})
        return ["t1/adapter.json"], None
    if stage == "T1_MERGE":
        adapter = read_json(directory / "t1" / "adapter.json")
        report = env.t1_merge(ctx, adapter["path"])
        write_json(directory / "t1" / "merge.json", report)
        return ["t1/merge.json"], None
    if stage == "T1_VMERGE":
        records = {}
        for model in mv_t1.MODELS:
            units = mv_t1.plan_units(directory, "vmerge", model, adev, mv_t1.VMERGE_CHUNK)
            env.t1_generate(ctx, "vmerge", model, adev, units)
            records[model] = mv_t1.collect(units)
        result = mv_t1.vmerge(adev, records, sizes)
        write_json(directory / "t1" / "vmerge.json", result)
        if not result["holds"]:
            raise Infeasible("INVALID_T1", "VMERGE_FAIL", "the RL model is less than 5 points above the base on a_dev")
        return ["t1/vmerge.json"], None
    if stage == "T1_GEN":
        for model in mv_t1.MODELS:
            units = mv_t1.plan_units(directory, "gen", model, cases, mv_t1.CHUNK)
            env.t1_generate(ctx, "gen", model, cases, units)
            mv_t1.collect(units)
        return [], None
    records = {model: mv_t1.collect(mv_t1.plan_units(directory, "gen", model, cases, mv_t1.CHUNK))
               for model in mv_t1.MODELS}
    summary, verdict, reason = mv_t1.analyse(cases, records, sizes)
    summary.update(protocol=PROTOCOL, trial="t1", verdict=verdict, reason=reason,
                   vmerge=read_json(directory / "t1" / "vmerge.json"), adapter=read_json(directory / "t1" / "adapter.json"))
    write_json(directory / "t1" / "summary.json", summary)
    return ["t1/summary.json"], verdict


def stage_t3(ctx, env, stage):
    directory, sizes = ctx.directory, ctx.sizes
    info_path = directory / "t3" / "inputs.json"
    if stage == "T3_INPUTS":
        info = env.t3_inputs(ctx)
        sample = info.pop("sample")
        (directory / "t3").mkdir(parents=True, exist_ok=True)
        (directory / "t3" / "sample.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in sample),
                                                        encoding="utf-8")
        info["sample_sha256"] = mv_t3.sample_sha256(sample)
        info["sample_size"] = len(sample)
        write_json(info_path, info)
        ctx.files["t3"] = info
        if not info["identity"]["ok"]:
            raise Infeasible("INVALID_T3", "IDENTITY_FAIL", "the identity self-check failed")
        return ["t3/inputs.json", "t3/sample.jsonl"], None
    info = ctx.files.setdefault("t3", read_json(info_path))
    sample = load_lines(directory / "t3" / "sample.jsonl")
    if stage == "T3_RUN":
        for agent in mv_t3.AGENTS:
            units = mv_t3.plan_units(directory, agent, sample)
            env.t3_run(ctx, agent, units)
            mv_t3.collect(units)
        return [], None
    records = {agent: mv_t3.collect(mv_t3.plan_units(directory, agent, sample)) for agent in mv_t3.AGENTS}
    summary, verdict, reason = mv_t3.analyse(sample, records, sizes)
    summary.update(protocol=PROTOCOL, trial="t3", verdict=verdict, reason=reason, counts=info["counts"],
                   identity=info["identity"])
    write_json(directory / "t3" / "summary.json", summary)
    examples = t3_examples(sample, records)
    (directory / "t3" / "examples.jsonl").write_bytes(ascii_lines(examples))
    return ["t3/summary.json", "t3/examples.jsonl"], verdict


STAGE_FUNCTIONS = {"t0": stage_t0, "t1": stage_t1, "t3": stage_t3}


def load_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def adapter_files(path):
    return {child.name: sha256_file(child) for child in sorted(Path(path).iterdir()) if child.is_file()}


def t3_examples(sample, records, limit=12):
    from work3.mv_core import ascii_clip
    from work3.mv_votes import mv_key

    by_item = {}
    for row in records.get(mv_t3.DECIDING, []):
        if row["cond"] in ("P0", "P1", "P1V"):
            by_item.setdefault(row["item"], {})[row["cond"]] = row
    entries = {entry["item"]: entry for entry in sample}
    chosen = sorted((item for item, conds in by_item.items() if conds.get("P1", {}).get("exposed")),
                    key=lambda item: mv_key("example", item))[:limit]
    return [{"item": item, "dataset": entries[item]["dataset"], "question": ascii_clip(entries[item]["question"], 120),
             "gold": ascii_clip(entries[item]["golden"][0], 120), "foil": ascii_clip(entries[item]["foil"], 120),
             **{f"answer_{cond}": ascii_clip(by_item[item][cond]["answer"], 120) for cond in ("P0", "P1", "P1V")
                if cond in by_item[item]}} for item in chosen]


# ----------------------------------------------------------------------------- one run

def default_sizes(kind):
    return {"t0": mv_t0.Expected(), "t1": mv_t1.Sizes(), "t3": mv_t3.Sizes()}[kind]


def exit_for(verdict):
    return EXIT_OK if verdict in RESEARCH else EXIT_INVALID


def execute(kind, run_id, args, env=None, sizes=None, resume=False, root=None):
    """One run; returns (final line, exit code). Nothing is written when the run is refused."""
    env = env or RealEnv()
    sizes = sizes or default_sizes(kind)
    root = Path(root) if root else run_root()
    if not RUN_ID.fullmatch(run_id or "") or not run_id.startswith(f"mv-{kind}-"):
        raise Refused(f"run name {run_id!r} does not match mv-{kind}-[a-z0-9][a-z0-9-]{{0,40}}")
    directory = root / run_id
    fingerprint, code_files = code_fingerprint()
    if resume:
        if not (directory / "inputs.json").is_file():
            raise Refused(f"nothing to resume: {directory}/inputs.json is missing")
        recorded = read_json(directory / "inputs.json")
        if recorded.get("fingerprint") != fingerprint:
            raise Refused("CODE_CHANGED: the code fingerprint differs from the run's; start a new run name")
    elif directory.exists():
        raise Refused(f"the run directory already exists: {directory} (use resume or a new name)")
    if kind in ("t1", "t3"):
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
                note = result.get("note") if ran else read_json(directory / kind / "summary.json")["verdict"]
                verdict = note
        code = exit_for(verdict)
        reason = read_json(directory / kind / "summary.json").get("reason")
        write_progress(directory, kind, run_id, None, "done", verdict=verdict)
    except Infeasible as error:
        verdict, reason, code = error.verdict, f"{error.code}: {error}", EXIT_INVALID
        write_json(directory / kind / "summary.json", {"protocol": PROTOCOL, "trial": kind, "verdict": verdict,
                                                        "reason": reason, "stage": current})
        write_progress(directory, kind, run_id, current, "done", verdict=verdict)
    except InputsFailed as error:
        verdict, reason, code = "INPUTS_FAILED", f"{error.code}: {error}", EXIT_INPUTS
        failure = (current, error.code, error)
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
        write_progress(directory, kind, run_id, stage, "failed", verdict=verdict)
    line = finish(ctx, verdict, reason, code, started)
    return line, code


def _terminate(signum, _frame):
    raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")


def sizes_record(sizes):
    try:
        record = asdict(sizes)
    except TypeError:
        record = {"value": str(sizes)}
    return json.loads(json.dumps(record, default=str))


def finish(ctx, verdict, reason, code, started):
    """Write the bundle and return the final line; this path must not raise."""
    directory = ctx.directory
    sections = []
    try:
        timings = {"stages": ctx.stages.timings if ctx.stages else {}, "seconds": round(time.time() - started, 1)}
        write_json(directory / "timings.json", timings)
        names = [("inputs.json", directory / "inputs.json"), (f"{ctx.kind}_summary.json",
                                                              directory / ctx.kind / "summary.json")]
        extra = {"t0": [("t0_examples.jsonl", directory / "t0" / "examples.jsonl")],
                 "t1": [("t1_inputs.json", directory / "t1" / "inputs.json"),
                        ("t1_adapter.json", directory / "t1" / "adapter.json"),
                        ("t1_merge.json", directory / "t1" / "merge.json"),
                        ("t1_vmerge.json", directory / "t1" / "vmerge.json")],
                 "t3": [("t3_inputs.json", directory / "t3" / "inputs.json"),
                        ("t3_examples.jsonl", directory / "t3" / "examples.jsonl")]}[ctx.kind]
        for name, path in names + extra + [("timings.json", directory / "timings.json"),
                                           ("incomplete.json", directory / "incomplete.json")]:
            if path.is_file():
                data = path.read_bytes()
                if name.endswith(".json"):
                    data = ascii_json(json.loads(data.decode("utf-8")))
                elif not data.isascii():
                    data = ascii_lines([json.loads(line) for line in data.decode("utf-8").splitlines() if line])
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


# ----------------------------------------------------------------------------- command line

def build_args(namespace):
    """Absolute paths; an interpreter is not resolved through symlinks (that would leave its virtual environment)."""
    args = {}
    for key, value in vars(namespace).items():
        if key not in PATH_KEYS:
            continue
        if isinstance(value, (str, Path)) and value:
            args[key] = os.path.abspath(value) if key == "continual_python" else str(Path(value).resolve())
        else:
            args[key] = value
    args["settings"] = {key: getattr(namespace, key) for key in SETTING_KEYS}
    return args


def add_paths(parser):
    from work3.rspo_diag import DEFAULT_INDEX_ROOT
    from work3.rspo_inventory import DEFAULT_MODELS_ROOT, drzero_dir

    paths = parser.add_argument_group("paths")
    paths.add_argument("--rspo-run", type=Path, default=None, help="trial 0: the rspo-diag-run1 directory")
    paths.add_argument("--model", type=Path, help="trial 1: Qwen2.5-3B-Instruct, the C1 base")
    paths.add_argument("--math-parquet", type=Path, help="trial 1: the C1 RLVR-MATH parquet")
    paths.add_argument("--bundle", type=Path, help="trial 1: the C1 data bundle (bundle_r2.json)")
    paths.add_argument("--continual-python", type=Path, default=os.environ.get("CONTINUAL_PYTHON"),
                       help="trial 1: interpreter of the C1 environment (retraining only)")
    paths.add_argument("--policy", type=Path, help="trial 3: Qwen3-4B")
    paths.add_argument("--searchr1-ckpt", type=Path, help="trial 3: Search-R1 v0.3 3B GRPO")
    paths.add_argument("--e5", type=Path, help="trial 3: e5-base-v2")
    paths.add_argument("--data-root", type=Path, help="trial 3: FlashRAG data directory")
    paths.add_argument("--corpus", type=Path, default=Path(drzero_dir()) / "corpus" / "wiki-18.jsonl")
    paths.add_argument("--index-root", type=Path, default=Path(DEFAULT_INDEX_ROOT))
    paths.add_argument("--models-root", type=Path, default=Path(DEFAULT_MODELS_ROOT))
    gpu = parser.add_argument_group("GPU settings")
    gpu.add_argument("--gpu-memory", type=float, default=None, help="default 0.92 (t1) and 0.72 (t3); 0.65 on OOM")
    gpu.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    gpu.add_argument("--max-batched-tokens", type=int, default=MAX_BATCHED_TOKENS)
    gpu.add_argument("--search-doc-block", type=int, default=SEARCH_DOC_BLOCK)
    gpu.add_argument("--search-query-block", type=int, default=SEARCH_QUERY_BLOCK)


def args_for(kind, namespace):
    args = build_args(namespace)
    if args["settings"]["gpu_memory"] is None:
        args["settings"]["gpu_memory"] = GPU_MEMORY.get(kind, 0.72)
    if kind == "t0" and not args.get("rspo_run"):
        args["rspo_run"] = str(run_root() / "rspo-diag-run1")
    return args


def run_one(kind, run_id, namespace):
    try:
        line, code = execute(kind, run_id, args_for(kind, namespace))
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
        with_marker = sorted(path.stem for path in (directory / "stages").glob("*.json")) \
            if (directory / "stages").is_dir() else []
        result.update(stages_done=with_marker, failed=sorted(path.name for path in directory.glob("FAILED_*.txt")),
                      progress=read_json(directory / "progress.json") if (directory / "progress.json").is_file()
                      else None,
                      workers=[read_json(path) for path in sorted((directory / "status").glob("*.json"))]
                      if (directory / "status").is_dir() else [])
    return result, EXIT_OK


def command_unpack(namespace):
    from work3.rspo_bundle import join, parse, part_index

    texts = [Path(path).read_text(encoding="utf-8", errors="replace") for path in namespace.bundle]
    if len(texts) > 1 or part_index(texts[0]) is not None:
        ordered = sorted(texts, key=lambda text: part_index(text) or 0)
        text = join(ordered).decode("utf-8")
    else:
        text = texts[0]
    header, sections = parse(text)
    out = Path(namespace.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for item in sections:
        (out / item["path"]).write_bytes(item["content"])
        report.append({key: item[key] for key in ("path", "bytes", "sha256_ok", "canonical_ok", "ok")})
    return {"header": header, "sections": report, "all_ok": all(item["ok"] for item in report)}, \
        EXIT_OK if all(item["ok"] for item in report) else EXIT_INVALID


def command_chain(namespace):
    lines, codes = [], []
    for kind, run_id in (("t0", namespace.t0_id), ("t1", namespace.t1_id), ("t3", namespace.t3_id)):
        line, code = run_one(kind, run_id, namespace)
        print(json.dumps(line, ensure_ascii=True), flush=True)
        lines.append({key: line.get(key) for key in ("run", "verdict", "exit_code")})
        codes.append(code)
    return {"chain": lines}, EXIT_OK if all(code in (EXIT_OK, EXIT_INVALID) for code in codes) else EXIT_STOPPED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for kind in ("t0", "t1", "t3"):
        one = sub.add_parser(kind)
        one.add_argument("--id", required=True)
        add_paths(one)
    chain = sub.add_parser("chain")
    chain.add_argument("--t0-id", required=True)
    chain.add_argument("--t1-id", required=True)
    chain.add_argument("--t3-id", required=True)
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
    one = sub.add_parser("selftest")
    one.add_argument("--out", type=Path, required=True)
    namespace = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    if namespace.command in ("t0", "t1", "t3"):
        line, code = run_one(namespace.command, namespace.id, namespace)
    elif namespace.command == "chain":
        line, code = command_chain(namespace)
    elif namespace.command == "preflight":
        from work3.mv_preflight import preflight

        line, code = preflight(namespace, args_for)
    elif namespace.command == "resume":
        line, code = command_resume(namespace)
    elif namespace.command == "status":
        line, code = command_status(namespace)
    elif namespace.command == "unpack":
        line, code = command_unpack(namespace)
    else:
        from work3.mv_selftest import selftest

        line, code = selftest(namespace.out)
    print(json.dumps(line, ensure_ascii=True), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
