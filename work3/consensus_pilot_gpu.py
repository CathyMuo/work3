"""四个隔离的 vLLM 进程，每卡按题分配。输出和原始异常均留在运行目录。"""

import gzip
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from work3.consensus_pilot_rank import CAP, K
from work3.pilot_common import SEEDS, digest, fingerprint

ENGINE = dict(dtype="bfloat16", max_model_len=4096, tensor_parallel_size=1, gpu_memory_utilization=.92,
              max_num_seqs=1024, max_num_batched_tokens=131072, enable_prefix_caching=True,
              generation_config="vllm", seed=122808, trust_remote_code=False)
SAMPLING = dict(n=1, temperature=.8, top_p=.95, top_k=-1, max_tokens=CAP, logprobs=1,
                skip_special_tokens=True, repetition_penalty=1.)
SHARD_BATCH = 64


def sample_seed(key, seed, i):
    return int(digest(f"consensus.v1|{key}|{seed}|{i}")[:15], 16)


def checked_output(out, prompt):
    if list(out.prompt_token_ids) != prompt or len(out.outputs) != 1 or not out.finished:
        raise ValueError("请求错位或生成未完成")
    choice = out.outputs[0]
    n = len(choice.token_ids)
    if (not 1 <= n <= CAP or not choice.logprobs or len(choice.logprobs) != n
            or choice.finish_reason not in ("length", "stop") or not isinstance(choice.text, str)):
        raise ValueError("生成长度、停止原因或概率不完整")
    logs = [float(entries[tid].logprob) for tid, entries in zip(choice.token_ids, choice.logprobs)]
    if any(not math.isfinite(p) or p > 1e-5 for p in logs):
        raise ValueError("非有限或非法词元对数概率")
    return dict(text=choice.text, token_ids=list(choice.token_ids), logprobs=logs, length=n,
                logprob=math.fsum(logs) / n, finish=choice.finish_reason, stop=choice.stop_reason)


def generate(engine, sampling, rows, ids, stop, stream):
    requests = [(row["key"], seed, number) for row in rows for seed in SEEDS for number in range(K)]
    prompts = [{"prompt_token_ids": ids[key]} for key, _, _ in requests]
    params = [sampling(**SAMPLING, stop_token_ids=stop, seed=sample_seed(*r)) for r in requests]
    outputs = engine.generate(prompts, sampling_params=params, use_tqdm=False)
    if len(outputs) != len(requests) or len({v.request_id for v in outputs}) != len(requests):
        raise ValueError("批次漏采或重复返回")
    generated = 0
    for (key, seed, i), out in zip(requests, outputs):
        result = checked_output(out, ids[key])
        result.update(key=key, seed=seed, sample=i, sample_seed=sample_seed(key, seed, i),
                      request_id=str(out.request_id), input_tokens=len(ids[key]))
        stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        generated += result["length"]
    return generated


def preflight(engine, sampling, prompts, stop):
    params = sampling(n=1, temperature=0., max_tokens=8, stop_token_ids=stop, logprobs=1)
    batch = engine.generate([{"prompt_token_ids": p} for p in prompts], sampling_params=params, use_tqdm=False)
    single = engine.generate([{"prompt_token_ids": prompts[0]}], sampling_params=params, use_tqdm=False)
    if len(batch) != len(prompts) or len(single) != 1:
        raise ValueError("四卡预检批次长度异常")
    full = [checked_output(out, prompt) for out, prompt in zip(batch, prompts)]
    one = checked_output(single[0], prompts[0])
    if full[0]["token_ids"] != one["token_ids"]:
        raise ValueError("预检单题和批量贪心不一致")
    return {"single_batch_equal": True, "input_tokens": sum(map(len, prompts)) + len(prompts[0]),
            "generated": sum(v["length"] for v in full) + one["length"]}


def worker(path):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = time.monotonic()
    plan = json.loads(path.read_text(encoding="utf-8"))
    model, rows = plan["model"], plan["rows"]
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("每个采样进程须只见一张支持 BF16 的卡")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True, trust_remote_code=False)

    def prompt(text):
        content = text + "\n\nSolve step by step and put only the exact final answer in \\boxed{}."
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                               add_generation_prompt=True)
        if not 1 <= len(tokens) <= ENGINE["max_model_len"] - CAP:
            raise ValueError("题面加模板超出固定输入预算")
        return list(tokens)

    ids = {row["key"]: prompt(row["text"]) for row in rows}
    stops = json.loads((Path(model) / "generation_config.json").read_text())["eos_token_id"]
    stops = [stops] if type(stops) is int else stops
    if (not stops or tokenizer.eos_token_id != 151645 or tokenizer.eos_token_id not in stops
            or any(type(t) is not int or not 0 <= t < len(tokenizer) for t in stops)):
        raise ValueError("停止符无效")
    engine = LLM(model=model, tokenizer=model, **ENGINE)
    check = preflight(engine, SamplingParams, [prompt(q) for q in plan["check"]], stops)
    start_generation = time.monotonic()
    total = 0
    with gzip.open(path.with_suffix(".jsonl.gz"), "xt", encoding="utf-8", compresslevel=1) as stream:
        for index in range(0, len(rows), SHARD_BATCH):
            total += generate(engine, SamplingParams, rows[index:index + SHARD_BATCH], ids, stops, stream)
            stream.flush()
            print(json.dumps({"questions": min(index + SHARD_BATCH, len(rows)), "tokens": total}), flush=True)
    report = dict(check=check, gpu=torch.cuda.get_device_name(), questions=len(rows),
                  input_tokens=sum(map(len, ids.values())) * K * len(SEEDS), generated=total,
                  elapsed_s=time.monotonic() - started, decoding_s=time.monotonic() - start_generation,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    path.with_suffix(".report.json").write_text(json.dumps(report), encoding="ascii")


def read_shard(path, keys, results):
    expected = {(k, seed, i) for k in keys for seed in SEEDS for i in range(K)}
    n = total = inputs = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            key, seed, i = sample["key"], sample["seed"], sample["sample"]
            if (key, seed, i) not in expected or sample["sample_seed"] != sample_seed(key, seed, i):
                raise ValueError("重复、跨卡或错种子采样")
            expected.remove((key, seed, i))
            if (not 1 <= sample["length"] <= CAP or sample["finish"] not in ("length", "stop")
                    or len(sample["token_ids"]) != sample["length"] or len(sample["logprobs"]) != sample["length"]
                    or any(not math.isfinite(p) or p > 1e-5 for p in sample["logprobs"])
                    or sample["logprob"] != math.fsum(sample["logprobs"]) / sample["length"]):
                raise ValueError("逐词元核对失败")
            results[key, seed][i] = {name: sample[name] for name in ("text", "length", "logprob", "finish")}
            total += sample["length"]
            inputs += sample["input_tokens"]
            n += 1
    if expected:
        raise ValueError(f"缺 {len(expected)} 解")
    return n, total, inputs


def stop_workers(processes):
    # 每个进程均独占本次创建的会话，出错时连同其 vLLM 子进程清理。
    def terminate_group(proc, sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    for proc in processes:
        terminate_group(proc, signal.SIGTERM)
    for proc in processes:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            terminate_group(proc, signal.SIGKILL)
            proc.wait()
        terminate_group(proc, signal.SIGKILL)


def collect(run, stage, model, rows, check):
    """保持拟合题预检与主采样分离，两阶段都用拟合题预检。"""
    devices = [device.strip() for device in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")]
    if len(devices) != 4 or len(set(devices)) != 4 or not all(devices):
        raise ValueError("须恰好四张可见设备")
    results = {(row["key"], seed): [None] * K for row in rows for seed in SEEDS}
    if len(results) != len(rows) * len(SEEDS):
        raise ValueError("采样题键重复")
    run.stage(stage + "_generate", questions=len(rows), samples=len(results) * K)
    worker_entry = Path(__file__).resolve()
    started, processes, paths = time.monotonic(), [], []
    try:
        for rank, device in enumerate(devices):
            path = run.path / f"{stage}-{rank}.json"
            paths.append(path)
            plan = dict(model=str(model.resolve(strict=True)), check=[r["text"] for r in check[rank::4][:2]],
                        rows=[dict(key=row["key"], text=row["text"]) for row in rows[rank::4]])
            path.write_text(json.dumps(plan), encoding="ascii")
            with path.with_suffix(".log").open("xb") as log:
                processes.append(subprocess.Popen([sys.executable, str(worker_entry), str(path)],
                                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        heartbeat = time.monotonic()
        while True:
            status = [p.poll() for p in processes]
            if any(code not in (0, None) for code in status):
                raise RuntimeError(f"四卡采样失败，退出码 {status}")
            if all(code == 0 for code in status):
                break
            if time.monotonic() - heartbeat >= 60:
                run.stage(stage + "_sampling", active_ranks=status.count(None))
                heartbeat = time.monotonic()
            time.sleep(1)
    except BaseException:
        stop_workers(processes)
        raise
    finally:
        run.write(stage + "_logs", {p.stem: fingerprint(p.with_suffix(".log")) for p in paths
                                    if p.with_suffix(".log").exists()})
    cost = {"generation_wall_s": time.monotonic() - started, "ranks": [], "retries": 0}
    for rank, path in enumerate(paths):
        shard = path.with_suffix(".jsonl.gz")
        report = json.loads(path.with_suffix(".report.json").read_text())
        keys = [r["key"] for r in rows[rank::4]]
        n, total, inputs = read_shard(shard, keys, results)
        if (report["questions"] != len(keys) or total != report["generated"]
                or inputs != report["input_tokens"] or not report["check"]["single_batch_equal"]):
            raise ValueError("分卡题数、预检、成本不一致")
        cost["ranks"].append(dict(report, rank=rank, samples=n, shard=fingerprint(shard)))
    cost["tokens_per_s"] = sum(r["generated"] for r in cost["ranks"]) / cost["generation_wall_s"]
    run.stage(stage + "_collected", questions=len(rows), samples=len(results) * K)
    return results, cost


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
