"""四张卡各驻留一个只读 Qwen2.5，按题分片。轻量小头由主进程仅在 CPU 拟合。"""

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache

from work3.neighbor_pilot import (FEATURE_DIM, HEADS, LETTERS, PAIR_HEADS, RATES, centered,
                                  layouts, prompt, require, winner)


@lru_cache(maxsize=1)
def load_reader(model, rank):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.device_count() == 4, "需恰好四张可见 GPU")
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(.92, rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    require(all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 4, "字母分词非独立单词元")
    require(tokenizer.pad_token_id is not None, "缺填充词元")
    reader = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    return tokenizer, reader, [x[0] for x in ids]


def render(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True)


def score(reader, sequences, pad, letters):
    # 因果掩码保证右填充不影响有效前缀。只投影各行末个真实位置。
    import torch

    width = max(map(len, sequences))
    cols = torch.tensor([len(x) - 1 for x in sequences], device="cuda")
    tokens = torch.tensor([x + [pad] * (width - len(x)) for x in sequences], device="cuda")
    with torch.inference_mode():
        hidden = reader.model(input_ids=tokens, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(sequences), device="cuda"), cols]
        logits = reader.lm_head(last)[:, letters].float()
        values = torch.log_softmax(logits, dim=-1)
        return (values - values.mean(dim=-1, keepdim=True)).tolist()


def collect_rank(model, rank, stage, items, path):
    import torch
    from work3.mix_gpu import length_batches

    start = time.monotonic()
    tok, reader, letters = load_reader(model, rank)
    torch.cuda.reset_peak_memory_stats()
    jobs = []
    for item in items:
        for perm in layouts(item["key"]):
            jobs.append((item["key"], perm, render(tok, prompt(item["context"], item["choices"], perm))))
    encoded = tok([job[2] for job in jobs], add_special_tokens=False)["input_ids"]
    lengths = list(map(len, encoded))
    require(len(lengths) == len(jobs) and 0 < min(lengths) <= max(lengths) <= 4096, "提示长度或条数异常")
    require(len({p.rsplit("\n", 1)[-1] for _, _, p in jobs}) == 1, "生成提示后缀不一致")
    for c, target in zip(LETTERS, letters):
        require(tok.encode(jobs[0][2] + c, add_special_tokens=False) == encoded[0] + [target], "字母边界合并")
    out = {item["key"]: {} for item in items}
    batches = length_batches(lengths, 131072)
    power, padded, nbatch = [], 0, 0
    power_error = None
    check = {"letter_ids": letters, "boundary": True, "max_error": 0., "flips": 0,
             "pairs": 0, "audit_tokens": 0}
    for ids in batches:
        for start_row in range(0, len(ids), 1024):
            batch = ids[start_row:start_row + 1024]
            sequences = [encoded[i] for i in batch]
            logits = score(reader, sequences, tok.pad_token_id, letters)
            require(len(logits) == len(batch), "读者漏打分")
            padded += len(batch) * max(map(len, sequences))
            nbatch += 1
            for index, values in zip(batch, logits):
                winner(values)
                key, perm, _ = jobs[index]
                out[key][perm] = values
            if stage == "fit" and nbatch == 1:
                for index in batch[:4]:
                    key, perm, _ = jobs[index]
                    single = score(reader, [encoded[index]], tok.pad_token_id, letters)[0]
                    batched = out[key][perm]
                    error = max(abs(a - b) for a, b in zip(single, batched))
                    check["max_error"] = max(check["max_error"], error)
                    check["flips"] += int(winner(centered(perm, single)) != winner(centered(perm, batched)))
                    check["pairs"] += 1
                    check["audit_tokens"] += lengths[index]
                require(check["max_error"] <= .5, "批量与逐条中心分数偏差超过 0.5")
            if power_error is None:
                try:
                    power.append(float(torch.cuda.power_draw(rank)) / 1000)
                except Exception as exc:
                    # 可选 NVML 读数，不用它判断推理是否成功。
                    power_error = type(exc).__name__

    with path.open("x", encoding="ascii") as stream:
        for key, results in out.items():
            stream.write(json.dumps([key, list(results.items())], allow_nan=False) + "\n")
    seconds = time.monotonic() - start
    return {"rank": rank, "device": torch.cuda.get_device_name(rank), "check": check, "n": len(out),
            "distinct": len(jobs), "tokens": sum(lengths), "padded": padded, "batches": nbatch,
            "peak_bytes": torch.cuda.max_memory_allocated(), "seconds": seconds, "retries": 0,
            "tokens_per_second": sum(lengths) / seconds, "power_samples": len(power),
            "watts": sum(power) / len(power) if power else None, "power_error": power_error,
            "audit_tokens": check["audit_tokens"]}


class Readers(ExitStack):
    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.path = path
        self.pools = [self.enter_context(ProcessPoolExecutor(max_workers=1,
                      mp_context=multiprocessing.get_context("spawn"))) for _ in range(4)]

    def collect(self, stage, items):
        # 每个进程只接收题面，读者复用到裁决结束。
        paths = [self.path / f"{stage}-{i}.jsonl" for i in range(4)]
        parts = [items[i::4] for i in range(4)]
        futures = [pool.submit(collect_rank, self.model, i, stage, parts[i], paths[i])
                   for i, pool in enumerate(self.pools)]
        costs = [future.result() for future in futures]
        results = {}
        for i, path in enumerate(paths):
            with path.open(encoding="ascii") as stream:
                for expected in parts[i]:
                    key, entries = json.loads(stream.readline())
                    require(key == expected["key"] and key not in results, "跨卡题键重复或顺序错误")
                    results[key] = {tuple(p): row for p, row in entries}
                    require(len(entries) == len(results[key]), "重复物理前向")
                require(not stream.readline(), "多余题键")
        return results, costs


def tensors(xs, head):
    import torch

    return (torch.tensor([x[head] for x in xs], dtype=torch.float32),
            torch.tensor([x["means"] for x in xs], dtype=torch.float32))


def classify(model, head, x, means):
    result = model(x).squeeze(-1)
    if head in PAIR_HEADS:
        return means + ((result - result.transpose(1, 2)) / 2).sum(dim=2) / 3
    return result.mean(dim=2)


def fit_heads(xs, labels, seed, path):
    import torch
    from torch import nn

    torch.set_num_threads(4)
    y = torch.tensor(labels, dtype=torch.long)
    models = {}
    for head in HEADS:
        x, means = tensors(xs, head)
        models[head] = []
        for lr in RATES:
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.ReLU(), nn.Linear(64, 1))
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
            for _ in range(10):
                for batch in torch.randperm(len(xs)).split(128):
                    loss = nn.functional.cross_entropy(classify(model, head, x[batch], means[batch]), y[batch])
                    require(torch.isfinite(loss).item(), "非有限交叉熵")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            models[head].append(model.eval().requires_grad_(False))
    torch.save({h: [m.state_dict() for m in pair] for h, pair in models.items()}, path)
    return models


def predict_heads(models, xs):
    import torch

    result = [{} for _ in xs]
    with torch.inference_mode():
        for head, candidates in models.items():
            scores = tensors(xs, head)
            for model in candidates:
                logits = classify(model, head, *scores).tolist()
                for record, row in zip(result, logits):
                    record.setdefault(head, []).append(winner(row))
    return result
