"""四卡按题查原始 FlatIP、按模型分训练任务、按题读取短答。重依赖仅在运行时导入。"""
from array import array
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import multiprocessing
import os
import time

from work3 import dgr_qta, mix_text
from work3.answer_prior_text import tokens
from work3.exchange_pilot_data import require
from work3.pilot_common import SEEDS, digest, fingerprint, norm

K = 20
BLOCK = 2_000_000
BATCH = 4096
RATES = (.001, .003)
HEADS = ("exchange", "direct_hit", "direct_delta", "no_rest")
BASELINES = ("list_mmr", "direct_hit", "direct_delta", "no_rest", "e5", "keep")


def launch(worker, jobs):
    require(len(jobs) == 4, "需四份任务")
    context = multiprocessing.get_context("spawn")
    # 独立进程池每个只服务一个物理卡槽，隔离 CUDA、vLLM 和训练器生命周期。
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=context)) for _ in jobs]
        futures = [pools[rank].submit(worker, rank, *job) for rank, job in enumerate(jobs)]
        return [f.result() for f in futures]


def device(rank):
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    require(len(cards) == len(set(cards)) == 4, "需要四张不同的可见卡")
    os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    import torch
    require(torch.cuda.device_count() == 1, "分卡失败")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    return torch


def corpus_offsets(path, out):
    offsets = array("Q", [0])
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            h.update(line)
            offsets.append(offsets[-1] + len(line))
    require(len(offsets) == dgr_qta.INDEX_SHAPE[0] + 1, "wiki-18 行数不匹配")
    with (out / "wiki.offsets").open("xb") as stream:
        offsets.tofile(stream)
    return {"bytes": offsets[-1], "sha256": h.hexdigest()}


def search(torch, bank, query):
    """原始 fp32 分块穷举。边界同分时取行号最小的候选，块间完全稳定合并。"""
    import numpy as np
    values, ids = [], []
    for start in range(0, len(bank), BLOCK):
        shard = torch.tensor(np.asarray(bank[start:start + BLOCK]), device="cuda")
        require(torch.isfinite(shard).all().item(), "索引非有限")
        partial = []
        for batch in query.split(BATCH):
            scores = batch @ shard.T
            top, idx = scores.topk(K + 1, sorted=True)
            for row in (top[:, K] == top[:, K - 1]).nonzero().flatten().tolist():
                threshold = top[row, K - 1]
                above = torch.where(scores[row] > threshold)[0]
                tie = torch.where(scores[row] == threshold)[0]
                pick = torch.cat((above, tie[:K - len(above)]))
                idx[row, :K], top[row, :K] = pick, scores[row, pick]
            partial.append((top[:, :K].cpu().numpy(), idx[:, :K].cpu().numpy() + start))
            del scores
        values.append(np.concatenate([v for v, _ in partial]))
        ids.append(np.concatenate([i for _, i in partial]))
        del shard
    values, ids = np.concatenate(values, axis=1), np.concatenate(ids, axis=1)
    order = np.lexsort((ids, -values), axis=1)[:, :K]
    return np.take_along_axis(ids, order, 1), np.take_along_axis(values, order, 1)


def overlap(left, right):
    return len(left & right) / max(1, len(left | right))


def visible(row, tok):
    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    def decode(ids):
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    title, body = mix_text.visible_part(row, encode, decode)
    if title:
        title = decode(encode(title)[:32]).rstrip("\ufffd")
    require("<|" not in mix_text.visible_text((title, body)), "语料含对话控制标记")
    return title, body


def passage_features(torch, q, d, aux, title):
    q = q.unsqueeze(1)
    x = torch.cat((q * d * 768, (q - d).abs() * math.sqrt(768), aux), dim=-1)
    return x, d @ d.transpose(1, 2), title


def retrieve(rank, args, out, stage, items):
    torch = device(rank)
    import numpy as np
    from transformers import AutoTokenizer
    from work3.dgr_qta_gpu import flat, tower, embed

    started = time.monotonic()
    bank = flat(args.index)
    tok, encoder = tower(args.e5)
    reader = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    questions = [q for _, q in items]
    with torch.inference_mode():
        query = torch.cat([embed(tok, encoder, questions[i:i + 512]) for i in range(0, len(items), 512)])
        check = (query[:1] - embed(tok, encoder, questions[:1])).abs().max().item()
        require(check < .0001 and torch.isfinite(query).all().item(), "E5 单条或批量核验失败")
        ids, scores = search(torch, bank, query)
    require(np.isfinite(scores).all() and ids.shape == (len(items), K), "检索分数或行数异常")
    vectors = np.asarray(bank[ids], dtype=np.float32)
    q = query.cpu().numpy()
    require(np.allclose((q[:, None] * vectors).sum(-1), scores, atol=1e-5), "索引内积不符")
    offsets = np.memmap(out / "wiki.offsets", mode="r", dtype=np.uint64)
    data, checks, features, titles = [], [], [], []
    with args.corpus.open("rb") as stream:
        for i, (key, question) in enumerate(items):
            qwords, parts, extra, labels, raw, names = set(tokens(question)), [], [], [], [], []
            for j, doc in enumerate(ids[i].tolist()):
                stream.seek(int(offsets[doc]))
                record = json.loads(stream.read(int(offsets[doc + 1] - offsets[doc])))
                content = record["contents"]
                require(isinstance(content, str) and content.strip(), "空语料")
                part = visible(content, reader)
                if j == 0 and i < 8:
                    checks.append(content)
                title = norm(part[0] or "")
                labels.append(title)
                extra.append([float(scores[i, j]), 1 / (1 + j),
                              overlap(qwords, set(tokens(mix_text.visible_text(part)))),
                              overlap(qwords, set(tokens(title)))])
                parts.append(part)
                names.append(str(record["id"]))
                raw.append(content)
            require(len(set(names)) == K, "前二十段编号重复")
            features.append(extra)
            titles.append([[int(a == b and bool(a)) for b in labels] for a in labels])
            data.append(dict(key=key, question=question, ids=ids[i].tolist(), names=names, parts=parts, full=raw))
    with torch.inference_mode():
        parity = (embed(tok, encoder, checks, False) * query[:len(checks)]).sum(-1)
    error = float(np.max(np.abs(parity.cpu().numpy() - scores[:len(checks), 0])))
    require(error <= .001, "语料、E5 和向量未对齐")
    base = out / f"{stage}-{rank}"
    np.savez(base.with_suffix(".npz"), q=q, d=vectors, aux=np.asarray(features, dtype=np.float32),
             title=np.asarray(titles, dtype=np.uint8), keys=[x[0] for x in items])
    with base.with_suffix(".jsonl").open("x", encoding="utf8") as stream:
        for row in data:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    seconds = time.monotonic() - started
    return {"rank": rank, "questions": len(items), "seconds": seconds, "qps": len(items) / seconds,
            "peak_bytes": torch.cuda.max_memory_allocated(), "parity": error, "batch_max_error": check,
            "shards": [fingerprint(base.with_suffix(s)) for s in (".jsonl", ".npz")]}


def features(torch, out, stage, keys):
    import numpy as np
    keys_found, fields = [], {k: [] for k in ("q", "d", "aux", "title")}
    for rank in range(4):
        with np.load(out / f"{stage}-{rank}.npz", allow_pickle=False) as data:
            keys_found.extend(data["keys"].tolist())
            for name in fields:
                fields[name].append(data[name])
    mapping = {key: i for i, key in enumerate(keys_found)}
    require(len(mapping) == len(keys_found) == len(keys), "各卡题键重叠或缺失")
    order = [mapping[key] for key in keys]
    q, d, aux, title = (torch.tensor(np.concatenate(fields[k])[order], device="cuda", dtype=torch.float32)
                        for k in fields)
    return passage_features(torch, q, d, aux, title)


def network(torch, width, outputs):
    nn = torch.nn
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, outputs)).cuda()


def optimize(torch, model, indices, objective, seed, rate):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    for _ in range(10):
        order = indices[torch.randperm(len(indices), generator=generator, device="cuda")]
        for select in order.split(128):
            opt.zero_grad(set_to_none=True)
            loss = objective(select)
            loss.backward()
            opt.step()
        require(torch.isfinite(loss).item() and all(torch.isfinite(p).all().item() for p in model.parameters()),
                "小头训练出现非有限值")
    return model.eval()


def point_model(torch, x, y, indices, seed, rate, listing=False):
    torch.manual_seed(seed)
    model = network(torch, x.size(-1), 1)

    def loss(ids):
        logits, gold = model(x[ids]).squeeze(-1), y[ids]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, gold, reduction="none").mean(1)
        if listing:
            weights = gold / gold.sum(1, keepdim=True).clamp_min(1)
            bce = bce - (weights * logits.log_softmax(1)).sum(1)
        return bce.mean()

    return optimize(torch, model, indices, loss, seed, rate)


def point_output(point, x):
    emb = point[:2](x)
    return emb, point[2](emb).squeeze(-1)


def swaps(torch, emb, logits, sim, title):
    """顺序为每个 i 的 15 个 j，末尾为 5 个 i=j 的保留表示。全程不接收标签。"""
    n = len(emb)
    batch = torch.arange(n, device="cuda")[:, None]
    order = logits.argsort(dim=1, descending=True, stable=True)
    initial, outside = order[:, :5], order[:, 5:]
    left = torch.cat((initial.repeat_interleave(15, 1), initial), 1)
    right = torch.cat((outside.repeat(1, 5), initial), 1)
    rest = initial[:, None, :].expand(-1, 80, -1)
    rest = rest[rest != left.unsqueeze(-1)].reshape(n, 80, 4)
    r = emb[batch[:, :, None], rest]
    context = torch.cat((r.mean(2), r.amax(2)), -1)

    def candidate(doc):
        index = batch[:, :, None], doc[:, :, None], rest
        return torch.cat((emb[batch, doc], logits[batch, doc, None], sim[index].amax(2, keepdim=True),
                          title[index].sum(2, keepdim=True)), -1)

    return candidate(left), candidate(right), context, initial, left, right, rest


def head_logits(torch, model, name, inputs):
    a, b, r = inputs
    if name == "no_rest":
        a, b, r = a.clone(), b.clone(), torch.zeros_like(r)
        a[..., -2:] = b[..., -2:] = 0.
    ab = model(torch.cat((a, b, r), -1))
    if name == "direct_hit":
        return ab
    ba = model(torch.cat((b, a, r), -1))
    return .5 * (ab + ba[..., [0, 2, 1, 3]])


def targets(torch, y, action):
    _, _, _, _, left, right, rest = action
    batch = torch.arange(len(y), device="cuda")[:, None]
    miss = y[batch[:, :, None], rest].sum(-1) == 0
    gain = (y[batch, right] - y[batch, left]) * miss
    classes = (gain == 1).long() + 2 * (gain == -1).long()
    hit = (~miss).float().maximum(y[batch, right])
    return miss, classes, hit


def train_head(torch, name, action, y, seed, rate):
    torch.manual_seed(seed)
    model = network(torch, sum(x.size(-1) for x in action[:3]), 4)
    miss, classes, hit = targets(torch, y, action)
    require(miss[:, :75].any().item() and (classes != 0).any().item(), "拟合区无可学习条件样本")
    ce = torch.nn.functional.cross_entropy
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def objective(ids):
        scores = head_logits(torch, model, name, [v[ids] for v in action[:3]])
        if name == "direct_hit":
            keep = scores[:, 75:, 0].mean(1, keepdim=True)
            return bce(torch.cat((scores[:, :75, 0], keep), 1), hit[ids, :76])
        scores = scores[:, :75]
        loss = ce(scores[:, :, 1:].transpose(1, 2), classes[ids, :75], reduction="none")
        if name == "direct_delta":
            return loss.mean()
        mask = miss[ids, :75].float()
        return bce(scores[:, :, 0], mask) + ((loss * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()

    return optimize(torch, model, torch.arange(len(y), device="cuda"), objective, seed, rate)


def fit(rank, out, keys, labels):
    """三卡各负责一种子交叉拟合和交换头，第四卡训练全部列表对照。"""
    torch = device(rank)
    start = time.monotonic()
    x, sim, title = features(torch, out, "fit", keys)
    y = torch.tensor(labels, device="cuda", dtype=torch.float32)
    idx = torch.arange(len(x), device="cuda")
    saved = {}

    def save(model, name):
        path = out / (name + ".pt")
        torch.save(model.state_dict(), path)
        saved[name] = fingerprint(path)

    stats = {"rank": rank, "n": len(keys), "zero_hit": int((y.sum(1) == 0).sum().item())}
    if rank == 3:
        for seed in SEEDS:
            for g, rate in enumerate(RATES):
                save(point_model(torch, x, y, idx, seed, rate, True), f"list-{seed}-{g}")
    else:
        seed = SEEDS[rank]
        folds = torch.tensor([int(digest("fold|" + k), 16) % 5 for k in keys], device="cuda")
        emb = torch.empty(len(x), K, 64, device="cuda")
        logits = torch.empty_like(y)
        for fold in range(5):
            test = idx[folds == fold]
            require(len(test), "交叉折为空")
            point = point_model(torch, x, y, idx[folds != fold], seed, RATES[0])
            with torch.no_grad():
                emb[test], logits[test] = point_output(point, x[test])
        save(point_model(torch, x, y, idx, seed, RATES[0]), f"point-{seed}")
        action = swaps(torch, emb, logits, sim, title)
        miss, classes, _ = targets(torch, y, action)
        stats["oof"] = []
        for fold in range(5):
            mask = folds == fold
            count = int(miss[mask, :75].sum().item())
            require(count > 0, "交叉折无条件样本")
            stats["oof"].append({"n": int(mask.sum().item()), "eligible": count,
                                 "changes": int((classes[mask, :75] > 0).sum().item())})
        for name in HEADS:
            for g, rate in enumerate(RATES):
                save(train_head(torch, name, action, y, seed, rate), f"{name}-{seed}-{g}")
    stats.update(seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(), models=saved)
    return stats


def mmr(torch, relevance, sim, weight):
    selected = []
    redundancy = torch.zeros_like(relevance)
    used = torch.zeros_like(relevance, dtype=torch.bool)
    for _ in range(5):
        value = weight * relevance.sigmoid() - (1 - weight) * redundancy
        winner = value.masked_fill(used, -math.inf).argmax(1)
        selected.append(winner)
        used.scatter_(1, winner[:, None], True)
        next_sim = sim[torch.arange(len(sim), device="cuda"), winner]
        redundancy = next_sim if len(selected) == 1 else redundancy.maximum(next_sim)
    return torch.stack(selected, 1).tolist()


def choose_action(initial, ranking, values, probabilities):
    """按 75 个替换相对保留的分差作决定，零分保留，等正分取首。"""
    require(len(values) == 75 and all(map(math.isfinite, values)), "动作数或分值异常")
    best = max(range(75), key=values.__getitem__)
    drop, add = initial[best // 15], ranking[5 + best % 15]
    chosen = list(initial)
    if values[best] > 0:
        chosen[best // 15] = add
        chosen.sort(key=ranking.index)
    result = {"docs": chosen, "best": [drop, add], "delta": values[best]}
    if probabilities:
        result.update(zip(("p_miss", "p_gain", "p_loss"), probabilities[best]))
    return result


def predict_seed(torch, x, sim, title, seed, grid, load):
    point = load(f"point-{seed}", x.size(-1), 1)
    emb, logits = point_output(point, x)
    require(torch.isfinite(logits).all().item(), "非有限相关度")
    ranking = logits.argsort(dim=1, descending=True, stable=True).tolist()
    action = swaps(torch, emb, logits, sim, title)
    width = sum(v.size(-1) for v in action[:3])
    result = [{"e5": {"docs": list(range(5))}, "keep": {"docs": order[:5]}} for order in ranking]
    for g, weight in enumerate((.7, .9)):
        if grid is None or grid["list_mmr"] == g:
            model = load(f"list-{seed}-{g}", x.size(-1), 1)
            rel = model(x).squeeze(-1)
            require(torch.isfinite(rel).all().item(), "列表头分值异常")
            for row, docs in zip(result, mmr(torch, rel, sim, weight)):
                row[f"list_mmr-{g}"] = {"docs": docs}
        for name in HEADS:
            if grid is not None and grid[name] != g:
                continue
            model = load(f"{name}-{seed}-{g}", width, 4)
            scores = head_logits(torch, model, name, action[:3])
            require(torch.isfinite(scores).all().item(), "交换头分值异常")
            if name == "direct_hit":
                delta = scores[:, :75, 0].sigmoid() - scores[:, 75:, 0].mean(1, keepdim=True).sigmoid()
                probs = [None] * len(x)
            else:
                pg, pl = scores[:, :75, 1:].softmax(2)[:, :, 1:].unbind(2)
                pm = torch.ones_like(pg) if name == "direct_delta" else scores[:, :75, 0].sigmoid()
                delta = pm * (pg - pl)
                probs = torch.stack((pm, pg, pl), -1).tolist() if name == "exchange" else [None] * len(x)
            for row, order, values, p in zip(result, ranking, delta.tolist(), probs):
                row[f"{name}-{g}"] = choose_action(order[:5], order, values, p)
    return result


def predict(rank, out, stage, keys, grid):
    torch = device(rank)
    start = time.monotonic()

    def load(name, width, outputs):
        model = network(torch, width, outputs)
        model.load_state_dict(torch.load(out / (name + ".pt"), map_location="cuda", weights_only=True))
        return model.eval()

    # 各卡只推理本卡题，训练与预测均不读取该区标签。
    with torch.inference_mode():
        import numpy as np
        with np.load(out / f"{stage}-{rank}.npz", allow_pickle=False) as data:
            require(data["keys"].tolist() == keys, "分片顺序错误")
            q, d, aux, title = (torch.tensor(data[k], device="cuda", dtype=torch.float32)
                                for k in ("q", "d", "aux", "title"))
        x, sim, title = passage_features(torch, q, d, aux, title)
        result = {seed: predict_seed(torch, x, sim, title, seed, grid, load) for seed in SEEDS}
    stats = {"n": len(keys), "rank": rank, "seconds": time.monotonic() - start,
             "peak_bytes": torch.cuda.max_memory_allocated()}
    return dict(zip(keys, zip(*(result[seed] for seed in SEEDS)))), stats


def read_answers(rank, model, out, tasks):
    torch = device(rank)
    from vllm import LLM, SamplingParams

    start = time.monotonic()
    reader = LLM(model=str(model), tokenizer=str(model), trust_remote_code=False, dtype="bfloat16",
                 tensor_parallel_size=1, gpu_memory_utilization=.92, max_num_seqs=1024,
                 max_num_batched_tokens=131072, max_model_len=4096, seed=17)
    with (out / f"fit-{rank}.jsonl").open(encoding="utf8") as stream:
        checks = [json.loads(next(stream)) for _ in range(2)]
    prompts = [mix_text.chat_prompt(r["parts"][:5], r["question"]) for r in checks]
    check_params = SamplingParams(temperature=0., top_p=1., max_tokens=8, n=1)
    batch = reader.generate(prompts, check_params, use_tqdm=False)
    single = reader.generate(prompts[:1], check_params, use_tqdm=False)
    require(len(batch) == 2 and len(single) == 1 and all(
        result.finished and len(result.outputs) == 1 and 1 <= len(result.outputs[0].token_ids) <= 8
        for result in batch + single) and batch[0].outputs[0].token_ids == single[0].outputs[0].token_ids,
            "读者贪心单条与批量不一致")
    audit_tokens = sum(len(r.prompt_token_ids) + len(r.outputs[0].token_ids) for r in batch + single)
    params = SamplingParams(temperature=0., top_p=1., max_tokens=32, n=1)
    outputs = reader.generate([prompt for _, prompt in tasks], params, use_tqdm=False)
    require(len(outputs) == len(tasks), "读者漏行")
    predictions, prefills, generated = {}, 0, 0
    with (out / f"reader-{rank}.jsonl").open("x", encoding="utf8") as stream:
        for (key, prompt), answer in zip(tasks, outputs):
            require(answer.finished and answer.prompt == prompt and len(answer.outputs) == 1, "读者题序错误")
            item = answer.outputs[0]
            require(item.finish_reason in ("stop", "length") and 1 <= len(item.token_ids) <= 32, "读者异常退出")
            prefills += len(answer.prompt_token_ids)
            generated += len(item.token_ids)
            predictions[key] = (mix_text.prediction(item.text), item.finish_reason)
            stream.write(json.dumps([key, item.text, list(item.token_ids), item.finish_reason]) + "\n")
    elapsed = time.monotonic() - start
    return predictions, {"n": len(tasks), "rank": rank, "seconds": elapsed, "input_tokens": prefills,
                         "output_tokens": generated, "generated_per_s": generated / elapsed,
                         "audit_tokens": audit_tokens, "single_batch_equal": True,
                         "peak_bytes": torch.cuda.max_memory_allocated(),
                         "log": fingerprint(out / f"reader-{rank}.jsonl")}
