"""厂内 QTA 计算。主进程私有检索器 + 四个独立生成或训练进程。模块顶层仅标准库。"""
import importlib.util
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

from work3 import dgr_census as census, dgr_census_gpu as gpu, dgr_qta as q, dgr_run as dr
from work3.mv_core import chunks_of, sha256_file, write_chunk


def flat(path):
    from work3.answer_prior_corpus import flat_index_vectors

    data = flat_index_vectors(path)
    with open(path, "rb") as stream:
        magic = stream.read(4)
    q.require(magic == b"IxFI" and data is not None and data.shape == q.INDEX_SHAPE, "需要原始内积 Flat 索引")
    return data


def cli_config(paths):
    # 已核对的 Search-R1 命令行覆盖项。类默认值与实际部署不同。
    return SimpleNamespace(retrieval_method="e5", retrieval_topk=3, retrieval_model_path=str(paths["e5"]),
                           index_path=str(paths["index"]), corpus_path=str(paths["corpus"]),
                           retrieval_use_fp16=True, retrieval_batch_size=512,
                           retrieval_pooling_method="mean", retrieval_query_max_length=256, faiss_gpu=True)


class Endpoint:
    """仅构造已审代码的 DenseRetriever，不进入服务的 __main__，不绑定端口。"""

    def __init__(self, paths):
        import torch
        q.require(torch.cuda.device_count() == 4, "独立检索需要四卡")
        script = Path(paths["sr1"]) / "search_r1/search/retrieval_server.py"
        spec = importlib.util.spec_from_file_location("qta_search_r1", script)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        sys.path.insert(0, paths["sr1"])
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        # 原版 DenseRetriever 自行读取原始索引并调用 FAISS 的半精度四卡分片。
        self.impl = module.DenseRetriever(cli_config(paths))
        q.require((self.impl.index.ntotal, self.impl.index.d) == q.INDEX_SHAPE, "实际检索索引不符")
        q.require(len(self.impl.corpus) == q.INDEX_SHAPE[0], "语料与索引行数不一致")

    def activate(self, folder):
        import torch
        from transformers import AutoModel

        # 与部署未训练塔走完全相同的加载路径。保持官方 encoder 的分词、前缀、池化和精度。
        exported = AutoModel.from_pretrained(str(folder), local_files_only=True)
        encoder = self.impl.encoder
        model = encoder.model
        if isinstance(model, torch.nn.DataParallel):
            model = model.module
        model.load_state_dict(exported.state_dict(), strict=True)
        model.eval()
        q.require(next(model.parameters()).dtype == torch.float16, "部署塔精度不符合原服务")
        del exported

    def search(self, queries, k=q.POOL):
        rows = []
        for part in chunks_of(queries, gpu.SEARCH_BATCH):
            docs, scores = self.impl.batch_search(part, num=k, return_score=True)
            q.require(len(docs) == len(scores) == len(part), "独立检索漏行")
            for passages, values in zip(docs, scores):
                q.require(len(passages) == len(values) == k and all(math.isfinite(s) for s in values),
                          "独立检索条数或分数异常")
                row = [(str(doc["id"]), doc["contents"], float(s)) for doc, s in zip(passages, values)]
                q.require(len({v[0] for v in row}) == k and all(x[2] >= y[2] for x, y in zip(row, row[1:])),
                          "独立检索编号重复或排序异常")
                rows.append(row)
        return rows


def fp32():
    import torch
    torch.manual_seed(q.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch


def tower(path):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(path), local_files_only=True).float().cuda().eval()
    q.require(model.config.hidden_size == q.INDEX_SHAPE[1], "E5 隐层维度不符")
    return tok, model


def embed(tok, model, texts, is_query=True):
    import torch
    prefix = "query: " if is_query else "passage: "
    enc = tok([prefix + s for s in texts], max_length=256, padding=True, truncation=True,
              return_tensors="pt").to("cuda")
    z = model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1)
    pooled = (z * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(pooled, p=2, dim=-1)


def export(model, tokenizer, folder):
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    q.require(not folder.exists(), "拒绝覆盖已导出的查询塔")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        path = Path(tmp) / "e5"
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        path.rename(folder)


def check_deployment(paths, questions, out):
    """§6.6 独立复算与真正导出，验证原服务前三和实际取 50 展示 3 的路径。"""
    torch = fp32()
    flat(paths["index"])
    queries = questions[:q.QUERIES]
    original = gpu.Retriever(paths["url"], out / "search.lock")
    base = original(queries)
    q.require(len(base) == q.QUERIES and all(len(r) == q.POOL for r in base), "原服务前 50 条数异常")
    tok, frozen = tower(paths["e5"])
    frozen.requires_grad_(False)
    with torch.no_grad():
        query = embed(tok, frozen, queries[:q.PAIRS])
        passage = embed(tok, frozen, [r[0][1] for r in base[:q.PAIRS]], False)
        scores = list(zip((query * passage).sum(1).tolist(), [float(r[0][2]) for r in base[:q.PAIRS]]))
    error = max(abs(x - y) for x, y in scores)
    q.require(all(math.isfinite(x + y) for x, y in scores) and error <= q.TOL,
              f"冻结 E5 独立复算内积最大差 {error:.9g}，检查服务合同")
    folder = out / "untrained"
    if not folder.exists():
        export(frozen, tok, folder)
    else:
        _, saved = tower(folder)
        q.require(all(torch.equal(v, saved.state_dict()[k]) for k, v in frozen.state_dict().items()),
                  "未训练导出塔已变")
        del saved
    del frozen, tok, query, passage
    torch.cuda.empty_cache()
    endpoint = Endpoint(paths)
    endpoint.activate(folder)

    def top3(rows):
        return [[(str(d[0]), d[1]) for d in row[:3]] for row in rows]

    before = top3(base)
    after = top3(endpoint.search(queries))
    report = q.parity(scores, before, after)
    # 同时直接核对 topk=3，不靠前 50 的切片代替服务请求。
    direct = []
    for part in chunks_of(queries, gpu.SEARCH_BATCH):
        reply = dr.post_json(paths["url"], {"queries": part, "topk": 3, "return_scores": True}, gpu.SEARCH_TIMEOUT)
        direct.extend([[(str(v["document"]["id"]), v["document"]["contents"]) for v in row]
                       for row in reply["result"]])
    q.parity(scores, direct, top3(endpoint.search(queries, 3)))
    report["direct_top3"] = True
    return report


def train_one(paths, arm, rank, rows, out, channel):
    """一张卡一个完整网格点。所有同批查询共用一个文档矩阵，最后不足 256 也保留。"""
    import numpy as np
    torch = fp32()
    start = time.monotonic()
    lr, mu = q.GRID[rank]
    tok, model = tower(paths["e5"])
    model.requires_grad_(True).train()
    if mu:
        _, ref = tower(paths["e5"])
        ref.requires_grad_(False)
    vectors = flat(paths["index"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    total = math.ceil(len(rows) / q.BATCH)
    q.require(total > 0, "没有可训练的监督对")
    loss_sum = 0.
    count = 0
    for step, (texts, docs, targets) in enumerate(q.training_order(rows), 1):
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = q.lr_at(lr, step, total)
        with torch.no_grad():
            bank = torch.from_numpy(np.asarray(vectors[docs], dtype=np.float32)).cuda()
            if mu:
                anchor = embed(tok, ref, texts)
        z = embed(tok, model, texts)
        logits = (z @ bank.T) / q.TEMP
        ce = torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device=z.device))
        loss = ce + mu * (z - anchor).square().sum(-1).mean() if mu else ce
        q.require(loss.dtype == torch.float32 and torch.isfinite(loss).item(), "损失非有限或精度错误")
        loss.backward()
        q.require(torch.isfinite(torch.stack([p.grad.norm() for p in model.parameters()
                                              if p.grad is not None])).all().item(), "查询塔梯度非有限")
        optimizer.step()
        loss_sum += float(loss.detach()) * len(texts)
        count += len(texts)
        if step % 50 == 0:
            channel.send(("progress", [arm, rank, step, total]))
    q.require(count == len(rows) and all(torch.isfinite(p).all().item() for p in model.parameters()),
              "训练计数或参数不合法")
    report = {"arm": arm, "grid": rank, "lr": lr, "mu": mu, "rows": count, "steps": total,
              "mean_loss": loss_sum / count, "seconds": round(time.monotonic() - start, 2)}
    export(model, tok, out)
    return report


def development(endpoint, queries, questions):
    result = {}
    for name, items in (("H3", queries), ("H3q", questions)):
        hits = 0
        for part in chunks_of(items, gpu.SEARCH_BATCH):
            ranks = endpoint.search([r["text"] for r in part], 3)
            for row, docs in zip(part, ranks):
                gold = census.Golds(row["golds"])
                hits += any(gold.match(d[1])[0] for d in docs)
        result[name] = [hits, len(items)]
    return result


def tree_hash(folder):
    return q.digest({p.relative_to(folder).as_posix(): sha256_file(p)
                     for p in sorted(Path(folder).rglob("*")) if p.is_file()})


def train_grid(paths, rank, out, channel):
    for arm in q.ARMS:
        path = out / "train" / f"{arm}-{rank}"
        done = path / "done.json"
        if not done.is_file():
            rows = q.valid_chunk(out / "mine" / f"{arm}.jsonl")
            folder = path / "tower"
            # 中断在导出后时不覆盖半成品，直接保留并在独立临时目录重做此点。
            path.mkdir(parents=True, exist_ok=True)
            if folder.exists():
                folder.rename(path / f"incomplete-{time.time_ns()}")
            report = train_one(paths, arm, rank, rows, folder, channel)
            report["tower_sha256"] = tree_hash(folder)
            dr.write_json(done, report)
            del rows
        check_tower(out, arm, rank)
        channel.send(("progress", [arm, rank]))


def check_tower(out, arm, rank):
    path = out / "train" / f"{arm}-{rank}"
    report = dr.read_json(path / "done.json")
    q.require(report["arm"] == arm and report["grid"] == rank
              and (report["lr"], report["mu"]) == q.GRID[rank]
              and report["tower_sha256"] == tree_hash(path / "tower"), "导出塔或网格标记不符")
    return path / "tower"


def rollout(paths, rank, out, channel, plan):
    time.sleep(rank * gpu.START_STAGGER)
    items = q.valid_chunk(plan["items"])
    codec = gpu.Codec.load(paths["init"])
    engine = gpu.Engine(paths["init"], q.OPTIONS["engine"])
    if plan["mode"] == "mine":
        search = gpu.Retriever(paths["url"], out / "search.lock")
    else:
        def search(queries):
            channel.send(("retrieve", queries))
            return channel.recv()

    for chunk in plan["chunks"][rank::4]:
        path = Path(plan["directory"]) / (chunk["name"] + ".jsonl")
        jobs = chunk["jobs"]
        if path.exists():
            q.require(len(q.valid_chunk(path)) == len(jobs), "已有分块行数错误")
            continue
        episodes = [census.Episode(items[i], sample, codec) for i, sample in jobs]
        records = census.run_episodes(episodes, engine, search)
        if plan["mode"] == "mine":
            values = [{"row": rec["row"], "sample": rec["sample"],
                       "queries": [{k: query[k] for k in ("q", "ids", "scores", "hits")}
                                   for query in rec["queries"]]} for rec in records]
        else:
            values = [census.evaluation_row(rec, i, items[i]["index"], codec)
                      for (i, _), rec in zip(jobs, records)]
        q.require(len(values) == len(jobs), "生成分块行数错误")
        write_chunk(path, values)
        channel.send(("progress", chunk["name"]))


def worker(paths, rank, out, channel, plan, device):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    try:
        if plan["mode"] == "train":
            train_grid(paths, rank, out, channel)
        else:
            rollout(paths, rank, out, channel, plan)
        channel.send(("done", None))
    except BaseException as exc:
        # 排错日志仅留厂内，绝不加入回传。
        (out / f"worker-{plan['mode']}-{rank}-{time.time_ns()}.log").write_text(traceback.format_exc())
        channel.send(("error", q.memory_error(exc)))
        sys.exit(1)
    finally:
        channel.close()


def four(paths, out, plan, endpoint=None):
    """spawn 在独立解释器启动每张卡。父进程在当前线程串行访问私有 FAISS。"""
    q.require((plan["mode"] in ("check", "evaluate")) == (endpoint is not None), "检索端点不符")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    q.require(len(devices) == len(set(devices)) == 4 and all(devices), "需要四张不同的可见卡")
    ctx = mp.get_context("spawn")
    children, active = [], {}
    try:
        for rank, device in enumerate(devices):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(paths, rank, out, child, plan, device))
            p.start()
            child.close()
            children.append(p)
            active[parent] = rank
        last = time.monotonic()
        while active:
            for pipe in wait(list(active), timeout=10):
                try:
                    event, payload = pipe.recv()
                except EOFError:
                    raise q.Stop(f"四卡子进程 {active[pipe]} 提前结束，检查本次厂内日志") from None
                if event == "error":
                    if payload:
                        raise q.Capacity("生成或训练子进程显存不足，请核对同阶段诊断日志")
                    raise q.Stop(f"子进程 {active[pipe]} 异常，请核对同阶段诊断日志")
                if event == "retrieve":
                    pipe.send(endpoint.search(payload))
                elif event == "done":
                    active.pop(pipe)
                    pipe.close()
                else:
                    q.require(event == "progress", "未知进程消息")
                    dr.say(phase=plan["mode"], rank=active[pipe], finished=payload)
                last = time.monotonic()
            q.require(time.monotonic() - last < 3600, "四卡工作进程超过一小时无进度")
        for p in children:
            p.join(timeout=120)
            q.require(p.exitcode == 0, "工作进程未正常结束")
    finally:
        for pipe in active:
            pipe.close()
        for p in children:
            if p.is_alive():
                p.terminate()
        for p in children:
            p.join(10)
            if p.is_alive():
                p.kill()
                p.join()
