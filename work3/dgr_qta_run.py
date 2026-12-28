"""DGR 第一批甲，独立的 QTA-0 和朴素迁移对照。详见 docs/factory/dgr_qta.md。"""
import argparse
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

from work3 import dgr_census as census, dgr_census_gpu as cg, dgr_panels as panels
from work3 import dgr_qta as q, dgr_qta_gpu as gpu, dgr_run as dr
from work3.mv_core import chunks_of, sha256_file, write_bytes, write_chunk

FILES = dr.CODE_FILES + ("scripts/dgr/run_qta.sh", "work3/dgr_qta_run.py", "work3/dgr_qta.py",
                         "work3/dgr_qta_gpu.py", "work3/answer_prior_corpus.py")
STAGES = ("check", "mine", "train", "select", "evaluate")


def fingerprint():
    q.require(dr.protocol_digest() == dr.PROTOCOL_SHA256, "冻结协议文件有变")
    return dr.code_fingerprint(dr.REPO, FILES)[0]


def offline():
    baseline = {"H3": [20, 100], "H3q": [60, 100]}
    trials = [{"H3": [23, 100], "H3q": [59, 100]}] * 4
    ok = q.select(baseline, trials)
    bad = q.select(baseline, [baseline] * 4)
    q.require(q.selected({"qta": ok, "naive": bad}) == {"qta": 0}, "开发筛选边界自测失败")
    q.require(q.question(q.TEMPLATE.format(question="原题")) == "原题", "题面抽取失败")
    q.require(q.parity([(0., .001)] * 100, [[1, 2, 3]] * 1000, [[1, 2, 3]] * 1000)["different"] == 0,
              "自检边界错误")
    return {"protocol": dr.PROTOCOL_VERSION, "protocol_sha256": dr.PROTOCOL_SHA256,
            "fingerprint": fingerprint(), "files": len(FILES), "offline": "PASS"}


def assets(config, table):
    servers = [row for row in dr.retriever_processes(table) if row["matches"]]
    q.require(len(servers) == 1, "需要唯一匹配的原检索服务")
    srv = servers[0]
    flags = srv["flags"]
    q.require(flags.get("--faiss_gpu") and str(flags.get("--topk")) == "3", "原服务需要 GPU Flat、topk=3")
    paths = {}
    for key, flag in (("index", "--index_path"), ("corpus", "--corpus_path"), ("e5", "--retriever_model")):
        path = Path(flags[flag])
        q.require(path.is_absolute() or srv["cwd"], "无法定位原服务相对路径")
        path = (Path(srv["cwd"] or ".") / path).resolve()
        q.require(path.is_dir() if key == "e5" else path.is_file(), f"缺少 {key} 资产")
        paths[key] = str(path)
    paths.update(init=config.models["INIT"], url=config.retriever_url, sr1=config.sr1_root)
    return paths


def stamp(path):
    p = Path(path)
    info = p.stat()
    return [str(p.resolve()), info.st_size, info.st_mtime_ns, info.st_ino]


def source(config, paused=None):
    """进入部署前只核验基线合同与文件身份。R0 位图等到开发门控后才解码。"""
    base = config.out
    q.require(config.n_gpus == 4 and config.retriever_url == "http://127.0.0.1:8000/retrieve",
              "需要原四卡本机检索地址")
    q.require(dr.chosen_tool(config) == "sampler", "必须复用已选 sampler")
    dr.require_selftest(base, census=True)
    tool = dr.tool_state(base)
    q.require(tool["protocol"] == dr.PROTOCOL_VERSION, "G0-R 协议版本不同")
    items = base / "panels/test_items.jsonl"
    r0 = base / "runs" / q.R0
    expected = dr.sampler_settings(config, q.R0, config.models["INIT"], items, panels.TEST_ROWS)
    upper = q.check_g0(dr.read_json(base / "g0c.json"), tool, dr.read_json(base / "g0r.json"),
                       dr.read_json(r0 / "run_done.json")["settings"], expected)
    identity = {"fingerprint": fingerprint(), "protocol_sha256": dr.PROTOCOL_SHA256, "U_QTA": upper,
                "tool": "sampler", "options": q.OPTIONS, "items_sha256": expected["items_sha256"],
                "files": {str(p.relative_to(base)): sha256_file(p) for p in (
                    base / "g0r.json", base / "g0c.json", base / "eval_tool.json", r0 / "run.json",
                    r0 / "run_done.json", base / "panels/train_panels.json", base / "panels/test_panels.json")}}
    if upper < census.U_QTA_MIN:
        return {}, identity
    dr.require_reviewed_tree(config)
    q.require(dr.summarize_model(config.models["INIT"])["digest16"] == dr.MODELS["INIT"][1], "INIT 指纹有变")
    table = dr.process_table()
    if paused is None:
        paths = assets(config, table)
        q.require(dr.census_retriever(config.retriever_url)["ok"], "原检索接口异常")
    else:
        q.require(not dr.retriever_processes(table) and not dr.retriever_health(config.retriever_url)["ok"],
                  "手动暂停模式要求已停止原服务")
        paths = dr.read_json(paused / "assets.local.json")
        q.require(paths["init"] == config.models["INIT"] and paths["sr1"] == config.sr1_root
                  and paths["url"] == config.retriever_url, "暂停模式的原服务合同有变")
    identity.update(e5_sha256=gpu.tree_hash(Path(paths["e5"])),
                    paths_sha256=q.digest([paths, stamp(paths["index"]), stamp(paths["corpus"]),
                                           stamp(config.train_files), stamp(config.test_files),
                                           os.path.realpath(sys.executable), os.environ.get("CUDA_VISIBLE_DEVICES"),
                                           os.environ.get("VLLM_ATTENTION_BACKEND")]))
    return paths, identity


def available():
    facts, table = dr.gpu_facts(), dr.process_table()
    q.require(facts.get("ok") and facts["count"] == 4 and all("H800" in g["name"] for g in facts["gpus"]),
              "四卡 H800 状态不可核实")
    q.require(not dr.keepalive_processes(table) and not dr.busy_gpus(facts, table),
              "保活或其他任务在用卡，仅报告，不终止其他进程")


def prepare_items(config, out):
    import pyarrow as pa
    import pyarrow.parquet as pq
    train = panels.train_panels(panels.read_parquet_rows(config.train_files))
    q.require(train == dr.read_json(config.out / "panels/train_panels.json"), "训练题集与 G0 不同")
    dev = set(train["mine_dev_rows"])
    table = pq.read_table(config.train_files, columns=["data_source", "prompt", "reward_model", "extra_info"])
    for name, positions in (("mine", train["mine_rows"]), ("check", train["trainp_rows"][:q.QUERIES])):
        items = []
        for pos, value in zip(positions, table.take(pa.array(positions, type=pa.int64())).to_pylist()):
            item = cg.make_item(name, pos, value["data_source"], value["prompt"],
                                value["reward_model"]["ground_truth"], (value["extra_info"] or {}).get("index"))
            item["dev"] = pos in dev
            q.question(item["content"])
            items.append(item)
        if name == "mine":
            q.require(len(q.mine_items(items)) == q.MINE and 0 < len(dev) < q.MINE, "MINE 数据量不符")
        write_chunk(out / (name + ".jsonl"), items)
    return {"rows": train["rows"], "duplicates": train["duplicates"], "mine": q.MINE, "dev": len(dev),
            "mine_sha256": sha256_file(out / "mine.jsonl"), "train_keys_sha256": train["keys_sha256"]}


def plan(mode, path, directory):
    items = q.valid_chunk(path)
    if mode == "check":
        chunks = dr.census_jobs(items[:256], [census.GREEDY], 64)
    else:
        samples = range(q.SAMPLES) if mode == "mine" else [census.GREEDY]
        chunks = dr.census_jobs(items, samples, q.OPTIONS["chunk"])
    return {"mode": mode, "items": path, "directory": directory, "chunks": chunks}


def check(config, paths, out):
    report = prepare_items(config, out)
    report["assets_sha256"] = {k: sha256_file(paths[k]) for k in ("index", "corpus")}
    report["e5_sha256"] = gpu.tree_hash(Path(paths["e5"]))
    report["init_digest16"] = dr.MODELS["INIT"][1]
    report["index_shape"] = list(q.INDEX_SHAPE)
    items = q.valid_chunk(out / "check.jsonl")
    report["deployment"] = gpu.check_deployment(paths, [q.question(i["content"]) for i in items], out)
    report["untrained_sha256"] = gpu.tree_hash(out / "untrained")
    report["check_sha256"] = sha256_file(out / "check.jsonl")
    return report


def naive_records(paths, out, items):
    baseline = cg.Retriever(paths["url"], out / "search.lock")
    for i, part in enumerate(chunks_of(items, cg.SEARCH_BATCH)):
        path = out / "mine" / "original" / f"{i:04d}.jsonl"
        if not path.exists():
            texts = [q.question(r["content"]) for r in part]
            pools = baseline(texts)
            write_chunk(path, [{"row": t["row"], "sample": 0,
                                "queries": [q.pool_record(text, docs, t["golds"])]}
                               for t, text, docs in zip(part, texts, pools)])
        yield from q.valid_chunk(path)


def mine(config, paths, out):
    items = q.valid_chunk(out / "mine.jsonl")
    todo = plan("mine", out / "mine.jsonl", out / "mine/sampled")
    gpu.four(paths, out, todo)

    def trajectories():
        for chunk in todo["chunks"]:
            rows = q.valid_chunk(todo["directory"] / (chunk["name"] + ".jsonl"))
            q.require([(v["row"], v["sample"]) for v in rows] ==
                      [(items[i]["row"], s) for i, s in chunk["jobs"]], "采样题序错误")
            yield from rows

    train, report, development = {}, {}, {}
    for arm, records in (("qta", trajectories()), ("naive", naive_records(paths, out, items))):
        train[arm], development[arm], report[arm] = q.split_queries(items, records, arm)
    q.require(len(development["naive"]) == sum(i["dev"] for i in items), "开发原题有遗漏")
    ids = {doc for examples in train.values() for row in examples for doc in row["pos"] + row["neg"]}
    lookup = q.passage_rows(paths["corpus"], ids)
    for arm in q.ARMS:
        for row in train[arm]:
            for key in ("pos", "neg"):
                row[key] = [lookup[doc] for doc in row[key]]
        write_chunk(out / "mine" / (arm + ".jsonl"), train[arm])
        write_chunk(out / "mine" / ("dev-" + arm + ".jsonl"), development[arm])
    report["documents"] = len(lookup)
    report["prepared"] = {p.name: sha256_file(p) for p in sorted((out / "mine").glob("*.jsonl"))}
    return report


def train(config, paths, out):
    gpu.four(paths, out, {"mode": "train"})
    return {arm: [dr.read_json(out / "train" / f"{arm}-{i}/done.json") for i in range(len(q.GRID))]
            for arm in q.ARMS}


def select(config, paths, out):
    endpoint = gpu.Endpoint(paths)
    endpoint.activate(out / "untrained")
    dev = [q.valid_chunk(out / "mine" / ("dev-" + arm + ".jsonl")) for arm in q.ARMS]
    base = gpu.development(endpoint, *dev)
    gates = {}
    for arm in q.ARMS:
        trials = []
        for rank in range(len(q.GRID)):
            path = out / "select" / f"{arm}-{rank}.json"
            tower = gpu.check_tower(out, arm, rank)
            key = q.digest([arm, rank, base, dr.read_json(tower.parent / "done.json")["tower_sha256"]])
            if not path.exists():
                endpoint.activate(tower)
                scores = gpu.development(endpoint, *dev)
                dr.write_json(path, {"scores": scores, "checksum": q.digest([key, scores])})
            saved = dr.read_json(path)
            q.require(saved["checksum"] == q.digest([key, saved["scores"]]), "开发缓存与基准或查询塔不符")
            trials.append(saved["scores"])
        gates[arm] = q.select(base, trials)
    return {"gates": gates, "chosen": q.selected(gates)}


def test_panel(config):
    """开发门控和部署核验之后才调用。沿用 R0 原始题序、同一输入文件与同一切块。"""
    path = config.out / "panels/test_items.jsonl"
    items = q.valid_chunk(path)
    q.require(len(items) == panels.TEST_ROWS and all(item["row"] == i and item["panel"] == "test"
                                                     for i, item in enumerate(items)), "测试题序不符")
    test = dr.read_json(config.out / "panels/test_panels.json")
    recomputed = panels.test_panels([(r["source"], r["content"], r["index"]) for r in items])
    q.require(all(test[k] == v for k, v in recomputed.items()), "测试题键、题序或 S 面板不符")
    return path, test, items


def projected_em(todo, items, test):
    keep = set(i for group in panels.half_panel(test, "S").values() for i in group)
    em, total = {}, 0
    for chunk in todo["chunks"]:
        records = q.valid_chunk(todo["directory"] / (chunk["name"] + ".jsonl"))
        q.require(len(records) == len(chunk["jobs"]), "评测分块不完整")
        for (pos, sample), row in zip(chunk["jobs"], records):
            item = items[pos]
            q.require(pos == total == row["pos"] and sample == census.GREEDY
                      and row["source"] == item["source"] and row["index"] == (item["index"] or 0),
                      "评测题号、来源或顺序不符")
            if pos in keep:
                q.require(row["em"] in (0, 1) and row["em"] == row["score"], "S 判分记录损坏")
                em[pos] = row["em"]
            total += 1
    q.require(total == test["rows"] and set(em) == keep, "全量行数或 S 集不完整")
    return em


def evaluate(config, paths, out, previous, paused):
    gates = previous["select"]["gates"]
    chosen = q.selected(gates)
    q.require(chosen and chosen == previous["select"]["chosen"], "主臂没有通过开发门控")
    if paused:
        q.require(all(sha256_file(paths[k]) == v for k, v in previous["check"]["assets_sha256"].items()),
                  "手动暂停前后的索引或语料不一致")
    endpoint = gpu.Endpoint(paths)
    endpoint.activate(out / "untrained")
    queries = [q.question(item["content"]) for item in q.valid_chunk(out / "check.jsonl")]
    top = [[(str(d[0]), d[1]) for d in row[:3]] for row in endpoint.search(queries)]
    q.require(q.digest(top) == previous["check"]["deployment"]["top3_sha256"], "独立端点前三名与留存证据不符")
    mode = "exclusive" if paused else "coexist"
    # 评测阶段才需要同时驻留独立索引和四个 vLLM 引擎。先用 TRAIN-P 试驻留，不开测试集。
    trial = out / "probe" / (mode + "-" + str(time.time_ns()))
    smoke = plan("check", out / "check.jsonl", trial)
    gpu.four(paths, out, smoke, endpoint)
    q.require(sum(len(q.valid_chunk(trial / (c["name"] + ".jsonl"))) for c in smoke["chunks"]) == 256,
              "评测驻留试验不完整")
    path, test, items = test_panel(config)
    readings = {}
    for arm, rank in chosen.items():
        endpoint.activate(gpu.check_tower(out, arm, rank))
        todo = plan("evaluate", path, out / "sealed" / arm)
        gpu.four(paths, out, todo, endpoint)
        readings[arm] = projected_em(todo, items, test)
    reference = dr.read_json(config.out / "runs" / q.R0 / "run.json")
    report = q.screened(test, reference, readings, gates)
    report.update(mode=mode, chosen=chosen, rows=test["rows"], order_sha256=test["order_sha256"],
                  check_rows=len(top), probe_rows=256)
    return report


WORK = {"check": check, "mine": mine, "train": train, "select": select}


def verify_stage(name, data, out):
    if name == "check":
        deploy = data["deployment"]
        q.require(deploy["pairs"] == q.PAIRS and deploy["queries"] == q.QUERIES
                  and deploy["max_abs_error"] <= q.TOL and deploy["different"] == 0 and deploy["direct_top3"]
                  and data["untrained_sha256"] == gpu.tree_hash(out / "untrained")
                  and data["check_sha256"] == sha256_file(out / "check.jsonl")
                  and data["mine_sha256"] == sha256_file(out / "mine.jsonl"), "自检证据或题集已变")
    if name == "mine":
        q.require(set(data["prepared"]) == {prefix + arm + ".jsonl" for prefix in ("", "dev-") for arm in q.ARMS},
                  "构对清单不完整")
        for filename, expected in data["prepared"].items():
            q.require(sha256_file(out / "mine" / filename) == expected, "构对产物已变")
    if name == "train":
        for arm in q.ARMS:
            for i in range(len(q.GRID)):
                tower = gpu.check_tower(out, arm, i)
                q.require(data[arm][i] == dr.read_json(tower.parent / "done.json"), "训练记录已变")
    if name == "select":
        q.require(q.selected(data["gates"]) == data["chosen"], "选配记录已变")


def prior(out, stage, identity):
    previous = {}
    for name in STAGES[:STAGES.index(stage) + 1]:
        path = out / f"{name}.json"
        if name == stage and not path.is_file():
            break
        q.require(path.is_file(), f"须先完成 {name} 阶段")
        record = dr.read_json(path)
        q.require(record["chain"] == q.digest([identity, previous]) and record["stage"] == name
                  and record["checksum"] == q.digest(record["data"]), "前置记录与当前来源不符")
        verify_stage(name, record["data"], out)
        previous[name] = record["data"]
    return previous


@contextlib.contextmanager
def locked(out):
    q.require(not out.is_symlink() and out.resolve() == out, "输出不得重定向到其他目录")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    q.require(not any(p.is_symlink() for p in out.rglob("*")), "输出目录内不允许符号链接")
    with (out / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise q.Stop("已有 QTA 进程在运行") from None
        yield


def bundle(out, stage, info, reports):
    # 白名单回传。绝不收录日志、完整评测、资产路径或测试集原始掩码。
    reason = info.get("reason", "none").encode("ascii", "backslashreplace").decode("ascii")
    header = {"experiment": "dgr_qta_" + stage, "verdict": info["verdict"], "reason": reason,
              "head": dr.git_head(), "fingerprint": info["fingerprint"], "protocol": dr.PROTOCOL_VERSION,
              "protocol_sha256": dr.PROTOCOL_SHA256}
    entries = [("status.json", info)] + [(name + ".json", report) for name, report in reports.items()]
    data = dr.build(header, [(key, dr.dump(value).encode("ascii")) for key, value in entries])
    parts = dr.split(data)
    destination = out / "returns" / (stage + "-" + str(time.time_ns()))
    for label, part in zip(dr.part_names(len(parts)), parts):
        write_bytes(destination / label, part)
    return {"bundle": str(destination), "parts": len(parts), "sha256": hashlib.sha256(data).hexdigest()}


def summary_status(stage, data):
    if stage == "select" and not data["chosen"]:
        return "PREMISE_FAILED"
    if stage == "evaluate":
        return {"pass": "SCREEN_PASS", "no_pass": "NO_PASS", "harmful": "HARMFUL"}[data["screen"]["verdict"]]
    return "PASS"


def run_stage(config, stage, out, paused=False):
    info = dict(offline(), stage=stage, started=dr.utc_now(), paused=paused)
    start = time.monotonic()
    reports = {}
    try:
        if paused:
            failed = out / "coexist_failed.json"
            q.require(stage == "evaluate" and failed.is_file(),
                      "仅评测共存实测失败后可由操作者确认手动暂停")
            record = dr.read_json(failed)
            q.require(record["fingerprint"] == info["fingerprint"] and record["stage"] == "evaluate"
                      and record["verdict"] == "STOP" and record["coexist_oom"], "缺少有效的评测共存显存证据")
        paths, identity = source(config, out if paused else None)
        info.update(source_sha256=q.digest(identity), U_QTA=identity["U_QTA"], sampler=identity["options"])
        if not paths:
            info["verdict"] = "PREMISE_FAILED"
        else:
            marker = out / "source.json"
            if not marker.exists():
                q.require(stage == "check" and not paused, "先完成独立部署自检")
                dr.write_json(out / "assets.local.json", paths)
                dr.write_json(marker, identity)
            q.require(dr.read_json(marker) == identity and paths == dr.read_json(out / "assets.local.json"),
                      "来源或代码有变，保留已有目录并停报")
            reports = prior(out, stage, identity)
            if stage in reports:
                info["reused"] = True
            else:
                if stage == "evaluate":
                    q.require(q.selected(reports["select"]["gates"]), "主臂前提不成立，禁止评测")
                available()
                dr.require_disk(config, "QTA")
                sampler = dr.ResourceSampler()
                sampler.start()
                try:
                    if stage == "evaluate":
                        data = evaluate(config, paths, out, reports, paused)
                    else:
                        data = WORK[stage](config, paths, out)
                finally:
                    info.update(resources=sampler.stop(), keepalive_hits=sampler.keepalive["hits"])
                q.require(not info["keepalive_hits"], "发现保活并跑，停止")
                q.require(fingerprint() == identity["fingerprint"], "运行中代码有变")
                verify_stage(stage, data, out)
                record = {"stage": stage, "data": data, "checksum": q.digest(data),
                          "chain": q.digest([identity, reports])}
                dr.write_json(out / f"{stage}.json", record)
                reports[stage] = data
            info["verdict"] = summary_status(stage, reports[stage])
    except (Exception, KeyboardInterrupt) as error:
        # 全量异常信息可能含原文或本机路径，仅保留在当地。
        detail = traceback.format_exc()
        (out / f"diagnostic-{time.time_ns()}.log").write_text(detail)
        reason = str(error) if isinstance(error, q.Stop) else f"{type(error).__name__}，请查看厂内诊断日志"
        info.update(verdict="STOP", reason=reason)
        if (stage == "evaluate" and not paused and "select" in reports and reports["select"].get("chosen")
                and q.memory_error(error)):
            info["coexist_oom"] = True
            dr.write_json(out / "coexist_failed.json", info)
    info.update(seconds=round(time.monotonic() - start, 2), finished=dr.utc_now())
    dr.say(**info, **bundle(out, stage, info, reports))
    return int(info["verdict"] == "STOP")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("selftest",) + STAGES:
        group.add_argument("--" + name, dest="stage", action="store_const", const=name)
    parser.add_argument("--original-paused", action="store_true", help="仅供评测实测显存不足后手动暂停原服务使用")
    parser.add_argument("--workspace", default=dr.WORKSPACE)
    parser.add_argument("--sr1-root")
    args = parser.parse_args(argv)
    if args.original_paused and args.stage != "evaluate":
        parser.error("--original-paused 仅限评测")
    if args.stage == "selftest":
        dr.say(verdict="PASS", **offline())
        return 0
    defaults = argparse.ArgumentParser(add_help=False)
    dr.add_common(defaults)
    options = defaults.parse_args([])
    options.workspace, options.sr1_root = args.workspace, args.sr1_root
    config = dr.Config(options)
    out = config.out.parent / "dgr-qta"
    try:
        q.require(config.out.is_dir() and not (config.out.parent / dr.OUT_NAME).is_symlink(), "缺少原始 G0 目录")
        with locked(out):
            return run_stage(config, args.stage, out, args.original_paused)
    except (q.Stop, dr.Stop, OSError) as error:
        dr.say(verdict="STOP", reason=str(error) if isinstance(error, q.Stop) else type(error).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
