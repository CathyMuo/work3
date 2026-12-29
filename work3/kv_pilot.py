"""离线 Qasper 共享页首试。只由主进程持有参考答案和负责评分。"""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from work3 import kv_pilot_data as data
from work3 import kv_pilot_judge as judge
from work3 import pilot_common as common
from work3.kv_pilot_judge import require

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REQUIRED = ("model", "qasper_train", "exclusions")
OPTIONAL = ("longbench", "longbench_scorer")
PROTOCOL = "kv_pilot_v1"
READY = {"preflight": "READY_SMOKE", "smoke": "READY_PILOT"}


def encode(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_local(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)


def check_out(out, prior):
    require(".." not in out.parts, "输出目录禁止上溯")
    for p in (out, *out.parents):
        require(not p.is_symlink(), "输出路径含符号链接")
    target = out.resolve()
    if target.is_relative_to(common.ROOT):
        require(target.is_relative_to(common.ROOT / "outputs") and target != common.ROOT / "outputs",
                "仓内运行目录只能在 outputs 下")
    if prior:
        require(not target.is_relative_to(prior.resolve()), "阶段目录必须相互独立")
    return target


class Run(common.PilotRun):
    """复用独占目录、异常脱敏和分包。预检与自检均不查询显卡。"""

    def __init__(self, path, mode):
        super().__init__(path, "kv")
        self.mode = mode

    def stage(self, name, **counts):
        if self.mode != "preflight":
            return super().stage(name, **counts)
        elapsed = time.monotonic() - self.started
        self.events.append(dict(name=name, elapsed_s=elapsed, timestamp=time.time(), counts=counts))
        self.write("events", self.events)
        print(f"[kv] {elapsed:.1f}s {name} {encode(counts)}", flush=True)

    def __enter__(self):
        super().__enter__()
        version = self.metadata["version"]
        version.pop("seeds")
        version["offsets"] = list(judge.OFFSETS)
        version["packages"]["safetensors"] = package("safetensors")
        self.write("version", version)
        return self


def package(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _path(value):
    require(isinstance(value, str) and value.strip() and "://" not in value, "只允许指定本地路径")
    return Path(value).resolve()


def verify_model(folder):
    cfg = load_json(folder / "config.json")
    dimensions = dict(model_type="qwen2", hidden_size=3584, num_hidden_layers=28,
                      num_attention_heads=28, num_key_value_heads=4, vocab_size=152064)
    require(all(cfg.get(k) == v for k, v in dimensions.items()) and
            cfg.get("max_position_embeddings", 0) >= 16384 + 128 and
            not cfg.get("use_sliding_window") and not cfg.get("quantization_config") and
            cfg.get("architectures") == ["Qwen2ForCausalLM"], "底座架构、窗口或量化配置不符")
    for name in ("tokenizer_config.json", "tokenizer.json"):
        require((folder / name).is_file(), "缺本地分词器组件")
    index = folder / "model.safetensors.index.json"
    shards = set(load_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    require(shards and all(isinstance(name, str) and Path(name).name == name and
                           name.endswith(".safetensors") and (folder / name).is_file()
                           for name in shards), "缺 safetensors 权重分片或分片越界")
    return cfg["max_position_embeddings"]


def _inventory(config, versions, run):
    paths = {}
    missing = []
    candidates = config.get("candidates", {})
    require(isinstance(candidates, dict) and not set(candidates) - set(REQUIRED + OPTIONAL),
            "候选资产分类错误")
    for key in REQUIRED + OPTIONAL:
        options = candidates.get(key, [])
        require(isinstance(options, list), "候选路径必须是数组")
        entries = []
        for value in ([config[key]] if config.get(key) else []) + options:
            p = _path(value)
            ok = p.is_dir() if key == "model" else p.is_file() or (key in OPTIONAL and p.is_dir())
            entries.append({"path": str(p), "available": ok})
        paths[key] = entries
        if key in REQUIRED and not (config.get(key) and entries[0]["available"]):
            missing.append(key)
    packages = versions["packages"]
    deps = ["torch", "transformers", "tokenizers", "safetensors"]
    if str(config.get("qasper_train", "")).lower().endswith(".parquet"):
        deps.append("pyarrow")
    missing.extend(name for name in deps if not packages.get(name))
    if packages.get("transformers") != "4.56.2":
        missing.append("transformers==4.56.2")
    torch_version = re.match(r"^(\d+)\.(\d+)", packages.get("torch") or "")
    if not torch_version or tuple(map(int, torch_version.groups())) < (2, 5):
        missing.append("torch>=2.5")
    selected = {}
    for key in REQUIRED:
        if not config.get(key) or key in missing:
            continue
        asset = _path(config[key])
        if key == "model":
            try:
                verify_model(asset)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                missing.append("model_components")
                continue
        selected[key] = common.fingerprint(asset)
    local = dict(python=sys.executable, packages=packages, paths=paths, missing=missing, selected=selected,
                 scorer=str(Path(data.__file__).resolve()), scorer_name="score",
                 qasper_version=config.get("qasper_version"), split=config.get("split"))
    save_local(run.path / "paths.local.json", local)
    print(f"厂内路径与候选见 {run.path / 'paths.local.json'}", flush=True)
    run.write("inventory", dict(missing=missing, selected=selected, available={
        k: [e["available"] for e in v] for k, v in paths.items()}))
    return missing, selected


def _tokenizer(folder):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    require(tok.chat_template and tok.is_fast, "缺本地聊天模板或快速分词器")
    return tok


def inspect_assets(config_path, run):
    config = load_json(config_path)
    require(isinstance(config, dict), "配置必须是对象")
    version = run.metadata["version"]
    missing, fingerprints = _inventory(config, version, run)
    if missing:
        print("缺少或版本不符 " + ", ".join(missing), flush=True)
        raise ValueError("缺少依赖或首试资产")
    require(config.get("model_id") == MODEL and config.get("qasper_version") == "0.3" and
            config.get("split") == "train", "只接受已核实的指定底座和 Qasper v0.3 train")
    require(re.fullmatch("[a-f0-9]{64}", config.get("train_sha256", "")), "缺可信 train 字节摘要")
    require(re.fullmatch("[a-f0-9]{40}", version["commit"] or "") and
            version["protocol_sha256"], "缺发布提交或协议")
    paths = {name: _path(config[name]) for name in REQUIRED}
    require(len(set(paths.values())) == len(paths), "多项资产指向同一路径")
    require(not run.path.is_relative_to(paths["model"]), "输出目录位于模型内")
    capacity = verify_model(paths["model"])
    assets = dict(files=fingerprints, scorer=common.fingerprint(data.__file__), model_id=MODEL,
                  qasper_version="0.3", split="train", capacity=capacity,
                  config=common.fingerprint(config_path))
    run.write("assets", assets)
    require(fingerprints["qasper_train"]["sha256"] == config["train_sha256"], "训练文件摘要不符")
    require(fingerprints["model"]["bytes"] >= 14_000_000_000, "权重规模异常")
    run.stage("prepare")
    records, report = data.prepare(paths, _tokenizer(paths["model"]))
    report["sample_sha256"] = common.digest(encode(records))
    run.write("coverage", report)
    print("覆盖 " + encode(report["coverage"]), flush=True)
    judge.check_sample(records)
    identity = common.digest(encode([version, assets, report]))
    run.write("identity", {"sha256": identity})
    return paths["model"], records, identity


def confirm_prior(prior, mode, identity):
    expected = {"smoke": "preflight", "pilot": "smoke"}[mode]
    seal = load_json(prior / "complete.json")
    require(seal["mode"] == expected and seal["identity"] == identity, "阶段或预检身份发生变化")
    previous = [load_json(prior / f"{key}.json") for key in ("version", "assets", "coverage")]
    require(common.digest(encode(previous)) == identity, "上阶段身份材料不完整")
    metrics = prior / f"{expected}_metrics.json"
    require(common.fingerprint(metrics) == seal["metrics"] and
            load_json(metrics)["decision"] == READY[expected], "上阶段未通过或摘要不符")
    return common.fingerprint(prior / "complete.json")


def finish(run, mode, identity, metrics, rows):
    run.pack(mode, metrics, rows)
    if mode in READY:
        save_local(run.path / "complete.json",
                   dict(mode=mode, identity=identity, metrics=common.fingerprint(run.path / f"{mode}_metrics.json")))


def _serve(engine, channel):
    while True:
        job = channel.recv()
        if job is None:
            return
        stage, prompts = job
        for i, batch in enumerate(prompts):
            for arm, offset in judge.CALLS:
                validate = stage == "smoke" and arm in ("dense", "joint") and offset == 0
                result = engine.run(batch, arm, offset, validate=validate)
                channel.send(("call", i, arm, offset, result))
        channel.send(("done",))


def _worker(model, rank, channel, out):
    try:
        from work3.kv_pilot_gpu import Engine
        engine = Engine(str(model), rank)
        import torch
        device = torch.cuda.get_device_properties(rank)
        require(torch.cuda.device_count() == 4 and "H800" in device.name, "须可见四张 H800")
        channel.send(("ready", dict(rank=rank, device=device.name, memory=device.total_memory,
                                    cuda=torch.version.cuda)))
        _serve(engine, channel)
    except BaseException as exc:
        log = out / f"worker-{rank}.log"
        with log.open("x", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        channel.send(("error", type(exc).__name__, common.fingerprint(log)))
        raise SystemExit(1)
    finally:
        channel.close()


def receive(channels, run):
    active = {c: i for i, c in enumerate(channels)}
    while active:
        for channel in wait(active, timeout=30):
            rank = active[channel]
            try:
                result = channel.recv()
            except EOFError:
                run.write("worker_error", {"rank": rank, "error": "EOF"})
                raise RuntimeError(f"卡 {rank} 进程退出") from None
            if result[0] == "error":
                run.write("worker_error", {"rank": rank, "error": result[1], "log": result[2]})
                raise RuntimeError(f"卡 {rank} 失败，详见厂内日志")
            if result[0] in ("done", "ready"):
                del active[channel]
            yield rank, result


@contextmanager
def workers(model, run):
    ctx = mp.get_context("spawn")
    channels, processes = [], []
    try:
        run.stage("load_four")
        for rank in range(4):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(model, rank, child, run.path))
            process.start()
            child.close()
            channels.append(parent)
            processes.append(process)
        devices = {}
        for rank, msg in receive(channels, run):
            require(msg[0] == "ready" and msg[1]["rank"] == rank, "卡初始化异常")
            devices[str(rank)] = msg[1]
        run.write("devices", devices)
        run.stage("four_ready")
        yield channels
        for c in channels:
            c.send(None)
        for p in processes:
            p.join(60)
            require(p.exitcode == 0, "卡进程未正常释放")
    finally:
        for c in channels:
            c.close()
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(10)
            if p.is_alive():
                p.kill()
                p.join()


def _collect(run, stage, batches, channels):
    rows, costs = {}, []
    for rank, shard in enumerate(batches):
        prompts = []
        for i, batch in enumerate(shard):
            prompts.append([r["ids"] for r in batch])
            for r in batch:
                rows[r["cluster"]] = dict(cluster=r["cluster"], qid=r["qid"], rank=rank,
                                          batch=i, bucket=r["bucket"], prefix=len(r["ids"]) - 1,
                                          scores={}, generated={}, empty=[])
        channels[rank].send((stage, prompts))
    target = len(judge.CALLS) * sum(map(len, batches))
    completed = 0
    with (run.path / f"{stage}.progress.jsonl").open("x", encoding="ascii") as stream:
        for rank, message in receive(channels, run):
            if message[0] == "done":
                continue
            tag, i, arm, offset, (texts, lengths, stats) = message
            require(tag == "call" and (arm, offset) in judge.CALLS and 0 <= i < len(batches[rank]),
                    "未登记的生成事件")
            batch = batches[rank][i]
            require(len(texts) == len(batch) and all(isinstance(t, str) for t in texts), "预测行数或类型错误")
            require(stats["nonempty_samples"] == sum(bool(t.strip()) for t in texts), "非空计数不符")
            validate = stage == "smoke" and arm in ("dense", "joint") and offset == 0
            judge.audit_call(batch, arm, offset, lengths, stats, validate)
            key = "dense" if arm == "dense" else f"{arm}.{offset}"
            for r, prediction, length in zip(batch, texts, lengths):
                row = rows[r["cluster"]]
                require(key not in row["scores"], "重复预测")
                row["scores"][key] = data.score(prediction, r["answers"])
                row["generated"][key] = length
                if not prediction.strip():
                    row["empty"].append(key)
            if arm not in judge.SWAP:
                stats.pop("pool_checks", None)
            item = dict(stats, rank=rank, batch=i, arm=arm, offset=offset)
            costs.append(item)
            stream.write(encode(item) + "\n")
            stream.flush()
            completed += len(batch)
            if len(costs) % 31 == 0 or len(costs) == target:
                run.write("progress", dict(stage=stage, calls=len(costs), expected_calls=target,
                                           generations=completed, expected_generations=len(rows) * 31))
                print(f"[kv] {stage} {len(costs)}/{target} 批臂，{completed}/{len(rows)*31} 次生成", flush=True)
    require(len(costs) == target and completed == len(rows) * 31, "阶段不完整")
    return [rows[k] for k in sorted(rows)], sorted(costs, key=lambda r: (r["rank"], r["batch"], r["offset"], r["arm"]))


def execute_stage(run, stage, records, channels, identity, locked=None):
    group = [r for r in records if r["split"] == stage]
    batches = judge.schedule(group)
    run.stage(stage, clusters=len(group), batches=list(map(len, batches)))
    start = time.monotonic()
    rows, costs = _collect(run, stage, batches, channels)
    wall = time.monotonic() - start
    by_arm = judge.audit_costs(costs, stage, len(rows))
    if stage == "smoke":
        metrics = dict(decision=READY["smoke"], clusters=len(rows))
    else:
        metrics = judge.decide(rows, stage, by_arm, locked)
    total = sum(c["generated_tokens"] for c in costs)
    metrics.update(arms=by_arm, forecast=judge.forecast(by_arm, records),
                   generations=len(rows) * 31, generated_tokens=total,
                   valid_samples=sum(c["valid_samples"] for c in costs),
                   nonempty=sum(len(r["scores"]) - len(r["empty"]) for r in rows),
                   generation_wall_s=wall, observed_tokens_per_wall_s=total / wall,
                   validation_gpu_s=sum(c["validation"]["seconds"] for c in costs if c["validation"]),
                   elapsed_s=time.monotonic() - run.started, batches=costs)
    run.stage(stage + "_complete", decision=metrics["decision"], generations=metrics["generations"])
    if stage == "plan":
        run.write("lock", dict(arm=metrics["locked"], plan_sha256=common.digest(encode(rows))))
        finish(run, stage, identity, metrics, rows)
    return metrics, rows


def execute(args):
    mode = args.mode
    path = check_out(args.out, args.prior)
    if args.config.is_file():
        try:
            config = load_json(args.config)
        except (ValueError, OSError):
            config = None  # 由独占运行目录收集格式错误及摘要。
        if isinstance(config, dict) and isinstance(config.get("model"), str) and config["model"].strip():
            require(not path.is_relative_to(_path(config["model"])), "运行目录不得写到模型目录内")
    with Run(path, mode) as run:
        run.stage("assets")
        model, records, identity = inspect_assets(args.config, run)
        if mode == "preflight":
            finish(run, mode, identity, dict(decision=READY[mode], counts=judge.COUNTS,
                                            elapsed_s=time.monotonic() - run.started), [])
            return
        run.write("prior", confirm_prior(args.prior, mode, identity))
        with workers(model, run) as channels:
            locked = None
            if mode == "pilot":
                plan, _ = execute_stage(run, "plan", records, channels, identity)
                locked = plan["locked"]
            metrics, rows = execute_stage(run, mode, records, channels, identity, locked)
        run.stage("released")
        metrics["wall_s_through_release"] = time.monotonic() - run.started
        finish(run, mode, identity, metrics, rows)
        print(f"[kv] {mode} {metrics['decision']}", flush=True)


def selftest():
    import unittest
    start = common.ROOT / "tests"
    suite = unittest.defaultTestLoader.discover(str(start), pattern="test_kv_pilot*.py")
    require(suite.countTestCases() > 0, "未找到 CPU 单测")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        return 1
    print(f"CPU 自检通过，{result.testsRun} 项。资产、GPU、真实得分待核。")
    return 0


def main(argv=None):
    cli = argparse.ArgumentParser(description="共享 GQA 整页选择首试 v1，全部资产离线加载。",
                                  allow_abbrev=False, add_help=False)
    cli.add_argument("-h", "--help", action="help", help="显示帮助后退出")
    modes = cli.add_mutually_exclusive_group()
    for name, description in (("selftest", "标准库单测（默认）"), ("preflight", "无卡资产核验"),
                              ("smoke", "四卡真实冒烟"), ("pilot", "四卡规划和独立裁决")):
        modes.add_argument("--" + name, action="store_const", const=name, dest="mode", help=description)
    cli.set_defaults(mode="selftest")
    cli.add_argument("--config", type=Path, help="厂内配置 JSON")
    cli.add_argument("--out", type=Path, help="本阶段独占的新目录")
    cli.add_argument("--prior", type=Path, help="上一个成功阶段的完整目录")
    args = cli.parse_args(argv)
    if args.mode == "selftest":
        if args.config or args.out or args.prior:
            cli.error("自检不接受资产或输出参数")
        return selftest()
    if not args.config or not args.out or bool(args.prior) != (args.mode in ("smoke", "pilot")):
        cli.error("各阶段须指定 --config 和 --out，仅冒烟和首试需 --prior")
    try:
        execute(args)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"技术 STOP（{type(exc).__name__}），检查目录权限、paths.local.json 和 failure.log。",
              file=sys.stderr, flush=True)
        return 1
    return 0


def _interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    if not ({"--smoke", "--pilot"} & set(sys.argv[1:])):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
