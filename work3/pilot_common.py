"""三项独立首试的题簇、统计及回传约定。仅用标准库。"""
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import time
import traceback
import unicodedata

from work3.dgr_stats import chi2_ppf

SEEDS = (17, 29, 43)
ROOT = Path(__file__).resolve().parents[1]
PART_BYTES = 80 * 1024
REPS = 10000
BOOT_SEED = 122808


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def fingerprint(path):
    """模型目录只读权重与推理配置。散列用相对名，独立文件直接计算字节摘要。"""
    path = Path(path)
    if path.is_file():
        before = path.stat()
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("计算散列时文件发生变化")
        return {"bytes": before.st_size, "sha256": h.hexdigest()}
    if not path.is_dir():
        raise FileNotFoundError(path)
    entries = {}
    for entry in sorted(path.rglob("*")):
        name = entry.relative_to(path)
        if any(p.startswith(".") for p in name.parts) or not entry.is_file():
            continue
        if (entry.suffix in {".safetensors", ".model", ".jinja", ".tiktoken"}
                or (entry.name.startswith("pytorch_model") and entry.suffix == ".bin")
                or entry.name in {"config.json", "generation_config.json", "tokenizer_config.json",
                                  "added_tokens.json", "special_tokens_map.json", "tokenizer.json", "vocab.json",
                                  "vocab.txt", "merges.txt", "model.safetensors.index.json",
                                  "pytorch_model.bin.index.json", "chat_template.json"}):
            entries[name.as_posix()] = fingerprint(entry)
    if not entries:
        raise ValueError("未找到可核对的资产文件")
    return {"bytes": sum(item["bytes"] for item in entries.values()),
            "files": len(entries), "sha256": digest(_json(entries))}


def _components(texts, group_ids):
    """五词片段集合 Jaccard 至少 9/10。按全局稀有度作前缀过滤，再精确核交并。"""
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    exact, groups, grams = {}, {}, {}
    frequency = Counter()
    for i, (text, group) in enumerate(zip(texts, group_ids)):
        if not text:
            raise ValueError("空题面")
        for identity in (group if isinstance(group, (tuple, list)) else [group]):
            if identity is not None and identity != "":
                join(i, groups.setdefault(identity, i))
        if text in exact:
            join(i, exact[text])
            continue
        exact[text] = i
        words = re.findall(r"\w+|[^\w\s]", text)
        if len(words) >= 5:
            pieces = {tuple(words[j:j + 5]) for j in range(len(words) - 4)}
            grams[i] = pieces
            frequency.update(pieces)
    postings = defaultdict(list)
    for i, pieces in grams.items():
        prefix = sorted(pieces, key=lambda p: (frequency[p], p))[:len(pieces) // 10 + 1]
        candidates = set()
        for p in prefix:
            candidates.update(postings[p])
            postings[p].append(i)
        for j in candidates:
            other = grams[j]
            if 10 * min(len(other), len(pieces)) < 9 * max(len(other), len(pieces)):
                continue
            if 19 * len(pieces & other) >= 9 * (len(pieces) + len(other)):
                join(i, j)
    return [root(i) for i in range(len(texts))]


def _stratified(rows, count):
    """按余数法分配各层名额，层内保留散列顺序。"""
    if not 0 < count <= len(rows):
        raise ValueError(f"题簇不足，需 {count}，有 {len(rows)}")
    strata = Counter(str(row.get("stratum", "")) for row in rows)
    quota = {s: n * count // len(rows) for s, n in strata.items()}
    order = sorted(strata, key=lambda s: (-(strata[s] * count % len(rows)), s))
    for s in order[:count - sum(quota.values())]:
        quota[s] += 1
    chosen, rest = [], []
    for row in rows:
        s = str(row.get("stratum", ""))
        if quota[s]:
            chosen.append(row)
            quota[s] -= 1
        else:
            rest.append(row)
    return chosen, rest


def split_rows(rows, case, sizes, history, excluded):
    history, excluded = list(history), list(excluded)
    all_rows = list(rows) + [r if isinstance(r, dict) else {"text": r} for r in history + excluded]
    texts = [norm(r["text"]) for r in all_rows]
    roots = _components(texts, [r.get("group") for r in all_rows])
    offset = len(rows) + len(history)
    old, banned = set(roots[len(rows):offset]), set(roots[offset:])
    representatives = {}
    for i, row in enumerate(rows):
        r = roots[i]
        identity = digest(f"{case}|{row['source']}|{texts[i]}")
        if r not in representatives or identity < representatives[r]["key"]:
            representatives[r] = dict(row, key=identity)
    clean = {v["key"]: v for c, v in representatives.items() if c not in banned}
    unavailable = banned | old
    fresh = sorted((v for c, v in representatives.items() if c not in unavailable), key=lambda r: r["key"])
    nfit, ntune, nplan, njudge = sizes
    if len(fresh) < nplan + njudge or len(clean) < sum(sizes):
        raise ValueError(f"去重后合规题簇 {len(clean)}/{sum(sizes)}，新题 {len(fresh)}/{nplan+njudge}")
    reserve, _ = _stratified(fresh, nplan + njudge)
    for row in reserve:
        del clean[row["key"]]
    plan, judge = _stratified(reserve, nplan)
    fit, rest = _stratified([clean[k] for k in sorted(clean)], nfit)
    tune, _ = _stratified(rest, ntune)
    splits = dict(fit=fit, tune=tune, plan=plan, judge=judge)
    report = {"input": len(rows), "clusters": len(representatives), "old": len(old & representatives.keys()),
              "excluded": len(banned & representatives.keys()), "fresh": len(fresh),
              "history_rows": len(history), "excluded_rows": len(excluded),
              "counts": {s: len(part) for s, part in splits.items()},
              "keys": {s: digest("\n".join(r["key"] for r in part)) for s, part in splits.items()}}
    return splits, report


def _bootstrap(columns):
    n = len(next(iter(columns.values())))
    if not n or any(len(v) != n or not all(map(math.isfinite, v)) for v in columns.values()):
        raise ValueError("区间缺少配对或含非有限值")
    rng = random.Random(BOOT_SEED)
    draws = {name: [] for name in columns}
    for _ in range(REPS):
        indices = rng.choices(range(n), k=n)
        for name, values in columns.items():
            draws[name].append(sum(map(values.__getitem__, indices)) / n)
    result = {}
    for name, samples in draws.items():
        samples.sort()
        result[name] = {"mean": statistics.fmean(columns[name]), "lo95": samples[249],
                        "hi95": samples[9749], "upper95": samples[9499]}
    return result


def paired_ci(values):
    return _bootstrap({"d": list(values)})["d"]


def _power(differences, seed_means, delta, formal_n):
    seed_sd = statistics.stdev(seed_means)
    sd_upper = max(.003, seed_sd * math.sqrt(2 / chi2_ppf(.20, 2)))
    variance = statistics.variance(differences)
    se = math.sqrt(variance / formal_n + sd_upper ** 2 / len(SEEDS))
    gate = max(delta, 1.96 * se)
    return {"formal_n": formal_n, "seed_sd": seed_sd, "seed_sd_upper": sd_upper, "question_variance": variance,
            "se": se, "threshold": gate, "power": statistics.NormalDist().cdf((2 * delta - gate) / se)}


def _wilson(hits, n):
    z = statistics.NormalDist().inv_cdf(.95)
    p = hits / n
    return (p + z*z/(2*n) + z*math.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)


def _summaries(rows, method, arms):
    """按臂记录分子、分母、方法相对该臂改正和改错数。"""
    tables = {}
    for row in rows:
        for dim, group in [("all", "all"), *row["groups"].items()]:
            cell = tables.setdefault(dim, {}).setdefault(str(group), {}).setdefault(
                str(row["seed"]), {"n": 0, "u": 0, "arms": {a: [0, 0, 0] for a in arms}})
            cell["n"] += 1
            cell["u"] += int(row["u"])
            for arm, value in row["scores"].items():
                counts = cell["arms"][arm]
                counts[0] += int(value)
                counts[1] += value < row["scores"][method]
                counts[2] += value > row["scores"][method]
    return tables


def evaluate(rows, method, baseline, ablation, delta, formal_n, mechanism_ok, stage):
    if stage not in ("plan", "judge") or not rows or method in (baseline, ablation):
        raise ValueError("阶段、数据或对照错误")
    arms = list(rows[0]["scores"])
    if not {method, baseline, ablation} <= set(arms):
        raise ValueError("缺主臂或对照")
    clusters = defaultdict(dict)
    for row in rows:
        scores, seed = row["scores"], row["seed"]
        cluster = clusters[row["key"]]
        if (not row["key"] or seed not in SEEDS or seed in cluster or scores.keys() != set(arms)
                or row["u"] not in (0, 1) or any(x not in (0, 1) for x in scores.values())
                or (row["u"] and scores[baseline])):
            raise ValueError("臂、题键、种子、机会或二元分值不合法")
        cluster[seed] = row
    n = len(clusters)
    if n < 2 or any(set(c) != set(SEEDS) for c in clusters.values()):
        raise ValueError("独立题簇不足或三种子不齐")
    grouped = [clusters[k] for k in sorted(clusters)]
    events = [sum(row["u"] for row in c.values()) / len(SEEDS) for c in grouped]
    diffs, seeds = {}, {}
    for arm in arms:
        if arm == method:
            continue
        by_seed = {s: [int(c[s]["scores"][method]) - int(c[s]["scores"][arm]) for c in grouped] for s in SEEDS}
        diffs[arm] = [sum(d) / len(SEEDS) for d in zip(*by_seed.values())]
        seeds[arm] = {s: statistics.fmean(d) for s, d in by_seed.items()}
    for i, c in enumerate(grouped):
        for row in c.values():
            row["cluster_delta"] = {a: d[i] for a, d in diffs.items()}
    intervals = _bootstrap(dict(diffs, __opportunity=events))
    u = intervals.pop("__opportunity")
    hits = sum(x > 0 for x in events)
    u.update(any_seed_count=hits, numerator=sum(int(r["u"]) for r in rows), denominator=len(rows),
             line=2 * delta, upper_gate=max(u["upper95"], _wilson(hits, n) if hits < 20 else 0.0))
    power = _power(diffs[baseline], list(seeds[baseline].values()), delta, formal_n)
    main = intervals[baseline]
    if u["upper_gate"] < u["line"]:
        decision = "PREMISE_FAILED"
    elif stage == "plan":
        decision = "OPEN_JUDGE"
    elif main["upper95"] < 0:
        decision = "HARM"
    elif power["power"] < .80:
        decision = "UNDERPOWERED"
    elif (u["mean"] >= u["line"] and main["mean"] > 0 and intervals[ablation]["mean"] > 0 and mechanism_ok):
        decision = "PRIORITY"
    else:
        decision = "INCONCLUSIVE"
    return {"stage": stage, "decision": decision, "n": n, "method": method, "baseline": baseline,
            "ablation": ablation, "delta": delta, "mechanism_ok": mechanism_ok, "u": u,
            "u_uncertain": u["lo95"] <= u["line"] <= max(u["hi95"], u["upper_gate"]),
            "power_primary_only": power, "paired": intervals, "by_seed_delta": seeds,
            "counts_order": ["correct", "method_fix", "method_break"], "tables": _summaries(rows, method, arms),
            "total": {a: [sum(int(r["scores"][a]) for r in rows), len(rows)] for a in arms},
            "disagreement": {a: sum(r["scores"][a] != r["scores"][method] for r in rows) / len(rows)
                             for a in arms}, "bootstrap": [BOOT_SEED, REPS]}


def _atomic(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _identity(case):
    command = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    files = [*sorted((ROOT / "work3").glob("*.py")), ROOT / "scripts" / f"run_{case}_pilot.sh",
             ROOT / "research/protocols" / f"{case}_pilot_v1.md"]
    hashes = {str(p.relative_to(ROOT)): fingerprint(p)["sha256"] for p in files if p.is_file()}
    packages = {}
    for name in ("torch", "numpy", "transformers", "vllm", "pyarrow", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"case": case, "protocol": case + "_pilot_v1", "commit": command.stdout.strip() or None,
            "python": platform.python_version(), "packages": packages, "code_sha256": digest(_json(hashes)),
            "protocol_sha256": hashes.get(str(files[-1].relative_to(ROOT))), "seeds": SEEDS}


def _snapshot():
    try:
        command = subprocess.run(["nvidia-smi", "--query-gpu=index,power.draw,memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if command.returncode == 0:
            return [r.split(", ") for r in command.stdout.splitlines()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


class PilotRun:
    """运行目录独占。只将主动登记的 JSON 与本阶段匿名行装包。"""

    def __init__(self, path, case):
        self.path = Path(path).resolve()
        self.case = case
        self.started = time.monotonic()
        self.metadata = {}
        self.events = []

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        try:
            self.write("version", _identity(self.case))
            self.stage("start")
        except Exception as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    def stage(self, name, **counts):
        elapsed = time.monotonic() - self.started
        event = {"name": name, "elapsed_s": elapsed, "timestamp": time.time(),
                 "gpu_index_watts_mib_pct": _snapshot(), "counts": counts}
        self.events.append(event)
        self.write("events", self.events)
        print(f"[{self.case}] {elapsed:.1f}s {name} {_json(counts)}", flush=True)

    def write(self, name, obj):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("非法记录名")
        content = _json(obj).encode("ascii")
        _atomic(self.path / (name + ".json"), content)
        self.metadata[name] = json.loads(content)

    def pack(self, stage, metrics, rows):
        directory = self.path / ("return_" + stage)
        directory.mkdir()
        self.stage("return_" + stage, rows=len(rows))
        raw = _json(metrics).encode("ascii")
        _atomic(self.path / (stage + "_metrics.json"), raw)
        payload = "".join(_json(row) + "\n" for row in rows).encode("ascii")
        _atomic(self.path / (stage + "_rows.jsonl.gz"), gzip.compress(payload, mtime=0))
        document = {"stage": stage, **self.metadata, "metrics": metrics, "rows": rows}
        encoded = base64.b64encode(gzip.compress(_json(document).encode("ascii"), mtime=0))
        index = {"encoding": "base64(gzip(JSON))", "bytes": len(encoded),
                 "sha256": hashlib.sha256(encoded).hexdigest(), "parts": []}
        for offset in range(0, len(encoded), PART_BYTES):
            part = encoded[offset:offset + PART_BYTES]
            filename = f"part-{offset // PART_BYTES:05d}.txt"
            _atomic(directory / filename, part)
            index["parts"].append({"file": filename, "bytes": len(part), "sha256": hashlib.sha256(part).hexdigest()})
        _atomic(directory / "index.json", _json(index).encode("ascii"))
        print(f"{directory.name} {index['bytes']} {index['sha256']}", flush=True)

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            return False
        log = "".join(traceback.format_exception(exc_type, exc, tb)).encode("utf-8", "replace")
        _atomic(self.path / "failure.log", log)
        # 原始异常可能含绝对路径、原题、模型输出。只回传代码位置和本地诊断摘要。
        frames = traceback.extract_tb(tb)
        location = [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                    for f in frames if f.filename.startswith(str(ROOT))][-8:]
        self.pack("stop", {"decision": "STOP", "error": exc_type.__name__, "location": location,
                           "last_stage": self.events[-1]["name"] if self.events else "init",
                           "failure_log": fingerprint(self.path / "failure.log")}, [])
        return False
