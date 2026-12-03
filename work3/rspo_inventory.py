"""S0 of the retrieval-smoothing diagnostic: the read-only inventory R1 to R9 (CPU only, no model is loaded) and the
refusals checked before anything is written. Standard library and subprocesses only.

Frozen protocol: research/protocols/rspo_diag_v1.md (section 3).
"""

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from work3.answer_prior import EXPECTED_ROWS, PREPARE_ID, PREPARE_SUMMARY, model_inputs, versions
from work3.rspo_data import MIN_UNIQUE, inventory_eval_sets, resolve_train, sample_keys_sha256, sample_s1
from work3.rspo_text import DATASETS, N_PER_DATASET, classify_answers
from work3.wiki_rsi_progress import REPO, progress_root

RUN_ID = re.compile(r"rspo-diag-[a-z0-9][a-z0-9-]{0,40}")
GPUS_NEEDED = 4
MAX_USED_MIB = 1024
MIN_TOTAL_MIB = 79000
MIN_FREE_BYTES = 20 * 2**30
MIN_TRANSFORMERS = (4, 51)
BLOCKING = ("R1", "R2", "R3", "R4", "R5", "R9")
ORDER = ("R1", "R1x", "R1b", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9")
POLICY_SPEC = {"model_type": "qwen3", "num_hidden_layers": 36, "hidden_size": 2560}
E5_SPEC = {"model_type": "bert", "hidden_size": 768}
INDEX_DIM = 768
WORKSPACE = "/root/develop/workspace"
DEFAULT_DRZERO = WORKSPACE + "/drzero"
DEFAULT_MODELS_ROOT = WORKSPACE + "/models"
SEARCHR1_REPOS = (WORKSPACE + "/Search-R1", WORKSPACE + "/search-r1")
INTERPRETER_BASES = ("~/miniconda3", "~/anaconda3", "/opt/conda")
INTERPRETER_ENVS = ("drzero", "searchr1")
SECOND_BACKBONES = ("Qwen2.5-3B", "Qwen2.5-3B-Instruct", "Qwen2.5-7B", "Qwen2.5-7B-Instruct", "Qwen3-1.7B",
                    "Qwen3-8B")
ALGORITHMS = {"grpo": "GRPO", "reinforce_plus_plus": "REINFORCE++", "gae": "PPO", "rloo": "RLOO"}
CHAIN_PATTERNS = (("adv_estimator", r"adv_estimator\s*[=:]\s*[\"']?([A-Za-z_+]+)"),
                  ("max_turns", r"\bmax_turns\s*[=:]\s*(\d+)"),
                  ("n_agent", r"n_agent\s*[=:]\s*(\d+)"),
                  ("retriever.topk", r"retriever\.topk\s*[=:]\s*(\d+)"),
                  ("optim.lr", r"optim\.lr\s*[=:]\s*([0-9.eE+-]+)"),
                  ("train_batch_size", r"train_batch_size\s*[=:]\s*(\d+)"))
CHAIN_PACKAGES = ("torch", "transformers", "vllm", "sglang", "verl", "flash_attn", "ray")
VERSION_SCRIPT = """
import importlib.metadata as metadata
import json
found = {}
for name in %r:
    found[name] = None
    for candidate in (name, name.replace("_", "-")):
        try:
            found[name] = metadata.version(candidate)
            break
        except metadata.PackageNotFoundError:
            pass
print(json.dumps(found))
""" % (CHAIN_PACKAGES,)


def drzero_dir():
    return os.environ.get("DRZERO_DIR") or DEFAULT_DRZERO


def parquet_candidates(explicit=None):
    if explicit:
        return [str(explicit)]
    return [DEFAULT_MODELS_ROOT + "/nq_hotpotqa_train/train.parquet",
            drzero_dir() + "/data/nq_hotpotqa_train/train.parquet"]


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- GPUs and refusals

def _integer(value):
    try:
        return int(value)
    except ValueError:
        return None  # "[N/A]" and the like


def parse_gpu_csv(text):
    """`nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits` (MiB)."""
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4 or _integer(parts[0]) is None:
            continue
        rows.append({"index": int(parts[0]), "name": ", ".join(parts[1:-2]), "memory_total": _integer(parts[-2]),
                     "memory_used": _integer(parts[-1])})
    return rows


def parse_apps_csv(text):
    """`nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits`."""
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or _integer(parts[0]) is None:
            continue
        rows.append({"pid": int(parts[0]), "used_memory": _integer(parts[1]), "gpu_uuid": parts[2]})
    return rows


def query_gpus():
    def run(*arguments):
        return subprocess.check_output(["nvidia-smi", *arguments, "--format=csv,noheader,nounits"], text=True,
                                       stderr=subprocess.DEVNULL, timeout=60)

    return {"gpus": run("--query-gpu=index,name,memory.total,memory.used"),
            "apps": run("--query-compute-apps=pid,used_memory,gpu_uuid"),
            "uuids": run("--query-gpu=index,uuid"),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}


def visible_gpu_state(gpu_query=None):
    """The visible GPUs (CUDA_VISIBLE_DEVICES by index or UUID), each with its processes and the device token to
    hand to a worker."""
    found = (gpu_query or query_gpus)()
    rows = parse_gpu_csv(found["gpus"])
    uuids = {}
    for line in found.get("uuids", "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and _integer(parts[0]) is not None:
            uuids[int(parts[0])] = parts[1]
    apps = parse_apps_csv(found.get("apps", ""))
    visible = found.get("visible")
    if visible is None:
        chosen = [(str(row["index"]), row) for row in rows]
    else:
        chosen = []
        for token in [part.strip() for part in visible.split(",") if part.strip()]:
            if token.isdigit():
                match = [row for row in rows if row["index"] == int(token)]
            else:
                match = [row for row in rows if token.startswith("GPU-") and
                         uuids.get(row["index"], "").startswith(token)]
            if not match:
                break  # CUDA stops at the first entry it cannot resolve
            chosen.append((token, match[0]))
    return [{**row, "device": token, "uuid": uuids.get(row["index"]),
             "apps": [app for app in apps if app["gpu_uuid"] == uuids.get(row["index"])]} for token, row in chosen]


def git_porcelain(repo):
    return subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True, timeout=120)


def pre_start_refusals(run_id, run_dir, repo, gpu_query=None):
    """Reasons to refuse before writing anything (arguments themselves are checked by the command line)."""
    reasons = []
    if not RUN_ID.fullmatch(run_id or ""):
        reasons.append(f"run name {run_id!r} does not match rspo-diag-[a-z0-9][a-z0-9-]{{0,40}}")
    elif Path(run_dir).exists():
        reasons.append(f"the run directory already exists: {run_dir}")
    try:
        if git_porcelain(repo).strip():
            reasons.append("git status --porcelain is not empty")
    except (OSError, subprocess.SubprocessError) as error:
        reasons.append(f"git status failed: {type(error).__name__}")
    try:
        gpus = visible_gpu_state(gpu_query)
    except (OSError, subprocess.SubprocessError) as error:
        reasons.append(f"nvidia-smi failed: {type(error).__name__}")
        return reasons
    if len(gpus) < GPUS_NEEDED:
        reasons.append(f"{len(gpus)} visible GPUs, {GPUS_NEEDED} are needed")
    busy = [f"GPU {gpu['index']} ({gpu['memory_used']} MiB used, {len(gpu['apps'])} processes)" for gpu in gpus
            if gpu["memory_used"] is None or gpu["memory_used"] > MAX_USED_MIB or gpu["apps"]]
    if busy:
        reasons.append("GPUs are not idle (pause the keep-alive job first): " + ", ".join(busy))
    return reasons


# ----------------------------------------------------------------------------- files

def npy_shape(path):
    """The shape of a .npy file, from its header only."""
    with open(path, "rb") as stream:
        magic = stream.read(8)
        if magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
            raise ValueError(f"{path} is not a supported .npy file")
        length = int.from_bytes(stream.read(2 if magic[6] == 1 else 4), "little")
        header = stream.read(length).decode("latin1" if magic[6] < 3 else "utf-8")
    return tuple(ast.literal_eval(header)["shape"])


def stored_shards(index_root):
    """Manifests of the stored E5 shards under <index_root>/e5, in shard order."""
    manifests = sorted((Path(index_root) / "e5").glob("shard-*.json"), key=lambda path: int(path.stem.split("-")[1]))
    if not manifests:
        raise FileNotFoundError(f"no stored E5 shards under {index_root}/e5")
    shards = []
    for path in manifests:
        manifest, vectors = _load(path), path.with_suffix(".npy")
        if not manifest.get("complete") or not vectors.is_file():
            raise ValueError(f"{path} is incomplete or its vectors are missing")
        shards.append({"manifest": str(path), "vectors": str(vectors), "data": manifest})
    return shards


def thinking_switch(template_text):
    return "hybrid" if "enable_thinking" in template_text else "non_thinking_only"


def chat_template_text(path):
    path = Path(path)
    if (path / "chat_template.jinja").is_file():
        return (path / "chat_template.jinja").read_text(encoding="utf-8")
    config = path / "tokenizer_config.json"
    template = _load(config).get("chat_template") if config.is_file() else None
    if isinstance(template, list):
        template = "\n".join(item.get("template", "") for item in template if isinstance(item, dict))
    return template or None


def _has_tokenizer(path):
    return (path / "tokenizer_config.json").is_file() and any(
        (path / name).is_file() for name in ("tokenizer.json", "vocab.json", "tokenizer.model"))


# ----------------------------------------------------------------------------- R1 to R5

def r1_train(train):
    return {"ok": train["source"] is not None, "source": train["source"], "stats": train["stats"],
            "unique_valid": {name: len(rows) for name, rows in train["rows"].items()}}


def r1x_cross(items, train):
    """R1x: the share of sampled question keys also found in the source that was not chosen."""
    other = train.get("other")
    if not other:
        return {"available": False}
    keys = {name: {row["qkey"] for row in rows} for name, rows in other.items()}
    found = {name: sum(1 for entry in items if entry["dataset"] == name and entry["qkey"] in keys.get(name, ()))
             for name in DATASETS}
    return {"available": True, "chosen": train["source"], "found": found,
            "sampled": {name: sum(1 for entry in items if entry["dataset"] == name) for name in DATASETS},
            "share": sum(found.values()) / len(items) if items else None}


def r1b_eval(data_root):
    return {"sets": inventory_eval_sets(data_root)}


def r2_corpus(corpus, prepare_dir=None):
    prepare_dir = Path(prepare_dir) if prepare_dir else progress_root() / PREPARE_ID
    prepared = _load(prepare_dir / PREPARE_SUMMARY)
    path = Path(corpus).resolve(strict=True)
    offsets = prepare_dir / "offsets.npy"
    recorded = prepared.get("corpus", {})
    checks = {"ready": prepared.get("verdict") == "READY", "path": str(path) == recorded.get("path"),
              "bytes": path.stat().st_size == recorded.get("bytes"),
              "offsets": offsets.is_file() and npy_shape(offsets) == (EXPECTED_ROWS + 1,)}
    return {"ok": all(checks.values()), "checks": checks, "corpus": str(path), "bytes": path.stat().st_size,
            "offsets": str(offsets), "range_sha256": recorded.get("range_sha256")}


def r3_shards(index_root, e5_files, range_sha256):
    shards = stored_shards(index_root)
    manifests = [shard["data"] for shard in shards]
    rows = sum(manifest.get("rows", 0) for manifest in manifests)
    checks = {"model": all(manifest.get("model_sha256") == e5_files for manifest in manifests),
              "corpus": range_sha256 is not None and all(
                  manifest.get("corpus_range_sha256") == range_sha256 for manifest in manifests),
              "rows": rows == EXPECTED_ROWS, "dim": all(manifest.get("dim") == INDEX_DIM for manifest in manifests)}
    return {"ok": all(checks.values()), "checks": checks, "shards": len(shards), "rows": rows,
            "shard_rows": [manifest.get("rows") for manifest in manifests],
            "protocol": sorted({str(manifest.get("protocol")) for manifest in manifests}),
            "encoder_version": sorted({str(manifest.get("encoder_version")) for manifest in manifests})}


def r4_policy(policy):
    path = Path(policy).resolve(strict=True)
    config = _load(path / "config.json")
    _, files = model_inputs(path)  # raises when there are no safetensors files
    template = chat_template_text(path)
    checks = {**{name: config.get(name) == value for name, value in POLICY_SPEC.items()},
              "tokenizer": _has_tokenizer(path), "chat_template": template is not None}
    return {"ok": all(checks.values()), "checks": checks, "path": str(path),
            "config": {name: config.get(name) for name in POLICY_SPEC},
            "thinking_switch": thinking_switch(template or ""), "files": files}


def r5_e5(e5):
    path = Path(e5).resolve(strict=True)
    config = _load(path / "config.json")
    _, files = model_inputs(path)
    checks = {name: config.get(name) == value for name, value in E5_SPEC.items()}
    return {"ok": all(checks.values()), "checks": checks, "path": str(path),
            "config": {name: config.get(name) for name in E5_SPEC}, "files": files}


# ----------------------------------------------------------------------------- R6 training chain (record only)

def extract_chain_settings(text):
    return [{"key": key, "value": match.group(1)} for key, pattern in CHAIN_PATTERNS
            for match in re.finditer(pattern, text)]


def classify_algorithm(value):
    return ALGORITHMS.get(value, value)


def _repo_settings(root, max_depth=4):
    """{key: {value: [files]}} over the *.sh and *.yaml files at most `max_depth` levels below `root`."""
    table = {}
    for current, directories, files in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        directories[:] = sorted(name for name in directories if name != ".git") if depth < max_depth - 1 else []
        for name in sorted(files):
            path = Path(current) / name
            if not name.endswith((".sh", ".yaml")):
                continue
            try:
                if path.stat().st_size > 1 << 20:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            relative = path.relative_to(root).as_posix()
            for found in extract_chain_settings(text):
                listed = table.setdefault(found["key"], {}).setdefault(found["value"], [])
                if relative not in listed:
                    listed.append(relative)
    return table


def version_tuple(text):
    numbers = []
    for piece in str(text).split("."):
        match = re.match(r"\d+", piece)
        if match is None:
            break
        numbers.append(int(match.group()))
        if match.group() != piece:
            break
    return tuple(numbers)


def version_at_least(text, minimum):
    return bool(text) and version_tuple(text)[:len(minimum)] >= tuple(minimum)


def interpreter_versions(python, timeout=60):
    """Package versions seen by another interpreter, read from metadata without importing the packages."""
    try:
        done = subprocess.run([str(python), "-I", "-c", VERSION_SCRIPT], capture_output=True, text=True,
                              timeout=timeout)
        if done.returncode:
            return {"error": done.stderr[-500:]}
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}


def _git_head(root):
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL, timeout=30).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def r6_chain(searchr1_dir=None, chain_pythons=(), drzero=None, searchr1_repos=SEARCHR1_REPOS,
             bases=INTERPRETER_BASES, probe=interpreter_versions):
    repos = [("drzero", drzero or drzero_dir())] + ([("searchr1", searchr1_dir)] if searchr1_dir else []) + \
        [("searchr1", path) for path in searchr1_repos]
    found, seen = [], set()
    for kind, path in repos:
        root = Path(path)
        if not root.is_dir() or root.resolve() in seen:
            continue
        seen.add(root.resolve())
        settings = _repo_settings(root)
        found.append({"kind": kind, "path": str(root), "head": _git_head(root), "has_verl": (root / "verl").is_dir(),
                      "algorithms": sorted({classify_algorithm(value) for value in settings.get("adv_estimator", {})}),
                      "settings": settings})
    pythons = [str(item) for item in chain_pythons or ()] + [
        str(Path(os.path.expanduser(base)) / "envs" / env / "bin" / "python") for base in bases
        for env in INTERPRETER_ENVS]
    interpreters = {path: probe(path) for path in dict.fromkeys(pythons) if os.path.isfile(path)}
    chain = "none"
    usable = [path for path, found_versions in interpreters.items() if found_versions.get("verl") and
              version_at_least(found_versions.get("transformers"), MIN_TRANSFORMERS)]
    for repo in found:  # Dr. Zero first, then the Search-R1 repositories
        if repo["has_verl"] and usable:
            chain = {"kind": repo["kind"], "repo": repo["path"], "python": usable[0]}
            break
    return {"repositories": found, "interpreters": interpreters, "chain": chain}


# ----------------------------------------------------------------------------- R7 and R8 (record only)

def r7_checkpoints(searchr1_ckpt=None, drzero=None, workspace=WORKSPACE):
    if searchr1_ckpt:
        candidates = [Path(searchr1_ckpt)]
    else:
        found = {}
        for pattern in ("*", "*/*", "models/*"):
            for path in Path(workspace).glob(pattern):
                name = path.name.lower()
                if path.is_dir() and all(part in name for part in ("search", "r1", "3b", "grpo")) and \
                        (path / "config.json").is_file():
                    found[str(path)] = path
        candidates = sorted(found.values(), key=lambda path: (0 if "v0.3" in path.name.lower() else 1,
                                                              1 if "-it-" in path.name.lower() else 0, str(path)))
    result = {"candidates": [str(path) for path in candidates], "selected": None, "usable": False, "reason": None}
    if candidates:
        path = candidates[0]
        result["selected"] = str(path)
        try:
            model_type = _load(path / "config.json").get("model_type")
            usable = model_type == "qwen2" and _has_tokenizer(path) and chat_template_text(path) is not None
            result.update(model_type=model_type, usable=usable,
                          reason=None if usable else "not a qwen2 model with a tokenizer and a chat template")
        except (OSError, ValueError, AttributeError) as error:
            result["reason"] = f"{type(error).__name__}: {error}"[:500]
    else:
        result["reason"] = "no matching checkpoint directory"
    solvers = Path(drzero or drzero_dir()) / "checkpoints" / "dr-zero"
    result["dr_zero_solvers"] = sorted(str(path) for path in solvers.rglob("solver_iter*_hf") if path.is_dir()) \
        if solvers.is_dir() else []
    return result


def r8_backbones(models_root=None):
    root = Path(models_root or DEFAULT_MODELS_ROOT)
    directories = {path.name.lower(): path for path in sorted(root.iterdir()) if path.is_dir()} \
        if root.is_dir() else {}
    rows = []
    for name in SECOND_BACKBONES:
        path = directories.get(name.lower())
        if path is None:
            continue
        try:
            model_type = _load(path / "config.json").get("model_type")
        except (OSError, ValueError, AttributeError):
            model_type = None
        rows.append({"name": name, "path": str(path), "model_type": model_type,
                     "safetensors": bool(list(path.glob("*.safetensors")))})
    return {"candidates": rows, "second_backbone": rows[0]["name"] if rows else "none"}


# ----------------------------------------------------------------------------- R9 environment

def _memory_kib(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return {}
    return {match.group(1): int(match.group(2)) for match in
            re.finditer(r"^(MemTotal|MemAvailable):\s+(\d+) kB", text, flags=re.MULTILINE)}


def r9_env(run_dir=None, gpus=None, found_versions=None, free_bytes=None, meminfo="/proc/meminfo"):
    gpus = visible_gpu_state() if gpus is None else gpus
    found_versions = versions() if found_versions is None else found_versions
    probe = Path(run_dir or REPO)
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free if free_bytes is None else free_bytes
    checks = {"gpus": len(gpus) >= GPUS_NEEDED,
              "gpu_memory": len(gpus) >= GPUS_NEEDED and all(
                  (gpu["memory_total"] or 0) >= MIN_TOTAL_MIB for gpu in gpus[:GPUS_NEEDED]),
              "disk": free >= MIN_FREE_BYTES,
              "packages": all(found_versions.get(name) for name in ("vllm", "torch", "transformers")),
              "transformers": version_at_least(found_versions.get("transformers"), MIN_TRANSFORMERS)}
    return {"ok": all(checks.values()), "checks": checks,
            "gpus": [{key: gpu.get(key) for key in ("index", "name", "memory_total", "device")} for gpu in gpus],
            "cpus": os.cpu_count(), "memory_kib": _memory_kib(meminfo), "disk_free_bytes": free,
            "versions": found_versions}


# ----------------------------------------------------------------------------- S0

CHECKS = {
    "R1b": lambda args, found, run_dir: r1b_eval(args.data_root),
    "R2": lambda args, found, run_dir: r2_corpus(args.corpus),
    "R3": lambda args, found, run_dir: r3_shards(args.index_root, found["R5"]["files"], found["R2"]["range_sha256"]),
    "R4": lambda args, found, run_dir: r4_policy(args.policy),
    "R5": lambda args, found, run_dir: r5_e5(args.e5),
    "R6": lambda args, found, run_dir: r6_chain(args.searchr1_dir, args.chain_python),
    "R7": lambda args, found, run_dir: r7_checkpoints(args.searchr1_ckpt),
    "R8": lambda args, found, run_dir: r8_backbones(args.models_root),
    "R9": lambda args, found, run_dir: r9_env(run_dir),
}


def _failure(error):
    return {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000]}


def run_s0(args, run_dir=None, n_per_dataset=N_PER_DATASET, min_unique=MIN_UNIQUE, checks=None):
    """(inventory, passed, reasons). Also draws the S1 sample and records the hash of its question keys.
    The keyword arguments other than run_dir exist for the dry run and the tests; the entry uses the defaults."""
    checks = {**CHECKS, **(checks or {})}
    found, train = {}, None
    try:
        train = resolve_train(args.data_root, parquet_candidates(args.searchr1_train), min_unique)
        found["R1"] = r1_train(train)
    except Exception as error:
        found["R1"] = _failure(error)
    for name in ("R1b", "R2", "R4", "R5", "R3", "R6", "R7", "R8", "R9"):  # R3 needs R2 and R5
        try:
            found[name] = checks[name](args, found, run_dir)
        except Exception as error:
            found[name] = _failure(error)
    sample = None
    if found["R1"].get("ok"):
        items = sample_s1(train["rows"], n_per_dataset)
        labels = [classify_answers(entry["golden"]) for entry in items]
        sample = {"keys_sha256": sample_keys_sha256(items),
                  "counts": {name: sum(1 for entry in items if entry["dataset"] == name) for name in DATASETS},
                  "eligible": sum(label["eligible"] for label in labels),
                  "yes_no": sum(label["yes_no"] for label in labels)}
        found["R1x"] = r1x_cross(items, train)
    else:
        found["R1x"] = {"available": False}
    inventory = {name: found[name] for name in ORDER}
    inventory["sample"] = sample
    reasons = [f"{name}: " + (found[name].get("error") or "failed " + json.dumps(
        {key: value for key, value in found[name].get("checks", {}).items() if not value} or
        {"source": found[name].get("source")})) for name in BLOCKING if not found[name].get("ok")]
    return inventory, not reasons, reasons
