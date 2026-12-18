"""Read-only inventory of the factory machine before the next experiments (CPU only, no network; nothing outside
the output directory is written): Python environments and package versions, import checks of the verl training
chains, the running keep-alive training (processes, logs, checkpoints), base models and checkpoints, datasets with
sizes and row counts, disks, GPUs and their processes, the kernel features a code sandbox needs, and the repository
commit with the code fingerprint. Ends with an available / missing / unknown table per asset and an ASCII return
bundle in the format of rspo_bundle.

Guide: docs/factory/asset_inventory.md
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from work3.asset_formats import (REDACTED, FormatError, count_lines, csv_rows, expand, faiss_header,
                                 faiss_header_bytes, npy_shape, number, overrides, parquet_bytes, parquet_footer,
                                 parse_mounts, parse_stat, path_values, redact_args, safetensors_bytes,
                                 safetensors_summary, shell_variables, smi_versions)
from work3.rspo_bundle import PART_MAX, build, parse, part_names, split
from work3.wiki_rsi_progress import REPO, progress_root

SCHEMA = "work3-asset-inventory-v1"
READINESS_SCHEMA = "work3-asset-readiness-v1"
EXPERIMENT = "asset_inventory"
EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
OUT_NAME = "asset-inventory"
OWN_NAMES = re.compile(r"inventory\.json|readiness\.json|return_bundle(\.part\d+of\d+)?\.txt|scratch-[\w-]+")
WORKSPACE = "/root/develop/workspace"
# Every file the inventory's code consists of (the shell entry included); documents and tests are outside.
CODE_FILES = ("scripts/run_asset_inventory.sh", "work3/asset_formats.py", "work3/asset_inventory.py",
              "work3/rspo_bundle.py", "work3/wiki_rsi_progress.py")
CONDA_BASES = ("~/miniconda3", "~/anaconda3", "~/miniforge3", "/opt/conda", "/root/miniconda3", "/root/anaconda3",
               "/mnt/wh/miniconda3", "/usr/local/miniconda3")
CONDA_REGISTRY = "~/.conda/environments.txt"
SYSTEM_PYTHONS = ("/usr/bin/python3", "/usr/local/bin/python3")
LISTED = ("/", "/data", "/mnt", "/root", "/root/develop")
PACKAGES = ("torch", "torchvision", "transformers", "tokenizers", "accelerate", "peft", "trl", "deepspeed", "vllm",
            "sglang", "sgl-kernel", "flashinfer-python", "flash-attn", "xformers", "triton", "verl", "ray",
            "tensordict", "hydra-core", "omegaconf", "codetiming", "datasets", "pyarrow", "pandas", "numpy",
            "safetensors", "sentencepiece", "huggingface-hub", "faiss-gpu", "faiss-gpu-cu12", "faiss-cpu",
            "sentence-transformers", "pyserini", "fastapi", "uvicorn", "uvloop", "math-verify", "latex2sympy2",
            "sympy", "pylatexenc", "alfworld", "textworld", "gymnasium", "liger-kernel", "compressed-tensors",
            "qwen-agent", "wandb", "swanlab")
TRAINING_PACKAGES = ("verl", "vllm", "sglang", "peft")
WANTED_MODELS = ("Qwen2.5-3B", "Qwen2.5-3B-Instruct", "Qwen2.5-7B", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct",
                 "Qwen2.5-32B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-Math-1.5B", "Qwen2.5-Math-7B",
                 "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-4B-Base", "Qwen3-8B", "Qwen3-8B-Base", "Qwen3-14B",
                 "Qwen3-32B", "Llama-3.2-3B", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct", "e5-base-v2",
                 "Qwen3-Embedding-0.6B")
POLICY_MODELS = ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Math-7B",
                 "Qwen3-4B", "Qwen3-4B-Base", "Qwen3-8B")
# (key, "dir" / "file" / "any", pattern on the lower-case name, pattern on the parent directory's name or None)
DATA_RULES = (
    ("math.rlvr_math", "file", r"math\.parquet", r"continual"),
    ("math.rlvr_math", "dir", r"rlvr[-_]?math", None),
    ("math.rlvr_ifeval", "file", r"if\.parquet", r"continual"),
    ("math.rlvr_ifeval", "dir", r"rlvr[-_]?ifeval", None),
    ("math.hendrycks_math", "dir", r"hendrycks[-_]math|competition[-_]math", None),
    ("math.gsm8k", "dir", r"gsm8k", None),
    ("math.math500", "any", r"math[-_]?500", None),
    ("math.aime", "any", r"(?<![a-z])aime(?![a-z])", None),
    ("math.amc", "any", r"(?<![a-z])amc(?![a-z])", None),
    ("math.rl_sets", "dir", r"dapo|deepscaler|openr1[-_]math|numinamath|big[-_]math|skywork[-_]or1|polaris", None),
    ("code.code_contests", "dir", r"code[-_]?contests", None),
    ("code.humaneval", "any", r"humaneval", None),
    ("code.mbpp", "any", r"(?<![a-z])mbpp", None),
    ("code.livecodebench", "any", r"livecodebench|code[-_]generation[-_]lite", None),
    ("code.rl_sets", "dir", r"deepcoder|kodcode|primeintellect|(?<![a-z])taco(?![a-z])|codeparrot[-_]+apps", None),
    ("agent.alfworld", "dir", r"json_2\.1\.1|alfworld", None),
    ("agent.webshop", "dir", r"webshop", None),
    ("agent.tool_calling", "dir", r"bfcl|toolace|xlam|apigen|tau[-_]?bench|tau2[-_]bench|toolbench", None),
    ("search.wiki18_corpus", "file", r"wiki[-_]?18.*\.jsonl|psgs_w100\.tsv", None),
    ("search.e5_index", "file", r".*e5.*\.index", None),
    ("search.answer_prior_vectors", "dir", r"answer[-_]prior[-_]index", None),
    ("qa.nq_hotpotqa_train", "dir", r"nq[-_]hotpotqa[-_]train", None),
)
DATA_KEYS = tuple(dict.fromkeys([rule[0] for rule in DATA_RULES] + ["qa.flashrag"]))
QA_SETS = ("nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle")
SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "dist-packages", "envs", "pkgs", "wandb", "blobs",
             "lost+found"}
WEIGHT = re.compile(r"\.safetensors$|^pytorch_model.*\.bin$|^model.*\.bin$|^consolidated.*\.pth$")
STEP_DIR = re.compile(r"global_step_(\d+)")
STEP_SECONDS = re.compile(r"timing_s/step[\"']?\s*[:=]\s*([0-9.]+)")
STEP_NUMBER = re.compile(r"(?:^|[\s,{(])[\"']?step[\"']?\s*[:=]\s*(\d+)")
SPLIT = re.compile(r"(?<![a-z])(train|valid|validation|dev|test|eval)(?![a-z])")
DOTTED = re.compile(r"[+~]{0,2}[A-Za-z_]\w*(?:\.\w+)+")
SERVER_GLOBS = ("search_r1/search/retrieval_server.py", "search/retrieval_server.py", "*/search/retrieval_server.py")
ROLES = (("verl_driver", re.compile(r"main_ppo")),
         ("retriever", re.compile(r"retrieval_server|retrieval_launch")),
         ("sglang", re.compile(r"sglang")),
         ("vllm", re.compile(r"vllm")),
         ("ray", re.compile(r"(^|\s|/)ray(::|let\b)|gcs_server|default_worker\.py|ray/dashboard")),
         ("torchrun", re.compile(r"torch\.distributed\.run|torchrun|deepspeed|accelerate launch")),
         ("trainer", re.compile(r"train[\w.-]*\.(py|sh)\b|continual_rlvr|run_p0\.sh")))
GIB = 1 << 30
LIMITS = {"hash_bytes": 64 << 20, "head_bytes": 1 << 20, "count_file_bytes": 2 * GIB, "count_total_bytes": 8 * GIB,
          "log_tail_bytes": 4 << 20, "dir_files": 20000, "dir_seconds": 120, "listed": 40, "matches": 12}
GPUS_NEEDED, MIN_GPU_MIB, MIN_RUN_FREE, MIN_CPUS = 4, 79000, 100 * GIB, 64
SMI_GPU = ("index", "name", "memory.total", "memory.used", "utilization.gpu", "power.draw", "power.limit", "uuid")
SMI_APP = ("pid", "process_name", "used_memory", "gpu_uuid")
GIT_ENV = {"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}

META_MARK, IMPORT_MARK, SANDBOX_MARK = "WORK3_ASSET_META ", "WORK3_ASSET_IMPORTS ", "WORK3_ASSET_SANDBOX "
META_SCRIPT = r'''
import json, sys
try:
    from importlib import metadata
except ImportError:
    metadata = None
found = {}
for name in json.loads(sys.argv[1]) if metadata is not None else ():
    for candidate in (name, name.replace("-", "_")):
        try:
            found[name] = metadata.version(candidate)
            break
        except Exception:
            continue
print("WORK3_ASSET_META " + json.dumps({"python": sys.version.split()[0], "prefix": sys.prefix, "packages": found}))
'''
IMPORT_SCRIPT = r'''
import importlib, json, os, sys, time
repo = sys.argv[1] if len(sys.argv) > 1 else ""
if repo:
    sys.path.insert(0, repo)
facts = {"version": sys.version.split()[0], "repo": repo or None, "modules": {}}
KEYS = ("multi_turn", "tool_config_path", "interaction_config_path", "lora_rank", "use_kl_loss", "kl_loss_type",
        "adv_estimator", "use_dynamic_bsz", "ulysses_sequence_parallel_size", "custom_reward_function",
        "reward_manager", "max_assistant_turns", "val_before_train", "max_actor_ckpt_to_keep", "load_format")

def clip(text, limit=300):
    text = str(text)
    return text if len(text) <= limit else text[:limit - 3] + "..."

def listing(directory):
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return None
    return [name[:-3] if name.endswith(".py") else name for name in names if not name.startswith(("_", "."))
            and (name.endswith(".py") or os.path.isdir(os.path.join(directory, name)))][:60]

def verl_facts(module):
    base = os.path.dirname(module.__file__)
    config, keys, files = os.path.join(base, "trainer", "config"), {}, []
    for current, _, names in os.walk(config):
        for name in sorted(names):
            if not name.endswith(".yaml"):
                continue
            path = os.path.join(current, name)
            files.append(os.path.relpath(path, config))
            try:
                with open(path, encoding="utf-8", errors="replace") as stream:
                    text = stream.read(1 << 20)
            except OSError:
                continue
            for key in KEYS:
                if key + ":" in text:
                    keys.setdefault(key, []).append(os.path.relpath(path, config))
    found = {"config_files": files[:60], "config_keys": keys, "tools": listing(os.path.join(base, "tools")),
             "reward_score": listing(os.path.join(base, "utils", "reward_score")),
             "rollout": listing(os.path.join(base, "workers", "rollout"))}
    version = os.path.join(base, "version", "version")
    if os.path.isfile(version):
        with open(version, encoding="utf-8", errors="replace") as stream:
            found["version_file"] = clip(stream.read().strip(), 40)
    return found

def algos_facts(module):
    found = {"functions": sorted(name for name in dir(module) if name.startswith("compute_") and
                                 ("advantage" in name or "policy_loss" in name))[:60]}
    enum = getattr(module, "AdvantageEstimator", None)
    if enum is not None:
        try:
            found["advantage_estimators"] = sorted(str(getattr(item, "value", item)) for item in enum)
        except Exception:
            pass
    for name in ("ADV_ESTIMATOR_REGISTRY", "POLICY_LOSS_REGISTRY"):
        registry = getattr(module, name, None)
        if isinstance(registry, dict):
            found[name.lower()] = sorted(str(key) for key in registry)
    return found

def torch_facts(module):
    found = {"cuda": getattr(getattr(module, "version", None), "cuda", None)}
    try:
        found["cudnn"] = module.backends.cudnn.version()
    except Exception:
        found["cudnn"] = None
    return found

PLAN = (("torch", torch_facts), ("transformers", None), ("peft", None), ("accelerate", None), ("ray", None),
        ("flash_attn", None), ("vllm", None), ("sglang", None), ("tensordict", None), ("hydra", None),
        ("math_verify", None), ("verl", verl_facts), ("verl.trainer.main_ppo", None),
        ("verl.trainer.ppo.core_algos", algos_facts), ("verl.utils.reward_score", None), ("search_r1", None))
for name, extra in PLAN:
    if name.startswith("verl.") and not facts["modules"].get("verl", {}).get("ok"):
        facts["modules"][name] = {"ok": False, "skipped": "verl is not importable"}
        continue
    if name == "search_r1" and not (repo and os.path.isdir(os.path.join(repo, "search_r1"))):
        continue
    started, entry = time.time(), {"ok": False}
    try:
        module = importlib.import_module(name)
        entry["ok"] = True
        version = getattr(module, "__version__", None)
        entry["version"] = clip(version, 60) if version else None
        entry["file"] = clip(getattr(module, "__file__", None) or "", 200) or None
        if extra is not None:
            try:
                entry.update(extra(module))
            except Exception as error:
                entry["facts_error"] = clip(type(error).__name__ + ": " + str(error))
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            raise
        entry["error"] = clip(type(error).__name__ + ": " + str(error))
    entry["seconds"] = round(time.time() - started, 2)
    facts["modules"][name] = entry
sys.stdout.write("\nWORK3_ASSET_IMPORTS " + json.dumps(facts, default=str) + "\n")
'''
SANDBOX_SCRIPT = r'''
import ctypes, json, os, resource, select, struct, time
facts = {"machine": os.uname().machine, "kernel": os.uname().release, "uid": os.getuid(), "euid": os.geteuid()}

def read(path, limit=200):
    try:
        with open(path) as stream:
            return stream.read().replace("\0", "").strip()[:limit]
    except OSError:
        return None

status = read("/proc/self/status", 1 << 16) or ""
for line in status.splitlines():
    key = line.split(":", 1)[0]
    if key in ("CapEff", "CapBnd", "Seccomp", "NoNewPrivs"):
        facts[key] = line.split(":", 1)[1].strip()
for key, path in (("apparmor", "/proc/self/attr/current"),
                  ("max_user_namespaces", "/proc/sys/user/max_user_namespaces"),
                  ("max_net_namespaces", "/proc/sys/user/max_net_namespaces"),
                  ("unprivileged_userns_clone", "/proc/sys/kernel/unprivileged_userns_clone"),
                  ("apparmor_restrict_unprivileged_userns", "/proc/sys/kernel/apparmor_restrict_unprivileged_userns")):
    facts[key] = read(path)
libc = ctypes.CDLL(None, use_errno=True)

class Fprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

def call(function, *args):
    return 0 if function(*args) == 0 else ctypes.get_errno()

def seccomp():
    program = struct.pack("<HBBI", 0x06, 0, 0, 0x7FFF0000)  # one instruction: return ALLOW
    buffer = ctypes.create_string_buffer(program, len(program))
    fprog = Fprog(1, ctypes.addressof(buffer))
    return call(libc.prctl, ctypes.c_int(22), ctypes.c_ulong(2), ctypes.c_ulong(ctypes.addressof(fprog)),
                ctypes.c_ulong(0), ctypes.c_ulong(0))

def nproc():
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    return 0

STEPS = (("userns", lambda: call(libc.unshare, ctypes.c_int(0x10000000))),
         ("net_ipc_uts_pid_ns", lambda: call(libc.unshare, ctypes.c_int(0x40000000 | 0x08000000 | 0x04000000 |
                                                                         0x20000000))),
         ("chroot", lambda: call(libc.chroot, b"/")),
         ("no_new_privs", lambda: call(libc.prctl, ctypes.c_int(38), ctypes.c_ulong(1), ctypes.c_ulong(0),
                                       ctypes.c_ulong(0), ctypes.c_ulong(0))),
         ("seccomp_filter", seccomp),
         ("rlimit_nproc", nproc))
reader, writer = os.pipe()
child = os.fork()
if child == 0:
    os.close(reader)
    steps = {}
    for name, function in STEPS:
        if name in ("net_ipc_uts_pid_ns", "chroot") and not steps["userns"]["ok"]:
            steps[name] = {"ok": False, "error": "needs a user namespace"}
            continue
        started = time.monotonic()
        try:
            code = function()
            steps[name] = {"ok": code == 0, "error": None if code == 0 else os.strerror(code)}
        except Exception as error:
            steps[name] = {"ok": False, "error": (type(error).__name__ + ": " + str(error))[:200]}
        steps[name]["seconds"] = round(time.monotonic() - started, 4)
    os.write(writer, json.dumps(steps).encode())
    os._exit(0)
os.close(writer)
data, deadline = b"", time.monotonic() + 30
while time.monotonic() < deadline:
    ready = select.select([reader], [], [], max(0.0, deadline - time.monotonic()))[0]
    if not ready:
        break
    block = os.read(reader, 65536)
    if not block:
        break
    data += block
try:
    os.kill(child, 9)
except OSError:
    pass
os.waitpid(child, 0)
try:
    facts["steps"] = json.loads(data.decode()) if data else None
except ValueError:
    facts["steps"] = None
print("WORK3_ASSET_SANDBOX " + json.dumps(facts))
'''
SANDBOX_STEPS = ("userns", "net_ipc_uts_pid_ns", "chroot", "no_new_privs", "seccomp_filter")


# ----------------------------------------------------------------------------- small helpers

def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clip(text, limit=300):
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def ascii_json(data):
    return (json.dumps(data, ensure_ascii=True, indent=1, default=str) + "\n").encode("ascii")


def sha256_file(path, limit=None):
    digest, remaining = hashlib.sha256(), limit
    with open(path, "rb") as stream:
        while remaining is None or remaining > 0:
            block = stream.read(4 << 20 if remaining is None else min(4 << 20, remaining))
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest.hexdigest()


def code_fingerprint(root=REPO, files=CODE_FILES):
    """SHA-256 of every code file, sorted by path, combined into one digest (as in the earlier entries)."""
    digests = {path: hashlib.sha256((Path(root) / path).read_bytes()).hexdigest() for path in sorted(files)}
    combined = hashlib.sha256("".join(f"{path}\t{digest}\n" for path, digest in digests.items()).encode("ascii"))
    return combined.hexdigest(), digests


def read_text(path, limit=1 << 20):
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read(limit)
    except OSError:
        return None


def load_json(path, limit=8 << 20):
    try:
        if Path(path).stat().st_size > limit:
            return None
        value = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def git(root, *args, timeout=30):
    try:
        done = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), *args], capture_output=True,
                              text=True, errors="replace", timeout=timeout, env={**os.environ, **GIT_ENV})
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def children(path):
    """The entries of a directory, sorted; empty when it cannot be listed."""
    try:
        return sorted(Path(path).iterdir())
    except OSError:
        return []


def nearest(path):
    probe = Path(path)
    while not os.path.exists(probe) and probe != probe.parent:
        probe = probe.parent
    return probe


def version_tuple(text):
    numbers = []
    for piece in str(text or "").split("."):
        match = re.match(r"\d+", piece)
        if match is None:
            break
        numbers.append(int(match.group()))
        if match.group() != piece:
            break
    return tuple(numbers)


def model_key(name):
    return re.sub(r"[\s_]+", "-", str(name).strip().lower())


def marked_json(text, mark):
    for line in reversed((text or "").splitlines()):
        if line.startswith(mark):
            return json.loads(line[len(mark):])
    raise ValueError("no result line in the output")


def isolated_env(scratch):
    """Environment of the helper interpreters: no GPU, offline, and every cache or temporary file in `scratch`."""
    home, temporary = Path(scratch) / "home", Path(scratch) / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    temporary.mkdir(parents=True, exist_ok=True)
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HOME": str(home), "TMPDIR": str(temporary),
            "XDG_CACHE_HOME": str(home / ".cache"), "XDG_CONFIG_HOME": str(home / ".config"),
            "HF_HOME": str(home / "hf"), "TRITON_CACHE_DIR": str(home / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(home / "inductor"), "MPLCONFIGDIR": str(home / "mpl"),
            "NUMBA_CACHE_DIR": str(home / "numba"), "VLLM_CONFIG_ROOT": str(home / "vllm"),
            "VLLM_CACHE_ROOT": str(home / "vllm-cache"), "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1", "RAY_USAGE_STATS_ENABLED": "0", "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore"}


def run_python(python, script, args=(), mark=None, cwd=None, env=None, timeout=60):
    """Run a helper script with another interpreter (-I -B: isolated, no bytecode written); its marked JSON line."""
    started = time.monotonic()
    try:
        done = subprocess.run([str(python), "-I", "-B", "-c", script, *args], cwd=cwd, env=env, capture_output=True,
                              text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout} s"}
    except OSError as error:
        return {"error": clip(f"{type(error).__name__}: {error}")}
    try:
        found = marked_json(done.stdout, mark)
    except ValueError as error:
        return {"error": clip(f"exit {done.returncode}: {error}; {done.stderr[-400:]}", 600)}
    found["seconds"] = round(time.monotonic() - started, 1)
    return found


# ----------------------------------------------------------------------------- code, system, GPUs, disks

def code_facts(root=REPO):
    fingerprint, digests = code_fingerprint(root)
    porcelain = git(root, "status", "--porcelain", "--untracked-files=no")
    changed = [line[3:] for line in porcelain.splitlines() if line.strip()] if porcelain is not None else None
    return {"head": git(root, "rev-parse", "HEAD"), "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "commit_utc": git(root, "log", "-1", "--format=%cI"),
            "changed_tracked_files": len(changed) if changed is not None else None,
            "changed_sample": (changed or [])[:20], "fingerprint": fingerprint, "files": digests,
            "python": sys.version.split()[0]}


def _os_release():
    text = read_text("/etc/os-release") or ""
    found = dict(re.findall(r'^(NAME|VERSION_ID)="?([^"\n]*)"?$', text, flags=re.M))
    return " ".join(value for value in (found.get("NAME"), found.get("VERSION_ID")) if value) or None


def _cuda_toolkit():
    found = {"dirs": [str(path) for path in children("/usr/local") if path.name.startswith("cuda") and
                      os.path.isdir(path)][:10]}
    data = load_json("/usr/local/cuda/version.json")
    found["version_json"] = ((data or {}).get("cuda") or {}).get("version")
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else None)
    if nvcc:
        try:
            text = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout
            match = re.search(r"release ([0-9.]+)", text)
            found["nvcc"] = match.group(1) if match else None
        except (OSError, subprocess.SubprocessError):
            found["nvcc"] = None
    return found


def system_facts():
    memory = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB", read_text("/proc/meminfo") or "", flags=re.M))
    uptime = (read_text("/proc/uptime") or "").split()
    return {"kernel": os.uname().release, "machine": os.uname().machine, "os": _os_release(),
            "python": sys.version.split()[0], "executable": sys.executable, "cpus": os.cpu_count(),
            "cpus_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "cgroup_cpu_max": clip(read_text("/sys/fs/cgroup/cpu.max", 200), 60),
            "memory_total_gib": round(int(memory["MemTotal"]) / (1 << 20), 1) if "MemTotal" in memory else None,
            "memory_available_gib": round(int(memory["MemAvailable"]) / (1 << 20), 1) if "MemAvailable" in memory
            else None,
            "cgroup_memory_max": clip(read_text("/sys/fs/cgroup/memory.max", 200), 60),
            "loadavg": [round(value, 2) for value in os.getloadavg()],
            "uptime_s": float(uptime[0]) if uptime else None, "uid": os.getuid(),
            "container": {"dockerenv": os.path.exists("/.dockerenv"),
                          "containerenv": os.path.exists("/run/.containerenv")},
            "cuda_toolkit": _cuda_toolkit()}


def run_smi(args, timeout=60):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout,
                          check=True).stdout


def gpu_facts(smi=run_smi):
    try:
        banner = smi([])
        gpus = csv_rows(smi(["--query-gpu=" + ",".join(SMI_GPU), "--format=csv,noheader,nounits"]), SMI_GPU)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": clip(f"{type(error).__name__}: {error}")}
    try:
        apps = csv_rows(smi(["--query-compute-apps=" + ",".join(SMI_APP), "--format=csv,noheader,nounits"]), SMI_APP)
    except (OSError, subprocess.SubprocessError):
        apps = []
    driver, cuda = smi_versions(banner)
    rows = [{"index": number(gpu["index"]), "name": gpu["name"], "memory_total_mib": number(gpu["memory.total"]),
             "memory_used_mib": number(gpu["memory.used"]), "utilization_pct": number(gpu["utilization.gpu"]),
             "power_w": number(gpu["power.draw"]), "power_limit_w": number(gpu["power.limit"]),
             "processes": [{"pid": number(app["pid"]), "name": clip(app["process_name"], 120),
                            "memory_mib": number(app["used_memory"])}
                           for app in apps if app["gpu_uuid"] == gpu["uuid"]]}
            for gpu in gpus]
    return {"ok": True, "driver": driver, "cuda_driver": cuda, "count": len(rows), "gpus": rows}


def disk_facts(mounts_text, paths):
    rows, seen = [], set()
    for mount in parse_mounts(mounts_text):
        point = mount["mount"]
        if point in seen or not os.path.isdir(point):
            continue
        seen.add(point)
        try:
            usage = shutil.disk_usage(point)
        except OSError:
            continue
        rows.append({"mount": point, "fstype": mount["fstype"], "device": clip(mount["device"], 120),
                     "total_gib": round(usage.total / GIB, 1), "free_gib": round(usage.free / GIB, 1)})
    found = {}
    for label, path in paths.items():
        probe = nearest(path)
        try:
            usage = shutil.disk_usage(probe)
        except OSError:
            continue
        found[label] = {"path": str(path), "checked": str(probe), "free_bytes": usage.free,
                        "free_gib": round(usage.free / GIB, 1)}
    return {"mounts": rows[:60], "paths": found}


def listing_facts(paths, limit=LIMITS["listed"] * 2):
    found = {}
    for path in dict.fromkeys(str(path) for path in paths):
        if not os.path.isdir(path):
            found[path] = None
            continue
        try:
            items = sorted(os.scandir(path), key=lambda item: item.name)
        except OSError as error:
            found[path] = {"error": clip(f"{type(error).__name__}: {error}")}
            continue
        entries = []
        for item in items[:limit]:
            try:
                kind = "l" if item.is_symlink() else "d" if item.is_dir() else "f"
            except OSError:
                kind = "?"
            row = {"name": item.name, "kind": kind}
            if kind == "l":
                row["target"] = clip(_readlink(item.path), 200)
            if kind != "f" and os.path.ismount(item.path):
                row["mount"] = True
            entries.append(row)
        found[path] = {"total": len(items), "entries": entries}
    return found


# ----------------------------------------------------------------------------- processes and the keep-alive run

def _readlink(path):
    try:
        return os.readlink(path)
    except OSError:
        return None


def process_table(proc="/proc"):
    """Every readable user process: pid, ppid, command name, uid, start ticks, arguments, executable, working
    directory and the targets of descriptors 0 to 2. Environment variables are never read."""
    rows = []
    for entry in os.scandir(proc):
        if not entry.name.isdigit():
            continue
        base = Path(proc) / entry.name
        try:
            stat = parse_stat((base / "stat").read_text(errors="replace"))
            raw = (base / "cmdline").read_bytes()
        except (OSError, FormatError, ValueError, IndexError):
            continue
        args = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        if not args:
            continue  # kernel threads
        status = read_text(base / "status", 1 << 16) or ""
        uid = re.search(r"^Uid:\s+(\d+)", status, flags=re.M)
        rows.append({"pid": int(entry.name), "ppid": stat["ppid"], "comm": stat["comm"],
                     "start_ticks": stat["start_ticks"], "uid": int(uid.group(1)) if uid else None, "args": args,
                     "exe": _readlink(base / "exe"), "cwd": _readlink(base / "cwd"),
                     "fds": {fd: _readlink(base / "fd" / str(fd)) for fd in (0, 1, 2)}})
    return rows


def classify(row):
    text = " ".join(row["args"])
    for role, pattern in ROLES:
        if pattern.search(text):
            return role
    return None


def _uptime(proc):
    text = read_text(Path(proc) / "uptime", 200) or ""
    try:
        return float(text.split()[0])
    except (ValueError, IndexError):
        return None


def describe(row, uptime, gpu_mib=None):
    ticks = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    args = redact_args(row["args"])
    return {"pid": row["pid"], "ppid": row["ppid"], "role": classify(row), "comm": clip(row["comm"], 40),
            "uid": row["uid"], "elapsed_s": round(uptime - row["start_ticks"] / ticks) if uptime is not None else None,
            "exe": clip(row["exe"], 200), "cwd": clip(row["cwd"], 200),
            "args": [clip(arg, 300) for arg in args[:60]] + (["..."] if len(args) > 60 else []),
            "gpu_mib": gpu_mib}


def process_facts(table, gpus, proc="/proc"):
    uptime = _uptime(proc)
    on_gpu = {}
    for gpu in (gpus or {}).get("gpus", []):
        for app in gpu.get("processes", []):
            if app.get("pid") is not None:
                on_gpu[app["pid"]] = (on_gpu.get(app["pid"]) or 0) + (app.get("memory_mib") or 0)
    counts, chosen = {}, []
    for row in table:
        role = classify(row)
        counts[role or "other"] = counts.get(role or "other", 0) + 1
        if role or row["pid"] in on_gpu:
            chosen.append(row)
    rays = [row for row in chosen if classify(row) == "ray"]
    kept = [row for row in chosen if classify(row) != "ray"] + rays[:5]
    kept.sort(key=lambda row: row["pid"])
    visible = {row["pid"] for row in table}
    return {"total": len(table), "roles": counts, "gpu_pids_not_visible": sorted(set(on_gpu) - visible)[:20],
            "listed": [describe(row, uptime, on_gpu.get(row["pid"])) for row in kept[:60]]}


def log_facts(path, limits=LIMITS, now=None):
    path = Path(path)
    try:
        info = path.stat()
        with open(path, "rb") as stream:
            stream.seek(max(0, info.st_size - limits["log_tail_bytes"]))
            text = stream.read().decode("utf-8", "replace")
    except OSError as error:
        return {"path": str(path), "error": clip(f"{type(error).__name__}: {error}")}
    seconds = [float(value) for value in STEP_SECONDS.findall(text)][-200:]
    steps = [int(value) for value in STEP_NUMBER.findall(text)]
    ordered = sorted(seconds)
    return {"path": str(path), "bytes": info.st_size, "age_s": round((now or time.time()) - info.st_mtime),
            "last_step": max(steps) if steps else None, "step_seconds": {
                "count": len(seconds), "median": ordered[len(ordered) // 2] if ordered else None,
                "last": seconds[-1] if seconds else None}}


def newest_logs(root, depth=2, count=5):
    found = []
    for current, directories, files in os.walk(root):
        level = len(Path(current).relative_to(root).parts)
        directories[:] = [name for name in directories if level < depth and not name.startswith(".") and
                          name not in SKIP_DIRS and not STEP_DIR.fullmatch(name)]
        for name in files:
            if name.endswith(".log") or name == "nohup.out":
                try:
                    found.append((os.path.getmtime(os.path.join(current, name)), os.path.join(current, name)))
                except OSError:
                    pass
        if len(found) > 5000:
            break
    return [path for _, path in sorted(found, reverse=True)[:count]]


def driver_logs(row, table):
    """Log files of a training process: its stdout or stderr when they are files, or the files of a `tee` reading
    the same pipe."""
    found = []
    for fd in (1, 2):
        target = row["fds"].get(fd) or ""
        if target.startswith("/"):
            found.append(target)
        elif re.fullmatch(r"pipe:\[\d+\]", target):
            for other in table:
                if other["fds"].get(0) == target and other["comm"] == "tee":
                    base = other.get("cwd") or "/"
                    found += [arg if os.path.isabs(arg) else os.path.join(base, arg) for arg in other["args"][1:]
                              if not arg.startswith("-")]
    return [path for path in dict.fromkeys(found) if os.path.isfile(path)]


def path_check(candidate, bases, key, unresolved=()):
    if unresolved:
        return {"key": key, "path": clip(candidate, 300), "exists": None, "unresolved": list(unresolved)}
    path = Path(os.path.expanduser(candidate))
    options = [path] if path.is_absolute() else [Path(base) / path for base in bases if base]
    hit = next((option for option in options if os.path.exists(option)), None)
    return {"key": key, "path": clip(str(hit or (options[0] if options else path)), 300), "exists": hit is not None}


def repo_root_of(path):
    probe = Path(path)
    for _ in range(7):
        if is_repo(probe):
            return probe
        if probe == probe.parent:
            break
        probe = probe.parent
    return None


def is_repo(path):
    path = Path(path)
    return os.path.exists(path / ".git") or os.path.isfile(path / "verl" / "trainer" / "main_ppo.py") or \
        os.path.isdir(path / "search_r1")


def checkpoint_facts(root, steps=None, limits=LIMITS):
    """Steps of a verl checkpoint directory (global_step_<n> below `root`, up to three levels) and the size of the
    newest one."""
    root = Path(root)
    if steps is None:
        steps = {}
        for current, directories, _ in os.walk(root):
            level = len(Path(current).relative_to(root).parts)
            for name in directories:
                match = STEP_DIR.fullmatch(name)
                if match:
                    steps.setdefault(current, []).append(int(match.group(1)))
            directories[:] = [name for name in directories if level < 2 and not STEP_DIR.fullmatch(name)]
    found = []
    for parent, numbers in sorted(steps.items()):
        numbers = sorted(set(numbers))
        latest = Path(parent) / f"global_step_{numbers[-1]}"
        files, size, _ = list_files(latest, depth=3, cap=5000)
        marker = read_text(Path(parent) / "latest_checkpointed_iteration.txt", 100) or \
            read_text(Path(parent).parent / "latest_checkpointed_iteration.txt", 100)
        found.append({"path": parent, "count": len(numbers), "first": numbers[0], "last": numbers[-1],
                      "latest_bytes": size, "latest_files": len(files),
                      "latest_entries": sorted({Path(rel).parts[0] for rel, _ in files})[:20],
                      "latest_marker": clip(marker.strip(), 40) if marker else None})
    return {"root": str(root), "exists": os.path.isdir(root), "groups": found[:20]}


def keepalive_facts(table, proc="/proc", limits=LIMITS):
    """The verl training processes now running (normally the keep-alive run): settings from the command line,
    whether the paths it uses exist, its checkpoints, its logs with step times, and the processes that launched it."""
    by_pid, uptime = {row["pid"]: row for row in table}, _uptime(proc)
    drivers = sorted((row for row in table if classify(row) == "verl_driver"),
                     key=lambda row: (not re.search(r"python", os.path.basename(row.get("exe") or "")), row["pid"]))
    results = []
    for row in drivers[:4]:
        cwd = row.get("cwd")
        settings = {}
        for arg in row["args"]:
            key, equals, value = arg.partition("=")
            if equals and DOTTED.fullmatch(key):
                settings[key] = value
        shown = dict(pair.split("=", 1) for pair in redact_args([f"{key}={value}" for key, value in settings.items()]))
        paths = [path_check(candidate, [cwd], key) for key, value in shown.items()
                 for candidate in path_values(value)]
        root = settings.get("trainer.default_local_dir")
        if not root and settings.get("trainer.project_name") and settings.get("trainer.experiment_name"):
            root = f"checkpoints/{settings['trainer.project_name']}/{settings['trainer.experiment_name']}"
        if root and cwd and not os.path.isabs(root):
            root = os.path.join(cwd, root)
        logs = driver_logs(row, table) or (newest_logs(cwd, depth=1, count=3) if cwd and os.path.isdir(cwd) else [])
        ancestors, scripts, parent = [], [], by_pid.get(row["ppid"])
        while parent is not None and len(ancestors) < 6:
            ancestors.append({"pid": parent["pid"], "comm": clip(parent["comm"], 40),
                              "args": [clip(arg, 200) for arg in redact_args(parent["args"])[:20]]})
            for arg in parent["args"][1:]:
                if arg.endswith(".sh"):
                    scripts.append(path_check(arg, [parent.get("cwd")], "launch_script"))
            parent = by_pid.get(parent["ppid"]) if parent["ppid"] != parent["pid"] else None
        results.append({"pid": row["pid"], "elapsed_s": describe(row, uptime)["elapsed_s"],
                        "python": row.get("exe"), "cwd": cwd,
                        "repo": str(repo_root_of(cwd)) if cwd and repo_root_of(cwd) else None,
                        "settings": {key: clip(value, 300) for key, value in list(shown.items())[:120]},
                        "paths": paths[:40], "checkpoints": checkpoint_facts(root, limits=limits) if root else None,
                        "logs": [log_facts(path, limits) for path in logs[:4]], "ancestors": ancestors,
                        "launch_scripts": scripts[:4]})
    return {"running": bool(drivers), "drivers": results}


# ----------------------------------------------------------------------------- interpreters and import checks

def interpreter_key(path):
    venv = Path(path).parent.parent / "pyvenv.cfg"
    return str(venv) if os.path.isfile(venv) else os.path.realpath(path)


def discover_interpreters(pythons=(), table=(), bases=CONDA_BASES, registry=CONDA_REGISTRY,
                          system=SYSTEM_PYTHONS, current=True):
    found = {}

    def add(path, source):
        path = os.path.expanduser(str(path))
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            return
        entry = found.setdefault(interpreter_key(path), {"python": path, "sources": []})
        if source not in entry["sources"] and len(entry["sources"]) < 6:
            entry["sources"].append(source)

    for path in pythons:
        add(path, "argument")
    for row in table:
        if row.get("exe") and re.search(r"python[\d.]*$", os.path.basename(row["exe"])) and classify(row):
            add(row["exe"], f"process:{classify(row)}")
    if current:
        add(sys.executable, "current")
    roots = [os.path.expanduser(base) for base in bases]
    if os.environ.get("CONDA_EXE") and bases is CONDA_BASES:
        roots.append(str(Path(os.environ["CONDA_EXE"]).parent.parent))
    for base in dict.fromkeys(roots):
        add(Path(base) / "bin" / "python", "conda:base")
        environments = Path(base) / "envs"
        for environment in children(environments):
            if os.path.isdir(environment):
                add(environment / "bin" / "python", f"conda:{environment.name}")
    for line in (read_text(os.path.expanduser(registry)) or "").splitlines() if registry else ():
        if line.strip():
            add(Path(line.strip()) / "bin" / "python", f"registry:{Path(line.strip()).name}")
    for path in system:
        add(path, "system")
    return list(found.values())


def interpreter_facts(pythons, table, scratch, bases=CONDA_BASES, registry=CONDA_REGISTRY, system=SYSTEM_PYTHONS,
                      current=True, timeout=60):
    entries = discover_interpreters(pythons, table, bases, registry, system, current)
    env = isolated_env(scratch)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda entry: run_python(entry["python"], META_SCRIPT, [json.dumps(PACKAGES)],
                                                         META_MARK, cwd=str(scratch), env=env, timeout=timeout),
                                entries))
    for entry, result in zip(entries, results):
        if "error" in result:
            entry["error"] = result["error"]
        else:
            entry.update(version=result.get("python"), prefix=clip(result.get("prefix"), 200),
                         packages=result.get("packages") or {})
    return entries


def label(entry):
    for source in entry.get("sources", []):
        if source.startswith(("conda:", "registry:")):
            return source.split(":", 1)[1]
    return entry.get("python")


def _names_match(repo, environment):
    repo, environment = re.sub(r"[^a-z0-9]", "", repo.lower()), re.sub(r"[^a-z0-9]", "", environment.lower())
    return bool(environment) and (environment in repo or repo in environment)


def import_plan(interpreters, repos, keepalive, limit=6):
    """(python, repo or None) pairs to check: every interpreter with torch and a training package (processes first),
    then every repository that carries its own verl, with the interpreter that runs it or matches its name."""
    usable = [entry for entry in interpreters if "error" not in entry and "torch" in entry.get("packages", {}) and
              any(name in entry["packages"] for name in TRAINING_PACKAGES)]
    usable.sort(key=lambda entry: (not any(source.startswith("process:") for source in entry["sources"]),
                                   "verl" not in entry["packages"]))
    plan = [(entry["python"], None) for entry in usable[:limit]]
    running = {os.path.realpath(driver["repo"]): driver.get("python") for driver in
               (keepalive or {}).get("drivers", []) if driver.get("repo")}
    for repo in repos:
        if not repo.get("verl_vendored"):
            continue
        python = running.get(os.path.realpath(repo["path"])) or next(
            (entry["python"] for entry in interpreters if "error" not in entry and
             any(_names_match(Path(repo["path"]).name, source.split(":", 1)[1]) for source in entry["sources"]
                 if source.startswith(("conda:", "registry:")))), None) or next(
            (entry["python"] for entry in usable if "verl" in entry["packages"]), None) or next(
            (entry["python"] for entry in usable), None)
        plan.append((python, repo["path"]))
    return plan[:limit + 4]


def import_facts(plan, scratch, timeout=300):
    env = isolated_env(scratch)

    def check(pair):
        python, repo = pair
        if python is None:
            return {"python": None, "repo": repo, "error": "no interpreter found for this repository"}
        result = run_python(python, IMPORT_SCRIPT, [repo or ""], IMPORT_MARK, cwd=str(scratch), env=env,
                            timeout=timeout)
        return {**result, "python": python, "repo": repo}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(check, plan))


def chain_ok(result):
    modules = (result or {}).get("modules") or {}

    def ok(name):
        return bool((modules.get(name) or {}).get("ok"))

    return ok("verl.trainer.main_ppo") and ok("torch") and ok("ray") and (ok("vllm") or ok("sglang"))


def sandbox_facts(scratch, python=None, timeout=60):
    result = run_python(python or sys.executable, SANDBOX_SCRIPT, (), SANDBOX_MARK, cwd=str(scratch),
                        env=isolated_env(scratch), timeout=timeout)
    result["cpus_usable"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return result


# ----------------------------------------------------------------------------- repositories

def _glob(root, pattern):
    try:
        return list(Path(root).glob(pattern))
    except OSError:
        return []


def shell_scripts(root, depth=2, cap=200):
    found = []
    for current, directories, files in os.walk(root):
        level = len(Path(current).relative_to(root).parts)
        directories[:] = sorted(name for name in directories if level < depth and not name.startswith(".") and
                                name not in SKIP_DIRS and not STEP_DIR.fullmatch(name))
        found += [Path(current) / name for name in sorted(files) if name.endswith(".sh")]
        if len(found) >= cap:
            break
    return found[:cap]


def script_facts(root, path, text, kind):
    variables = shell_variables(text)
    found = {"path": str(path), "sha256_16": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16],
             "settings": {}, "paths": []}
    pairs = overrides(text) if kind == "train" else list(variables.items())
    for key, value in pairs[:120]:
        expanded, unresolved = expand(value, variables)
        found["settings"][key] = clip(redact_args([f"{key}={expanded}"])[0].split("=", 1)[1], 200)
        for candidate in path_values(expanded):
            found["paths"].append(path_check(candidate, [root, path.parent], key, unresolved))
    unique = {(item["key"], item["path"]): item for item in found["paths"]}
    found["paths"] = list(unique.values())[:40]
    return found


def repo_facts(root, limits=LIMITS):
    root = Path(root)
    verl_version = read_text(root / "verl" / "version" / "version", 200)
    porcelain = git(root, "status", "--porcelain", "--untracked-files=no")
    facts = {"path": str(root), "head": git(root, "rev-parse", "HEAD"),
             "commit_utc": git(root, "log", "-1", "--format=%cI"),
             "changed_tracked_files": len([line for line in porcelain.splitlines() if line.strip()])
             if porcelain is not None else None,
             "verl_vendored": os.path.isfile(root / "verl" / "trainer" / "main_ppo.py"),
             "verl_version": clip(verl_version.strip(), 40) if verl_version else None,
             "search_r1": os.path.isdir(root / "search_r1"),
             "retrieval_servers": sorted(str(path) for pattern in SERVER_GLOBS for path in _glob(root, pattern))[:5]}
    train, retriever = [], []
    for path in shell_scripts(root):
        text = read_text(path)
        if text is None:
            continue
        if "main_ppo" in text and len(train) < 12:
            train.append(script_facts(root, path, text, "train"))
        elif "retrieval_server" in text and len(retriever) < 6:
            retriever.append(script_facts(root, path, text, "retriever"))
    facts["train_scripts"], facts["retriever_scripts"] = train, retriever
    facts["logs"] = [log_facts(path, limits) for path in newest_logs(root, depth=2, count=5)]
    return facts


def discover_repos(workspace, extra=(), table=()):
    candidates = [Path(path) for path in extra]
    workspace = Path(workspace)
    for child in children(workspace):
        if not os.path.isdir(child) or child.name.startswith("."):
            continue
        candidates.append(child)
        if not is_repo(child):
            candidates += [item for item in children(child)[:200] if os.path.isdir(item)]
    for row in table:
        if classify(row) in ("verl_driver", "retriever") and row.get("cwd"):
            root = repo_root_of(row["cwd"])
            if root is not None:
                candidates.append(root)
    found = {}
    for path in candidates:
        if os.path.isdir(path) and is_repo(path):
            found.setdefault(os.path.realpath(path), path)
    return list(found.values())[:20]


# ----------------------------------------------------------------------------- the scan of models and data

def list_files(root, depth=2, cap=2000, max_seconds=None):
    """([(relative path, bytes)], total bytes, truncated) of the files below `root` (file symlinks followed)."""
    files, total, root, started = [], 0, Path(root), time.monotonic()
    for current, directories, names in os.walk(root):
        if max_seconds is not None and time.monotonic() - started > max_seconds:
            return files, total, True
        level = len(Path(current).relative_to(root).parts)
        directories[:] = sorted(name for name in directories if level < depth and not name.startswith("."))
        for name in sorted(names):
            try:
                size = os.stat(os.path.join(current, name)).st_size
            except OSError:
                continue
            files.append((str(Path(current, name).relative_to(root)), size))
            total += size
            if len(files) >= cap:
                return files, total, True
    return files, total, False


class Scan:
    """One bounded walk over the scan roots that records model directories, LoRA adapters, verl checkpoint steps and
    data candidates. Directory symlinks are followed; each real directory is expanded once per depth budget."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.budget = clock, {}
        self.models, self.adapters, self.steps, self.data, self.roots = {}, {}, {}, {}, []
        self.rules = [(key, kind, re.compile(pattern), re.compile(parent) if parent else None)
                      for key, kind, pattern, parent in DATA_RULES]

    def add_data(self, key, path, kind):
        listed = self.data.setdefault(key, {})
        if len(listed) < LIMITS["matches"]:
            listed.setdefault(os.path.realpath(path), (str(path), kind))

    def visit(self, directory, directories, files):
        lower, names, prune = directory.name.lower(), set(files), set()
        if "config.json" in names and any(WEIGHT.search(name) for name in files):
            self.models.setdefault(os.path.realpath(directory), directory)
            return set(directories)
        if "adapter_config.json" in names:
            self.adapters.setdefault(os.path.realpath(directory), directory)
            return set(directories)
        for name in directories:
            match = STEP_DIR.fullmatch(name)
            if match:
                self.steps.setdefault(str(directory), set()).add(int(match.group(1)))
                prune.add(name)
        if sum(name.lower() in QA_SETS for name in directories) >= 3:
            self.add_data("qa.flashrag", directory, "dir")
            return set(directories)
        for key, kind, pattern, parent in self.rules:
            if kind in ("dir", "any") and pattern.search(lower) and (
                    parent is None or parent.search(directory.parent.name.lower())):
                self.add_data(key, directory, "dir")
                return set(directories)
            if kind in ("file", "any") and (parent is None or parent.search(lower)):
                for name in files:
                    if pattern.search(name.lower()):
                        self.add_data(key, directory / name, "file")
        return prune

    def walk(self, root, depth, max_entries=400000, max_seconds=300):
        root = Path(root)
        stats = {"root": str(root), "depth": depth, "exists": os.path.isdir(root), "entries": 0, "truncated": None,
                 "errors": 0}
        started, stack = self.clock(), [(root, 0)]
        while stack and stats["exists"]:
            directory, level = stack.pop()
            try:
                info = os.stat(directory)
            except OSError:
                stats["errors"] += 1
                continue
            identity = (info.st_dev, info.st_ino)
            if self.budget.get(identity, -1) >= depth - level:
                continue
            self.budget[identity] = depth - level
            try:
                with os.scandir(directory) as iterator:
                    items = list(iterator)
            except OSError:
                stats["errors"] += 1
                continue
            stats["entries"] += len(items)
            directories, files = [], []
            for item in items:
                try:
                    (directories if item.is_dir() else files).append(item.name)
                except OSError:
                    continue
            prune = self.visit(directory, sorted(directories), sorted(files))
            if level < depth:
                for name in sorted(directories, reverse=True):
                    if name not in prune and name not in SKIP_DIRS and not name.startswith("."):
                        stack.append((directory / name, level + 1))
            if stats["entries"] >= max_entries:
                stats["truncated"] = "entries"
                break
            if self.clock() - started > max_seconds:
                stats["truncated"] = "seconds"
                break
        stats["seconds"] = round(self.clock() - started, 1)
        self.roots.append(stats)
        return stats


def model_name(path):
    for part in reversed(Path(path).parts):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return Path(path).name


def _fast_digest(root, files, head_bytes):
    digest = hashlib.sha256()
    for relative, size in sorted(files):
        try:
            inner = sha256_file(Path(root) / relative, head_bytes)
        except OSError:
            inner = "unreadable"
        digest.update(f"{relative}\t{size}\t{inner}\n".encode("utf-8", "replace"))
    return digest.hexdigest()[:16]


def summarize_model(path, limits=LIMITS):
    path = Path(path)
    files, total, truncated = list_files(path, depth=2, cap=2000)
    config = load_json(path / "config.json") or {}
    weights = [(relative, size) for relative, size in files if WEIGHT.search(Path(relative).name)]
    params = 0
    for relative, _ in weights:
        if relative.endswith(".safetensors"):
            try:
                params += safetensors_summary(path / relative)["params"]
            except (OSError, ValueError):
                pass
    names = {Path(relative).name for relative, _ in files}
    template = os.path.isfile(path / "chat_template.jinja") or '"chat_template"' in (
        read_text(path / "tokenizer_config.json", 8 << 20) or "")
    name = model_name(path)
    return {"path": str(path), "name": name, "key": model_key(name.split("/")[-1]),
            "model_type": config.get("model_type"), "architecture": (config.get("architectures") or [None])[0],
            "layers": config.get("num_hidden_layers"), "hidden": config.get("hidden_size"),
            "vocab": config.get("vocab_size"), "dtype": config.get("torch_dtype"), "bytes": total,
            "files": len(files), "weight_files": len(weights), "params": params or None,
            "tokenizer": "tokenizer_config.json" in names and bool(
                names & {"tokenizer.json", "vocab.json", "tokenizer.model"}),
            "chat_template": template, "digest16": _fast_digest(path, files, limits["head_bytes"]),
            "truncated": truncated}


def summarize_adapter(path, limits=LIMITS):
    path = Path(path)
    config = load_json(path / "adapter_config.json") or {}
    files, total, _ = list_files(path, depth=2, cap=500)
    targets = config.get("target_modules")
    return {"path": str(path), "r": config.get("r"), "alpha": config.get("lora_alpha"),
            "targets": targets[:12] if isinstance(targets, list) else clip(targets, 120),
            "base": clip(config.get("base_model_name_or_path"), 200), "bytes": total, "files": len(files),
            "digest16": _fast_digest(path, files, limits["head_bytes"])}


class Budget:
    """Caps the bytes read for line counts over the whole inventory."""

    def __init__(self, limits=LIMITS):
        self.limits, self.counted = limits, 0

    def lines(self, path, size):
        if size > self.limits["count_file_bytes"]:
            return None, "file larger than the line-count cap"
        if self.counted + size > self.limits["count_total_bytes"]:
            return None, "line-count budget used up"
        self.counted += size
        return count_lines(path, self.limits["count_file_bytes"]), None


_PYARROW = []


def pyarrow_rows(path):
    if not _PYARROW:
        try:
            import pyarrow.parquet as parquet  # optional cross-check of the footer reader
            _PYARROW.append(parquet)
        except Exception:
            _PYARROW.append(None)
    if _PYARROW[0] is None:
        return None
    try:
        return _PYARROW[0].ParquetFile(str(path)).metadata.num_rows
    except Exception as error:
        return clip(f"{type(error).__name__}: {error}", 120)


def file_rows(path, size, budget, crosscheck=False, json_rows=True):
    """(rows, details) of one data file by its format; rows is None when it is not counted."""
    name, details = Path(path).name.lower(), {}
    try:
        if name.endswith(".parquet"):
            footer = parquet_footer(path)
            details.update(columns=footer["columns"][:30], row_groups=footer["row_groups"])
            if footer["rows_in_groups"] != footer["rows"]:
                details["rows_in_groups"] = footer["rows_in_groups"]
            if crosscheck:
                details["rows_pyarrow"] = pyarrow_rows(path)
            return footer["rows"], details
        if name.endswith(".npy"):
            shape = npy_shape(path)
            details["shape"] = list(shape)
            return (shape[0] if shape else None), details
        if name.endswith(".index"):
            details["faiss"] = faiss_header(path)
            return details["faiss"]["ntotal"], details
        if name.endswith((".jsonl", ".tsv", ".csv", ".txt")):
            rows, note = budget.lines(path, size)
            if note:
                details["rows_note"] = note
            return rows, details
        if json_rows and name.endswith(".json") and size <= 16 << 20:
            value = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
            return (len(value) if isinstance(value, list) else None), details
    except (OSError, ValueError, KeyError, IndexError) as error:
        details["error"] = clip(f"{type(error).__name__}: {error}", 200)
    return None, details


def summarize_file(path, budget, limits=LIMITS):
    path = Path(path)
    size = path.stat().st_size
    rows, details = file_rows(path, size, budget, crosscheck=True)
    found = {"path": str(path), "kind": "file", "bytes": size, "rows": rows, **details}
    if size <= limits["hash_bytes"]:
        found["sha256_16"] = sha256_file(path)[:16]
    return found


def summarize_dir(path, budget, limits=LIMITS):
    path = Path(path)
    files, total, truncated = list_files(path, depth=6, cap=limits["dir_files"], max_seconds=limits["dir_seconds"])
    extensions, by_split, by_subdir, listed, counted, games = {}, {}, {}, [], 0, {}
    for relative, size in files:
        parts, name = Path(relative).parts, Path(relative).name.lower()
        extension = Path(name).suffix or "(none)"
        extensions[extension] = extensions.get(extension, 0) + 1
        subdir = parts[0] if len(parts) > 1 else "."
        if name == "game.tw-pddl":
            games[subdir] = games.get(subdir, 0) + 1
            continue
        if not name.endswith((".parquet", ".jsonl", ".json", ".tsv", ".csv", ".npy", ".index", ".arrow")):
            continue
        rows, details = (None, {})
        if counted < 500 and not name.endswith((".arrow", ".json")):
            rows, details = file_rows(path / relative, size, budget, json_rows=False)
            counted += 1
        split_match = SPLIT.search(name) or SPLIT.search(relative.lower())
        for table, key in ((by_split, split_match.group(1) if split_match else "other"), (by_subdir, subdir)):
            entry = table.setdefault(key, {"files": 0, "bytes": 0, "rows": 0})
            entry["files"] += 1
            entry["bytes"] += size
            entry["rows"] += rows or 0
        if len(listed) < limits["listed"] and not name.endswith((".arrow", ".json")):
            listed.append({"rel": relative, "bytes": size, "rows": rows,
                           **{key: value for key, value in details.items() if key in ("columns", "error", "faiss")}})
    return {"path": str(path), "kind": "dir", "bytes": total, "files": len(files), "truncated": truncated,
            "extensions": dict(sorted(extensions.items(), key=lambda item: -item[1])[:15]), "by_split": by_split,
            "by_subdir": dict(sorted(by_subdir.items())[:40]), "games": games or None, "listed": listed}


def data_facts(scan, budget, limits=LIMITS):
    found = {}
    for key in DATA_KEYS:
        rows = []
        for path, kind in (scan.data.get(key) or {}).values():
            try:
                rows.append(summarize_dir(path, budget, limits) if kind == "dir" else
                            summarize_file(path, budget, limits))
            except Exception as error:  # one odd file must not lose the rest of the data probe
                rows.append({"path": path, "kind": kind, "error": clip(f"{type(error).__name__}: {error}")})
        found[key] = rows
    return found


def _summary_or_error(function, path, limits):
    try:
        return function(path, limits)
    except Exception as error:  # one odd directory must not lose the rest of the probe
        name = Path(path).name
        return {"path": str(path), "name": name, "key": model_key(name),
                "error": clip(f"{type(error).__name__}: {error}")}


def model_facts(scan, limits=LIMITS):
    found = [_summary_or_error(summarize_model, path, limits) for path in scan.models.values()]
    found.sort(key=lambda row: (row["key"], row["path"]))
    wanted = {name: [row["path"] for row in found if row["key"] == model_key(name)] for name in WANTED_MODELS}
    return {"found": found[:120], "wanted": wanted,
            "searchr1_checkpoints": [row["path"] for row in found if re.search(r"search[-_]?r1", row["key"])][:20],
            "solver_checkpoints": [row["path"] for row in found if re.search(r"solver_iter\d+", row["name"])][:20]}


# ----------------------------------------------------------------------------- readiness

def item(state, evidence=(), needs=()):
    return {"state": state, "evidence": [clip(entry, 200) for entry in evidence][:8], "needs": list(needs)[:8]}


def group(items):
    states = [entry["state"] for entry in items.values()]
    state = "available" if all(value == "available" for value in states) else \
        "missing" if "missing" in states else "unknown"
    return {"state": state, "items": items}


def readiness(found):
    """The available / missing / unknown table per asset group; the rules are written out in the guide."""
    gpus, disks = found.get("gpus") or {}, found.get("disks") or {}
    interpreters, imports = found.get("interpreters") or [], found.get("imports") or []
    repos, models, data = found.get("repos") or [], found.get("models") or {}, found.get("data") or {}
    sandbox, keepalive = found.get("sandbox") or {}, found.get("keepalive")
    ran = found.get("imports") is not None  # None: skipped or the probe itself failed
    roots = (found.get("scan") or {}).get("roots") or []
    scanned = bool(roots) and found.get("data") is not None
    complete = scanned and not any(root.get("truncated") for root in roots)
    absent = "missing" if complete else "unknown"

    def pythons(*names):
        return [entry for entry in interpreters if "error" not in entry and
                all(name in entry.get("packages", {}) for name in names)]

    def has(key):
        return bool(data.get(key))

    def model(name):
        paths = (models.get("wanted") or {}).get(name)
        return item("available", paths[:2]) if paths else item(absent if models else "unknown", needs=[name])

    gpu_rows = gpus.get("gpus") or []
    if not gpus.get("ok"):
        gpu_item = item("unknown", [gpus.get("error") or "nvidia-smi not run"])
    else:
        big = [row for row in gpu_rows if (row.get("memory_total_mib") or 0) >= MIN_GPU_MIB]
        gpu_item = item("available" if len(big) >= GPUS_NEEDED else "missing",
                        [f"{len(gpu_rows)} GPUs: " + ", ".join(sorted({str(row.get('name')) for row in gpu_rows}))])
    run_disk = (disks.get("paths") or {}).get("wiki_rsi_root")
    disk_item = item("unknown") if not run_disk else item(
        "available" if run_disk["free_bytes"] >= MIN_RUN_FREE else "missing",
        [f"{run_disk['free_gib']} GiB free at {run_disk['checked']}"])
    cpus = sandbox.get("cpus_usable") or (found.get("system") or {}).get("cpus_usable")
    cpu_item = item("unknown") if not cpus else item("available" if cpus >= MIN_CPUS else "missing",
                                                     [f"{cpus} usable CPUs"])
    vllm = pythons("vllm")
    failed_vllm = {entry["python"] for entry in imports if not ((entry.get("modules") or {}).get("vllm") or
                                                                {}).get("ok", True)}
    inference = [entry for entry in vllm if entry["python"] not in failed_vllm]
    continual = [entry for entry in pythons("torch", "peft", "transformers")
                 if version_tuple(entry["packages"]["transformers"]) >= (4, 56)]
    chains = [entry for entry in imports if chain_ok(entry)]
    tools = [entry for entry in chains if ((entry["modules"]["verl"].get("tools") or []) and
                                           "multi_turn" in (entry["modules"]["verl"].get("config_keys") or {}))]

    shared = {
        "gpus_4x80g": gpu_item, "run_disk_100g": disk_item, "cpus_64": cpu_item,
        "inference_env_vllm": item("available", [f"{label(entry)} vllm {entry['packages']['vllm']}"
                                                 for entry in inference]) if inference else
        item("missing" if interpreters else "unknown", needs=["an environment with vllm"]),
        "engine_env_peft": item("available", [f"{label(entry)} transformers {entry['packages']['transformers']} "
                                              f"peft {entry['packages']['peft']}" for entry in continual])
        if continual else item("missing" if interpreters else "unknown",
                               needs=["transformers>=4.56 with peft (the C1 engine)"]),
        "verl_chain_imports": item("available", [f"{entry['python']} repo={entry.get('repo')}" for entry in chains])
        if chains else item("missing" if ran and (imports or interpreters) else "unknown",
                            [entry.get("error") or "imports failed"
                                                                  for entry in imports][:3],
                            needs=["verl.trainer.main_ppo, torch, ray and vllm or sglang importable"]),
    }

    def rows_of(key):
        return sum((row.get("rows") or 0) if row.get("kind") == "file" else
                   sum(entry.get("rows", 0) for entry in (row.get("by_split") or {}).values())
                   for row in data.get(key) or [])

    others = [key for key in ("math.hendrycks_math", "math.gsm8k", "math.rl_sets") if has(key)]
    if has("math.rlvr_math"):
        rows = rows_of("math.rlvr_math")
        math_train = item("available", [f"RLVR-MATH rows {rows}" if rows else "RLVR-MATH found, rows not counted"])
    elif others:
        math_train = item("available", ["no RLVR-MATH; usable instead: " + ", ".join(others)])
    else:
        math_train = item(absent, needs=["RLVR-MATH or another math training set"])
    math_eval = [key for key in ("math.math500", "math.aime", "math.amc", "math.gsm8k", "math.hendrycks_math")
                 if has(key)]
    math_eval_item = item("available", math_eval, [key for key in ("math.math500", "math.aime", "math.amc")
                                                   if not has(key)]) if math_eval else \
        item(absent, needs=["MATH-500, AIME, AMC or GSM8K"])
    trainer = item("available", (["verl chain"] if chains else []) + (["C1 engine environment"] if continual
                                                                      else [])) \
        if chains or continual else item("missing" if ran and interpreters else "unknown",
                                         needs=["a verl chain or the C1 engine environment"])
    policies = [name for name in POLICY_MODELS if (models.get("wanted") or {}).get(name)]
    policy_item = item("available", policies) if policies else item(absent if models else "unknown",
                                                                     needs=list(POLICY_MODELS[:3]))
    steps = sandbox.get("steps") or {}
    if not steps:
        sandbox_item = item("unknown", [sandbox.get("error") or "sandbox probe did not run"])
    else:
        failed = [name for name in SANDBOX_STEPS if not (steps.get(name) or {}).get("ok")]
        sandbox_item = item("missing" if failed else "available",
                            [f"{name}: {(steps.get(name) or {}).get('error')}" for name in failed] or
                            [f"namespaces in {(steps.get('net_ipc_uts_pid_ns') or {}).get('seconds')} s"],
                            failed)
    multi_turn = item("available", [entry["python"] for entry in tools]) if tools else \
        item("missing" if chains or (ran and (imports or interpreters)) else "unknown",
             needs=["verl with tools and multi_turn rollout"])
    contests = data.get("code.code_contests") or []
    shards = max([(row.get("by_split") or {}).get("train", {}).get("files", 0) for row in contests] or [0])
    code_train = item("available" if shards >= 39 else "missing", [f"train shards {shards}/39"]) if contests \
        else item(absent, needs=["CodeContests"])
    code_eval = [key for key in ("code.humaneval", "code.mbpp", "code.livecodebench") if has(key)]
    servers = [path for repo in repos for path in repo.get("retrieval_servers") or []]
    retriever_env = [entry for entry in interpreters if "error" not in entry and
                     {"fastapi", "uvicorn"} <= set(entry.get("packages", {})) and
                     any(name.startswith("faiss") for name in entry.get("packages", {}))]
    indexes = [row for row in data.get("search.e5_index") or [] if (row.get("faiss") or {}).get("ntotal")]
    vendored = [repo for repo in repos if repo.get("verl_vendored")]
    repo_chains = [entry for entry in chains if entry.get("repo")]
    referenced = [check for repo in vendored for script in repo.get("train_scripts") or []
                  for check in script.get("paths") or [] if "train_files" in check["key"]]
    drivers = (keepalive or {}).get("drivers") or []
    if drivers:
        driver = drivers[0]
        last = next((log for log in driver.get("logs") or [] if log.get("last_step") is not None), None)
        keep_item = item("available", [f"pid {driver['pid']} running {driver.get('elapsed_s')} s",
                                       f"last step {last['last_step']}, median {last['step_seconds']['median']} s"
                                       if last else "no step times in its logs"])
    else:
        keep_item = item("unknown", ["no verl training process is running"])

    groups = {
        "shared": group(shared),
        "math_rlvr": group({"train_data": math_train, "eval_sets": math_eval_item, "trainer": trainer,
                            "policy_models": policy_item}),
        "math_tir": group({"sandbox": sandbox_item, "multi_turn_trainer": multi_turn, "train_data": math_train}),
        "code": group({"sandbox": sandbox_item, "train_data": code_train,
                       "eval_sets": item("available", code_eval) if code_eval else
                       item(absent, needs=["HumanEval, MBPP or LiveCodeBench"]), "cpus": cpu_item}),
        "search": group({
            "server_code": item("available", servers[:2]) if servers else item(
                "missing" if repos else "unknown", needs=["retrieval_server.py"]),
            "corpus": item("available", [row["path"] for row in data["search.wiki18_corpus"]][:2])
            if has("search.wiki18_corpus") else item(absent, needs=["wiki-18 corpus"]),
            "index": item("available", [f"{row['path']} ntotal={row['faiss']['ntotal']}" for row in indexes][:2] or
                          [row["path"] for row in data.get("search.answer_prior_vectors") or []][:2])
            if indexes or has("search.answer_prior_vectors") else
            item("unknown", [f"{row['path']}: header not read" for row in data["search.e5_index"]][:2])
            if has("search.e5_index") else item(absent, needs=["E5 index"]),
            "encoder": model("e5-base-v2"),
            "retriever_env": item("available", [label(entry) for entry in retriever_env])
            if retriever_env else item("missing" if interpreters else "unknown",
                                       needs=["faiss with fastapi and uvicorn"])}),
        "searchr1_chain": group({
            "repo": item("available", [repo["path"] for repo in vendored]) if vendored else item(
                "missing" if found.get("repos") is not None else "unknown", needs=["a repository with verl"]),
            "imports": item("available", [f"{entry['repo']} with {entry['python']}" for entry in repo_chains])
            if repo_chains else item("missing" if any(entry.get("repo") for entry in imports) else "unknown",
                                     [entry.get("error") or "imports failed" for entry in imports
                                      if entry.get("repo")][:3]),
            "train_data": item("available", [check["path"] for check in referenced if check.get("exists")][:2] or
                               [row["path"] for row in data.get("qa.nq_hotpotqa_train") or []][:2])
            if has("qa.nq_hotpotqa_train") or any(check.get("exists") for check in referenced) else
            item(absent, needs=["nq_hotpotqa_train parquet"]),
            "base_model": item("available", [name for name in ("Qwen2.5-3B", "Qwen2.5-3B-Instruct", "Qwen2.5-7B",
                                                               "Qwen2.5-7B-Instruct")
                                             if (models.get("wanted") or {}).get(name)])
            if any((models.get("wanted") or {}).get(name) for name in ("Qwen2.5-3B", "Qwen2.5-3B-Instruct",
                                                                        "Qwen2.5-7B", "Qwen2.5-7B-Instruct"))
            else item(absent if models else "unknown", needs=["Qwen2.5-3B or 7B"]),
            "keepalive": keep_item}),
        "agent_env": group({
            "alfworld_data": item("available", [row["path"] for row in data["agent.alfworld"]][:2])
            if any(row.get("games") for row in data.get("agent.alfworld") or []) else
            item(absent, needs=["ALFWorld json_2.1.1"]),
            "alfworld_env": item("available", [label(entry) for entry in pythons("alfworld", "textworld")])
            if pythons("alfworld", "textworld") else item("missing" if interpreters else "unknown",
                                                          needs=["alfworld and textworld"])}),
    }
    return {"schema": READINESS_SCHEMA, "scan_complete": complete, "groups": groups,
            "models": {name: ("available" if (models.get("wanted") or {}).get(name) else
                              absent if models else "unknown") for name in WANTED_MODELS},
            "data": {key: ("available" if has(key) else absent if scanned else "unknown") for key in DATA_KEYS}}


# ----------------------------------------------------------------------------- the run

class Options:
    """Everything a run depends on; the selftest replaces the machine-facing parts with a synthetic world."""

    def __init__(self, **values):
        self.out = None
        self.workspace = WORKSPACE
        self.drzero = None
        self.scan_roots = []
        self.pythons = []
        self.repos = []
        self.import_timeout = 300
        self.root_seconds = 300
        self.skip_imports = False
        self.scan_repo = True
        self.proc = "/proc"
        self.home = os.path.expanduser("~")
        self.conda_bases = CONDA_BASES
        self.conda_registry = CONDA_REGISTRY
        self.system_pythons = SYSTEM_PYTHONS
        self.current_python = True
        self.listed = LISTED
        self.mounts = "/proc/self/mounts"
        self.wiki_root = None
        self.smi = None
        self.sandbox = None
        self.max_imports = 6
        self.__dict__.update(values)


def default_roots(options, wiki_root):
    roots = [(Path(options.workspace), 4)]
    if options.scan_repo:
        roots.append((REPO, 4))
    roots += [(Path(wiki_root), 3), (Path(options.home) / ".cache" / "huggingface", 5)]
    if options.drzero:
        roots.append((Path(options.drzero), 5))
    roots += [(Path(path), depth) for path, depth in options.scan_roots]
    return roots


def inventory(options):
    started, found = time.monotonic(), {"schema": SCHEMA, "started_utc": utc_now(), "errors": [], "seconds": {}}
    Path(options.out).mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="scratch-", dir=options.out))  # always new, so removing it is safe
    wiki_root = Path(options.wiki_root or progress_root())

    def guard(name, function, store=True):
        begin = time.monotonic()
        try:
            value = function()
        except Exception as error:
            value = None
            found["errors"].append({"probe": name, "error": clip(f"{type(error).__name__}: {error}", 400),
                                    "trace": [clip(line, 300) for line in traceback.format_exc().splitlines()[-6:]]})
        found["seconds"][name] = round(time.monotonic() - begin, 2)
        if store:
            found[name] = value
        return value

    guard("code", code_facts)
    guard("system", system_facts)
    gpus = guard("gpus", lambda: gpu_facts(options.smi or run_smi))
    table = guard("process_table", lambda: process_table(options.proc), store=False) or []
    guard("processes", lambda: process_facts(table, gpus, options.proc))
    keepalive = guard("keepalive", lambda: keepalive_facts(table, options.proc))
    guard("disks", lambda: disk_facts(read_text(options.mounts, 1 << 22) or "", {
        "wiki_rsi_root": wiki_root, "workspace": options.workspace, "repo": REPO, "tmp": "/tmp",
        "dev_shm": "/dev/shm"}))
    guard("listing", lambda: listing_facts(list(options.listed) + [options.workspace]))
    interpreters = guard("interpreters", lambda: interpreter_facts(
        options.pythons, table, scratch, options.conda_bases, options.conda_registry, options.system_pythons,
        options.current_python))
    scan = Scan()

    def walk():
        for root, depth in default_roots(options, wiki_root):
            scan.walk(root, depth, max_seconds=options.root_seconds)
        return {"roots": scan.roots, "models": len(scan.models), "adapters": len(scan.adapters),
                "checkpoint_dirs": len(scan.steps)}

    guard("scan", walk)
    budget = Budget()
    guard("models", lambda: model_facts(scan))
    guard("adapters", lambda: [_summary_or_error(summarize_adapter, path, LIMITS)
                               for path in list(scan.adapters.values())[:40]])
    guard("checkpoints", lambda: checkpoint_facts("(scan)", {key: sorted(value) for key, value in
                                                             scan.steps.items()})["groups"])
    guard("data", lambda: data_facts(scan, budget))
    repos = guard("repos", lambda: [repo_facts(path) for path in discover_repos(
        options.workspace, [path for path in [options.drzero, *options.repos] if path], table)])
    if options.skip_imports:
        found["imports"] = None
    else:
        guard("imports", lambda: import_facts(import_plan(interpreters or [], repos or [], keepalive,
                                                          options.max_imports), scratch, options.import_timeout))
    guard("sandbox", lambda: options.sandbox() if options.sandbox else sandbox_facts(scratch))
    found["finished_utc"] = utc_now()
    found["total_seconds"] = round(time.monotonic() - started, 1)
    shutil.rmtree(scratch, ignore_errors=True)
    return found


def write_outputs(out, found, ready):
    """inventory.json, readiness.json and the return bundle; (written parts, bundle SHA-256, parts within limit,
    verdict)."""
    out = Path(out)
    inventory_bytes, readiness_bytes = ascii_json(found), ascii_json(ready)
    (out / "inventory.json").write_bytes(inventory_bytes)
    (out / "readiness.json").write_bytes(readiness_bytes)
    verdict = "PASS" if not found["errors"] else "FAIL"
    for _ in range(2):
        header = {"experiment": EXPERIMENT, "schema": SCHEMA, "verdict": verdict,
                  "head": (found.get("code") or {}).get("head"),
                  "fingerprint": (found.get("code") or {}).get("fingerprint"), "finished_utc": found["finished_utc"]}
        data = build(header, [("readiness.json", readiness_bytes), ("inventory.json", inventory_bytes)])
        try:
            parts = split(data)
        except ValueError:
            parts = [data]
        within = all(len(part) <= PART_MAX for part in parts)
        if within or verdict == "FAIL":
            break
        verdict = "FAIL"
    for old in out.glob("return_bundle*.txt"):
        old.unlink()
    written = []
    for name, part in zip(part_names(len(parts)), parts):
        (out / name).write_bytes(part)
        written.append(name)
    return written, hashlib.sha256(data).hexdigest(), within, verdict


def run(options):
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    found = inventory(options)
    ready = readiness(found)
    written, digest, within, verdict = write_outputs(out, found, ready)
    summary = {"verdict": verdict, "checks": {"probes_without_error": not found["errors"],
                                              "bundle_parts_within_limit": within},
               "groups": {name: value["state"] for name, value in ready["groups"].items()},
               "errors": [entry["probe"] for entry in found["errors"]], "bundle": written, "bundle_sha256": digest,
               "inventory_bytes": (out / "inventory.json").stat().st_size,
               "seconds": round(time.monotonic() - started, 1)}
    return (EXIT_PASS if verdict == "PASS" else EXIT_FAIL), summary


# ----------------------------------------------------------------------------- selftest

def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def _model(path, model_type, hidden, layers, tokenizer=True):
    _write(path / "config.json", json.dumps({"model_type": model_type, "architectures": ["SelftestModel"],
                                             "hidden_size": hidden, "num_hidden_layers": layers,
                                             "vocab_size": 151936, "torch_dtype": "bfloat16"}))
    _write(path / "model.safetensors", safetensors_bytes({"embed.weight": ("BF16", (8, 4)),
                                                          "lm_head.weight": ("BF16", (8, 4))}))
    if tokenizer:
        _write(path / "tokenizer_config.json", json.dumps({"chat_template": "{{ messages }}"}))
        _write(path / "tokenizer.json", "{}")


def _process(proc, pid, ppid, comm, args, cwd, exe=None, fds=None):
    base = Path(proc) / str(pid)
    tail = " ".join(["0"] * 16)
    _write(base / "stat", f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1 4194560 0 0 0 0 0 0 0 0 20 0 1 0 "
                          f"{1000 * (pid - 90)} 1000 100 {tail}\n")
    _write(base / "cmdline", "\0".join(args) + "\0")
    _write(base / "status", f"Name:\t{comm}\nUid:\t0\t0\t0\t0\n")
    os.symlink(cwd, base / "cwd")
    os.symlink(exe or "/bin/sh", base / "exe")
    (base / "fd").mkdir()
    for fd, target in (fds or {}).items():
        os.symlink(target, base / "fd" / str(fd))


def build_world(root):
    """A synthetic machine: models, data, a Search-R1 style repository with a stub verl, a running stub keep-alive
    process tree, a conda environment, nvidia-smi output and mounts. Returns the selftest options."""
    root = Path(root)
    workspace, home, proc = root / "workspace", root / "home", root / "proc"
    _model(workspace / "models" / "Qwen2.5-3B-Instruct", "qwen2", 2048, 36)
    _model(workspace / "models" / "e5-base-v2", "bert", 768, 12)
    _model(home / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots" / "abc",
           "qwen2", 3584, 28)
    _write(workspace / "work3" / "data" / "continual" / "math.parquet",
           parquet_bytes(3, ["messages", "ground_truth", "dataset"]))
    _write(workspace / "datasets" / "hendrycks_math" / "algebra" / "train-00000-of-00001.parquet",
           parquet_bytes(5, ["problem", "solution"]))
    _write(workspace / "datasets" / "hendrycks_math" / "algebra" / "test-00000-of-00001.parquet",
           parquet_bytes(2, ["problem", "solution"]))
    for index in range(2):
        _write(workspace / "datasets" / "code_contests" / f"train-{index:05d}-of-00039.parquet",
               parquet_bytes(4, ["name", "description"]))
    for split_name, count in (("train", 2), ("valid_seen", 1), ("valid_unseen", 1)):
        for index in range(count):
            _write(workspace / "datasets" / "json_2.1.1" / split_name / f"task{index}" / "game.tw-pddl", "{}")
    for name in ("nq", "triviaqa", "hotpotqa"):
        _write(workspace / "FlashRAG_datasets" / name / "test.jsonl", '{"q": 1}\n{"q": 2}\n')
    _write(workspace / "datasets" / "claimed_items" / "items.jsonl", "{}\n")
    _write(workspace / "corpus" / "wiki-18.jsonl", '{"id": "1"}\n{"id": "2"}\n{"id": "3"}\n')
    _write(workspace / "corpus" / "e5_Flat.index", faiss_header_bytes(768, 3) + b"\x00" * 64)
    repo = workspace / "Search-R1"
    _write(repo / "verl" / "__init__.py", "__version__ = '0.0.selftest'\n")
    _write(repo / "verl" / "trainer" / "__init__.py", "")
    _write(repo / "verl" / "trainer" / "main_ppo.py", "def main():\n    return None\n")
    _write(repo / "verl" / "trainer" / "ppo" / "__init__.py", "")
    _write(repo / "verl" / "trainer" / "ppo" / "core_algos.py",
           "import enum\n\nclass AdvantageEstimator(str, enum.Enum):\n    GRPO = 'grpo'\n    GAE = 'gae'\n\n\n"
           "def compute_grpo_outcome_advantage():\n    return None\n")
    _write(repo / "verl" / "trainer" / "config" / "ppo_trainer.yaml",
           "actor_rollout_ref:\n  model:\n    lora_rank: 0\n  rollout:\n    multi_turn:\n      enable: false\n"
           "algorithm:\n  adv_estimator: gae\n")
    _write(repo / "verl" / "tools" / "__init__.py", "")
    _write(repo / "verl" / "tools" / "base_tool.py", "")
    _write(repo / "verl" / "utils" / "__init__.py", "")
    _write(repo / "verl" / "utils" / "reward_score" / "__init__.py", "")
    _write(repo / "verl" / "utils" / "reward_score" / "qa_em.py", "")
    for name in ("torch", "ray", "vllm"):  # stubs standing in for the real packages
        _write(repo / name / "__init__.py", "__version__ = '0.0.selftest'\n")
    _write(repo / "search_r1" / "__init__.py", "")
    _write(repo / "search_r1" / "search" / "retrieval_server.py", "# --faiss_gpu --topk\n")
    _write(repo / "data" / "nq_search" / "train.parquet", parquet_bytes(6, ["prompt"]))
    _write(repo / "train_grpo.sh",
           "export DATA_DIR=data/nq_search\n"
           f"export BASE_MODEL={workspace / 'models' / 'Qwen2.5-3B-Instruct'}\n"
           "python3 -m verl.trainer.main_ppo \\\n"
           "    data.train_files=$DATA_DIR/train.parquet \\\n"
           "    data.val_files=$DATA_DIR/missing.parquet \\\n"
           "    actor_rollout_ref.model.path=$BASE_MODEL \\\n"
           "    algorithm.adv_estimator=grpo \\\n"
           "    trainer.default_local_dir=verl_checkpoints/selftest 2>&1 | tee selftest.log\n")
    _write(repo / "retrieval_launch.sh",
           f"index_file={workspace / 'corpus' / 'e5_Flat.index'}\n"
           f"corpus_file={workspace / 'corpus' / 'wiki-18.jsonl'}\n"
           f"retriever_path={workspace / 'models' / 'e5-base-v2'}\n"
           "python search_r1/search/retrieval_server.py --index_path $index_file --corpus_path $corpus_file\n")
    for step in (100, 200):
        _write(repo / "verl_checkpoints" / "selftest" / "actor" / f"global_step_{step}" / "model.pt", b"\x00" * 16)
    _write(repo / "selftest.log", "".join(f"step:{step} - timing_s/step:{450 + step / 100:.1f} - loss:0.1\n"
                                          for step in range(190, 201)))
    conda = root / "conda"
    environment = conda / "envs" / "selftest" / "bin"
    environment.mkdir(parents=True)
    os.symlink(sys.executable, environment / "python")
    _write(proc / "uptime", "100000.00 0.00\n")
    python_exe = sys.executable
    _process(proc, 100, 1, "bash", ["bash", "train_grpo.sh"], str(repo), "/bin/bash")
    _process(proc, 101, 100, "python3",
             [python_exe, "-m", "verl.trainer.main_ppo", "data.train_files=data/nq_search/train.parquet",
              "actor_rollout_ref.model.path=" + str(workspace / "models" / "Qwen2.5-3B-Instruct"),
              "trainer.default_local_dir=verl_checkpoints/selftest",
              "trainer.hf_token=" + "hf" + "_selftestsecretvalue" + "0123456789",
              "--api-key", "selftest-hidden-value"], str(repo), python_exe, {1: "pipe:[777]", 2: "pipe:[777]"})
    _process(proc, 102, 100, "tee", ["tee", "selftest.log"], str(repo), "/usr/bin/tee", {0: "pipe:[777]"})
    _process(proc, 103, 101, "ray::WorkerDict", ["ray::WorkerDict.actor_rollout_generate_sequences"], str(repo))
    _process(proc, 104, 1, "python", ["python", "search_r1/search/retrieval_server.py", "--faiss_gpu"], str(repo))
    _process(proc, 105, 1, "sleep", ["sleep", "100"], str(root))
    gpu_csv = "".join(f"{index}, NVIDIA H800, 81559, {30000 if index == 0 else 0}, 50, 300.5, 700.00, GPU-{index}\n"
                      for index in range(4))
    outputs = {"--query-gpu": gpu_csv, "--query-compute-apps": "101, python3, 30000, GPU-0\n"}

    def smi(args):
        if not args:
            return "| NVIDIA-SMI 535.129.03   Driver Version: 535.129.03   CUDA Version: 12.2 |\n"
        return outputs[args[0].split("=")[0]]

    def sandbox():
        return {"steps": {name: {"ok": True, "error": None, "seconds": 0.01} for name in SANDBOX_STEPS},
                "cpus_usable": 192}

    mounts = _write(root / "mounts", f"overlay / overlay rw 0 0\nproc /proc proc rw 0 0\n"
                                     f"/dev/sda1 {root} ext4 rw 0 0\n")
    return Options(workspace=str(workspace), scan_repo=False, proc=str(proc), home=str(home),
                   conda_bases=(str(conda),), conda_registry=None, system_pythons=(), current_python=False,
                   listed=(str(root),), mounts=str(mounts), wiki_root=str(root / "wiki_rsi"), smi=smi,
                   sandbox=sandbox, import_timeout=120, root_seconds=60)


def selftest(out=None):
    """Run the whole inventory on a synthetic world and check what it must find; (passed, checks)."""
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="asset-selftest-", dir=out))
    try:
        options = build_world(base / "world")
        options.out = str(base / "out")
        code, summary = run(options)
        found = json.loads((base / "out" / "inventory.json").read_text(encoding="ascii"))
        ready = json.loads((base / "out" / "readiness.json").read_text(encoding="ascii"))
        bundle = (base / "out" / "return_bundle.txt").read_text(encoding="ascii")
        header, sections = parse(bundle)
        groups = ready["groups"]
        data = found["data"]
        driver = found["keepalive"]["drivers"][0]
        repo_import = next(entry for entry in found["imports"] if entry.get("repo"))
        checks = {
            "verdict_pass": code == EXIT_PASS and summary["verdict"] == "PASS",
            "bundle_verified": header.get("verdict") == "PASS" and all(item["sha256_ok"] for item in sections) and
            [item["path"] for item in sections] == ["readiness.json", "inventory.json"],
            "no_secret_in_bundle": "selftestsecretvalue" not in bundle and "selftest-hidden-value" not in bundle,
            "parquet_rows": data["math.rlvr_math"][0]["rows"] == 3 and
            data["math.rlvr_math"][0]["columns"] == ["messages", "ground_truth", "dataset"],
            "code_shards_partial": groups["code"]["items"]["train_data"]["state"] == "missing" and
            groups["code"]["items"]["train_data"]["evidence"] == ["train shards 2/39"],
            "alfworld_games": data["agent.alfworld"][0]["games"] == {"train": 2, "valid_seen": 1, "valid_unseen": 1},
            "flashrag_rows": data["qa.flashrag"][0]["by_subdir"]["nq"]["rows"] == 2,
            "decoy_not_matched": not data["math.aime"],
            "faiss_header": data["search.e5_index"][0]["faiss"] == {"fourcc": "IxFI", "d": 768, "ntotal": 3,
                                                                     "metric": "inner_product"},
            "models": ready["models"]["Qwen2.5-3B-Instruct"] == "available" and
            ready["models"]["Qwen2.5-7B-Instruct"] == "available" and ready["models"]["Qwen2.5-3B"] == "missing",
            "keepalive": driver["logs"][0]["last_step"] == 200 and driver["logs"][0]["step_seconds"]["count"] == 11
            and driver["checkpoints"]["groups"][0]["last"] == 200 and
            groups["searchr1_chain"]["items"]["keepalive"]["state"] == "available",
            "redacted_settings": driver["settings"]["trainer.hf_token"] == REDACTED,
            "repo_import_stub": chain_ok(repo_import) and repo_import["modules"]["verl.trainer.ppo.core_algos"][
                "advantage_estimators"] == ["gae", "grpo"],
            "multi_turn_seen": groups["math_tir"]["items"]["multi_turn_trainer"]["state"] == "available",
            "script_paths": any(check["exists"] for repo in found["repos"] for script in repo["train_scripts"]
                                for check in script["paths"] if check["key"] == "data.train_files") and
            any(check["exists"] is False for repo in found["repos"] for script in repo["train_scripts"]
                for check in script["paths"] if check["key"] == "data.val_files"),
            "gpus": groups["shared"]["items"]["gpus_4x80g"]["state"] == "available" and
            found["processes"]["listed"][0]["pid"] == 100,
            "search_group": groups["search"]["items"]["corpus"]["state"] == "available" and
            groups["search"]["items"]["index"]["state"] == "available" and
            groups["search"]["items"]["encoder"]["state"] == "available",
        }
        return all(checks.values()), checks
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ----------------------------------------------------------------------------- command line

def _scan_root(text):
    path, colon, depth = text.rpartition(":")
    return (path, int(depth)) if colon and depth.isdigit() else (text, 4)


def foreign_entries(out):
    """Names in an existing output directory that this inventory never writes: it then refuses to run there, so that
    replacing its own earlier files cannot touch anybody else's."""
    try:
        return sorted(item.name for item in Path(out).iterdir() if not OWN_NAMES.fullmatch(item.name))
    except OSError:
        return []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="the read-only inventory (CPU only)")
    one.add_argument("--out", default=None, help="output directory (default $WIKI_RSI_ROOT/asset-inventory)")
    one.add_argument("--workspace", default=WORKSPACE)
    one.add_argument("--drzero", default=None, help="the Dr. Zero repository when it is not under the workspace")
    one.add_argument("--scan-root", action="append", default=[], type=_scan_root, metavar="PATH[:DEPTH]")
    one.add_argument("--python", action="append", default=[], help="an extra interpreter to inventory")
    one.add_argument("--repo", action="append", default=[], help="an extra repository to inventory")
    one.add_argument("--import-timeout", type=int, default=300)
    one.add_argument("--root-seconds", type=int, default=300)
    one.add_argument("--skip-imports", action="store_true")
    two = sub.add_parser("selftest", help="the inventory on a synthetic world")
    two.add_argument("--out", default=None, help="where the temporary world is made (removed afterwards)")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        passed, checks = selftest(args.out)
        print(json.dumps({"selftest": "PASS" if passed else "FAIL", "checks": checks}))
        return EXIT_PASS if passed else EXIT_FAIL
    out = Path(args.out) if args.out else progress_root() / OUT_NAME
    if out.exists() and not out.is_dir():
        print(json.dumps({"verdict": "REFUSED", "reason": f"{out} is not a directory"}))
        return EXIT_USAGE
    foreign = foreign_entries(out)
    if foreign:
        print(json.dumps({"verdict": "REFUSED", "reason": f"{out} holds files this inventory did not write",
                          "examples": foreign[:5]}))
        return EXIT_USAGE
    options = Options(out=str(out), workspace=args.workspace, drzero=args.drzero, scan_roots=args.scan_root,
                      pythons=args.python, repos=args.repo, import_timeout=args.import_timeout,
                      root_seconds=args.root_seconds, skip_imports=args.skip_imports)
    code, summary = run(options)
    summary["bundle"] = [str(out / name) for name in summary["bundle"]]
    print(json.dumps(summary))
    return code


if __name__ == "__main__":
    sys.exit(main())
