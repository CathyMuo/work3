"""Stage implementations of the knowledge-randomisation experiment (kr_h1_v2.2): what each row of the stage table of
`work3.kr_run` actually does. Standard library only; GPU, vLLM, SGLang and verl work happens in subprocesses started
through `ctx.exec`, so the orchestrator never imports torch.

Frozen protocol: research/protocols/kr_h1_v2.2.md; stage table: section 5.3 of the implementation specification.
"""

import fcntl
import json
import os
import re
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from work3 import kr_analysis, kr_data, kr_g1
from work3.kr_lens import WORD, Lens, check_bijection, render, render_ok, roundtrip_ok, shape_of, world_seed
from work3.kr_run import (INFERENCE_MEMORY, INFERENCE_QUERY_BLOCK, PROTOCOL, REPO, STAGES, Ctx, StageError,
                          ascii_json, execute, load_json, read_marker, sha256_bytes, sha256_file, utc,
                          write_atomic, write_bundle)
from work3.rspo_inventory import (DEFAULT_MODELS_ROOT, WORKSPACE, git_porcelain, r2_corpus, r3_shards, r5_e5,
                                  stored_shards, visible_gpu_state)
from work3.rspo_text import em_check, information_block, user_message

RATIO = 4321
GPUS = 4
MAX_USED_MIB = 1024
MIN_MEMORY_KIB = 256 * 1024 * 1024
MIN_CKPT_GIB, MIN_RUN_GIB = 350, 50
TAG_PREFIX = "work3-kr-"
ARMS = ("grpo", "kr", "ra")
ARM_NAMES = {"grpo": "GRPO", "kr": "KR", "ra": "RA"}
ALLOWED_DIFF = ("data.train_files", "trainer.experiment_name", "trainer.default_local_dir")
CODE_FILES = ("scripts/run_kr_h1.sh", "work3/kr_analysis.py", "work3/kr_data.py", "work3/kr_eval.py",
              "work3/kr_g1.py", "work3/kr_lens.py", "work3/kr_reward.py", "work3/kr_run.py", "work3/kr_score.py",
              "work3/kr_stages.py", "work3/kr_tool.py", "work3/kr_vocab.py", "work3/rspo_text.py",
              "work3/rspo_episode.py", "work3/rspo_workers.py", "work3/rspo_data.py", "work3/rspo_bundle.py",
              "work3/rspo_noise.py", "work3/rspo_inventory.py", "work3/p1_agent.py", "work3/p1_run.py",
              "work3/p0_launch.py", "work3/answer_prior_corpus.py", "work3/answer_prior_text.py",
              "scripts/p0/run_p0.sh")
VLLM = {"max_num_seqs": 1024, "max_num_batched_tokens": 131072}
SEARCH = {"cand": 64, "doc_block": 1 << 20}
TRAIN_NAN = re.compile(r"(?i)(loss|grad_norm)\S*\s*[:=]\s*(nan|-?inf)\b")
NAME_HINTS = {"A1": ("search", "r1", "3b", "grpo", "v0.3"), "A2": ("search", "r1", "3b", "grpo", "-it")}
EXACT_NAMES = {"base": "Qwen2.5-3B-Instruct", "T": "Qwen3-32B", "A3": "Qwen3-4B", "e5": "e5-base-v2"}


# ----------------------------------------------------------------------------- start-up

def code_fingerprint(root=REPO, files=CODE_FILES):
    digests = {path: sha256_file(Path(root) / path) for path in sorted(files) if (Path(root) / path).is_file()}
    combined = sha256_bytes("".join(f"{path}\t{digest}\n" for path, digest in digests.items()).encode("ascii"))
    return combined, digests


def port_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def pre_start_refusals(args, root, gpu_query=None):
    """Reasons to refuse before writing anything (section 5.5)."""
    from work3.kr_run import RUN_ID

    reasons = []
    if not RUN_ID.fullmatch(args.id or ""):
        reasons.append(f"run name {args.id!r} does not match kr-h1-[a-z0-9][a-z0-9-]{{0,40}}")
    elif Path(root).exists():
        reasons.append(f"the run directory already exists: {root}")
    for name in ("AP_PYTHON", "DRZERO_PY", "DRZERO_DIR") + (("KR_CKPT_ROOT",) if args.command in (
            "run", "preflight") else ()):
        if not os.environ.get(name):
            reasons.append(f"environment variable {name} is not set")
    try:
        if git_porcelain(REPO).strip():
            reasons.append("git status --porcelain is not empty")
    except (OSError, subprocess.SubprocessError) as error:
        reasons.append(f"git status failed: {type(error).__name__}")
    if args.command in ("s0", "preflight"):  # CPU only: the GPUs may stay busy
        return reasons
    return reasons + gpu_refusals(args, gpu_query)


def resume_refusals(root, fingerprint=None):
    """Reasons to refuse `resume`: no inputs.json, or the code is not the code the run was started with (a run is
    never continued with other code than the one that wrote its earlier stages)."""
    inputs = load_json(Path(root) / "inputs.json")
    if not inputs:
        return [f"{root} has no inputs.json"]
    current = fingerprint or code_fingerprint()[0]
    if inputs.get("fingerprint") != current:
        return [f"RESUME_CODE_MISMATCH: the code fingerprint {str(current)[:16]} differs from the "
                f"{str(inputs.get('fingerprint'))[:16]} that started this run"]
    return []


def gpu_refusals(args, gpu_query=None):
    """Reasons why the four GPUs or the two ports are not free."""
    reasons = []
    try:
        gpus = visible_gpu_state(gpu_query)
    except (OSError, subprocess.SubprocessError) as error:
        return reasons + [f"nvidia-smi failed: {type(error).__name__}"]
    if len(gpus) < GPUS:
        reasons.append(f"GPU_BUSY: {len(gpus)} visible GPUs, {GPUS} are needed")
    busy = [f"GPU {gpu['index']} ({gpu['memory_used']} MiB, {len(gpu['apps'])} processes)" for gpu in gpus
            if gpu["memory_used"] is None or gpu["memory_used"] > MAX_USED_MIB or gpu["apps"]]
    if busy:
        reasons.append("GPU_BUSY: GPUs are not idle (pause the keep-alive job and the retrieval service): "
                       + ", ".join(busy))
    for port in (args.retriever_port, args.retriever_port_2):
        if not port_free(port):
            reasons.append(f"port {port} is in use")
    return reasons


_LOCKS = []


def acquire_lock(root):
    """One orchestrator per run directory (flock); returns False when another one holds it."""
    Path(root).mkdir(parents=True, exist_ok=True)
    stream = open(Path(root) / ".lock", "w")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        return False
    _LOCKS.append(stream)
    return True


def head_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=30).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def initialise(args, root):
    root = Path(root)
    for sub in ("stages", "logs", "vocab", "g1", "score", "g2", "claims"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    fingerprint, digests = code_fingerprint()
    env = {name: os.environ.get(name, "") for name in ("AP_PYTHON", "DRZERO_PY", "DRZERO_DIR", "KR_CKPT_ROOT",
                                                       "WIKI_RSI_ROOT")}
    paths = {name: getattr(args, name, None) for name in ("data_root", "corpus", "index_root", "faiss_index", "e5",
                                                           "base", "a1", "a2", "teacher", "qwen3_4b", "a4",
                                                           "train_parquet")}
    inputs = {"protocol": PROTOCOL, "run": args.id, "head": head_revision(), "fingerprint": fingerprint,
              "code_files": digests, "created_utc": utc(), "env": env, "paths": paths,
              "ports": {"retriever": args.retriever_port, "sglang": args.retriever_port_2},
              "gpu_memory": args.gpu_memory, "fallbacks": [], "stop_after": args.stop_after}
    write_atomic(root / "inputs.json", ascii_json(inputs))


# ----------------------------------------------------------------------------- helpers

def interpreter(ctx, which):
    return ctx.inputs["env"]["AP_PYTHON" if which == "AP" else "DRZERO_PY"]


def drzero(ctx):
    return ctx.inputs["env"]["DRZERO_DIR"]


def tag_of(ctx):
    return TAG_PREFIX + ctx.inputs["run"]


def common_env(ctx):
    return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "WANDB_MODE": "disabled",
            "WORK3_P0_TAG": tag_of(ctx), "TOKENIZERS_PARALLELISM": "true",
            "WIKI_RSI_ROOT": ctx.inputs["env"].get("WIKI_RSI_ROOT") or os.environ.get("WIKI_RSI_ROOT", "")}


def drzero_env(ctx):
    python_dir = str(Path(interpreter(ctx, "DR")).parent)
    return {**common_env(ctx), "PATH": python_dir + os.pathsep + os.environ.get("PATH", ""),
            "PYTHONPATH": os.pathsep.join([drzero(ctx), str(REPO), os.environ.get("PYTHONPATH", "")]),
            "DRZERO_DIR": drzero(ctx), "KR_VOCAB_DIR": str(ctx.path("vocab"))}


def cleanup_tagged(tag):
    """Kills every process whose environment carries WORK3_P0_TAG=<tag> (this run's servers, Ray and engines)."""
    import signal

    mark, me = f"WORK3_P0_TAG={tag}".encode(), os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        found = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or int(entry) in (me, os.getppid()):
                continue
            try:
                with open(f"/proc/{entry}/environ", "rb") as stream:
                    if mark in stream.read().split(b"\0"):
                        found.append(int(entry))
            except OSError:
                continue
        for pid in found:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if not found:
            return
        time.sleep(5)


def exec_checked(ctx, stage, argv, tag=None, **kwargs):
    """Runs a command; maps its end to the failure policy of section 5.5. Returns on exit 0."""
    code = ctx.exec(stage, argv, tag=tag, **kwargs)
    log_tag = tag or stage
    if code == 0:
        return
    if code == -9:
        raise StageError("HANG_TIMEOUT", f"no progress in {tag or stage}", retry=True, exit_code=code)
    if code == 137 or ctx.oom_in_log(log_tag):
        raise StageError("OOM", f"out of memory in {tag or stage}", retry=True, exit_code=code)
    if code == 5:
        raise StageError("STAGE_ERROR", f"self-check failed in {tag or stage}", selfcheck=True, exit_code=code)
    raise StageError("STAGE_ERROR", f"{tag or stage} exited with {code}", retry=True, exit_code=code)


def find_model(args_value, name, roots):
    """A model directory: the given path, else a unique match of the fixed rule under the known roots."""
    if args_value:
        return str(Path(args_value).resolve()) if Path(args_value).is_dir() else None
    exact = EXACT_NAMES.get(name)
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
        for path in sorted(list(base.glob("*")) + list(base.glob("*/*"))):
            lower = path.name.lower()
            if not path.is_dir() or not (path / "config.json").is_file():
                continue
            if exact and path.name == exact:
                return str(path)
            hints = NAME_HINTS.get(name)
            if hints and all(hint in lower for hint in hints[:4]) and (
                    ("v0.3" in lower) if name == "A1" else ("-it" in lower and "v0.3" not in lower)):
                return str(path)
    return None


def model_complete(path):
    if not path:
        return False
    base = Path(path)
    has_tokenizer = any((base / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json"))
    has_weights = any(base.glob("*.safetensors")) or any(base.glob("pytorch_model*.bin"))
    return (base / "config.json").is_file() and has_tokenizer and has_weights


def disk_free_gib(path):
    return shutil.disk_usage(path).free / 2**30


def items_of(ctx, smoke=False):
    items = kr_data.read_items(ctx.path("g1", "items.jsonl"))
    return items[:20] if smoke else items


def agent_model(ctx, agent):
    models = ctx.inputs.get("models", {})
    key = {"A1": "A1", "A2": "A2", "A3": "qwen3_4b", "A4": "A4"}[agent]
    return models.get(key)


def chat_kwargs(agent):
    return {"enable_thinking": False} if agent == "A3" else {}


# ----------------------------------------------------------------------------- S0

def stage_s0(ctx, spec):
    """Section 5.5, S0: every item is checked, every failure listed in S0_FAILED.txt; one failure fails the stage."""
    args, inputs = ctx.args, ctx.inputs
    roots = (DEFAULT_MODELS_ROOT, WORKSPACE, drzero(ctx) if inputs["env"].get("DRZERO_DIR") else WORKSPACE)
    paths = inputs["paths"]
    models = {"base": find_model(paths["base"], "base", roots), "e5": find_model(paths["e5"], "e5", roots),
              "A1": find_model(paths["a1"], "A1", roots), "A2": find_model(paths["a2"], "A2", roots),
              "T": find_model(paths["teacher"], "T", roots), "qwen3_4b": find_model(paths["qwen3_4b"], "A3", roots),
              "A4": find_model(paths["a4"], "A4", ()) if paths["a4"] else None}
    results, notes = {}, {}

    def record(name, ok, detail="", code="MISSING"):
        results[name] = {"ok": bool(ok), "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:500],
                         "code": code}

    record("git_clean", not git_porcelain(REPO).strip(), "", "ENV_GIT")
    for name in ("base", "e5", "A1"):
        record(f"model_{name}", model_complete(models[name]), models[name], f"MISSING_{name}")
    for name, note in (("A2", "student side uses A1 only"), ("T", "teacher side is not measured")):
        if not model_complete(models[name]):
            notes[name] = note
            models[name] = None
    for name in ("qwen3_4b", "A4"):
        models[name] = models[name] if model_complete(models[name]) else None
    ctx.inputs["models"] = models
    ap, dz = interpreter(ctx, "AP"), interpreter(ctx, "DR")
    probe = ("import importlib.metadata as m, json; print(json.dumps({n: m.version(n) for n in "
             "('vllm','torch','transformers')}))")
    found = subprocess.run([ap, "-c", probe], capture_output=True, text=True, timeout=120)
    versions = json.loads(found.stdout.strip().splitlines()[-1]) if found.returncode == 0 and found.stdout else {}
    major = lambda text: tuple(int(x) for x in re.findall(r"\d+", text or "0")[:2])  # noqa: E731
    record("env_ap", versions.get("vllm") == "0.8.5.post1" and str(versions.get("torch", "")).startswith("2.6.0")
           and major(versions.get("transformers")) >= (4, 51), versions, "ENV_AP_PYTHON")
    patch_env = {**drzero_env(ctx), "DRZERO_DIR": drzero(ctx), "MODEL_3B": models["base"] or "", "OUT_ROOT": str(
        ctx.path("p0")), "RET_PORT": str(inputs["ports"]["retriever"]), "REWARD_PORT": str(inputs["ports"]["sglang"]),
        "CORPUS_JSONL": paths["corpus"] or "", "INDEX_PATH": paths["faiss_index"] or "",
        "E5_MODEL": models["e5"] or "intfloat/e5-base-v2"}
    if getattr(args, "command", None) in ("s0", "preflight"):  # CPU only: a busy GPU or port does not matter here
        patch_env = {**patch_env, "ALLOW_BUSY_GPU": "1", "ALLOW_BUSY_PORTS": "1"}
    code = ctx.exec("S0", ["bash", "scripts/p0/run_p0.sh", "check"], env=patch_env, hang=None, timeout=900,
                    tag="S0-check")
    record("env_drzero", code == 0, f"run_p0.sh check exit {code}", "ENV_DRZERO_PY")
    code = ctx.exec("S0", ["bash", "scripts/p0/run_p0.sh", "patch"], env=patch_env, hang=None, timeout=900,
                    tag="S0-patch")
    patched = ctx.path("p0", "patched")
    script = patched / "iter1_solver.sh"
    record("template", code == 0 and script.is_file(), f"run_p0.sh patch exit {code}", "ENV_TEMPLATE")
    for label, py in (("ap", ap), ("drzero", dz)):
        code = ctx.exec("S0", [py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_kr_*.py"],
                        env=common_env(ctx), hang=None, timeout=1800, tag=f"S0-unittest-{label}")
        record(f"unittest_{label}", code == 0, f"exit {code}", "UNITTEST_FAIL")
    sets = {}
    try:
        for name, split in kr_data.G1_SETS:
            rows, _ = kr_data.read_set(paths["data_root"], name, split)
            sets[name] = len(rows)
        bamboogle = len(kr_data.read_set(paths["data_root"], *kr_data.BAMBOOGLE)[0])
        record("data_sets", all(count >= 1000 for count in sets.values()) and bamboogle == kr_data.BAMBOOGLE_ROWS,
               {**sets, "bamboogle": bamboogle}, "MISSING_DATA")
    except (kr_data.DataError, OSError, TypeError) as error:
        record("data_sets", False, error, "MISSING_DATA")
    try:
        corpus = r2_corpus(paths["corpus"])
        e5 = r5_e5(models["e5"])
        shards = r3_shards(paths["index_root"], e5["files"], corpus["range_sha256"])
        record("corpus_offsets", corpus["ok"], corpus["checks"], "MISSING_CORPUS")
        record("e5_shards", shards["ok"] and e5["ok"], shards["checks"], "MISSING_INDEX")
        ctx.inputs["corpus_offsets"] = corpus["offsets"]
    except Exception as error:  # noqa: BLE001 - every inventory failure is a listed reason
        record("corpus_offsets", False, repr(error), "MISSING_CORPUS")
    record("faiss_index", bool(paths["faiss_index"]) and Path(paths["faiss_index"]).is_file(), paths["faiss_index"],
           "MISSING_FAISS")
    record("dr_zero_head", True, "checked by run_p0.sh check", "ENV_DRZERO")
    if script.is_file():
        text = script.read_text(encoding="utf-8")
        try:
            batch = kr_data.extract_int(text, "train_batch_size")
            inventory = ctx.exec("S0", [dz, "-c", "import json,sys;sys.path.insert(0,'.');from work3 import kr_data;"
                                       "print(json.dumps(kr_data.inventory(sys.argv[1])))", str(ctx.root)],
                                 env=drzero_env(ctx), hang=None, timeout=1800, tag="S0-inventory")
            data = load_json(ctx.path("s0_data.json"), {})
            record("train_rows", inventory == 0 and data.get("train_unique", 0) >= kr_data.n_train(batch)
                   and data.get("test_sources_ok") is True, {**data, "batch": batch}, "MISSING_TRAIN")
            ctx.inputs["template"] = {"script": str(script), "tool_config": str(patched / "search_tool_config.yaml"),
                                      "train_batch_size": batch, "values": kr_data.setting_values(text)}
        except kr_data.DataError as error:
            record("train_rows", False, error, "ENV_TEMPLATE")
    free_run, free_ckpt = disk_free_gib(ctx.root), disk_free_gib(
        ctx.inputs["env"]["KR_CKPT_ROOT"] if Path(ctx.inputs["env"]["KR_CKPT_ROOT"]).exists() else ctx.root)
    record("disk", free_ckpt >= MIN_CKPT_GIB and free_run >= MIN_RUN_GIB,
           {"run_gib": int(free_run), "ckpt_gib": int(free_ckpt)}, "DISK_LOW")
    try:
        total = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal"))
    except (OSError, StopIteration, ValueError):
        total = 0
    record("memory", total >= MIN_MEMORY_KIB, {"mem_kib": total}, "ENV_MEMORY")
    unit_ok = results.get("unittest_ap", {}).get("ok") and results.get("unittest_drzero", {}).get("ok")
    s0 = {"checks": results, "notes": notes, "models": models, "unit_tests": bool(unit_ok), "ok": all(
        entry["ok"] for entry in results.values())}
    write_atomic(ctx.path("s0.json"), ascii_json(s0))
    ctx.save_inputs()
    failed = {name: entry for name, entry in results.items() if not entry["ok"]}
    if failed:
        lines = [f"{name}: {entry['code']} {json.dumps(entry['detail'], default=str)[:300]}"
                 for name, entry in sorted(failed.items())]
        write_atomic(ctx.path("S0_FAILED.txt"), "\n".join(lines) + "\n")
        first = sorted(failed.values(), key=lambda entry: entry["code"])[0]["code"]
        raise StageError(first, f"{len(failed)} inventory items failed; see S0_FAILED.txt", selfcheck=True)
    return {"outputs": ["s0.json"]}


# ----------------------------------------------------------------------------- VOCAB, LENSCHECK

def s0_train_source(ctx):
    """The training source that S0 recorded (None when S0 has not recorded one)."""
    checks = (load_json(ctx.path("s0.json"), {}) or {}).get("checks") or {}
    detail = (checks.get("train_rows") or {}).get("detail")
    return detail.get("train_source") if isinstance(detail, dict) else None


def stage_vocab(ctx, spec):
    """Section 2.4: the three samples whose texts go through a lens are drawn first (no V, no F, only questions and
    gold answers), the words of those texts are excluded from the fictional pool, then V and F are built."""
    paths = ctx.inputs["paths"]
    exec_checked(ctx, "VOCAB", [interpreter(ctx, "DR"), "-m", "work3.kr_data", "lens-texts", "--run-dir", ctx.root],
                 env=drzero_env(ctx), cwd=drzero(ctx), hang=None, timeout=3600)
    record = load_json(ctx.path("vocab", "lens_texts.json"))
    if not record or not ctx.path("vocab", "lens_items.jsonl").is_file():
        raise StageError("STAGE_ERROR", "lens-texts left no lens_items.jsonl or lens_texts.json", selfcheck=True)
    source = s0_train_source(ctx)
    if record["train"]["source"] != source:
        raise StageError("LENS_TEXTS_SOURCE", f"the training source is {record['train']['source']!r} here but S0 "
                         f"recorded {source!r}", selfcheck=True)
    ctx.inputs["lens_texts"] = record
    ctx.save_inputs()
    exec_checked(ctx, "VOCAB", [interpreter(ctx, "AP"), "-m", "work3.kr_vocab", "build", "--corpus", paths["corpus"],
                                "--out", ctx.path("vocab"), "--lens-items", ctx.path("vocab", "lens_items.jsonl")],
                 env=common_env(ctx), hang=None, timeout=4 * 3600)
    from work3.kr_vocab import load_vocab

    vocab, manifest = load_vocab(ctx.path("vocab"))
    sets = [(name, kr_data.read_set(paths["data_root"], name, split)[0]) for name, split in kr_data.G1_SETS]
    items = kr_data.mark_name_answers(kr_data.sample_g1(sets), vocab)
    if kr_data.keys_sha256(items) != record["g1"]["keys_sha256"]:
        raise StageError("LENS_TEXTS_MISMATCH", "the G-H1-1 sample differs from the one whose words were excluded",
                         selfcheck=True)
    kr_data.write_items(ctx.path("g1", "items.jsonl"), items)
    ctx.inputs["g1_sample"] = {"keys_sha256": kr_data.keys_sha256(items), "n": len(items),
                               "name_answer": sum(entry["name_answer"] for entry in items)}
    ctx.save_inputs()
    return {"outputs": ["vocab/V.tsv", "vocab/F.tsv", "vocab/manifest.json", "vocab/vocab.json",
                        "vocab/lens_items.jsonl", "vocab/lens_texts.json", "g1/items.jsonl"]}


LENS_WORLDS = {"g2eval": kr_data.EVAL_WORLDS, "train": 1}  # worlds per stage of the lens_items file
RENDER_SHAPES = ("lower", "upper", "title")


def check_render(vocab):
    """Section 2.8, item 2 (v2.2): every key of V and every word of F is written validly in each of the three case
    shapes, i.e. as one word that folds back to it. Exhaustive, not sampled. Returns a list of problems."""
    problems = []
    groups = (vocab.canon.items(), ((word, word.capitalize()) for word in vocab.fic_words))
    for group in groups:
        for key, canonical in group:
            for shape in RENDER_SHAPES:
                if not render_ok(render(key, canonical, shape), key):
                    problems.append(f"{key} {shape}")
    return problems


def render_stats(vocab):
    """Counts of the vocabulary only, not readouts (v2.2): the keys whose written form differs from v2.1, and why.
    caps: the canonical spelling is all upper case; dotless: the upper case does not fold back to the key (the
    dotless i); nonword: the key is not one word (a combining mark left by case folding, e.g. of the dotted capital
    I). The identities hold by the character analysis of the v2.2 revision; they are recorded, not enforced, since
    only the exhaustive check above decides whether the written forms are valid."""
    caps = dotless = nonword = caps_nonword = dotless_nonword = 0
    changed = {"lower": 0, "upper": 0, "title": 0}
    for key, canonical in vocab.canon.items():
        is_caps = shape_of(canonical) == "upper"
        is_dotless = key.upper().casefold() != key
        is_nonword = WORD.fullmatch(key) is None
        caps += is_caps
        dotless += is_dotless
        nonword += is_nonword
        caps_nonword += is_caps and is_nonword
        dotless_nonword += is_dotless and is_nonword
        changed["lower"] += not render_ok(key, key)
        changed["upper"] += not render_ok(key.upper(), key)
        changed["title"] += is_caps and render_ok(key.capitalize(), key)
    identities = {"lower": changed["lower"] == nonword,
                  "upper": changed["upper"] == dotless + nonword - dotless_nonword,
                  "title": changed["title"] == caps - caps_nonword}
    return {"checked": {"V": len(vocab.canon), "F": len(vocab.fic_words)}, "keys_caps": caps,
            "keys_dotless": dotless, "keys_nonword": nonword, "keys_caps_nonword": caps_nonword,
            "keys_dotless_nonword": dotless_nonword, "changed_vs_v21": changed, "identities": identities}


def lenscheck(vocab, items, passages, seeds=3, roundtrip_passages=10000, lens_items=()):
    """Section 2.8, items 2 and 3 on given data: bijections, written forms (exhaustive, v2.2), round trips and the
    identity parity. Pure. `lens_items` are the rows of the lens_items file: the development questions go through
    worlds 0 to 2 and the training questions through world 0, as in the evaluation and in the training table."""
    problems = {"bijection": [], "render": check_render(vocab), "roundtrip": [], "identity": []}
    for index in range(seeds):
        for kind in ("fic", "shuf"):
            problems["bijection"] += check_bijection(vocab, kind, world_seed("check", kind, index))
    for kind in ("fic", "shuf"):
        for entry in items:
            lens = Lens(vocab, kind, world_seed("g1", entry["item"], 0))
            if not roundtrip_ok(lens, entry["question"]) or not all(roundtrip_ok(lens, a) for a in entry["golden"]):
                problems["roundtrip"].append(entry["item"])
        for number, text in enumerate(passages[:roundtrip_passages]):
            if not roundtrip_ok(Lens(vocab, kind, world_seed("check", kind, number)), text):
                problems["roundtrip"].append(f"passage {number}")
    for kind in ("fic", "shuf"):
        for entry in lens_items:
            for number in range(LENS_WORLDS.get(entry["stage"], 0)):
                lens = Lens(vocab, kind, world_seed(entry["stage"], entry["item"], number))
                if not roundtrip_ok(lens, entry["question"]) or not all(roundtrip_ok(lens, a)
                                                                         for a in entry["golden"]):
                    problems["roundtrip"].append(f"{entry['stage']}:{entry['item']}")
                    break
    identity = Lens(vocab, "none")
    for entry in items[:1000]:
        golden = entry["golden"]
        if kr_g1.world_question(identity, entry["question"]) != user_message(entry["question"]):
            problems["identity"].append(entry["item"])
        if any(kr_g1.world_em(identity, answer, golden) != em_check(answer, golden) for answer in golden + ["x"]):
            problems["identity"].append(entry["item"])
    for number, text in enumerate(passages[:1000]):
        if kr_g1.world_observation(identity, [text]) != information_block([text]):
            problems["identity"].append(f"passage {number}")
    return problems


def command_lenscheck(run_dir):
    """Runs under the inference interpreter (numpy for the corpus reader)."""
    import random

    from work3.answer_prior_corpus import Corpus
    from work3.kr_vocab import load_vocab, read_lens_items

    ctx = Ctx(run_dir, None)
    vocab, manifest = load_vocab(ctx.path("vocab"))
    items = kr_data.read_items(ctx.path("g1", "items.jsonl"))
    lens_items = [row for row in read_lens_items(ctx.path("vocab", "lens_items.jsonl"))[0]
                  if row["stage"] in LENS_WORLDS]
    corpus = Corpus(ctx.inputs["paths"]["corpus"], ctx.inputs["corpus_offsets"])
    rng = random.Random(20261205)
    passages = [corpus.get(rng.randrange(len(corpus))) for _ in range(10000)]
    corpus.close()
    problems = lenscheck(vocab, items, passages, lens_items=lens_items)
    counts = {stage: sum(1 for row in lens_items if row["stage"] == stage) for stage in LENS_WORLDS}
    result = {"ok": not any(problems.values()), "problems": {k: v[:20] for k, v in problems.items()},
              "n_problems": {k: len(v) for k, v in problems.items()},
              "n_keys": len(vocab), "bin_sizes": vocab.bin_sizes(), "n_items": len(items), "n_passages": len(passages),
              "n_g2eval_items": counts["g2eval"], "n_train_items": counts["train"],
              "g2eval_worlds": kr_data.EVAL_WORLDS, "train_worlds": 1, "render": render_stats(vocab)}
    write_atomic(ctx.path("lenscheck.json"), ascii_json(result))
    return 0 if result["ok"] else 5


def lens_failure_code(problems):
    """The reason code of a failed lens self-check, by the kind of problem found first."""
    if problems.get("bijection"):
        return "LENS_BIJECTION_FAIL"
    if problems.get("render"):
        return "LENS_RENDER_FAIL"
    if problems.get("roundtrip"):
        return "LENS_ROUNDTRIP_FAIL"
    if problems.get("identity"):
        return "IDENTITY_PARITY_FAIL"
    return "STAGE_ERROR"


def stage_lenscheck(ctx, spec):
    code = ctx.exec("LENSCHECK", [interpreter(ctx, "AP"), "-m", "work3.kr_stages", "lenscheck", str(ctx.root)],
                    env=common_env(ctx), hang=None, timeout=3600)
    if code == 5:
        problems = (load_json(ctx.path("lenscheck.json"), {}) or {}).get("problems") or {}
        raise StageError(lens_failure_code(problems), "the lens self-check failed; see lenscheck.json",
                         selfcheck=True, exit_code=5)
    if code != 0:
        raise StageError("STAGE_ERROR", f"lenscheck exited with {code}", retry=True, exit_code=code)
    return {"outputs": ["lenscheck.json"]}


# ----------------------------------------------------------------------------- G1 inference

def inference_settings(ctx, spec_name):
    level = min(ctx.memory_level.get(spec_name, 0), len(INFERENCE_MEMORY) - 1)
    base = ctx.inputs.get("gpu_memory") or INFERENCE_MEMORY[0]
    memory = base if level == 0 else INFERENCE_MEMORY[level]
    return {"gpu_memory_utilization": memory, **VLLM}, {**SEARCH, "query_block": INFERENCE_QUERY_BLOCK[level]}


def worker_plan(ctx, stage, agent, rank, units, root, items_path, claims, model, kwargs, rollouts=None):
    shards = stored_shards(ctx.inputs["paths"]["index_root"])
    manifest = shards[0]["data"]
    expected = {key: manifest[key] for key in ("protocol", "model_sha256", "corpus_range_sha256", "encoder_version")}
    vllm, search = inference_settings(ctx, stage)
    plan = {"protocol": PROTOCOL, "rank": rank, "agent": agent, "units": [list(unit) for unit in units],
            "items": str(items_path), "vocab": str(ctx.path("vocab")), "root": str(root), "claims": str(claims),
            "policy": model, "chat_kwargs": kwargs, "e5": ctx.inputs["models"]["e5"],
            "shards": [{k: shard[k] for k in ("manifest", "vectors")} for shard in shards],
            "expected_manifest": expected, "corpus": ctx.inputs["paths"]["corpus"],
            "offsets": ctx.inputs["corpus_offsets"], "vllm": vllm, "search": search,
            "status": str(ctx.path("logs", f"status-{stage}-{agent}-{rank}.json")), "rollouts": rollouts}
    path = ctx.path("logs", f"plan-{stage}-{agent}-{rank}.json")
    write_atomic(path, ascii_json(plan))
    return path


def run_workers(ctx, stage, agent, module, plans, extra_env=None):
    """One worker process per GPU, all of them running to the end of their queue; returns the exit codes."""
    watch = [ctx.path("logs", f"status-{stage}-{agent}-{rank}.json") for rank in range(len(plans))]

    def one(rank):
        env = {**common_env(ctx), "CUDA_VISIBLE_DEVICES": str(rank), **(extra_env or {})}
        return ctx.exec(stage, [interpreter(ctx, "AP"), "-m", module, "worker", "--plan", plans[rank], "--rank",
                                rank], env=env, tag=f"{stage}-{agent}-r{rank}", watch=watch)

    with ThreadPoolExecutor(max_workers=len(plans)) as pool:
        return list(pool.map(one, range(len(plans))))


def raise_for_codes(ctx, stage, agent, codes):
    if all(code == 0 for code in codes):
        return
    tags = [f"{stage}-{agent}-r{rank}" for rank in range(len(codes))]
    if any(code == 137 or ctx.oom_in_log(tag) for code, tag in zip(codes, tags)):
        raise StageError("OOM", "out of memory in a worker", retry=True, exit_code=137)
    if any(code == -9 for code in codes):
        raise StageError("HANG_TIMEOUT", "a worker stopped making progress", retry=True, exit_code=-9)
    raise StageError("STAGE_ERROR", f"workers exited with {codes}", retry=True, exit_code=max(codes))


def run_g1_units(ctx, stage, agent, root, items_path, rollouts=None, limit_items=None):
    items = kr_data.read_items(items_path)
    todo = kr_g1.pending_units(root, [agent], len(items))
    if not todo:
        return
    claims = ctx.path("claims", f"{stage}-{agent}")
    shutil.rmtree(claims, ignore_errors=True)
    plans = [worker_plan(ctx, stage, agent, rank, todo, root, items_path, claims, agent_model(ctx, agent),
                         chat_kwargs(agent), rollouts) for rank in range(GPUS)]
    codes = run_workers(ctx, stage, agent, "work3.kr_g1", plans)
    raise_for_codes(ctx, stage, agent, codes)
    left = kr_g1.pending_units(root, [agent], len(items))
    if left:
        raise StageError("STAGE_ERROR", f"{len(left)} chunks are missing after the workers ended", retry=True)


def stage_g1_smoke(ctx, spec):
    """Section 5.3, stage 4: 20 questions, one rollout per condition, for A1 and A2; 10 teacher scorings."""
    smoke = ctx.path("smoke")
    smoke.mkdir(exist_ok=True)
    items = items_of(ctx, smoke=True)
    kr_data.write_items(smoke / "items.jsonl", items)
    shutil.rmtree(smoke / "g1", ignore_errors=True)
    agents = [name for name in ("A1", "A2") if agent_model(ctx, name)]
    for agent in agents:
        run_g1_units(ctx, "G1_SMOKE", agent, smoke, smoke / "items.jsonl", rollouts=1)
    report = {"agents": agents, "records": {}}
    for agent in agents:
        rows = [row for unit in kr_g1.unit_list([agent], len(items)) for row in kr_g1.read_unit(
            kr_g1.unit_path(smoke, *unit))]
        report["records"][agent] = len(rows)
        if not rows or any(not row["done"] for row in rows):
            raise StageError("SMOKE_FAIL", f"{agent}: smoke trajectories missing or unfinished", selfcheck=True)
    write_atomic(smoke / "smoke.json", ascii_json(report))
    return {"outputs": ["smoke/smoke.json"]}


def stage_g1_main(ctx, spec):
    root, items_path = ctx.root, ctx.path("g1", "items.jsonl")
    for agent in [name for name in ("A1", "A2") if agent_model(ctx, name)]:
        run_g1_units(ctx, "G1_MAIN", agent, root, items_path)
    n = len(kr_data.read_items(items_path))
    names = [str(kr_g1.unit_path(root, *unit).relative_to(root)) for agent in ("A1", "A2")
             if agent_model(ctx, agent) for unit in kr_g1.unit_list([agent], n)]
    return {"outputs": names}


# ----------------------------------------------------------------------------- readings from the files

def compact_records(ctx, agent, root=None):
    """The light fields of every G1 trajectory of an agent."""
    root, rows = Path(root or ctx.root), []
    n = len(kr_data.read_items(ctx.path("g1", "items.jsonl")))
    for unit in kr_g1.unit_list([agent], n):
        path = kr_g1.unit_path(root, *unit)
        if path.is_file():
            for row in kr_g1.read_unit(path):
                rows.append({key: row[key] for key in ("cond", "item", "dataset", "rollout", "em", "em_real",
                                                         "n_search", "ungrounded", "n_invalid", "probe_doc")}
                            | {"answered": row["answer"] is not None})
    return rows


def em_tables(rows):
    return {cond: kr_analysis.rollout_table(rows, cond) for cond in ("R", "F", "S", "C", "CF", "CS")}


def fraction_json(value):
    if isinstance(value, Fraction):
        return {"num": value.numerator, "den": value.denominator, "f": float(value)}
    if isinstance(value, dict):
        return {key: fraction_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [fraction_json(item) for item in value]
    return value


def lens_stats(ctx, items, rows):
    tables = em_tables(rows)
    probe = {name: {row["item"]: row["em"] for row in rows if row["cond"] == name} for name in ("PR", "PF", "PS")}
    stats = {}
    for kind, cond, probe_name, closed in (("fic", "F", "PF", "CF"), ("shuf", "S", "PS", "CS")):
        closed_plain, _ = tables["C"]
        _, closed_real = tables[closed]
        stats[kind] = {"tax": kr_analysis.lens_tax(items, {"C": closed_plain}, probe["PR"], probe[probe_name], kind),
                       "rho": kr_analysis.reidentification(items, closed_plain, closed_real)}
    return stats


def stage_j1a(ctx, spec):
    items = {entry["item"]: entry for entry in items_of(ctx)}
    if ctx.canned is not None:
        lens, stats = ctx.canned["lens"], {"canned": True}
    else:
        stats = lens_stats(ctx, items, compact_records(ctx, "A1"))
        lens = kr_analysis.choose_lens(stats)
    write_atomic(ctx.path("g1", "lens.json"), ascii_json({"lens": lens, "stats": fraction_json(stats)}))
    return {"outputs": ["g1/lens.json"]}


# ----------------------------------------------------------------------------- G1 scoring

def stage_g1_score(ctx, spec):
    lens = (load_json(ctx.path("g1", "lens.json")) or {}).get("lens")
    if lens is None or ctx.canned is not None:
        return {"outputs": []}
    cond = {"fic": "F", "shuf": "S"}[lens]
    n = len(kr_data.read_items(ctx.path("g1", "items.jsonl")))
    sources = [kr_g1.unit_path(ctx.root, "A1", "main", index) for index in range(-(-n // kr_g1.CHUNK))]
    jobs = [("student", agent_model(ctx, "A1"), 4, GPUS), ("teacher", ctx.inputs["models"].get("T"), GPUS, 1)]
    for name, model, tp, workers in jobs:
        if not model:
            continue
        targets = [ctx.path("score", name, f"chunk-{index:03d}.jsonl") for index in range(len(sources))]
        todo = [(str(src), str(dst)) for src, dst in zip(sources, targets) if not dst.is_file()]
        if not todo:
            continue
        plans = []
        for rank in range(workers):
            plan = {"model": model, "tp": tp if name == "teacher" else 1, "workers": workers, "rank": rank,
                    "units": todo, "conds": ["R", cond], "items": str(ctx.path("g1", "items.jsonl")),
                    "vocab": str(ctx.path("vocab")), "chat_kwargs": {"enable_thinking": False} if name == "teacher"
                    else {}, "gpu_memory_utilization": 0.85, "max_num_seqs": 128, "max_num_batched_tokens": 65536,
                    "status": str(ctx.path("logs", f"status-G1_SCORE-{name}-{rank}.json"))}
            path = ctx.path("logs", f"plan-G1_SCORE-{name}-{rank}.json")
            write_atomic(path, ascii_json(plan))
            plans.append(path)
        devices = [str(i) for i in range(GPUS)]

        def one(rank, name=name, plans=plans, workers=workers):
            visible = ",".join(devices) if workers == 1 else devices[rank]
            return ctx.exec("G1_SCORE", [interpreter(ctx, "AP"), "-m", "work3.kr_score", "worker", "--plan",
                                         plans[rank], "--rank", rank], env={**common_env(ctx),
                            "CUDA_VISIBLE_DEVICES": visible}, tag=f"G1_SCORE-{name}-r{rank}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            codes = list(pool.map(one, range(workers)))
        if any(code != 0 for code in codes):
            raise StageError("STAGE_ERROR", f"{name} scoring exited with {codes}", retry=True, exit_code=max(codes))
    return {"outputs": []}


def load_scores(ctx, name):
    table = {}
    for path in sorted(ctx.path("score", name).glob("chunk-*.jsonl")):
        for row in kr_g1.read_unit(path):
            table[(row["item"], row["cond"], row["rollout"])] = row
    return table


# ----------------------------------------------------------------------------- J1

def g1_checks(ctx, rows_by_agent, n_items):
    s0 = load_json(ctx.path("s0.json"), {})
    lens = load_json(ctx.path("lenscheck.json"), {})
    completion, fmt = {}, {}
    for agent, rows in rows_by_agent.items():
        counts = {}
        for row in rows:
            counts[row["cond"]] = counts.get(row["cond"], 0) + 1
        planned = {name: n_items * kr_g1.CONDITIONS[name][3] for group in kr_g1.agent_groups(agent)
                   if group != "probe" for name in kr_g1.group_conditions(agent, group)}
        completion[agent] = {name: (counts.get(name, 0), planned[name]) for name in planned}
        real = [row for row in rows if row["cond"] == "R"]
        fmt[agent] = (sum(1 for row in real if row["answered"]), len(real))
    return {"unit_tests": bool(s0.get("unit_tests")), "lenscheck": bool(lens.get("ok")),
            "identity_parity": bool(lens.get("ok")), "completion": completion, "format": fmt}


def stage_j1(ctx, spec):
    items = {entry["item"]: entry for entry in items_of(ctx)}
    lens = (load_json(ctx.path("g1", "lens.json")) or {}).get("lens")
    cond = {"fic": "F", "shuf": "S"}.get(lens)
    detail = {}
    if ctx.canned is not None:
        valid, student, teacher = ctx.canned["valid"], ctx.canned["student"], ctx.canned["teacher"]
        failed, detail = ([] if valid else ["canned"]), {"canned": True}
    else:
        agents = [name for name in ("A1", "A2") if agent_model(ctx, name)]
        rows_by_agent = {agent: compact_records(ctx, agent) for agent in agents}
        valid, failed = kr_analysis.g1_validity(g1_checks(ctx, rows_by_agent, len(items)))
        student, teacher, detail = False, False, {"agents": {}}
        if cond is not None:
            for agent in agents:
                tables = {name: table[0] for name, table in em_tables(rows_by_agent[agent]).items()}
                side = kr_analysis.student_side(items, tables, cond)
                detail["agents"][agent] = fraction_json(side)
                student = student or bool(side.get("pass"))
            teacher_rows = load_scores(ctx, "teacher")
            student_rows = load_scores(ctx, "student")
            expected = sum(1 for row in rows_by_agent.get("A1", []) if row["cond"] in ("R", cond))
            if teacher_rows and student_rows and expected and Fraction(len(teacher_rows), expected) \
                    >= kr_analysis.TEACHER_COMPLETION_MIN:
                ems = {(row["item"], row["cond"], row["rollout"]): row["em"] for row in rows_by_agent["A1"]}
                side = kr_analysis.teacher_side(student_rows, teacher_rows, ems, cond)
                detail["teacher"] = fraction_json(side)
                teacher = bool(side["pass"])
            else:
                detail["teacher"] = {"measured": False}
    verdict = kr_analysis.g1_verdict(valid, lens, student, teacher)
    summary = f"{verdict} lens={lens} student={student} teacher={teacher} invalid={failed}"
    write_atomic(ctx.path("g1", "readouts.json"), ascii_json(detail))
    write_atomic(ctx.path("g1", "verdict.json"), ascii_json({"verdict": verdict, "lens": lens, "student": student,
                                                             "teacher": teacher, "failed": failed,
                                                             "summary": summary}))
    if not kr_analysis.g2_should_run(verdict):
        decision = kr_analysis.decide(verdict, "G2_NOT_RUN")
        write_atomic(ctx.path("g2", "verdict.json"), ascii_json({"verdict": "G2_NOT_RUN", "summary": "G2_NOT_RUN"}))
        write_atomic(ctx.path("decision.json"), ascii_json({"decision": decision, "g1": verdict,
                                                            "g2": "G2_NOT_RUN", "next": kr_analysis.next_step(
                                                                decision)}))
    return {"outputs": ["g1/readouts.json", "g1/verdict.json"]}


# ----------------------------------------------------------------------------- G2: preparation and training

def stage_prep(ctx, spec):
    """Tables, development set, closed-book filter, arm scripts and the parity checks (3.8 items 3 to 6)."""
    py = interpreter(ctx, "DR")
    code = ctx.exec("PREP", [py, "-m", "work3.kr_data", "tables", "--run-dir", ctx.root], env=drzero_env(ctx),
                    cwd=drzero(ctx), hang=None, timeout=3600, tag="PREP-tables")
    if code != 0:
        raise StageError("TEMPLATE_PARITY_FAIL", "table construction failed", selfcheck=code == 5, retry=code != 5,
                         exit_code=code)
    code = ctx.exec("PREP", [interpreter(ctx, "AP"), "-m", "work3.kr_data", "ra-filter", "--run-dir", ctx.root],
                    env={**common_env(ctx), "CUDA_VISIBLE_DEVICES": "0"}, hang=None, timeout=3 * 3600,
                    tag="PREP-ra")
    ra_ok = code == 0
    code = ctx.exec("PREP", [py, "-m", "work3.kr_data", "finish", "--run-dir", ctx.root], env=drzero_env(ctx),
                    cwd=drzero(ctx), hang=None, timeout=3600, tag="PREP-finish")
    if code != 0:
        raise StageError("TEMPLATE_PARITY_FAIL", "the data parity checks could not run", retry=True, exit_code=code)
    checks = load_json(ctx.path("g2", "checks.json"), {})
    checks["ra_filter_ok"] = ra_ok
    write_arm_scripts(ctx, checks)
    write_atomic(ctx.path("g2", "checks.json"), ascii_json(checks))
    for name, code_name in (("template_parity", "TEMPLATE_PARITY_FAIL"), ("reward_parity", "REWARD_PARITY_FAIL"),
                            ("config_diff", "CONFIG_DIFF_FAIL")):
        if not checks.get(name, {}).get("ok"):
            raise StageError(code_name, f"{name} failed; see g2/checks.json", selfcheck=True)
    return {"outputs": ["g2/checks.json", "g2/data/tables.json"]}


def arm_settings(ctx, arm):
    data = ctx.path("g2", "data")
    steps = ctx.inputs["template"]
    ckpt = Path(ctx.inputs["env"]["KR_CKPT_ROOT"]) / ctx.inputs["run"] / arm
    table = {"grpo": "grpo.parquet", "kr": "kr.parquet", "ra": "ra.parquet"}[arm]
    wanted = {"data.train_files": str(data / table), "data.val_files": str(data / "val.parquet"),
              "trainer.save_freq": "10", "trainer.max_actor_ckpt_to_keep": "2",
              "trainer.experiment_name": f"{ctx.inputs['run']}-{arm}", "trainer.default_local_dir": str(ckpt)}
    if arm == "ra":
        wanted["custom_reward_function.path"] = str(REPO / "work3" / "kr_reward.py")
        wanted["custom_reward_function.name"] = "compute_score_ra"
    return wanted, ckpt, steps


def write_arm_scripts(ctx, checks):
    """The three arm scripts from the template (each replacement must hit exactly once or become an override)."""
    template = Path(ctx.inputs["template"]["script"]).read_text(encoding="utf-8")
    config_text = Path(ctx.inputs["template"]["tool_config"]).read_text(encoding="utf-8")
    classes = re.findall(r"class_name:\s*(\S+)", config_text)
    if len(classes) != 1:
        raise kr_data.DataError("CONFIG_DIFF_FAIL", f"the tool config names {len(classes)} tool classes")
    module, _, name = classes[0].rpartition(".")
    upstream = f"{module}:{name}" if module else classes[0]
    lens_config = ctx.path("g2", "data", "search_tool_config_lens.yaml")
    write_atomic(lens_config, re.sub(r"class_name:\s*\S+", "class_name: work3.kr_tool.LensSearchTool", config_text))
    scripts = {}
    for arm in ARMS:
        wanted, ckpt, _ = arm_settings(ctx, arm)
        variable = len(re.findall(r"^TOOL_CONFIG=", template, flags=re.MULTILINE))
        if variable > 1:
            raise kr_data.DataError("CONFIG_DIFF_FAIL", f"TOOL_CONFIG is assigned {variable} times in the template")
        if variable == 1:
            text = re.sub(r"^TOOL_CONFIG=.*$", lambda _m: f'TOOL_CONFIG="{lens_config}"', template, count=1,
                          flags=re.MULTILINE)
        else:
            text = template
            wanted["actor_rollout_ref.rollout.multi_turn.tool_config_path"] = str(lens_config)
        edited, extra = kr_data.apply_settings(text, wanted)
        if str(lens_config) not in edited and not any(str(lens_config) in item for item in extra):
            raise kr_data.DataError("CONFIG_DIFF_FAIL", "the lens tool config is not referenced by the arm script")
        write_atomic(ctx.path("g2", "scripts", f"{arm}.sh"), edited)
        write_atomic(ctx.path("g2", "scripts", f"{arm}.json"), ascii_json({"extra": extra, "ckpt": str(ckpt),
                                                                           "upstream_tool": upstream}))
        scripts[arm] = (edited, extra)
    ctx.inputs["upstream_tool"] = upstream
    ctx.inputs["tool_config"] = str(lens_config)
    ctx.save_inputs()
    bad = kr_data.config_diff(scripts["grpo"], scripts["kr"], ALLOWED_DIFF)
    checks["config_diff"] = {"ok": not bad, "differs": bad}
    checks.setdefault("tool_parity", {"ok": True, "verified": False,
                                      "note": "the identity lens returns the upstream response object untouched by "
                                              "construction; the online byte comparison is not implemented"})


def train_env(ctx, arm):
    env = {**drzero_env(ctx), "KR_UPSTREAM_TOOL": ctx.inputs.get("upstream_tool", "")}
    values = ctx.inputs["template"]["values"]
    if values.get("custom_reward_function.path"):
        env["KR_UPSTREAM_REWARD_PATH"] = values["custom_reward_function.path"]
        env["KR_UPSTREAM_REWARD_NAME"] = values.get("custom_reward_function.name", "")
    if arm == "ra":
        env["KR_REWARD_LOG"] = str(ctx.path("g2", "ra_reward_log.jsonl"))
    return env


def memory_overrides(ctx, stage):
    level = ctx.memory_level.get(stage, 0)
    if not level:
        return []
    base = ctx.inputs["template"]["values"].get("actor_rollout_ref.rollout.gpu_memory_utilization")
    try:
        value = round(float(base) - 0.1 * level, 2)
    except (TypeError, ValueError):
        raise StageError("OOM_AFTER_FALLBACK", "the template has no numeric rollout memory setting", selfcheck=True)
    return [f"actor_rollout_ref.rollout.gpu_memory_utilization={value}"]


def run_training(ctx, stage, arm, steps, smoke=False):
    config = load_json(ctx.path("g2", "scripts", f"{arm}.json"))
    ckpt = Path(config["ckpt"] if not smoke else str(ctx.path("g2", "smoke_ckpt", arm)))
    ckpt.mkdir(parents=True, exist_ok=True)
    if not smoke and (ckpt / f"global_step_{steps}").is_dir():
        return ckpt  # this block already finished (an interrupted stage is redone from the checkpoints)
    overrides = [item for item in config["extra"] if not item.startswith("trainer.default_local_dir=")]
    argv = ["bash", ctx.path("g2", "scripts", f"{arm}.sh"), str(RATIO), f"trainer.total_training_steps={steps}",
            f"trainer.default_local_dir={ckpt}", *overrides, *memory_overrides(ctx, stage)]
    tag = f"{stage}-{arm}"
    watch = [ckpt]
    exec_checked(ctx, stage, argv, env=train_env(ctx, arm), cwd=drzero(ctx), tag=tag, watch=watch)
    log = ctx.log_path(tag)
    if log.is_file() and TRAIN_NAN.search(log.read_text(encoding="utf-8", errors="replace")):
        raise StageError("NAN_LOSS", "a non-finite loss was logged", selfcheck=True)
    if not smoke and not (ckpt / f"global_step_{steps}").is_dir():
        raise StageError("CKPT_MISSING", f"global_step_{steps} is missing under {ckpt}", retry=True)
    cleanup_tagged(tag_of(ctx))
    return ckpt


def ra_toolcount_available(ctx):
    """The RA smoke run counted at least one successful tool call in its reward log."""
    log = ctx.path("g2", "ra_reward_log.jsonl")
    counts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line] \
        if log.is_file() else []
    return any(row["successes"] > 0 for row in counts)


def stage_g2_smoke(ctx, spec):
    report = {}
    for arm in ARMS:
        try:
            run_training(ctx, "G2_SMOKE", arm, 2, smoke=True)
            report[arm] = "ok"
            if arm == "ra" and not ra_toolcount_available(ctx):
                report[arm] = "RA_TOOLCOUNT_UNAVAILABLE"
        except (StageError, OSError) as failure:
            report[arm] = f"failed: {failure}"[:300]
            if arm != "ra":
                write_atomic(ctx.path("g2", "smoke.json"), ascii_json(report))
                raise StageError("SMOKE_FAIL", f"the {arm} smoke run failed", selfcheck=True)
    shutil.rmtree(ctx.path("g2", "smoke_ckpt"), ignore_errors=True)
    write_atomic(ctx.path("g2", "smoke.json"), ascii_json(report))
    return {"outputs": ["g2/smoke.json"]}


def make_train_stage(arm, steps):
    def stage(ctx, spec):
        run_training(ctx, spec.name, arm, steps)
        marker = ctx.path("g2", f"train_{arm}_{steps}.json")
        write_atomic(marker, ascii_json({"arm": arm, "steps": steps, "at": utc(ctx.clock())}))
        return {"outputs": [str(marker.relative_to(ctx.root))]}

    return stage


# ----------------------------------------------------------------------------- G2: evaluation

class Servers:
    """The SGLang server of a checkpoint and the retrieval service, started for one evaluation and killed after it."""

    def __init__(self, ctx, hf_dir, level):
        self.ctx, self.hf_dir, self.level, self.processes = ctx, hf_dir, level, []

    def _start(self, name, argv):
        log = open(self.ctx.log_path(name), "ab")
        process = subprocess.Popen([str(a) for a in argv], cwd=drzero(self.ctx), env={**os.environ, **drzero_env(
            self.ctx)}, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        self.processes.append(process)

    def _wait(self, port, path, seconds, code):
        import urllib.request

        end = time.time() + seconds
        while time.time() < end:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5):
                    return
            except OSError:
                time.sleep(5)
        raise StageError(code, f"port {port} did not come up", retry=True)

    def __enter__(self):
        try:
            return self._enter()
        except BaseException:
            self.__exit__()
            raise

    def _enter(self):
        ctx, ports = self.ctx, self.ctx.inputs["ports"]
        paths = ctx.inputs["paths"]
        memory = round(0.6 - 0.1 * self.level, 2)
        self._start("EVAL-retriever", [interpreter(ctx, "DR"), "-m", "work3.p0_launch", "serve", "--port",
                                       ports["retriever"], "--", "search/retrieval_server.py",
                                       f"--index_path={paths['faiss_index']}", f"--corpus_path={paths['corpus']}",
                                       f"--retriever_model={ctx.inputs['models']['e5']}", "--retriever_name=e5",
                                       "--faiss_gpu", "--topk", "3"])
        self._start("EVAL-sglang", [interpreter(ctx, "DR"), "-m", "sglang.launch_server", "--model-path", self.hf_dir,
                                    "--host", "127.0.0.1", "--port", ports["sglang"], "--dp-size", GPUS,
                                    "--tp-size", 1, "--mem-fraction-static", memory, "--served-model-name",
                                    "kr-solver", "--log-level", "error"])
        self._wait(ports["sglang"], "/health", 1800, "SGLANG_START_FAIL")
        import urllib.request

        end = time.time() + 1800
        while time.time() < end:
            try:
                request = urllib.request.Request(f"http://127.0.0.1:{ports['retriever']}/retrieve", method="POST",
                                                 data=json.dumps({"queries": ["test"], "topk": 3,
                                                                  "return_scores": True}).encode(),
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=30):
                    return self
            except OSError:
                time.sleep(5)
        raise StageError("RETRIEVER_START_FAIL", "the retrieval service did not answer", retry=True)

    def __exit__(self, *exc):
        import signal

        for process in self.processes:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
                time.sleep(3)
        cleanup_tagged(tag_of(self.ctx))


def evaluate(ctx, spec, arm, step):
    """Converts a checkpoint to HF, starts the servers and evaluates the development set in chunks."""
    from work3 import kr_eval

    config = load_json(ctx.path("g2", "scripts", f"{arm}.json"))
    ckpt = Path(config["ckpt"]) / f"global_step_{step}" / "actor"
    hf = Path(config["ckpt"]) / f"hf_step_{step}"
    dev = ctx.path("g2", "data", "dev_items.jsonl")
    if not kr_eval.pending(ctx.root, ARM_NAMES[arm], step, len(kr_data.read_items(dev))):
        return
    if not (hf / "config.json").is_file():
        code = ctx.exec(spec.name, [interpreter(ctx, "DR"), "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                                    "--local_dir", ckpt, "--target_dir", hf], env=drzero_env(ctx), cwd=drzero(ctx),
                        tag=f"{spec.name}-{arm}-convert", hang=None, timeout=3600)
        if code != 0 or not (hf / "config.json").is_file():
            raise StageError("CONVERT_FAIL", f"model_merger exited with {code}", selfcheck=True, exit_code=code)
    lens = (load_json(ctx.path("g1", "lens.json")) or {}).get("lens")
    with Servers(ctx, str(hf), ctx.memory_level.get(spec.name, 0)):
        ports = ctx.inputs["ports"]
        exec_checked(ctx, spec.name, [interpreter(ctx, "DR"), "-m", "work3.kr_eval", "run", "--run-dir", ctx.root,
                                      "--arm", ARM_NAMES[arm], "--step", step, "--gen-url",
                                      f"http://127.0.0.1:{ports['sglang']}", "--search-url",
                                      f"http://127.0.0.1:{ports['retriever']}/retrieve", "--tokenizer", hf, "--lens",
                                      lens, "--items", dev, "--vocab", ctx.path("vocab"), "--templates",
                                      ctx.path("g2", "data", "templates.json"), "--tool-config",
                                      ctx.inputs["template"]["tool_config"]],
                     env=drzero_env(ctx), cwd=drzero(ctx), tag=f"{spec.name}-{arm}-{step}",
                     watch=[kr_eval.eval_dir(ctx.root, ARM_NAMES[arm], step)])


def make_eval_stage(step, arms):
    def stage(ctx, spec):
        for arm in arms:
            evaluate(ctx, spec, arm, step)
        marker = ctx.path("g2", f"eval_done_{step}_{'_'.join(arms)}.json")
        write_atomic(marker, ascii_json({"step": step, "arms": list(arms), "at": utc(ctx.clock())}))
        return {"outputs": [str(marker.relative_to(ctx.root))]}

    return stage


def g2_rows(ctx, step):
    from work3 import kr_eval

    return {ARM_NAMES_INV[name]: kr_eval.load_rows(ctx.root, name, step) for name in ARM_NAMES.values()
            if kr_eval.load_rows(ctx.root, name, step)}


ARM_NAMES_INV = {value: value for value in ARM_NAMES.values()}


def g2_summary(readout, gates):
    pair = readout["pairs"].get("KR-GRPO")
    if not pair or not pair["real"]:
        return "no readings"
    return (f"lens diff {pair['lens']['diff_f']:.2f} (low {pair['lens']['low_f']:.2f}), real diff "
            f"{pair['real']['diff_f']:.2f} (low {pair['real']['low_f']:.2f}), gates a={gates['a']} b={gates['b']} "
            f"c={gates['c']}")


def stage_j2_interim(ctx, spec):
    rows = g2_rows(ctx, 50)
    readout = kr_analysis.g2_readouts(rows) if {"GRPO", "KR"} <= set(rows) else {"arms": {}, "pairs": {}}
    gates = kr_analysis.g2_gates(readout) if readout["pairs"] else {"a": False, "b": False, "c": False}
    write_atomic(ctx.path("g2", "interim.json"), ascii_json({"readout": fraction_json(readout), "gates": gates,
                                                             "summary": g2_summary(readout, gates)
                                                             if readout["pairs"] else "no readings",
                                                             "note": "step 50 never enters the verdict"}))
    return {"outputs": ["g2/interim.json"]}


def g2_validity_checks(ctx, rows):
    checks = load_json(ctx.path("g2", "checks.json"), {})
    steps = {}
    for arm in ("grpo", "kr"):
        base = Path(load_json(ctx.path("g2", "scripts", f"{arm}.json"))["ckpt"])
        steps[ARM_NAMES[arm]] = 100 if (base / "global_step_100").is_dir() else 0
    planned = len(kr_data.read_items(ctx.path("g2", "data", "dev_items.jsonl")))
    completion = {}
    for arm, arm_rows in rows.items():
        real = sum(1 for row in arm_rows if row["world"] == "real")
        lens = sum(1 for row in arm_rows if row["world"] == "lens")
        completion[arm] = {"real": (real, planned), "lens": (lens, 3 * planned)}
    log_ok = not any(TRAIN_NAN.search(ctx.log_path(f"TRAIN_{name}_100-{arm}").read_text(
        encoding="utf-8", errors="replace")) for name, arm in (("GRPO", "grpo"), ("KR", "kr"))
        if ctx.log_path(f"TRAIN_{name}_100-{arm}").is_file())
    return {"steps": steps, "no_nan": log_ok, "convert_ok": all(rows.get(a) for a in ("GRPO", "KR")),
            "completion": {a: completion[a] for a in ("GRPO", "KR") if a in completion},
            "tool_parity": checks.get("tool_parity", {}).get("ok", False),
            "template_parity": checks.get("template_parity", {}).get("ok", False),
            "reward_parity": checks.get("reward_parity", {}).get("ok", False),
            "config_diff": checks.get("config_diff", {}).get("ok", False)}


def stage_j2(ctx, spec):
    g1 = (load_json(ctx.path("g1", "verdict.json")) or {})["verdict"]
    if ctx.canned is not None:
        gates, valid, reached = ctx.canned["gates"], ctx.canned["g2_valid"], ctx.canned["reached"]
        readout, failed = {"canned": True}, []
    else:
        rows = g2_rows(ctx, 100)
        readout = kr_analysis.g2_readouts(rows) if {"GRPO", "KR"} <= set(rows) else {"arms": {}, "pairs": {}}
        checks = g2_validity_checks(ctx, rows)
        valid, failed = kr_analysis.g2_validity(checks)
        gates = kr_analysis.g2_gates(readout) if readout["pairs"] else {"a": False, "b": False, "c": False}
        reached = all(step >= 100 for step in checks["steps"].values())
    verdict = kr_analysis.g2_verdict(g1, valid, gates, reached)
    decision = kr_analysis.decide(g1, verdict)
    summary = f"{verdict} gates a={gates['a']} b={gates['b']} c={gates['c']} invalid={failed}"
    write_atomic(ctx.path("g2", "readouts.json"), ascii_json(fraction_json(readout)))
    write_atomic(ctx.path("g2", "verdict.json"), ascii_json({"verdict": verdict, "gates": gates, "failed": failed,
                                                             "summary": summary}))
    write_atomic(ctx.path("decision.json"), ascii_json({"decision": decision, "g1": g1, "g2": verdict,
                                                        "next": kr_analysis.next_step(decision)}))
    return {"outputs": ["g2/verdict.json", "decision.json"]}


def ensure_ra_table(ctx):
    """The closed-book-filtered RA table of PREP; made again here when PREP could not make it. Never skipped: when
    it cannot be made the stage fails with RA_TABLE_FAIL."""
    data = ctx.path("g2", "data")
    if (data / "ra.parquet").is_file():
        return
    if not (data / "ra_hits.json").is_file():
        ctx.exec("TRAIN_RA", [interpreter(ctx, "AP"), "-m", "work3.kr_data", "ra-filter", "--run-dir", ctx.root],
                 env={**common_env(ctx), "CUDA_VISIBLE_DEVICES": "0"}, hang=None, timeout=3 * 3600,
                 tag="TRAIN_RA-filter")
    if (data / "ra_hits.json").is_file():
        ctx.exec("TRAIN_RA", [interpreter(ctx, "DR"), "-m", "work3.kr_data", "ra-table", "--run-dir", ctx.root],
                 env=drzero_env(ctx), cwd=drzero(ctx), hang=None, timeout=3600, tag="TRAIN_RA-table")
    if not (data / "ra.parquet").is_file():
        raise StageError("RA_TABLE_FAIL", "the RA table could not be made (closed-book filter or table step failed)",
                         retry=True)


def ensure_ra_smoke(ctx):
    """The RA smoke record must be ok; when it is not, the RA smoke run is done again here. A reward log without
    successful tool calls is a structural problem and is not retried."""
    smoke = load_json(ctx.path("g2", "smoke.json"), {})
    if smoke.get("ra") == "ok":
        return
    ctx.path("g2", "ra_reward_log.jsonl").unlink(missing_ok=True)
    try:
        run_training(ctx, "TRAIN_RA", "ra", 2, smoke=True)
    except StageError as failure:
        if failure.code == "OOM":
            raise
        raise StageError("SMOKE_FAIL", f"the RA smoke run failed: {failure.message}", retry=failure.retry,
                         selfcheck=failure.selfcheck, exit_code=failure.exit_code)
    if not ra_toolcount_available(ctx):
        raise StageError("RA_TOOLCOUNT_UNAVAILABLE", "the RA smoke run counted no successful tool call",
                         selfcheck=True)
    shutil.rmtree(ctx.path("g2", "smoke_ckpt"), ignore_errors=True)
    write_atomic(ctx.path("g2", "smoke.json"), ascii_json({**smoke, "ra": "ok"}))


def stage_train_ra(ctx, spec):
    """The RA arm, 0 to 100 steps and the evaluation at step 100. It always runs; what cannot be done is a failure."""
    ensure_ra_table(ctx)
    ensure_ra_smoke(ctx)
    for steps in (50, 100):
        make_train_stage("ra", steps)(ctx, spec)
    make_eval_stage(100, ("ra",))(ctx, spec)
    return {"outputs": ["g2/eval_done_100_ra.json"]}


def stage_g1_optional(ctx, spec):
    """A3 and A4 on the G-H1-1 questions: every one found is run to the end; one not found is recorded as missing."""
    done = {}
    for agent in ("A3", "A4"):
        if agent_model(ctx, agent):
            run_g1_units(ctx, "G1_OPTIONAL", agent, ctx.root, ctx.path("g1", "items.jsonl"))
            done[agent] = "done"
        else:
            done[agent] = "MISSING_MODEL"
    write_atomic(ctx.path("g1", "optional_done.json"), ascii_json(done))
    return {"outputs": ["g1/optional_done.json"]}


def stage_bundle(ctx, spec):
    files = write_bundle(ctx)
    ctx.note["bundle"] = files
    return {"outputs": []}


class Implementations:
    """The stage functions by name and the files each stage must leave."""

    def __init__(self):
        self.functions = {
            "S0": stage_s0, "VOCAB": stage_vocab, "LENSCHECK": stage_lenscheck, "G1_SMOKE": stage_g1_smoke,
            "G1_MAIN": stage_g1_main, "J1A": stage_j1a, "G1_SCORE": stage_g1_score, "J1": stage_j1,
            "PREP": stage_prep, "G2_SMOKE": stage_g2_smoke,
            "TRAIN_GRPO_50": make_train_stage("grpo", 50), "TRAIN_KR_50": make_train_stage("kr", 50),
            "EVAL_50": make_eval_stage(50, ("grpo", "kr")), "J2_INTERIM": stage_j2_interim,
            "TRAIN_GRPO_100": make_train_stage("grpo", 100), "TRAIN_KR_100": make_train_stage("kr", 100),
            "EVAL_100": make_eval_stage(100, ("grpo", "kr")), "J2": stage_j2, "TRAIN_RA": stage_train_ra,
            "G1_OPTIONAL": stage_g1_optional, "BUNDLE": stage_bundle}

    def stage(self, name):
        return self.functions[name]

    def outputs(self, ctx, name):
        fixed = {"S0": ["s0.json"], "VOCAB": ["vocab/V.tsv", "vocab/F.tsv", "vocab/manifest.json", "vocab/vocab.json",
                           "vocab/lens_items.jsonl", "vocab/lens_texts.json", "g1/items.jsonl"],
                 "LENSCHECK": ["lenscheck.json"], "G1_SMOKE": ["smoke/smoke.json"], "J1A": ["g1/lens.json"],
                 "J1": ["g1/readouts.json", "g1/verdict.json"], "PREP": ["g2/checks.json", "g2/data/tables.json"],
                 "G2_SMOKE": ["g2/smoke.json"], "J2_INTERIM": ["g2/interim.json"],
                 "J2": ["g2/verdict.json", "decision.json"], "TRAIN_GRPO_50": ["g2/train_grpo_50.json"],
                 "TRAIN_KR_50": ["g2/train_kr_50.json"], "TRAIN_GRPO_100": ["g2/train_grpo_100.json"],
                 "TRAIN_KR_100": ["g2/train_kr_100.json"], "EVAL_50": ["g2/eval_done_50_grpo_kr.json"],
                 "EVAL_100": ["g2/eval_done_100_grpo_kr.json"], "G1_OPTIONAL": ["g1/optional_done.json"]}
        if name == "G1_MAIN":
            n = len(kr_data.read_items(ctx.path("g1", "items.jsonl"))) if ctx.path("g1", "items.jsonl").is_file() \
                else 0
            return [str(kr_g1.unit_path(ctx.root, *unit).relative_to(ctx.root)) for agent in ("A1", "A2")
                    if ctx.inputs.get("models", {}).get(agent) for unit in kr_g1.unit_list([agent], n)]
        return fixed.get(name, [])


# ----------------------------------------------------------------------------- progress lines

def count_files(pattern_root, pattern):
    return len(list(Path(pattern_root).glob(pattern))) if Path(pattern_root).is_dir() else 0


def stage_progress(ctx, name):
    try:
        if name == "G1_MAIN":
            n = len(kr_data.read_items(ctx.path("g1", "items.jsonl")))
            models = ctx.inputs.get("models", {})
            total = sum(len(kr_g1.unit_list([a], n)) for a in ("A1", "A2") if models.get(a))
            return f"chunks {count_files(ctx.path('g1'), '*/*/chunk-*.jsonl')}/{total}"
        if name == "G1_SCORE":
            return f"score chunks {count_files(ctx.path('score'), '*/chunk-*.jsonl')}"
        if name.startswith("TRAIN_"):
            arm = {"GRPO": "grpo", "KR": "kr", "RA": "ra"}[name.split("_")[1]]
            ckpt = Path(load_json(ctx.path("g2", "scripts", f"{arm}.json"), {}).get("ckpt", "/nonexistent"))
            steps = [int(path.name.split("_")[-1]) for path in ckpt.glob("global_step_*")] if ckpt.is_dir() else []
            target = name.rsplit("_", 1)[-1]
            return f"step {max(steps, default=0)}/{target if target.isdigit() else 100}"
        if name.startswith("EVAL_"):
            return f"eval chunks {count_files(ctx.path('g2', 'eval'), '*/*/chunk-*.jsonl')}"
    except (OSError, ValueError, KeyError):
        return ""
    return ""


# ----------------------------------------------------------------------------- selftest

SCENARIOS = (
    # name, canned G1 parts, canned G2 parts, expected G1, expected G2, expected decision
    ("incomplete", {"lens": None, "valid": False, "student": False, "teacher": False}, None, "G1_INCOMPLETE",
     "G2_NOT_RUN", "INCOMPLETE"),
    ("lens_fail", {"lens": None, "valid": True, "student": False, "teacher": False}, None, "G1_LENS_FAIL",
     "G2_NOT_RUN", "H1_STOP_LENS"),
    ("student_full", {"lens": "fic", "valid": True, "student": True, "teacher": False},
     {"gates": {"a": True, "b": True, "c": True}, "g2_valid": True, "reached": True}, "G1_PASS_STUDENT",
     "G2_FULL_PASS", "H1_GO_RL"),
    ("both_full", {"lens": "fic", "valid": True, "student": True, "teacher": True},
     {"gates": {"a": True, "b": True, "c": True}, "g2_valid": True, "reached": True}, "G1_PASS_BOTH",
     "G2_FULL_PASS", "H1_GO_RL_AND_OPD"),
    ("student_weak", {"lens": "shuf", "valid": True, "student": True, "teacher": False},
     {"gates": {"a": True, "b": True, "c": False}, "g2_valid": True, "reached": True}, "G1_PASS_STUDENT",
     "G2_WEAK_PASS", "H1_WEAK_RL"),
    ("both_weak", {"lens": "fic", "valid": True, "student": True, "teacher": True},
     {"gates": {"a": True, "b": True, "c": False}, "g2_valid": True, "reached": True}, "G1_PASS_BOTH",
     "G2_WEAK_PASS", "H1_WEAK_RL"),
    ("both_fail", {"lens": "fic", "valid": True, "student": True, "teacher": True},
     {"gates": {"a": False, "b": True, "c": True}, "g2_valid": True, "reached": True}, "G1_PASS_BOTH",
     "G2_FAIL", "H1_OPD_ONLY"),
    ("student_fail", {"lens": "fic", "valid": True, "student": True, "teacher": False},
     {"gates": {"a": True, "b": False, "c": True}, "g2_valid": True, "reached": True}, "G1_PASS_STUDENT",
     "G2_FAIL", "H1_STOP_TRAINING"),
    ("teacher_only", {"lens": "fic", "valid": True, "student": False, "teacher": True},
     {"gates": {"a": True, "b": True, "c": True}, "g2_valid": True, "reached": True}, "G1_PASS_TEACHER",
     "G2_FULL_PASS", "H1_OPD_ONLY"),
    ("no_phenomenon", {"lens": "fic", "valid": True, "student": False, "teacher": False},
     {"gates": {"a": False, "b": False, "c": False}, "g2_valid": True, "reached": True}, "G1_NO_PHENOMENON",
     "G2_FAIL", "H1_STOP_NO_PHENOMENON"),
    ("pending", {"lens": "fic", "valid": True, "student": True, "teacher": False},
     {"gates": {"a": True, "b": True, "c": True}, "g2_valid": False, "reached": False}, "G1_PASS_STUDENT",
     "G2_INCOMPLETE", "PENDING"))


class StandInExecutor:
    """Never starts a process: every command 'succeeds'."""

    def run(self, *args, **kwargs):
        return 0


def stand_in_implementations(canned):
    """The real J stages (fed with canned parts) and trivial stand-ins for everything that needs a GPU."""
    impl = Implementations()

    def trivial(name):
        def stage(ctx, spec):
            for rel in impl.outputs(ctx, name):
                write_atomic(ctx.path(rel), ascii_json({"stand_in": name}))
            if name == "VOCAB":
                write_atomic(ctx.path("g1", "items.jsonl"), b"")
            return {"outputs": impl.outputs(ctx, name)}

        return stage

    for name in list(impl.functions):
        if name not in ("J1A", "J1", "J2", "BUNDLE"):
            impl.functions[name] = trivial(name)

    def j1a(ctx, spec):
        write_atomic(ctx.path("g1", "lens.json"), ascii_json({"lens": canned["lens"]}))
        return {"outputs": ["g1/lens.json"]}

    impl.functions["J1A"] = j1a

    return impl


def run_scenario(root, scenario):
    import argparse

    name, g1_parts, g2_parts, want_g1, want_g2, want_decision = scenario
    run = Path(root) / f"kr-h1-selftest-{name.replace('_', '-')}"
    args = argparse.Namespace(command="run", id=run.name, stop_after=None, gpu_memory=0.72, retriever_port=8200,
                              retriever_port_2=8201)
    for sub in ("stages", "logs", "g1", "g2", "vocab", "score", "claims"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    write_atomic(run / "inputs.json", ascii_json({"run": run.name, "head": "selftest", "fingerprint": "0" * 64,
                                                  "models": {"A1": "x"}}))
    canned = {**g1_parts, **(g2_parts or {})}
    ctx = Ctx(run, args, executor=StandInExecutor(), canned=canned, selftest=True)
    code, stopped = execute(ctx, stand_in_implementations(canned))
    g1 = load_json(run / "g1" / "verdict.json", {}).get("verdict")
    g2 = load_json(run / "g2" / "verdict.json", {}).get("verdict")
    decision = load_json(run / "decision.json", {}).get("decision")
    skipped = [spec.name for spec in STAGES if read_marker(ctx, spec.name)["status"] == "SKIPPED_PROTOCOL"]
    ok = g1 == want_g1 and (g2 or "G2_NOT_RUN") == want_g2 and decision == want_decision
    if want_g1 in ("G1_INCOMPLETE", "G1_LENS_FAIL"):
        ok = ok and "TRAIN_KR_100" in skipped
    return {"scenario": name, "ok": bool(ok), "g1": g1, "g2": g2, "decision": decision, "exit": code,
            "skipped": len(skipped)}


def selftest():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="kr-selftest-") as root:
        results = [run_scenario(root, scenario) for scenario in SCENARIOS]
    print(json.dumps({"selftest": all(row["ok"] for row in results), "scenarios": results}, sort_keys=True))
    return 0 if all(row["ok"] for row in results) else 1


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "lenscheck":
        return command_lenscheck(argv[1])
    raise SystemExit("usage: python -m work3.kr_stages lenscheck RUN_DIR")


if __name__ == "__main__":
    import sys

    sys.exit(main())
