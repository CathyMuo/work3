"""G1 training entry of jia_test_v1 (section 3.4), run with the Search-R1 interpreter (--searchr1-python):

    python -m work3.jia_train probe --repo R --script S [--server-python P] --out FILE
        CPU only: the trainer inventory of section 3.4, item 1 (versions, how the trainer process is started, the
        advantage functions and their sources, the composed Hydra config keys, the checkpoint format, the GRPO script's
        overrides, the retrieval server). Facts only; jia_diag decides whether G1 can run.
    python -m work3.jia_train prepare --train PARQUET --out DIR --rows N --val-rows M --seed S
        The fixed data order of section 2.3: shuffle the row indices with random.Random(S), write the first N rows to
        DIR/train.parquet and the next M rows to DIR/val.parquet (the trainer never shuffles again).
    python -m work3.jia_train train --settings FILE
        Run verl's main_ppo with the composed overrides, after making sure jia_verl.install runs in the process that
        runs the trainer (item 3): a new Ray task or actor that installs the wrapper and then runs the original body.
        No Search-R1 file is changed.

Python 3.9 compatible; imports verl, ray and the data libraries inside functions.
"""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import random
import re
import shlex
import sys
from pathlib import Path

ENTRY_MODULE = "verl.trainer.main_ppo"
PACKAGES = ("torch", "transformers", "vllm", "ray", "verl", "hydra-core", "omegaconf", "pyarrow", "pandas", "flash_attn",
            "faiss", "faiss-gpu", "faiss-cpu", "uvicorn", "fastapi", "tensordict")
SERVER_FLAGS = ("--index_path", "--corpus_path", "--topk", "--retriever_name", "--retriever_model", "--faiss_gpu")
STEP_LOG = re.compile(r"timing_s/step[\"']?\s*[:=]\s*([0-9.]+)")


# ----------------------------------------------------------------------------- the trainer process (item 3)

def entry_kind(entry):
    """How main_ppo runs the trainer: "remote_function" (a Ray task main_task), "plain_function", "actor_class" (a Ray
    actor TaskRunner) or "plain_class" (a TaskRunner made remote inside run_ppo); None when neither exists."""
    if hasattr(entry, "main_task"):
        task = entry.main_task
        return "remote_function" if hasattr(task, "remote") and hasattr(task, "_function") else "plain_function"
    if hasattr(entry, "TaskRunner"):
        runner = entry.TaskRunner
        return "actor_class" if hasattr(runner, "remote") else "plain_class"
    return None


def plain_function(task):
    return getattr(task, "_function", task)


def plain_class(runner):
    """The user class behind a Ray actor class (or the class itself)."""
    metadata = getattr(runner, "__ray_metadata__", None)
    modified = getattr(metadata, "modified_class", None) if metadata is not None else None
    if modified is not None:
        return getattr(modified, "__ray_actor_class__", modified)
    original = getattr(runner, "__ray_actor_class__", None)
    if original is not None:
        return original
    if isinstance(runner, type):
        return runner
    raise TypeError(f"cannot find the class behind {runner!r}")


TOKENIZER_LOADER = None  # None: transformers.AutoTokenizer (the tests put a stand-in here)


def _install():
    from work3 import jia_verl

    return jia_verl.install_from_env(load_tokenizer=TOKENIZER_LOADER)


def jia_task(*args, **kwargs):
    """Body of the replacement Ray task: install the wrapper here, then run the original main_task body with the
    same arguments (main_task(config) in Search-R1, main_task(config, compute_score) in later verl)."""
    _install()
    return plain_function(importlib.import_module(ENTRY_MODULE).main_task)(*args, **kwargs)


class JiaRunner:
    """Replacement of TaskRunner: install the wrapper in this actor process, then run the original run()."""

    def run(self, *args, **kwargs):
        _install()
        return plain_class(importlib.import_module(ENTRY_MODULE).TaskRunner)().run(*args, **kwargs)


def _remote_options(task):
    options = getattr(task, "_default_options", None) or {}
    return {key: value for key, value in options.items() if key in ("num_cpus", "num_gpus", "resources", "memory")}


def patch_entry(entry, ray_module):
    """Point main_ppo at the replacements (in the driver); returns the entry kind."""
    kind = entry_kind(entry)
    if kind == "remote_function":
        options = _remote_options(entry.main_task)
        entry.main_task = ray_module.remote(**options)(jia_task) if options else ray_module.remote(jia_task)
    elif kind == "plain_function":
        _install()
    elif kind == "actor_class":
        entry.TaskRunner = ray_module.remote(num_cpus=1)(JiaRunner)
    elif kind == "plain_class":
        entry.TaskRunner = JiaRunner
    else:
        raise RuntimeError("main_ppo has neither main_task nor TaskRunner")
    return kind


def train(settings_path):
    import ray

    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    os.environ.update({"JIA_OBJECTIVE": settings["objective"], "JIA_TOKENIZER": settings["tokenizer"],
                       "JIA_LOG": settings["log"], "JIA_EPSILON": repr(float(settings["epsilon"])),
                       "JIA_UNBIASED": "1" if settings["unbiased"] else "0",
                       "JIA_START_STEP": str(int(settings["start_step"]))})
    entry = importlib.import_module(ENTRY_MODULE)
    kind = patch_entry(entry, ray)
    print(f"[jia_train] objective={settings['objective']} entry={kind} overrides={len(settings['overrides'])}",
          flush=True)
    sys.argv = [entry.__file__] + list(settings["overrides"])
    entry.main()
    return 0


# ----------------------------------------------------------------------------- the data order (section 2.3)

def prepare(source, out, rows, val_rows, seed):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(source)
    total = table.num_rows
    if total < rows + val_rows:
        raise SystemExit(f"{source} has {total} rows, {rows + val_rows} are needed")
    order = list(range(total))
    random.Random(seed).shuffle(order)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.take(pa.array(order[:rows])), out / "train.parquet")
    pq.write_table(table.take(pa.array(order[rows:rows + val_rows])), out / "val.parquet")
    result = {"source_rows": total, "rows": rows, "val_rows": val_rows, "seed": seed,
              "order_sha256": hashlib.sha256(",".join(map(str, order[:rows + val_rows])).encode("ascii")).hexdigest(),
              "train_sha256": _sha256(out / "train.parquet"), "val_sha256": _sha256(out / "val.parquet"),
              "source_sha256": _sha256(source), "columns": table.column_names}
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- the inventory (item 1)

def parse_script(text):
    """The `python -m verl.trainer.main_ppo` command of a bash script: its key=value overrides (in order, values as
    written, quotes removed) and the static VAR=value assignments of the script; plus the retriever launch flags."""
    joined = re.sub(r"\\\r?\n", " ", text)
    assignments, overrides, command = {}, [], None
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", stripped)
        if match and "main_ppo" not in stripped:
            try:
                words = shlex.split(match.group(2), comments=True)
            except ValueError:
                words = [match.group(2)]
            assignments[match.group(1)] = words[0] if words else ""
            continue
        if "verl.trainer.main_ppo" in stripped and command is None:
            command = stripped
    if command is not None:
        try:
            words = shlex.split(command.split("|")[0], comments=True)
        except ValueError:
            words = command.split()
        for word in words[words.index("verl.trainer.main_ppo") + 1:] if "verl.trainer.main_ppo" in words else []:
            if "=" in word and not word.startswith("-"):
                key, value = word.split("=", 1)
                overrides.append([key, value])
    return {"found": command is not None, "overrides": overrides, "assignments": assignments}


def resolve(value, assignments, depth=4):
    """Expand $VAR and ${VAR} from the script's static assignments; None when something stays unresolved."""
    for _ in range(depth):
        if "$" not in value:
            return value
        value = re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?",
                       lambda match: assignments.get(match.group(1), "$UNRESOLVED_" + match.group(1)), value)
    return None if "$" in value else value


def _source(function):
    try:
        return inspect.getsource(function)
    except (OSError, TypeError):
        return None


def _flatten(node, prefix=""):
    keys = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            keys.add(path)
            keys |= _flatten(value, path)
    return keys


def config_keys(entry):
    """Every dotted key of the composed ppo_trainer config (Hydra compose; plain OmegaConf load as a fallback)."""
    directory = Path(entry.__file__).resolve().parent / "config"
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        with initialize_config_dir(config_dir=str(directory), version_base=None):
            config = compose(config_name="ppo_trainer")
        return sorted(_flatten(OmegaConf.to_container(config, resolve=False))), "compose", None
    except Exception as error:  # older Hydra or a config that does not compose outside main
        try:
            from omegaconf import OmegaConf

            config = OmegaConf.load(directory / "ppo_trainer.yaml")
            return sorted(_flatten(OmegaConf.to_container(config, resolve=False))), "load", \
                f"{type(error).__name__}: {error}"[:300]
        except Exception as second:
            return [], "none", f"{type(second).__name__}: {second}"[:300]


def _versions():
    from importlib import metadata

    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _std_rule(source):
    if not source:
        return None
    if re.search(r"unbiased\s*=\s*False|correction\s*=\s*0", source):
        return "biased"
    return "unbiased" if "torch.std(" in source else None


def _epsilon(function):
    try:
        parameter = inspect.signature(function).parameters.get("epsilon")
    except (TypeError, ValueError):
        return None
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return float(parameter.default)


def _step_times(repo, limit=20):
    """Seconds per step found in the newest training logs under the repository (timing_s/step), if any."""
    logs = sorted((path for pattern in ("*.log", "*/*.log", "logs/*/*.log") for path in Path(repo).glob(pattern)
                   if path.is_file()), key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
    values, files = [], []
    for path in logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[-4_000_000:]
        except OSError:
            continue
        found = [float(value) for value in STEP_LOG.findall(text)]
        if found:
            files.append(str(path))
            values += found[-200:]
    values.sort()
    return {"files": files, "steps": len(values), "median_seconds": values[len(values) // 2] if values else None}


def probe(repo, script, server_python=None):
    repo, facts = Path(repo), {"python": sys.version.split()[0], "executable": sys.executable}
    facts["versions"] = _versions()
    entry = importlib.import_module(ENTRY_MODULE)
    trainer = importlib.import_module("verl.trainer.ppo.ray_trainer")
    algos = importlib.import_module("verl.trainer.ppo.core_algos")
    facts["verl_file"] = str(Path(entry.__file__).resolve())
    facts["entry_kind"] = entry_kind(entry)
    compute_source = _source(getattr(trainer, "compute_advantage", None))
    grpo = getattr(algos, "compute_grpo_outcome_advantage", None)
    grpo_source = _source(grpo)
    fit_source = _source(getattr(getattr(trainer, "RayPPOTrainer", None), "fit", None)) or ""
    save_source = None
    try:
        workers = importlib.import_module("verl.workers.fsdp_workers")
        save_source = _source(workers.ActorRolloutRefWorker.save_checkpoint)
    except (ImportError, AttributeError):
        pass
    facts["advantage"] = {
        "compute_advantage": compute_source is not None,
        "compute_advantage_sha256": hashlib.sha256(compute_source.encode()).hexdigest() if compute_source else None,
        "grpo_branch_uses_uid": bool(compute_source) and "grpo" in compute_source and "uid" in compute_source,
        "grpo_function": grpo is not None,
        "grpo_signature": str(inspect.signature(grpo)) if grpo is not None else None,
        "grpo_sha256": hashlib.sha256(grpo_source.encode()).hexdigest() if grpo_source else None,
        "epsilon": _epsilon(grpo) if grpo is not None else None, "std": _std_rule(grpo_source),
        "single_sample_rule": bool(grpo_source) and "torch.tensor(1.0)" in grpo_source,
        "grpo_source": grpo_source[:6000] if grpo_source else None,
        "compute_advantage_source": compute_source[:6000] if compute_source else None}
    facts["trainer"] = {
        "fit_found": bool(fit_source), "step_rule": "inclusive" if "is_last_step" in fit_source else
        ("exclusive" if "self.global_steps >= self.total_training_steps" in fit_source else None),
        "val_before_train_in_fit": "val_before_train" in fit_source,
        "final_validation": "after training" in fit_source or "is_last_step" in fit_source,
        "save_checkpoint_found": save_source is not None,
        "checkpoint_format": ("hf" if save_source and "save_pretrained" in save_source else
                              "sharded" if save_source else None)}
    keys, how, note = config_keys(entry)
    facts["config"] = {"how": how, "note": note, "keys": keys}
    merger = {"module": None, "script": None, "script_flags": []}
    try:
        importlib.import_module("verl.model_merger")
        merger["module"] = "verl.model_merger"
    except ImportError:
        pass
    for candidate in (repo / "scripts" / "model_merger.py", repo / "scripts" / "legacy_model_merger.py"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace")
            merger["script"] = str(candidate)
            merger["script_flags"] = sorted(set(re.findall(r"--[a-z_]+", text)))
            break
    facts["merger"] = merger
    script_path = Path(script)
    facts["script"] = {"path": str(script_path), "exists": script_path.is_file()}
    if script_path.is_file():
        text = script_path.read_text(encoding="utf-8", errors="replace")
        facts["script"].update(parse_script(text), sha256=hashlib.sha256(text.encode()).hexdigest(), text=text[:12000])
    servers = sorted(str(path) for pattern in ("search_r1/search/retrieval_server.py", "search/retrieval_server.py",
                                               "*/search/retrieval_server.py") for path in repo.glob(pattern))
    server = {"candidates": servers, "path": servers[0] if servers else None, "flags": {}, "launch": None}
    if servers:
        text = Path(servers[0]).read_text(encoding="utf-8", errors="replace")
        server["flags"] = {flag: flag in text for flag in SERVER_FLAGS}
        server["hardcoded_port"] = re.findall(r"port\s*=\s*(\d+)", text)
    launches = sorted(repo.glob("retrieval_launch.sh")) + sorted(repo.glob("*/retrieval_launch.sh"))
    if launches:
        text = launches[0].read_text(encoding="utf-8", errors="replace")
        server["launch"] = {"path": str(launches[0]), "faiss_gpu": "--faiss_gpu" in text,
                            "retriever_name": (re.findall(r"retriever_name[= ]+['\"]?([A-Za-z0-9_-]+)", text) or [None])[0],
                            "topk": (re.findall(r"--topk[= ]+(\d+)", text) or [None])[0], "text": text[:4000]}
    facts["server"] = server
    facts["server_python"] = server_python or sys.executable
    facts["step_times"] = _step_times(repo)
    return facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("probe")
    one.add_argument("--repo", required=True)
    one.add_argument("--script", required=True)
    one.add_argument("--server-python", default=None)
    one.add_argument("--out", required=True)
    one = sub.add_parser("prepare")
    one.add_argument("--train", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--rows", type=int, required=True)
    one.add_argument("--val-rows", type=int, required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--result", required=True)
    one = sub.add_parser("train")
    one.add_argument("--settings", required=True)
    args = parser.parse_args(argv)
    if args.command == "probe":
        facts = probe(args.repo, args.script, args.server_python)
        Path(args.out).write_text(json.dumps(facts, ensure_ascii=True, indent=1) + "\n", encoding="ascii")
        return 0
    if args.command == "prepare":
        result = prepare(args.train, args.out, args.rows, args.val_rows, args.seed)
        Path(args.result).write_text(json.dumps(result, ensure_ascii=True, indent=1) + "\n", encoding="ascii")
        return 0
    return train(args.settings)


if __name__ == "__main__":
    sys.exit(main())
