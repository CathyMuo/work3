"""Launcher of the DGR runs on the Search-R1 trainer (verl 0.1), run with the Search-R1 interpreter from the
Search-R1 directory (protocol research/protocols/dgr_p1_v1_2.md, sections 1.1, 1.2, 2, 3.1, 4.6):

    python -m work3.dgr_train overrides --settings FILE      print the composed Hydra overrides
    python -m work3.dgr_train run --settings FILE            run verl.trainer.main_ppo with them, after making sure
                                                             dgr_verl.install runs in the process that runs the
                                                             trainer (a replacement Ray task that installs the
                                                             hooks and then runs the original main_task body)
    python -m work3.dgr_train probe --out FILE [--reference J]
                                                             CPU only: check every interface of the trainer this
                                                             launcher relies on and that every reference file has
                                                             its reviewed content; no GPU, no Ray, no data

Modes of the settings file: "eval" (val_only of a checkpoint), "train" (continued GRPO for `steps` steps, the
checkpoint of the last step saved, the final validation recorded), "dryrun" (learning rate 0, `steps` steps, the last
step saved, no validation). No Search-R1 file is changed. Python 3.9 compatible; imports verl and ray inside
functions.
"""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

ENTRY_MODULE = "verl.trainer.main_ppo"
FAST_MODULE = "work3.dgr_fast"
MODES = ("eval", "train", "dryrun")
REFERENCE = Path(__file__).resolve().parent / "sr1_reference.json"
# The four files in which the factory repository differs from the upstream reference, at the content that was reviewed
# (numeric guards, a start-step variable, a dead-policy stop; no change to any finite computation).
REVIEWED_BLOBS = {"verl/trainer/main_ppo.py": "380b07d843a82d2f13d284ace1eb85e83c7e4242",
                  "verl/trainer/ppo/ray_trainer.py": "6061fde3201c74e5c8d0c3df24581abadf6729e3",
                  "verl/utils/torch_functional.py": "e69b58f782244b3f9034a24141c76639ce946a31",
                  "verl/workers/actor/dp_actor.py": "1b46e73e60e09351afc5f32cc1f9274c38f9b051"}

# 1.2 and 3.1 (frozen); max_prompt_length and the other lengths are those of the official scripts.
FROZEN = {"train_batch_size": 128, "n_agent": 5, "ppo_mini_batch_size": 64, "max_prompt_length": 4096,
          "max_response_length": 500, "max_start_length": 2048, "max_obs_length": 500, "max_turns": 4, "topk": 3,
          "kl_loss_type": "low_var_kl", "clip_ratio": 0.2, "entropy_coeff": 0.001, "grad_clip": 1.0, "ppo_epochs": 1,
          "temperature": 1, "warmup_steps": 10}
ENGINEERING_DEFAULTS = {"gpu_memory_utilization": 0.55, "ppo_micro_batch_size": 64, "log_prob_micro_batch_size": 128,
                        "ref_log_prob_micro_batch_size": 128, "param_offload": True, "grad_offload": True,
                        "optimizer_offload": True, "ref_param_offload": True, "max_num_batched_tokens": 8192,
                        "max_num_seqs": 1024}


def number(value):
    """A Hydra-safe number: floats always carry a point or an exponent."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = f"{float(value):.10g}"
    return text if any(mark in text for mark in ".en") else text + ".0"


def boolean(value):
    return "true" if value else "false"


def compose(settings):
    """The key=value overrides of one run, in a fixed order."""
    mode = settings["mode"]
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    engineering = dict(ENGINEERING_DEFAULTS, **(settings.get("engineering") or {}))
    steps = int(settings.get("steps") or 0)
    if mode in ("train", "dryrun") and steps < 1:
        raise ValueError("train and dryrun need steps >= 1")
    # verl 0.1 stops when global_steps >= total_training_steps after incrementing, so it runs total - 1 steps.
    total = steps + 1 if mode in ("train", "dryrun") else 1
    learning_rate = 0.0 if mode == "dryrun" else float(settings.get("lr", 0.0))
    warmup = FROZEN["warmup_steps"] if mode == "train" else 0
    # verl takes int(ratio * total) warmup steps; the half step keeps the product off an integer boundary.
    ratio = (warmup + 0.5) / total if warmup else 0.0
    save_freq = steps if mode in ("train", "dryrun") else -1
    run_dir = settings["run_dir"]
    pairs = [
        ("data.train_files", settings["train_files"]),
        ("data.val_files", settings["val_files"]),
        ("data.train_data_num", "null"),
        ("data.val_data_num", "null"),
        ("data.train_batch_size", number(FROZEN["train_batch_size"])),
        ("data.val_batch_size", number(int(settings["val_batch_size"]))),
        ("data.max_prompt_length", number(FROZEN["max_prompt_length"])),
        ("data.max_response_length", number(FROZEN["max_response_length"])),
        ("data.max_start_length", number(FROZEN["max_start_length"])),
        ("data.max_obs_length", number(FROZEN["max_obs_length"])),
        ("data.shuffle_train_dataloader", "True"),
        ("algorithm.adv_estimator", "grpo"),
        ("actor_rollout_ref.model.path", settings["model"]),
        ("actor_rollout_ref.model.enable_gradient_checkpointing", "true"),
        ("actor_rollout_ref.model.use_remove_padding", "True"),
        ("actor_rollout_ref.actor.optim.lr", number(learning_rate)),
        ("actor_rollout_ref.actor.optim.lr_warmup_steps_ratio", number(ratio)),
        ("actor_rollout_ref.actor.use_kl_loss", "true"),
        ("actor_rollout_ref.actor.kl_loss_coef", number(float(settings.get("kl_coef", 0.001)))),
        ("actor_rollout_ref.actor.kl_loss_type", FROZEN["kl_loss_type"]),
        ("actor_rollout_ref.actor.ppo_mini_batch_size", number(FROZEN["ppo_mini_batch_size"])),
        ("actor_rollout_ref.actor.ppo_micro_batch_size", number(int(engineering["ppo_micro_batch_size"]))),
        ("actor_rollout_ref.actor.clip_ratio", number(FROZEN["clip_ratio"])),
        ("actor_rollout_ref.actor.entropy_coeff", number(FROZEN["entropy_coeff"])),
        ("actor_rollout_ref.actor.grad_clip", number(FROZEN["grad_clip"])),
        ("actor_rollout_ref.actor.ppo_epochs", number(FROZEN["ppo_epochs"])),
        ("actor_rollout_ref.actor.state_masking", "true"),
        ("actor_rollout_ref.actor.fsdp_config.param_offload", boolean(engineering["param_offload"])),
        ("actor_rollout_ref.actor.fsdp_config.grad_offload", boolean(engineering["grad_offload"])),
        ("actor_rollout_ref.actor.fsdp_config.optimizer_offload", boolean(engineering["optimizer_offload"])),
        ("actor_rollout_ref.rollout.log_prob_micro_batch_size", number(int(engineering["log_prob_micro_batch_size"]))),
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", "1"),
        ("actor_rollout_ref.rollout.name", "vllm"),
        ("actor_rollout_ref.rollout.gpu_memory_utilization", number(float(engineering["gpu_memory_utilization"]))),
        ("actor_rollout_ref.rollout.max_num_batched_tokens", number(int(engineering["max_num_batched_tokens"]))),
        ("actor_rollout_ref.rollout.max_num_seqs", number(int(engineering["max_num_seqs"]))),
        ("actor_rollout_ref.rollout.n_agent", number(FROZEN["n_agent"])),
        ("actor_rollout_ref.rollout.temperature", number(FROZEN["temperature"])),
        ("actor_rollout_ref.ref.log_prob_micro_batch_size",
         number(int(engineering["ref_log_prob_micro_batch_size"]))),
        ("actor_rollout_ref.ref.fsdp_config.param_offload", boolean(engineering["ref_param_offload"])),
        ("algorithm.no_think_rl", "false"),
        ("trainer.logger", "['console']"),
        ("+trainer.val_only", boolean(mode == "eval")),
        ("+trainer.val_before_train", boolean(mode == "eval")),
        ("trainer.default_hdfs_dir", "null"),
        ("trainer.n_gpus_per_node", number(int(settings.get("n_gpus", 4)))),
        ("trainer.nnodes", "1"),
        ("trainer.save_freq", number(save_freq)),
        ("trainer.test_freq", "-1"),
        ("trainer.project_name", "work3-dgr"),
        ("trainer.experiment_name", settings["run"]),
        ("trainer.total_epochs", "15"),
        ("trainer.total_training_steps", number(total)),
        ("trainer.default_local_dir", os.path.join(run_dir, "ckpt")),
        ("max_turns", number(FROZEN["max_turns"])),
        ("do_search", "true"),
        ("retriever.url", settings["retriever_url"]),
        ("retriever.topk", number(FROZEN["topk"])),
        ("hydra.run.dir", os.path.join(run_dir, "hydra")),
    ]
    if settings.get("fast") or settings.get("greedy"):
        # every GPU worker imports it: repeated work is left out, a greedy evaluation decodes greedily (work3.dgr_fast)
        pairs.append(("actor_rollout_ref.model.external_lib", FAST_MODULE))
    for key, value in pairs:
        if any(mark in str(value) for mark in (" ", "\n", "\t")):
            raise ValueError(f"override {key} holds whitespace: {value!r}")
    return [f"{key}={value}" for key, value in pairs]


def checkpoint_dir(settings):
    """Where verl saves the actor of the last step (train and dryrun)."""
    return os.path.join(settings["run_dir"], "ckpt", "actor", f"global_step_{int(settings['steps'])}")


# ----------------------------------------------------------------------------- the trainer process

def entry_kind(entry):
    """How main_ppo runs the trainer: "remote_function" (a Ray task main_task, as in Search-R1), "plain_function",
    "actor_class" or "plain_class"; None when neither exists."""
    if hasattr(entry, "main_task"):
        task = entry.main_task
        return "remote_function" if hasattr(task, "remote") and hasattr(task, "_function") else "plain_function"
    if hasattr(entry, "TaskRunner"):
        return "actor_class" if hasattr(entry.TaskRunner, "remote") else "plain_class"
    return None


def plain_function(task):
    return getattr(task, "_function", task)


def remote_options(task):
    options = getattr(task, "_default_options", None) or {}
    return {key: value for key, value in options.items() if key in ("num_cpus", "num_gpus", "resources", "memory")}


INSTALLER = None  # None: dgr_verl.install_from_env (the tests put a stand-in here)


def _install():
    if INSTALLER is not None:
        return INSTALLER()
    from work3 import dgr_verl

    dgr_verl.record_process()
    return dgr_verl.install_from_env()


def dgr_task(*args, **kwargs):
    """Body of the replacement Ray task: install the hooks in this process, then run the original main_task body."""
    _install()
    return plain_function(importlib.import_module(ENTRY_MODULE).main_task)(*args, **kwargs)


def patch_entry(entry, ray_module):
    kind = entry_kind(entry)
    if kind != "remote_function":
        raise RuntimeError(f"main_ppo runs the trainer as {kind!r}; this launcher supports the Ray task of verl 0.1")
    options = remote_options(entry.main_task)
    entry.main_task = ray_module.remote(**options)(dgr_task) if options else ray_module.remote(dgr_task)
    return kind


def run(settings_path):
    import ray

    settings_path = os.path.abspath(settings_path)
    with open(settings_path, encoding="utf-8") as stream:
        settings = json.load(stream)
    overrides = compose(settings)
    os.environ["DGR_SETTINGS"] = settings_path
    os.environ.pop("INIT_GLOBAL_STEP", None)  # the factory trainer starts counting steps from it
    entry = importlib.import_module(ENTRY_MODULE)
    kind = patch_entry(entry, ray)
    env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "DGR_SETTINGS": settings_path,
                "INIT_GLOBAL_STEP": "0"}
    for name in ("PYTHONPATH", "VLLM_ATTENTION_BACKEND", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                 "TRANSFORMERS_OFFLINE", "WANDB_MODE", "DGR_SR1_ROOT"):
        if os.environ.get(name):
            env_vars[name] = os.environ[name]
    if not ray.is_initialized():
        # several of these runs may share the machine: each one starts its own Ray instance and never joins another
        local = {"address": "local"} if settings.get("fast") else {}
        ray.init(runtime_env={"env_vars": env_vars}, **local)
    print(f"[dgr_train] run={settings['run']} mode={settings['mode']} entry={kind} overrides={len(overrides)}",
          flush=True)
    sys.argv = [entry.__file__] + overrides
    # Hydra resolves config_path='config' from the task function's __module__. Here the
    # module was imported, so __module__ is "verl.trainer.main_ppo": hydra takes the
    # calling_module branch and builds pkg://verl.trainer.config, but verl/trainer/config
    # has no __init__.py ("Primary config module 'verl.trainer.config' not found").
    # Under `python -m` __module__ is "__main__" and hydra takes the calling_file branch
    # (absolute directory), which is why the keep-alive training works. HYDRA_MAIN_MODULE
    # is hydra's own override of __module__ (see hydra/_internal/utils.py,
    # _get_module_name_override); setting it to "__main__" makes hydra use the file path,
    # the same as running with python -m.
    os.environ["HYDRA_MAIN_MODULE"] = "__main__"
    try:
        entry.main()
    finally:
        ray.shutdown()
    return 0


# ----------------------------------------------------------------------------- the interface probe (CPU)

def blob_sha1(data):
    """The git blob id of a file's bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _flat(text):
    return "".join(str(text).split())


def _source(target):
    try:
        return inspect.getsource(target)
    except (OSError, TypeError):
        return ""


def _contains(source, needle):
    return _flat(needle) in _flat(source)


REQUIRED_KEYS = ("data.val_batch_size", "data.train_batch_size", "data.max_start_length", "data.max_obs_length",
                 "data.shuffle_train_dataloader", "actor_rollout_ref.actor.state_masking",
                 "actor_rollout_ref.actor.clip_ratio", "actor_rollout_ref.actor.entropy_coeff",
                 "actor_rollout_ref.actor.grad_clip", "actor_rollout_ref.actor.ppo_epochs",
                 "actor_rollout_ref.actor.use_kl_loss", "actor_rollout_ref.actor.kl_loss_coef",
                 "actor_rollout_ref.actor.kl_loss_type", "actor_rollout_ref.actor.ppo_micro_batch_size",
                 "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
                 "actor_rollout_ref.actor.fsdp_config.optimizer_offload", "actor_rollout_ref.rollout.n_agent",
                 "actor_rollout_ref.rollout.max_num_batched_tokens", "actor_rollout_ref.rollout.max_num_seqs",
                 "actor_rollout_ref.rollout.log_prob_micro_batch_size",
                 "actor_rollout_ref.ref.log_prob_micro_batch_size", "algorithm.no_think_rl", "trainer.save_freq",
                 "trainer.test_freq", "trainer.total_training_steps", "trainer.default_local_dir", "max_turns",
                 "do_search", "retriever.url", "retriever.topk")


def _keys(node, prefix=""):
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.add(path)
            found |= _keys(value, path)
    return found


def validation_decoding(loop_source):
    """What the validation decodes with. _validate asks for greedy decoding in the batch's meta_info; the agent loop
    of Search-R1 builds the batch of every turn from its tensors alone, so the request never reaches the GPU workers
    and they sample with the rollout's temperature and top_p. A reported fact, not a check."""
    if not loop_source:
        return "unknown"
    drops = _contains(loop_source, "rollings_active = DataProto.from_dict({ k: v[active_mask] for k, v in "
                                   "rollings.batch.items() })") and "do_sample" not in loop_source
    return "sampled: the agent loop drops do_sample=False" if drops else "as requested by _validate"


def probe(reference_path=REFERENCE):
    """Facts and checks of the trainer the current interpreter imports (from the working directory first)."""
    facts = {"python": sys.version.split()[0], "executable": sys.executable, "cwd": os.getcwd()}
    verl = importlib.import_module("verl")
    root = Path(verl.__file__).resolve().parent.parent
    facts["verl_file"] = str(Path(verl.__file__).resolve())
    facts["sr1_root"] = str(root)
    entry = importlib.import_module(ENTRY_MODULE)
    trainer_module = importlib.import_module("verl.trainer.ppo.ray_trainer")
    algos = importlib.import_module("verl.trainer.ppo.core_algos")
    dataset = importlib.import_module("verl.utils.dataset.rl_dataset")
    qa_em = importlib.import_module("verl.utils.reward_score.qa_em")
    workers = importlib.import_module("verl.workers.fsdp_workers")
    trainer = trainer_module.RayPPOTrainer
    fit, create = _source(trainer.fit), _source(trainer._create_dataloader)
    validate, init = _source(trainer._validate), _source(trainer.__init__)
    checks = OrderedDict()
    checks["entry_is_ray_task"] = entry_kind(entry) == "remote_function"
    try:
        parameters = list(inspect.signature(trainer_module.compute_advantage).parameters)
    except (TypeError, ValueError):
        parameters = []
    checks["compute_advantage_signature"] = parameters[:2] == ["data", "adv_estimator"]
    checks["fit_calls_compute_advantage"] = _contains(fit, "batch = compute_advantage(batch,")
    checks["fit_step_rule"] = _contains(fit, "self.global_steps += 1") and _contains(
        fit, "if self.global_steps >= self.total_training_steps:")
    checks["fit_final_validation"] = _contains(fit, "val_metrics = self._validate()") and "Final validation" in fit
    checks["fit_val_only"] = _contains(fit, "self.config.trainer.get('val_only', False)") and "val_before_train" in fit
    checks["fit_uid_from_index"] = _contains(fit, "batch.non_tensor_batch['uid'] = batch.non_tensor_batch['index'].copy()")
    checks["fit_save_rule"] = _contains(fit, "self.global_steps % self.config.trainer.save_freq == 0") and _contains(
        fit, "self._save_checkpoint()")
    checks["fit_test_freq_guard"] = _contains(fit, "self.config.trainer.test_freq > 0")
    checks["fit_state_masking"] = _contains(fit, "self._create_loss_mask(batch, metrics)")
    checks["create_dataloader_shapes"] = _contains(create, "shuffle=self.config.data.shuffle_train_dataloader") and \
        _contains(create, "self.val_dataset = RLHFDataset(") and _contains(create, "self.val_dataloader = DataLoader(")
    checks["validate_greedy"] = _contains(validate, "'do_sample': False")
    facts["validation_decoding"] = validation_decoding(_source(getattr(trainer_module, "LLMGenerationManager", None)))
    checks["validate_metric_keys"] = "val/test_score/" in validate and _contains(
        validate, "reward_tensor = self.val_reward_fn(test_batch)")
    checks["trainer_keeps_tokenizer"] = _contains(init, "self.tokenizer = tokenizer")
    checks["trainer_has_val_reward_fn"] = _contains(init, "self.val_reward_fn = val_reward_fn")
    checks["dataset_index_from_extra_info"] = _contains(_source(dataset.RLHFDataset.__getitem__),
                                                        'row_dict["index"] = index')
    checks["collate_fn"] = hasattr(dataset, "collate_fn")
    checks["grpo_group_std"] = "torch.std(" in _source(algos.compute_grpo_outcome_advantage)
    checks["qa_em_needs_two_answers"] = _contains(_source(qa_em.extract_solution), "if len(matches) <= 1:")
    checks["reward_manager_em"] = hasattr(entry, "RewardManager") and "compute_score_em" in _source(
        getattr(entry, "_select_rm_score_fn", None))
    checks["save_checkpoint_hf"] = "save_pretrained" in _source(workers.ActorRolloutRefWorker.save_checkpoint)
    checks["constant_warmup_schedule"] = "get_constant_schedule_with_warmup" in _source(
        workers.ActorRolloutRefWorker._build_model_optimizer)
    try:
        from omegaconf import OmegaConf

        config = OmegaConf.to_container(OmegaConf.load(root / "verl" / "trainer" / "config" / "ppo_trainer.yaml"),
                                        resolve=False)
        keys = _keys(config)
    except Exception as error:  # an unreadable config is a failed check, reported
        keys = set()
        facts["config_error"] = f"{type(error).__name__}: {error}"[:300]
    missing = [key for key in REQUIRED_KEYS if key not in keys]
    checks["config_keys"] = not missing
    facts["config_missing"] = missing
    facts["checks"] = checks
    blobs = compare_blobs(root, reference_path)
    facts["blobs"] = dict(blobs, same=len(blobs["same"]))
    facts["verdict"] = "PASS" if all(checks.values()) and blobs["reviewed"] else "FAIL"
    return facts


def compare_blobs(root, reference_path=REFERENCE, reviewed_blobs=None):
    """Git blob ids of every reference file under `root`: "same", "differ" and "missing" relative to the upstream
    commit; "unreviewed" lists the files whose content is not the reviewed one (REVIEWED_BLOBS for the files the
    factory changed, the upstream content for all others)."""
    expected = REVIEWED_BLOBS if reviewed_blobs is None else reviewed_blobs
    with open(reference_path, encoding="utf-8") as stream:
        reference = json.load(stream)
    out = {"commit": reference["commit"], "files": len(reference["files"]), "same": [], "differ": [], "missing": [],
           "unreviewed": []}
    for relative, entry in sorted(reference["files"].items()):
        path = Path(root) / relative
        if not path.is_file():
            out["missing"].append(relative)
            continue
        found = blob_sha1(path.read_bytes())
        (out["same"] if found == entry["blob"] else out["differ"]).append(relative)
        if found != expected.get(relative, entry["blob"]):
            out["unreviewed"].append(relative)
    out["reviewed"] = not out["unreviewed"] and not out["missing"]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("overrides")
    one.add_argument("--settings", required=True)
    one = sub.add_parser("run")
    one.add_argument("--settings", required=True)
    one = sub.add_parser("probe")
    one.add_argument("--out", required=True)
    one.add_argument("--reference", default=str(REFERENCE))
    args = parser.parse_args(argv)
    if args.command == "overrides":
        with open(args.settings, encoding="utf-8") as stream:
            print("\n".join(compose(json.load(stream))))
        return 0
    if args.command == "probe":
        facts = probe(args.reference)
        Path(args.out).write_text(json.dumps(facts, ensure_ascii=True, indent=1) + "\n", encoding="ascii")
        print(json.dumps({"verdict": facts["verdict"], "failed": [key for key, ok in facts["checks"].items() if not ok],
                          "verl_file": facts["verl_file"], "differ": facts["blobs"]["differ"],
                          "unreviewed": facts["blobs"]["unreviewed"], "missing": facts["blobs"]["missing"]},
                         ensure_ascii=True))
        return 0 if facts["verdict"] == "PASS" else 1
    return run(args.settings)


if __name__ == "__main__":
    sys.exit(main())
