"""In-process hooks of the DGR launcher for the Search-R1 trainer (verl 0.1), installed in the process that runs
RayPPOTrainer (protocol research/protocols/dgr_p1_v1_1.md, sections 1.4, 1.8, 2, 4.6):

- seeds: Python, NumPy and Torch are seeded before the data loaders are built and again right before fit(), so the
  training data order is a function of the seed (1.8);
- the advantage hook wraps ray_trainer.compute_advantage: it calls the original (GRPO), then the method's
  modification (none in this version: the null hook returns verl's result unchanged) and writes one ASCII JSON line
  per step: group states (all-wrong, all-right, mixed), mean training EM, the questions of the step (the first 20
  steps carry the sorted group ids and a digest of the prompts, for the pairing check), the mean absolute difference
  of old and reference log-probabilities on the response tokens that enter the loss;
- the validation recorder wraps the trainer's validation reward function and writes one record per question (row
  position, data source, index, score, extracted answer, number of searches) and, per validation call, a summary
  whose per-source means must equal verl's own val/test_score metrics;
- the validation data loader is rebuilt with drop_last=False, so that every test row is evaluated (verl 0.1 drops
  the last partial batch); a dry run can skip validation altogether;
- the process records which verl it imported and refuses one outside the chosen Search-R1 directory, and fit()
  refuses a start step other than 0 (the factory trainer reads INIT_GLOBAL_STEP);
- runs with a "fast" entry (work3.dgr_fast, an engineering parameter) report when their workers are ready, time the
  agent loop (timing.json) and take turns at the retrieval server.

Standard library only at import time; Python 3.9 compatible. Tensors are read through .tolist() unless they are
torch tensors, where the reductions run in torch (the stand-ins of the unit tests take the list path).
"""

import contextlib
import fcntl
import hashlib
import importlib
import json
import os
import random
import re
import sys
import time
from collections import OrderedDict

TRAINER_MODULE = "verl.trainer.ppo.ray_trainer"
GENERATION_MODULE = "search_r1.llm_agent.generation"
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SEARCH_TAG = "<search>"
PAIRING_STEPS = 20
EM_RIGHT = 0.5
METRIC_TOLERANCE = 1e-9
METHODS = ("none",)
ANSWER_CHARS = 200


def seed_everything(seed):
    """Seed Python, NumPy and Torch (CPU and every CUDA device) of this process; returns what was seeded."""
    seeded = ["random"]
    random.seed(seed)
    try:
        import numpy

        numpy.random.seed(seed)
        seeded.append("numpy")
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        seeded.append("torch")
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            seeded.append("cuda")
    except ImportError:
        pass
    return seeded


def append_jsonl(path, value):
    with open(path, "a", encoding="ascii") as stream:
        stream.write(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_lines(path, values):
    """Many records at once (one write)."""
    with open(path, "a", encoding="ascii") as stream:
        stream.write("".join(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n" for value in values))


def write_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="ascii") as stream:
        json.dump(value, stream, ensure_ascii=True, sort_keys=True, indent=1)
        stream.write("\n")
    os.replace(temporary, path)


def is_under(path, root):
    """True when the real path of `path` lies in the directory `root`."""
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def record_process(verl_module=None):
    """Write which verl, interpreter and directory the trainer process uses to the run's events; a verl outside
    DGR_SR1_ROOT ends the run before any step."""
    with open(os.environ["DGR_SETTINGS"], encoding="utf-8") as stream:
        run_dir = json.load(stream)["run_dir"]
    module = verl_module if verl_module is not None else importlib.import_module("verl")
    verl_file = os.path.realpath(module.__file__)
    append_jsonl(os.path.join(run_dir, "events.jsonl"),
                 {"event": "process", "verl_file": verl_file, "python": sys.executable, "cwd": os.getcwd(),
                  "pid": os.getpid(), "time": time.time()})
    root = os.environ.get("DGR_SR1_ROOT")
    if root and not is_under(verl_file, root):
        raise RuntimeError(f"the trainer process imports verl from {verl_file}, not from {root}")
    return verl_file


# ----------------------------------------------------------------------------- tensor access

def _is_torch(value):
    return type(value).__module__.split(".")[0] == "torch"


def _names(batch):
    try:
        return set(batch.keys())
    except AttributeError:
        return set(batch)


def _width(value):
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[-1])
    rows = value.tolist()
    return len(rows[0]) if rows else 0


def row_sums(value):
    if _is_torch(value):
        return [float(item) for item in value.float().sum(dim=-1).tolist()]
    return [float(sum(row)) for row in value.tolist()]


def tail_columns(value, width):
    """The last `width` columns (a tensor for torch, else a list of lists)."""
    if _is_torch(value):
        return value[:, value.shape[-1] - width:]
    return [row[len(row) - width:] for row in value.tolist()]


def _as_rows(value):
    return value if isinstance(value, list) else value.tolist()


def loss_mask(batch, width):
    """Response tokens that enter the loss: info_mask (retrieved text excluded) when present, else attention_mask."""
    source = batch["info_mask"] if "info_mask" in _names(batch) else batch["attention_mask"]
    return tail_columns(source, width)


def masked_absdiff_mean(first, second, mask):
    """Mean |first - second| over the positions where mask is non-zero (None when the mask is empty)."""
    if _is_torch(first):
        weight = mask.float()
        total = float(weight.sum().item())
        if not total:
            return None
        return float(((first.float() - second.float()).abs() * weight).sum().item() / total)
    total, count = 0.0, 0
    for row_a, row_b, row_m in zip(first.tolist(), second.tolist(), _as_rows(mask)):
        for a, b, keep in zip(row_a, row_b, row_m):
            if keep:
                total += abs(a - b)
                count += 1
    return total / count if count else None


def runs(flags):
    """Run lengths [[flag, count], ...] of a 0/1 list."""
    out = []
    for flag in flags:
        flag = 1 if flag else 0
        if out and out[-1][0] == flag:
            out[-1][1] += 1
        else:
            out.append([flag, 1])
    return out


def describe_responses(batch, scores, keys, name):
    """One line per sample with the token ids of the response and the runs of its information mask (1 generated, 0
    retrieved text); only runs that ask for it record them (the census route of section 4.2)."""
    width = _width(batch["responses"])
    responses, masks = _as_rows(batch["responses"]), _as_rows(loss_mask(batch, width))
    return [{name: key, "score": score, "ids": ids[:length], "runs": runs(mask[:length])}
            for key, score, ids, mask, length in zip(keys, scores, responses, masks, response_lengths(batch, width))]


def response_lengths(batch, width):
    tail = tail_columns(batch["attention_mask"], width)
    if _is_torch(tail):
        return [int(item) for item in tail.sum(dim=-1).tolist()]
    return [int(sum(row)) for row in tail]


def prompt_rows(batch, width):
    """The prompt token ids of every sample under its attention mask."""
    names = _names(batch)
    attention = batch["attention_mask"].tolist()
    if "prompts" in names:
        prompts = batch["prompts"].tolist()
    else:
        prompts = [row[:len(row) - width] for row in batch["input_ids"].tolist()]
    return [[token for token, keep in zip(row, mask_row[:len(row)]) if keep] for row, mask_row in zip(prompts, attention)]


def questions_digest(rows):
    """Order-free digest of the distinct prompts of a step, and their number."""
    digests = sorted({hashlib.sha256(",".join(map(str, row)).encode("ascii")).hexdigest() for row in rows})
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(), len(digests)


# ----------------------------------------------------------------------------- the advantage hook

def group_stats(uids, scores, n_agent):
    """Group states of one step (a group is the samples sharing a uid; right means score >= 0.5)."""
    groups = OrderedDict()
    for position, uid in enumerate(uids):
        groups.setdefault(uid, []).append(position)
    dead = right = live = odd = 0
    for members in groups.values():
        flags = [scores[position] >= EM_RIGHT for position in members]
        if not any(flags):
            dead += 1
        elif all(flags):
            right += 1
        else:
            live += 1
        odd += len(members) != n_agent
    count = len(groups)
    return {"groups": count, "dead_groups": dead, "all_right_groups": right, "live_groups": live,
            "odd_size_groups": odd, "dead_fraction": dead / count if count else None}


def describe_step(data, step, n_agent, with_prompts):
    batch = data.batch
    names = _names(batch)
    width = _width(batch["responses"])
    scores = row_sums(batch["token_level_scores"] if "token_level_scores" in names else batch["token_level_rewards"])
    uids = [str(uid) for uid in data.non_tensor_batch["uid"]]
    line = {"step": step, "samples": len(scores), "score_mean": sum(scores) / len(scores) if scores else None}
    line.update(group_stats(uids, scores, n_agent))
    lengths = response_lengths(batch, width)
    line["response_tokens_mean"] = sum(lengths) / len(lengths) if lengths else None
    if "old_log_probs" in names and "ref_log_prob" in names:
        line["logprob_absdiff_mean"] = masked_absdiff_mean(batch["old_log_probs"], batch["ref_log_prob"],
                                                           loss_mask(batch, width))
    else:
        line["logprob_absdiff_mean"] = None
    if with_prompts:
        line["questions_sha256"], line["questions"] = questions_digest(prompt_rows(batch, width))
        line["uids_sorted"] = sorted(set(uids))
    return line


class AdvantageHook:
    """Replacement of ray_trainer.compute_advantage; `original` is the function it replaced."""

    def __init__(self, original, log_path, method="none", n_agent=5, pairing_steps=PAIRING_STEPS, clock=time.time,
                 responses_path=None):
        if method not in METHODS:
            raise ValueError(f"method {method!r} is not one of {METHODS}")
        self.original, self.log_path, self.method = original, log_path, method
        self.n_agent, self.pairing_steps, self.clock = int(n_agent), int(pairing_steps), clock
        self.responses_path = responses_path
        self.step, self.last = 0, None

    def __call__(self, data, *args, **kwargs):
        started = self.clock()
        out = self.original(data, *args, **kwargs)
        self.step += 1
        line = describe_step(out, self.step, self.n_agent, self.step <= self.pairing_steps)
        line["method"] = self.method
        if self.responses_path:
            uids = [str(uid) for uid in out.non_tensor_batch["uid"]]
            append_lines(self.responses_path, describe_responses(
                out.batch, row_sums(out.batch["token_level_scores"]), uids, "uid"))
        line["cycle_seconds"] = round(started - self.last, 3) if self.last is not None else None
        self.last = started
        line["hook_seconds"] = round(self.clock() - started, 3)
        if self.log_path:
            append_jsonl(self.log_path, line)
        return out


# ----------------------------------------------------------------------------- the validation recorder

def decode_responses(batch, width, tokenizer):
    """The response text of every sample, cut at its valid length (as the reward manager does)."""
    lengths = response_lengths(batch, width)
    responses = batch["responses"]
    if _is_torch(responses):
        ids = [responses[position, :length].tolist() for position, length in enumerate(lengths)]
    else:
        ids = [row[:length] for row, length in zip(responses.tolist(), lengths)]
    return tokenizer.batch_decode(ids), lengths


def _indices(non_tensor, count):
    if "index" in non_tensor:
        return [None if value is None else int(value) for value in non_tensor["index"]]
    if "extra_info" in non_tensor:
        return [None if (extra or {}).get("index") is None else int(extra["index"]) for extra in non_tensor["extra_info"]]
    return [None] * count


def describe_validation(data, reward, tokenizer, start):
    batch = data.batch
    width = _width(batch["responses"])
    scores = row_sums(reward)
    sources = [str(source) for source in data.non_tensor_batch["data_source"]]
    indices = _indices(data.non_tensor_batch, len(scores))
    texts, lengths = decode_responses(batch, width, tokenizer)
    records = []
    for offset, (score, source, index, text, length) in enumerate(zip(scores, sources, indices, texts, lengths)):
        answers = ANSWER.findall(text)
        records.append({"pos": start + offset, "source": source, "index": index, "score": score,
                        "em": 1 if score >= EM_RIGHT else 0,
                        "answer": answers[-1].strip()[:ANSWER_CHARS] if answers else None,
                        "searches": text.count(SEARCH_TAG), "response_tokens": length})
    return records


class ValRecorder:
    """Wraps the validation reward function; begin() and end() bracket one validation call."""

    def __init__(self, original, tokenizer, directory, responses=False):
        self.original, self.tokenizer, self.directory = original, tokenizer, directory
        self.responses = responses
        self.calls, self.stream, self.position, self.totals, self.path = 0, None, 0, OrderedDict(), None

    def begin(self):
        os.makedirs(self.directory, exist_ok=True)
        self.calls += 1
        self.position, self.totals = 0, OrderedDict()
        self.path = os.path.join(self.directory, f"val_{self.calls}.jsonl")
        self.stream = open(self.path, "w", encoding="ascii")
        return self.path

    def __call__(self, data):
        reward = self.original(data)
        if self.stream is None:
            return reward
        records = describe_validation(data, reward, self.tokenizer, self.position)
        for record in records:
            self.stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
            total = self.totals.setdefault(record["source"], [0.0, 0])
            total[0] += record["score"]
            total[1] += 1
        self.stream.flush()
        if self.responses:
            keys = [record["pos"] for record in records]
            append_lines(os.path.join(self.directory, f"responses_{self.calls}.jsonl"), describe_responses(
                data.batch, [record["score"] for record in records], keys, "pos"))
        self.position += len(records)
        return reward

    def end(self, metrics):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        means = {source: total / count for source, (total, count) in self.totals.items()}
        found = {key: float(value) for key, value in (metrics or {}).items()}
        mismatch = []
        for source, mean in means.items():
            key = "val/test_score/" + source
            if key not in found:
                mismatch.append({"source": source, "recorded": mean, "metric": None})
            elif abs(found[key] - mean) > METRIC_TOLERANCE:
                mismatch.append({"source": source, "recorded": mean, "metric": found[key]})
        for key in found:
            if key.startswith("val/test_score/") and key[len("val/test_score/"):] not in means:
                mismatch.append({"source": key[len("val/test_score/"):], "recorded": None, "metric": found[key]})
        result = {"call": self.calls, "records": self.position, "path": self.path, "means": means, "metrics": found,
                  "mismatch": mismatch, "consistent": not mismatch}
        write_json(os.path.join(self.directory, f"val_{self.calls}.summary.json"), result)
        return result


# ----------------------------------------------------------------------------- installation

GATE_SECONDS = 7200.0  # a process that waits at a start gate for longer than this ends itself


def wait_for_gate(path, limit=GATE_SECONDS, poll=1.0, clock=time.time, sleep=time.sleep, exists=os.path.exists):
    """Block until the gate file exists (protocol section 2, v1.1: processes that share the GPUs take their memory
    one after another and start validating together). Returns the seconds waited; raises after `limit` seconds."""
    started = clock()
    while not exists(path):
        if clock() - started > limit:
            raise RuntimeError(f"start gate {path} did not open within {limit:.0f} s")
        sleep(poll)
    return clock() - started


@contextlib.contextmanager
def exclusive(path):
    """Hold an exclusive lock on the file for the block (None: no lock). The retrieval server answers requests in
    several threads over one GPU index, so processes that run side by side ask it one after another."""
    if not path:
        yield
        return
    with open(path, "a", encoding="ascii") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class LoopTimer:
    """Where the agent loop spends its time, measured around the methods of Search-R1's generation manager: the
    calls of the GPU workers, the retrieval requests and the wait for the shared retrieval server."""

    def __init__(self, lock_path=None, clock=time.time):
        self.lock_path, self.clock = lock_path, clock
        self.seconds = {"loop": 0.0, "generate": 0.0, "search": 0.0, "search_wait": 0.0}
        self.calls, self.queries, self.loops = {name: 0 for name in self.seconds}, 0, []

    def add(self, name, seconds):
        self.seconds[name] += seconds
        self.calls[name] += 1

    def patch(self, manager_class):
        for name, handler in (("run_llm_loop", self.loop), ("_generate_with_gpu_padding", self.generate),
                              ("_batch_search", self.search)):
            setattr(manager_class, name, self.replacement(getattr(manager_class, name), handler))
        return self

    @staticmethod
    def replacement(original, handler):
        def method(manager, *args, **kwargs):
            return handler(original, manager, *args, **kwargs)

        return method

    def loop(self, original, manager, *args, **kwargs):
        started = self.clock()
        result = original(manager, *args, **kwargs)
        self.loops.append(round(self.clock() - started, 1))
        self.add("loop", self.clock() - started)
        return result

    def generate(self, original, manager, batch):
        started = self.clock()
        result = original(manager, batch)
        self.add("generate", self.clock() - started)
        return result

    def search(self, original, manager, queries):
        started = self.clock()
        with exclusive(self.lock_path):
            entered = self.clock()
            result = original(manager, queries)
            left = self.clock()
        self.add("search_wait", entered - started)
        self.add("search", left - entered)
        self.queries += len(queries or [])
        return result

    def record(self):
        return {"seconds": {name: round(value, 1) for name, value in self.seconds.items()}, "calls": self.calls,
                "queries": self.queries, "loop_seconds": self.loops}


def full_val_loader(trainer):
    """The trainer's validation loader without dropping the last partial batch (same dataset, order and size)."""
    from torch.utils.data import DataLoader
    from verl.utils.dataset.rl_dataset import collate_fn

    return DataLoader(dataset=trainer.val_dataset, batch_size=trainer.config.data.val_batch_size, shuffle=False,
                      drop_last=False, collate_fn=collate_fn)


def install(settings, trainer_module=None, loader_factory=None, manager_class=None):
    """Patch the trainer module and class of this process; idempotent. Returns the advantage hook. Runs with a
    "fast" entry (work3.dgr_fast) also time the agent loop and take turns at the retrieval server."""
    trainer_module = trainer_module if trainer_module is not None else importlib.import_module(TRAINER_MODULE)
    current = trainer_module.compute_advantage
    if isinstance(current, AdvantageHook):
        return current
    run_dir = settings["run_dir"]
    seed = int(settings["seed"])
    events = os.path.join(run_dir, "events.jsonl")
    record_responses = bool(settings.get("record_responses"))
    hook = AdvantageHook(current, os.path.join(run_dir, "steps.jsonl"), settings.get("method", "none"),
                         int(settings["n_agent"]),
                         responses_path=os.path.join(run_dir, "responses.jsonl") if record_responses else None)
    trainer_module.compute_advantage = hook
    timer = None
    if settings.get("fast"):
        if manager_class is None:
            manager_class = importlib.import_module(GENERATION_MODULE).LLMGenerationManager
        timer = LoopTimer(settings["fast"].get("search_lock")).patch(manager_class)
    trainer_class = trainer_module.RayPPOTrainer
    original_create, original_fit = trainer_class._create_dataloader, trainer_class.fit
    make_loader = loader_factory if loader_factory is not None else full_val_loader

    def _create_dataloader(self):
        seeded = seed_everything(seed)
        append_jsonl(events, {"event": "seed", "where": "create_dataloader", "seed": seed, "seeded": seeded,
                              "time": time.time()})
        original_create(self)
        if settings.get("val_keep_last", True):
            self.val_dataloader = make_loader(self)
        append_jsonl(events, {"event": "dataloaders", "train_batches": len(self.train_dataloader),
                              "val_batches": len(self.val_dataloader), "val_rows": len(self.val_dataset),
                              "total_training_steps": getattr(self, "total_training_steps", None),
                              "time": time.time()})

    def fit(self):
        seeded = seed_everything(seed)
        start_step = os.environ.get("INIT_GLOBAL_STEP", "")
        append_jsonl(events, {"event": "seed", "where": "fit", "seed": seed, "seeded": seeded,
                              "init_global_step": start_step, "time": time.time()})
        if start_step.strip() not in ("", "0"):
            raise RuntimeError(f"INIT_GLOBAL_STEP={start_step!r}: the trainer would not start from step 0")
        if settings.get("start_gate") or timer is not None:  # the workers are built and hold their GPU memory
            append_jsonl(events, {"event": "ready", "time": time.time()})
        if settings.get("start_gate"):
            waited = wait_for_gate(settings["start_gate"], float(settings.get("start_gate_seconds", GATE_SECONDS)))
            append_jsonl(events, {"event": "gate", "waited_seconds": round(waited, 1), "time": time.time()})
        recorder = None
        if self.val_reward_fn is not None:
            recorder = ValRecorder(self.val_reward_fn, self.tokenizer, os.path.join(run_dir, "val"), record_responses)
            self.val_reward_fn = recorder
        bound = self._validate

        def _validate():
            if settings.get("skip_validation") or recorder is None:
                append_jsonl(events, {"event": "validation_skipped", "time": time.time()})
                return {}
            path = recorder.begin()
            started = time.time()
            metrics = bound()
            result = recorder.end(metrics)
            append_jsonl(events, {"event": "validation", "path": path, "records": result["records"],
                                  "consistent": result["consistent"], "seconds": round(time.time() - started, 1),
                                  "time": time.time()})
            return metrics

        self._validate = _validate
        started = time.time()
        try:
            result = original_fit(self)
        finally:
            if timer is not None:
                write_json(os.path.join(run_dir, "timing.json"), timer.record())
        write_json(os.path.join(run_dir, "fit_done.json"),
                   {"global_steps": getattr(self, "global_steps", None), "hook_steps": hook.step,
                    "validations": recorder.calls if recorder is not None else 0,
                    "seconds": round(time.time() - started, 1)})
        return result

    trainer_class._create_dataloader = _create_dataloader
    trainer_class.fit = fit
    return hook


def install_from_env(trainer_module=None):
    with open(os.environ["DGR_SETTINGS"], encoding="utf-8") as stream:
        settings = json.load(stream)
    return install(settings, trainer_module)
