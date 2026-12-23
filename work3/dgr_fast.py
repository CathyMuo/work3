"""Worker-side changes for the DGR runs on the Search-R1 trainer (verl 0.1): greedy decoding for evaluations and the
removal of repeated work, an engineering parameter (protocol research/protocols/dgr_p1_v1_2.md, sections 2 and 3.1).

Greedy evaluations (settings["greedy"], section 2). The official validation writes do_sample=False and
recompute_log_prob=False into the batch's meta_info, but the agent loop builds a new batch for every turn without the
meta_info, so the workers sample (temperature 1.0, top_p 0.95) and recompute log-probabilities nobody reads. With
"greedy" this module writes the two switches where the worker reads them, and nothing else changes. The engine is
watched on both sides: a greedy evaluation ends with an error when its engine would receive anything but temperature
0 and top_p 1, and when a token comes back that was not the most probable one (verl asks the engine for the
log-probability of every token it takes and of the most probable one, and the engine reports the rank of the token
it took; where it reports no rank the two log-probabilities are compared). Every generation of such a
process is greedy, so the engine's parameter object never changes between sampling and greedy decoding.

The agent loop calls generate_sequences of every GPU worker once per turn, up to five times per batch. Each call of
the official code moves the actor's weights to the GPU and back, gathers them and copies them into the engine again
although they did not change, allocates and frees the engine's cache, and finally recomputes the log-probabilities of
the whole output with the actor; the loop reads only the responses. This module leaves those repetitions out and
nothing else: the prompts, their order and batches, the sampling parameters, the engine's scheduling limits and the
random state of every GPU (restored before and stored after each call) are those of the official code.

Levels (settings["fast"]["level"]):
- "resident": all of the above. The weights are synchronised once after every update of the actor; the engine keeps
  its weights and cache on the GPU from one call to the next and gives both back before the trainer needs the memory
  (log-probabilities, reference log-probabilities, update).
- "light": only the unused log-probabilities are left out.
settings["fast"]["blocks"] fixes the number of cache blocks, so that processes which share the GPUs do not size their
caches by whatever memory happens to be free.

Without a "fast" entry a greedy evaluation runs at the level "official": only generate_sequences is replaced.

verl imports this module inside every GPU worker (actor_rollout_ref.model.external_lib) at the start of init_model;
importing it patches the classes of that process when the settings ask for it. A run with neither entry never sets
external_lib. Every worker keeps <run_dir>/worker_<rank>.json up to date: seconds and calls per phase, memory peaks,
the configured sampling parameters, per call the ones the engine really received ("used"), and the ranks of the
tokens it took ("token_ranks").
Standard library only at import time; Python 3.9 compatible.
"""

import json
import os
import time

SETTINGS_ENV = "DGR_SETTINGS"
LEVELS = ("resident", "light")
PLAIN = "official"  # no "fast" entry: nothing but what a greedy evaluation needs
GREEDY_USED = "0|1"  # temperature and top_p of greedy decoding, as used_key() writes them
WATCHED = "_dgr_watched_by"
HELD = ("free_cache_engine", "offload_model_weights")  # what the engine does after every call of the official code
MARK_FROM_UPDATE = 3  # the first update runs at learning rate 0 (warmup), the next ones must change the weights


class Fast:
    """The state of one worker process and the replacements of the patched methods."""

    def __init__(self, settings, torch, rank=0, clock=time.time):
        fast = settings.get("fast") or {"level": PLAIN}
        if fast["level"] not in LEVELS and not (fast["level"] == PLAIN and not settings.get("fast")):
            raise ValueError(f"level {fast['level']!r} is not one of {LEVELS}")
        self.greedy = bool(settings.get("greedy"))
        if self.greedy and settings["mode"] != "eval":
            raise ValueError("greedy decoding is for evaluations; training samples")
        if fast["level"] == PLAIN and not self.greedy:
            raise ValueError("nothing to do: neither a \"fast\" entry nor \"greedy\"")
        self.torch, self.clock = torch, clock
        self.level, self.resident = fast["level"], fast["level"] == "resident"
        self.blocks = fast.get("blocks")
        self.learning = settings["mode"] == "train" and float(settings.get("lr") or 0.0) > 0.0
        self.path = os.path.join(settings["run_dir"], f"worker_{rank}.json")
        self.manager, self.synced, self.entered = None, False, None
        self.updates, self.mark, self.marked_update = 0, None, None
        self.record = {"rank": rank, "level": self.level, "blocks": self.blocks, "calls": {}, "seconds": {},
                       "peak_mib": {}, "headroom_mib": {}, "syncs": 0, "syncs_skipped": 0, "marks": 0,
                       "do_sample_received": {}, "sampling": None, "greedy": self.greedy, "used": {},
                       "token_ranks": {"first": 0, "other": 0, "unknown": 0}}

    # ------------------------------------------------------------------ records

    def add(self, phase, seconds):
        self.record["calls"][phase] = self.record["calls"].get(phase, 0) + 1
        self.record["seconds"][phase] = round(self.record["seconds"].get(phase, 0.0) + seconds, 3)

    def measure(self, phase):
        """The phase's peak of allocated memory and what the GPU had left beyond it (other processes included)."""
        cuda, mib = self.torch.cuda, 2 ** 20
        free, total = cuda.mem_get_info()
        peak = cuda.max_memory_allocated()
        others = total - free - cuda.memory_reserved()
        left = int((total - others - peak) // mib)
        self.record["peak_mib"][phase] = max(int(peak // mib), self.record["peak_mib"].get(phase, 0))
        self.record["headroom_mib"][phase] = min(left, self.record["headroom_mib"].get(phase, left))

    def write(self):
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="ascii") as stream:
            json.dump(self.record, stream, ensure_ascii=True, sort_keys=True)
        os.replace(temporary, self.path)

    def timed(self, phase, function, *args):
        self.torch.cuda.reset_peak_memory_stats()
        started = self.clock()
        result = function(*args)
        self.add(phase, self.clock() - started)
        self.measure(phase)
        self.write()
        return result

    # ------------------------------------------------------------------ the engine's weights and cache

    def hold(self, engine):
        """The engine keeps its cache and weights after a call; release() still reaches the class's methods."""
        for name in HELD:
            setattr(engine, name, _nothing)

    def release(self):
        """Give the engine's cache and GPU weights back before the trainer uses the memory."""
        if self.resident and self.synced:
            engine = self.manager.inference_engine
            for name in HELD:
                getattr(type(engine), name)(engine)
            self.torch.cuda.empty_cache()
        self.synced = False

    def check_mark(self, engine):
        """After an update at a positive learning rate the synchronised weights must differ from the previous ones;
        a run that generated with stale weights would look healthy otherwise."""
        if self.marked_update == self.updates:  # synchronised before since the last update: nothing to compare
            return
        mark = weight_mark(engine, self.torch)
        if self.learning and self.updates >= MARK_FROM_UPDATE and mark == self.mark:
            raise RuntimeError(f"the engine's weights did not change with update {self.updates}")
        self.record["marks"] += mark != self.mark
        self.mark, self.marked_update = mark, self.updates

    # ------------------------------------------------------------------ replacements

    def enter(self, original, manager):
        self.manager = manager
        if self.resident and self.synced:  # the random state exactly as the official __enter__ sets it
            if manager.device_mesh is not None:
                manager.torch_random_states = self.torch.cuda.get_rng_state()
                self.torch.cuda.set_rng_state(manager.gen_random_states)
            self.record["syncs_skipped"] += 1
        else:
            started = self.clock()
            original(manager)
            self.add("sync", self.clock() - started)
            self.record["syncs"] += 1
            self.check_mark(manager.inference_engine)
            if self.resident:
                self.hold(manager.inference_engine)
                self.synced = True
        self.entered = self.clock()

    def exit(self, original, manager, *details):
        self.add("engine", self.clock() - self.entered)
        return original(manager, *details)

    def watch(self, engine):
        """Count the decoding parameters of every call as the engine receives them (verl changes them for one call
        and puts the configured ones back) and the ranks of the tokens it returns. A greedy evaluation that would not
        decode greedily, or did not, ends here."""
        if getattr(engine, WATCHED, None) is self:
            return
        original, finish = engine.generate, getattr(engine, "_post_process_outputs", None)

        def generate(*args, **kwargs):
            key = used_key(kwargs.get("sampling_params"))
            self.record["used"][key] = self.record["used"].get(key, 0) + 1
            if self.greedy and key != GREEDY_USED:
                self.write()
                raise RuntimeError(f"a greedy evaluation would decode with temperature|top_p = {key}")
            return original(*args, **kwargs)

        def post_process(request_outputs):
            self.count_ranks(request_outputs)
            return finish(request_outputs)

        engine.generate = generate
        if finish is not None:  # verl's wrapper turns the engine's outputs into tensors there
            engine._post_process_outputs = post_process
        setattr(engine, WATCHED, self)

    def count_ranks(self, request_outputs):
        """Greedy decoding takes the most probable token at every position, and the engine gives the rank of each
        token it took (rank 1: no token was more probable). Counted over the outputs of one call: tokens of rank 1,
        of another rank, and without a reported rank. Counting is a record and never ends a generation by itself;
        a token of another rank in a greedy evaluation does."""
        counts = {"first": 0, "other": 0, "unknown": 0}
        compared = bool((self.record.get("sampling") or {}).get("logprobs"))  # the most probable token is returned
        try:
            for request in request_outputs:
                for output in request.outputs:
                    entries = output.logprobs
                    if entries is None:
                        counts["unknown"] += len(output.token_ids)
                        continue
                    for entry, token in zip(entries, output.token_ids):
                        counts[taken_rank(entry, token, compared)] += 1
        except Exception as error:
            self.record["token_ranks_error"] = f"{type(error).__name__}: {error}"[:200]
            return
        for key, count in counts.items():
            self.record["token_ranks"][key] += count
        if self.greedy and counts["other"]:
            self.write()
            raise RuntimeError(f"a greedy evaluation took {counts['other']} tokens that were not the most probable "
                               "ones")

    def generate(self, original, worker, prompts):
        received = str(prompts.meta_info.get("do_sample", "absent"))
        self.record["do_sample_received"][received] = self.record["do_sample_received"].get(received, 0) + 1
        if self.greedy:  # what the official validation asks for; the agent loop drops it on the way
            prompts.meta_info["do_sample"] = False
        self.watch(worker.rollout.inference_engine)
        if self.record["sampling"] is None:
            params = worker.rollout.sampling_params
            self.record["sampling"] = {name: getattr(params, name, None)
                                       for name in ("temperature", "top_p", "top_k", "max_tokens", "logprobs")}
        prompts.meta_info["recompute_log_prob"] = False  # nothing reads them
        offload = worker._is_offload_param
        if self.resident and self.synced:
            worker._is_offload_param = False  # the actor's own weights are not needed for this call
        try:
            output = self.timed("generate", original, worker, prompts)
        finally:
            worker._is_offload_param = offload
        if worker._is_actor:  # the trainer's later log-probability calls read these from the output, as before
            rollout = worker.config.rollout
            output.meta_info["micro_batch_size"] = rollout.log_prob_micro_batch_size
            output.meta_info["max_token_len"] = rollout.log_prob_max_token_len_per_gpu
            output.meta_info["use_dynamic_bsz"] = rollout.log_prob_use_dynamic_bsz
            output.meta_info["temperature"] = rollout.temperature
        return output

    def released(self, phase, original, worker, data):
        self.release()
        result = self.timed(phase, original, worker, data)
        if phase == "update":
            self.updates += 1
        return result

    def available_blocks(self, original, executor):
        gpu, cpu = original(executor)
        self.record["blocks_room"] = int(gpu)
        if gpu < self.blocks:
            raise RuntimeError(f"room for {gpu} cache blocks on the GPU, {self.blocks} are needed")
        return self.blocks, cpu


def _nothing():
    return None


def taken_rank(entry, token, compared):
    """"first": no token was more probable than the one taken; "other": one was; "unknown": the engine does not say.
    `entry` holds what the engine returned for one position, {token id: log-probability and rank}. Without a rank
    the log-probabilities decide when the request asked for those of the most probable tokens (`compared`; verl asks
    for one): the entry then holds the most probable token beside the one taken."""
    taken = entry.get(token)
    rank = getattr(taken, "rank", None)
    if rank is not None:
        return "first" if rank == 1 else "other"
    own = getattr(taken, "logprob", None)
    if own is None or not compared:
        return "unknown"
    return "other" if any(getattr(other, "logprob", own) > own for other in entry.values()) else "first"


def used_key(params):
    """"temperature|top_p" of the sampling parameters an engine call received ("absent" without them)."""
    if params is None:
        return "absent"
    return "|".join(format(float(getattr(params, name)), "g") for name in ("temperature", "top_p"))


def weight_mark(engine, torch):
    """The sum of the bit patterns of one weight matrix of the engine's first layer."""
    model = engine.llm_engine.model_executor.worker.model_runner.model
    for name, parameter in model.named_parameters():
        if ".layers.0." in f".{name}" and parameter.dim() == 2:
            return int(parameter.data.view(torch.int16).to(torch.int64).sum().item())
    raise RuntimeError("the engine's model has no weight matrix of a first layer")


def patch(fast, worker_class, manager_class, executor_class):
    """Replace the methods on the classes: verl looks a worker's method up on every call, and "with manager" looks
    __enter__ and __exit__ up on the class."""
    def replace(owner, name, handler, *leading):
        original = getattr(owner, name)

        def method(self, *args, **kwargs):
            return handler(*leading, original, self, *args, **kwargs)

        method.__name__ = name
        setattr(owner, name, method)

    replace(worker_class, "generate_sequences", fast.generate)
    if fast.level == PLAIN:
        return fast
    replace(worker_class, "compute_log_prob", fast.released, "log_prob")
    replace(worker_class, "compute_ref_log_prob", fast.released, "ref")
    replace(worker_class, "update_actor", fast.released, "update")
    replace(manager_class, "__enter__", fast.enter)
    replace(manager_class, "__exit__", fast.exit)
    if fast.blocks:
        replace(executor_class, "determine_num_available_blocks", fast.available_blocks)
    return fast


def install_from_env(environ=os.environ):
    """Patch the verl classes of this worker process; returns the state, or None when nothing is asked for."""
    path = environ.get(SETTINGS_ENV)
    if not path:
        return None
    with open(path, encoding="utf-8") as stream:
        settings = json.load(stream)
    if not settings.get("fast") and not settings.get("greedy"):
        return None
    import torch
    from verl.third_party.vllm.vllm_v_0_6_3.spmd_gpu_executor import SPMDGPUExecutor
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

    fast = Fast(settings, torch, rank=int(environ.get("RANK", "0")))
    patch(fast, ActorRolloutRefWorker, FSDPVLLMShardingManager, SPMDGPUExecutor)
    print(f"[dgr_fast] rank={fast.record['rank']} level={fast.level} blocks={fast.blocks} greedy={fast.greedy}",
          flush=True)
    return fast


INSTALLED = install_from_env()
