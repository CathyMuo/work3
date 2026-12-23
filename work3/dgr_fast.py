"""Worker-side removal of repeated work for the DGR runs on the Search-R1 trainer (verl 0.1), an engineering parameter
(protocol research/protocols/dgr_p1_v1_1.md, sections 2 and 3.1).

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

verl imports this module inside every GPU worker (actor_rollout_ref.model.external_lib) at the start of init_model;
importing it patches the classes of that process when the settings ask for it. The official evaluation never sets
external_lib. Every worker keeps <run_dir>/worker_<rank>.json up to date: seconds and calls per phase, memory peaks,
and the sampling parameters the engine really used. Standard library only at import time; Python 3.9 compatible.
"""

import json
import os
import time

SETTINGS_ENV = "DGR_SETTINGS"
LEVELS = ("resident", "light")
HELD = ("free_cache_engine", "offload_model_weights")  # what the engine does after every call of the official code
MARK_FROM_UPDATE = 3  # the first update runs at learning rate 0 (warmup), the next ones must change the weights


class Fast:
    """The state of one worker process and the replacements of the patched methods."""

    def __init__(self, settings, torch, rank=0, clock=time.time):
        fast = settings["fast"]
        if fast["level"] not in LEVELS:
            raise ValueError(f"level {fast['level']!r} is not one of {LEVELS}")
        self.torch, self.clock = torch, clock
        self.level, self.resident = fast["level"], fast["level"] == "resident"
        self.blocks = fast.get("blocks")
        self.learning = settings["mode"] == "train" and float(settings.get("lr") or 0.0) > 0.0
        self.path = os.path.join(settings["run_dir"], f"worker_{rank}.json")
        self.manager, self.synced, self.entered = None, False, None
        self.updates, self.mark, self.marked_update = 0, None, None
        self.record = {"rank": rank, "level": self.level, "blocks": self.blocks, "calls": {}, "seconds": {},
                       "peak_mib": {}, "headroom_mib": {}, "syncs": 0, "syncs_skipped": 0, "marks": 0,
                       "do_sample_received": {}, "sampling": None}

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

    def generate(self, original, worker, prompts):
        received = str(prompts.meta_info.get("do_sample", "absent"))
        self.record["do_sample_received"][received] = self.record["do_sample_received"].get(received, 0) + 1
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
    if not settings.get("fast"):
        return None
    import torch
    from verl.third_party.vllm.vllm_v_0_6_3.spmd_gpu_executor import SPMDGPUExecutor
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

    fast = Fast(settings, torch, rank=int(environ.get("RANK", "0")))
    patch(fast, ActorRolloutRefWorker, FSDPVLLMShardingManager, SPMDGPUExecutor)
    print(f"[dgr_fast] rank={fast.record['rank']} level={fast.level} blocks={fast.blocks}", flush=True)
    return fast


INSTALLED = install_from_env()
