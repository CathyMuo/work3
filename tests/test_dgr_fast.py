"""work3.dgr_fast: what a GPU worker computes is the same at every level, and a greedy evaluation decodes greedily or
ends. The stand-ins follow the order of work of Search-R1's worker, sharding manager and vLLM rollout: weights to the
GPU, synchronisation, the generation's own random state, cache built and freed, the sampling parameters changed for
one call when the batch asks for greedy decoding, weights off the GPU, log-probabilities of the output."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from work3 import dgr_fast


class Cuda:
    """The random state is a counter; every draw moves it on."""

    def __init__(self):
        self.state, self.reserved, self.others = 0, 10 * 2 ** 30, 11 * 2 ** 30

    def get_rng_state(self):
        return self.state

    def set_rng_state(self, state):
        self.state = state

    def empty_cache(self):
        pass

    def reset_peak_memory_stats(self):
        pass

    def max_memory_allocated(self):
        return 30 * 2 ** 30

    def memory_reserved(self):
        return self.reserved

    def mem_get_info(self):
        total = 80 * 2 ** 30
        return total - self.reserved - self.others, total


class Machine:
    """One GPU worker with fresh classes (patching changes the classes)."""

    def __init__(self, level=None, mode="eval", blocks=19057, run_dir="/tmp", room=30000, greedy=False, deaf=False,
                 rank=None, outputs=None):
        """deaf: a rollout that does not read do_sample; rank: the rank of the tokens the engine takes whatever its
        parameters say (None: 1 when they are greedy); outputs: what the engine returns instead of its own."""
        self.torch = types.SimpleNamespace(cuda=Cuda())
        self.log, self.trace, self.decoded, machine = {}, [], [], self

        def count(name):
            machine.log[name] = machine.log.get(name, 0) + 1

        class Engine:
            weights = cache = None

            def init_cache_engine(self):
                if self.cache is None:
                    count("cache_built")
                    self.cache = "cache"

            def free_cache_engine(self):
                self.cache = None

            def offload_model_weights(self):
                self.weights = None

            def generate(self, prompts=None, sampling_params=None, prompt_token_ids=None, use_tqdm=False):
                machine.decoded.append((sampling_params.temperature, sampling_params.top_p))
                taken = rank or (1 if sampling_params.temperature == 0 else 3)
                entry = types.SimpleNamespace(logprob=-0.5, rank=taken)
                own = [types.SimpleNamespace(outputs=[types.SimpleNamespace(
                    token_ids=[7, 8], logprobs=[{7: entry}, {8: entry, 9: types.SimpleNamespace(logprob=-0.1, rank=1)}])])
                    for _ in prompt_token_ids]
                return self._post_process_outputs(own if outputs is None else outputs)

            def _post_process_outputs(self, request_outputs):
                return len(request_outputs)

        class Manager:
            def __init__(self, worker):
                self.worker, self.inference_engine = worker, Engine()
                self.device_mesh, self.gen_random_states, self.torch_random_states = "mesh", 1000, None

            def __enter__(self):
                assert self.worker.on_gpu, "the weights are gathered from the GPU"
                count("sync")
                self.inference_engine.weights = self.worker.version
                self.torch_random_states = machine.torch.cuda.get_rng_state()
                machine.torch.cuda.set_rng_state(self.gen_random_states)

            def __exit__(self, *details):
                self.inference_engine.offload_model_weights()
                self.gen_random_states = machine.torch.cuda.get_rng_state()
                machine.torch.cuda.set_rng_state(self.torch_random_states)

        class Worker:
            def __init__(self, offload):
                self._is_offload_param, self._is_actor, self.version, self.on_gpu = offload, True, 0, not offload
                self.manager = Manager(self)
                self.rollout = types.SimpleNamespace(inference_engine=self.manager.inference_engine,
                                                     sampling_params=types.SimpleNamespace(
                                                         temperature=1.0, top_p=0.95, top_k=-1, max_tokens=500,
                                                         logprobs=1))
                self.config = types.SimpleNamespace(rollout=types.SimpleNamespace(
                    log_prob_micro_batch_size=128, log_prob_max_token_len_per_gpu=16384,
                    log_prob_use_dynamic_bsz=False, temperature=1.0))

            def moved(self, where):
                if self._is_offload_param:
                    count("moved")
                    self.on_gpu = where

            def generate_sequences(self, prompts):
                recompute = prompts.meta_info.get("recompute_log_prob", True)
                self.moved(True)
                engine = self.manager.inference_engine
                with self.manager:
                    engine.init_cache_engine()
                    assert engine.weights is not None and engine.cache is not None
                    state, weights = machine.torch.cuda.get_rng_state(), engine.weights
                    params = self.rollout.sampling_params
                    configured = params.temperature, params.top_p
                    if not deaf and not prompts.meta_info.get("do_sample", True):  # for this call only
                        params.temperature, params.top_p = 0, 1.0
                    engine.generate(prompts=None, sampling_params=params, prompt_token_ids=[prompts.batch],
                                    use_tqdm=False)
                    params.temperature, params.top_p = configured
                    machine.trace.append((prompts.batch, weights, state))
                    machine.torch.cuda.set_rng_state(state + len(prompts.batch))
                    engine.free_cache_engine()
                output = types.SimpleNamespace(batch=f"{prompts.batch}|{weights}|{state}", meta_info={})
                if recompute:
                    count("log_prob")
                    output.meta_info.update(micro_batch_size=128, max_token_len=16384, use_dynamic_bsz=False,
                                            temperature=1.0)
                self.moved(False)
                return output

            def trainer_call(self, name):
                engine = self.manager.inference_engine
                assert engine.weights is None and engine.cache is None, f"{name}: the engine still holds memory"
                self.moved(True)
                machine.trace.append((name, self.version, machine.torch.cuda.get_rng_state()))
                machine.torch.cuda.state += 7
                self.moved(False)
                return name

            def compute_log_prob(self, data):
                return self.trainer_call("log_prob")

            def compute_ref_log_prob(self, data):
                return self.trainer_call("ref")

            def update_actor(self, data):
                self.version += 1
                return self.trainer_call("update")

        class Executor:
            def determine_num_available_blocks(self):
                return room, 0

        self.fast = None
        if level is not None or greedy:
            settings = {"mode": mode, "lr": 1e-6, "run_dir": run_dir}
            if level is not None:
                settings["fast"] = {"level": level, "blocks": blocks}
            if greedy:
                settings["greedy"] = True
            self.fast = dgr_fast.patch(dgr_fast.Fast(settings, self.torch, rank=0), Worker, Manager, Executor)
        self.worker, self.executor = Worker(offload=mode == "eval" or level != "resident"), Executor()

    def generate(self, batch):
        prompts = types.SimpleNamespace(batch=batch, meta_info={})  # what the agent loop hands over: no do_sample
        return self.worker.generate_sequences(prompts)

    def evaluate(self, batches=3, turns=5):
        return [vars(self.generate("q" * (batch + turn + 1))) for batch in range(batches) for turn in range(turns)]

    def train(self, steps=5, turns=5):
        out = []
        for step in range(steps):
            out += [vars(self.generate("t" * (step + turn + 1))) for turn in range(turns)]
            out += [self.worker.compute_log_prob(None), self.worker.compute_ref_log_prob(None),
                    self.worker.update_actor(None)]
        return out


class Levels(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        patch = mock.patch.object(dgr_fast, "weight_mark", lambda engine, torch: engine.weights)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.scratch.cleanup)

    def machine(self, level=None, **options):
        return Machine(level, run_dir=self.scratch.name, **options)

    def test_evaluation_is_the_same_at_every_level(self):
        official = self.machine()
        expected = official.evaluate()
        self.assertEqual([official.log[name] for name in ("sync", "cache_built", "log_prob", "moved")],
                         [15, 15, 15, 30])
        for level, log in (("resident", {"sync": 1, "cache_built": 1, "moved": 2}),
                           ("light", {"sync": 15, "cache_built": 15, "moved": 30})):
            machine = self.machine(level)
            self.assertEqual(machine.evaluate(), expected)
            self.assertEqual((machine.trace, machine.torch.cuda.state), (official.trace, official.torch.cuda.state))
            self.assertEqual(machine.log, log)

    def test_training_is_the_same_at_every_level(self):
        """New weights after every update, the engine's memory given back before the trainer's own calls."""
        official = self.machine(mode="train")
        expected = official.train()
        for level, syncs in (("resident", 5), ("light", 25)):
            machine = self.machine(level, mode="train")
            self.assertEqual(machine.train(), expected)
            self.assertEqual((machine.trace, machine.torch.cuda.state), (official.trace, official.torch.cuda.state))
            self.assertEqual((machine.log["sync"], machine.log.get("log_prob", 0)), (syncs, 0))
            self.assertEqual(machine.fast.record["marks"], 5)

    def test_offload_setting_is_restored(self):
        machine = self.machine("resident")
        machine.evaluate(batches=1)
        self.assertTrue(machine.worker._is_offload_param)

    def test_stale_weights_are_refused(self):
        """The first update runs at learning rate 0 and may change nothing; a later one that leaves the engine's
        weights as they were means that the synchronisation did not work."""
        machine = self.machine("resident", mode="train")
        with mock.patch.object(dgr_fast, "weight_mark", lambda engine, torch: min(engine.weights, 1)):
            with self.assertRaisesRegex(RuntimeError, "did not change with update 3"):
                machine.train()
        dry = self.machine("resident", mode="dryrun")
        with mock.patch.object(dgr_fast, "weight_mark", lambda engine, torch: 0):
            dry.train()

    def test_record(self):
        machine = self.machine("resident")
        machine.evaluate(batches=2)
        record = json.loads((Path(self.scratch.name) / "worker_0.json").read_text())
        self.assertEqual((record["calls"]["generate"], record["syncs"], record["syncs_skipped"]), (10, 1, 9))
        self.assertEqual(record["do_sample_received"], {"absent": 10})  # the loop drops the validation's request
        self.assertEqual((record["greedy"], record["used"]), (False, {"1|0.95": 10}))  # so the engine samples
        self.assertEqual(record["token_ranks"], {"first": 0, "other": 20, "unknown": 0})
        self.assertEqual(record["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "max_tokens": 500,
                                              "logprobs": 1})
        self.assertEqual((record["peak_mib"]["generate"], record["headroom_mib"]["generate"]),
                         (30 * 1024, (80 - 11 - 30) * 1024))

    def test_cache_size_is_fixed(self):
        machine = self.machine("resident", blocks=19057, room=30000)
        self.assertEqual(machine.executor.determine_num_available_blocks(), (19057, 0))
        with self.assertRaisesRegex(RuntimeError, "room for 19000 cache blocks"):
            self.machine("resident", blocks=19057, room=19000).executor.determine_num_available_blocks()
        self.assertEqual(self.machine("light", blocks=None, room=77).executor.determine_num_available_blocks(),
                         (77, 0))


class Greedy(unittest.TestCase):
    """Section 2 of protocol v1.2: the official validation with its greedy switch delivered to the workers."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        patch = mock.patch.object(dgr_fast, "weight_mark", lambda engine, torch: engine.weights)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.scratch.cleanup)

    def machine(self, level=None, **options):
        return Machine(level, run_dir=self.scratch.name, **options)

    def record(self):
        return json.loads((Path(self.scratch.name) / "worker_0.json").read_text())

    def test_the_official_validation_samples(self):
        official = self.machine()
        official.evaluate()
        self.assertEqual(set(official.decoded), {(1.0, 0.95)})

    def test_the_switch_reaches_the_engine_and_nothing_else_changes(self):
        official = self.machine()
        official.evaluate()
        machine = self.machine(greedy=True)
        machine.evaluate()
        self.assertEqual(set(machine.decoded), {(0, 1.0)})
        self.assertEqual((machine.trace, machine.torch.cuda.state), (official.trace, official.torch.cuda.state))
        self.assertEqual(machine.log, {"sync": 15, "cache_built": 15, "moved": 30})  # only the unread log-probs go
        params = machine.worker.rollout.sampling_params
        self.assertEqual((params.temperature, params.top_p), (1.0, 0.95))  # the configured ones are put back
        record = self.record()
        self.assertEqual((record["level"], record["greedy"], record["used"]), ("official", True, {"0|1": 15}))
        self.assertEqual(record["token_ranks"], {"first": 30, "other": 0, "unknown": 0})
        self.assertEqual(record["do_sample_received"], {"absent": 15})

    def test_greedy_at_every_level(self):
        for level, syncs in (("resident", 1), ("light", 15)):
            machine = self.machine(level, greedy=True)
            machine.evaluate()
            self.assertEqual(set(machine.decoded), {(0, 1.0)})
            self.assertEqual((machine.log["sync"], self.record()["used"]), (syncs, {"0|1": 15}))

    def test_other_parameters_end_the_evaluation(self):
        machine = self.machine(greedy=True, deaf=True)
        with self.assertRaisesRegex(RuntimeError, r"would decode with temperature\|top_p = 1\|0.95"):
            machine.evaluate()
        self.assertEqual((machine.decoded, self.record()["used"]), ([], {"1|0.95": 1}))  # nothing was generated

    def test_tokens_that_were_not_the_most_probable_end_the_evaluation(self):
        """An engine that samples although its parameters say greedy."""
        machine = self.machine(greedy=True, rank=2)
        with self.assertRaisesRegex(RuntimeError, "took 2 tokens that were not the most probable"):
            machine.evaluate()
        self.assertEqual(self.record()["token_ranks"], {"first": 0, "other": 2, "unknown": 0})

    def test_without_ranks_the_log_probabilities_decide(self):
        def outputs(taken, best):
            entries = [{7: types.SimpleNamespace(logprob=taken)}, {8: types.SimpleNamespace(logprob=taken),
                                                                    9: types.SimpleNamespace(logprob=best)}]
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[7, 8], logprobs=entries)])]

        machine = self.machine(greedy=True, outputs=outputs(-0.5, -0.5))  # a tie: none was more probable
        machine.evaluate(batches=1)
        self.assertEqual(self.record()["token_ranks"], {"first": 10, "other": 0, "unknown": 0})
        machine = self.machine(greedy=True, outputs=outputs(-0.5, -0.1))
        with self.assertRaisesRegex(RuntimeError, "took 1 tokens that were not the most probable"):
            machine.evaluate(batches=1)
        self.assertEqual(self.record()["token_ranks"], {"first": 1, "other": 1, "unknown": 0})
        self.assertEqual(dgr_fast.taken_rank({7: types.SimpleNamespace(logprob=-0.5)}, 7, False), "unknown")
        self.assertEqual(dgr_fast.taken_rank({}, 7, True), "unknown")
        self.assertEqual(dgr_fast.taken_rank({7: types.SimpleNamespace(logprob=-9.0, rank=1)}, 7, False), "first")

    def test_ranks_that_cannot_be_read_are_only_counted(self):
        silent = [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[7, 8, 9], logprobs=None)])]
        machine = self.machine(greedy=True, outputs=silent)
        machine.evaluate(batches=1)
        self.assertEqual(self.record()["token_ranks"], {"first": 0, "other": 0, "unknown": 15})
        machine = self.machine(greedy=True, outputs=[object()])
        machine.evaluate(batches=1)
        record = self.record()
        self.assertEqual(record["token_ranks"], {"first": 0, "other": 0, "unknown": 0})
        self.assertIn("AttributeError", record["token_ranks_error"])

    def test_what_asks_for_it(self):
        with self.assertRaisesRegex(ValueError, "greedy decoding is for evaluations"):
            dgr_fast.Fast({"mode": "train", "run_dir": "/x", "greedy": True}, None)
        with self.assertRaisesRegex(ValueError, "nothing to do"):
            dgr_fast.Fast({"mode": "eval", "run_dir": "/x"}, None)
        self.assertEqual(dgr_fast.used_key(None), "absent")
        self.assertEqual(dgr_fast.used_key(types.SimpleNamespace(temperature=0, top_p=1.0)), dgr_fast.GREEDY_USED)


class Install(unittest.TestCase):
    def test_nothing_without_a_request(self):
        self.assertIsNone(dgr_fast.INSTALLED)
        self.assertIsNone(dgr_fast.install_from_env({}))
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "settings.json"
            path.write_text(json.dumps({"run": "eval-init-b256"}))
            self.assertIsNone(dgr_fast.install_from_env({"DGR_SETTINGS": str(path)}))  # torch is not even imported

    def test_unknown_level(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            dgr_fast.Fast({"mode": "eval", "run_dir": "/x", "fast": {"level": "faster"}}, None)


if __name__ == "__main__":
    unittest.main()
