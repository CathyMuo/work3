"""DGR in-process hooks on stand-ins of verl: group states, the null advantage hook, the validation recorder (per
question records, positions, consistency with verl's per-source means) and the installation into a trainer module
(seeding, the full validation loader, the wrapped fit and validation, skipping validation in the dry run)."""

import json
import os
import random
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from work3 import dgr_verl as dv


class Tensor:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def tolist(self):
        return [list(row) for row in self.rows]


class Data:
    def __init__(self, batch, non_tensor):
        self.batch, self.non_tensor_batch = batch, non_tensor


class Tokenizer:
    def batch_decode(self, rows):
        return ["".join(chr(token) for token in row) for row in rows]


WIDTH = 40


def encode(text):
    codes = [ord(char) for char in text][:WIDTH]
    keep = len(codes)
    return codes + [0] * (WIDTH - keep), [1] * keep + [0] * (WIDTH - keep)


def make_batch(texts, scores_at=(), prompts=None, old=0.5, ref=0.25, info_mask=None):
    responses, masks = [], []
    prompts = prompts or [[0, 7, 8]] * len(texts)
    prompt_masks = [[0 if token == 0 else 1 for token in row] for row in prompts]
    for text, prompt_mask in zip(texts, prompt_masks):
        codes, mask = encode(text)
        responses.append(codes)
        masks.append(prompt_mask + mask)
    scores = [[0.0] * WIDTH for _ in texts]
    for row in scores_at:
        scores[row][2] = 1.0
    batch = {"responses": Tensor(responses), "attention_mask": Tensor(masks), "prompts": Tensor(prompts),
             "token_level_scores": Tensor(scores), "old_log_probs": Tensor([[old] * WIDTH for _ in texts]),
             "ref_log_prob": Tensor([[ref] * WIDTH for _ in texts])}
    if info_mask is not None:
        batch["info_mask"] = Tensor(info_mask)
    return batch, Tensor(scores)


class Helpers(unittest.TestCase):
    def test_group_stats(self):
        out = dv.group_stats(["a", "a", "b", "b", "c", "c", "d"], [0, 0, 1, 1, 1, 0, 0], n_agent=2)
        self.assertEqual((out["groups"], out["dead_groups"], out["all_right_groups"], out["live_groups"],
                          out["odd_size_groups"]), (4, 2, 1, 1, 1))
        self.assertEqual(out["dead_fraction"], 0.5)

    def test_masked_absdiff_prefers_info_mask(self):
        texts = ["abcd", "abcd"]
        info = [[1, 1, 1] + [1, 0] + [0] * (WIDTH - 2)] * 2  # prompt columns + one response token counted
        batch, _ = make_batch(texts, info_mask=info)
        mask = dv.loss_mask(batch, WIDTH)
        self.assertEqual(sum(sum(row) for row in mask), 2)
        first = Tensor([[1.0] + [5.0] * (WIDTH - 1)] * 2)
        second = Tensor([[0.5] + [0.0] * (WIDTH - 1)] * 2)
        self.assertEqual(dv.masked_absdiff_mean(first, second, mask), 0.5)
        self.assertIsNone(dv.masked_absdiff_mean(first, second, [[0] * WIDTH] * 2))

    def test_prompt_rows_and_digest(self):
        batch, _ = make_batch(["x", "y", "z"], prompts=[[0, 7, 8], [0, 7, 8], [5, 6, 9]])
        rows = dv.prompt_rows(batch, WIDTH)
        self.assertEqual(rows, [[7, 8], [7, 8], [5, 6, 9]])
        digest, count = dv.questions_digest(rows)
        self.assertEqual(count, 2)
        self.assertEqual(dv.questions_digest(list(reversed(rows))), (digest, 2))

    def test_describe_validation(self):
        batch, reward = make_batch(["<answer>x</answer><answer> y </answer>", "<search>q</search>", "none"],
                                   scores_at=(0,))
        data = Data(batch, {"data_source": ["nq", "nq", "popqa"], "index": [4, 5, 6]})
        records = dv.describe_validation(data, reward, Tokenizer(), start=10)
        self.assertEqual([r["pos"] for r in records], [10, 11, 12])
        self.assertEqual([r["answer"] for r in records], ["y", None, None])
        self.assertEqual([r["em"] for r in records], [1, 0, 0])
        self.assertEqual([r["searches"] for r in records], [0, 1, 0])
        self.assertEqual(records[2]["response_tokens"], 4)
        self.assertEqual([r["index"] for r in records], [4, 5, 6])

    def test_index_from_extra_info(self):
        self.assertEqual(dv._indices({"extra_info": [{"index": 3}, {}]}, 2), [3, None])
        self.assertEqual(dv._indices({}, 2), [None, None])

    def test_seed_everything(self):
        seeded = dv.seed_everything(3)
        first = random.random()
        dv.seed_everything(3)
        self.assertEqual(random.random(), first)
        self.assertEqual(seeded[0], "random")


class Hook(unittest.TestCase):
    def test_passes_through_and_logs(self):
        clock = iter([10.0, 10.5, 25.0, 25.25]).__next__
        with tempfile.TemporaryDirectory() as scratch:
            log = os.path.join(scratch, "steps.jsonl")
            seen = []

            def original(data, adv_estimator, num_repeat=1):
                seen.append((adv_estimator, num_repeat))
                return data

            hook = dv.AdvantageHook(original, log, n_agent=2, pairing_steps=1, clock=clock)
            batch, _ = make_batch(["a", "b", "c", "d"], scores_at=(0, 1))
            data = Data(batch, {"uid": ["u1", "u1", "u2", "u2"]})
            self.assertIs(hook(data, adv_estimator="grpo", num_repeat=5), data)
            hook(data, adv_estimator="grpo", num_repeat=5)
            lines = [json.loads(line) for line in Path(log).read_text(encoding="ascii").splitlines()]
        self.assertEqual(seen, [("grpo", 5), ("grpo", 5)])
        self.assertEqual([line["step"] for line in lines], [1, 2])
        self.assertEqual((lines[0]["all_right_groups"], lines[0]["dead_groups"]), (1, 1))
        self.assertEqual(lines[0]["score_mean"], 0.5)
        self.assertEqual(lines[0]["logprob_absdiff_mean"], 0.25)
        self.assertIn("questions_sha256", lines[0])
        self.assertNotIn("questions_sha256", lines[1])
        self.assertIsNone(lines[0]["cycle_seconds"])
        self.assertEqual(lines[1]["cycle_seconds"], 15.0)
        self.assertEqual(lines[0]["method"], "none")

    def test_only_the_null_method(self):
        with self.assertRaises(ValueError):
            dv.AdvantageHook(lambda d: d, None, method="dga")


class Recorder(unittest.TestCase):
    def test_positions_and_consistency(self):
        with tempfile.TemporaryDirectory() as scratch:
            batch_one, reward_one = make_batch(["<answer>a</answer>", "b"], scores_at=(0,))
            batch_two, reward_two = make_batch(["c", "<answer>d</answer>"], scores_at=(1,))
            rewards = iter([reward_one, reward_two])
            recorder = dv.ValRecorder(lambda data: next(rewards), Tokenizer(), scratch)
            path = recorder.begin()
            recorder(Data(batch_one, {"data_source": ["nq", "popqa"], "index": [0, 0]}))
            recorder(Data(batch_two, {"data_source": ["nq", "popqa"], "index": [1, 1]}))
            out = recorder.end({"val/test_score/nq": 0.5, "val/test_score/popqa": 0.5})
            records = [json.loads(line) for line in Path(path).read_text(encoding="ascii").splitlines()]
            summary = json.loads(Path(scratch, "val_1.summary.json").read_text(encoding="ascii"))
        self.assertTrue(out["consistent"])
        self.assertEqual(summary["records"], 4)
        self.assertEqual([r["pos"] for r in records], [0, 1, 2, 3])
        self.assertEqual([r["em"] for r in records], [1, 0, 0, 1])

    def test_mismatch_and_missing_source(self):
        with tempfile.TemporaryDirectory() as scratch:
            batch, reward = make_batch(["a", "b"], scores_at=(0,))
            recorder = dv.ValRecorder(lambda data: reward, Tokenizer(), scratch)
            recorder.begin()
            recorder(Data(batch, {"data_source": ["nq", "nq"], "index": [0, 1]}))
            out = recorder.end({"val/test_score/nq": 0.5 + 1e-6, "val/test_score/hotpotqa": 0.1})
        self.assertFalse(out["consistent"])
        self.assertEqual(sorted(item["source"] for item in out["mismatch"]), ["hotpotqa", "nq"])

    def test_outside_a_validation_call(self):
        recorder = dv.ValRecorder(lambda data: "reward", Tokenizer(), "unused")
        self.assertEqual(recorder("data"), "reward")


TRAINER_SOURCE = '''
def compute_advantage(data, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    data.estimator = adv_estimator
    return data


class RayPPOTrainer:
    def __init__(self, data, val_data, reward, metrics):
        self.data, self.val_data, self.metrics = data, val_data, metrics
        self.val_reward_fn = lambda batch: reward
        self.tokenizer = TOKENIZER

    def _create_dataloader(self):
        self.train_dataloader = [0, 1]
        self.val_dataloader = ["drops the last batch"]
        self.val_dataset = [0, 1, 2]
        self.total_training_steps = 3

    def _validate(self):
        self.val_reward_fn(self.val_data)
        return dict(self.metrics)

    def fit(self):
        self.global_steps = 0
        first = self._validate()
        compute_advantage(self.data, adv_estimator="grpo")
        self.global_steps = 2
        return first
'''


def trainer_module():
    module = types.ModuleType("stand_in_ray_trainer")
    module.TOKENIZER = Tokenizer()
    exec(compile(TRAINER_SOURCE, "stand_in_ray_trainer", "exec"), module.__dict__)
    return module


class Install(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.run_dir = self.scratch.name
        self.settings = {"run_dir": self.run_dir, "seed": 2, "n_agent": 2, "method": "none"}
        batch, _ = make_batch(["a", "b"], scores_at=(0,))
        self.train = Data(batch, {"uid": ["u", "u"]})
        val_batch, self.reward = make_batch(["<answer>x</answer>", "y"], scores_at=(0,))
        self.val = Data(val_batch, {"data_source": ["nq", "popqa"], "index": [0, 0]})

    def tearDown(self):
        self.scratch.cleanup()

    def events(self):
        return [json.loads(line) for line in Path(self.run_dir, "events.jsonl").read_text(encoding="ascii").splitlines()]

    def test_full_run(self):
        module = trainer_module()
        loaders = []
        hook = dv.install(self.settings, module, loader_factory=lambda trainer: loaders.append(trainer) or ["full"])
        self.assertIs(module.compute_advantage, hook)
        self.assertIs(dv.install(self.settings, module), hook)  # idempotent
        trainer = module.RayPPOTrainer(self.train, self.val, self.reward, {"val/test_score/nq": 1.0,
                                                                            "val/test_score/popqa": 0.0})
        trainer._create_dataloader()
        self.assertEqual(trainer.val_dataloader, ["full"])
        metrics = trainer.fit()
        self.assertEqual(metrics["val/test_score/nq"], 1.0)
        self.assertEqual(self.train.estimator, "grpo")
        done = json.loads(Path(self.run_dir, "fit_done.json").read_text(encoding="ascii"))
        self.assertEqual((done["global_steps"], done["hook_steps"], done["validations"]), (2, 1, 1))
        summary = json.loads(Path(self.run_dir, "val", "val_1.summary.json").read_text(encoding="ascii"))
        self.assertTrue(summary["consistent"])
        kinds = [event["event"] for event in self.events()]
        self.assertEqual(kinds, ["seed", "dataloaders", "seed", "validation"])
        self.assertEqual(len(Path(self.run_dir, "steps.jsonl").read_text(encoding="ascii").splitlines()), 1)

    def test_fast_run_reports_ready_and_its_times(self):
        """With a "fast" entry: "ready" before the first validation, the agent loop timed, one process at a time at
        the retrieval server, and the results of the wrapped methods passed on unchanged."""
        class Manager:
            def run_llm_loop(self, gen_batch, initial_input_ids=None):
                return [self._generate_with_gpu_padding(gen_batch), self._batch_search(["q1", "q2"]), initial_input_ids]

            def _generate_with_gpu_padding(self, active_batch):
                return active_batch * 2

            def _batch_search(self, queries):
                return {"result": len(queries)}

        lock = str(Path(self.run_dir, "search.lock"))
        settings = dict(self.settings, fast={"level": "resident", "blocks": 5, "search_lock": lock})
        module = trainer_module()
        dv.install(settings, module, loader_factory=lambda trainer: ["full"], manager_class=Manager)
        trainer = module.RayPPOTrainer(self.train, self.val, self.reward, {"val/test_score/nq": 1.0,
                                                                          "val/test_score/popqa": 0.0})
        trainer._create_dataloader()
        original = trainer._validate

        def validate():
            self.loop = Manager().run_llm_loop(4, initial_input_ids=9)
            return original()

        trainer._validate = validate
        trainer.fit()
        self.assertEqual(self.loop, [8, {"result": 2}, 9])
        kinds = [event["event"] for event in self.events()]
        self.assertLess(kinds.index("ready"), kinds.index("validation"))
        timing = json.loads(Path(self.run_dir, "timing.json").read_text(encoding="ascii"))
        self.assertEqual((timing["calls"], timing["queries"]), (
            {"loop": 1, "generate": 1, "search": 1, "search_wait": 1}, 2))
        self.assertTrue(os.path.exists(lock))

    def test_requests_take_turns(self):
        """A second process waits at the retrieval server while the first one is being answered."""
        lock = str(Path(self.run_dir, "search.lock"))
        order = []
        with dv.exclusive(lock):
            other = threading.Thread(target=lambda: order.append(self.locked(lock)))
            other.start()
            time.sleep(0.1)
            order.append("first")
        other.join()
        self.assertEqual(order, ["first", "second"])
        with dv.exclusive(None):  # no lock asked for
            pass

    @staticmethod
    def locked(lock):
        with dv.exclusive(lock):
            return "second"

    def test_dry_run_skips_validation_and_keeps_loader(self):
        module = trainer_module()
        settings = dict(self.settings, skip_validation=True, val_keep_last=False)
        dv.install(settings, module, loader_factory=lambda trainer: self.fail("loader replaced"))
        trainer = module.RayPPOTrainer(self.train, self.val, self.reward, {"val/test_score/nq": 1.0})
        trainer._create_dataloader()
        self.assertEqual(trainer.val_dataloader, ["drops the last batch"])
        self.assertEqual(trainer.fit(), {})
        self.assertFalse(Path(self.run_dir, "val").exists())
        self.assertIn("validation_skipped", [event["event"] for event in self.events()])

    def test_start_step_other_than_zero_is_refused(self):
        for value, accepted in (("0", True), ("", True), ("250", False)):
            module = trainer_module()
            dv.install(self.settings, module, loader_factory=lambda trainer: ["full"])
            trainer = module.RayPPOTrainer(self.train, self.val, self.reward, {"val/test_score/nq": 1.0,
                                                                               "val/test_score/popqa": 0.0})
            with mock.patch.dict(os.environ, {"INIT_GLOBAL_STEP": value}):
                if accepted:
                    trainer.fit()
                else:
                    with self.assertRaisesRegex(RuntimeError, "INIT_GLOBAL_STEP='250'"):
                        trainer.fit()
            self.assertEqual([event["init_global_step"] for event in self.events() if event.get("where") == "fit"][-1],
                             value)

    def test_record_process(self):
        root = Path(self.run_dir, "sr1")
        (root / "verl").mkdir(parents=True)
        settings = Path(self.run_dir, "settings.json")
        settings.write_text(json.dumps(self.settings), encoding="ascii")
        inside = types.SimpleNamespace(__file__=str(root / "verl" / "__init__.py"))
        outside = types.SimpleNamespace(__file__=str(Path(self.run_dir, "sr1-old", "verl", "__init__.py")))
        with mock.patch.dict(os.environ, {"DGR_SETTINGS": str(settings), "DGR_SR1_ROOT": str(root)}):
            dv.record_process(inside)
            with self.assertRaisesRegex(RuntimeError, "not from"):
                dv.record_process(outside)
        events = self.events()
        self.assertEqual([event["event"] for event in events], ["process", "process"])
        self.assertEqual(events[0]["verl_file"], os.path.realpath(inside.__file__))
        self.assertEqual(events[0]["pid"], os.getpid())

    def test_install_from_env(self):
        module = trainer_module()
        path = os.path.join(self.run_dir, "settings.json")
        Path(path).write_text(json.dumps(self.settings), encoding="ascii")
        previous = os.environ.get("DGR_SETTINGS")
        os.environ["DGR_SETTINGS"] = path
        try:
            hook = dv.install_from_env(module)
        finally:
            if previous is None:
                del os.environ["DGR_SETTINGS"]
            else:
                os.environ["DGR_SETTINGS"] = previous
        self.assertIsInstance(hook, dv.AdvantageHook)


class Responses(unittest.TestCase):
    """The optional record of whole responses (the census route of section 4.2)."""

    INFO = [[0, 1, 1] + [1, 1, 0, 0, 1] + [0] * (WIDTH - 5), [0, 1, 1] + [1, 1] + [0] * (WIDTH - 2)]

    def batch(self):
        return make_batch(["abcde", "xy"], scores_at=(0,), info_mask=self.INFO)[0]

    def expected(self, name, keys):
        return [{name: keys[0], "score": 1.0, "ids": [ord(c) for c in "abcde"], "runs": [[1, 2], [0, 2], [1, 1]]},
                {name: keys[1], "score": 0.0, "ids": [ord(c) for c in "xy"], "runs": [[1, 2]]}]

    def read(self, path):
        return [json.loads(line) for line in Path(path).read_text(encoding="ascii").splitlines()]

    def test_runs(self):
        self.assertEqual(dv.runs([1, 1, 0, 1]), [[1, 2], [0, 1], [1, 1]])
        self.assertEqual(dv.runs([]), [])

    def test_hook(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "responses.jsonl")
            hook = dv.AdvantageHook(lambda data: data, None, n_agent=1, responses_path=path)
            hook(Data(self.batch(), {"uid": [4, 9]}))
            hook(Data(self.batch(), {"uid": [5, 7]}))
            self.assertEqual(self.read(path), self.expected("uid", ["4", "9"]) + self.expected("uid", ["5", "7"]))

    def test_recorder(self):
        batch = self.batch()
        data = Data(batch, {"data_source": ["nq", "nq"], "index": [0, 1]})
        with tempfile.TemporaryDirectory() as scratch:
            for wanted in (False, True):
                recorder = dv.ValRecorder(lambda value: batch["token_level_scores"], Tokenizer(), scratch, wanted)
                recorder.begin()
                recorder(data)
                recorder(data)
                recorder.end({"val/test_score/nq": 0.5})
                self.assertEqual(os.path.exists(os.path.join(scratch, "responses_1.jsonl")), wanted)
            self.assertEqual(self.read(os.path.join(scratch, "responses_1.jsonl")),
                             self.expected("pos", [0, 1]) + self.expected("pos", [2, 3]))

    def test_installed_only_on_request(self):
        for wanted in (False, True):
            with tempfile.TemporaryDirectory() as scratch:
                settings = {"run_dir": scratch, "seed": 1, "n_agent": 5}
                if wanted:
                    settings["record_responses"] = True
                module = types.SimpleNamespace(compute_advantage=lambda data: data, RayPPOTrainer=type(
                    "T", (), {"_create_dataloader": None, "fit": None}))
                hook = dv.install(settings, module, lambda trainer: None)
                self.assertEqual(hook.responses_path, os.path.join(scratch, "responses.jsonl") if wanted else None)


if __name__ == "__main__":
    unittest.main()
