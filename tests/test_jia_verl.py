"""jia_test_v1 section 3.4: the advantage wrapper on stand-ins of DataProto, the tokenizer and verl's trainer module
(arm A passes verl's result through, arm B's key extraction, uid grouping and mask broadcast), the two ways of
installing it in the trainer's process (a Ray task and a Ray actor, plus the plain variants), the ASCII step log,
and the parsing of the GRPO script."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

from work3 import jia_train, jia_verl
from work3.jia_votes import grpo_advantages, mixed_credits, normalise


class Tensor:
    """The two tensor operations the wrapper uses: tolist() and new_tensor()."""

    def __init__(self, data):
        self.data = data

    def tolist(self):
        return [list(row) for row in self.data]

    def new_tensor(self, data):
        return Tensor(data)


class Tokenizer:
    def batch_decode(self, rows, skip_special_tokens=True):
        return ["".join(chr(token) for token in row) for row in rows]


def encode(text):
    return [ord(character) for character in text]


def make_data(answers, scores, uids, width=40, prompts=None):
    """A batch: responses right-padded with zeros under the mask, prompts left-padded."""
    responses, masks = [], []
    for answer in answers:
        ids = encode(f"<answer>{answer}</answer>" if answer is not None else "no tags")[:width]
        responses.append(ids + [0] * (width - len(ids)))
        masks.append([1] * len(ids) + [0] * (width - len(ids)))
    prompts = prompts or [encode(f"Q{uid}") for uid in uids]
    prompt_width = max(len(row) for row in prompts)
    prompt_rows = [[0] * (prompt_width - len(row)) + row for row in prompts]
    attention = [[0] * (prompt_width - len(row)) + [1] * len(row) + mask for row, mask in zip(prompts, masks)]
    rewards = [[0.0] * (width - 1) + [float(score)] for score in scores]
    batch = {"responses": Tensor(responses), "attention_mask": Tensor(attention), "prompts": Tensor(prompt_rows),
             "token_level_rewards": Tensor(rewards), "token_level_scores": Tensor(rewards)}
    return types.SimpleNamespace(batch=batch, non_tensor_batch={"uid": list(uids)})


def fake_compute_advantage(data, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    """verl's grpo outcome advantage, as the stand-in of the original function."""
    batch = data.batch
    width = len(batch["responses"].tolist()[0])
    mask = [row[-width:] for row in batch["attention_mask"].tolist()]
    scores = [sum(row) for row in batch["token_level_rewards"].tolist()]
    uids = data.non_tensor_batch["uid"]
    values = [0.0] * len(scores)
    for indices in jia_verl.group_indices(uids).values():
        for index, value in zip(indices, grpo_advantages([scores[i] for i in indices])):
            values[index] = value
    advantages = Tensor([[value * keep for keep in row] for value, row in zip(values, mask)])
    batch["advantages"], batch["returns"] = advantages, advantages
    return data


ANSWERS = ["Paris", "paris", "Lyon", "Lyon", "Lyon", None, "Nice", "the Paris", "Rome", "Rome", "Milan", "Milan"]
SCORES = [1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
UIDS = ["u1"] * 8 + ["u2"] * 4


class Wrapper(unittest.TestCase):
    def module(self):
        return types.SimpleNamespace(compute_advantage=fake_compute_advantage)

    def test_arm_a_passes_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            module = self.module()
            log = Path(tmp) / "log.txt"
            wrapper = jia_verl.install("grpo", Tokenizer(), str(log), module=module)
            self.assertIs(jia_verl.install("grpo", Tokenizer(), str(log), module=module), wrapper)
            data = make_data(ANSWERS, SCORES, UIDS)
            reference = fake_compute_advantage(make_data(ANSWERS, SCORES, UIDS), "grpo").batch["advantages"].tolist()
            out = module.compute_advantage(data, "grpo")
            self.assertIs(out, data)
            self.assertEqual(out.batch["advantages"].tolist(), reference)
            line = log.read_bytes()
            self.assertTrue(line.isascii())
            row = json.loads(line)
            self.assertEqual((row["step"], row["groups"], row["samples"], row["questions"]), (1, 2, 12, 2))
            self.assertTrue(row["grpo_check"] and row["adv_finite"])
            self.assertLess(row["grpo_max_abs_diff"], 1e-9)
            self.assertEqual(row["grpo_signal_groups"], 2)

    def test_arm_b_replaces_with_mixed_credit(self):
        module = self.module()
        jia_verl.install("majority", Tokenizer(), None, module=module)
        out = module.compute_advantage(make_data(ANSWERS, SCORES, UIDS), adv_estimator="grpo")
        found = out.batch["advantages"].tolist()
        self.assertIs(out.batch["returns"], out.batch["advantages"])
        keys = ["paris", "paris", "lyon", "lyon", "lyon", None, "nice", "paris"]
        expected = normalise(mixed_credits(keys, {"paris"}))
        mask = make_data(ANSWERS, SCORES, UIDS).batch["attention_mask"].tolist()
        for index in range(8):
            width = len(found[index])
            row_mask = mask[index][-width:]
            self.assertEqual(found[index], [expected[index] * keep for keep in row_mask])
        group_two = normalise(mixed_credits(["rome", "rome", "milan", "milan"], {"rome"}))
        for index in range(8, 12):
            self.assertEqual(found[index], [group_two[index - 8] * keep for keep in mask[index][-len(found[index]):]])
        tied = normalise(mixed_credits(["rome"] * 4, {"rome"}))
        self.assertEqual(tied, [0.0] * 4)  # all four share the key: no majority signal

    def test_arm_b_follows_verls_own_mask(self):
        def masked_grpo(data, adv_estimator):
            data = fake_compute_advantage(data, adv_estimator)
            rows = [[0.0] * 3 + row[3:] for row in data.batch["advantages"].tolist()]  # e.g. an info mask
            data.batch["advantages"] = data.batch["returns"] = Tensor(rows)
            return data

        with tempfile.TemporaryDirectory() as tmp:
            module = types.SimpleNamespace(compute_advantage=masked_grpo)
            log = Path(tmp) / "log.txt"
            jia_verl.install("majority", Tokenizer(), str(log), module=module)
            reference = masked_grpo(make_data(ANSWERS, SCORES, UIDS), "grpo").batch["advantages"].tolist()
            found = module.compute_advantage(make_data(ANSWERS, SCORES, UIDS), "grpo").batch["advantages"].tolist()
            for mine, theirs in zip(found, reference):
                self.assertEqual([value != 0 for value in mine], [value != 0 for value in theirs])
            row = json.loads(log.read_text())
            self.assertTrue(row["grpo_check"])
            self.assertEqual(row["mask_differs"], 12)

    def test_broadcast_masks(self):
        masks, differs = jia_verl.broadcast_masks([[0.0, 0.5, 0.5, 0.0], [0.0] * 4], [[1, 1, 1, 0], [1, 1, 0, 0]])
        self.assertEqual(masks, [[0, 1, 1, 0], [1, 1, 0, 0]])
        self.assertEqual(differs, 1)

    def test_keys_and_grouping(self):
        step = jia_verl.read_step(make_data(ANSWERS, SCORES, UIDS), Tokenizer())
        self.assertEqual(step["keys"][:8], ["paris", "paris", "lyon", "lyon", "lyon", None, "nice", "paris"])
        self.assertEqual(list(jia_verl.group_indices(step["uids"]).values()), [list(range(8)), list(range(8, 12))])
        grpo, majority, stats = jia_verl.compute(step["uids"], step["keys"], step["rewards"], step["scores"])
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["key_mismatch"], 0)
        self.assertGreaterEqual(stats["sign_flips"], 0)
        _, _, broken = jia_verl.compute(["u"] * 3, ["x", "x", None], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
        self.assertEqual(broken["key_mismatch"], 2)  # a right sample without a key, a wrong one with a right key

    def test_same_questions_hash_independent_of_order(self):
        first, count = jia_verl.questions_sha256([[1, 2], [3], [1, 2]])
        second, _ = jia_verl.questions_sha256([[3], [1, 2]])
        self.assertEqual((first, count), (second, 2))

    def test_refuses_other_estimators(self):
        module = self.module()
        jia_verl.install("majority", Tokenizer(), None, module=module)
        with self.assertRaises(ValueError):
            module.compute_advantage(make_data(ANSWERS, SCORES, UIDS), "gae")
        with self.assertRaises(ValueError):
            jia_verl.install("pass_at_k", Tokenizer(), None, module=self.module())

    def test_install_from_env(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            saved = dict(os.environ)
            try:
                os.environ.update(JIA_OBJECTIVE="majority", JIA_TOKENIZER="tok", JIA_LOG=str(Path(tmp) / "l.txt"),
                                  JIA_EPSILON="1e-06", JIA_UNBIASED="1", JIA_START_STEP="50")
                wrapper = jia_verl.install_from_env(module=module, load_tokenizer=lambda path: Tokenizer())
            finally:
                os.environ.clear()
                os.environ.update(saved)
            self.assertEqual((wrapper.objective, wrapper.step), ("majority", 50))
            module.compute_advantage(make_data(ANSWERS, SCORES, UIDS), "grpo")
            self.assertEqual(json.loads((Path(tmp) / "l.txt").read_text())["step"], 51)


class FakeRemoteFunction:
    def __init__(self, function, **options):
        self._function, self._default_options = function, options

    def remote(self, *args):
        return self._function(*args)


class FakeActorClass:
    def __init__(self, cls):
        self.__ray_metadata__ = types.SimpleNamespace(modified_class=type("Modified", (cls,),
                                                                          {"__ray_actor_class__": cls}))

    def remote(self):
        return self


class FakeRay:
    def remote(self, *args, **options):
        if args and not options:
            return FakeRemoteFunction(args[0])

        def decorate(target):
            return FakeActorClass(target) if isinstance(target, type) else FakeRemoteFunction(target, **options)

        return decorate


class Processes(unittest.TestCase):
    """The worker side is simulated by restoring the entry module's original attribute (a fresh import in Ray)."""

    def setUp(self):
        self.saved_modules = {name: sys.modules.get(name) for name in (jia_train.ENTRY_MODULE, jia_verl.TRAINER_MODULE)}
        self.trainer = types.ModuleType(jia_verl.TRAINER_MODULE)
        self.trainer.compute_advantage = fake_compute_advantage
        sys.modules[jia_verl.TRAINER_MODULE] = self.trainer
        self.entry = types.ModuleType(jia_train.ENTRY_MODULE)
        sys.modules[jia_train.ENTRY_MODULE] = self.entry
        self.saved_env = dict(os.environ)
        os.environ.update(JIA_OBJECTIVE="majority", JIA_TOKENIZER="tok", JIA_LOG="", JIA_START_STEP="0")
        jia_train.TOKENIZER_LOADER = lambda path: Tokenizer()
        self.seen = []

    def tearDown(self):
        for name, module in self.saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        os.environ.clear()
        os.environ.update(self.saved_env)
        jia_train.TOKENIZER_LOADER = None

    def body(self, config):
        self.seen.append(isinstance(sys.modules[jia_verl.TRAINER_MODULE].compute_advantage, jia_verl.Wrapper))
        return config

    def test_remote_function(self):
        original = FakeRemoteFunction(self.body, num_cpus=1)
        self.entry.main_task = original
        self.assertEqual(jia_train.patch_entry(self.entry, FakeRay()), "remote_function")
        self.assertIs(self.entry.main_task._function, jia_train.jia_task)
        self.assertEqual(self.entry.main_task._default_options, {"num_cpus": 1})
        self.entry.main_task = original  # the worker imports the unpatched module
        self.assertEqual(jia_train.jia_task("cfg"), "cfg")
        self.assertEqual(self.seen, [True])
        self.entry.main_task = FakeRemoteFunction(lambda config, compute_score=None: (config, compute_score))
        self.assertEqual(jia_train.jia_task("cfg", "score"), ("cfg", "score"))  # later verl passes two arguments

    def test_actor_class(self):
        test = self

        class TaskRunner:
            def run(self, config):
                return test.body(config)

        self.entry.TaskRunner = FakeActorClass(TaskRunner)
        original = self.entry.TaskRunner
        self.assertEqual(jia_train.patch_entry(self.entry, FakeRay()), "actor_class")
        self.assertIsInstance(self.entry.TaskRunner, FakeActorClass)
        self.entry.TaskRunner = original
        self.assertEqual(jia_train.JiaRunner().run("cfg"), "cfg")
        self.assertEqual(self.seen, [True])

    def test_plain_class_and_function(self):
        test = self

        class TaskRunner:
            def run(self, config):
                return test.body(config)

        self.entry.TaskRunner = TaskRunner
        self.assertEqual(jia_train.patch_entry(self.entry, FakeRay()), "plain_class")
        self.assertIs(self.entry.TaskRunner, jia_train.JiaRunner)
        self.entry.TaskRunner = TaskRunner
        self.assertEqual(jia_train.JiaRunner().run("cfg"), "cfg")
        entry = types.ModuleType("plain")
        entry.main_task = self.body
        self.trainer.compute_advantage = fake_compute_advantage
        self.assertEqual(jia_train.patch_entry(entry, FakeRay()), "plain_function")
        self.assertIsInstance(self.trainer.compute_advantage, jia_verl.Wrapper)
        self.assertEqual(jia_train.entry_kind(types.ModuleType("none")), None)


SCRIPT = """export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DATA_DIR='data/nq_search'
export BASE_MODEL='Qwen/Qwen2.5-3B'
export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-3b-em
export VLLM_ATTENTION_BACKEND=XFORMERS # vllm + qwen2-7b with flash_attn has some issues

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \\
    data.train_files=$DATA_DIR/train.parquet \\
    algorithm.adv_estimator=grpo \\
    trainer.logger=['wandb'] \\
    +trainer.val_before_train=false \\
    trainer.default_local_dir=verl_checkpoints/$EXPERIMENT_NAME \\
    retriever.url="http://127.0.0.1:8000/retrieve" \\
    max_turns=4 \\
    2>&1 | tee $EXPERIMENT_NAME.log
"""


class Script(unittest.TestCase):
    def test_parse_and_resolve(self):
        parsed = jia_train.parse_script(SCRIPT)
        self.assertTrue(parsed["found"])
        found = dict(parsed["overrides"])
        self.assertEqual(found["algorithm.adv_estimator"], "grpo")
        self.assertEqual(found["+trainer.val_before_train"], "false")
        self.assertEqual(found["trainer.logger"], "[wandb]")
        self.assertEqual(found["retriever.url"], "http://127.0.0.1:8000/retrieve")
        self.assertEqual(parsed["assignments"]["VLLM_ATTENTION_BACKEND"], "XFORMERS")
        self.assertEqual(jia_train.resolve(found["data.train_files"], parsed["assignments"]),
                         "data/nq_search/train.parquet")
        self.assertIsNone(jia_train.resolve("$MISSING/x", parsed["assignments"]))
        self.assertNotIn("2>&1", found)

    def test_plain_class_resolution(self):
        class Base:
            pass

        self.assertIs(jia_train.plain_class(FakeActorClass(Base)), Base)
        self.assertIs(jia_train.plain_class(Base), Base)
        with self.assertRaises(TypeError):
            jia_train.plain_class(object())


if __name__ == "__main__":
    unittest.main()
