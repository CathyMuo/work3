"""DGR launcher: Hydra overrides of the frozen configuration (sections 1.2, 3.1, 4.6), the verl 0.1 step and warmup
arithmetic, the replacement of main_task by a Ray task that installs the hooks, the interface-probe helpers and the
upstream reference file."""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from work3 import dgr_train as dt

BASE = {"run": "train-b0-s1", "mode": "train", "run_dir": "/out/runs/train-b0-s1", "model": "/models/init",
        "train_files": "/data/train.parquet", "val_files": "/data/test.parquet", "val_batch_size": 1024,
        "steps": 150, "lr": 1e-6, "kl_coef": 0.001, "seed": 1, "retriever_url": "http://127.0.0.1:8000/retrieve"}


def overrides(**changes):
    return dict(item.split("=", 1) for item in dt.compose(dict(BASE, **changes)))


class Numbers(unittest.TestCase):
    def test_number(self):
        self.assertEqual(dt.number(1e-6), "1e-06")
        self.assertEqual(dt.number(2e-6), "2e-06")
        self.assertEqual(dt.number(0.0), "0.0")
        self.assertEqual(dt.number(1.0), "1.0")
        self.assertEqual(dt.number(0.55), "0.55")
        self.assertEqual(dt.number(128), "128")
        self.assertEqual(dt.number(True), "true")


class Compose(unittest.TestCase):
    def test_frozen_values(self):
        o = overrides()
        frozen = {"data.train_batch_size": "128", "actor_rollout_ref.rollout.n_agent": "5",
                  "actor_rollout_ref.actor.ppo_mini_batch_size": "64", "data.max_prompt_length": "4096",
                  "data.max_response_length": "500", "data.max_start_length": "2048", "data.max_obs_length": "500",
                  "max_turns": "4", "retriever.topk": "3", "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
                  "actor_rollout_ref.actor.use_kl_loss": "true", "actor_rollout_ref.actor.kl_loss_coef": "0.001",
                  "actor_rollout_ref.actor.clip_ratio": "0.2", "actor_rollout_ref.actor.entropy_coeff": "0.001",
                  "actor_rollout_ref.actor.grad_clip": "1.0", "actor_rollout_ref.actor.ppo_epochs": "1",
                  "actor_rollout_ref.actor.state_masking": "true", "actor_rollout_ref.rollout.temperature": "1",
                  "algorithm.adv_estimator": "grpo", "actor_rollout_ref.actor.optim.lr": "1e-06",
                  "do_search": "true", "trainer.test_freq": "-1", "+trainer.val_only": "false",
                  "+trainer.val_before_train": "false", "actor_rollout_ref.model.path": "/models/init",
                  "data.val_batch_size": "1024", "trainer.default_local_dir": "/out/runs/train-b0-s1/ckpt",
                  "hydra.run.dir": "/out/runs/train-b0-s1/hydra"}
        for key, value in frozen.items():
            self.assertEqual(o[key], value, key)

    def test_steps_and_warmup_as_verl_computes_them(self):
        for steps in (100, 150, 200):
            o = overrides(steps=steps)
            total = int(o["trainer.total_training_steps"])
            self.assertEqual(total, steps + 1)  # verl 0.1 runs total - 1 steps
            ratio = float(o["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"])
            self.assertEqual(int(ratio * total), 10)  # fsdp_workers: int(ratio * total_training_steps)
            self.assertEqual(o["trainer.save_freq"], str(steps))

    def test_b1_and_fallback(self):
        self.assertEqual(overrides(lr=2e-6)["actor_rollout_ref.actor.optim.lr"], "2e-06")
        o = overrides(lr=5e-7, kl_coef=0.005)
        self.assertEqual((o["actor_rollout_ref.actor.optim.lr"], o["actor_rollout_ref.actor.kl_loss_coef"]),
                         ("5e-07", "0.005"))

    def test_dry_run(self):
        o = overrides(mode="dryrun", steps=16, lr=1e-6)
        self.assertEqual(o["actor_rollout_ref.actor.optim.lr"], "0.0")
        self.assertEqual(o["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"], "0.0")
        self.assertEqual((o["trainer.total_training_steps"], o["trainer.save_freq"]), ("17", "16"))

    def test_eval(self):
        o = overrides(mode="eval", steps=0)
        self.assertEqual((o["+trainer.val_only"], o["+trainer.val_before_train"]), ("true", "true"))
        self.assertEqual(o["trainer.save_freq"], "-1")

    def test_engineering_parameters(self):
        o = overrides(engineering={"gpu_memory_utilization": 0.7, "ppo_micro_batch_size": 32})
        self.assertEqual(o["actor_rollout_ref.rollout.gpu_memory_utilization"], "0.7")
        self.assertEqual(o["actor_rollout_ref.actor.ppo_micro_batch_size"], "32")

    def test_fast_level(self):
        """The GPU workers import work3.dgr_fast only when the settings ask for a level; nothing else changes."""
        fast = dict(BASE, fast={"level": "resident", "blocks": None, "search_lock": None})
        self.assertEqual(dt.compose(fast), dt.compose(BASE) + ["actor_rollout_ref.model.external_lib=work3.dgr_fast"])

    def test_greedy_evaluation(self):
        """Section 2 of protocol v1.2: the same import for an evaluation by the official greedy path, and nothing
        else; the official validation as released imports nothing."""
        library = ["actor_rollout_ref.model.external_lib=work3.dgr_fast"]
        self.assertEqual(dt.compose(dict(BASE, greedy=True)), dt.compose(BASE) + library)
        both = dict(BASE, greedy=True, fast={"level": "resident", "blocks": None, "search_lock": None})
        self.assertEqual(dt.compose(both), dt.compose(BASE) + library)
        self.assertFalse([item for item in dt.compose(BASE) if "external_lib" in item])

    def test_validation_decoding(self):
        """The turn's batch as Search-R1's agent loop builds it carries no meta_info, so do_sample=False is lost."""
        turn = """rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })"""
        self.assertTrue(dt.validation_decoding(turn).startswith("sampled"))
        self.assertEqual(dt.validation_decoding(turn + "\nrollings_active.meta_info['do_sample'] = False"),
                         "as requested by _validate")
        self.assertEqual(dt.validation_decoding(""), "unknown")

    def test_rejections(self):
        with self.assertRaises(ValueError):
            dt.compose(dict(BASE, mode="other"))
        with self.assertRaises(ValueError):
            dt.compose(dict(BASE, steps=0))
        with self.assertRaises(ValueError):
            dt.compose(dict(BASE, run_dir="/out/with space"))

    def test_checkpoint_dir(self):
        self.assertEqual(dt.checkpoint_dir(BASE), "/out/runs/train-b0-s1/ckpt/actor/global_step_150")


class RemoteTask:
    def __init__(self, function, options=None):
        self._function, self._default_options = function, options or {}

    def remote(self, *args, **kwargs):
        return self._function(*args, **kwargs)


class Ray:
    def __init__(self):
        self.calls = []

    def remote(self, *args, **kwargs):
        if args and callable(args[0]) and not kwargs:
            self.calls.append(None)
            return RemoteTask(args[0])
        self.calls.append(kwargs)
        return lambda function: RemoteTask(function, kwargs)


class Entry(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(dt.entry_kind(types.SimpleNamespace(main_task=RemoteTask(len))), "remote_function")
        self.assertEqual(dt.entry_kind(types.SimpleNamespace(main_task=len)), "plain_function")
        self.assertEqual(dt.entry_kind(types.SimpleNamespace(TaskRunner=RemoteTask)), "actor_class")
        self.assertIsNone(dt.entry_kind(types.SimpleNamespace()))

    def test_patch_keeps_options(self):
        entry = types.SimpleNamespace(main_task=RemoteTask(len, {"num_cpus": 1, "name": "x"}))
        ray = Ray()
        self.assertEqual(dt.patch_entry(entry, ray), "remote_function")
        self.assertEqual(ray.calls, [{"num_cpus": 1}])
        self.assertIs(entry.main_task._function, dt.dgr_task)
        with self.assertRaises(RuntimeError):
            dt.patch_entry(types.SimpleNamespace(main_task=len), Ray())

    def test_task_installs_then_runs_the_original_body(self):
        order = []
        original = RemoteTask(lambda config: order.append(("body", config)) or "done")
        module = types.ModuleType(dt.ENTRY_MODULE)
        module.main_task = original
        saved_module, saved_installer = sys.modules.get(dt.ENTRY_MODULE), dt.INSTALLER
        sys.modules[dt.ENTRY_MODULE] = module
        dt.INSTALLER = lambda: order.append(("install",))
        try:
            dt.patch_entry(module, Ray())
            # dgr_task resolves the body through the module's (now patched) main_task: it must reach the original.
            module.main_task = original
            self.assertEqual(dt.dgr_task({"x": 1}), "done")
        finally:
            dt.INSTALLER = saved_installer
            if saved_module is None:
                del sys.modules[dt.ENTRY_MODULE]
            else:
                sys.modules[dt.ENTRY_MODULE] = saved_module
        self.assertEqual(order, [("install",), ("body", {"x": 1})])


class Run(unittest.TestCase):
    """run() with stand-ins of ray and main_ppo: what the trainer process gets in its environment."""

    def test_environment_of_the_trainer(self):
        seen = self.start(BASE)
        self.assertEqual((seen["INIT_GLOBAL_STEP"], seen["driver"], seen["DGR_SR1_ROOT"]), ("0", None, "/sr1"))
        self.assertEqual(seen["argv"], len(dt.compose(BASE)) + 1)
        self.assertEqual(seen["options"], {})

    def test_processes_side_by_side_do_not_share_a_ray_instance(self):
        seen = self.start(dict(BASE, fast={"level": "resident", "blocks": 19057}))
        self.assertEqual(seen["options"], {"address": "local"})

    def start(self, settings):
        seen = {}
        ray = types.ModuleType("ray")
        ray.is_initialized = lambda: False
        ray.init = lambda runtime_env, **options: seen.update(
            runtime_env["env_vars"], driver=os.environ.get("INIT_GLOBAL_STEP"), options=options)
        ray.shutdown = lambda: None
        ray.remote = Ray().remote
        entry = types.ModuleType(dt.ENTRY_MODULE)
        entry.__file__ = "/sr1/verl/trainer/main_ppo.py"
        entry.main_task = RemoteTask(len)
        entry.main = lambda: seen.update(argv=len(sys.argv))
        with tempfile.TemporaryDirectory() as scratch, \
                mock.patch.dict(sys.modules, {"ray": ray, dt.ENTRY_MODULE: entry}), \
                mock.patch.object(sys, "argv", ["x"]), \
                mock.patch.dict(os.environ, {"INIT_GLOBAL_STEP": "250", "DGR_SR1_ROOT": "/sr1"}), \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(scratch) / "settings.json"
            path.write_text(json.dumps(settings), encoding="ascii")
            self.assertEqual(dt.run(str(path)), 0)
        return seen


class Probe(unittest.TestCase):
    def test_flat_contains(self):
        source = "        batch = compute_advantage(batch,\n                                  adv_estimator=x)"
        self.assertTrue(dt._contains(source, "batch = compute_advantage(batch,"))
        self.assertFalse(dt._contains(source, "batch = compute_advantage(data,"))

    def test_blob_sha1_is_git_blob_id(self):
        self.assertEqual(dt.blob_sha1(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        self.assertEqual(dt.blob_sha1(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")

    def test_compare_blobs(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "a.py").write_bytes(b"x\n")
            (root / "b.py").write_bytes(b"changed\n")
            reference = root / "ref.json"
            reference.write_text(json.dumps({"commit": "c" * 40, "key_files": ["a.py", "b.py", "c.py"], "files": {
                "a.py": {"blob": dt.blob_sha1(b"x\n")}, "b.py": {"blob": dt.blob_sha1(b"y\n")},
                "c.py": {"blob": "0" * 40}}}), encoding="ascii")
            out = dt.compare_blobs(root, reference)
        self.assertEqual((out["same"], out["differ"], out["missing"]), (["a.py"], ["b.py"], ["c.py"]))
        self.assertEqual((out["unreviewed"], out["reviewed"]), (["b.py"], False))

    def test_reviewed_tree(self):
        """Every reference file counts, not only the key files; a changed file passes at its reviewed content only."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "plain.py").write_bytes(b"x\n")
            (root / "guarded.py").write_bytes(b"reviewed\n")
            reference = root / "ref.json"
            reference.write_text(json.dumps({"commit": "c" * 40, "key_files": [], "files": {
                "plain.py": {"blob": dt.blob_sha1(b"x\n")}, "guarded.py": {"blob": dt.blob_sha1(b"upstream\n")}}}),
                encoding="ascii")
            reviewed = {"guarded.py": dt.blob_sha1(b"reviewed\n")}

            def state():
                out = dt.compare_blobs(root, reference, reviewed)
                return out["reviewed"], out["unreviewed"], out["missing"]

            self.assertEqual(state(), (True, [], []))
            (root / "guarded.py").write_bytes(b"edited again\n")
            self.assertEqual(state(), (False, ["guarded.py"], []))
            (root / "guarded.py").write_bytes(b"upstream\n")
            self.assertEqual(state(), (False, ["guarded.py"], []))
            (root / "guarded.py").write_bytes(b"reviewed\n")
            (root / "plain.py").unlink()
            self.assertEqual(state(), (False, [], ["plain.py"]))

    def test_reviewed_blobs(self):
        reference = json.loads(dt.REFERENCE.read_text(encoding="ascii"))
        self.assertEqual(sorted(dt.REVIEWED_BLOBS), [
            "verl/trainer/main_ppo.py", "verl/trainer/ppo/ray_trainer.py", "verl/utils/torch_functional.py",
            "verl/workers/actor/dp_actor.py"])
        for path, blob in dt.REVIEWED_BLOBS.items():
            self.assertRegex(blob, r"^[0-9a-f]{40}$")
            self.assertNotEqual(blob, reference["files"][path]["blob"])

    def test_reference_file(self):
        data = dt.REFERENCE.read_bytes()
        data.decode("ascii")
        reference = json.loads(data)
        self.assertRegex(reference["commit"], r"^[0-9a-f]{40}$")
        self.assertTrue(set(reference["key_files"]) <= set(reference["files"]))
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{40}", item["blob"]) for item in reference["files"].values()))
        for path in ("verl/trainer/main_ppo.py", "verl/trainer/ppo/ray_trainer.py", "verl/workers/fsdp_workers.py",
                     "verl/utils/dataset/rl_dataset.py", "search_r1/llm_agent/generation.py"):
            self.assertIn(path, reference["key_files"])

    def test_required_keys_cover_the_overrides(self):
        keys = {item.split("=", 1)[0] for item in dt.compose(BASE)}
        plain = {key for key in keys if not key.startswith(("+", "hydra."))}
        self.assertTrue(set(dt.REQUIRED_KEYS) <= plain)


if __name__ == "__main__":
    unittest.main()
