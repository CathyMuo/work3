"""rspo_diag_v1: the read-only inventory S0 and the refusals checked before anything is written."""

import argparse
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from work3 import rspo_inventory as inv
from work3.rspo_data import resolve_train


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_train(root, name, count, question="q" * 300):
    path = root / name / "train.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": i, "question": f"{question} {name} {i}", "golden_answers": ["a"]})
                            + "\n" for i in range(count)), encoding="utf-8")


def write_npy_header(path, version, shape):
    header = f"{{'descr': '<i8', 'fortran_order': False, 'shape': {shape}, }}\n".encode("latin1")
    size = struct.pack("<H" if version == 1 else "<I", len(header))
    path.write_bytes(b"\x93NUMPY" + bytes((version, 0)) + size + header)


def model_dir(root, config, chat_template=None):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", config)
    (root / "model.safetensors").write_bytes(b"weights")
    write_json(root / "tokenizer_config.json", {"chat_template": chat_template} if chat_template else {})
    write_json(root / "tokenizer.json", {})
    return root


def gpu_stub(used=(4, 4, 4, 4), apps="", visible=None, total=81559):
    def query():
        return {"gpus": "".join(f"{i}, NVIDIA H800, {total}, {value}\n" for i, value in enumerate(used)),
                "apps": apps, "uuids": "".join(f"{i}, GPU-uuid-{i}\n" for i in range(len(used))), "visible": visible}

    return query


class GpuTest(unittest.TestCase):
    def test_parsers(self):
        rows = inv.parse_gpu_csv("0, NVIDIA H800, 81559, 4\n1, NVIDIA H800, 81559, [N/A]\n\n")
        self.assertEqual(rows[0], {"index": 0, "name": "NVIDIA H800", "memory_total": 81559, "memory_used": 4})
        self.assertIsNone(rows[1]["memory_used"])
        self.assertEqual(inv.parse_apps_csv("123, 512, GPU-uuid-1\n"),
                         [{"pid": 123, "used_memory": 512, "gpu_uuid": "GPU-uuid-1"}])
        self.assertEqual(inv.parse_apps_csv(""), [])

    def test_only_visible_cards(self):
        state = inv.visible_gpu_state(gpu_stub(used=(1, 2, 3, 4, 5), visible="3,1"))
        self.assertEqual([(g["index"], g["device"]) for g in state], [(3, "3"), (1, "1")])
        state = inv.visible_gpu_state(gpu_stub(visible="GPU-uuid-2"))
        self.assertEqual([g["index"] for g in state], [2])
        self.assertEqual(len(inv.visible_gpu_state(gpu_stub(visible=None))), 4)
        self.assertEqual(len(inv.visible_gpu_state(gpu_stub(visible="0,9,1"))), 1)

    def refusals(self, run_id="rspo-diag-run1", run_dir="/nonexistent/x", dirty="", **gpu):
        with mock.patch.object(inv, "git_porcelain", lambda repo: dirty):
            return inv.pre_start_refusals(run_id, run_dir, ".", gpu_stub(**gpu))

    def test_clear_start(self):
        self.assertEqual(self.refusals(), [])
        self.assertEqual(self.refusals(used=(1024, 0, 0, 0)), [])

    def test_run_name_directory_and_worktree(self):
        for bad in ("rspo-diag-", "rspo-diag-A", "run1", "rspo-diag-" + "a" * 42, None):
            self.assertEqual(len(self.refusals(run_id=bad)), 1, bad)
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("already exists", self.refusals(run_dir=folder)[0])
        self.assertIn("not empty", self.refusals(dirty=" M x.py\n")[0])

    def test_gpu_conditions(self):
        self.assertIn("not idle", self.refusals(used=(1025, 0, 0, 0))[0])
        self.assertIn("not idle", self.refusals(apps="9, 100, GPU-uuid-3\n")[0])
        self.assertIn("3 visible GPUs", self.refusals(used=(0, 0, 0))[0])
        self.assertEqual(self.refusals(used=(0, 0, 0, 0, 5000), visible="0,1,2,3"), [])

    def test_failing_nvidia_smi(self):
        def broken():
            raise OSError("no nvidia-smi")

        with mock.patch.object(inv, "git_porcelain", lambda repo: ""):
            self.assertIn("nvidia-smi", inv.pre_start_refusals("rspo-diag-run1", "/nonexistent/y", ".", broken)[0])


class RuleTest(unittest.TestCase):
    def test_r1_counts_fields_and_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_train(root, "nq", 6)
            write_train(root, "hotpotqa", 7)
            found = inv.r1_train(resolve_train(root, [], min_unique=6))
            self.assertTrue(found["ok"])
            self.assertEqual((found["source"], found["unique_valid"]), ("flashrag", {"nq": 6, "hotpotqa": 7}))
            stats = found["stats"]["flashrag"]["nq"]
            self.assertEqual((stats["lines"], stats["fields"]["golden_answers"]), (6, 6))
            self.assertEqual(len(stats["samples"][0]["question"]), 200)
            self.assertFalse(inv.r1_train(resolve_train(root, [], min_unique=7))["ok"])

    def test_thinking_switch(self):
        self.assertEqual(inv.thinking_switch("{% if enable_thinking is false %}"), "hybrid")
        self.assertEqual(inv.thinking_switch("{{ messages }}<think>"), "non_thinking_only")

    def test_chain_settings(self):
        text = ("actor_rollout_ref.rollout.n_agent=5\n+trainer.adv_estimator=grpo\nmax_turns=4\n"
                "retriever.topk=3\nactor_rollout_ref.actor.optim.lr=1e-6\ndata.train_batch_size=512\n"
                "other_max_turns=9\nadv_estimator: 'reinforce_plus_plus'\n")
        found = inv.extract_chain_settings(text)
        pairs = {(row["key"], row["value"]) for row in found}
        self.assertEqual(pairs, {("n_agent", "5"), ("adv_estimator", "grpo"), ("max_turns", "4"),
                                 ("retriever.topk", "3"), ("optim.lr", "1e-6"), ("train_batch_size", "512"),
                                 ("adv_estimator", "reinforce_plus_plus")})
        self.assertEqual([inv.classify_algorithm(v) for v in ("grpo", "reinforce_plus_plus", "gae", "rloo", "x")],
                         ["GRPO", "REINFORCE++", "PPO", "RLOO", "x"])

    def test_r6_repository_settings_and_chain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            drzero = root / "drzero"
            (drzero / "verl").mkdir(parents=True)
            (drzero / "scripts").mkdir()
            (drzero / "scripts" / "train.sh").write_text("adv_estimator=gae\nmax_turns=2\n", encoding="utf-8")
            (drzero / "a" / "b" / "c").mkdir(parents=True)
            (drzero / "a" / "b" / "c" / "deep.yaml").write_text("n_agent: 3\n", encoding="utf-8")
            (drzero / "a" / "b" / "c" / "d").mkdir()
            (drzero / "a" / "b" / "c" / "d" / "deeper.yaml").write_text("n_agent: 4\n", encoding="utf-8")
            python = root / "python"
            python.write_text("", encoding="utf-8")
            found = inv.r6_chain(chain_pythons=[str(python), str(root / "absent")], drzero=str(drzero),
                                 searchr1_repos=(), bases=(),
                                 probe=lambda path: {"verl": "0.5", "transformers": "4.51.3"})
            repo = found["repositories"][0]
            self.assertEqual((repo["has_verl"], repo["algorithms"]), (True, ["PPO"]))
            self.assertEqual(repo["settings"]["max_turns"], {"2": ["scripts/train.sh"]})
            self.assertEqual(repo["settings"]["n_agent"], {"3": ["a/b/c/deep.yaml"]})  # deeper than 4 is skipped
            self.assertEqual(list(found["interpreters"]), [str(python)])
            self.assertEqual(found["chain"]["repo"], str(drzero))
            old = inv.r6_chain(chain_pythons=[str(python)], drzero=str(drzero), searchr1_repos=(), bases=(),
                               probe=lambda path: {"verl": "0.5", "transformers": "4.50.0"})
            self.assertEqual(old["chain"], "none")

    def test_version_comparison(self):
        for text, expected in (("4.51.0", True), ("4.52.0.dev0", True), ("5.0", True), ("4.5.1", False),
                               ("4.50.9", False), (None, False), ("", False)):
            self.assertEqual(inv.version_at_least(text, (4, 51)), expected, text)

    def test_r7_selection_order(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            names = ["z/Search-R1-nq-it-3b-GRPO-v0.3", "b/Search-R1-3B-GRPO-v0.3-b", "a/Search-R1-3B-GRPO-v0.3-a",
                     "Search-R1-3B-GRPO", "models/Search-R1-3B-PPO-v0.3"]
            for name in names:
                model_dir(workspace / name, {"model_type": "qwen2"}, "{{ x }}")
            found = inv.r7_checkpoints(workspace=str(workspace), drzero=str(workspace / "drzero"))
            self.assertEqual([Path(p).name for p in found["candidates"]],
                             ["Search-R1-3B-GRPO-v0.3-a", "Search-R1-3B-GRPO-v0.3-b",
                              "Search-R1-nq-it-3b-GRPO-v0.3", "Search-R1-3B-GRPO"])
            self.assertTrue(found["usable"])
            self.assertTrue(found["selected"].endswith("Search-R1-3B-GRPO-v0.3-a"))
            (workspace / "drzero" / "checkpoints" / "dr-zero" / "solver_iter3_hf").mkdir(parents=True)
            explicit = inv.r7_checkpoints(searchr1_ckpt=str(workspace / "z"), drzero=str(workspace / "drzero"))
            self.assertFalse(explicit["usable"])
            self.assertEqual([Path(p).name for p in explicit["dr_zero_solvers"]], ["solver_iter3_hf"])
            empty = inv.r7_checkpoints(workspace=str(workspace / "nothing"), drzero=str(workspace / "nothing"))
            self.assertEqual((empty["selected"], empty["usable"]), (None, False))

    def test_r8_priority(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("qwen3-8b", "Qwen2.5-7B", "Qwen2.5-7B-Instruct", "other"):
                model_dir(root / name, {"model_type": "qwen2"})
            found = inv.r8_backbones(root)
            self.assertEqual(found["second_backbone"], "Qwen2.5-7B")
            self.assertEqual([row["name"] for row in found["candidates"]],
                             ["Qwen2.5-7B", "Qwen2.5-7B-Instruct", "Qwen3-8B"])
            self.assertEqual(inv.r8_backbones(root / "absent")["second_backbone"], "none")

    def test_npy_header_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            for version in (1, 2, 3):
                path = Path(folder) / f"v{version}.npy"
                write_npy_header(path, version, (21015325,))
                self.assertEqual(inv.npy_shape(path), (21015325,))
            path = Path(folder) / "bad.npy"
            path.write_bytes(b"not numpy at all")
            with self.assertRaises(ValueError):
                inv.npy_shape(path)

    def test_r2_r3_r4_r5(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            corpus = root / "wiki-18.jsonl"
            corpus.write_bytes(b'{"contents": "x"}\n')
            prepare = root / "answer-prior-prepare"
            write_json(prepare / "wiki_rsi_answer_prior_prepare_summary.json",
                       {"verdict": "READY", "corpus": {"path": str(corpus.resolve()), "bytes": corpus.stat().st_size,
                                                       "range_sha256": "r" * 64}})
            write_npy_header(prepare / "offsets.npy", 1, (inv.EXPECTED_ROWS + 1,))
            r2 = inv.r2_corpus(corpus, prepare)
            self.assertTrue(r2["ok"], r2)
            write_npy_header(prepare / "offsets.npy", 1, (10,))
            self.assertFalse(inv.r2_corpus(corpus, prepare)["checks"]["offsets"])

            e5 = model_dir(root / "e5", {"model_type": "bert", "hidden_size": 768})
            r5 = inv.r5_e5(e5)
            self.assertTrue(r5["ok"])
            index = root / "index"
            rows = [inv.EXPECTED_ROWS // 2, inv.EXPECTED_ROWS - inv.EXPECTED_ROWS // 2]
            for rank, count in enumerate(rows):
                write_json(index / "e5" / f"shard-{rank}.json",
                           {"complete": True, "rows": count, "dim": 768, "model_sha256": r5["files"],
                            "corpus_range_sha256": "r" * 64, "protocol": "p", "encoder_version": 1})
                (index / "e5" / f"shard-{rank}.npy").write_bytes(b"x")
            self.assertTrue(inv.r3_shards(index, r5["files"], r2["range_sha256"])["ok"])
            self.assertFalse(inv.r3_shards(index, {"other": "model"}, "r" * 64)["ok"])
            self.assertFalse(inv.r3_shards(index, r5["files"], "s" * 64)["ok"])
            (index / "e5" / "shard-1.npy").unlink()
            with self.assertRaises(ValueError):
                inv.r3_shards(index, r5["files"], "r" * 64)

            policy = model_dir(root / "qwen", {"model_type": "qwen3", "num_hidden_layers": 36, "hidden_size": 2560},
                               "{% if enable_thinking %}{% endif %}")
            r4 = inv.r4_policy(policy)
            self.assertTrue(r4["ok"], r4)
            self.assertEqual(r4["thinking_switch"], "hybrid")
            self.assertIn("model.safetensors", r4["files"])
            (policy / "chat_template.jinja").write_text("{{ plain }}", encoding="utf-8")
            self.assertEqual(inv.r4_policy(policy)["thinking_switch"], "non_thinking_only")
            small = model_dir(root / "small", {"model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 2560})
            self.assertFalse(inv.r4_policy(small)["ok"])

    def test_r9(self):
        with tempfile.TemporaryDirectory() as folder:
            meminfo = Path(folder) / "meminfo"
            meminfo.write_text("MemTotal:  1000 kB\nMemAvailable:  600 kB\n", encoding="utf-8")
            gpus = inv.visible_gpu_state(gpu_stub())
            found_versions = {"vllm": "0.8.5.post1", "torch": "2.6", "transformers": "4.51.3", "numpy": "1",
                              "pyarrow": None}
            options = dict(run_dir=Path(folder) / "new", gpus=gpus, found_versions=found_versions,
                           free_bytes=30 * 2**30, meminfo=meminfo)
            found = inv.r9_env(**options)
            self.assertTrue(found["ok"], found)
            self.assertEqual(found["memory_kib"], {"MemTotal": 1000, "MemAvailable": 600})
            self.assertEqual([g["device"] for g in found["gpus"]], ["0", "1", "2", "3"])
            self.assertFalse(inv.r9_env(**{**options, "free_bytes": 19 * 2**30})["ok"])
            self.assertFalse(inv.r9_env(**{**options, "gpus": inv.visible_gpu_state(gpu_stub(total=40000))})["ok"])
            self.assertFalse(inv.r9_env(**{**options, "found_versions": {**found_versions, "vllm": None}})["ok"])


class RunS0Test(unittest.TestCase):
    def args(self, root):
        return argparse.Namespace(data_root=root, searchr1_train=root / "absent.parquet", corpus=root / "c",
                                  index_root=root / "i", policy=root / "p", e5=root / "e", searchr1_dir=None,
                                  searchr1_ckpt=None, chain_python=[], models_root=root / "models")

    def checks(self, **overrides):
        ok = {name: (lambda args, found, run_dir: {"ok": True}) for name in
              ("R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9")}
        return {**ok, **overrides}

    def test_passes_and_records_the_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_train(root, "nq", 12, "short")
            write_train(root, "hotpotqa", 12, "short")
            inventory, passed, reasons = inv.run_s0(self.args(root), n_per_dataset=5, min_unique=10,
                                                    checks=self.checks())
            self.assertTrue(passed, reasons)
            self.assertEqual(inventory["sample"]["counts"], {"nq": 5, "hotpotqa": 5})
            self.assertEqual(len(inventory["sample"]["keys_sha256"]), 64)
            self.assertEqual(list(inventory), [*inv.ORDER, "sample"])
            self.assertEqual(inventory["R1x"], {"available": False})
            self.assertEqual(len(inventory["R1b"]["sets"]), 7)

    def test_blocking_failures_stop_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_train(root, "nq", 12, "short")

            def raising(args, found, run_dir):
                raise FileNotFoundError("no corpus")

            inventory, passed, reasons = inv.run_s0(
                self.args(root), n_per_dataset=5, min_unique=10,
                checks=self.checks(R2=raising, R7=raising, R3=lambda *_: {"ok": False, "checks": {"rows": False}}))
            self.assertFalse(passed)
            self.assertIsNone(inventory["sample"])
            joined = " | ".join(reasons)
            for name in ("R1", "R2", "R3"):
                self.assertIn(name, joined)
            self.assertNotIn("R7", joined)  # recorded only
            self.assertIn("no corpus", inventory["R2"]["error"])

    def test_r1x_cross_check(self):
        train = {"source": "flashrag", "other": {"nq": [{"qkey": "a"}], "hotpotqa": []}}
        items = [{"dataset": "nq", "qkey": "a"}, {"dataset": "nq", "qkey": "b"}, {"dataset": "hotpotqa", "qkey": "a"}]
        found = inv.r1x_cross(items, train)
        self.assertEqual(found["found"], {"nq": 1, "hotpotqa": 0})
        self.assertAlmostEqual(found["share"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
