import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import NAMES, make_vocab  # noqa: E402

from work3 import kr_data, kr_run, kr_stages  # noqa: E402

VOCAB = make_vocab()[0]
SCRIPT = """#!/usr/bin/env bash
batch=256
TOOL_CONFIG="/patched/search_tool_config.yaml"
python -m verl.trainer.main_ppo \\
    data.train_batch_size=$batch \\
    data.train_files=./data/train.parquet \\
    data.val_files=./data/test.parquet \\
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$TOOL_CONFIG \\
    trainer.save_freq=10 \\
    trainer.max_actor_ckpt_to_keep=2 \\
    custom_reward_function.path=verl/custom_reward/reward_function.py \\
    custom_reward_function.name=compute_score \\
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8
"""
CONFIG = "tools:\n  - class_name: verl.tools.search_tool.SearchTool\n    config:\n      url: http://127.0.0.1:8200/retrieve\n"


def make_ctx(directory):
    root = Path(directory) / "kr-h1-t"
    for sub in ("stages", "logs", "g1", "g2"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    script, config = Path(directory) / "iter1_solver.sh", Path(directory) / "search_tool_config.yaml"
    script.write_text(SCRIPT)
    config.write_text(CONFIG)
    inputs = {"run": "kr-h1-t", "head": "abc", "fingerprint": "f" * 64, "env": {"KR_CKPT_ROOT": str(Path(directory) / "ck"),
              "DRZERO_DIR": "/d"}, "template": {"script": str(script), "tool_config": str(config),
                                                "train_batch_size": 256, "values": kr_data.setting_values(SCRIPT)}}
    kr_run.write_atomic(root / "inputs.json", json.dumps(inputs))
    return kr_run.Ctx(root, argparse.Namespace())


class ArmScriptTest(unittest.TestCase):
    def test_arm_scripts_differ_only_where_the_protocol_allows(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx, checks = make_ctx(directory), {}
            kr_stages.write_arm_scripts(ctx, checks)
            self.assertTrue(checks["config_diff"]["ok"], checks)
            texts = {arm: ctx.path("g2", "scripts", f"{arm}.sh").read_text() for arm in kr_stages.ARMS}
            extras = {arm: json.loads(ctx.path("g2", "scripts", f"{arm}.json").read_text()) for arm in texts}
            for arm, text in texts.items():
                self.assertEqual(text.count("data.train_files="), 1)
                self.assertIn(f"/g2/data/{ {'grpo': 'grpo', 'kr': 'kr', 'ra': 'ra'}[arm] }.parquet", text)
                self.assertIn('TOOL_CONFIG="', text)
                self.assertIn("search_tool_config_lens.yaml", text)
                self.assertNotIn("/patched/search_tool_config.yaml", text)
                self.assertEqual(sorted(item.split("=")[0] for item in extras[arm]["extra"]),
                                 ["trainer.default_local_dir", "trainer.experiment_name"])
                self.assertIn("trainer.save_freq=10", text)
            self.assertIn("custom_reward_function.path=verl/custom_reward/reward_function.py", texts["grpo"])
            self.assertIn("custom_reward_function.path=", texts["ra"])
            self.assertNotIn("verl/custom_reward/reward_function.py", texts["ra"])
            self.assertIn("custom_reward_function.name=compute_score_ra", texts["ra"])
            self.assertEqual(ctx.inputs["upstream_tool"], "verl.tools.search_tool:SearchTool")
            lens = ctx.path("g2", "data", "search_tool_config_lens.yaml").read_text()
            self.assertIn("class_name: work3.kr_tool.LensSearchTool", lens)
            self.assertIn("url: http://127.0.0.1:8200/retrieve", lens)
            self.assertEqual(kr_data.config_diff((texts["grpo"], extras["grpo"]["extra"]),
                                                 (texts["kr"], extras["kr"]["extra"]), kr_stages.ALLOWED_DIFF), [])

    def test_a_template_that_names_two_tool_classes_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(directory)
            Path(ctx.inputs["template"]["tool_config"]).write_text(CONFIG + "  - class_name: other.Tool\n")
            with self.assertRaises(kr_data.DataError):
                kr_stages.write_arm_scripts(ctx, {})

    def test_without_a_tool_config_variable_the_path_becomes_an_override(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(directory)
            text = SCRIPT.replace('TOOL_CONFIG="/patched/search_tool_config.yaml"\n', "").replace(
                "tool_config_path=$TOOL_CONFIG", "tool_config_path=/patched/search_tool_config.yaml")
            Path(ctx.inputs["template"]["script"]).write_text(text)
            kr_stages.write_arm_scripts(ctx, {})
            self.assertIn("search_tool_config_lens.yaml", ctx.path("g2", "scripts", "kr.sh").read_text())


class LensCheckTest(unittest.TestCase):
    def test_a_good_vocabulary_passes_every_check(self):
        items = [{"item": f"nq:{i}", "question": f"where was {NAMES[i]} born?", "golden": [NAMES[i + 1], "Mr " + NAMES[i]]}
                 for i in range(10)]
        passages = [f'"{name}"\n{name} met {NAMES[(i + 3) % len(NAMES)]} in 1999.' for i, name in enumerate(NAMES)]
        problems = kr_stages.lenscheck(VOCAB, items, passages)
        self.assertEqual(problems, {"bijection": [], "render": [], "roundtrip": [], "identity": []})

    def test_a_broken_bijection_is_reported(self):
        vocab = make_vocab()[0]
        vocab.fic_words[0] = vocab.fic_words[1]
        problems = kr_stages.lenscheck(vocab, [], [])
        self.assertTrue(problems["bijection"])

    def test_a_question_that_contains_a_fictional_word_breaks_the_round_trip(self):
        word = VOCAB.fic_words[0]  # a pseudo-word is in no corpus text, but a question could contain it
        items = [{"item": "nq:1", "question": f"is {word.capitalize()} a name?", "golden": ["x"]}]
        self.assertTrue(kr_stages.lenscheck(VOCAB, items, [])["roundtrip"])


class ModelAndProgressTest(unittest.TestCase):
    def test_model_completeness_and_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Qwen3-32B", "SearchR1-v0.3-3B-grpo", "SearchR1-qwen2.5-3b-it-em-grpo", "other"):
                (root / name).mkdir()
                (root / name / "config.json").write_text("{}")
                (root / name / "tokenizer_config.json").write_text("{}")
                (root / name / "model.safetensors").write_bytes(b"x")
            self.assertTrue(kr_stages.model_complete(root / "Qwen3-32B"))
            (root / "other" / "model.safetensors").unlink()
            self.assertFalse(kr_stages.model_complete(root / "other"))
            self.assertFalse(kr_stages.model_complete(None))
            self.assertEqual(Path(kr_stages.find_model(None, "T", [root])).name, "Qwen3-32B")
            self.assertEqual(Path(kr_stages.find_model(None, "A1", [root])).name, "SearchR1-v0.3-3B-grpo")
            self.assertEqual(Path(kr_stages.find_model(None, "A2", [root])).name, "SearchR1-qwen2.5-3b-it-em-grpo")
            self.assertIsNone(kr_stages.find_model(None, "A3", [root]))
            self.assertEqual(kr_stages.find_model(str(root / "other"), "A4", ()), str((root / "other").resolve()))

    def test_progress_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = make_ctx(directory)
            self.assertEqual(kr_stages.stage_progress(ctx, "S0"), "")
            ckpt = Path(directory) / "ck" / "grpo"
            (ckpt / "global_step_10").mkdir(parents=True)
            (ckpt / "global_step_20").mkdir()
            kr_run.write_atomic(ctx.path("g2", "scripts", "grpo.json"), json.dumps({"ckpt": str(ckpt), "extra": []}))
            self.assertEqual(kr_stages.stage_progress(ctx, "TRAIN_GRPO_50"), "step 20/50")
            self.assertEqual(kr_stages.stage_progress(ctx, "TRAIN_GRPO_100"), "step 20/100")

    def test_code_fingerprint_changes_with_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.py").write_text("one")
            first, digests = kr_stages.code_fingerprint(root, ("a.py", "missing.py"))
            (root / "a.py").write_text("two")
            second, _ = kr_stages.code_fingerprint(root, ("a.py", "missing.py"))
            self.assertNotEqual(first, second)
            self.assertEqual(list(digests), ["a.py"])


if __name__ == "__main__":
    unittest.main()


class ImportTest(unittest.TestCase):
    def test_no_module_imports_a_third_party_library_at_import_time(self):
        import importlib
        import subprocess

        code = ("import sys\n" + "".join(f"import work3.{name}\n" for name in (
            "kr_lens", "kr_vocab", "kr_g1", "kr_score", "kr_analysis", "kr_data", "kr_tool", "kr_reward", "kr_eval",
            "kr_run", "kr_stages")) + "bad = [m for m in ('torch', 'vllm', 'transformers', 'numpy', 'pyarrow', 'sglang',"
            " 'verl', 'httpx') if m in sys.modules]\nprint(bad)\n")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parents[1]))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")
        self.assertTrue(importlib.util.find_spec("work3.kr_run"))

    def test_worker_command_lines_require_a_plan_and_a_rank(self):
        from work3 import kr_g1, kr_score

        for module in (kr_g1, kr_score):
            with self.assertRaises(SystemExit):
                module.main(["worker"])
