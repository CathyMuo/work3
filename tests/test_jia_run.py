"""jia_test_v1 run machinery (section 3.5 and the stages of 3.3 and 3.4): stage markers, chunk resume, refusals (G1
after a G0 that did not pass), the ASCII bundle and its size, the trainer plan and the Hydra overrides of G1, the smoke
and training checks, checkpoints, the code fingerprint's import closure, Python 3.9 grammar of the modules that run in
the Search-R1 environment, and the self-test."""

import ast
import json
import os
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

from work3 import jia_diag
from work3.jia_g0 import Sizes
from work3.jia_selftest import SETTINGS, SIZES, FakeEnv, fake_facts, selftest
from work3.jia_votes import jia_seed
from work3.mv_core import EXIT_INPUTS, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, REPO, Refused
from work3.rspo_bundle import PART_MAX, parse

SEARCHR1_SIDE = ("work3/jia_votes.py", "work3/jia_verl.py", "work3/jia_train.py", "work3/mv_votes.py",
                 "work3/rspo_text.py", "work3/answer_prior_text.py", "work3/p0_launch.py")


class Runs(unittest.TestCase):
    def args(self, **extra):
        return {"settings": dict(SETTINGS), **extra}

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv("pass")
            with self.assertRaises(Refused):
                jia_diag.execute("g0", "jia-g1-wrong-kind", self.args(), env, SIZES, root=tmp)
            with self.assertRaises(Refused):
                jia_diag.execute("g0", "jia-g0-Bad_Name", self.args(), env, SIZES, root=tmp)
            line, code = jia_diag.execute("g0", "jia-g0-one", self.args(), env, SIZES, root=tmp)
            self.assertEqual((line["verdict"], code), ("PASS_G0", EXIT_OK))
            with self.assertRaises(Refused):
                jia_diag.execute("g0", "jia-g0-one", self.args(), env, SIZES, root=tmp)
            with self.assertRaises(Refused):
                jia_diag.execute("g0", "jia-g0-none", self.args(), env, SIZES, resume=True, root=tmp)
            with self.assertRaises(Refused) as caught:  # jia_test_v2 freezes G0 only
                jia_diag.execute("g1", "jia-g1-frozen", self.args(g0_run="jia-g0-one"), env, SIZES, root=tmp)
            self.assertIn("G1_NOT_FROZEN", str(caught.exception))
            self.assertFalse((Path(tmp) / "jia-g1-frozen").exists())
            with self.assertRaises(Refused) as caught:
                jia_diag.execute("g1", "jia-g1-orphan", self.args(g0_run="jia-g0-missing"), env, SIZES, root=tmp,
                                 allow_g1=True)
            self.assertIn("G0_NOT_PASSED", str(caught.exception))
            self.assertFalse((Path(tmp) / "jia-g1-orphan").exists())
            self.assertFalse(jia_diag.G1_FROZEN)

    def test_busy_gpus_refuse_before_writing(self):
        class Busy(FakeEnv):
            def gpu_refusals(self):
                return ["GPU 0 busy"]

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Refused):
                jia_diag.execute("g0", "jia-g0-busy", self.args(), Busy("pass"), SIZES, root=tmp)
            self.assertFalse((Path(tmp) / "jia-g0-busy").exists())

    def test_resume_after_crash_and_code_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, code = jia_diag.execute("g0", "jia-g0-crash", self.args(), FakeEnv("pass", crash_after=1), SIZES,
                                           root=tmp)
            self.assertEqual((first["verdict"], code), ("INCOMPLETE", EXIT_STOPPED))
            directory = Path(tmp) / "jia-g0-crash"
            self.assertTrue((directory / "FAILED_G0_TRAINDIST.txt").is_file())
            self.assertTrue((directory / "return_bundle.txt").is_file())
            inputs = directory / "inputs.json"
            saved = inputs.read_text(encoding="utf-8")
            data = json.loads(saved)
            data["fingerprint"] = "0" * 64
            inputs.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(Refused) as caught:
                jia_diag.execute("g0", "jia-g0-crash", self.args(), FakeEnv("pass"), SIZES, resume=True, root=tmp)
            self.assertIn("CODE_CHANGED", str(caught.exception))
            inputs.write_text(saved, encoding="utf-8")
            env = FakeEnv("pass")
            second, code = jia_diag.execute("g0", "jia-g0-crash", self.args(), env, SIZES, resume=True, root=tmp)
            self.assertEqual((second["verdict"], code, env.generated), ("PASS_G0", EXIT_OK, 1))
            self.assertFalse((directory / "FAILED_G0_TRAINDIST.txt").exists())

    def test_inputs_failure_is_infeasible_g0(self):
        with tempfile.TemporaryDirectory() as tmp:
            line, code = jia_diag.execute("g0", "jia-g0-noinput", self.args(), FakeEnv("infeasible"), SIZES, root=tmp)
            self.assertEqual((line["verdict"], code), ("INFEASIBLE_G0", EXIT_INPUTS))

    def test_g1_bundle_sections_ascii_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            jia_diag.execute("g0", "jia-g0-base", self.args(), FakeEnv("pass", g1_set=True), SIZES, root=tmp)
            line, code = jia_diag.execute("g1", "jia-g1-one", self.args(g0_run="jia-g0-base"), FakeEnv("pass"),
                                          SIZES, root=tmp, allow_g1=True)
            self.assertEqual((line["verdict"], code), ("PASS_G1", EXIT_OK))
            self.assertTrue(line["bundle_ascii_within_limit"])
            texts = []
            for part in line["parts"]:
                data = (Path(tmp) / "jia-g1-one" / part["name"]).read_bytes()
                self.assertTrue(data.isascii() and len(data) <= PART_MAX)
                texts.append(data.decode("ascii"))
            if len(texts) == 1:
                header, sections = parse(texts[0])
                names = [item["path"] for item in sections]
                for name in ("inputs.json", "g1_summary.json", "g0_summary.json", "trainer_inventory.json",
                             "train_log_a.txt", "train_log_b.txt", "timings.json"):
                    self.assertIn(name, names)
                self.assertEqual(header["verdict"], "PASS_G1")
            summary = json.loads((Path(tmp) / "jia-g1-one" / "g1" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary["arms"]), {"a", "b"})

    def test_exit_codes_and_limits(self):
        self.assertEqual(jia_diag.exit_for("PASS_G0"), 0)
        self.assertEqual(jia_diag.exit_for("WEAK_G1"), 0)
        self.assertEqual(jia_diag.exit_for("UNTESTABLE_G0"), 1)
        self.assertEqual(jia_diag.exit_for("INFEASIBLE_G1"), 1)
        self.assertTrue(jia_diag.RUN_ID.fullmatch("jia-g1-run1"))
        self.assertTrue(jia_diag.RUN_ID.fullmatch("jia-g0-v2-run1"))
        self.assertFalse(jia_diag.RUN_ID.fullmatch("jia-g2-run1"))
        self.assertEqual(jia_diag.GPU_MEMORY, 0.65)
        self.assertEqual(jia_diag.PROTOCOL, "jia_test_v2")
        self.assertEqual(Sizes().per_set * 2, 2000)
        self.assertEqual((Sizes().samples, Sizes().train_samples, Sizes().eval_samples), (64, 8, 16))


class TrainerPlan(unittest.TestCase):
    def plan(self, facts=None, sizes=Sizes()):
        return jia_diag.g1_decision(facts or fake_facts("pass"), sizes)

    def test_ready_on_search_r1_facts(self):
        plan, reasons, warnings = self.plan()
        self.assertEqual(reasons, [])
        self.assertEqual((plan["group_key"], plan["shuffle_key"], plan["step_rule"]),
                         ("actor_rollout_ref.rollout.n_agent", "data.shuffle_train_dataloader", "exclusive"))
        self.assertTrue(any("ppo_mini_batch_size 256" in warning for warning in warnings))

    def test_each_missing_piece_is_a_reason(self):
        cases = [("entry_kind", None), ("advantage", {"compute_advantage": False}),
                 ("trainer", {"step_rule": None, "checkpoint_format": "hf"}),
                 ("trainer", {"step_rule": "inclusive", "checkpoint_format": "sharded"}),
                 ("server", {"path": None}), ("server_imports", {"ok": False}), ("train_data", {"ok": True, "rows": 10})]
        for key, value in cases:
            facts = fake_facts("pass")
            facts[key] = value
            _, reasons, _ = self.plan(facts)
            self.assertTrue(reasons, key)
        facts = fake_facts("pass")
        facts["script"]["overrides"] = [item for item in facts["script"]["overrides"]
                                        if item[0] != "actor_rollout_ref.rollout.n_agent"]
        facts["config"]["keys"] = [key for key in facts["config"]["keys"] if "n_agent" not in key]
        self.assertTrue(any("group-size" in reason for reason in self.plan(facts)[1]))
        facts = fake_facts("pass")
        facts["script"]["overrides"].append(["actor_rollout_ref.actor.optim.lr", "$(cat lr)"])
        self.assertTrue(any("cannot be resolved" in reason for reason in self.plan(facts)[1]))
        facts = fake_facts("pass")
        facts["trainer"]["checkpoint_format"] = "sharded"
        facts["merger"] = {"module": "verl.model_merger"}
        self.assertEqual(self.plan(facts)[1], [])

    def test_overrides(self):
        plan, _, _ = self.plan()
        plan["seed_keys"] = ["data.seed"]
        plan["config_keys"] = plan["config_keys"] + ["data.seed"]
        out = jia_diag.compose_overrides(plan, model="/m", data_dir="/d", ckpt_dir="/c", hydra_dir="/h", port=8123,
                                         smoke=False, experiment="x")
        found = dict(item.split("=", 1) for item in out)
        self.assertEqual(found["data.train_batch_size"], "128")
        self.assertEqual(found["actor_rollout_ref.rollout.n_agent"], "8")
        self.assertEqual(found["data.shuffle_train_dataloader"], "False")
        self.assertEqual(found["trainer.total_training_steps"], "101")  # the old trainer stops one step early
        self.assertEqual(found["trainer.save_freq"], "25")
        self.assertEqual(found["trainer.test_freq"], "-1")
        self.assertEqual(found["+trainer.val_before_train"], "False")
        self.assertEqual(found["retriever.url"], "http://127.0.0.1:8123/retrieve")
        self.assertEqual(found["actor_rollout_ref.actor.ppo_mini_batch_size"], "128")
        self.assertEqual(found["actor_rollout_ref.actor.optim.lr"], "1e-6")
        self.assertEqual(found["data.seed"], str(jia_seed("g1") & 0x7FFFFFFF))
        self.assertEqual(found["trainer.n_gpus_per_node"], "4")
        self.assertEqual(found["trainer.logger"], "[console]")
        self.assertEqual(found["data.train_files"], "/d/train.parquet")
        self.assertEqual(found["trainer.default_local_dir"], "/c")
        self.assertEqual(found["hydra.run.dir"], "/h")
        self.assertFalse(any("$" in item for item in out))
        plan["config_keys"] = [key for key in plan["config_keys"] if key != "trainer.test_freq"]
        added = jia_diag.compose_overrides(plan, model="/m", data_dir="/d", ckpt_dir="/c", hydra_dir="/h", port=1,
                                           smoke=False, experiment="x")
        self.assertIn("++trainer.test_freq=-1", added)  # a key the config lacks is added, not overridden
        self.assertEqual(len(out), len({item.split("=", 1)[0].lstrip("+") for item in out}))
        smoke = dict(item.split("=", 1) for item in jia_diag.compose_overrides(
            plan, model="/m", data_dir="/d", ckpt_dir="/c", hydra_dir="/h", port=1, smoke=True, experiment="x"))
        self.assertEqual((smoke["trainer.total_training_steps"], smoke["trainer.save_freq"]), ("3", "-1"))
        plan["step_rule"] = "inclusive"
        inclusive = dict(item.split("=", 1) for item in jia_diag.compose_overrides(
            plan, model="/m", data_dir="/d", ckpt_dir="/c", hydra_dir="/h", port=1, smoke=False, experiment="x"))
        self.assertEqual(inclusive["trainer.total_training_steps"], "100")

    def test_script_environment(self):
        found = jia_diag.script_environment({"VLLM_ATTENTION_BACKEND": "XFORMERS", "CUDA_VISIBLE_DEVICES": "0,1",
                                             "WANDB_PROJECT": "x", "RAY_ADDRESS": "y", "DATA_DIR": "d"})
        self.assertEqual(found, {"VLLM_ATTENTION_BACKEND": "XFORMERS"})


class Checks(unittest.TestCase):
    def rows(self, steps, tag="same", **extra):
        return [{"step": step, "questions_sha256": f"{tag}{step}", "groups": 128, "grpo_check": True,
                 "grpo_max_abs_diff": 0.0, "adv_finite": True, **extra} for step in range(1, steps + 1)]

    def test_smoke_check(self):
        self.assertEqual(jia_diag.smoke_check({"a": self.rows(2), "b": self.rows(2)}), [])
        self.assertTrue(jia_diag.smoke_check({"a": self.rows(2), "b": self.rows(2, "other")}))
        self.assertTrue(jia_diag.smoke_check({"a": self.rows(1), "b": self.rows(1)}))
        self.assertTrue(jia_diag.smoke_check({"a": self.rows(2, grpo_max_abs_diff=1e-3, grpo_check=False),
                                              "b": self.rows(2)}))

    def test_train_check(self):
        self.assertEqual(jia_diag.train_check(self.rows(100), [], "ckpt"), [])
        self.assertTrue(jia_diag.train_check(self.rows(99), [], "ckpt"))
        self.assertTrue(jia_diag.train_check(self.rows(100), ["actor/pg_loss: nan"], "ckpt"))
        self.assertTrue(jia_diag.train_check(self.rows(100), [], None))

    def test_logs_checkpoints_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "log.txt"
            log.write_text("".join(json.dumps(row) + "\n" for row in self.rows(7)), encoding="ascii")
            jia_diag.truncate_log(log, 5)
            self.assertEqual([row["step"] for row in jia_diag.read_log(log)], [1, 2, 3, 4, 5])
            out = tmp / "train.log"
            out.write_text("step:3 - actor/pg_loss:0.12 - actor/grad_norm:nan - x\nfine nan here\n", encoding="utf-8")
            self.assertEqual(len(jia_diag.nan_lines(out)), 1)
            for step in (25, 50, 100):
                (tmp / "ckpt" / "actor" / f"global_step_{step}").mkdir(parents=True)
            self.assertEqual(sorted(jia_diag.checkpoint_steps(tmp / "ckpt")), [25, 50, 100])
            jia_diag.prune_checkpoints(tmp / "ckpt", 100)
            self.assertEqual(sorted(jia_diag.checkpoint_steps(tmp / "ckpt")), [100])
            source, target = tmp / "start", tmp / "ckpt" / "actor" / "global_step_100"
            source.mkdir()
            (source / "tokenizer_config.json").write_text("{}", encoding="ascii")
            (source / "vocab.json").write_text("{}", encoding="ascii")
            (target / "vocab.json").write_text('{"own": 1}', encoding="ascii")
            self.assertEqual(jia_diag.fill_tokenizer(target, source), ["tokenizer_config.json"])
            self.assertEqual((target / "vocab.json").read_text(encoding="ascii"), '{"own": 1}')
            self.assertFalse(jia_diag.hf_ready(target))
            (target / "config.json").write_text("{}", encoding="ascii")
            (target / "model.safetensors").write_bytes(b"x")
            self.assertTrue(jia_diag.hf_ready(target))


def module_imports(path):
    """work3 modules imported anywhere in a file (top level and inside functions)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("work3"):
            if node.module == "work3":
                found |= {f"work3/{alias.name}.py" for alias in node.names}
            else:
                found.add(node.module.replace(".", "/") + ".py")
        elif isinstance(node, ast.Import):
            found |= {alias.name.replace(".", "/") + ".py" for alias in node.names if alias.name.startswith("work3.")}
    return found


class Code(unittest.TestCase):
    def test_code_files_exist_and_cover_the_imports(self):
        root = Path(REPO)
        self.assertTrue(all((root / path).is_file() for path in jia_diag.CODE_FILES))
        outside = {"work3/rspo_diag.py"}  # only for the default --index-root in add_paths
        pending, seen = [path for path in jia_diag.JIA_FILES if path.endswith(".py")], set()
        while pending:
            path = pending.pop()
            if path in seen:
                continue
            seen.add(path)
            for found in module_imports(root / path):
                if found in outside or not (root / found).is_file():
                    continue
                self.assertIn(found, jia_diag.CODE_FILES, f"{path} imports {found}")
                pending.append(found)
        fingerprint, files = jia_diag.code_fingerprint(files=jia_diag.CODE_FILES)
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(set(files), set(jia_diag.CODE_FILES))

    def test_searchr1_side_parses_as_python_39(self):
        for path in SEARCHR1_SIDE:
            ast.parse((Path(REPO) / path).read_text(encoding="utf-8"), filename=path, feature_version=(3, 9))

    def test_searchr1_side_imports_only_the_standard_library_at_top_level(self):
        allowed = {"argparse", "hashlib", "importlib", "inspect", "json", "math", "os", "random", "re", "shlex", "sys",
                   "time", "pathlib", "collections", "fractions", "itertools", "bisect", "string", "unicodedata",
                   "html", "ast", "csv", "urllib", "work3", "__future__", "runpy"}
        for path in SEARCHR1_SIDE:
            tree = ast.parse((Path(REPO) / path).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [(node.module or "").split(".")[0]]
                else:
                    continue
                for name in names:
                    self.assertIn(name, allowed, f"{path} imports {name} at top level")

    def test_entry_script(self):
        text = (Path(REPO) / "scripts" / "run_jia_test.sh").read_text(encoding="utf-8")
        self.assertIn('"$PY" -m work3.jia_diag "$@"', text)
        self.assertIn("HF_HUB_OFFLINE=1", text)


class Commands(unittest.TestCase):
    def namespace(self, out, **extra):
        values = {key: None for key in jia_diag.PATH_KEYS}
        values.update(gpu_memory=None, max_num_seqs=8, max_batched_tokens=1024, search_doc_block=16,
                      search_query_block=4, out=out, **extra)
        return types.SimpleNamespace(**values)

    def test_preflight_reports_the_v2_sets_and_skips_g1(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pre.json"
            result, code = jia_diag.preflight(self.namespace(out), env=FakeEnv("pass"))
            self.assertEqual(code, EXIT_OK if result["disk"]["ok"] else EXIT_INPUTS)
            self.assertTrue(result["g0"]["ok"])
            self.assertEqual({label: value["questions"] for label, value in result["g0"]["sets"].items()},
                             {"e0": 2000, "t0": 2000})
            for name in ("nq", "hotpotqa"):
                counts = result["g0"]["counts"][name]
                self.assertEqual(counts["v1_e0"], 1000)
                self.assertGreaterEqual(counts["e0_pool"], 1000)
                self.assertGreater(counts["train_overlap"], 0)
            self.assertFalse(result["g1_ready"])
            self.assertFalse(result["g1"]["frozen"])
            self.assertTrue(out.read_bytes().isascii())
            for scenario in ("infeasible", "set_short", "v1_mismatch"):
                result, code = jia_diag.preflight(self.namespace(out), env=FakeEnv(scenario))
                self.assertFalse(result["g0"]["ok"] or result["ok"], scenario)
                self.assertEqual(code, EXIT_INPUTS)

    def test_default_gpu_memory(self):
        self.assertEqual(jia_diag.build_args(self.namespace("x"))["settings"]["gpu_memory"], 0.65)

    def test_chain_runs_g0_only(self):
        calls = []

        def fake_run_one(kind, run_id, namespace, g0_run=None):
            calls.append(kind)
            return {"run": run_id, "verdict": "PASS_G0", "exit_code": EXIT_OK}, EXIT_OK

        namespace = types.SimpleNamespace(g0_id="jia-g0-v2-run1", g1_id=None)
        with mock.patch.object(jia_diag, "run_one", side_effect=fake_run_one):
            line, code = jia_diag.command_chain(namespace)
        self.assertEqual((calls, code), (["g0"], EXIT_OK))
        self.assertIn("not frozen", line["g1"])

    def test_diagnose_is_read_only(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            jia_diag.execute("g0", "jia-g0-diag", {"settings": dict(SETTINGS)}, FakeEnv("rescued"), SIZES, root=tmp)
            run = Path(tmp) / "jia-g0-diag"

            def snapshot():
                return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(run.rglob("*")) if path.is_file()}

            before = snapshot()
            out = Path(tmp) / "d0.json"
            line, code = jia_diag.command_diagnose(types.SimpleNamespace(run="jia-g0-diag", out=str(out)), root=tmp)
            self.assertEqual(code, EXIT_OK)
            self.assertEqual(snapshot(), before)
            self.assertTrue(out.read_bytes().isascii())
            report = json.loads(out.read_text(encoding="ascii"))
            self.assertEqual(report["run_protocol"], "jia_test_v2")
            self.assertGreater(report["unanswered"]["g0a"]["all"]["closing"]["closed"], 0)
            self.assertEqual(report["unanswered"]["g0b"]["all"]["closing"]["closed"], 0)
            self.assertEqual(line["parse"]["g0a"][0], line["parse"]["g0a"][1])
            inside = types.SimpleNamespace(run="jia-g0-diag", out=str(run / "d0.json"))
            self.assertEqual(jia_diag.command_diagnose(inside, root=tmp)[1], EXIT_REFUSED)
            next(run.glob("g0/g0a/chunk-*.jsonl")).unlink()
            self.assertEqual(jia_diag.command_diagnose(types.SimpleNamespace(run="jia-g0-diag", out=str(out)),
                                                       root=tmp)[1], EXIT_INPUTS)

    def test_unpack_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            line, _ = jia_diag.execute("g0", "jia-g0-pack", {"settings": dict(SETTINGS)}, FakeEnv("pass"), SIZES,
                                       root=tmp)
            parts = [str(Path(tmp) / "jia-g0-pack" / part["name"]) for part in line["parts"]]
            result, code = jia_diag.command_unpack(types.SimpleNamespace(bundle=parts, out=str(Path(tmp) / "out")))
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(result["all_ok"])
            summary = json.loads((Path(tmp) / "out" / "g0_summary.json").read_text(encoding="ascii"))
            self.assertEqual(summary["verdict"], "PASS_G0")


class SelfTest(unittest.TestCase):
    def test_selftest_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, code = selftest(tmp)
            self.assertEqual(code, 0, json.dumps(result)[:3000])
            self.assertEqual(result["selftest"], "PASS")
            self.assertEqual(len(result["scenarios"]), 17)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    unittest.main()
