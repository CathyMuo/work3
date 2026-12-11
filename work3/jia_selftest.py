"""Self-test of jia_test_v2: every verdict row of G0 (v2 section 2.6, including SET_SHORT and a v1-set mismatch), the
closing answer turn rescuing unanswered G0a trajectories, every verdict row of G1 (v1 section 2.5, exercised through
the test switch while G1 is not frozen), the refusals of G1, a crash followed by resume, and the ASCII bundle, on
synthetic stand-ins (no GPU, standard library only). The orchestration, the stage markers, the episode loop, the
readings, the trainer plan and the gates are the real ones; only the inputs, the generation and the training are
replaced.
"""

import shutil
from pathlib import Path

from work3 import jia_g0
from work3.jia_g0 import Sizes
from work3.jia_votes import jia_key
from work3.mv_core import (EXIT_INPUTS, EXIT_INVALID, EXIT_OK, EXIT_REFUSED, EXIT_STOPPED, InputsFailed, Refused,
                           read_chunk, write_chunk)

SIZES = Sizes(per_set=40, samples=16, train_samples=8, ks=(1, 4, 16), gate_k=16, mc_subsets=200, replicates=500,
              eval_samples=8, maj_k=5, steps=6, batch=4, smoke_steps=2, save_every=3)
SETTINGS = {"gpu_memory": 0.5, "max_num_seqs": 8, "max_batched_tokens": 1024, "search_doc_block": 16,
            "search_query_block": 4}


def fake_rows(name, kind, count):
    return [{"question": f"What is {kind} puzzle {name} {index}", "golden": [f"Gold {name} {kind} {index}"],
             "qkey": jia_key("fake", name, kind, index)} for index in range(count)]


def fake_facts(scenario):
    """The inventory of a Search-R1 checkout as jia_train probe reports it (old verl: a Ray task, HF checkpoints)."""
    overrides = [["data.train_files", "$DATA_DIR/train.parquet"], ["data.val_files", "$DATA_DIR/test.parquet"],
                 ["data.train_batch_size", "512"], ["data.val_batch_size", "256"],
                 ["data.shuffle_train_dataloader", "True"], ["algorithm.adv_estimator", "grpo"],
                 ["actor_rollout_ref.model.path", "$BASE_MODEL"], ["actor_rollout_ref.actor.optim.lr", "1e-6"],
                 ["actor_rollout_ref.actor.ppo_mini_batch_size", "256"], ["actor_rollout_ref.rollout.n_agent", "5"],
                 ["trainer.logger", "['wandb']"], ["+trainer.val_before_train", "true"],
                 ["trainer.n_gpus_per_node", "8"], ["trainer.total_training_steps", "1005"],
                 ["trainer.default_local_dir", "verl_checkpoints/$EXPERIMENT_NAME"], ["max_turns", "4"],
                 ["retriever.url", "http://127.0.0.1:8000/retrieve"], ["retriever.topk", "3"]]
    keys = ["data.train_files", "data.val_files", "data.train_batch_size", "data.val_batch_size",
            "data.shuffle_train_dataloader", "algorithm.adv_estimator", "actor_rollout_ref.model.path",
            "actor_rollout_ref.actor.ppo_mini_batch_size", "actor_rollout_ref.rollout.n_agent", "trainer.logger",
            "trainer.n_gpus_per_node", "trainer.total_training_steps", "trainer.default_local_dir",
            "trainer.save_freq", "trainer.test_freq", "trainer.project_name", "trainer.experiment_name",
            "trainer.nnodes", "max_turns", "retriever.url", "retriever.topk"]
    if scenario == "infeasible":
        overrides = [item for item in overrides if not item[0].startswith("retriever")]
        keys = [key for key in keys if not key.startswith("retriever")]
    return {"entry_kind": "remote_function",
            "advantage": {"compute_advantage": True, "grpo_branch_uses_uid": True, "grpo_function": True,
                          "epsilon": 1e-6, "std": "unbiased"},
            "trainer": {"step_rule": "exclusive", "checkpoint_format": "hf"}, "config": {"keys": keys},
            "merger": {}, "script": {"path": "train_grpo.sh", "exists": True, "found": True, "overrides": overrides,
                                     "assignments": {"DATA_DIR": "data/nq_search", "BASE_MODEL": "base",
                                                     "EXPERIMENT_NAME": "x", "VLLM_ATTENTION_BACKEND": "XFORMERS"}},
            "server": {"path": "search_r1/search/retrieval_server.py",
                       "flags": {flag: True for flag in ("--index_path", "--corpus_path", "--topk", "--retriever_name",
                                                         "--retriever_model", "--faiss_gpu")},
                       "launch": {"faiss_gpu": True, "retriever_name": "e5"}},
            "server_imports": {"ok": True}, "train_data": {"ok": True, "rows": 170000}}


class FakeEnv:
    """Synthetic inputs, generation and training; `crash_after` raises after that many generated units; `g1_set` adds
    a G1 validation set to the G0 inputs (v2 builds none; only the G1 scenarios of the self-test need one)."""

    name = "selftest"

    def __init__(self, scenario, crash_after=None, g1_set=False):
        self.scenario, self.crash_after, self.g1_set = scenario, crash_after, g1_set
        self.generated = 0
        self.trained = []

    def gpu_refusals(self):
        return []

    def devices(self):
        return ["0", "1", "2", "3"]

    def stop_services(self):
        return None

    def g0_inputs(self, ctx):
        if self.scenario == "infeasible":
            raise InputsFailed("MISSING_INPUTS", "synthetic: the E5 index is missing")
        sizes = ctx.sizes
        eval_count = sizes.per_set + 5 if self.scenario == "set_short" else 3 * sizes.per_set
        eval_rows = {name: fake_rows(name, "eval", eval_count) for name, _, _ in jia_g0.DATASETS}
        train_rows = {name: fake_rows(name, "train", 2 * sizes.per_set) for name, _, _ in jia_g0.DATASETS}
        # every seventh evaluation question also occurs (twice, so de-duplication dropped it) in a training file
        train_qkeys = {row["qkey"] for rows in train_rows.values() for row in rows} | \
            {row["qkey"] for rows in eval_rows.values() for row in rows[::7]}
        old = jia_g0.v1_sets(eval_rows, train_rows, sizes.per_set)
        expected = {label: jia_g0.set_sha256_v1(label, entries) for label, entries in old.items()}
        if self.scenario == "v1_mismatch":
            expected = {"e0": "0" * 64, "t0": expected["t0"]}
        try:
            sets, counts = jia_g0.build_sets(eval_rows, train_rows, train_qkeys, sizes, expected)
        except jia_g0.SetError as error:
            raise InputsFailed(error.code, error.detail) from error
        if self.g1_set:
            taken = {entry["qkey"] for entry in sets["e0"] + old["e0"]}
            sets["v1"] = []
            for name, _, _ in jia_g0.DATASETS:
                rows = sorted((row for row in eval_rows[name] if row["qkey"] not in taken),
                              key=lambda row: jia_key("g1val", name, row["qkey"]))[:sizes.per_set]
                sets["v1"] += [jia_g0._entry(name, row) for row in rows]
        return {"sets": sets, "counts": counts, "files": {}, "inventory": {},
                "backend": {"policy": "fake-start", "e5": "fake-e5", "corpus": "fake", "offsets": "fake",
                            "shards": [], "expected_manifest": {}}}

    def run_units(self, ctx, phase, tag, samples, greedy, entries_path, units, policy, closing=False):
        entries = {entry["item"]: entry for entry in jia_g0.read_entries(entries_path)}
        order = {item: index for index, item in enumerate(entries)}
        for unit in units:
            if read_chunk(unit["path"]) is not None:
                continue
            self.generated += 1
            if self.crash_after is not None and self.generated > self.crash_after:
                raise RuntimeError("simulated worker crash")
            agent = FakeAgent(self.scenario, policy, entries, order)
            write_chunk(Path(unit["path"]), jia_g0.process_unit(tag, [entries[item] for item in unit["items"]],
                                                                samples, greedy, agent, closing))

    def probe(self, args, directory, train=True):
        return fake_facts(self.scenario)

    def g1_prepare_data(self, ctx, plan):
        return {"rows": ctx.sizes.batch * (ctx.sizes.steps + 4), "val_rows": plan["val_rows"], "synthetic": True}

    def g1_train(self, ctx, arm, objective, smoke):
        sizes = ctx.sizes
        steps = sizes.smoke_steps if smoke else sizes.steps
        self.trained.append((arm, smoke))
        rows = []
        for step in range(1, steps + 1):
            tag = "other" if self.scenario == "smoke" and arm == "b" else "same"
            rows.append({"step": step, "objective": objective, "questions_sha256": jia_key("q", tag, step),
                         "groups": sizes.batch, "samples": sizes.batch * sizes.train_samples,
                         "grpo_signal_groups": 1, "high_k_groups": 1, "sign_flips": 0, "key_mismatch": 0,
                         "grpo_max_abs_diff": 0.0, "grpo_check": True, "adv_finite": True})
        nan = ["actor/pg_loss: nan"] if self.scenario == "invalid" and arm == "b" and not smoke else []
        checkpoint = None if smoke else f"fake-ckpt-{arm}"
        return {"rows": rows, "nan": nan, "checkpoint": checkpoint, "steps": [] if smoke else [steps],
                "overrides": [], "start_step": 0}

    def g1_export(self, ctx, arm):
        return f"fake-{arm}", []


class FakeAgent:
    """A scripted agent: searches once, then answers by a fixed table of (scenario, phase, question, rollout). In the
    "rescued" scenario every eighth G0a rollout keeps searching through turn 5 and answers only in the closing turn."""

    def __init__(self, scenario, policy, entries, order):
        self.scenario, self.policy, self.entries, self.order = scenario, str(policy), entries, order

    def encode(self, text):
        return [ord(character) % 250 + 1 for character in text]

    def encode_prompt(self, content):
        return self.encode(content)

    def answer(self, traj):
        index, rollout = self.order[traj.item], traj.rollout
        gold = self.entries[traj.item]["golden"][0]
        if traj.tag == "g0":
            if self.scenario == "untestable" and rollout % 8 == 0:
                return None
            if self.scenario != "fail" and index % 5 == 0:  # flippable: 4 right, 6 on one wrong answer
                return gold if rollout < 4 else "wrong common" if rollout < 10 else f"wrong {rollout}"
            return gold if index % 5 in (0, 1, 2) else "wrong z"
        if traj.tag == "g0train":
            if index % 3 == 0:
                return [gold, gold, gold, "W", "W", "W", "W", "X"][rollout]
            return gold
        if rollout == -1:
            return gold
        better = self.policy == "fake-b" and ((self.scenario == "pass" and index % 4 == 0) or
                                              (self.scenario == "weak" and index % 40 == 0))
        if index % 4 == 0:
            table = [gold, gold, gold, gold, "W", "W", "X", "Y"] if better else [gold, gold, gold, "W", "W", "W",
                                                                                 "X", "Y"]
            return table[rollout]
        return gold

    def generate(self, active, t, seeds, limits):
        out = []
        for traj in active:
            stubborn = self.scenario == "rescued" and traj.tag == "g0" and traj.rollout % 8 == 0
            if t == 1 or (stubborn and t < jia_g0.CLOSING_TURN):
                text = f"<search> {self.entries[traj.item]['question']} </search>"
            else:
                answer = self.answer(traj)
                text = "I am not sure." if answer is None else f"<answer> {answer} </answer>"
            out.append((text, len(text), "stop", None))
        return out

    def retrieve(self, queries):
        return {query: ([(1, 1.0), (2, 0.5), (3, 0.25)], False) for query in queries}

    def contents_of(self, doc):
        return f'"Title {doc}"\nSome text about document {doc}.'


SCENARIOS = [("g0", "pass", "PASS_G0", EXIT_OK), ("g0", "fail", "FAIL_G0", EXIT_OK),
             ("g0", "untestable", "UNTESTABLE_G0", EXIT_INVALID), ("g0", "rescued", "PASS_G0", EXIT_OK),
             ("g0", "infeasible", "INFEASIBLE_G0", EXIT_INPUTS), ("g0", "set_short", "INFEASIBLE_G0", EXIT_INPUTS),
             ("g0", "v1_mismatch", "INFEASIBLE_G0", EXIT_INPUTS),
             ("g1", "pass", "PASS_G1", EXIT_OK), ("g1", "weak", "WEAK_G1", EXIT_OK), ("g1", "fail", "FAIL_G1", EXIT_OK),
             ("g1", "infeasible", "INFEASIBLE_G1", EXIT_INVALID), ("g1", "smoke", "INFEASIBLE_G1", EXIT_INVALID),
             ("g1", "invalid", "INVALID_G1", EXIT_INVALID)]


def run_scenario(out, kind, scenario):
    from work3.jia_diag import execute

    root = Path(out) / f"{kind}-{scenario}"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args = {"settings": dict(SETTINGS)}
    if kind == "g0":
        return execute("g0", "jia-g0-selftest-" + scenario.replace("_", "-"), args, FakeEnv(scenario), SIZES,
                       root=root)
    g0_line, _ = execute("g0", "jia-g0-selftest-base", args, FakeEnv("pass", g1_set=True), SIZES, root=root)
    if g0_line["verdict"] != "PASS_G0":
        return {"verdict": f"G0 base read {g0_line['verdict']}"}, EXIT_STOPPED
    return execute("g1", f"jia-g1-selftest-{scenario}", {**args, "g0_run": "jia-g0-selftest-base"}, FakeEnv(scenario),
                   SIZES, root=root, allow_g1=True)


def closing_check(out):
    """The rescued run used the closing turn in G0a only, and reported the sensitivity reading apart from the verdict."""
    import json

    summary = json.loads((Path(out) / "g0-rescued" / "jia-g0-selftest-rescued" / "g0" / "summary.json")
                         .read_text(encoding="utf-8"))
    closing_a = summary["unanswered"]["g0a"]["all"]["closing"]
    closing_b = summary["unanswered"]["g0b"]["all"]["closing"]
    sensitivity = summary["sensitivity_closing_as_bottom"]
    ok = (closing_a["closed"] > 0 and closing_a["answered_in_closing_turn"] == closing_a["closed"] and
          closing_b["closed"] == 0 and sensitivity["descriptive_only"] and sensitivity["closing_answers"] > 0)
    return {"ok": ok, "closed_g0a": closing_a["closed"], "closed_g0b": closing_b["closed"],
            "closing_answers": sensitivity["closing_answers"]}


def refused_scenario(out):
    """G1 after a G0 that read FAIL_G0 is refused before anything is written (exit 2)."""
    from work3.jia_diag import execute

    root = Path(out) / "g1-refused"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args = {"settings": dict(SETTINGS)}
    execute("g0", "jia-g0-selftest-failed", args, FakeEnv("fail"), SIZES, root=root)
    try:
        execute("g1", "jia-g1-selftest-refused", {**args, "g0_run": "jia-g0-selftest-failed"}, FakeEnv("pass"), SIZES,
                root=root, allow_g1=True)
    except Refused as error:
        return {"ok": "G0_NOT_PASSED" in str(error) and not (root / "jia-g1-selftest-refused").exists(),
                "exit_code": EXIT_REFUSED}
    return {"ok": False}


def not_frozen_scenario(out):
    """Without the test switch, G1 is refused under jia_test_v2 even after a G0 that passed (protocol section 2.7)."""
    from work3.jia_diag import execute

    root = Path(out) / "g1-not-frozen"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args = {"settings": dict(SETTINGS)}
    execute("g0", "jia-g0-selftest-passed", args, FakeEnv("pass"), SIZES, root=root)
    try:
        execute("g1", "jia-g1-selftest-frozen", {**args, "g0_run": "jia-g0-selftest-passed"}, FakeEnv("pass"), SIZES,
                root=root)
    except Refused as error:
        return {"ok": "G1_NOT_FROZEN" in str(error) and not (root / "jia-g1-selftest-frozen").exists(),
                "exit_code": EXIT_REFUSED}
    return {"ok": False}


def resume_scenario(out):
    """G0 crashes after its first generated unit; resume finishes with the uninterrupted verdict and regenerates only
    the missing unit."""
    from work3.jia_diag import execute

    root = Path(out) / "g0-resume"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args = {"settings": dict(SETTINGS)}
    first, code = execute("g0", "jia-g0-selftest-resume", args, FakeEnv("pass", crash_after=1), SIZES, root=root)
    if code != EXIT_STOPPED or first["verdict"] != "INCOMPLETE":
        return {"ok": False, "first": first["verdict"]}
    failed = sorted(path.name for path in (root / "jia-g0-selftest-resume").glob("FAILED_*.txt"))
    env = FakeEnv("pass")
    second, code = execute("g0", "jia-g0-selftest-resume", args, env, SIZES, resume=True, root=root)
    ok = code == EXIT_OK and second["verdict"] == "PASS_G0" and failed == ["FAILED_G0_TRAINDIST.txt"] and \
        env.generated == 1
    return {"ok": ok, "first": first["verdict"], "failed_files": failed, "second": second["verdict"],
            "regenerated_units": env.generated}


def selftest(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for kind, scenario, verdict, code in SCENARIOS:
        line, found = run_scenario(out, kind, scenario)
        ok = line["verdict"] == verdict and found == code and line.get("bundle_ascii_within_limit") is True
        results.append({"trial": kind, "scenario": scenario, "expected": verdict, "verdict": line["verdict"],
                        "exit_code": found, "bundle_ok": line.get("bundle_ascii_within_limit"), "ok": ok})
    results.append({"trial": "g0", "scenario": "closing", **closing_check(out)})
    results.append({"trial": "g1", "scenario": "refused", **refused_scenario(out)})
    results.append({"trial": "g1", "scenario": "not_frozen", **not_frozen_scenario(out)})
    results.append({"trial": "g0", "scenario": "resume", **resume_scenario(out)})
    passed = all(row["ok"] for row in results)
    return {"selftest": "PASS" if passed else "FAIL", "scenarios": results}, EXIT_OK if passed else EXIT_STOPPED
