"""sel_diag_v1.2: the implementation follows the protocol text where v1.1 did not (one regression test per defect)."""

import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_jia_verl import ANSWERS, SCORES, UIDS, Tokenizer, fake_compute_advantage, make_data  # noqa: E402
from test_sel_gpu import FakeBackend  # noqa: E402

from work3 import jia_g0, jia_verl, mv_core, sel_core, sel_diag, sel_gpu, sel_prompts  # noqa: E402
from work3.mv_core import EXIT_INPUTS, EXIT_STOPPED, Refused, StageFailed, read_json, write_chunk  # noqa: E402
from work3.rspo_text import information_block  # noqa: E402
from work3.sel_selftest import FAKE_SIZES, FakeEnv, World  # noqa: E402

CHS = World(judge_correct={"BOTH", "HYP"}, main_correct={"BOTH"})
SA = World(judge_correct={"POOL"}, t0pp_correct={"POOL"}, main_correct={"POOL"})


def run(root, name, env, **extra):
    try:
        return sel_diag.execute(name, {"settings": {}, **extra}, env=env, sizes=FAKE_SIZES, root=root)
    except Refused as error:
        return {"verdict": "REFUSED", "reason": str(error)}, 2


def score_job(item, cands, searched):
    trajs = [{"rollout": r, "turns": [{"action": "search", "query": f"q{r}"}] if r < searched else
              [{"action": "answer", "query": None}]} for r in range(8)]
    return {"id": f"EGS|{item}", "item": item, "cands": [{"key": key, "surface": key} for key in cands], "trajs": trajs}


# ----------------------------------------------------------------------------- 1. the diagnosis reads only planned rows

class PlannedRows(unittest.TestCase):
    def test_a_chunk_of_other_rows_is_rejected_and_redone(self):
        with tempfile.TemporaryDirectory() as scratch:
            jobs = [{"id": f"EGS|i{index}"} for index in range(150)]
            units = sel_diag.plan_units(Path(scratch), jobs, 100)
            write_chunk(Path(units[0]["path"]), [])  # a valid checksum over no rows
            write_chunk(Path(units[1]["path"]), [{"id": job_id} for job_id in units[1]["ids"]])
            with self.assertRaises(StageFailed) as raised:
                sel_diag.collect(units, "score", {})
            self.assertEqual(raised.exception.code, "UNIT_MISMATCH")
            self.assertFalse(Path(units[0]["path"]).exists())  # moved aside, so resume redoes the unit
            self.assertTrue(Path(units[0]["path"] + ".rejected").exists())
            write_chunk(Path(units[0]["path"]), [{"id": job_id} for job_id in units[0]["ids"]])
            self.assertEqual(len(sel_diag.collect(units, "score", {})), 150)

    def test_sample_rows_follow_the_rollouts(self):
        with tempfile.TemporaryDirectory() as scratch:
            units = sel_diag.plan_units(Path(scratch), [{"id": "a"}, {"id": "b"}], 10)
            rows = [{"item": item, "rollout": r} for item in "ab" for r in range(2)]
            write_chunk(Path(units[0]["path"]), rows[:-1])
            with self.assertRaises(StageFailed):
                sel_diag.collect(units, "sample", {"samples": 2})

    def test_score_rows_need_one_finite_delta_per_searching_trajectory(self):
        job = score_job("q", ["a", "b"], searched=3)
        good = {"id": job["id"], "item": "q", "deltas": {"a": [0.1, 0.2, 0.3], "b": [0.0, 0.0, 0.0]}}
        sel_diag.checked_rows("score", [job], [good], {})
        for deltas in ({"a": [0.1, 0.2, 0.3]}, {"a": [0.1, 0.2], "b": [0.0, 0.0, 0.0]},
                       {"a": [0.1, float("nan"), 0.3], "b": [0.0, 0.0, 0.0]}):
            with self.assertRaises(StageFailed) as raised:
                sel_diag.checked_rows("score", [job], [{**good, "deltas": deltas}], {})
            self.assertEqual(raised.exception.code, "ROWS_MISMATCH")
        with self.assertRaises(StageFailed):
            sel_diag.checked_rows("score", [job], [], {})
        # a pool where no trajectory searched keeps its empty lists: S(h) = ln v(h) (2.6)
        none = score_job("r", ["a"], searched=0)
        sel_diag.checked_rows("score", [none], [{"id": none["id"], "item": "r", "deltas": {"a": []}}], {})

    def test_missing_scores_never_read_as_no_evidence(self):
        pool = [{"key": key, "answer": key} for key in ["wrong"] * 5 + ["x", "y", "gold"]]
        cands = sel_core.candidates(pool)
        entry = {"item": "q", "golden": ["gold"]}
        for deltas in (None, {"wrong": [0.0]}):
            with self.assertRaises(StageFailed) as raised:
                sel_diag.egs_em(entry, pool, cands, deltas, 1, None)
            self.assertEqual(raised.exception.code, "SCORES_MISSING")
        empty = {cand["key"]: [] for cand in cands}
        self.assertEqual(sel_diag.egs_em(entry, pool, cands, empty, 1, None), (0, True))  # ln v(h): the top key

    def test_empty_score_chunks_end_in_incomplete_without_a_reading(self):
        class MissingScores(FakeEnv):
            def run_gpu(self, ctx, phase, task, jobs, extra, policy):
                if phase == "judge-score":
                    units = sel_diag.plan_units(ctx.work / "units" / phase, jobs, 100)
                    for unit in units:
                        write_chunk(Path(unit["path"]), [])
                    return sel_diag.collect(units)  # valid checksums, no rows
                return super().run_gpu(ctx, phase, task, jobs, extra, policy)

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            line, code = run(root, "sel-diag-run4", MissingScores(World(egs_good=True)))
            self.assertEqual((line["verdict"], code), ("INCOMPLETE", EXIT_STOPPED))
            self.assertIn("ROWS_MISMATCH", line["reason"])
            self.assertFalse((root / "sel-diag-run4" / "diag" / "summary.json").exists())
            line, code = sel_diag.execute("sel-diag-run4", {"settings": {}}, env=FakeEnv(World(egs_good=True)),
                                          sizes=FAKE_SIZES, root=root, resume=True)
            self.assertEqual(line["verdict"], "EGS_GO")

    def test_a_missing_closed_book_answer_is_not_a_wrong_one(self):
        class MissingClosed(FakeEnv):
            def run_gpu(self, ctx, phase, task, jobs, extra, policy):
                rows = super().run_gpu(ctx, phase, task, jobs, extra, policy)
                return rows[1:] if task == "closed" else rows

        with tempfile.TemporaryDirectory() as scratch:
            line, code = run(Path(scratch), "sel-diag-run4", MissingClosed(World(egs_good=True)))
            self.assertEqual((line["verdict"], code), ("INCOMPLETE", EXIT_STOPPED))
            self.assertIn("ROWS_MISMATCH", line["reason"])


# ----------------------------------------------------------------------------- 2. what the agent saw; the trigger rule

class Visible(unittest.TestCase):
    DOCS = {"doc-q-0": "Title\n" + "word " * 130, "doc-q-1": "Second\nParis", "doc-q-2": "Third\nLondon"}

    def test_j4_and_rgv_read_only_the_visible_text(self):
        backend = FakeBackend({}, self.DOCS)
        req = sel_gpu._Req("i", [])
        sel_gpu._observe(req, information_block(list(self.DOCS.values())), backend.encode)
        seen = backend.decode(req.context)
        self.assertNotIn("Paris", seen)
        self.assertNotIn("London", seen)
        job = {"id": "j", "item": "i", "rollout": 0, "queries": ["q"], "golden": ["Paris"], "answer": "London"}
        row = sel_gpu.task_replay([job], backend, {})[0]
        self.assertEqual((row["hit"], row["rgv"], row["turns_cut"]), (False, [0, 1], 1))
        self.assertEqual((row["hit_full"], row["rgv_full"]), (True, [1, 1]))

    def test_the_visible_part_of_each_document(self):
        backend = FakeBackend({})
        contents = ["Alpha\n" + "a" * 600, "Beta\nb"]
        seen, cut = sel_gpu.visible_contents(contents, backend)
        self.assertTrue(cut)
        self.assertEqual(len(seen), 1)  # nothing of the second document was visible
        head = "\n\n<information>Doc 1(Title: Alpha) "  # one character is one token in the fake backend
        self.assertEqual(seen[0], "Alpha\n" + "a" * (sel_gpu.MAX_OBS_TOKENS - len(head)))
        short = ["Gamma\ng", "Delta\nd"]
        self.assertEqual(sel_gpu.visible_contents(short, backend), (short, False))

        class Offsets(FakeBackend):
            def visible_chars(self, text, limit):
                return min(len(text), limit)

        self.assertEqual(sel_gpu.visible_contents(contents, Offsets({})), (seen, True))

    def test_rgv_and_conf_equal_maj8_when_not_triggered(self):
        pool = [{"item": "q", "rollout": i, "key": key, "answer": key, "mean_logprob": -3 if i < 7 else -0.01}
                for i, key in enumerate(["wrong"] * 7 + ["gold"])]
        shown = {("q", i): {"rgv": [int(i == 7), 1]} for i in range(8)}
        self.assertFalse(sel_core.is_triggered(pool))
        found = sel_diag.baseline_credits(pool, shown, ["gold"])
        self.assertEqual((found["rgv8"], found["conf8"]), (0, 0))  # 2.4: the majority key, as MAJ@8
        self.assertEqual((found["rgv8_all"], found["conf8_all"]), (1, 1))  # descriptive columns
        triggered = [dict(row, key=key, answer=key) for row, key in zip(pool, ["wrong"] * 5 + ["x", "y", "gold"])]
        found = sel_diag.baseline_credits(triggered, shown, ["gold"])
        self.assertEqual((found["rgv8"], found["rgv8_all"]), (1, 1))
        with self.assertRaises(StageFailed):
            sel_diag.rgv_from_replay(pool, {}, ["gold"])  # a missing replay row is not weight 0


# ----------------------------------------------------------------------------- 3. the inputs of every later stage

class ChangedFile(FakeEnv):
    def __init__(self, world, label=None):
        super().__init__(world)
        self.label = label

    def read_rows(self, args, dataset, split):
        rows, stats, keys = super().read_rows(args, dataset, split)
        if self.label in (None, f"{dataset}/{split}"):
            stats = dict(stats, sha256="0" * 64)
        return rows, stats, keys


class Hashes(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name)

    def tearDown(self):
        self.scratch.cleanup()

    def main_run(self, world, direction="sa"):
        self.assertIn(run(self.root, "sel-diag-run4", FakeEnv(world))[0]["verdict"], sel_core.GO_FOR[direction])
        line, _ = run(self.root, f"sel-{direction}-main-run1", FakeEnv(world), diag_run="sel-diag-run4")
        self.assertEqual(line["verdict"], f"{direction.upper()}_MAIN_PASS")

    def test_main_checks_the_data_files(self):
        self.assertEqual(run(self.root, "sel-diag-run4", FakeEnv(SA))[0]["verdict"], "SA_GO")
        line, code = run(self.root, "sel-sa-main-run1", ChangedFile(SA), diag_run="sel-diag-run4")
        self.assertEqual((line["verdict"], code), ("INFEASIBLE_MAIN", EXIT_INPUTS))
        self.assertIn("INPUTS_CHANGED", line["reason"])

    def test_main_checks_the_diagnosis_outputs(self):
        self.assertEqual(run(self.root, "sel-diag-run4", FakeEnv(SA))[0]["verdict"], "SA_GO")
        lam = self.root / "sel-diag-run4" / "diag" / "lambda.json"
        lam.write_bytes(lam.read_bytes() + b" ")  # any change to what D_LAMBDA recorded
        line, _ = run(self.root, "sel-sa-main-run1", FakeEnv(SA), diag_run="sel-diag-run4")
        self.assertEqual(line["verdict"], "INFEASIBLE_MAIN")
        self.assertIn("UPSTREAM_CHANGED", line["reason"])

    def test_train_refuses_a_changed_evaluation_file(self):
        self.main_run(SA)
        line, _ = run(self.root, "sel-sa-train-run1", ChangedFile(SA, "popqa/test"), main_run="sel-sa-main-run1")
        self.assertEqual(line["verdict"], "INFEASIBLE_TRAIN")
        self.assertIn("MT_INPUTS_CHANGED", line["reason"])

    def test_train_refuses_a_changed_training_file(self):
        self.main_run(CHS, "chs")
        line, _ = run(self.root, "sel-chs-train-run1", ChangedFile(CHS, "nq/train"), main_run="sel-chs-main-run1")
        self.assertEqual(line["verdict"], "INFEASIBLE_TRAIN")
        self.assertIn("INPUTS_CHANGED", line["reason"])

    def test_train_refuses_changed_pools(self):
        self.main_run(SA)
        pools = self.root / "sel-sa-main-run1" / "main" / "pools.jsonl"
        pools.write_bytes(pools.read_bytes() + b"\n")
        line, _ = run(self.root, "sel-sa-train-run1", FakeEnv(SA), main_run="sel-sa-main-run1")
        self.assertEqual(line["verdict"], "INFEASIBLE_TRAIN")
        self.assertIn("UPSTREAM_CHANGED", line["reason"])


# ----------------------------------------------------------------------------- 4. SA reads the whole MT

class SaDenominator(FakeEnv):
    """The first MT question has no valid vote (no training label); the trained models answer it differently."""

    def run_gpu(self, ctx, phase, task, jobs, extra, policy):
        rows = super().run_gpu(ctx, phase, task, jobs, extra, policy)
        if phase == "mt-sample":
            self.first, self.second = (job["item"] for job in jobs[:2])
            for row in rows:
                if row["item"] == self.first:
                    row.update(key=None, answer=None, em=0)
        return rows

    def greedy_answer(self, job, phase):
        right = ((phase.startswith("eval-sa-") and job["item"] == self.second) or
                 (phase.startswith("eval-ttrl-") and job["item"] == self.first))
        return job["golden"][0] if right else "incorrect"


class SaEvaluation(unittest.TestCase):
    def test_eval_and_read_use_every_mt_question(self):
        with tempfile.TemporaryDirectory() as scratch:
            root, env = Path(scratch), SaDenominator(SA)
            self.assertEqual(run(root, "sel-diag-run4", env)[0]["verdict"], "SA_GO")
            self.assertEqual(run(root, "sel-sa-main-run1", env, diag_run="sel-diag-run4")[0]["verdict"],
                             "SA_MAIN_PASS")
            line, _ = run(root, "sel-sa-train-run1", env, main_run="sel-sa-main-run1")
            mt = sel_diag.load_lines(root / "sel-sa-main-run1" / "main" / "mt.jsonl")
            work = root / "sel-sa-train-run1" / "train"
            summary = read_json(work / "summary.json")
            self.assertEqual(summary["questions"], len(mt))
            self.assertEqual(sum(summary["questions_by_dataset"].values()), len(mt))
            # both arms gain one question each, in different data sets: equal macro means, so not better than TTRL
            self.assertEqual(summary["gate"]["mean_sa_minus_ttrl"]["value"], 0)
            self.assertEqual(line["verdict"], "SA_TRAIN_NOADV")
            counts = read_json(work / "labels_counts.json")
            self.assertEqual((counts["mt_questions"], counts["training_questions"]), (len(mt), len(mt) - 1))
            self.assertEqual(counts["excluded_from_training"]["no_valid_votes"], 1)
            evaluated = sel_diag.load_lines(work / "eval_init_0.jsonl")
            self.assertEqual({row["item"] for row in evaluated}, {entry["item"] for entry in mt})


# ----------------------------------------------------------------------------- 5. the forced turn and the block length

class Forced(unittest.TestCase):
    JOB = {"id": "POOL|q", "item": "POOL|q", "arm": "POOL", "question": "who", "golden": ["Paris"], "mode": "adj",
           "cands": [{"key": "paris", "surface": "Paris", "votes": 3, "rank": 0}], "hyp": False, "pool_docs": {}}

    def test_the_forced_turn_stops_only_at_answer(self):
        backend = FakeBackend({"POOL|q": ["<think>no tags</think>", "Paris </answer>"]})
        row = sel_gpu.run_adjudication([dict(self.JOB)], backend)[0]
        self.assertEqual(backend.stops, [None, [sel_prompts.FORCED_STOP]])  # the free turn keeps the contract's stops
        self.assertEqual((row["answer"], row["forced"], row["forced_invalid"]), ("Paris", True, False))

    def test_a_search_in_the_forced_turn_is_no_answer(self):
        backend = FakeBackend({"POOL|q": ["<think>no tags</think>", "<search> capital </search> Paris"]})
        row = sel_gpu.run_adjudication([dict(self.JOB)], backend)[0]
        self.assertEqual((row["answer"], row["answered"], row["em"], row["forced_invalid"]), ("", False, 0, True))
        self.assertEqual(sel_prompts.forced_answer_text(" Rome </answer> more"), ("Rome", False))

    def test_every_rendered_block_fits(self):
        count, clip = len, lambda text, limit: text[:limit]
        for size in (499, 500, 501, 2000):
            docs = sel_prompts.clip_docs(["A long title\n" + "x" * size], count, clip)
            self.assertLessEqual(count(sel_prompts.doc_lines(docs)), sel_prompts.BLOCK_TOKENS)


# ----------------------------------------------------------------------------- 6. training: the start rule and the logs

class Training(unittest.TestCase):
    def test_training_after_nomech_needs_the_approval(self):
        nomech = World(judge_correct={"BOTH", "POOL"}, main_correct={"BOTH"})
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            self.assertEqual(run(root, "sel-diag-run4", FakeEnv(nomech))[0]["verdict"], "CHS_GO_NOMECH")
            run(root, "sel-chs-main-run1", FakeEnv(nomech), diag_run="sel-diag-run4", approve_nomech=True)
            with self.assertRaises(Refused) as raised:
                sel_diag.precheck("train", "chs", {"main_run": "sel-chs-main-run1"}, root)
            self.assertIn("NOMECH_NOT_APPROVED", str(raised.exception))
            self.assertFalse((root / "sel-chs-train-run1").exists())
            sel_diag.precheck("train", "chs", {"main_run": "sel-chs-main-run1", "approve_nomech": True}, root)

    def test_the_train_command_takes_the_approval(self):
        captured = {}

        def fake_run_one(run_id, args, resume=False):
            captured.update(args)
            return {"verdict": "X"}, 0

        with mock.patch.object(sel_diag, "run_one", fake_run_one), mock.patch("builtins.print"):
            sel_diag.main(["train", "--id", "sel-chs-train-run1", "--main-run", "sel-chs-main-run1",
                           "--approve-nomech"])
        self.assertTrue(captured["approve_nomech"])

    def test_the_real_wrapper_logs_the_curve_fields(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "step.jsonl"
            wrapper = jia_verl.Wrapper("grpo", Tokenizer(), fake_compute_advantage, str(path))
            wrapper(make_data(ANSWERS, SCORES, UIDS), "grpo")
            line = json.loads(path.read_text())
            self.assertAlmostEqual(line["reward_mean"], sum(SCORES) / len(SCORES))
            self.assertAlmostEqual(line["score_mean"], 5 / 12)
            lengths = [min(40, len(f"<answer>{a}</answer>" if a is not None else "no tags")) for a in ANSWERS]
            self.assertAlmostEqual(line["response_length_mean"], sum(lengths) / len(lengths))
            self.assertEqual(line["response_length_max"], max(lengths))
            exported = json.loads(sel_diag.curve(path.read_bytes()).decode())
            self.assertTrue(all(sel_diag.finite(exported[key]) for key in ("reward_mean", "response_length_mean")))
            self.assertEqual(sel_diag.log_problems("x", [line]), [])

    def test_smoke_needs_the_curve_fields(self):
        sizes = FAKE_SIZES
        good = [{"step": s, "grpo_check": True, "grpo_max_abs_diff": 0.0, "adv_finite": True, "groups": sizes.batch,
                 "questions_sha256": "q", "reward_mean": 0.5, "response_length_mean": 100.0}
                for s in range(1, sizes.smoke_steps + 1)]
        self.assertEqual(sel_diag.smoke_problems({"a": good}, sizes), [])
        bad = [dict(row, response_length_mean=None) for row in good]
        self.assertTrue(sel_diag.smoke_problems({"a": bad}, sizes))
        self.assertTrue(sel_diag.log_problems("a", [dict(good[0], reward_mean=float("nan"))]))

    def test_log_tails_in_the_bundle(self):
        with tempfile.TemporaryDirectory() as scratch:
            logs = Path(scratch) / "logs"
            logs.mkdir()
            (logs / "train-sa-1.log").write_text("".join(f"line {n} é\n" for n in range(300)), encoding="utf-8")
            (logs / "worker-x-0.log").write_text("not a trainer log\n")
            tail = sel_diag.log_tails(scratch)
            self.assertTrue(tail.isascii())
            text = tail.decode()
            self.assertIn("== logs/train-sa-1.log (last 200 lines) ==", text)
            self.assertNotIn("line 99 ", text)
            self.assertIn("line 299 ", text)
            self.assertNotIn("worker", text)


# ----------------------------------------------------------------------------- 7. costs and the decomposition

class Reports(unittest.TestCase):
    def test_costs_per_data_set_and_arm(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            run(root, "sel-diag-run4", FakeEnv(CHS))
            line, _ = run(root, "sel-chs-main-run1", FakeEnv(CHS), diag_run="sel-diag-run4")
            self.assertEqual(line["verdict"], "CHS_MAIN_PASS")
            summary = read_json(root / "sel-chs-main-run1" / "main" / "summary.json")
            costs = summary["costs"]
            self.assertEqual(sorted(costs), sorted(dataset for dataset, _split in sel_core.MT_DATASETS))
            mt = sel_diag.load_lines(root / "sel-chs-main-run1" / "main" / "mt.jsonl")
            for dataset, part in costs.items():
                self.assertEqual(part["HYP"]["hyp_searches"], part["BOTH"]["hyp_searches"])
                self.assertEqual(part["MAJ16_extra"]["trajectories"],
                                 8 * sum(1 for entry in mt if entry["dataset"] == dataset))
                self.assertIn("shared_hyp_searches_run", part)
            self.assertIn("rgv8_all", summary["table"]["nq"])

    def test_the_decomposition_adds_up(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            self.assertEqual(run(root, "sel-diag-run4", FakeEnv(CHS))[0]["verdict"], "CHS_GO")
            summary = read_json(root / "sel-diag-run4" / "diag" / "summary.json")
            both = summary["decomposition"]["BOTH"]
            self.assertEqual(both["mean_minus_maj8"], summary["gates"]["G2"]["mean_both_minus_maj8"])
            shares = sum(Fraction(part["share_of_mean"]["num"], part["share_of_mean"]["den"])
                         for part in both["classes"].values())
            mean = both["mean_minus_maj8"]
            self.assertEqual(shares, Fraction(mean["num"], mean["den"]))
            self.assertEqual(both["classes"]["untriggered"]["sum_minus_maj8"]["value"], 0)
            self.assertIn("forced_turns", summary)
            self.assertIn("on_whole_documents", summary["readings"]["J4"]["descriptive"])


if __name__ == "__main__":
    unittest.main()
