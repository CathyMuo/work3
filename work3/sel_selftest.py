"""sel_diag_v1 section 5.4: the self-test (no GPU, no model, no network).

A fake world drives the real orchestrator (sel_diag.execute and chain) through every row of the decision table, the
main-table and training verdicts, the start refusals, a crash with resume and a code change. The exit code is 0 only
when every scenario reads what it should.
"""

import json
import shutil
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

from work3 import jia_g0, sel_core, sel_diag
from work3.jia_selftest import fake_facts
from work3.mv_core import EXIT_OK, Refused, StageFailed, read_json, write_json
from work3.mv_votes import credit, number
from work3.rspo_text import normalize_answer

FAKE_SIZES = sel_diag.Sizes(judge_per_set=8, t0pp_per_set=4, mt_cap=8, tq_per_set=40, reps=200, mc_subsets=50,
                            replay_check=5, batch=4, steps=3, smoke_steps=2, save_every=1, val_rows=2,
                            check_hashes=False)
TRAIN_FILE_ROWS = 300
EVAL_ROWS = {"nq": 30, "hotpotqa": 30}
OTHER_EVAL_ROWS = 12


@dataclass
class World:
    """What the fake models do. *_correct: the adjudication arms that answer the gold answer in that phase."""

    judge_correct: set = field(default_factory=set)
    t0pp_correct: set = field(default_factory=set)
    main_correct: set = field(default_factory=set)
    main_half: set = field(default_factory=set)  # right on about three quarters of the triggered pools
    empty_arms: set = field(default_factory=set)
    egs_good: bool = False
    no_headroom: bool = False
    v1_mismatch: bool = False
    v2_no_queries: bool = False
    replay_nondet: bool = False
    crash_once: bool = False
    chsrl_correct: bool = False
    nosearch_correct: bool = False
    sa_em: int = 0
    ttrl_em: int = 0
    init_em: int = 0
    no_turns: bool = False
    bad_smoke: bool = False


def fake_rows(dataset, split, count):
    return [{"question": f"Question {dataset} {split} {index}", "golden": [f"gold {dataset} {split} {index}"],
             "qkey": sel_core.sel_key("fake", dataset, split, index)} for index in range(count)]


def pattern(item, world):
    kind = int(sel_core.sel_key("pattern", item)[:8], 16) % 4
    if world.no_headroom and kind >= 2:
        return 0
    return kind


def surface_of(entry, rollout, world):
    kind = pattern(entry["item"], world)
    if kind == 0:
        return entry["golden"][0]
    if kind == 1:
        return f"wrong {entry['item']}"
    slot = rollout % 8
    if slot in (3, 4):
        return entry["golden"][0]
    if slot == 5:
        return f"other {entry['item']}"
    if slot == 6:
        return None
    return f"wrong {entry['item']}"


def record(entry, rollout, answer, with_query=True):
    key = normalize_answer(answer) if answer else None
    correct = set(sel_core.gold_keys(entry["golden"]))
    search = {"action": "search", "query": f"q {entry['item']} {rollout % 3}"}
    stop = {"action": "answer", "query": None}
    if not with_query:
        search, stop = {"action": "search"}, {"action": "answer"}
    return {"item": entry["item"], "dataset": entry["dataset"], "rollout": rollout, "greedy": rollout < 0,
            "answer": answer, "key": key or None, "em": int(bool(key) and key in correct), "closing_answer": False,
            "n_search": 1, "mean_logprob": -0.5, "gen_tokens": 10, "turns": [search, stop]}


class FakeEnv:
    name = "fake"

    def __init__(self, world):
        self.world = world
        self.crashed = False

    def gpu_refusals(self):
        return []

    def devices(self):
        return ["0", "1", "2", "3"]

    def stop_services(self):
        pass

    def backend(self, args):
        return {"policy": "/fake/policy", "e5": "/fake/e5", "corpus": "/fake/corpus", "offsets": "/fake/offsets",
                "shards": [], "expected_manifest": {}}

    def read_rows(self, args, dataset, split):
        if split == "train":
            count = TRAIN_FILE_ROWS
        else:
            count = EVAL_ROWS.get(dataset, OTHER_EVAL_ROWS)
        rows = fake_rows(dataset, split, count)
        label = f"{dataset}/{split}"
        digest = jia_g0.V1_DATA_SHA256.get(label, sel_core.sel_key("file", label))
        return rows, {"sha256": digest, "rows": count}, {row["qkey"] for row in rows}

    def jia_run(self, args, label):
        world, sizes = self.world, FAKE_SIZES
        offset = 0 if label == "v1" else sizes.judge_per_set
        e0, t0 = [], []
        for dataset, split in (("nq", "test"), ("hotpotqa", "dev")):
            rows = fake_rows(dataset, split, EVAL_ROWS[dataset])[offset:offset + sizes.judge_per_set]
            e0 += [sel_core.entry_of(dataset, row) for row in rows]
            rows = fake_rows(dataset, "train", TRAIN_FILE_ROWS)[offset:offset + sizes.judge_per_set]
            t0 += [sel_core.entry_of(dataset, row) for row in rows]
        with_query = not (world.v2_no_queries and label == "v2")
        records = [record(entry, rollout, surface_of(entry, rollout, world), with_query)
                   for entry in e0 for rollout in range(sel_core.K_FULL)]
        total_pass, total_maj = Fraction(0), Fraction(0)
        for entry in e0:
            keys = [row["key"] for row in records if row["item"] == entry["item"]]
            correct = set(sel_core.gold_keys(entry["golden"]))
            total_pass += int(any(key in correct for key in keys if key))
            total_maj += credit(keys, correct)
        maj = total_maj / len(e0)
        if world.v1_mismatch and label == "v1":
            maj += Fraction(1, 1000)
        reading = {"questions": len(e0), "pass@64": number(total_pass / len(e0)), "maj@64": number(maj)}
        return {"e0": e0, "t0": t0, "records": records, "summary": {"readings": {"all": reading}}}

    # GPU tasks --------------------------------------------------------------
    def run_gpu(self, ctx, phase, task, jobs, extra, policy):
        world = self.world
        if world.crash_once and phase == "judge-adjudicate" and not self.crashed:
            self.crashed = True
            raise StageFailed("WORKER_CRASH", "injected crash (self-test)")
        if task == "sample":
            rows = []
            for job in jobs:
                for rollout in range(extra["samples"]):
                    rows.append(record(job, rollout, surface_of(job, rollout, world)))
                if extra.get("greedy"):
                    rows.append(record(job, -1, self.greedy_answer(job, phase)))
            return rows
        if task == "closed":
            return [{"item": job["item"], "answer": "none", "em": 0} for job in jobs]
        if task == "replay_check":
            return [{"id": job["id"], "query": job["query"], "first": ["a"], "second": ["b" if world.replay_nondet
                                                                                       else "a"],
                     "same": not world.replay_nondet} for job in jobs]
        if task == "replay":
            rows = []
            for job in jobs:
                row = {"id": job["id"], "item": job["item"], "rollout": job["rollout"],
                       "shown": [[f"d {query} {j}" for j in range(3)] for query in job["queries"]], "rgv": [1, 1]}
                if job.get("golden") is not None:
                    row.update(eligible=True, hit=job["rollout"] % 2 == 0)
                rows.append(row)
            return rows
        if task == "retrieve":
            return [{"id": job["id"], "query": job["query"], "docs": [f"h {job['query']} {j}" for j in range(3)]}
                    for job in jobs]
        if task == "adjudicate":
            if any(job.get("hyp") and "hyp_docs" not in job for job in jobs):
                raise StageFailed("NO_HYP_DOCS", "an HYP job reached adjudication without its batched retrieval")
            return [self.adjudicate(job, phase) for job in jobs]
        if task == "score":
            rows = []
            for job in jobs:
                correct = set(sel_core.gold_keys(job.get("golden") or self.golden_of(ctx, job["item"])))
                searched = sel_diag.searched_trajectories(job)  # one delta per trajectory with a search
                deltas = {cand["key"]: [(5.0 if cand["key"] in correct else -5.0) if world.egs_good else 0.0] * searched
                          for cand in job["cands"]}
                rows.append({"id": job["id"], "item": job["item"], "logprobs": {}, "deltas": deltas})
            return rows
        if task == "build":
            return [{"id": job["id"], "item": job["item"], "prompt": f"PROMPT {job['item']}", "tokens": 100,
                     "kept": [], "golden": job["golden"]} for job in jobs]
        raise ValueError(task)

    def golden_of(self, ctx, item):
        for name in ("judge.jsonl", "t0pp.jsonl", "mt.jsonl"):
            path = ctx.work / name
            if path.is_file():
                for entry in sel_diag.load_lines(path):
                    if entry["item"] == item:
                        return entry["golden"]
        return []

    def greedy_answer(self, job, phase):
        world = self.world
        good = {"eval-sa": world.sa_em, "eval-ttrl": world.ttrl_em, "eval-init": world.init_em,
                "eval-gold": 1}
        for prefix, value in good.items():
            if phase.startswith(prefix + "-"):
                return job["golden"][0] if value else f"wrong {job['item']}"
        return job["golden"][0] if pattern(job["item"], self.world) in (0, 2) else f"wrong {job['item']}"

    def adjudicate(self, job, phase):
        world, arm = self.world, job["arm"]
        if phase.startswith("eval-chsrl"):
            right = world.chsrl_correct
        elif phase.startswith("eval-nosearch"):
            right = world.nosearch_correct
        elif phase.startswith("judge"):
            right = arm in world.judge_correct
        elif phase.startswith("t0pp"):
            right = arm in world.t0pp_correct
        else:
            right = arm in world.main_correct or (arm in world.main_half and
                                                  int(sel_core.sel_key("half", job["item"])[:8], 16) % 4 != 0)
        answer = job["golden"][0] if right else f"wrong {job['item']}"
        if arm in world.empty_arms:
            answer = ""
        correct = set(sel_core.gold_keys(job["golden"]))
        return {"id": job["id"], "item": job["item"], "arm": arm, "answer": answer,
                "answered": sel_core.answered(answer), "em": sel_core.em_of(answer, correct), "forced": False,
                "kept": [], "searches": 0, "prompt_tokens": 100, "gen_tokens": 20}

    # training ---------------------------------------------------------------
    def probe(self, args, directory):
        facts = fake_facts("ok")
        if self.world.no_turns:
            facts["config"]["keys"] = [key for key in facts["config"]["keys"] if key != "max_turns"]
            facts["script"]["overrides"] = [item for item in facts["script"]["overrides"] if item[0] != "max_turns"]
        return facts

    def prepare(self, ctx, rows, out_dir, seed, count, val_rows):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"rows": len(rows), "train": count, "val": val_rows, "seed": seed}

    def train(self, ctx, label, data_dir, seed, extras, smoke, stub_level=None):
        steps = ctx.sizes.smoke_steps if smoke else ctx.sizes.steps
        rows = [{"step": step, "grpo_check": not self.world.bad_smoke, "grpo_max_abs_diff": 0.0, "adv_finite": True,
                 "groups": ctx.sizes.batch, "questions_sha256": f"q{step}", "reward_mean": 0.5,
                 "score_mean": 0.5, "response_length_mean": 120.0}
                for step in range(1, steps + 1)]
        directory = ctx.work / label / "ckpt" / f"global_step_{steps}"
        directory.mkdir(parents=True, exist_ok=True)
        return {"rows": rows, "nan": [], "checkpoint": str(directory), "steps": [steps], "overrides": [],
                "start_step": 0}

    def export(self, ctx, label):
        return f"/fake/model/{label}"


# ----------------------------------------------------------------------------- scenarios

ALL = {"POOL", "HYP", "BOTH", "VERIFY", "USC", "EXT"}
DIAG = {
    "v1_mismatch": (World(v1_mismatch=True), "INFEASIBLE_DIAG"),
    "v2_no_queries": (World(v2_no_queries=True), "INFEASIBLE_DIAG"),
    "replay_nondeterministic": (World(replay_nondet=True), "INFEASIBLE_DIAG"),
    "untestable": (World(judge_correct={"BOTH"}, empty_arms={"HYP"}), "UNTESTABLE_DIAG"),
    "no_headroom": (World(no_headroom=True), "UNTESTABLE_NO_HEADROOM"),
    "chs_go": (World(judge_correct={"BOTH", "HYP"}), "CHS_GO"),
    "pool_suffices": (World(judge_correct={"BOTH", "POOL"}, t0pp_correct={"POOL"}), "SA_GO"),
    "nomech": (World(judge_correct={"BOTH", "POOL"}), "CHS_GO_NOMECH"),
    "sa_go": (World(judge_correct={"POOL"}, t0pp_correct={"POOL"}), "SA_GO"),
    "egs_go": (World(egs_good=True), "EGS_GO"),
    "stop": (World(), "SEL_STOP"),
}


def diag_run(root, world, name="sel-diag-run1"):
    line, code = sel_diag.execute(name, {"settings": {}}, env=FakeEnv(world), sizes=FAKE_SIZES, root=root)
    return line, code


def follow(root, world, kind, name, extra, sizes=FAKE_SIZES):
    try:
        return sel_diag.execute(name, {"settings": {}, **extra}, env=FakeEnv(world), sizes=sizes, root=root)
    except Refused as error:
        return {"verdict": "REFUSED", "reason": str(error)}, 2


def scenario_results(base):
    results = []

    def check(name, got, want, detail=None):
        results.append({"scenario": name, "got": got, "expected": want, "ok": got == want, "detail": detail})

    for name, (world, want) in DIAG.items():
        root = base / name
        line, _code = diag_run(root, world)
        check(f"diag/{name}", line["verdict"], want, line.get("reason"))
    # crash in D_ARMS, then resume with the same code
    root = base / "resume"
    world = World(judge_correct={"BOTH", "HYP"}, crash_once=True)
    env = FakeEnv(world)
    line, _ = sel_diag.execute("sel-diag-run1", {"settings": {}}, env=env, sizes=FAKE_SIZES, root=root)
    check("diag/crash", line["verdict"], "INCOMPLETE")
    line, _ = sel_diag.execute("sel-diag-run1", {"settings": {}}, env=env, sizes=FAKE_SIZES, root=root, resume=True)
    check("diag/resume", line["verdict"], "CHS_GO")
    # a code change refuses resume
    inputs = root / "sel-diag-run1" / "inputs.json"
    data = read_json(inputs)
    data["fingerprint"] = "changed"
    write_json(inputs, data)
    try:
        sel_diag.execute("sel-diag-run1", {"settings": {}}, env=env, sizes=FAKE_SIZES, root=root, resume=True)
        check("diag/code_changed", "RAN", "REFUSED")
    except Refused:
        check("diag/code_changed", "REFUSED", "REFUSED")
    # main tables
    chs = World(judge_correct={"BOTH", "HYP"}, main_correct={"BOTH"})
    for name, world, want in (("main_pass", chs, "CHS_MAIN_PASS"),
                              ("main_fail", replace(chs, main_correct=set()), "CHS_MAIN_FAIL"),
                              ("main_untestable", replace(chs, empty_arms={"BOTH"}), "UNTESTABLE_MAIN")):
        root = base / name
        diag_run(root, replace(world, empty_arms=set()))
        line, _ = follow(root, world, "main", "sel-chs-main-run1", {"diag_run": "sel-diag-run1"})
        check(f"main/{name}", line["verdict"], want, line.get("reason"))
    root = base / "not_selected"
    diag_run(root, chs)
    line, _ = follow(root, chs, "main", "sel-sa-main-run1", {"diag_run": "sel-diag-run1"})
    check("main/not_selected", line["verdict"], "REFUSED", line.get("reason"))
    root = base / "main_nomech"
    nomech = World(judge_correct={"BOTH", "POOL"}, main_correct={"BOTH"})
    diag_run(root, nomech)
    line, _ = follow(root, nomech, "main", "sel-chs-main-run1", {"diag_run": "sel-diag-run1"})
    check("main/nomech_refused", line["verdict"], "REFUSED", line.get("reason"))
    line, _ = follow(root, nomech, "main", "sel-chs-main-run2", {"diag_run": "sel-diag-run1", "approve_nomech": True})
    check("main/nomech_approved", line["verdict"], "CHS_MAIN_PASS", line.get("reason"))
    # v1.2 (2.10 row 5): training after CHS_GO_NOMECH needs --approve-nomech too
    line, _ = follow(root, nomech, "train", "sel-chs-train-run1", {"main_run": "sel-chs-main-run2"})
    check("train/nomech_refused", line["verdict"], "REFUSED", line.get("reason"))
    line, _ = follow(root, nomech, "train", "sel-chs-train-run2", {"main_run": "sel-chs-main-run2",
                                                                    "approve_nomech": True})
    check("train/nomech_approved", line["verdict"] != "REFUSED", True, line.get("reason"))
    # CHS training
    half = replace(chs, main_correct=set(), main_half={"BOTH"})
    for name, world, want, sizes in (
            ("chs_train_go", replace(half, chsrl_correct=True), "CHS_TRAIN_GO", FAKE_SIZES),
            ("chs_train_nosearch", replace(half, chsrl_correct=True, nosearch_correct=True), "CHS_TRAIN_NOSEARCH",
             FAKE_SIZES),
            ("chs_train_fail", chs, "CHS_TRAIN_FAIL", FAKE_SIZES),
            ("episodes_short", chs, "INFEASIBLE_TRAIN", replace(FAKE_SIZES, steps=100)),
            ("trainer_keys", replace(chs, no_turns=True), "INFEASIBLE_TRAIN", FAKE_SIZES),
            ("smoke", replace(chs, bad_smoke=True), "INFEASIBLE_TRAIN", FAKE_SIZES)):
        root = base / name
        diag_run(root, world)
        follow(root, world, "main", "sel-chs-main-run1", {"diag_run": "sel-diag-run1"})
        line, _ = follow(root, world, "train", "sel-chs-train-run1", {"main_run": "sel-chs-main-run1"}, sizes)
        check(f"train/{name}", line["verdict"], want, line.get("reason"))
    # SA training
    sa = World(judge_correct={"POOL"}, t0pp_correct={"POOL"}, main_correct={"POOL"})
    for name, world, want in (("sa_train_go", replace(sa, sa_em=1), "SA_TRAIN_GO"),
                              ("sa_train_noadv", replace(sa, sa_em=1, ttrl_em=1), "SA_TRAIN_NOADV"),
                              ("sa_train_fail", sa, "SA_TRAIN_FAIL")):
        root = base / name
        diag_run(root, world)
        follow(root, world, "main", "sel-sa-main-run1", {"diag_run": "sel-diag-run1"})
        line, _ = follow(root, world, "train", "sel-sa-train-run1", {"main_run": "sel-sa-main-run1"})
        check(f"train/{name}", line["verdict"], want, line.get("reason"))
    # chain
    for name, world, want in (("chain_main_fail", World(judge_correct={"BOTH", "HYP"}), ["CHS_GO", "CHS_MAIN_FAIL"]),
                              ("chain_stop", World(), ["SEL_STOP"]),
                              ("chain_full", replace(chs, main_correct=set(), main_half={"BOTH"},
                                                     chsrl_correct=True), ["CHS_GO", "CHS_MAIN_PASS",
                                                                               "CHS_TRAIN_GO"])):
        root = base / name
        env = FakeEnv(world)

        class Namespace:
            id_prefix, stop_after = "sel", None

        def one(run_id, args, root=root, env=env):
            try:
                return sel_diag.execute(run_id, args, env=env, sizes=FAKE_SIZES, root=root)
            except Refused as error:
                return {"verdict": "REFUSED", "reason": str(error)}, 2

        original = sel_diag.build_args
        sel_diag.build_args = lambda namespace: {"settings": {}}
        try:
            line, _ = sel_diag.chain(Namespace(), execute_one=one)
        finally:
            sel_diag.build_args = original
        check(f"chain/{name}", [item["verdict"] for item in line["chain"]], want)
    return results


def run(out):
    out = Path(out)
    base = out / "runs"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    results = scenario_results(base)
    ok = all(item["ok"] for item in results)
    summary = {"protocol": sel_core.PROTOCOL, "selftest": "PASS" if ok else "FAIL", "scenarios": len(results),
               "failed": [item for item in results if not item["ok"]]}
    write_json(out / "selftest.json", {**summary, "results": results})
    return summary, EXIT_OK if ok else 1


if __name__ == "__main__":
    import sys

    line, code = run(sys.argv[1] if len(sys.argv) > 1 else "/tmp/sel-selftest")
    print(json.dumps(line, default=str))
    sys.exit(code)
