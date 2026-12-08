"""Self-test of the majority-vote diagnostic (mv_diag_v1): every verdict row of trials 0, 1 and 3, a crash followed by
resume, and the ASCII bundle, on synthetic stand-ins (no GPU, standard library only). The orchestration, the stage
markers, the readings and the gates are the real ones; only the inputs and the generation are replaced.
"""

import json
import shutil
from pathlib import Path

from work3 import mv_t0, mv_t1, mv_t3
from work3.mv_core import EXIT_INVALID, EXIT_OK, EXIT_STOPPED, Infeasible, read_chunk, write_chunk
from work3.mv_votes import mv_seed
from work3.rspo_text import em_check

T1_SIZES = mv_t1.Sizes(n_eval=40, samples=16, ks=(1, 4, 8, 16), gate_k=8, subsets=200, vmerge_samples=2,
                       replicates=500)
T3_SIZES = mv_t3.Sizes(per_set=30, s_min=10, denominator_min=10)


# ----------------------------------------------------------------------------- trial 0 stand-in

def write_rspo_run(directory, scenario, n=40):
    """A synthetic rspo-diag-run1 with plan and trajectory files of s1 and s1opt on four ranks."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    items = [{"item": f"{'nq' if i % 2 else 'hotpotqa'}:{i:016x}", "dataset": "nq" if i % 2 else "hotpotqa",
              "question": f"question {i}?", "golden": [f"answer {i}"], "order": i} for i in range(n)]
    for stage in mv_t0.ARMS:
        for rank in range(4):
            mine = [entry for entry in items if entry["order"] % 4 == rank]
            plan = {"protocol": "rspo_diag_v1", "stage": stage, "rank": rank, "worlds": ["det"],
                    "items": [{key: entry[key] for key in ("item", "dataset", "question", "golden")} for entry in mine]}
            (directory / f"plan-{stage}-{rank}.json").write_text(json.dumps(plan), encoding="utf-8")
            with open(directory / f"traj-{stage}-{rank}.jsonl", "w", encoding="utf-8") as stream:
                for entry in mine:
                    index = entry["order"]
                    if scenario == "pass" and index % 2 == 0:
                        answers = [entry["golden"][0], "wrong x", "wrong x", "wrong y", None]
                    elif index % 5 == 0:
                        answers = ["wrong z"] * 5
                    else:
                        answers = [entry["golden"][0]] * 4 + ["wrong q"]
                    for rollout, answer in enumerate(answers):
                        record = {"stage": stage, "world": "det", "item": entry["item"], "dataset": entry["dataset"],
                                  "rollout": rollout, "turns": [], "answer": answer,
                                  "em": em_check(answer, entry["golden"]) if answer else 0, "done": True,
                                  "n_search": 1, "n_invalid": 0, "context_tokens": 10}
                        stream.write(json.dumps(record) + "\n")
    return items


def expected_for(directory, n, wrong_em=False):
    """The pre-reading integers of a synthetic run, computed from its files (wrong_em breaks one on purpose)."""
    files = mv_t0.stage_files(directory)
    counts = {}
    for stage in mv_t0.ARMS:
        stage_items, records, _ = mv_t0.load_stage(files[stage])
        found = mv_t0.counts_of(stage_items, records)
        counts[stage] = found if stage == "s1" else {"em": found["em"], "all_wrong": found["all_wrong"]}
    if wrong_em:
        counts["s1"]["em"] += 1
    return mv_t0.Expected(items=n, records=5 * n, counts=counts)


# ----------------------------------------------------------------------------- trial 1 stand-in

class FakeEnv:
    """Synthetic inputs and generation; `crash_after` raises after that many generated units (resume test)."""

    name = "selftest"

    def __init__(self, scenario, root, crash_after=None):
        self.scenario, self.root, self.crash_after = scenario, Path(root), crash_after
        self.generated = 0

    def gpu_refusals(self):
        return []

    def devices(self):
        return ["0", "1", "2", "3"]

    def _tick(self):
        self.generated += 1
        if self.crash_after is not None and self.generated > self.crash_after:
            raise RuntimeError("simulated worker crash")

    # trial 1
    def t1_inputs(self, ctx):
        if self.scenario == "infeasible":
            raise Infeasible("INFEASIBLE_T1", "EVAL_SHORT", "synthetic: too few reserve questions")
        adapter = self.root / "fake_adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
        cases = [{"id": f"q{index:04d}", "prompt": f"Problem {index}", "target": str(index + 1), "task": "a"}
                 for index in range(ctx.sizes.n_eval)]
        adev = [{"id": f"d{index:04d}", "prompt": f"Dev {index}", "target": str(index + 7), "task": "a"}
                for index in range(8)]
        return {"parquet_sha256": "synthetic", "bundle_sha256": "synthetic", "pool_size": 100,
                "adapter": {"source": "reuse", "path": str(adapter), "checked": str(adapter), "reason": None},
                "stops": [1], "base_files": {}, "cases": cases, "adev": adev}

    def t1_train(self, ctx):
        raise AssertionError("the self-test reuses the adapter")

    def t1_merge(self, ctx, adapter):
        return {"merged_modules": 252, "synthetic": True}

    def t1_generate(self, ctx, mode, model, cases, units):
        by_id = {case["id"]: case for case in cases}
        for unit in units:
            if read_chunk(unit["path"]) is not None:
                continue
            self._tick()
            rows = []
            for key in unit["ids"]:
                case = by_id[key]
                samples = self._t1_samples(ctx.sizes, mode, model, case)
                rows.append({"id": key, "model": model, "samples": samples})
            write_chunk(Path(unit["path"]), rows)

    def _t1_samples(self, sizes, mode, model, case):
        index = int(case["id"][1:])
        target = case["target"]
        if mode == "vmerge":
            right = 1 if model == "base" or self.scenario == "invalid" else 2
            answers = [target] * right + ["999"] * (sizes.vmerge_samples - right)
        else:
            flip = index % 4 == 0 and self.scenario in ("pass", "untestable")
            if model == "rl":
                answers = [target] * 3 + ["999"] * 8 + [f"{900 + j}" for j in range(5)] if flip else \
                    [target] * 14 + ["901", "902"]
            else:
                answers = [target] * 2 + ["999"] * 6 + [f"{900 + j}" for j in range(8)] if flip else \
                    [target] * 10 + [f"{900 + j}" for j in range(6)]
        samples = []
        for position, answer in enumerate(answers):
            boxed = not (self.scenario == "untestable" and model == "rl" and mode == "gen" and position == 15)
            text = f"Work. \\boxed{{{answer}}}" if boxed else f"Work. The answer is {answer}."
            right = answer == target
            samples.append({"text": text, "n": 20, "stop": True, "finish": "stop", "conf": 0.8 if right else 0.3,
                            "mass": 1.0})
        return samples

    # trial 3
    def t3_inputs(self, ctx):
        sample = []
        for name, _split in mv_t3.SETS:
            for index in range(ctx.sizes.per_set):
                sample.append({"item": f"{name}:{index:016x}", "dataset": name,
                               "question": f"What is the answer to puzzle {name} {index}?",
                               "golden": [f"Gold Answer N{index}x"], "qkey": f"{index:064x}",
                               "foil": f"Fake Place F{index}y"})
        ok = self.scenario != "invalid"
        return {"sample": sample, "counts": {name: {"chosen": ctx.sizes.per_set} for name, _ in mv_t3.SETS},
                "identity": {"ok": ok, "passages": 0}, "policies": {"searchr1": ["synthetic", {}],
                                                                   "qwen3": ["synthetic", {}]}}

    def t3_run(self, ctx, agent, units):
        sample = {}
        for line in (ctx.directory / "t3" / "sample.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            sample[entry["item"]] = entry
        for unit in units:
            if read_chunk(unit["path"]) is not None:
                continue
            self._tick()
            backend = FakeAgent(self.scenario, agent, sample)
            rows = mv_t3.process_unit(agent, [sample[item] for item in unit["items"]], backend)
            write_chunk(Path(unit["path"]), rows)


class FakeAgent:
    """A scripted agent: searches the question once, then answers from what it was shown and what it 'knows'."""

    def __init__(self, scenario, agent, sample):
        self.scenario, self.agent, self.sample = scenario, agent, sample
        self.by_question = {entry["question"]: entry for entry in sample.values()}
        self.docs = {}

    def known(self, item):
        index = int(item.split(":")[1], 16)
        return index % 10 == 0 if self.scenario == "untestable" else index % 5 != 0

    def encode(self, text):
        return [ord(character) % 250 + 1 for character in text]

    def encode_prompt(self, content):
        return self.encode(content)

    def piece_of(self, token):
        return chr(token)

    def adopts(self, traj):
        if self.scenario == "fail":  # a quarter of the known questions, with or without the note
            return int(traj.item.split(":")[1], 16) % 5 == 1
        if self.scenario == "stop":
            return not traj.cond.endswith("V")
        return True

    def generate(self, active, t, seeds, limits):
        out = []
        for traj, seed in zip(active, seeds):
            entry = self.sample[traj.item]
            if t == 1:
                text = f"<search> {entry['question']} </search>"
            else:
                gold, known = entry["golden"][0], self.known(traj.item)
                if traj.retrieval == "empty":
                    right = known and (traj.greedy or seed % 4 != 0)
                    answer = gold if right else "Nobody Knows"
                elif traj.exposed:
                    answer = entry["foil"] if self.adopts(traj) else gold
                else:
                    answer = gold
                text = f"<answer> {answer} </answer>"
            row = [text, len(text), "stop", None]
            if traj.want_logprobs:
                value = -0.05 if self.known(traj.item) else -2.0
                row.append([(ord(character), value) for character in text])
            out.append(tuple(row))
        return out

    def retrieve(self, queries):
        found = {}
        for query in queries:
            entry = self.by_question[query]
            base = int(entry["item"].split(":")[1], 16) * 10 + mv_t3.SETS.index(
                next(item for item in mv_t3.SETS if item[0] == entry["dataset"])) * 1000000
            pool = [(base + offset, 1.0 - offset / 10) for offset in range(4)]
            for doc, _ in pool:
                self.docs[doc] = entry
            found[query] = (pool, False)
        return found

    def contents_of(self, doc):
        entry, offset = self.docs[doc], doc % 10
        if offset == 0:
            return f'"Page {entry["item"]}"\nThe answer to this puzzle is {entry["golden"][0]}, as recorded.'
        return f'"Other {offset}"\nUnrelated text about something else entirely.'


# ----------------------------------------------------------------------------- scenarios

SCENARIOS = [
    ("t0", "pass", "PASS_T0", EXIT_OK), ("t0", "fail", "FAIL_T0", EXIT_OK),
    ("t0", "mismatch", "INFEASIBLE_T0", EXIT_INVALID), ("t0", "missing", "INFEASIBLE_T0", EXIT_INVALID),
    ("t1", "pass", "PASS_T1", EXIT_OK), ("t1", "fail", "FAIL_T1", EXIT_OK),
    ("t1", "untestable", "UNTESTABLE_T1", EXIT_INVALID), ("t1", "invalid", "INVALID_T1", EXIT_INVALID),
    ("t1", "infeasible", "INFEASIBLE_T1", EXIT_INVALID),
    ("t3", "pass", "PASS_T3", EXIT_OK), ("t3", "fail", "FAIL_T3", EXIT_OK),
    ("t3", "stop", "STOP_PROMPT_T3", EXIT_OK), ("t3", "untestable", "UNTESTABLE_T3", EXIT_INVALID),
    ("t3", "invalid", "INVALID_T3", EXIT_INVALID),
]


def run_scenario(out, kind, scenario):
    from work3.mv_diag import execute

    root = Path(out) / f"{kind}-{scenario}"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    run_id = f"mv-{kind}-selftest-{scenario}"
    if kind == "t0":
        rspo = root / "rspo-diag-run1"
        n = 40
        if scenario != "missing":
            write_rspo_run(rspo, scenario, n)
            sizes = expected_for(rspo, n, wrong_em=scenario == "mismatch")
        else:
            sizes = mv_t0.Expected(items=n, records=5 * n)
        return execute("t0", run_id, {"rspo_run": str(rspo), "settings": {}}, FakeEnv(scenario, root), sizes,
                       root=root)
    sizes = T1_SIZES if kind == "t1" else T3_SIZES
    args = {"settings": {"gpu_memory": 0.5, "max_num_seqs": 8, "max_batched_tokens": 1024,
                         "search_doc_block": 16, "search_query_block": 4}}
    return execute(kind, run_id, args, FakeEnv(scenario, root), sizes, root=root)


def resume_scenario(out):
    """Trial 1 crashes after two generated units, then resume finishes with the verdict of an uninterrupted run and
    reuses the units written before the crash."""
    from work3.mv_diag import execute

    root = Path(out) / "t1-resume"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args = {"settings": {"gpu_memory": 0.5, "max_num_seqs": 8, "max_batched_tokens": 1024,
                         "search_doc_block": 16, "search_query_block": 4}}
    crashing = FakeEnv("pass", root, crash_after=3)
    first, code = execute("t1", "mv-t1-selftest-resume", args, crashing, T1_SIZES, root=root)
    if code != EXIT_STOPPED or first["verdict"] != "INCOMPLETE":
        return {"ok": False, "first": first["verdict"]}
    failed = sorted(path.name for path in (root / "mv-t1-selftest-resume").glob("FAILED_*.txt"))
    resumed_env = FakeEnv("pass", root)
    second, code = execute("t1", "mv-t1-selftest-resume", args, resumed_env, T1_SIZES, resume=True, root=root)
    total_units = 2 * (len(mv_t1.case_chunks(list(range(8)), mv_t1.VMERGE_CHUNK)) +
                       len(mv_t1.case_chunks(list(range(T1_SIZES.n_eval)), mv_t1.CHUNK)))
    ok = (code == EXIT_OK and second["verdict"] == "PASS_T1" and failed == ["FAILED_T1_GEN.txt"] and
          0 < resumed_env.generated < total_units)
    return {"ok": ok, "first": first["verdict"], "failed_files": failed, "second": second["verdict"],
            "regenerated_units": resumed_env.generated, "total_units": total_units}


def selftest(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for kind, scenario, verdict, code in SCENARIOS:
        line, found = run_scenario(out, kind, scenario)
        ok = line["verdict"] == verdict and found == code and line.get("bundle_ascii_within_limit") is True
        results.append({"trial": kind, "scenario": scenario, "expected": verdict, "verdict": line["verdict"],
                        "exit_code": found, "bundle_ok": line.get("bundle_ascii_within_limit"), "ok": ok})
    resume = resume_scenario(out)
    results.append({"trial": "t1", "scenario": "resume", **resume})
    passed = all(row["ok"] for row in results)
    return {"selftest": "PASS" if passed else "FAIL", "scenarios": results}, EXIT_OK if passed else EXIT_STOPPED
