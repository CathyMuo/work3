"""reach_diag_v1 section 6.5: the self-test (no GPU, no model, no network).

A fake world drives the real orchestrator (reach_diag.execute and chain) and the real GPU-side task functions
(reach_gpu, against a fake backend with a reversible word-level tokenizer) through every row of the decision table,
the technical stops, the start refusals, a crash with resume, a code change and the descriptive runs. The fake trainer
rebuilds every training prefix with reach_train.tokenized, so the recorded prefix lengths are checked too. The exit
code is 0 only when every scenario reads what it should.
"""

import argparse
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

from work3 import jia_g0, reach_core, reach_diag, reach_gpu, reach_train
from work3.mv_core import EXIT_OK, InputsFailed, Refused, StageFailed, json_lines, read_json, write_json
from work3.rspo_text import item_key

SIZES = reach_diag.Sizes(d1_per_set=30, d3_per_set=30, d2_per_set=40, p_per_set=30, d1m=30, replay_check=5,
                         q1_min=4, q1_min_desc=2, qe_min=4, np_min=3, yield_min=6, ns_min=3, arm_cap=200, retain=60,
                         reps=200, examples=3, smoke_examples=4, smoke_gen=2, steps=3, warmup=1,
                         check_hashes=False)
TRAIN_ROWS, EVAL_ROWS, OTHER_ROWS = 4000, 2100, 80
KINDS = ("CORRECT", "CORRECT", "NOANS", "R0M", "R0E", "R0E", "R1", "R1", "R2", "INELIG")
WRONG = "pelto ramu"
HINT_MARK = "Hint: the answer to the question is"
PIECE = re.compile(r"\s+|\w+|[^\w\s]")
VOCAB, PIECES, REGISTRY = {}, [], {}


# ----------------------------------------------------------------------------- the fake world

@dataclass
class World:
    """What the fake model and the fake environment do; the defaults pass both stages in both directions."""

    r1_off: bool = False  # the R1 kind finds nothing (H_FAIL_P1)
    no_placebo: bool = False  # no unreachable candidate next to e* (n_p = 0)
    placebo_reads: bool = False  # the placebo branch answers right as often (H-P2 fails)
    hqr_reads: bool = True
    d2_relabel_wrong: bool = False  # no HQR examples on D2 (H_FAIL_YIELD)
    r0e_off: bool = False  # the R0E kind answers like R0M (E_FAIL_P1)
    egr_writes: bool = True  # hinted turns cite and answer (E-P2)
    hint_mentions: bool = False
    hqr_learns: bool = True
    pla_learns: bool = False  # PLA as good as HQR (H_FAIL_MECH)
    hqr_em_drop: bool = False
    egr_learns: bool = True
    egr_em_drop: bool = False
    replay_nondet: bool = False  # V1
    invalid_actions: bool = False  # V2
    v3_break: bool = False  # V3
    v4_break: bool = False  # V4
    title_word: str = ""  # before the code in the titles of uncut gold pages (V4 with NFD titles: "Go\u0301mez")
    v5_bad: set = field(default_factory=set)  # arms whose training self-check fails (V5)
    v6_bad: bool = False  # an evaluation row goes missing (V6)
    smoke_bad: set = field(default_factory=set)  # "diag" and/or "probe"
    missing_file: bool = False
    crash_phase: str = None


def kind_of(item):
    return KINDS[int(reach_core.reach_key("fake-kind", item)[:8], 16) % len(KINDS)]


def code_of(item):
    digest = reach_core.reach_key("fake-code", item)
    return "".join(chr(97 + int(char, 16) % 26) for char in digest[:6]).capitalize()


def fake_rows(dataset, split, count):
    rows = []
    for index in range(count):
        qkey = reach_core.reach_key("fake-q", dataset, split, index)
        item = item_key(dataset, qkey)
        code = code_of(item)
        REGISTRY[code] = kind_of(item)
        golden = ["yes"] if kind_of(item) == "INELIG" else [f"Zorbin {code}"]
        rows.append({"question": f"Question {dataset} {split} {index} about the topic", "golden": golden,
                     "qkey": qkey})
    return rows


def encode(text):
    """Word-level ids of the NFC form of the text: like the real tokenizer, it composes decomposed characters, so a
    decomposed title comes back composed from decode."""
    out = []
    for piece in PIECE.findall(unicodedata.normalize("NFC", text)):
        index = VOCAB.get(piece)
        if index is None:
            index = VOCAB[piece] = len(PIECES)
            PIECES.append(piece)
        out.append(index)
    return out


def decode(ids):
    return "".join(PIECES[index] for index in ids)


def gold_sentence(code):
    return f"The record says Zorbin {code} is the answer here for everyone to read today."


def contents(doc):
    kind, code, number = (doc.split(":") + ["", ""])[:3]
    if kind == "gold":
        tail = " filler" * 400 if code[1] < "m" else ""  # half of the gold pages are cut in the observation
        return f'"Gold page {code}"\n{gold_sentence(code)}{tail}'
    return f'"Plain page {code} {number}"\nNothing useful is written in this plain page number {number}.'


def route(query, world):
    """The fake index: the gold page for the queries that should reach it, plain pages otherwise."""
    match = re.search(r"Kalver ([A-Z][a-z]{5})", query)
    found = re.search(r"\bfind ([A-Z][a-z]{5})", query)
    code = (match or found).group(1) if (match or found) else "Nocode"
    plain = [f"plain:{code}:{j}" for j in (1, 2, 3)]
    kind = REGISTRY.get(code)
    if match and kind == "R1" and not world.r1_off:
        return [f"gold:{code}"] + plain[:2]
    if found and kind in ("CORRECT", "R0M", "R0E"):
        return [f"gold:{code}"] + plain[:2]
    return plain


class FakeBackend:
    def __init__(self, world, policy, task):
        self.world, self.task, self.calls = world, task, 0
        self.arm = Path(str(policy)).name if "/models/" in str(policy).replace("\\", "/") else "BASE"

    def encode(self, text):
        return encode(text)

    def decode(self, ids):
        text = decode(ids)
        if self.world.v4_break and self.task == "cont":
            text = text.replace("Hint:", "")
        return text

    def encode_prompt(self, content):
        drift = " drift" if self.world.v3_break and self.task == "cont" else ""
        return encode("<|im_start|>user\n" + content + drift + "<|im_end|>\n<|im_start|>assistant\n")

    def contents_of(self, doc):
        text = contents(doc)
        if self.world.title_word and doc.startswith("gold:") and "filler" not in text:
            text = text.replace('"Gold page ', f'"Gold page {self.world.title_word} ', 1)
        return text

    def retrieve(self, queries):
        self.calls += 1
        out = {}
        for query in queries:
            docs = route(query, self.world)
            if self.world.replay_nondet and self.calls % 2 == 0:
                docs = docs[::-1]
            out[query] = ([(doc, 1.0 - 0.1 * j) for j, doc in enumerate(docs)], False)
        return out

    def generate(self, active, t, seeds, limits):
        texts = [self.turn(req, t) for req in active]
        return [(text, len(encode(text)), "stop", None) for text in texts]

    def close(self):
        pass

    def turn(self, req, t):
        world, item = self.world, req.item
        if req.golden is None:  # the smoke test
            return "" if "probe-empty" in world.smoke_bad else "<search> the topic </search>"
        context, code, kind, gold = decode(req.context), code_of(item), kind_of(item), req.golden[0]
        if world.r0e_off and kind == "R0E":
            kind = "R0M"
        if HINT_MARK in context:
            if not world.egr_writes:
                return f"<think> I am not sure. </think>\n<answer> {WRONG} </answer>"
            mention = "The hint agrees. " if world.hint_mentions else ""
            return f"<think> {mention}The document states: {gold_sentence(code)} </think>\n<answer> {gold} </answer>"
        seen = gold in context
        e2e_drop = req.tag != "d3" and req.greedy and (
            (self.arm == "HQR" and world.hqr_em_drop) or (self.arm == "EGR" and world.egr_em_drop))
        if "I need to find more information about" in context:  # after a relabelled turn
            right = (world.hqr_reads and not (world.d2_relabel_wrong and req.tag == "d2")) if seen \
                else world.placebo_reads
            return f"<answer> {gold if right else WRONG} </answer>"
        hqr_mode = (self.arm in ("HQR", "HQR1G") and world.hqr_learns) or (self.arm == "PLA" and world.pla_learns)
        egr_mode = self.arm in ("EGR", "EGRU") and world.egr_learns
        step = t - 1 if world.invalid_actions else t
        if step <= 0:
            return "Let me think about it first."
        if step == 1:
            if kind in ("R1", "R2") and hqr_mode:
                return f"<think> Look for Kalver {code}. </think>\n<search> Kalver {code} </search>"
            if kind in ("R1", "R2"):
                also = "" if world.no_placebo else f" and also Morvan {code}"
                return f"<think> The key is Kalver {code}{also}. </think>\n<search> look up {code} </search>"
            if kind == "NOANS":
                return f"<search> look up {code} </search>"
            return f"<think> I will look it up. </think>\n<search> find {code} </search>"
        if kind == "NOANS":
            return f"<search> look up {code} again {step} </search>"
        if e2e_drop:
            return f"<answer> {WRONG} </answer>"
        if kind == "INELIG":
            return "<answer> no </answer>"
        if kind == "R0M":
            return f"<answer> {gold} extra </answer>"
        if kind == "R0E":
            return f"<answer> {gold if egr_mode else WRONG} </answer>"
        if kind == "CORRECT":
            return f"<answer> {gold} </answer>"
        return f"<answer> {gold if seen else WRONG} </answer>"


class FakeEnv:
    name = "fake"

    def __init__(self, world):
        self.world, self.crashed = world, False

    def gpu_refusals(self):
        return []

    def devices(self):
        return ["0", "1", "2", "3"]

    def stop_services(self):
        pass

    def backend(self, args):
        return {"policy": "/fake/policy", "e5": "/fake/e5", "corpus": "/fake/corpus", "offsets": "/fake/offsets",
                "shards": [], "expected_manifest": {}}

    def software(self):
        return {"torch": "fake", "transformers": "fake", "vllm": "fake", "safetensors": "fake", "numpy": "fake"}

    def checkpoint(self, policy):
        return {"files": {}, "bytes": 0, "dtype": "bfloat16"}

    def read_rows(self, args, dataset, split):
        if self.world.missing_file and dataset == "2wikimultihopqa":
            raise InputsFailed("MISSING_FILE", f"{dataset}/{split}.jsonl does not exist")
        count = TRAIN_ROWS if split == "train" else EVAL_ROWS if dataset in ("nq", "hotpotqa") else OTHER_ROWS
        rows = fake_rows(dataset, split, count)
        label = f"{dataset}/{split}"
        digest = jia_g0.V1_DATA_SHA256.get(label, reach_core.reach_key("file", label))
        return rows, {"sha256": digest, "rows": count}, {row["qkey"] for row in rows}

    def alt_rows(self, path):
        rows = fake_rows("musique", "train", OTHER_ROWS)
        return rows, {"sha256": reach_core.reach_key("file", "musique"), "rows": len(rows)}, \
            {row["qkey"] for row in rows}

    def run_gpu(self, ctx, phase, task, jobs, extra, policy, chat_kwargs):
        if self.world.crash_phase == phase and not self.crashed:
            self.crashed = True
            raise StageFailed("WORKER_CRASH", f"injected crash in {phase} (self-test)")
        backend = FakeBackend(self.world, policy, task)
        rows, size = [], reach_diag.unit_size(len(jobs), task)
        for start in range(0, len(jobs), size):
            rows += reach_gpu.process_unit(task, jobs[start:start + size], backend, dict(extra))
        if self.world.v6_bad and task == "eval" and "eval-base" not in phase:
            rows = rows[:-1]
        return rows

    def train(self, ctx, plans):
        world, results = self.world, {}
        for plan in plans:
            if world.crash_phase == "train" and plan["arm"] != "SMOKE" and not self.crashed:
                self.crashed = True
                raise StageFailed("WORKER_CRASH", "injected crash in training (self-test)")
            backend = FakeBackend(world, plan["policy"], "train")
            counts = {}
            for key in ("retain", "target"):
                found = json_lines(Path(plan[key]).read_text(encoding="utf-8")) if plan.get(key) else []
                counts[key] = len(reach_train.tokenized(found, backend))  # rebuilds and checks every prefix
            out, merged = Path(plan["out"]), Path(plan["merged"])
            out.mkdir(parents=True, exist_ok=True)
            bad_smoke = plan["arm"] == "SMOKE" and ctx.kind in world.smoke_bad
            losses = [float("nan") if bad_smoke else 2.0 - 0.1 * step for step in range(plan["steps"])]
            (out / "train_log.jsonl").write_text("".join(json.dumps({"step": step + 1, "loss": loss}) + "\n"
                                                         for step, loss in enumerate(losses)), encoding="utf-8")
            v5 = plan["arm"] not in world.v5_bad
            result = {"arm": plan["arm"], "steps": plan["steps"], "retain_examples": counts["retain"],
                      "target_examples": counts["target"], "first_loss": losses[0], "last_loss": losses[-1],
                      "losses_finite": not bad_smoke, "changed_matrices": 144 if v5 else 0, "target_matrices": 144,
                      "L_b": 2.0, "L_u": 1.5, "L_m": 1.51, "tolerance": 0.125, "merge_kept": True,
                      "lora_sha256": reach_core.reach_key("lora", plan["arm"]), "v5": v5, "seconds": 0.0}
            write_json(out / "result.json", result)
            merged.mkdir(parents=True, exist_ok=True)
            (merged / reach_train.MERGED_MARK).write_text("ok\n", encoding="ascii")
            results[plan["arm"]] = result
        return results

    def merge(self, ctx, plan):
        merged = Path(plan["merged"])
        merged.mkdir(parents=True, exist_ok=True)
        (merged / reach_train.MERGED_MARK).write_text("ok\n", encoding="ascii")


# ----------------------------------------------------------------------------- the scenarios

def args_for(root, **extra):
    return {"settings": {}, "data_root": str(Path(root) / "data"), **extra}


def go(root, world, run_id, extra=None, sizes=SIZES, env=None, resume=False):
    env = env or FakeEnv(world)
    try:
        return reach_diag.execute(run_id, args_for(root, **(extra or {})), env=env, sizes=sizes, resume=resume,
                                  root=root)
    except Refused as error:
        return {"run": run_id, "verdict": "REFUSED", "reason": str(error)}, 2


def chain_of(root, world, sizes=SIZES, diag_id="reach-diag-run1"):
    env = FakeEnv(world)

    def one(run_id, args, resume):
        try:
            return reach_diag.execute(run_id, {**args, "data_root": str(Path(root) / "data")}, env=env, sizes=sizes,
                                      resume=resume, root=root)
        except Refused as error:
            return {"run": run_id, "verdict": "REFUSED", "reason": str(error)}, 2

    namespace = argparse.Namespace(id=diag_id, probe_id=None, id_prefix="reach")
    return reach_diag.chain(namespace, execute_one=one, root=root)


def state(root, run_id, direction):
    verdict = read_json(Path(root) / run_id / "verdict.json")
    return verdict.get("states", {}).get(direction)


def stripped(path):
    data = read_json(path)
    data.pop("run", None)
    return data


def scenario_results(base):
    results = []

    def check(name, got, want, detail=None):
        results.append({"scenario": name, "got": got, "expected": want, "ok": got == want, "detail": detail})

    def fresh(name):
        root = base / name
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        return root

    # 1. inputs
    line, code = go(fresh("missing_file"), World(missing_file=True), "reach-diag-run1")
    check("inputs/missing_file", (line["verdict"], code), ("INFEASIBLE", 4), line.get("reason"))
    line, code = go(fresh("set_mismatch"), World(), "reach-diag-run1", sizes=replace(SIZES, check_hashes=True))
    check("inputs/set_mismatch", (line["verdict"], "SET_MISMATCH" in str(line.get("reason")), code),
          ("INFEASIBLE", True, 4), line.get("reason"))
    # 2. validity: INVALID and no gate reading
    for name, world in (("V1", World(replay_nondet=True)), ("V2", World(invalid_actions=True)),
                        ("V3", World(v3_break=True)), ("V4", World(v4_break=True))):
        root = fresh(f"invalid_{name}")
        line, code = go(root, world, "reach-diag-run1")
        work = root / "reach-diag-run1" / "diag"
        failed = read_json(work / "validity.json")[name]["pass"] if (work / "validity.json").is_file() else None
        check(f"validity/{name}", (line["verdict"], code, failed, (work / "stage1.json").exists()),
              ("INVALID", 1, False, False), line.get("reason"))
    # V4 with decomposed (NFD) titles that the tokenizer composes, and with a title that has no decomposition
    for name, word in (("nfd_titles", "Go\u0301mez Rus\u030ce"), ("plain_accent", "Troms\u00f8")):
        root = fresh(f"v4_{name}")
        line, code = go(root, World(title_word=word), "reach-diag-run1")
        work = root / "reach-diag-run1" / "diag"
        validity = read_json(work / "validity.json") if (work / "validity.json").is_file() else {}
        titles = [row.get("title") or "" for row in json_lines((work / "d1_cont.jsonl").read_text(encoding="utf-8"))
                  if row.get("kind") == "hint"] if (work / "d1_cont.jsonl").is_file() else []
        check(f"validity/V4_{name}", (line["verdict"], validity.get("V4", {}).get("pass"),
                                      any(word in title for title in titles)),
              (reach_core.STAGE1_PASS, True, True), line.get("reason"))
    # 3. stage one
    for name, world, want in (
            ("p1_p1", World(r1_off=True, r0e_off=True), ("REACH_STOP", "H_FAIL_P1", "E_FAIL_P1")),
            ("unread_p2", World(placebo_reads=True, egr_writes=False), ("REACH_STOP", "H_UNREAD", "E_FAIL_P2")),
            ("no_placebo", World(no_placebo=True, egr_writes=False), ("REACH_STOP", "H_UNREAD", "E_FAIL_P2"))):
        root = fresh(f"stage1_{name}")
        line, _ = chain_of(root, world)
        verdicts = [item["verdict"] for item in line["chain"]]
        check(f"stage1/{name}", (verdicts[-1], state(root, "reach-diag-run1", "HQR"),
                                 state(root, "reach-diag-run1", "EGR"), len(verdicts)), want + (1,),
              line["chain"][-1].get("reason"))
    root = base / "stage1_no_placebo"
    n_p = read_json(root / "reach-diag-run1" / "diag" / "stage1.json")["counts"]["n_p"]
    check("stage1/no_placebo_np", n_p, 0)
    # 4 and 5. the probe
    for name, world, sizes, want in (
            ("hqr_only", World(r0e_off=True), SIZES, ("HQR_GO", "H_PASS", "E_FAIL_P1")),
            ("egr_only", World(r1_off=True), SIZES, ("EGR_GO", "H_FAIL_P1", "E_PASS")),
            ("both", World(), SIZES, ("REACH_GO", "H_PASS", "E_PASS")),
            ("hqr_recall", World(hqr_learns=False, egr_learns=False), SIZES,
             ("REACH_STOP", "H_FAIL_P3", "E_FAIL_P3")),
            ("hqr_em_guard", World(hqr_em_drop=True), SIZES, ("EGR_GO", "H_FAIL_P3", "E_PASS")),
            ("hqr_mech", World(pla_learns=True), SIZES, ("EGR_GO", "H_FAIL_MECH", "E_PASS")),
            ("egr_repair", World(egr_learns=False), SIZES, ("HQR_GO", "H_PASS", "E_FAIL_P3")),
            ("egr_em_guard", World(egr_em_drop=True), SIZES, ("HQR_GO", "H_PASS", "E_FAIL_P3")),
            ("hqr_yield", World(d2_relabel_wrong=True), SIZES, ("EGR_GO", "H_FAIL_YIELD", "E_PASS")),
            ("egr_yield", World(), replace(SIZES, ns_min=10 ** 6), ("HQR_GO", "H_PASS", "E_FAIL_YIELD")),
            ("both_yield", World(), replace(SIZES, yield_min=10 ** 6), ("REACH_STOP", "H_FAIL_YIELD",
                                                                        "E_FAIL_YIELD"))):
        root = fresh(f"probe_{name}")
        line, code = chain_of(root, world, sizes)
        last = line["chain"][-1]
        got = (last["verdict"], state(root, "reach-probe-run1", "HQR"), state(root, "reach-probe-run1", "EGR"))
        check(f"probe/{name}", got, want, last.get("reason"))
        if name == "both_yield":
            trained = read_json(root / "reach-probe-run1" / "probe" / "sft_counts.json")["train_arms"]
            check("probe/both_yield_untrained", trained, [])
        if name == "hqr_yield":
            trained = read_json(root / "reach-probe-run1" / "probe" / "sft_counts.json")["train_arms"]
            check("probe/hqr_yield_arms", trained, ["RET", "EGR", "EGRU"])
    # 6. smoke tests, V5, V6, a new probe on the same diagnosis, changed text rules
    root = fresh("smoke_diag")
    line, code = chain_of(root, World(smoke_bad={"diag"}))
    check("smoke/diag", ([item["verdict"] for item in line["chain"]], code,
                         (root / "reach-probe-run1").exists()), ([reach_core.STAGE1_PASS], 4, False))
    root = fresh("smoke_probe")
    world = World(smoke_bad={"probe"})
    go(root, world, "reach-diag-run1")
    line, code = go(root, world, "reach-probe-run1", {"diag_run": "reach-diag-run1"})
    check("smoke/probe", (line["verdict"], code), ("INFEASIBLE_PROBE", 4), line.get("reason"))
    for name, world in (("V5", World(v5_bad={"HQR"})), ("V6", World(v6_bad=True))):
        root = fresh(f"probe_{name}")
        go(root, world, "reach-diag-run1")
        line, code = go(root, world, "reach-probe-run1", {"diag_run": "reach-diag-run1"})
        check(f"validity/{name}", (line["verdict"], code), ("INVALID_PROBE", 1), line.get("reason"))
        line, code = go(root, World(), "reach-probe-run2", {"diag_run": "reach-diag-run1"})
        check(f"validity/{name}_rerun", (line["verdict"], code), ("REACH_GO", 0), line.get("reason"))
    root = fresh("text_changed")
    go(root, World(), "reach-diag-run1")
    inputs = root / "reach-diag-run1" / "inputs.json"
    data = read_json(inputs)
    data["code_files"][reach_diag.TEXT_FILE] = "changed"
    write_json(inputs, data)
    line, code = go(root, World(), "reach-probe-run1", {"diag_run": "reach-diag-run1"})
    check("probe/text_changed", (line["verdict"], "TEXT_RULES_CHANGED" in str(line.get("reason")),
                                 (root / "reach-probe-run1").exists()), ("REFUSED", True, False))
    # 7. a crash, then resume: the same reading as without the crash; a code change refuses resume
    clean = fresh("clean")
    go(clean, World(), "reach-diag-run1")
    go(clean, World(), "reach-probe-run1", {"diag_run": "reach-diag-run1"})
    for phase in ("d1-cont", "train", "eval-hqr"):
        root = fresh(f"crash_{phase}")
        world = World(crash_phase=phase)
        env = FakeEnv(world)
        line, code = go(root, world, "reach-diag-run1", env=env)
        if phase == "d1-cont":
            check("crash/d1-cont", (line["verdict"], code), ("INCOMPLETE", 3))
            line, code = go(root, world, "reach-diag-run1", env=env, resume=True)
            check("resume/d1-cont", line["verdict"], reach_core.STAGE1_PASS, line.get("reason"))
            same = stripped(root / "reach-diag-run1" / "diag" / "stage1.json") == \
                stripped(clean / "reach-diag-run1" / "diag" / "stage1.json")
            check("resume/d1-cont_same", same, True)
            continue
        line, code = go(root, world, "reach-probe-run1", {"diag_run": "reach-diag-run1"}, env=env)
        check(f"crash/{phase}", (line["verdict"], code), ("INCOMPLETE", 3))
        line, code = go(root, world, "reach-probe-run1", {"diag_run": "reach-diag-run1"}, env=env, resume=True)
        check(f"resume/{phase}", line["verdict"], "REACH_GO", line.get("reason"))
        same = stripped(root / "reach-probe-run1" / "probe" / "stage2.json") == \
            stripped(clean / "reach-probe-run1" / "probe" / "stage2.json")
        check(f"resume/{phase}_same", same, True)
    root = fresh("code_changed")
    world = World(crash_phase="d1-cont")
    env = FakeEnv(world)
    go(root, world, "reach-diag-run1", env=env)
    inputs = root / "reach-diag-run1" / "inputs.json"
    data = read_json(inputs)
    data["fingerprint"] = "changed"
    write_json(inputs, data)
    line, code = go(root, world, "reach-diag-run1", env=env, resume=True)
    check("resume/code_changed", (line["verdict"], "CODE_CHANGED" in str(line.get("reason"))), ("REFUSED", True))
    # 8. descriptive runs
    root = fresh("describe")
    (root / "data" / "musique").mkdir(parents=True)
    line, code = go(root, World(), "reach-desc-base3b-run1", {"label": "base3b"})
    check("describe/base3b_na", (line["verdict"], code), ("NA", 4), line.get("reason"))
    policy = root / "q4b"
    policy.mkdir()
    line, code = go(root, World(), "reach-desc-q4b-run1", {"label": "q4b", "policy": str(policy)})
    chat = read_json(root / "reach-desc-q4b-run1" / "desc" / "data_inputs.json")["chat_kwargs"]
    check("describe/q4b", (line["verdict"], code, chat), ("DESCRIPTIVE", 0, {"enable_thinking": False}),
          line.get("reason"))
    line, code = go(root, World(), "reach-desc-musique-run1", {"label": "musique"})
    check("describe/musique_na", (line["verdict"], code), ("NA", 4), line.get("reason"))
    (root / "data" / "musique" / "train.jsonl").write_text("{}\n", encoding="utf-8")
    line, code = go(root, World(), "reach-desc-musique-run2", {"label": "musique"})
    found = read_json(root / "reach-desc-musique-run2" / "desc" / "stage1.json")
    check("describe/musique", (line["verdict"], code, isinstance(found.get("alt_testbed_eligible"), bool),
                               found.get("descriptive"), "conclusion" in found), ("DESCRIPTIVE", 0, True, True, False),
          line.get("reason"))
    # 9. after a research verdict nothing of reach_diag_v1 runs again
    root = base / "probe_both"
    for name, run_id, extra in (("same_diag", "reach-diag-run1", None), ("new_diag", "reach-diag-run2", None),
                                ("same_probe", "reach-probe-run1", {"diag_run": "reach-diag-run1"}),
                                ("new_probe", "reach-probe-run3", {"diag_run": "reach-diag-run1"})):
        line, code = go(root, World(), run_id, extra)
        check(f"concluded/{name}", (line["verdict"], code), ("REFUSED", 2), line.get("reason"))
    line, code = go(root, World(), "reach-probe-run1", env=FakeEnv(World()), resume=True)
    check("concluded/resume", (line["verdict"], code), ("REFUSED", 2), line.get("reason"))
    root = base / "stage1_p1_p1"
    line, code = go(root, World(), "reach-diag-run2")
    check("concluded/after_stop", (line["verdict"], code), ("REFUSED", 2), line.get("reason"))
    # the bundle is ASCII and unpacks
    bundle = sorted((base / "probe_both" / "reach-probe-run1").glob("return_bundle*.txt"))
    check("bundle/ascii", bool(bundle) and all(path.read_bytes().isascii() for path in bundle), True)
    # operational changes O1, O2, O5, O6 (protocol section 5): the recorded resource settings and the unit cut
    recorded = read_json(base / "probe_both" / "reach-diag-run1" / "inputs.json")["args"]["settings"]
    check("resources/defaults", recorded, reach_diag.DEFAULT_SETTINGS)
    check("resources/engine_0.92_search_only_4096x2M",
          (recorded["gpu_memory"], recorded["search_only_query_block"], recorded["search_only_doc_block"]),
          (0.92, 4096, 1 << 21))
    check("resources/units", [reach_diag.unit_size(n, task) for n, task in ((8000, "eval"), (20000, "rsample"),
                                                                             (1500, "cont"))], [2000, 500, 375])
    check("resources/train_batch", (reach_train.HALF_BATCH, reach_train.TOKEN_BUDGET), (8, 32768))
    check("resources/search_units", [reach_diag.unit_size(n, "verify") for n in (2742, 50000)], [686, 2500])
    return results


def run(out):
    out = Path(out)
    base = out / "runs"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    previous = reach_diag.LOG
    with open(out / "selftest.log", "w", encoding="utf-8") as log:
        reach_diag.LOG = log
        try:
            results = scenario_results(base)
        finally:
            reach_diag.LOG = previous
    ok = all(item["ok"] for item in results)
    summary = {"protocol": reach_core.PROTOCOL, "selftest": "PASS" if ok else "FAIL", "scenarios": len(results),
               "failed": [item for item in results if not item["ok"]]}
    write_json(out / "selftest.json", {**summary, "results": results})
    return summary, EXIT_OK if ok else 1


if __name__ == "__main__":
    import sys

    line, code = run(sys.argv[1] if len(sys.argv) > 1 else "reach-selftest")
    print(json.dumps(line, default=str))
    sys.exit(code)
