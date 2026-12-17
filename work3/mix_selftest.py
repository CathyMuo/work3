"""mixread_v2 self-test: the whole chain of mix_run on a fake world (CPU only, no torch, no model, no GPU).

A fake environment stands in for the factory: six small data files, a corpus whose passages show each question's
answer in its first passage and a distractor in its second, a fake retriever, fake GPU jobs that write the files the
real jobs write (scores, predictions, training results, capacity rows, token logs) and a virtual clock with an
nvidia-smi sampler, so the slot scheduler, the full-load readings F1-F3 and the verdicts run for real. The fake
models answer by rules of the scenario (which arm is better on which packs), which steers each run to one row of the
decision table. Each scenario runs in its own temporary root.

Frozen protocol: research/protocols/mixread_v2.md. Usage: python -m work3.mix_run selftest --out selftest.json
"""

import hashlib
import json
import math
import shutil
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from work3 import mix_core, mix_gpu, mix_run, mix_text
from work3.mv_core import Refused, json_lines, read_json, write_chunk, write_json
from work3.rspo_text import item_key, question_key

SIZES = mix_core.Sizes(devn=8, u=16, ptrain=8, pdiag=4, pfall=4, pilot_pairs=4, pilot_u=8, th=12, th_min=10,
                       tw=12, tt=12, neighbors=6, top=12, pack=6, fill_tries=64, pairs_per_update=2, u_per_update=4,
                       main_epochs=2, reps=400, v5=4, v5_agree=4, v5_tolerance=0.02, v6_window=1, v6_check=2,
                       audit=3, examples=1, gpus=4, check_hashes=False)
ROWS = {"nq/train": 72, "nq/test": 14, "hotpotqa/train": 72, "hotpotqa/dev": 20, "2wikimultihopqa/dev": 16,
        "triviaqa/test": 14}
SYLLABLES = ("ka", "vo", "ri", "ne", "tal", "mor", "sen", "qui", "dar", "lo", "ze", "fen", "bru", "gim", "hal", "jor",
             "pex", "ul", "yan", "wis")
CLOCK0 = 1_900_000_000.0
LOAD_SECONDS = 5.0
CANDIDATE_SECONDS = 20.0
TRAIN_CARD_TPS = 200.0
EVAL_CARD_TPS = 400.0
TRAIN_K = {1: 0.8, 2: 1.0, 3: 0.97, 4: 0.9}
EVAL_K = {1: 0.7, 2: 1.0, 3: 0.95, 4: 0.9}
MEMORY_MIB = 81559.0
ARGS = {"model": "/fake/qwen", "e5": "/fake/e5", "data_root": "/fake/data", "corpus": "/fake/corpus.jsonl",
        "index_root": "/fake/index", "accept_long_main": False, "reuse_run": None, "reuse": []}


def unit(*parts):
    """A number in [0, 1) from the parts (the fake models' coin)."""
    return int(hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()[:12], 16) / 16 ** 12


def name(*parts):
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return "".join(SYLLABLES[byte % len(SYLLABLES)] for byte in digest[:3]).capitalize() + " " + \
        "".join(SYLLABLES[byte % len(SYLLABLES)] for byte in digest[3:6]).capitalize()


def stamp(t):
    return datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


# ----------------------------------------------------------------------------- the fake world

class World:
    """Data files, corpus, retrieval and the answering rules of one scenario."""

    def __init__(self, rows=None, answer_rank=0, special_ok=True, refusals=(), busy_checks=0, util=None,
                 cap_scale=1.0, fail_once=(), v5_same=True, policy=None, train_k=None, no_fit=False,
                 v6_main_bad=False):
        self.rows, self.files, self.by_question, self.by_item = dict(ROWS, **(rows or {})), {}, {}, {}
        self.answer_rank, self.special_ok, self.refusals = answer_rank, special_ok, list(refusals)
        # busy_checks: the first that many GPU checks see a busy card (the keep-alive training); train_k: the
        # per-card training throughput factor of each k (default TRAIN_K)
        self.busy_checks, self.train_k = busy_checks, dict(train_k or TRAIN_K)
        # no_fit: every capacity candidate runs out of memory; v6_main_bad: the main jobs fail V6 (LoRA has no effect)
        self.no_fit, self.v6_main_bad = no_fit, v6_main_bad
        self.util, self.cap_scale, self.fail_once = dict(util or {}), cap_scale, set(fail_once)
        self.v5_same, self.policy = v5_same, policy or main_policy
        index = 0
        for label, count in self.rows.items():
            dataset, split = label.split("/")
            rows = []
            for i in range(count):
                question = f"Which name belongs to the {dataset} {split} entry number {i}?"
                qkey = question_key(question)
                answer = name("answer", label, i)
                golden = ["the"] if split == "train" and i % 23 == 5 else [answer]
                record = {"dataset": dataset, "split": split, "i": i, "qkey": qkey, "item": item_key(dataset, qkey),
                          "question": question, "golden": golden, "answer": golden[0],
                          "distractor": name("distractor", label, i), "base": index * 12}
                index += 1
                rows.append({"question": question, "golden": golden, "qkey": qkey})
                self.by_question[question] = record
                self.by_item[record["item"]] = record
            self.files[label] = rows
        self.by_base = {record["base"] // 12: record for record in self.by_question.values()}

    def doc_text(self, doc):
        record, rank = self.by_base[doc // 12], doc % 12
        title = f'"Entry {rank} of {record["dataset"]} {record["i"]}"'
        if rank == self.answer_rank and record["answer"] != "the":
            body = f"Records show that {record['answer']} was the one named here."
        elif rank == 1:
            body = f"Some say {record['distractor']} instead."
        else:
            body = f"Nothing of note is recorded on page {rank} of this register."
        return title + "\n" + body

    def vector(self, question):
        digest = hashlib.sha256(("vector|" + question).encode()).digest()
        return [(byte - 127.5) / 127.5 for byte in digest[:8]]

    def old_sets(self, rows, qkeys):
        def first(label, start, count):
            return {row["qkey"] for row in self.files[label][start:start + count]}

        old = {"x_train": first("nq/train", 0, 2) | first("hotpotqa/train", 0, 2),
               "d1": first("nq/train", 2, 1) | first("hotpotqa/train", 2, 1),
               "e0": first("hotpotqa/dev", 0, 2) | first("nq/test", 0, 2),
               "p": first("hotpotqa/dev", 2, 2) | first("2wikimultihopqa/dev", 0, 2),
               "mt": first("hotpotqa/dev", 4, 2) | first("2wikimultihopqa/dev", 2, 2) | first("triviaqa/test", 0, 2)}
        record = {"d1": {"sha256": "0" * 64, "frozen": "0" * 64, "same": True},
                  "p": {"sha256": "1" * 64, "frozen": "1" * 64, "same": True}}
        return old, record


def main_policy(model, kind, item, other, world):
    """The answer of a fake model: ISO clearly better on natural and mixed packs (main stage), NAT crossing on the
    mixed packs and capturing on DEVN (pilot), so that the run reaches MIX_MAIN."""
    stage, arm, seed = model
    record = world.by_item[item]
    coin = unit("natural", item, seed)
    if kind == "nat":
        accuracy = {"ISO": 0.85, "AVG": 0.5, "MIX": 0.5, "BUN": 0.45, "FIX": 0.45, "SHUF": 0.45}.get(arm, 0.4)
        if coin < accuracy:
            return record["answer"]
        return record["distractor"] if unit("capture", item) < 0.6 else "Nobody"
    if kind == "mix":
        accuracy = 0.9 if arm == "ISO" else 0.35
        if coin < accuracy:
            return record["answer"]
        if arm in ("NAT", "BASE") and unit("cross", item) < 0.7:
            return world.by_item[other]["answer"]
        return "Nobody"
    return record["answer"] if coin < 0.7 else "Nobody"


def stop_policy(model, kind, item, other, world):
    """The pilot passes its stop lines, but in the main trial every arm answers alike: MIX_STOP."""
    stage, arm, seed = model
    if stage == "pilot":
        return main_policy(model, kind, item, other, world)
    return main_policy(("main", "NAT", seed), kind, item, other, world)


def narrow_policy(model, kind, item, other, world):
    """The main trial: equal on natural packs, ISO far better on the mixed packs (both questions right): MIX_NARROW."""
    stage, arm, seed = model
    if stage == "main" and kind == "nat":
        return main_policy(("main", "NAT", seed), kind, item, other, world)
    return main_policy(model, kind, item, other, world)


def no_capture_policy(model, kind, item, other, world):
    """NAT never gives a passage string that is wrong: K = 0 on DEVN, S1 stops the pilot."""
    answer = main_policy(model, kind, item, other, world)
    record = world.by_item[item]
    return "Nobody" if answer == record["distractor"] else answer


# ----------------------------------------------------------------------------- the fake environment

class Handle:
    def __init__(self, job_id, end, finish):
        self.job_id, self.end, self.finish, self.returncode = job_id, end, finish, None

    def poll(self):
        return self.returncode


class Sampler:
    """nvidia-smi rows once a (virtual) second for the four cards, written when the phase ends."""

    def __init__(self, env, path):
        self.env, self.path = env, Path(path)

    def __enter__(self):
        self.start = self.env.clock
        return self

    def __exit__(self, *exc):
        phase = self.path.stem[len("gpu-"):]
        util = next((value for prefix, value in self.env.world.util.items() if phase.startswith(prefix)), 95.0)
        lines = []
        t = math.ceil(self.start)
        while t <= self.env.clock:
            for card in self.env.devices():
                busy = [kind for (begin, end, kind) in self.env.busy[card] if begin <= t < end]
                train = any(kind in ("train", "rehearse-train", "cap") for kind in busy)
                used = 0.9 * MEMORY_MIB if busy and train else (0.6 * MEMORY_MIB if busy else 600.0)
                lines.append(f"{stamp(t)}, {card}, {util if busy else 0:.0f}, {used:.0f}, {MEMORY_MIB:.0f}, "
                             f"{650.0 if busy else 80.0:.2f}, 700.00, 1980")
            t += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="ascii") as stream:
            stream.write("\n".join(lines) + ("\n" if lines else ""))
        return False


class FakeEnv:
    name = "fake"

    def __init__(self, world):
        self.world, self.clock = world, CLOCK0
        self.busy = defaultdict(list)
        self.launches = Counter()
        self.gpu_checks = 0

    # inputs ------------------------------------------------------------------
    def gpu_check(self):
        self.gpu_checks += 1
        busy = ["GPU 0 (30000 MiB used, 1 processes)"] if self.gpu_checks <= self.world.busy_checks else []
        return list(self.world.refusals), busy

    def sleep(self, seconds):
        self.clock += seconds

    def devices(self):
        return ["0", "1", "2", "3"]

    def card_names(self):
        return {card: card for card in self.devices()}

    def read_rows(self, args, dataset, split):
        rows = self.world.files[f"{dataset}/{split}"]
        text = json.dumps(rows, sort_keys=True).encode()
        stats = {"rows": len(rows), "valid": len(rows), "sha256": hashlib.sha256(text).hexdigest()}
        return [dict(row) for row in rows], stats, {row["qkey"] for row in rows}

    def old_sets(self, rows, qkeys, check):
        return self.world.old_sets(rows, qkeys)

    def backend(self, args):
        return {"model": args["model"], "e5": args["e5"], "corpus": args["corpus"], "offsets": "/fake/offsets.npy",
                "shards": [], "expected_manifest": {"protocol": "fake"}}

    def checkpoint(self, model):
        return {"files": {"config.json": "0" * 64}, "bytes": 1, "dtype": "BF16"}

    def tokenizer_facts(self, model):
        ids = {mix_text.IM_START: [151644], mix_text.IM_END: [151645] if self.world.special_ok else [27, 91]}
        single = {symbol: {"ids": found, "single": len(found) == 1} for symbol, found in ids.items()}
        return {"special_tokens": single, "chat_template": {"same": True},
                "ok": all(value["single"] for value in single.values())}

    def software(self):
        return {"torch": "fake", "transformers": "fake", "safetensors": "fake", "numpy": "fake"}

    def contents(self, backend, docs):
        return {int(doc): self.world.doc_text(int(doc)) for doc in docs}

    def visible(self, model, contents):
        return {doc: mix_text.visible_part(text, lambda body: body.split(" "), lambda words: " ".join(words))
                for doc, text in contents.items()}

    def encode(self, model, texts):
        return [[ord(char) for char in text] for text in texts]

    def neighbors(self, keys, vectors, count):
        return mix_core.neighbors_exact(keys, vectors, count)

    def load_vectors(self, path):
        return json.loads(Path(path).read_text(encoding="ascii"))

    def mps(self):
        return {"running": False, "processes": []}

    def now(self):
        return self.clock

    def sampler(self, path):
        return Sampler(self, path)

    # jobs --------------------------------------------------------------------
    def launch(self, plan, plan_path, card, log_path):
        job_id = Path(plan_path).stem
        self.launches[job_id] += 1
        k = round(float(mix_core.MEMORY_SHARE) / plan["memory_fraction"])
        seconds = self.seconds(plan, k)
        begin = self.clock + LOAD_SECONDS
        end = begin + seconds
        kind = plan["kind"] if plan["kind"] != "rehearse" else f"rehearse-{plan['mode']}"
        self.busy[card].append((begin, end, kind))
        fail = job_id in self.world.fail_once
        if fail:
            self.world.fail_once.discard(job_id)

        def finish():
            if fail:  # a job that fails at its end: its token log was written while it ran
                if plan["kind"] in ("train", "decode", "score"):
                    write_tokens(plan, self.speed("train" if plan["kind"] == "train" else "eval", k, plan["cap"]),
                                 begin, end)
                return 1
            result = JOBS[plan["kind"]](self, plan, k, begin, end)
            write_json(Path(plan["done"]), {"ok": True, "kind": plan["kind"], **(result or {})})
            return 0

        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"fake job {job_id} on card {card}\n", encoding="ascii")
        return Handle(job_id, end, finish)

    def wait_any(self, handles, watch=None):
        running = [handle for handle in handles if handle.returncode is None]
        done = [handle for handle in handles if handle.returncode is not None]
        if done:
            return done
        self.clock = max(self.clock, min(handle.end for handle in running))
        done = [handle for handle in running if handle.end <= self.clock]
        for handle in done:
            handle.returncode = handle.finish()
        return done

    def stop(self, handles):
        for handle in handles:
            if handle.returncode is None:
                handle.returncode = -9

    def speed(self, kind, k, cap):
        """Tokens per second of one slot (the per-card throughput of (k, cap) over k)."""
        if kind == "train":
            return TRAIN_CARD_TPS * self.world.train_k[k] * min(1.0, 0.7 + 0.3 * cap / (48 * 1024)) / k
        return EVAL_CARD_TPS * EVAL_K[k] * min(1.0, cap / (512 * 1024)) / k

    def seconds(self, plan, k):
        kind = plan["kind"]
        if kind == "cap":
            return CANDIDATE_SECONDS * len(cap_plan(k, self.world.no_fit))
        if kind == "rehearse":
            return float(plan["seconds"])
        if kind == "retrieve":
            return 30.0
        if kind == "v5":
            return 20.0
        speed = self.speed("train" if kind == "train" else "eval", k, plan["cap"])
        return max(10.0, plan["predicted_tokens"] / speed)


def overflow(kind, k, cap, no_fit=False):
    return no_fit or cap > (96 * 1024 // k if kind == "train" else 2 * 1024 * 1024 // k)


def cap_plan(k, no_fit=False):
    """The candidates one capacity launch measures (mix_gpu.job_cap's order): coarse training caps up to the first
    overflow, the fine pass, the evaluation caps up to the first overflow."""
    out, coarse = [], {}
    for cap in mix_core.TRAIN_CAPS:
        coarse[cap] = overflow("train", k, cap, no_fit)
        out.append(("train", cap))
        if coarse[cap]:
            break
    for cap in mix_core.refine_caps(coarse):
        out.append(("train", cap))
        if overflow("train", k, cap, no_fit):
            break
    for cap in mix_core.EVAL_CAPS:
        out.append(("eval", cap))
        if overflow("eval", k, cap, no_fit):
            break
    return out


def write_tokens(plan, rate, begin, end):
    if not plan.get("tokens"):
        return
    path = Path(plan["tokens"])
    path.parent.mkdir(parents=True, exist_ok=True)
    lines, t = [], begin + 1
    while t <= end:
        lines.append(json.dumps([round(t, 3), int(rate)]))
        t += 1
    with open(path, "a", encoding="ascii") as stream:  # appended, as mix_gpu.TokenLog does
        stream.write("\n".join(lines) + ("\n" if lines else ""))


def run_dir(plan):
    return Path(plan["store"]).parents[1]


def pair_items(plan, cache={}):
    path = run_dir(plan) / "prep" / "pairs.jsonl"
    key = (str(path), path.stat().st_mtime_ns)
    if key not in cache:
        cache[key] = {pair["pair_id"]: (pair["q1"], pair["q2"])
                      for pair in json_lines(path.read_text(encoding="utf-8"))}
    return cache[key]


def store_rows(plan, cache={}):
    path = Path(plan["store"]) / "index.jsonl"
    key = (str(path), path.stat().st_mtime_ns)
    if key not in cache:
        cache[key] = {row["key"]: row for row in json_lines(path.read_text(encoding="utf-8"))}
    return cache[key]


def prompt_items(plan, key):
    """(kind, item, other item) of a prompt key."""
    kind, rest = key.split("|", 1)
    if kind in ("nat", "raft"):
        return "nat", rest, None
    pair_id, index = rest.rsplit("|", 1)
    one, two = pair_items(plan)[pair_id]
    return (kind, one, two) if index == "1" else (kind, two, one)


def model_of(plan):
    if not plan.get("lora"):
        return ("base", "BASE", 0)
    stage, arm, seed = Path(plan["lora"]).parent.name.split("-")
    return (stage, arm, int(seed))


def fake_retrieve(env, plan, k, begin, end):
    rows = json_lines(Path(plan["queries"]).read_text(encoding="utf-8"))
    out, vectors = [], []
    for row in rows:
        record = env.world.by_question[row["question"]]
        out.append({"item": row["item"], "docs": [[record["base"] + rank, 1.0 - rank / 100]
                                                  for rank in range(plan["top"])], "tie": False})
        vectors.append(env.world.vector(row["question"]))
    Path(plan["vectors"]).parent.mkdir(parents=True, exist_ok=True)
    Path(plan["vectors"]).write_text(json.dumps(vectors), encoding="ascii")
    write_chunk(Path(plan["out"]), out)
    return {"queries": len(rows)}


def fake_s(plan, prompt, target):
    kind, item, other = prompt_items(plan, prompt)
    own = target == mix_core.target_key(item)
    if kind == "solo":
        return -0.4 if own else -2.0
    if kind == "mix":
        return -0.9 if own else -1.1
    return -0.5 if own else -3.0


def fake_score(env, plan, k, begin, end):
    write_tokens(plan, env.speed("eval", k, plan["cap"]), begin, end)
    write_chunk(Path(plan["out"]), [{"p": p, "t": t, "s": fake_s(plan, p, t)} for p, t in plan["rows"]])
    return {"rows": len(plan["rows"])}


def fake_answer(env, plan, key):
    kind, item, other = prompt_items(plan, key)
    return env.world.policy(model_of(plan), kind, item, other, env.world)


def fake_decode(env, plan, k, begin, end):
    write_tokens(plan, env.speed("eval", k, plan["cap"]), begin, end)
    index = store_rows(plan)
    write_chunk(Path(plan["out"]), [{"p": key, "pred": fake_answer(env, plan, key), "gen": 4,
                                     "sha": index[key]["sha256"]} for key in plan["prompts"]])
    return {"prompts": len(plan["prompts"])}


def fake_v5(env, plan, k, begin, end):
    batched = [fake_answer(env, plan, key) for key in plan["prompts"]]
    single = list(batched) if env.world.v5_same else [answer + " x" for answer in batched]
    s = [fake_s(plan, p, t) for p, t in plan["rows"]]
    write_json(Path(plan["out"]), {"prompts": plan["prompts"], "batched": batched, "single": single,
                                   "rows": plan["rows"], "s_batched": s, "s_single": list(s),
                                   "revision": mix_core.REVISION, "dtype": "fake float32"})
    return {"prompts": len(batched)}


def fake_train(env, plan, k, begin, end):
    sizes = mix_core.Sizes(**plan["sizes"])
    total = mix_core.update_count(plan["arm"], plan["stage"], sizes)
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=True)
    write_tokens(plan, env.speed("train", k, plan["cap"]), begin, end)
    losses = [2.0 - 1.5 * step / total for step in range(1, total + 1)]
    active = [0.5 if plan["arm"] in mix_core.TERM_ARMS else None for _ in losses]
    (out / "lora.safetensors").write_bytes(f"fake lora {plan['arm']} {plan['seed']}".encode())
    (out / "train_log.jsonl").write_text("".join(json.dumps({"update": step + 1, "loss": loss}) + "\n"
                                                 for step, loss in enumerate(losses)), encoding="ascii")
    write_json(out / "result.json", {"arm": plan["arm"], "seed": plan["seed"], "stage": plan["stage"],
                                     "updates": total, "planned": total, "losses": losses, "active": active,
                                     "check_differs": not (env.world.v6_main_bad and plan["stage"] == "main"),
                                     "cap": plan["cap"], "fallbacks": [],
                                     "seconds": round(end - begin, 1), "v6_window": sizes.v6_window})
    return {"updates": total}


def fake_cap(env, plan, k, begin, end):
    results, t = {"train": {}, "eval": {}}, begin
    for kind, cap in cap_plan(k, env.world.no_fit):
        over = overflow(kind, k, cap, env.world.no_fit)
        tps = None if over else env.speed(kind, k, cap) * env.world.cap_scale
        results[kind][str(cap)] = {"cap": cap, "tokens": 0 if over else tps * CANDIDATE_SECONDS,
                                   "seconds": CANDIDATE_SECONDS, "tps": tps, "overflow": over,
                                   "peak_mib": MEMORY_MIB * 0.92 / k * (1.0 if over else 0.8), "begin": t,
                                   "end": t + CANDIDATE_SECONDS, "card": plan["card"], "rank": plan["rank"]}
        t += CANDIDATE_SECONDS
    write_json(Path(plan["out"]), results)
    return {"train": len(results["train"]), "eval": len(results["eval"])}


def fake_rehearse(env, plan, k, begin, end):
    rate = env.speed("train" if plan["mode"] == "train" else "eval", k, plan["cap"])
    write_tokens(plan, rate, begin, end)
    write_json(Path(plan["out"]), {"tokens": rate * (end - begin), "seconds": end - begin, "overflow": False,
                                   "card": plan["card"], "rank": plan["rank"]})
    return {"tokens": rate * (end - begin)}


JOBS = {"retrieve": fake_retrieve, "score": fake_score, "decode": fake_decode, "v5": fake_v5, "train": fake_train,
        "cap": fake_cap, "rehearse": fake_rehearse}


# ----------------------------------------------------------------------------- scenarios

class Check:
    def __init__(self):
        self.items = []

    def __call__(self, name, ok, detail=None):
        self.items.append({"check": name, "pass": bool(ok), **({"detail": detail} if detail is not None else {})})
        return bool(ok)


def run(env, root, run_id="mixread-run1", args=None, resume=False, until="M_READ", sizes=SIZES):
    """One chain of mix_run on the fake environment: (final line, exit code); a refusal is a line too."""
    try:
        return mix_run.execute(run_id, dict(args or ARGS), env=env, sizes=sizes, resume=resume, root=Path(root),
                               until=until)
    except Refused as error:
        return {"run": run_id, "verdict": "REFUSED", "reason": str(error)}, mix_run.EXIT_REFUSED


def bundle_ok(directory):
    parts = sorted(Path(directory).glob("return_bundle*.txt"))
    return bool(parts) and all(path.read_bytes().isascii() and path.stat().st_size <= 90000 for path in parts)


def bundle_text(directory):
    return "".join(path.read_text(encoding="ascii") for path in sorted(Path(directory).glob("return_bundle*.txt")))


def scenario_main(root, check):
    env = FakeEnv(World())
    line, code = run(env, root)
    directory = Path(root) / "mixread-run1"
    check("main: verdict MIX_MAIN, exit 0", line["verdict"] == "MIX_MAIN" and code == 0, line.get("reason"))
    verdict = read_json(directory / "verdict.json")
    check("main: verdict.json holds the stop lines, gates, narrow and attribution",
          all(key in verdict for key in ("stop_lines", "main_gate", "minor_gate", "narrow", "attribution",
                                         "full_load")))
    validity = read_json(directory / "validity.json")
    check("main: V1-V6 all pass", validity["pass"] and set(validity["checks"]) >=
          {"V1a", "V1b", "V3", "V4", "V5", "V6-pilot", "V2-pilot", "V6-main", "V2-main"}, sorted(validity["checks"]))
    check("main: return bundle ASCII, parts within 90,000 bytes", bundle_ok(directory))
    text = bundle_text(directory)
    check("main: bundle holds every file of section 4",
          all(name in text for name in ("inputs.json", "sets.json", "pairs_summary.json", "capacity.json",
                                        "gpu_usage.json", "throughput.json", "targets_summary.json", "validity.json",
                                        "pilot.json", "main.json", "attribution.json", "main_bits.json",
                                        "train_summary.json", "verdict.json", "timings.json", "examples.jsonl")))
    check("main: audit bundle written", any(directory.glob("audit_bundle*.txt")))
    eval_rows = [json.loads(line) for label in ("th", "tw", "tt", "nqr")
                 for line in (directory / "inputs" / "sets" / f"{label}.jsonl").read_text().splitlines()]
    check("main: evaluation sets written without gold answers", eval_rows and
          all("golden" not in row for row in eval_rows))
    sets = read_json(directory / "inputs" / "sets.json")
    meets = sets["intersections"]
    check("main: TH, TW, TT meet no old set and no training file; NQR meets no training file (it reuses NQ test)",
          all(value == 0 for label in ("th", "tw", "tt") for value in meets[label].values()) and
          meets["nqr"]["q_train"] == 0, meets)
    capacity = read_json(directory / "cap" / "capacity.json")
    check("main: F1 picks k=2 for training (cap 48K) and for evaluation (cap 512K)",
          capacity["f1"]["train"]["k"] == 2 and capacity["f1"]["train"]["cap"] == 48 * 1024 and
          capacity["f1"]["eval"]["k"] == 2 and capacity["f1"]["eval"]["cap"] == 512 * 1024, capacity["f1"])
    check("main: the rehearsal meets the F2 and F3 lines (reported only)", capacity["f2_f3_lines_met"] and
          capacity["f2_f3_report_only"] and capacity["pass"],
          {mode: value["readings"].get("lines_met") for mode, value in capacity["rehearsal"].items()})
    usage = read_json(directory / "gpu_usage.json")
    check("main: gpu_usage.json carries the F2 and F3 readings (utilisation, memory, power, throughput), report only",
          usage.get("report_only") is True and {"cap", "pilot", "main"} <= set(usage.get("full_load", {})) and
          "phases" in usage, sorted(usage.get("full_load", {})))
    check("main: the pilot trains at the same k (9 jobs, k = 2) with no rehearsal of its own",
          capacity["f1"]["pilot_train"]["k"] == 2 and capacity["f1"]["pilot_train"]["cap"] == 48 * 1024 and
          sorted(capacity["rehearsal"]) == ["eval", "train"], capacity["f1"]["pilot_train"])
    pilot = read_json(directory / "pilot" / "pilot.json")
    check("main: pilot continues, its full-load lines met (reported only)", pilot["decision"] == "PILOT_CONTINUE" and
          pilot["full_load"]["lines_met"] and pilot["full_load"]["report_only"],
          pilot["full_load"]["readings"]["train"].get("lines_met"))
    train_launches = [job for job in env.launches if job.startswith("main-") and "-eval-" not in job]
    eval_launches = [job for job in env.launches if job.startswith("main-eval-")]
    pairs = {tuple(job[len("main-eval-"):].rsplit("-", 2)[:2]) for job in eval_launches}
    check("main: 27 training jobs and 28 models x 7 sets evaluated, every job launched once",
          len(train_launches) == 27 and len(pairs) == 28 * 7 and
          all(env.launches[job] == 1 for job in train_launches + eval_launches),
          {"train": len(train_launches), "eval_jobs": len(eval_launches), "model_sets": len(pairs)})
    order = [event["job"] for line in (directory / "logs" / "events-main-train.jsonl").read_text().splitlines()
             for event in json.loads(line)["jobs"]]
    plans = {path.stem: read_json(path)["predicted_tokens"] for path in (directory / "plans" / "main-train").glob("*")}
    check("main: training jobs dispatched largest predicted tokens first",
          [plans[job] for job in order] == sorted(plans.values(), reverse=True))
    bits = read_json(directory / "main_bits.json")
    check("main: bit maps for 28 models and 7 sets", len(bits["models"]) == 28 and
          all(len(found) == 7 for found in bits["models"].values()))
    return env


def scenario_rows(root, check):
    """MIX_STOP and MIX_NARROW from the same chain with other answering rules."""
    for label, policy, expected in (("stop", stop_policy, "MIX_STOP"), ("narrow", narrow_policy, "MIX_NARROW")):
        place = Path(root) / label
        line, code = run(FakeEnv(World(policy=policy)), place)
        check(f"{label}: verdict {expected}, exit 0", line["verdict"] == expected and code == 0, line.get("reason"))


def scenario_untestable(root, check):
    line, code = run(FakeEnv(World(rows={"nq/train": 26})), Path(root) / "p1")
    directory = Path(root) / "p1" / "mixread-run1"
    check("P1: too few NQ training questions -> MIX_UNTESTABLE at M_INPUTS, exit 0",
          line["verdict"] == "MIX_UNTESTABLE" and code == 0 and not (directory / "prep").exists(), line.get("reason"))
    check("P1: verdict.json holds the premises", "premises" in read_json(directory / "verdict.json"))
    line, code = run(FakeEnv(World(answer_rank=4)), Path(root) / "p2")
    directory = Path(root) / "p2" / "mixread-run1"
    verdict = read_json(directory / "verdict.json")
    check("P2: no target in the first three passages -> MIX_UNTESTABLE at M_PREP, elimination counts written",
          line["verdict"] == "MIX_UNTESTABLE" and code == 0 and verdict.get("stage") == "M_PREP" and
          "elimination" in verdict, line.get("reason"))
    rows = dict(ROWS, **{"2wikimultihopqa/dev": 15})
    line, code = run(FakeEnv(World(rows=rows)), Path(root) / "p3")
    check("P3: TW below its size -> MIX_UNTESTABLE", line["verdict"] == "MIX_UNTESTABLE" and code == 0,
          line.get("reason"))
    line, code = run(FakeEnv(World()), Path(root) / "p1", "mixread-run2")
    check("after MIX_UNTESTABLE no run name may start", code == mix_run.EXIT_REFUSED and
          "CONCLUDED" in line["reason"], line.get("reason"))


def scenario_invalid(root, check):
    line, code = run(FakeEnv(World(v5_same=False)), root)
    directory = Path(root) / "mixread-run1"
    check("V5: batched and single decoding differ -> INVALID, exit 1", line["verdict"] == "INVALID" and code == 1,
          line.get("reason"))
    text = bundle_text(directory)
    v5 = read_json(directory / "validity" / "V5.json")
    check("V5: the record names the differing rows, the largest s differences and the precision",
          v5["differ_at"] == list(range(min(20, v5["questions"]))) and
          len(v5["largest_s_diffs"]) == min(5, v5["scored"]) and v5["over_tolerance"] == 0 and
          v5["revision"] == mix_core.REVISION and v5["dtype"] == "fake float32", v5)
    check("INVALID: no pilot, main or attribution reading in the bundle",
          "validity.json" in text and not any(name in text for name in ("pilot.json", "main.json",
                                                                         "attribution.json")))
    check("INVALID: the next run name may start", run_refusal(root, "mixread-run2") is None)


def run_refusal(root, run_id, args=None):
    try:
        mix_run.precheck(run_id, dict(args or ARGS), Path(root))
    except Refused as error:
        return str(error)
    return None


def scenario_pilot_stop(root, check):
    line, code = run(FakeEnv(World(policy=no_capture_policy)), root)
    directory = Path(root) / "mixread-run1"
    verdict = read_json(directory / "verdict.json")
    check("S1: no capture on DEVN -> MIX_PILOT_STOP, exit 0, no main trial",
          line["verdict"] == "MIX_PILOT_STOP" and code == 0 and verdict["stop_lines"]["S1"]["stop"] and
          not (directory / "main").exists(), verdict.get("stop_lines"))


def scenario_full_load(root, check):
    """v2 (2.13): F2 and F3 never stop a run; only an F1 that finds nothing that runs does (FULL_LOAD_FAIL). A later
    run name takes over the valid stages of a run that stopped for a technical reason (2.18)."""
    env = FakeEnv(World(util={"cap-rehearse": 50.0, "pilot-train": 50.0}))
    line, code = run(env, Path(root) / "low")
    directory = Path(root) / "low" / "mixread-run1"
    capacity = read_json(directory / "cap" / "capacity.json")
    verdict = read_json(directory / "verdict.json") if (directory / "verdict.json").is_file() else {}
    check("rehearsal and pilot training at 50% utilisation -> no stop: MIX_MAIN, exit 0",
          line["verdict"] == "MIX_MAIN" and code == 0, line.get("reason"))
    check("... their lines are reported as not met (capacity.json, pilot.json, verdict.json)",
          capacity["pass"] and capacity["f2_f3_lines_met"] is False and
          verdict.get("full_load", {}).get("pilot", {}).get("lines_met") is False and
          verdict.get("full_load", {}).get("report_only") is True, verdict.get("full_load", {}).get("pilot"))
    place = Path(root) / "nofit"
    line, code = run(FakeEnv(World(no_fit=True)), place)
    check("F1 finds no configuration that runs -> FULL_LOAD_FAIL at M_CAP, exit 5, prep kept",
          line["verdict"] == "FULL_LOAD_FAIL" and code == 5 and "CAP_NO_CONFIG" in str(line.get("reason")) and
          (place / "mixread-run1" / "stages" / "M_PREP.json").is_file(), line.get("reason"))
    args = dict(ARGS, reuse_run="mixread-run1", reuse=["prep"])
    env2 = FakeEnv(World())
    line, code = run(env2, place, "mixread-run2", args)
    check("run2 after a stop at cap: prep taken over (no retrieval), cap measured again, MIX_MAIN",
          line["verdict"] == "MIX_MAIN" and code == 0 and
          (place / "mixread-run2" / "prep" / "REUSED.json").is_file() and
          not any(job.startswith("retrieve-") for job in env2.launches) and
          any(job.startswith("cap-k") for job in env2.launches), line.get("reason"))
    place = Path(root) / "v6"
    line, code = run(FakeEnv(World(v6_main_bad=True)), place)
    check("V6 fails in the main trial -> INVALID at M_MAIN, exit 1, pilot kept",
          line["verdict"] == "INVALID" and code == 1 and
          (place / "mixread-run1" / "pilot" / "pilot.json").is_file(), line.get("reason"))
    args = dict(ARGS, reuse_run="mixread-run1", reuse=["prep", "score", "pilot"])
    env3 = FakeEnv(World())
    line, code = run(env3, place, "mixread-run2", args)
    check("run2 after INVALID: prep, score and pilot taken over, cap measured again, main trained again, MIX_MAIN",
          line["verdict"] == "MIX_MAIN" and code == 0 and
          not any(job.startswith(("pilot-", "score-", "retrieve-")) for job in env3.launches) and
          any(job.startswith("cap-k") for job in env3.launches) and
          sum(1 for job in env3.launches if job.startswith("main-") and "-eval-" not in job) == 27,
          line.get("reason"))
    check("run2: the taken-over stages are marked", all((place / "mixread-run2" / folder / "REUSED.json").is_file()
                                                        for folder in ("prep", "score", "pilot")))


def scenario_resume(root, check):
    world = World(fail_once={"pilot-ISO-1216"})
    env = FakeEnv(world)
    line, code = run(env, root)
    directory = Path(root) / "mixread-run1"
    check("a failed job -> INCOMPLETE, exit 3, FAILED_M_PILOT.txt", line["verdict"] == "INCOMPLETE" and code == 3 and
          (directory / "FAILED_M_PILOT.txt").is_file(), line.get("reason"))
    before = Counter(env.launches)
    line, code = run(env, root, resume=True, args=read_json(directory / "inputs.json")["args"])
    redone = {job: env.launches[job] - before[job] for job in env.launches if env.launches[job] != before[job]}
    check("resume: only the failed job is trained again, the run ends with MIX_MAIN",
          line["verdict"] == "MIX_MAIN" and code == 0 and redone.get("pilot-ISO-1216") == 1 and
          not any(job.startswith("pilot-") and "-eval-" not in job and job != "pilot-ISO-1216" for job in redone),
          {"redone_pilot_train": sorted(job for job in redone if job.startswith("pilot-") and "-eval-" not in job)})
    stages = sorted(path.stem for path in (directory / "stages").glob("*.json"))
    check("resume: every stage marker written once", stages == sorted(mix_run.STAGES), stages)
    line, code = run(env, root, resume=True)
    check("resume after the verdict is refused", code == mix_run.EXIT_REFUSED, line.get("reason"))


def scenario_gpus(root, check):
    """2.2: a busy card makes the GPU phases wait (no refusal); fewer than four GPUs refuse the start; 2.13: the pilot
    trains at its own k when F1's training k leaves more slots than its 9 jobs fill."""
    env = FakeEnv(World(busy_checks=3))
    line, code = run(env, Path(root) / "busy", until="M_PREP")
    directory = Path(root) / "busy" / "mixread-run1"
    waited = mix_run.load_lines(directory / "logs" / "gpu_wait.jsonl") if \
        (directory / "logs" / "gpu_wait.jsonl").is_file() else []
    state = read_json(directory / "gpu_wait.json") if (directory / "gpu_wait.json").is_file() else {}
    check("busy GPUs -> no refusal: the first GPU phase waits 2 x 30 s, then prep finishes (exit 0)",
          code == 0 and line.get("verdict") is None and len(waited) == 1 and waited[0]["seconds"] == 60 and
          state.get("state") == "done", {"line": line, "waited": waited})
    events = [json.loads(text) for path in sorted((directory / "logs").glob("events-*.jsonl"))
              for text in path.read_text(encoding="ascii").splitlines()]
    first = [event for event in events if event.get("gpu_wait_seconds")]
    check("the wait is recorded and stays outside the readings (the jobs start after it)",
          len(first) == 1 and all(job["start"] >= CLOCK0 + 60 for job in first[0]["jobs"]),
          [event.get("phase") for event in first])
    timings = read_json(directory / "timings.json")
    check("timings.json carries the wait", timings.get("gpu_wait", {}).get("seconds") == 60, timings.get("gpu_wait"))
    line, code = run(FakeEnv(World(refusals=["2 visible GPUs, 4 are needed"])), Path(root) / "two")
    check("fewer than four GPUs -> refused, exit 2, nothing written", code == mix_run.EXIT_REFUSED and
          not (Path(root) / "two" / "mixread-run1").exists(), line.get("reason"))
    env = FakeEnv(World(train_k={1: 0.8, 2: 0.9, 3: 1.1, 4: 1.0}))
    line, code = run(env, Path(root) / "k3")
    directory = Path(root) / "k3" / "mixread-run1"
    capacity = read_json(directory / "cap" / "capacity.json")
    pilot_events = mix_run.phase_events(mix_run.Context("mixread-run1", directory, {}, SIZES, "", None, {}),
                                        "pilot-train")
    check("F1 training k = 3 -> the pilot trains at k = 2 (8 slots for 9 jobs) after its own rehearsal, MIX_MAIN",
          line.get("verdict") == "MIX_MAIN" and capacity["f1"]["train"]["k"] == 3 and
          capacity["f1"]["pilot_train"]["k"] == 2 and "train-pilot" in capacity["rehearsal"] and
          pilot_events and pilot_events[0]["slots"] == 8 and pilot_events[0]["queued"] == 9,
          {"verdict": line.get("verdict"), "f1": capacity["f1"]})
    pilot = read_json(directory / "pilot" / "pilot.json")
    main_events = mix_run.phase_events(mix_run.Context("mixread-run1", directory, {}, SIZES, "", None, {}),
                                       "main-train")
    check("... its full-load lines met (reported only); the main trial trains at k = 3 (12 slots)",
          pilot["full_load"]["lines_met"] and main_events and main_events[0]["slots"] == 12,
          pilot["full_load"]["readings"]["train"].get("invocations"))


def scenario_refusals(root, check):
    check("mixread-run2 before mixread-run1 is refused", "SEQUENCE" in (run_refusal(root, "mixread-run2") or ""))
    check("an unknown run name is refused", run(FakeEnv(World()), root, "mixread-run4")[1] == mix_run.EXIT_REFUSED)
    env = FakeEnv(World(special_ok=False))
    line, code = run(env, root)
    check("a ChatML symbol of two tokens -> INFEASIBLE, exit 4", line["verdict"] == "INFEASIBLE" and code == 4,
          line.get("reason"))
    check("after INFEASIBLE the next run name may start", run_refusal(root, "mixread-run2") is None)
    place = Path(root) / "code"
    env = FakeEnv(World(fail_once={"score-00"}))
    run(env, place)
    directory = place / "mixread-run1"
    data = read_json(directory / "inputs.json")
    write_json(directory / "inputs.json", {**data, "fingerprint": "0" * 64})
    line, code = run(env, place, resume=True, args=data["args"])
    check("resume after a code change is refused (CODE_CHANGED)", code == mix_run.EXIT_REFUSED and
          "CODE_CHANGED" in line["reason"], line.get("reason"))
    write_json(directory / "inputs.json", data)
    check("reuse from a run without a technical verdict is refused",
          "REUSE" in (run_refusal(place, "mixread-run1", dict(ARGS, reuse_run="mixread-run1", reuse=["prep"]))
                      or ""))


def scenario_wait(root, check):
    env = FakeEnv(World(cap_scale=1e-4))
    line, code = run(env, root, until="M_SCORE")
    directory = Path(root) / "mixread-run1"
    capacity = read_json(directory / "cap" / "capacity.json")
    check("main estimated above 96 hours -> waits, exit 6, wait.json, no score stage",
          code == mix_run.EXIT_WAIT and (directory / "wait.json").is_file() and capacity["main_over_limit"] and
          not (directory / "stages" / "M_SCORE.json").is_file(), line.get("reason"))
    args = dict(read_json(directory / "inputs.json")["args"], accept_long_main=True)
    line, code = run(env, root, resume=True, args=args, until="M_SCORE")
    check("resume with --accept-long-main goes on (cap kept, score done)", code == 0 and
          (directory / "stages" / "M_SCORE.json").is_file() and env.launches["cap-k1-r00"] == 1, line.get("reason"))


def scenario_numpy(check):
    try:
        import numpy  # noqa: F401
    except ImportError:
        check("neighbours: numpy version equals the exact one (skipped: no numpy here)", True, "skipped")
        return
    from work3 import mix_gpu

    world = World()
    keys = sorted(record["qkey"] for record in world.by_question.values())[:60]
    vectors = [world.vector(record["question"]) for key in keys
               for record in [next(r for r in world.by_question.values() if r["qkey"] == key)]]
    vectors[1] = list(vectors[0])  # a tie
    check("neighbours: numpy version equals the exact one",
          mix_gpu.neighbors(keys, vectors, 6) == mix_core.neighbors_exact(keys, vectors, 6))


# ----------------------------------------------------------------------------- V5 on a toy model (2.8, 2.10, 2.11)

class ToyModel:
    """A one-layer causal attention model in plain float arithmetic: an embedding of (token, position), dot-product
    attention over the visible keys (those before the query whose mask is 1), a linear output over a small
    vocabulary. It reads tokens, masks and positions as the GPU code passes them to the model, and every row is
    computed in the same order whatever else is in its batch, so the batch layouts of mix_core must give batched
    results equal bit for bit to the one-by-one results."""

    def __init__(self, vocab=13, dim=6):
        self.vocab, self.dim = vocab, dim

    def embed(self, token, position):
        return [math.sin(0.37 * token + 0.11 * position * (d + 1) + 0.5 * d) for d in range(self.dim)]

    def attend(self, keys, query):
        scores = [sum(a * b for a, b in zip(query, key)) / math.sqrt(self.dim) for key in keys]
        top = max(scores)
        weights = [math.exp(score - top) for score in scores]
        total = sum(weights)
        return [query[d] + sum(w * key[d] for w, key in zip(weights, keys)) / total for d in range(self.dim)]

    def logits(self, hidden):
        return [3.0 * sum(hidden[d] * math.cos(0.29 * v * (d + 1) + 0.7 * d) for d in range(self.dim))
                for v in range(self.vocab)]


def log_softmax(values):
    top = max(values)
    total = math.log(sum(math.exp(value - top) for value in values)) + top
    return [value - total for value in values]


def toy_scores(model, rows, pad_id, layout=mix_core.score_layout):
    """pass_scores on the toy model: no mask (causal), positions = column, the targets read at column - 1."""
    tokens, picks, counts = layout(rows, pad_id)
    totals = [0.0] * len(rows)
    for row, column in picks:
        keys = [model.embed(token, position) for position, token in enumerate(tokens[row][:column])]
        hidden = model.attend(keys, keys[-1])
        totals[row] += log_softmax(model.logits(hidden))[tokens[row][column]]
    return [total / count for total, count in zip(totals, counts)]


def toy_greedy(model, prompts, stop_id, pad_id, max_new, layout=mix_core.decode_layout):
    """greedy_batch on the toy model: the prefill keys of every row (mask 0 never attended), then one step at a time
    with the cache, done rows fed the pad as greedy_batch does."""
    tokens, mask, positions = layout(prompts, pad_id)
    n = len(prompts)
    caches = [[(model.embed(token, position), flag) for token, position, flag in zip(tokens[row], positions[row],
                                                                                    mask[row])] for row in range(n)]

    def step_logits(cache):
        keys = [vector for vector, flag in cache if flag]
        return model.logits(model.attend(keys, cache[-1][0]))

    logits = [step_logits(cache) for cache in caches]
    done, generated, last, made = [False] * n, [[] for _ in range(n)], [row[-1] for row in positions], 0
    for step in range(max_new):
        values = [max(range(len(row)), key=lambda index, row=row: (row[index], -index)) for row in logits]
        made += mix_core.greedy_collect(values, done, stop_id, generated)
        done = [flag or value == stop_id for flag, value in zip(done, values)]
        if all(done) or step == max_new - 1:
            break
        for row in range(n):
            last[row] += 1
            caches[row].append((model.embed(pad_id if done[row] else values[row], last[row]), 1))
            logits[row] = step_logits(caches[row])
    return generated, made


def toy_cases(seed=1217, count=24):
    """Prompts of different lengths and (prompt + target, target length) rows, with pad 0 and stop 5."""
    import random

    rng = random.Random(seed)
    prompts = [[rng.randrange(1, 13) for _ in range(rng.randrange(1, 10))] for _ in range(count)]
    rows = [(prompt + [rng.randrange(1, 13) for _ in range(width)], width)
            for prompt, width in zip(prompts, [rng.randrange(1, 4) for _ in range(count)])]
    return prompts, rows


def toy_equivalence(cap=40, score_layout=mix_core.score_layout, decode_layout=mix_core.decode_layout, seed=1217):
    """V5 on the toy model: batched under `cap` (mix_gpu.length_batches, as score_many and decode_many batch)
    against one by one. Returns (scores equal, predictions equal, rows that differ)."""
    model, pad, stop = ToyModel(), 0, 5
    prompts, rows = toy_cases(seed)
    batched_s = [None] * len(rows)
    for batch in mix_gpu.length_batches([len(ids) for ids, _ in rows], cap):
        for index, value in zip(batch, toy_scores(model, [rows[i] for i in batch], pad, score_layout)):
            batched_s[index] = value
    single_s = [toy_scores(model, [row], pad, score_layout)[0] for row in rows]
    batched_p = [None] * len(prompts)
    for batch in mix_gpu.length_batches([len(ids) for ids in prompts], cap, 4):
        found, _ = toy_greedy(model, [prompts[i] for i in batch], stop, pad, 4, decode_layout)
        for index, value in zip(batch, found):
            batched_p[index] = value
    single_p = [toy_greedy(model, [ids], stop, pad, 4, decode_layout)[0][0] for ids in prompts]
    differ = {"s": [i for i, (a, b) in enumerate(zip(batched_s, single_s)) if a != b],
              "pred": [i for i, (a, b) in enumerate(zip(batched_p, single_p)) if a != b]}
    return not differ["s"], not differ["pred"], differ


def wrong_decode_layout(prompts, pad_id):
    """A broken variant for the checks: left padding with positions over the padded width."""
    tokens, mask, _ = mix_core.decode_layout(prompts, pad_id)
    return tokens, mask, [list(range(len(row))) for row in tokens]


def wrong_score_layout(rows, pad_id):
    """A broken variant for the checks: left padding without a mask (the pads are attended)."""
    width = max(len(ids) for ids, _ in rows)
    tokens = [[pad_id] * (width - len(ids)) + list(ids) for ids, _ in rows]
    picks = [(row, column) for row, (ids, count) in enumerate(rows) for column in range(width - count, width)]
    return tokens, picks, [count for _, count in rows]


def scenario_v5(root, check):
    """V5 (2.11): the batch layouts against one-by-one runs on the toy model; then the recovery of #V5 on the fake
    world: run1 stops at cap, run2 takes over its prep and fails V5 (INVALID at M_SCORE), run3 takes over run2's prep,
    scores again and reaches a verdict."""
    for cap in (12, 40, 1 << 20):
        s_ok, p_ok, differ = toy_equivalence(cap)
        check(f"toy model, cap {cap}: batched scores and greedy predictions equal one by one, bit for bit",
              s_ok and p_ok, differ)
    s_ok, _p, differ = toy_equivalence(40, score_layout=wrong_score_layout)
    check("toy model: a wrong scoring layout (left padding, no mask) is caught", not s_ok, differ)
    _s, p_ok, differ = toy_equivalence(40, decode_layout=wrong_decode_layout)
    check("toy model: a wrong decoding layout (positions over the padded width) is caught", not p_ok, differ)
    place = Path(root) / "chain"
    line, code = run(FakeEnv(World(no_fit=True)), place)
    check("chain run1: FULL_LOAD_FAIL at M_CAP", line["verdict"] == "FULL_LOAD_FAIL" and code == 5, line.get("reason"))
    line, code = run(FakeEnv(World(v5_same=False)), place, "mixread-run2",
                     dict(ARGS, reuse_run="mixread-run1", reuse=["prep"]))
    check("chain run2: prep taken over from run1, V5 fails -> INVALID at M_SCORE, exit 1",
          line["verdict"] == "INVALID" and code == 1 and "V5" in str(line.get("reason")), line.get("reason"))
    env3 = FakeEnv(World())
    line, code = run(env3, place, "mixread-run3", dict(ARGS, reuse_run="mixread-run2", reuse=["prep"]))
    validity = read_json(place / "mixread-run3" / "validity.json") if (place / "mixread-run3" /
                                                                        "validity.json").is_file() else {}
    check("chain run3: prep taken over from run2 (itself taken over), score and V5 run again, MIX_MAIN",
          line["verdict"] == "MIX_MAIN" and code == 0 and
          (place / "mixread-run3" / "prep" / "REUSED.json").is_file() and
          not any(job.startswith("retrieve-") for job in env3.launches) and "v5" in env3.launches and
          validity.get("checks", {}).get("V5", {}).get("pass") is True, line.get("reason"))
    check("chain: run2's INVALID stays recorded", read_json(place / "mixread-run2" / "verdict.json")["verdict"] ==
          "INVALID")


SCENARIOS = (("main", scenario_main), ("rows", scenario_rows), ("untestable", scenario_untestable),
             ("invalid", scenario_invalid), ("pilot_stop", scenario_pilot_stop), ("full_load", scenario_full_load),
             ("resume", scenario_resume), ("refusals", scenario_refusals), ("wait", scenario_wait),
             ("gpus", scenario_gpus), ("v5", scenario_v5))


def run_selftest(out, keep=False):
    started = time.time()
    check = Check()
    work = Path(tempfile.mkdtemp(prefix="mixread-selftest-"))
    errors = []
    try:
        for label, function in SCENARIOS:
            try:
                function(work / label, check)
            except Exception as error:
                errors.append(f"{label}: {type(error).__name__}: {error}")
                check(f"{label}: ran without an exception", False, traceback.format_exc()[-2000:])
        scenario_numpy(check)
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    passed = sum(item["pass"] for item in check.items)
    result = {"protocol": mix_core.PROTOCOL, "trial": "mixread-selftest", "checks": check.items,
              "passed": passed, "total": len(check.items), "pass": passed == len(check.items) and not errors,
              "errors": errors, "seconds": round(time.time() - started, 1), "sizes": asdict(SIZES),
              "work": str(work) if keep else None}
    write_json(Path(out), result)
    return result


def selftest(out):
    """The command line: every scenario, the result written to `out`; (final line, exit code 0 or 1)."""
    result = run_selftest(out)
    line = {"selftest": "mixread", "pass": result["pass"], "passed": result["passed"], "total": result["total"],
            "errors": result["errors"], "out": str(out)}
    return line, 0 if result["pass"] else 1
