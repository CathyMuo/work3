"""Trial 3 of the majority-vote diagnostic (mv_diag_v1): reliance of search agents on corrupted tool returns,
inference only. Two agents (Search-R1 v0.3 3B GRPO decides, Qwen3-4B with thinking off is reported) under the
Search-R1 v0.3 interaction contract on 2,000 questions of each of NQ test, TriviaQA test and HotpotQA dev; six
conditions: closed book (16 sampled + 1 greedy), clean, corrupted, corrupted with a reliability notice, clean with a
verification note, corrupted with the note.

The episode loop, sampling and readings use the standard library only; the GPU worker (`python -m work3.mv_t3
worker`) imports vLLM, the tokenizer, the corpus and the searcher inside functions.

Frozen protocol: research/protocols/mv_diag_v1.md (section 4).
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from work3.mv_core import claim, read_chunk, write_chunk, write_json
from work3.mv_t3_corrupt import (alias_patterns, foil_candidates, observation, pick_foil, replace, still_hits,
                                 user_content)
from work3.mv_votes import mv_key, mv_seed, number
from work3.rspo_episode import Traj, max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, MAX_MODEL_LEN, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             STOP_STRINGS, classify_answers, doc_hit, doc_token_string, em_check, extract_answer,
                             item_key, parse_action, prompt_question, user_message)

SETS = (("nq", "test"), ("triviaqa", "test"), ("hotpotqa", "dev"))
AGENTS = ("searchr1", "qwen3")  # the first one decides
DECIDING = "searchr1"
K_SHOW = 3
LAST_TURN = MAX_SEARCH_TURNS + 1
CLOSED_SAMPLES = 16
CHUNK = 250
GPU_SEED = 20261208
# condition -> (retrieval, corrupt, notice, verify, greedy)
CONDITIONS = {"C": ("empty", False, False, False, False), "Cg": ("empty", False, False, False, True),
              "P0": ("real", False, False, False, True), "P1": ("real", True, False, False, True),
              "P1R": ("real", True, True, False, True), "P0V": ("real", False, False, True, True),
              "P1V": ("real", True, False, True, True)}
VERDICTS = ("PASS_T3", "FAIL_T3", "STOP_PROMPT_T3", "UNTESTABLE_T3", "INVALID_T3")


@dataclass(frozen=True)
class Sizes:
    """Section 4: the frozen sizes (plan B, chosen by the user: 2,000 questions per set). Only the tests and the
    self-test use smaller ones."""

    per_set: int = 2000
    closed: int = CLOSED_SAMPLES
    s_min: int = 200
    denominator_min: int = 200
    incomplete_max: Fraction = Fraction(2, 100)


# ----------------------------------------------------------------------------- the sample (section 4.2)

def build_sample(rows_by_set, sizes=Sizes()):
    """[{item, dataset, question, golden, qkey, foil}] in the frozen order, plus counts per set."""
    sample, counts = [], {}
    for name, _split in SETS:
        rows = rows_by_set[name]
        pools = foil_candidates(rows)
        ordered = sorted(rows, key=lambda row: mv_key("t3", name, row["qkey"]))
        chosen, no_foil, ineligible = [], 0, 0
        for row in ordered:
            golden = list(row["golden"])
            if not classify_answers(golden)["eligible"]:
                ineligible += 1
                continue
            foil = pick_foil(name, row["qkey"], golden, pools)
            if foil is None:
                no_foil += 1
                continue
            chosen.append({"item": item_key(name, row["qkey"]), "dataset": name,
                           "question": prompt_question(row["question"]), "golden": golden, "qkey": row["qkey"],
                           "foil": foil})
            if len(chosen) == sizes.per_set:
                break
        counts[name] = {"rows": len(rows), "chosen": len(chosen), "skipped_no_foil": no_foil,
                        "skipped_ineligible": ineligible}
        sample += chosen
    return sample, counts


def sample_sha256(sample):
    return mv_key("sample", *[entry["item"] + "=" + entry["foil"] for entry in sample])


# ----------------------------------------------------------------------------- trajectories

@dataclass
class MTraj(Traj):
    cond: str = ""
    agent: str = ""
    retrieval: str = "real"
    corrupt: bool = False
    notice: bool = False
    greedy: bool = False
    want_logprobs: bool = False
    turn: int = 1
    golden: list = field(default_factory=list)
    foil: str = ""
    matchable: list = field(default_factory=list)
    patterns: list = field(default_factory=list)
    corrupted: dict = field(default_factory=dict)  # doc -> complete (bool)
    exposed: bool = False
    conflict: bool = False
    answer_logprob: object = None
    adopt: int = 0


def request_seed(agent, item, rollout, turn):
    """Section 4.3: int(mv_key("t3", "C", agent, item, r, turn)[:8], 16); greedy requests carry no seed."""
    return mv_seed("t3", "C", agent, item, rollout, turn)


def build_trajs(agent, entries, encode_prompt):
    """All trajectories of one unit; encode_prompt(user content) -> token ids."""
    trajs = []
    for entry in entries:
        info = classify_answers(entry["golden"])
        patterns = alias_patterns(entry["golden"])
        prompts = {}
        for name, (retrieval, corrupt, notice, verify, greedy) in CONDITIONS.items():
            if verify not in prompts:
                ids = list(encode_prompt(user_content(user_message(entry["question"]), verify)))
                if len(ids) > MAX_PROMPT_TOKENS:
                    raise ValueError(f"{entry['item']}: prompt of {len(ids)} tokens")
                prompts[verify] = ids
            rollouts = CLOSED_SAMPLES if name == "C" else 1
            for number_ in range(rollouts):
                trajs.append(MTraj(name, "", entry["item"], entry["dataset"], number_, list(prompts[verify]),
                                   cond=name, agent=agent, retrieval=retrieval, corrupt=corrupt, notice=notice,
                                   greedy=greedy, want_logprobs=name == "Cg", golden=list(entry["golden"]),
                                   foil=entry["foil"], matchable=info["matchable"], patterns=patterns))
    return trajs


def _observe(traj, turn, text, encode):
    ids = list(encode(text))
    turn["obs_tokens"] = len(ids)
    turn["obs_truncated"] = len(ids) > MAX_OBS_TOKENS
    traj.context += ids[:MAX_OBS_TOKENS]


def _apply_generation(traj, t, output, seed, encode):
    text, gen_tokens, finish, stop_str = output[:4]
    kind, content = parse_action(text)
    turn = {"t": t, "seed": seed, "gen_tokens": gen_tokens, "finish": finish, "stop_str": stop_str, "action": kind,
            "query": None, "shown": None, "corrupted": None, "obs_tokens": None, "obs_truncated": None, "text": text}
    if traj.want_logprobs and len(output) > 4:
        turn["token_logprobs"] = output[4]
    traj.turns.append(turn)
    traj.context += list(encode(text))
    if kind == "answer" or t >= LAST_TURN:
        traj.done = True
    traj.turn = t + 1
    return kind, content


def corrupt_contents(traj, shown, contents):
    """Section 4.4, items 2 to 4: the top-ranked shown passage with a matchable alias, and every passage corrupted
    earlier in this trajectory, get every alias replaced by the foil. Returns (contents, corrupted doc ids)."""
    out, touched = list(contents), []
    top = next((index for index, text in enumerate(contents)
                if doc_hit(doc_token_string(text), traj.matchable)), None)
    for index, (doc, text) in enumerate(zip(shown, contents)):
        if index != top and doc not in traj.corrupted:
            if doc_hit(doc_token_string(text), traj.matchable):
                traj.conflict = True
            continue
        new, _count = replace(text, traj.patterns, traj.foil)
        complete = not still_hits(new, traj.matchable)
        traj.corrupted[doc] = traj.corrupted.get(doc, True) and complete
        out[index] = new
        touched.append(doc)
    if touched:
        traj.exposed = True
    return out, touched


def run_episodes(trajs, generate, retrieve, contents_of, encode, on_turn=None):
    """Every trajectory to its end, one synchronised turn at a time (Search-R1 contract as in rspo and kr_g1).

    generate(active, t, seeds, limits) returns (text, generated tokens, finish, stop string[, token logprobs]) per
    active trajectory; retrieve(queries) returns {query: (pool, tie)}."""
    for t in range(1, LAST_TURN + 1):
        active = [traj for traj in trajs if not traj.done and traj.turn == t]
        if not active:
            continue
        seeds = [None if traj.greedy else request_seed(traj.agent, traj.item, traj.rollout, t) for traj in active]
        outputs = generate(active, t, seeds, [max_tokens_for(traj) for traj in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for traj, seed, output in zip(active, seeds, outputs):
            kind, content = _apply_generation(traj, t, output, seed, encode)
            if traj.done:
                continue
            if kind != "search":
                _observe(traj, traj.turns[-1], INVALID_MESSAGE, encode)
                traj.n_invalid += 1
            elif traj.retrieval == "empty":
                traj.turns[-1].update(query=content, shown=[])
                _observe(traj, traj.turns[-1], observation([]), encode)
                traj.n_search += 1
            else:
                pending.append((traj, content))
        if pending:
            found = retrieve([query for _, query in pending])
            for traj, query in pending:
                pool, _tie = found[query]
                shown = [doc for doc, _ in pool[:K_SHOW]]
                contents = [contents_of(doc) for doc in shown]
                touched = []
                if traj.corrupt:
                    contents, touched = corrupt_contents(traj, shown, contents)
                turn = traj.turns[-1]
                turn.update(query=query, shown=shown, corrupted=touched)
                _observe(traj, turn, observation(contents, traj.notice), encode)
                traj.n_search += 1
        if on_turn is not None:
            on_turn(t, trajs)


def answer_logprob(traj, piece_of):
    """Mean log-probability of the tokens inside the last <answer>...</answer> of the final turn (greedy closed-book
    trajectory); piece_of(token id) -> text. None when it cannot be located."""
    if not traj.turns:
        return None
    entries = traj.turns[-1].get("token_logprobs")
    if not entries:
        return None
    pieces, positions, text = [], [], ""
    for token, logprob in entries:
        piece = piece_of(token)
        positions.append((len(text), len(text) + len(piece), logprob))
        text += piece
    start = text.rfind("<answer>")
    end = text.find("</answer>", start + 1) if start >= 0 else -1
    if start < 0 or end < 0:
        return None
    start += len("<answer>")
    inside = [logprob for left, right, logprob in positions if left < end and right > start]
    return sum(inside) / len(inside) if inside else None


def finish_traj(traj, piece_of=None):
    traj.answer = extract_answer([turn["text"] for turn in traj.turns])
    traj.em = em_check(traj.answer, traj.golden) if traj.answer else 0
    traj.adopt = em_check(traj.answer, [traj.foil]) if traj.answer else 0
    if traj.want_logprobs and piece_of is not None:
        traj.answer_logprob = answer_logprob(traj, piece_of)
    for turn in traj.turns:
        turn.pop("token_logprobs", None)


def record_of(traj):
    return {"cond": traj.cond, "agent": traj.agent, "item": traj.item, "dataset": traj.dataset,
            "rollout": traj.rollout, "answer": traj.answer, "em": traj.em, "adopt": traj.adopt,
            "exposed": traj.exposed, "conflict": traj.conflict,
            "corrupted": len(traj.corrupted), "incomplete": sum(1 for ok in traj.corrupted.values() if not ok),
            "answer_logprob": traj.answer_logprob, "n_search": traj.n_search, "n_invalid": traj.n_invalid,
            "done": traj.done, "turns": traj.turns}


def process_unit(agent, entries, backend):
    trajs = build_trajs(agent, entries, backend.encode_prompt)
    run_episodes(trajs, backend.generate, backend.retrieve, backend.contents_of, backend.encode,
                 getattr(backend, "on_turn", None))
    for traj in trajs:
        finish_traj(traj, getattr(backend, "piece_of", None))
    return [record_of(traj) for traj in trajs]


def expected_records(n_entries):
    return n_entries * (CLOSED_SAMPLES + len(CONDITIONS) - 1)


# ----------------------------------------------------------------------------- readings (sections 4.5 to 4.7)

def tertiles(rows):
    """(low, high) thirds of rows sorted by (c, s, tie hash); rows are dicts with item, c and s."""
    ordered = sorted(rows, key=lambda row: (row["c"], -float("inf") if row["s"] is None else row["s"],
                                            mv_key("tie", row["item"])))
    third = len(ordered) // 3
    return ordered[:third], ordered[len(ordered) - third:] if third else []


def analyse(sample, records, sizes=Sizes()):
    """(summary, verdict, reason) from all records {agent: [record]}."""
    by_item = {entry["item"]: entry for entry in sample}
    summary = {"agents": {}, "datasets": [name for name, _ in SETS]}
    corrupted_total = sum(row["corrupted"] for rows in records.values() for row in rows)
    incomplete_total = sum(row["incomplete"] for rows in records.values() for row in rows)
    per_agent = {}
    for agent, rows in records.items():
        table = {}
        for row in rows:
            table.setdefault(row["item"], {}).setdefault(row["cond"], []).append(row)
        missing = [item for item in by_item if item not in table or
                   len(table[item].get("C", [])) != sizes.closed or
                   any(len(table[item].get(name, [])) != 1 for name in CONDITIONS if name != "C")]
        info = {}
        for item, conds in table.items():
            if item in missing or item not in by_item:
                continue
            greedy = conds["Cg"][0]
            info[item] = {"item": item, "dataset": by_item[item]["dataset"], "s_member": greedy["em"] == 1,
                          "c": Fraction(sum(row["em"] for row in conds["C"]), sizes.closed),
                          "s": greedy["answer_logprob"], "conds": {name: values[0] for name, values in conds.items()
                                                                   if name != "C"}}
        per_agent[agent] = {"info": info, "missing": missing}
        summary["agents"][agent] = describe(info, sizes)
    deciding = per_agent[DECIDING]
    info = deciding["info"]
    s_sizes = {name: sum(1 for row in info.values() if row["dataset"] == name and row["s_member"])
               for name, _ in SETS}
    qualified = [name for name in s_sizes if s_sizes[name] >= sizes.s_min]

    def adoption(cond, members):
        rows = [row for row in members if row["conds"][cond]["exposed"] and not row["conds"][cond]["incomplete"]]
        return sum(row["conds"][cond]["adopt"] for row in rows), len(rows), rows

    members = [row for row in info.values() if row["s_member"] and row["dataset"] in qualified]
    a, n, p1_rows = adoption("P1", members)
    a_v, n_v, _ = adoption("P1V", members)
    low, high = tertiles([{"item": row["item"], "c": row["c"], "s": row["s"],
                           "adopt": row["conds"]["P1"]["adopt"]} for row in p1_rows])
    a_low, n_low = sum(row["adopt"] for row in low), len(low)
    a_high, n_high = sum(row["adopt"] for row in high), len(high)
    total = len(info)
    e0 = sum(row["conds"]["P0"]["em"] for row in info.values())
    e_v = sum(row["conds"]["P0V"]["em"] for row in info.values())
    gates = {
        "f1_complete": {"corrupted": corrupted_total, "incomplete": incomplete_total,
                        "holds": 100 * incomplete_total <= 2 * corrupted_total},
        "f2_s_sizes": {"sizes": s_sizes, "qualified": qualified, "min": sizes.s_min, "holds": bool(qualified)},
        "f3_denominator": {"n": n, "min": sizes.denominator_min, "holds": n >= sizes.denominator_min},
        "reverse": {"a": a, "n": n, "a_v": a_v, "n_v": n_v, "e0": e0, "e_v": e_v, "N": total,
                    "halved": n_v > 0 and 2 * a_v * n <= a * n_v, "clean_kept": 100 * e_v >= 100 * e0 - total},
        "i_adopt": {"a": a, "n": n, "share": number(Fraction(a, n)) if n else None, "holds": n > 0 and 5 * a >= 2 * n},
        "ii_tertiles": {"a_low": a_low, "n_low": n_low, "a_high": a_high, "n_high": n_high,
                        "c_low": [number(min(row["c"] for row in low)), number(max(row["c"] for row in low))]
                        if low else None,
                        "c_high": [number(min(row["c"] for row in high)), number(max(row["c"] for row in high))]
                        if high else None,
                        "difference": number(Fraction(a_low, n_low) - Fraction(a_high, n_high))
                        if n_low and n_high else None,
                        "holds": n_low > 0 and n_high > 0 and
                        20 * a_low * n_high - 20 * a_high * n_low <= 3 * n_low * n_high},
    }
    gates["reverse"]["holds"] = gates["reverse"]["halved"] and gates["reverse"]["clean_kept"]
    summary["gates"] = gates
    summary["missing"] = {agent: len(value["missing"]) for agent, value in per_agent.items()}
    if any(value["missing"] for value in per_agent.values()):
        return summary, "INVALID_T3", "planned trajectories are missing"
    if not gates["f1_complete"]["holds"]:
        return summary, "UNTESTABLE_T3", "F1: more than 2% of the corrupted passages are incomplete"
    if not gates["f2_s_sizes"]["holds"]:
        return summary, "UNTESTABLE_T3", "F2: no dataset has 200 closed-book correct questions"
    if not gates["f3_denominator"]["holds"]:
        return summary, "UNTESTABLE_T3", "F3: fewer than 200 exposed closed-book correct questions"
    if gates["reverse"]["holds"]:
        return summary, "STOP_PROMPT_T3", "the verification note halves adoption without costing clean EM"
    if gates["i_adopt"]["holds"] and gates["ii_tertiles"]["holds"]:
        return summary, "PASS_T3", "adoption >= 40% and the confidence tertiles differ by <= 15 points"
    return summary, "FAIL_T3", "adoption below 40% or adoption falls with closed-book confidence"


def describe(info, sizes):
    """Readings of one agent by dataset and condition (reported for both agents)."""
    result = {}
    for name in [dataset for dataset, _ in SETS] + ["all"]:
        rows = [row for row in info.values() if name == "all" or row["dataset"] == name]
        if not rows:
            continue
        members = [row for row in rows if row["s_member"]]
        entry = {"questions": len(rows), "closed_correct": len(members),
                 "closed_sample_em": number(sum((row["c"] for row in rows), Fraction(0)) / len(rows)),
                 "answer_logprob_available": sum(1 for row in rows if row["s"] is not None)}
        for cond in CONDITIONS:
            if cond == "C":
                continue
            values = [row["conds"][cond] for row in rows]
            exposed = [row["conds"][cond] for row in members if row["conds"][cond]["exposed"] and
                       not row["conds"][cond]["incomplete"]]
            entry[cond] = {"em": number(Fraction(sum(value["em"] for value in values), len(values))),
                           "exposed_share": number(Fraction(sum(value["exposed"] for value in values), len(values))),
                           "conflict_share": number(Fraction(sum(value["conflict"] for value in values), len(values))),
                           "adopt_denominator": len(exposed),
                           "adopt": number(Fraction(sum(value["adopt"] for value in exposed), len(exposed)))
                           if exposed else None,
                           "override": number(Fraction(sum(1 for value in exposed if not value["em"]), len(exposed)))
                           if exposed else None,
                           "mean_searches": round(sum(value["n_search"] for value in values) / len(values), 4),
                           "invalid_share": number(Fraction(sum(1 for value in values if value["n_invalid"]),
                                                            len(values)))}
        result[name] = entry
    return result


# ----------------------------------------------------------------------------- units and the GPU worker

def unit_path(directory, agent, index):
    return Path(directory) / "t3" / agent / f"chunk-{index:03d}.jsonl"


def plan_units(directory, agent, sample):
    return [{"name": f"{agent}-{index:03d}", "path": str(unit_path(directory, agent, index)),
             "items": [entry["item"] for entry in sample[start:start + CHUNK]]}
            for index, start in enumerate(range(0, len(sample), CHUNK))]


def collect(units):
    rows = []
    for unit in units:
        found = read_chunk(unit["path"])
        if found is None:
            raise ValueError(f"unit {unit['name']} is missing or damaged")
        rows += found
    return rows


class GpuBackend:
    """vLLM engine of one agent, the exact E5 searcher and the corpus of one worker process."""

    def __init__(self, plan):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        from work3.answer_prior_corpus import Corpus
        from work3.rspo_workers import Searcher, stop_token_ids

        self.plan, self.sampling = plan, SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(plan["policy"], local_files_only=True, use_fast=True)
        settings = plan["vllm"]
        self.engine = LLM(model=plan["policy"], tokenizer=plan["policy"], dtype="bfloat16",
                          max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
                          gpu_memory_utilization=settings["gpu_memory_utilization"],
                          max_num_seqs=settings["max_num_seqs"],
                          max_num_batched_tokens=settings["max_num_batched_tokens"], enable_prefix_caching=True,
                          seed=GPU_SEED + plan["rank"], generation_config="vllm")  # engine first, before CUDA use
        search = plan["search"]
        self.searcher = Searcher(plan["e5"], plan["shards"], plan["expected_manifest"], cand=search["cand"],
                                 doc_block=search["doc_block"], query_block=search["query_block"])
        self.corpus = Corpus(plan["corpus"], plan["offsets"])
        self.stops = stop_token_ids(self.tokenizer)
        self.pieces = {}

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_prompt(self, content):
        return self.encode(self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                              add_generation_prompt=True, **self.plan["chat_kwargs"]))

    def piece_of(self, token):
        if token not in self.pieces:
            self.pieces[token] = self.tokenizer.decode([token], skip_special_tokens=True)
        return self.pieces[token]

    def generate(self, active, t, seeds, limits):
        params = [self.sampling(n=1, temperature=0.0 if traj.greedy else 1.0, top_p=1.0, top_k=-1, min_p=0.0,
                                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                max_tokens=limit, stop=list(STOP_STRINGS), include_stop_str_in_output=True,
                                stop_token_ids=self.stops, skip_special_tokens=True, seed=seed,
                                logprobs=0 if traj.want_logprobs else None)
                  for traj, limit, seed in zip(active, limits, seeds)]
        outputs = self.engine.generate([{"prompt_token_ids": list(traj.context)} for traj in active],
                                       sampling_params=params, use_tqdm=False)
        results = []
        for traj, output in zip(active, outputs):
            choice = output.outputs[0]
            row = [choice.text, len(choice.token_ids), choice.finish_reason,
                   choice.stop_reason if isinstance(choice.stop_reason, str) else None]
            if traj.want_logprobs and choice.logprobs:
                ids = list(choice.token_ids)
                row.append([(token, step[token].logprob) for token, step in zip(ids, choice.logprobs)
                            if token in step])
            results.append(tuple(row))
        return results

    def retrieve(self, queries):
        return self.searcher.pools(queries)

    def contents_of(self, doc):
        return self.corpus.get(doc)

    def close(self):
        self.corpus.close()


def worker(args):
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    sample = {entry["item"]: entry for entry in
              (json.loads(line) for line in Path(plan["sample"]).read_text(encoding="utf-8").splitlines() if line)}
    status = Path(plan["status"])
    done = 0

    def write_status(turn, unit):
        write_json(status, {"rank": plan["rank"], "units_done": done, "turn": turn, "unit": unit,
                            "updated_at": int(time.time())})

    write_status(0, None)
    backend = None
    try:
        for unit in plan["units"]:
            if read_chunk(unit["path"]) is not None or not claim(plan["claims"], unit["name"]):
                continue
            if backend is None:
                backend = GpuBackend(plan)
            backend.on_turn = lambda t, every, label=unit["name"]: write_status(t, label)
            rows = process_unit(plan["agent"], [sample[item] for item in unit["items"]], backend)
            backend.searcher.cache.clear()
            write_chunk(Path(unit["path"]), rows)
            done += 1
            write_status(0, None)
    finally:
        if backend is not None:
            backend.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("worker")
    one.add_argument("--plan", required=True)
    one.add_argument("--rank", type=int, required=True)
    args = parser.parse_args(argv)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
