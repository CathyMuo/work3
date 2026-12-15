"""reach_diag_v1: the GPU worker (protocol sections 2.4-2.8, 2.11, 2.12).

One process per GPU claims units of jobs and writes one chunk per unit (mv_core.write_chunk), as in sel_gpu. Tasks:
  rsample      trajectories of the agent contract with the extended record of 2.4 (sampled or greedy)
  replaycheck  V1: the same queries searched twice
  verify       2.6: the candidates and queries of every decision point of a sample, searched in one batch
  cont         2.7 and 2.8: continuations from a relabelled state, one hinted turn
  eval         2.12: greedy end-to-end trajectories and greedy continuations from recorded states
  smokegen     2.11: one greedy turn of a merged model (the smoke test)
The functions take a backend object (encode, decode, encode_prompt, generate, retrieve, contents_of), so the tests and
the self-test drive them with a fake one; the real backend is sel_gpu.SelBackend.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from work3 import reach_core, reach_text
from work3.mv_core import claim, json_lines, read_chunk, write_chunk, write_json
from work3.rspo_episode import max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, K_SHOW, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             classify_answers, doc_hit, doc_token_string, extract_answer, information_block,
                             normalize_answer, parse_action)
from work3.sel_gpu import task_replay_check, visible_contents
from work3.sel_prompts import agent_prompt

LAST_TURN = MAX_SEARCH_TURNS + 1


def context_sha(ids):
    return hashlib.sha256(",".join(str(token) for token in ids).encode("ascii")).hexdigest()


class Req:
    """One generation stream: its context ids, the generated turns and what it saw."""

    def __init__(self, item, context, greedy, golden=None, tag=None, first=1):
        self.item, self.context, self.greedy, self.want_logprobs = item, list(context), greedy, False
        self.first = first
        self.tag, self.turns, self.done, self.n_search, self.n_invalid = tag, [], False, 0, 0
        self.golden = golden
        self.aliases = classify_answers(golden) if golden is not None else None
        self.parts = []


# ----------------------------------------------------------------------------- the agent contract (2.4)

def observe(req, turn, query, docs, backend):
    contents = [backend.contents_of(doc) for doc in docs]
    ids = list(backend.encode(information_block(contents)))
    req.context += ids[:MAX_OBS_TOKENS]
    parts, cut = visible_contents(contents, backend)
    turn.update(query=query, shown=list(docs), cut=bool(cut))
    if req.aliases is not None:
        eligible = req.aliases["eligible"]
        ranks = [rank for rank, part in enumerate(parts)
                 if eligible and doc_hit(doc_token_string(part), req.aliases["matchable"])]
        turn.update(hit=bool(ranks), hit_ranks=ranks,
                    hit_strict=eligible and any(doc_hit(doc_token_string(part), req.aliases["strict"])
                                                for part in parts))
    req.parts += parts
    req.n_search += 1


def run_turns(reqs, backend, seed_of):
    """The contract from each request's turn `first` to turn 5: turns 1-4 search (executed), the 5th turn's search
    is not executed, no closing turn; each turn at most 500 new tokens; observations cut to 500 tokens
    (sel_gpu.run_agent, with the extended record). Requests that start later join the batch at their turn."""
    if not reqs:
        return
    for t in range(min(req.first for req in reqs), LAST_TURN + 1):
        active = [req for req in reqs if not req.done and req.first <= t]
        if not active:
            break
        seeds = [None if req.greedy else seed_of(req, t) for req in active]
        outputs = backend.generate(active, t, seeds, [max_tokens_for(req) for req in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for req, seed, output in zip(active, seeds, outputs):
            text, gen_tokens, finish = output[0], output[1], output[2]
            kind, content = parse_action(text)
            ids = list(backend.encode(text))
            turn = {"t": t, "seed": seed, "action": kind, "query": None, "text": text,
                    "ctx_before": len(req.context), "text_tokens": len(ids), "gen_tokens": gen_tokens,
                    "finish": finish, "shown": None}
            req.turns.append(turn)
            req.context += ids
            if kind == "answer" or t >= LAST_TURN:
                req.done = True
                continue
            if kind == "search":
                pending.append((req, turn, content))
            else:
                req.context += list(backend.encode(INVALID_MESSAGE))[:MAX_OBS_TOKENS]
                req.n_invalid += 1
        if pending:
            found = backend.retrieve([query for _, _, query in pending])
            for req, turn, query in pending:
                observe(req, turn, query, [doc for doc, _ in found[query][0][:K_SHOW]], backend)
    for req in reqs:
        req.done = True


def outcome(req, turns=None):
    """(answer, em) of the generated turns (all of them, or the given ones)."""
    turns = req.turns if turns is None else turns
    answer = extract_answer([turn["text"] for turn in turns])
    key = normalize_answer(answer) if answer else ""
    return answer, int(bool(key) and key in set(reach_core.gold_keys(req.golden or [])))


def record_of(req, rollout):
    answer, em = outcome(req)
    T = None
    for turn in req.turns:
        if reach_text.ANSWER.search(turn["text"]):
            T = turn["t"]
    return {"item": req.item, "dataset": req.tag, "rollout": rollout, "greedy": req.greedy, "answer": answer,
            "em": em, "T": T, "n_search": req.n_search, "n_invalid": req.n_invalid,
            "gen_tokens": sum(turn["gen_tokens"] for turn in req.turns),
            "hit": any(turn.get("hit") for turn in req.turns),
            "ans_in_docs": reach_text.answer_in(answer, req.parts),
            "ctx_sha": context_sha(req.context), "ctx_len": len(req.context), "turns": req.turns}


def prompt_ids(question, backend):
    ids = list(backend.encode_prompt(agent_prompt(question)))
    if len(ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt of {len(ids)} tokens")
    return ids


def task_rsample(jobs, backend, plan):
    """plan: label (the set), samples, greedy. One record per trajectory (rollout -1: greedy)."""
    label, reqs, rollouts = plan["label"], [], []
    for job in jobs:
        ids = prompt_ids(job["question"], backend)
        for rollout in range(plan["samples"]):
            reqs.append(Req(job["item"], ids, False, job["golden"], job["dataset"]))
            rollouts.append(rollout)
        if plan.get("greedy"):
            reqs.append(Req(job["item"], ids, True, job["golden"], job["dataset"]))
            rollouts.append(-1)
    by_req = dict(zip(map(id, reqs), rollouts))
    run_turns(reqs, backend, lambda req, t: reach_core.reach_seed("sample", label, req.item, by_req[id(req)], t))
    return [record_of(req, by_req[id(req)]) for req in reqs]


# ----------------------------------------------------------------------------- rebuilding a context (V3)

def rebuild(question, turns, backend, until=None):
    """The context of a recorded trajectory, token for token as run_turns built it: (ids, the start of every turn,
    the observation blocks [{t, start, end, contents, cut}]); with `until`, only the turns before it."""
    ids = prompt_ids(question, backend)
    starts, blocks = {}, []
    for turn in turns:
        t = turn["t"]
        if until is not None and t >= until:
            break
        starts[t] = len(ids)
        ids += list(backend.encode(turn["text"]))
        if turn["action"] == "answer" or t >= LAST_TURN:
            continue
        if turn["action"] == "search":
            contents = [backend.contents_of(doc) for doc in turn["shown"]]
            block = list(backend.encode(information_block(contents)))
            blocks.append({"t": t, "start": len(ids), "contents": contents, "cut": len(block) > MAX_OBS_TOKENS})
            ids += block[:MAX_OBS_TOKENS]
            blocks[-1]["end"] = len(ids)
        else:
            ids += list(backend.encode(INVALID_MESSAGE))[:MAX_OBS_TOKENS]
    return ids, starts, blocks


def checked_rebuild(job, backend):
    ids, starts, blocks = rebuild(job["question"], job["turns"], backend)
    return ids, starts, blocks, context_sha(ids) == job["ctx_sha"]


# ----------------------------------------------------------------------------- candidates and reachability (2.6)

def decision_points(turns):
    return [turn for turn in turns if turn["t"] <= MAX_SEARCH_TURNS and
            (turn["action"] == "answer" or (turn["action"] == "search" and turn.get("shown") is not None))]


def task_verify(jobs, backend, plan):
    """jobs: {"id", "item", "rollout", "question", "golden", "turns"} (ME samples). Every query of every decision
    point is searched in one batch; returns t*, e*, q* and C_t* with the reachability of each template."""
    prepared, all_queries = [], []
    for job in jobs:
        aliases = classify_answers(job["golden"])
        parts = {}
        for turn in job["turns"]:
            if turn["action"] == "search" and turn.get("shown") is not None and turn["t"] < LAST_TURN:
                parts[turn["t"]] = visible_contents([backend.contents_of(doc) for doc in turn["shown"]], backend)[0]
        points = []
        for turn in decision_points(job["turns"]):
            t = turn["t"]
            heads = [reach_text.head_of(item["text"]) for item in job["turns"] if item["t"] <= t]
            shown = [part for before in sorted(parts) if before < t for part in parts[before]]
            earlier = [before for before in sorted(parts) if before < t]
            titles = [reach_text.title_of(part) for part in parts[earlier[0]]] if earlier else []
            rel = reach_text.relation(job["question"], titles)
            cands = reach_text.candidates(heads, shown, job["question"], job["golden"])
            cands, found = reach_text.queries(cands, rel, aliases["matchable"])
            points.append({"t": t, "action": turn["action"], "cands": cands, "queries": found})
            all_queries += [query["q"] for query in found]
        prepared.append((job, aliases, points))
    pools = backend.retrieve(sorted(set(all_queries))) if all_queries else {}
    reach = {}
    for query, (pool, _tie) in pools.items():
        contents = [backend.contents_of(doc) for doc, _ in pool[:K_SHOW]]
        reach[query] = visible_contents(contents, backend)[0]
    rows = []
    for job, aliases, points in prepared:
        def hit(query, key="matchable"):
            return any(doc_hit(doc_token_string(part), aliases[key]) for part in reach[query])

        star, star_point, strict = None, None, False
        for point in points:
            for query in point["queries"]:
                strict = strict or hit(query["q"], "strict")
                if star is None and hit(query["q"]):
                    star, star_point = query, point
        row = {"id": job["id"], "item": job["item"], "rollout": job["rollout"], "r1": star is not None,
               "r1_strict": bool(strict), "no_cands": all(not point["cands"] for point in points),
               "points": [{"t": point["t"], "action": point["action"], "cands": len(point["cands"]),
                           "queries": len(point["queries"])} for point in points]}
        if star is not None:
            cands = []
            for cand in star_point["cands"]:
                entry = {"e": cand["e"], "source": cand["source"], "q1": cand["q1"], "q2": cand["q2"]}
                for template in (1, 2):
                    query = cand[f"q{template}"]
                    entry[f"r{template}"] = None if query is None else hit(query)
                    entry[f"len{template}"] = None if query is None else \
                        len(backend.encode(reach_text.relabel(cand["e"], query)))
                cands.append(entry)
            chosen = star_point["cands"][star["cand"]]
            row.update(t_star=star_point["t"], t_star_action=star_point["action"], cands=cands,
                       star={"e": chosen["e"], "q": star["q"], "template": star["template"],
                             "source": chosen["source"], "index": star["cand"],
                             "tokens": cands[star["cand"]][f"len{star['template']}"]},
                       n_queries_star=len(star_point["queries"]),
                       leak_bits=reach_text.leak_bits(len(star_point["queries"])))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- continuations (2.7, 2.8, 2.11)

def relabel_reqs(jobs, backend):
    """Relabelled states: the turns before t*, RELABEL(e, q), then q's observation (searched in one batch)."""
    built = []
    for job in jobs:
        ids, starts, _blocks, same = checked_rebuild(job, backend)
        state = ids[:starts[job["t"]]] + list(backend.encode(reach_text.relabel(job["e"], job["q"])))
        built.append((job, state, same))
    pools = backend.retrieve(sorted({job["q"] for job, _, _ in built})) if built else {}
    out = []
    for job, state, same in built:
        contents = [backend.contents_of(doc) for doc, _ in pools[job["q"]][0][:K_SHOW]]
        state = state + list(backend.encode(information_block(contents)))[:MAX_OBS_TOKENS]
        out.append((job, state, same))
    return out


def hinted_state(job, backend, ids, starts, blocks):
    """(the state s_T with the hint inside its last observation block, the hint line, the hit parts, V4)."""
    T = job["T"]
    before = [block for block in blocks if block["start"] < starts[T]]
    last = before[-1]
    hit_parts, gold = [], None
    aliases = classify_answers(job["golden"])
    for block in before:
        for rank, part in enumerate(visible_contents(block["contents"], backend)[0]):
            if doc_hit(doc_token_string(part), aliases["matchable"]):
                hit_parts.append(part)
                gold = gold or part
    if job["hint"] == "r0":
        title = reach_text.title_of(gold) if gold else ""
        alias = reach_text.hint_alias(job["golden"], gold) if gold else None
        line = reach_text.hint_r0(alias or "", title)
        filled = bool(alias) and bool(title)
    else:
        alias, title = job["golden"][0] if job["golden"] else None, None
        line = reach_text.hint_me(job["golden"])
        filled = bool(alias)
    block_ids = reach_text.hinted_block(last["contents"], last["cut"], ids[last["start"]:last["end"]], line,
                                        backend.encode)
    state = ids[:last["start"]] + block_ids + ids[last["end"]:starts[T]]
    return state, {"g": alias, "title": title}, hit_parts, filled and line in backend.decode(block_ids)


def task_cont(jobs, backend, plan):
    rows = {}
    relabel = [job for job in jobs if job["kind"] == "relabel"]
    reqs = []
    for job, state, same in relabel_reqs(relabel, backend):
        for k in range(job["k"]):
            req = Req(job["item"], state, False, job["golden"], job["set"], first=job["t"] + 1)
            req.job, req.k = job, k
            reqs.append(req)
        rows[job["id"]] = {"id": job["id"], "kind": "relabel", "branch": job["branch"], "v3": same, "em": [],
                           "answers": []}

    def cont_seed(req, t):
        job = req.job
        return reach_core.reach_seed("cont", job["set"], job["item"], job["rollout"], job["branch"], req.k, t)

    run_turns(reqs, backend, cont_seed)
    for req in reqs:
        answer, em = outcome(req)
        rows[req.job["id"]]["em"].append(em)
        rows[req.job["id"]]["answers"].append(answer)
    hints = [job for job in jobs if job["kind"] == "hint"]
    hint_reqs = []
    for job in hints:
        ids, starts, blocks, same = checked_rebuild(job, backend)
        state, shown, hit_parts, intact = hinted_state(job, backend, ids, starts, blocks)
        rows[job["id"]] = {"id": job["id"], "kind": "hint", "hint": job["hint"], "v3": same, "v4": intact,
                           "outs": [], **shown}
        for k in range(job["k"]):
            req = Req(job["item"], state, False, job["golden"], job["set"])
            req.job, req.k, req.hit_parts = job, k, hit_parts
            hint_reqs.append(req)
    if hint_reqs:  # one turn each (turn T of its trajectory), all in one batch
        seeds = [reach_core.reach_seed("hint", req.job["set"], req.job["item"], req.job["rollout"], req.k)
                 for req in hint_reqs]
        outputs = backend.generate(hint_reqs, None, seeds, [max_tokens_for(req) for req in hint_reqs])
        if len(outputs) != len(hint_reqs):
            raise ValueError(f"{len(outputs)} outputs for {len(hint_reqs)} hinted requests")
        for req, output in zip(hint_reqs, outputs):
            text = output[0]
            kind, _content = parse_action(text)
            answer = extract_answer([text]) if kind == "answer" else None
            key = normalize_answer(answer) if answer else ""
            em = int(bool(key) and key in set(reach_core.gold_keys(req.golden)))
            cites = reach_text.cites(text, req.hit_parts)
            passed = kind == "answer" and bool(em) and (cites if req.job["hint"] == "r0" else True)
            mention = reach_text.mentions_hint(text)
            rows[req.job["id"]]["outs"].append({"k": req.k, "text": text, "action": kind, "answer": answer,
                                                "em": em, "cites": cites, "passed": passed,
                                                "mentions_hint": mention, "usable": passed and not mention,
                                                "text_tokens": len(backend.encode(text))})
    return [rows[job["id"]] for job in jobs]


# ----------------------------------------------------------------------------- evaluation (2.12)

def task_eval(jobs, backend, plan):
    """e2e jobs: greedy trajectories from the prompt; state jobs: greedy continuations from turn T of a recorded
    trajectory, without any hint."""
    rows, e2e, states = {}, [], []
    for job in jobs:
        if job["kind"] == "e2e":
            req = Req(job["item"], prompt_ids(job["question"], backend), True, job["golden"], job["dataset"])
            req.job = job
            e2e.append(req)
        else:
            ids, starts, _blocks, same = checked_rebuild(job, backend)
            req = Req(job["item"], ids[:starts[job["T"]]], True, job["golden"], job["set"], first=job["T"])
            req.job, req.same = job, same
            states.append(req)
    run_turns(e2e + states, backend, None)
    for req in e2e:
        record = record_of(req, -1)
        rows[req.job["id"]] = {"id": req.job["id"], "kind": "e2e", "item": req.item, "em": record["em"],
                               "answered": record["answer"] is not None, "hit": record["hit"],
                               "n_search": record["n_search"], "ans_in_docs": record["ans_in_docs"],
                               "answer": record["answer"]}
    for req in states:
        answer, em = outcome(req)
        rows[req.job["id"]] = {"id": req.job["id"], "kind": "state", "cls": req.job["cls"], "v3": req.same,
                               "first_action": req.turns[0]["action"] if req.turns else None, "answer": answer,
                               "em": em, "answered": answer is not None, "n_search": req.n_search}
    return [rows[job["id"]] for job in jobs]


def task_smokegen(jobs, backend, plan):
    reqs = [Req(job["id"], prompt_ids(job["question"], backend), True) for job in jobs]
    outputs = backend.generate(reqs, 1, [None] * len(reqs), [max_tokens_for(req) for req in reqs])
    return [{"id": job["id"], "text": output[0], "tokens": output[1]} for job, output in zip(jobs, outputs)]


TASKS = {"rsample": task_rsample, "replaycheck": task_replay_check, "verify": task_verify, "cont": task_cont,
         "eval": task_eval, "smokegen": task_smokegen}
MODES = {"rsample": "full", "replaycheck": "search", "verify": "search", "cont": "full", "eval": "full",
         "smokegen": "full"}


# ----------------------------------------------------------------------------- the worker

def process_unit(task, jobs, backend, plan):
    rows = TASKS[task](jobs, backend, plan)
    if hasattr(backend, "searcher") and hasattr(backend.searcher, "cache"):
        backend.searcher.cache.clear()
    return rows


def worker(args):
    from work3.sel_gpu import SelBackend

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    jobs = {job["id"]: job for job in json_lines(Path(plan["jobs"]).read_text(encoding="utf-8"))}
    status, done = Path(plan["status"]), 0

    def write_status(unit):
        write_json(status, {"rank": plan["rank"], "units_done": done, "unit": unit, "updated_at": int(time.time())})

    write_status(None)
    backend = None
    try:
        for unit in plan["units"]:
            if read_chunk(unit["path"]) is not None or not claim(plan["claims"], unit["name"]):
                continue
            if backend is None:
                backend = SelBackend(plan, mode=MODES[plan["task"]])
            write_status(unit["name"])
            rows = process_unit(plan["task"], [jobs[job_id] for job_id in unit["ids"]], backend, plan)
            write_chunk(Path(unit["path"]), rows)
            done += 1
            write_status(None)
    finally:
        if backend is not None:
            backend.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.reach_gpu")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("worker")
    run.add_argument("--plan", required=True)
    run.add_argument("--rank", type=int, required=True)
    args = parser.parse_args(argv)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
