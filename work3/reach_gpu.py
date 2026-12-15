"""reach_diag_v1: the GPU worker (protocol sections 2.4-2.8, 2.11, 2.12).

One process per GPU claims units of jobs and writes one chunk per unit (mv_core.write_chunk), as in sel_gpu. Tasks:
  rsample      trajectories of the agent contract with the extended record of 2.4 (sampled or greedy)
  replaycheck  V1: the same queries searched twice
  verify       2.6: the candidates and queries of every decision point of a sample, searched in one batch
  cont         2.7 and 2.8: continuations from a relabelled state, one hinted turn
  eval         2.12: greedy end-to-end trajectories and greedy continuations from recorded states
  smokegen     2.11: one greedy turn of a merged model (the smoke test)
The functions take a backend object (encode, decode, encode_prompt, generate, retrieve, contents_of), so the tests and
the self-test drive them with a fake one; the real backend is sel_gpu.SelBackend with the searcher of the operational
changes O1-O4 (protocol section 5): the generation engine at the plan's memory share, the searcher next to it with
small blocks that release their memory after every search, and without the engine (verify, replaycheck) with large
blocks. The same exact float32 inner products either way. V4 compares the hint line with the decoded block in Unicode
NFC (hint_intact, protocol section 6, F1).
"""

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

from work3 import reach_core, reach_text
from work3.mv_core import claim, json_lines, read_chunk, write_chunk, write_json
from work3.rspo_episode import max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, K_SHOW, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             classify_answers, doc_hit, doc_token_string, extract_answer, information_block,
                             normalize_answer, parse_action)
from work3.sel_gpu import visible_contents
from work3.sel_prompts import agent_prompt

LAST_TURN = MAX_SEARCH_TURNS + 1
ENCODE_CHUNK = 4096  # O10: observation blocks per batched tokenizer call in verify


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
    reach, found = {}, list(pools.items())
    for first in range(0, len(found), ENCODE_CHUNK):  # O10: the observation blocks tokenized in batches
        shown = [(query, [backend.contents_of(doc) for doc, _ in pool[:K_SHOW]]) for query, (pool, _tie)
                 in found[first:first + ENCODE_CHUNK]]
        memo = Memo(backend, [information_block(contents) for _, contents in shown])
        for query, contents in shown:
            reach[query] = visible_contents(contents, memo)[0]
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


def hint_intact(line, decoded):
    """V4 (2.9): the hint line lies in the decoded block, both sides in Unicode NFC (protocol section 6, F1). The
    tokenizer composes characters (NFC) when it encodes, so a corpus title stored decomposed (NFD, e.g. "o" followed
    by U+0301) comes back composed from decode; the plain substring test failed on every such title although the ids
    were complete. Only the comparison changes: the ids, and so the model input, are those of encode(line) as before."""
    return bool(line) and unicodedata.normalize("NFC", line) in unicodedata.normalize("NFC", decoded)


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
    return state, {"g": alias, "title": title}, hit_parts, filled and hint_intact(line, backend.decode(block_ids))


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


def task_replaycheck(jobs, backend, plan):
    """V1: the same queries searched twice, every top 3 (ids and order) must agree; with the real backend the second
    search is the original implementation with the same blocks (O4). pool_same (report only): the whole pools agree."""
    queries = sorted({job["query"] for job in jobs})
    first = backend.retrieve(queries) if queries else {}
    if hasattr(backend, "searcher") and hasattr(backend.searcher, "cache"):
        backend.searcher.cache.clear()
    again = getattr(backend, "reference_retrieve", None) or backend.retrieve
    second = again(queries) if queries else {}

    def top(found, query):
        return [doc for doc, _ in found[query][0][:K_SHOW]]

    return [{"id": job["id"], "query": job["query"], "first": top(first, job["query"]),
             "second": top(second, job["query"]), "same": top(first, job["query"]) == top(second, job["query"]),
             "pool_same": first[job["query"]] == second[job["query"]]} for job in jobs]


TASKS = {"rsample": task_rsample, "replaycheck": task_replaycheck, "verify": task_verify, "cont": task_cont,
         "eval": task_eval, "smokegen": task_smokegen}
MODES = {"rsample": "full", "replaycheck": "search", "verify": "search", "cont": "full", "eval": "full",
         "smokegen": "full"}


# ----------------------------------------------------------------------------- the real searcher and backend (O1-O4)

ENCODE_BUDGET = {"coresident": 16384, "solo": 262144}  # padded E5 tokens per encoder batch (solo = the shared default)
FLOOR = {"query_block": 256, "doc_block": 32768, "encode_budget": 4096}


def shrink(setting):
    """The next smaller retrieval setting after an out-of-memory error: the query block, then the doc block, then the
    encoder batch, each halved down to FLOOR; None at the floor. Resource only (the same exact search)."""
    for key in ("query_block", "doc_block", "encode_budget"):
        if setting[key] > FLOOR[key]:
            return {**setting, key: max(FLOOR[key], setting[key] // 2)}
    return None


def searcher_class():
    from work3.rspo_noise import make_pool
    from work3.rspo_workers import Searcher

    class ReachSearcher(Searcher):
        """rspo_workers.Searcher: the same exact float32 inner products over the stored shards, the same pools; plus
        O1 the encoder batch of the plan and, after every search, the cached GPU memory handed back (the engine on the
        same card must always be able to grow back to its profiled peak: the 0.72 failure); O3 every block staged
        through one reusable pinned host buffer (the same bytes as np.array, then a synchronous copy to the GPU);
        after an out-of-memory error the call is redone with a smaller setting (shrink), recorded in `fallbacks`; O9
        the seconds spent encoding the queries, copying index rows into the host buffer and moving them to the GPU
        (`io`, report only)."""

        def __init__(self, search, e5, shards, expected):
            super().__init__(e5, shards, expected, cand=search["cand"], doc_block=search["doc_block"],
                             query_block=search["query_block"])
            self.encode_budget, self.staging, self.pinned, self.fallbacks = search["encode_budget"], None, True, []
            self.io = {"encode_s": 0.0, "stage_s": 0.0, "upload_s": 0.0}

        def setting(self):
            return {"query_block": self.query_block, "doc_block": self.doc_block, "encode_budget": self.encode_budget}

        def _search(self, queries):
            torch = self.torch
            try:
                while True:
                    failed = None
                    try:
                        self._exact(queries)
                    except torch.cuda.OutOfMemoryError as error:
                        failed = str(error)[:300]
                    if failed is None:
                        return
                    torch.cuda.empty_cache()
                    smaller = shrink(self.setting())
                    if smaller is None:
                        raise RuntimeError(f"retrieval out of memory at the smallest setting: {failed}")
                    self.fallbacks.append({"from": self.setting(), "to": smaller, "queries": len(queries),
                                           "error": failed})
                    self.query_block, self.doc_block = smaller["query_block"], smaller["doc_block"]
                    self.encode_budget, self.staging = smaller["encode_budget"], None
            finally:
                torch.cuda.empty_cache()

        def reference(self, queries):
            """V1's second search (O4): rspo_workers.Searcher._search itself with this searcher's blocks; the cache
            is left as it was."""
            saved, self.cache = self.cache, {}
            try:
                Searcher._search(self, list(dict.fromkeys(queries)))
                return {query: self.cache[query] for query in queries}
            finally:
                self.cache = saved
                self.torch.cuda.empty_cache()

        def _block(self, stored, start):
            """Rows [start, start + doc_block) of a memory-mapped shard on the GPU, in their stored precision."""
            import warnings

            import numpy as np

            torch = self.torch
            started = time.monotonic()
            rows = np.asarray(stored[start:start + self.doc_block])
            if not self.pinned:
                return self._upload(torch.from_numpy(np.array(rows)), started)
            dtype = torch.from_numpy(np.zeros(1, dtype=rows.dtype)).dtype
            if self.staging is None or self.staging.dtype != dtype or tuple(self.staging.shape[1:]) != rows.shape[1:]:
                try:
                    self.staging = torch.empty((self.doc_block,) + rows.shape[1:], dtype=dtype, pin_memory=True)
                except RuntimeError:  # no pinned memory: the original path
                    self.pinned, self.staging = False, None
                    return self._upload(torch.from_numpy(np.array(rows)), started)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # a read-only memory map, only read from
                source = torch.from_numpy(rows)
            part = self.staging[:len(rows)]
            part.copy_(source)
            return self._upload(part, started)

        def _upload(self, host, started):
            """The host rows on the GPU; O9: the host copy until now and the (synchronous) upload are timed apart."""
            staged = time.monotonic()
            self.io["stage_s"] += staged - started
            on_gpu = host.to("cuda")
            self.io["upload_s"] += time.monotonic() - staged
            return on_gpu

        def _exact(self, queries):
            import numpy as np

            from work3.answer_prior_encode import Encoder, shard_docs

            torch = self.torch
            if self.encoder is None:
                self.encoder = Encoder("e5", self.e5_path, dtype="float16", max_tokens=256)
            started = time.monotonic()
            vectors = self.encoder.encode(queries, query=True, budget=self.encode_budget)  # fp32, unit norm
            self.io["encode_s"] += time.monotonic() - started
            total = len(queries)
            with torch.inference_mode():
                best_scores = torch.full((total, self.cand), -float("inf"), device="cuda")
                best_ids = torch.full((total, self.cand), -1, dtype=torch.long, device="cuda")
                for shard, manifest in zip(self.shards, self.manifests):
                    docs = shard_docs(manifest["docs"])
                    stored = np.load(shard["vectors"], mmap_mode="r")
                    if stored.shape != (len(docs), manifest["dim"]):
                        raise ValueError(f"shard {shard['vectors']} has shape {stored.shape}, expected "
                                         f"{(len(docs), manifest['dim'])}")
                    doc_ids = torch.from_numpy(docs).to("cuda")
                    for start in range(0, len(docs), self.doc_block):
                        block = self._block(stored, start).float()
                        positions = doc_ids[start:start + len(block)]
                        for first in range(0, total, self.query_block):
                            part = slice(first, first + self.query_block)
                            scores = vectors[part] @ block.T
                            top_scores, top_index = scores.topk(min(self.cand, scores.shape[1]), dim=1)
                            merged_scores = torch.cat([best_scores[part], top_scores], dim=1)
                            merged_ids = torch.cat([best_ids[part], positions[top_index]], dim=1)
                            keep_scores, keep = merged_scores.topk(self.cand, dim=1)
                            best_scores[part] = keep_scores
                            best_ids[part] = merged_ids.gather(1, keep)
                            del scores, top_scores, top_index, merged_scores, merged_ids, keep_scores, keep
                        del block, positions
                    del doc_ids
            ids, scores = best_ids.cpu().tolist(), best_scores.cpu().tolist()  # float32 -> Python float is exact
            del vectors, best_scores, best_ids
            for query, row_ids, row_scores in zip(queries, ids, scores):
                self.cache[query] = make_pool(list(zip(row_ids, row_scores)), self.pool_size)

    return ReachSearcher


def backend_class():
    from work3.sel_gpu import SelBackend

    class ReachBackend(SelBackend):
        """sel_gpu.SelBackend (the vLLM engine is created first, at the plan's memory share) with ReachSearcher."""

        def __init__(self, plan, mode="full"):
            super().__init__(plan, mode=mode)
            if self.searcher is not None:
                searcher = searcher_class()(plan["search"], plan["e5"], plan["shards"], plan["expected_manifest"])
                self.searcher = searcher
                if self.inner is not None:
                    self.inner.searcher = searcher

        def reference_retrieve(self, queries):
            return self.searcher.reference(queries)

        def encode_many(self, texts):
            """encode of every text in one call of the fast tokenizer (O10; each text is encoded on its own)."""
            return self.tokenizer(list(texts), add_special_tokens=False)["input_ids"] if texts else []

    return ReachBackend


class Memo:
    """A backend whose encode answers the given texts from one batched tokenizer call (O10: the same ids as one call
    per text; the fake backend has no encode_many and encodes one text at a time); every other attribute passes
    through."""

    def __init__(self, backend, texts):
        self._backend = backend
        texts = list(dict.fromkeys(texts))
        many = getattr(backend, "encode_many", None)
        ids = many(texts) if many is not None else [backend.encode(text) for text in texts]
        self._ids = dict(zip(texts, ids))

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def encode(self, text):
        found = self._ids.get(text)
        return list(found) if found is not None else self._backend.encode(text)


class Timed:
    """A backend whose generate and retrieve calls are counted into `timing` (O7: throughput.json); every other
    attribute passes through."""

    def __init__(self, backend, timing):
        self._backend, self._timing = backend, timing

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _add(self, **values):
        for key, value in values.items():
            self._timing[key] = self._timing.get(key, 0) + value

    def generate(self, active, t, seeds, limits, *rest, **named):
        start = time.monotonic()
        outputs = self._backend.generate(active, t, seeds, limits, *rest, **named)
        seconds, lengths = time.monotonic() - start, [output[1] for output in outputs]
        self._add(gen_s=seconds, gen_calls=1, sequences=len(active), gen_tokens=sum(lengths))
        # O9: [sequences, seconds, generated tokens, longest output] per call (a long tail shows as a low fill)
        self._timing.setdefault("gen_log", []).append([len(active), round(seconds, 2), sum(lengths),
                                                       max(lengths, default=0)])
        return outputs

    def retrieve(self, queries):
        start = time.monotonic()
        found = self._backend.retrieve(queries)
        self._add(search_s=time.monotonic() - start, search_calls=1, queries=len(queries))
        return found


# ----------------------------------------------------------------------------- the worker

def process_unit(task, jobs, backend, plan, timing=None):
    if timing is not None:
        backend = Timed(backend, timing)
    rows = TASKS[task](jobs, backend, plan)
    if hasattr(backend, "searcher") and hasattr(backend.searcher, "cache"):
        backend.searcher.cache.clear()
    return rows


def worker(args):
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    jobs = {job["id"]: job for job in json_lines(Path(plan["jobs"]).read_text(encoding="utf-8"))}
    status, done, entered = Path(plan["status"]), 0, time.time()
    timings = status.with_suffix(".timing.jsonl")  # O7: one line per unit

    def write_status(unit):
        write_json(status, {"rank": plan["rank"], "units_done": done, "unit": unit, "updated_at": int(time.time())})

    write_status(None)
    backend = None
    try:
        for unit in plan["units"]:
            if read_chunk(unit["path"]) is not None or not claim(plan["claims"], unit["name"]):
                continue
            timing = {"unit": unit["name"], "task": plan["task"], "jobs": len(unit["ids"])}
            if backend is None:
                backend = backend_class()(plan, mode=MODES[plan["task"]])
                # O9: from the spawn (or, without it, this function) until the backend is ready, once per worker
                timing["startup_s"] = round(time.time() - plan.get("spawned_at", entered), 1)
            write_status(unit["name"])
            started = time.monotonic()
            seen = len(getattr(backend.searcher, "fallbacks", []) or [])
            io = dict(getattr(backend.searcher, "io", {}) or {})
            rows = process_unit(plan["task"], [jobs[job_id] for job_id in unit["ids"]], backend, plan, timing)
            write_chunk(Path(unit["path"]), rows)
            timing["wall_s"] = time.monotonic() - started
            if backend.searcher is not None:
                timing["search"] = backend.searcher.setting()
                timing["oom_fallbacks"] = backend.searcher.fallbacks[seen:]
                for key, value in (getattr(backend.searcher, "io", {}) or {}).items():
                    timing[f"search_{key}"] = round(value - io.get(key, 0.0), 3)
            with open(timings, "a", encoding="ascii") as stream:
                stream.write(json.dumps(timing, ensure_ascii=True) + "\n")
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
