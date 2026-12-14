"""sel_diag_v1: the GPU worker (sections 2.4-2.6, 2.12, 2.13).

One process per GPU claims units of jobs and writes one chunk per unit (mv_core.write_chunk). Tasks:
  sample      trajectories of the agent contract (v1: 5 turns, no closing turn), seeds sel_seed("sample", ...)
  closed      closed-book greedy answers (the assistant prefix is "<answer>")
  replay      the top 3 shown by every executed search of recorded trajectories, plus RGV weights and J4 hits
  adjudicate  one free greedy turn, then the forced answer turn when needed (ADJ, NOCAND, USC, CHS episodes)
  score       EGS: teacher-forced log-probabilities of candidate answers under trajectory prefixes
  build       CHS episode prompts for the trainer (tokenizer and corpus only)
The episode functions take a backend object, so the tests and the self-test drive them with a fake one.
"""

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

from work3 import sel_core, sel_prompts
from work3.jia_g0 import JTraj
from work3.mv_core import claim, json_lines, read_chunk, write_chunk, write_json
from work3.rspo_episode import max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, K_SHOW, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             classify_answers, doc_hit, doc_token_string, extract_answer, information_block,
                             parse_action)

LAST_TURN = MAX_SEARCH_TURNS + 1


# ----------------------------------------------------------------------------- the agent contract (2.4)

def _observe(traj, text, encode, turn=None):
    ids = list(encode(text))
    if turn is not None:
        turn["obs_tokens"] = len(ids)
    traj.context += ids[:MAX_OBS_TOKENS]


def build_agent_trajs(collection, entries, samples, greedy, encode_prompt, logprobs=False):
    trajs = []
    for entry in entries:
        ids = list(encode_prompt(sel_prompts.agent_prompt(entry["question"])))
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"{entry['item']}: prompt of {len(ids)} tokens")
        keys = sel_core.gold_keys(entry["golden"])
        for rollout in range(samples):
            trajs.append(JTraj(collection, "real", entry["item"], entry["dataset"], rollout, list(ids), tag=collection,
                               gold_keys=keys, want_logprobs=logprobs))
        if greedy:
            trajs.append(JTraj(collection, "real", entry["item"], entry["dataset"], -1, list(ids), tag=collection,
                               greedy=True, gold_keys=keys, want_logprobs=logprobs))
    return trajs


def run_agent(trajs, backend):
    """The v1 contract: at most 4 executed searches, the 5th turn's search not executed, no closing turn."""
    for traj in trajs:
        traj.lp_sum, traj.lp_count = 0.0, 0
    for t in range(1, LAST_TURN + 1):
        active = [traj for traj in trajs if not traj.done]
        if not active:
            break
        seeds = [None if traj.greedy else sel_core.sel_seed("sample", traj.tag, traj.item, traj.rollout, t)
                 for traj in active]
        outputs = backend.generate(active, t, seeds, [max_tokens_for(traj) for traj in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for traj, seed, output in zip(active, seeds, outputs):
            text, gen_tokens, finish, stop_str = output[:4]
            if traj.want_logprobs and len(output) > 4 and output[4]:
                traj.lp_sum += sum(value for _token, value in output[4])
                traj.lp_count += len(output[4])
            kind, content = parse_action(text)
            traj.turns.append({"t": t, "seed": seed, "gen_tokens": gen_tokens, "finish": finish, "action": kind,
                               "query": None, "text": text})
            traj.context += list(backend.encode(text))
            if kind == "answer" or t >= LAST_TURN:
                traj.done = True
                continue
            if kind == "search":
                pending.append((traj, content))
            else:
                _observe(traj, INVALID_MESSAGE, backend.encode)
                traj.n_invalid += 1
        if pending:
            found = backend.retrieve([query for _, query in pending])
            for traj, query in pending:
                pool, _tie = found[query]
                shown = [doc for doc, _ in pool[:K_SHOW]]
                traj.turns[-1]["query"] = query
                _observe(traj, information_block([backend.contents_of(doc) for doc in shown]), backend.encode)
                traj.n_search += 1


def agent_record(traj):
    answer = extract_answer([turn["text"] for turn in traj.turns])
    key = sel_core.normalize_answer(answer) if answer else None
    key = key or None
    return {"item": traj.item, "dataset": traj.dataset, "rollout": traj.rollout, "greedy": traj.greedy,
            "answer": answer, "key": key, "em": int(key is not None and key in traj.gold_keys),
            "finished": bool(traj.turns) and traj.turns[-1]["finish"] != "length", "n_search": traj.n_search,
            "n_invalid": traj.n_invalid, "gen_tokens": sum(turn["gen_tokens"] for turn in traj.turns),
            "mean_logprob": (traj.lp_sum / traj.lp_count) if getattr(traj, "lp_count", 0) else None,
            "turns": [{"action": turn["action"], "finish": turn["finish"], "query": turn["query"]}
                      for turn in traj.turns]}


def task_sample(jobs, backend, plan):
    trajs = build_agent_trajs(plan["collection"], jobs, plan["samples"], plan["greedy"], backend.encode_prompt,
                              plan.get("logprobs", False))
    run_agent(trajs, backend)
    return [agent_record(traj) for traj in trajs]


# ----------------------------------------------------------------------------- closed-book greedy (2.9)

class _Req:
    """A minimal generation request for backend.generate (greedy, no log-probabilities)."""

    def __init__(self, item, context):
        self.item, self.context, self.greedy, self.want_logprobs = item, list(context), True, False


def forced_answer(reqs, backend):
    """Append "\\n<answer>" and generate at most 64 greedy tokens with the stop string </answer> only (v1.2: never the
    contract's </search>); the text before </answer>, stripped. A search instead of an answer is no answer (v1.2)."""
    for req in reqs:
        req.context += list(backend.encode(sel_prompts.FORCED_PREFIX))
    outputs = backend.generate(reqs, 0, [None] * len(reqs),
                               [min(sel_prompts.FORCED_TOKENS, max_tokens_for(req)) for req in reqs],
                               stops=[sel_prompts.FORCED_STOP])
    answers = []
    for req, output in zip(reqs, outputs):
        req.forced_tokens = output[1]
        answer, req.forced_invalid = sel_prompts.forced_answer_text(output[0])
        answers.append(answer)
    return answers


def task_closed(jobs, backend, plan):
    reqs = []
    for job in jobs:
        context = list(backend.encode_prompt(sel_prompts.agent_prompt(job["question"])))
        context += list(backend.encode(sel_prompts.CLOSED_PREFIX))
        reqs.append(_Req(job["item"], context))
    outputs = backend.generate(reqs, 0, [None] * len(reqs), [min(sel_prompts.FORCED_TOKENS, max_tokens_for(req))
                                                               for req in reqs])
    rows = []
    for job, output in zip(jobs, outputs):
        answer = output[0].split("</answer>")[0].strip()
        rows.append({"item": job["item"], "answer": answer,
                     "em": sel_core.em_of(answer, set(sel_core.gold_keys(job["golden"])))})
    return rows


# ----------------------------------------------------------------------------- replay (2.5)

def top3(backend, queries):
    found = backend.retrieve(sorted(set(queries))) if queries else {}
    return {query: [doc for doc, _ in found[query][0][:K_SHOW]] for query in found}


def common_prefix(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def visible_contents(contents_list, backend):
    """v1.2: what the agent saw of one observation. The block information_block(contents) was cut to its first
    MAX_OBS_TOKENS tokens (_observe); returns (the visible part of every document as "title\\ntext", in rank order,
    without the documents of which nothing was visible; whether the block was cut)."""
    block = information_block(contents_list)
    ids = list(backend.encode(block))
    if len(ids) <= MAX_OBS_TOKENS:
        return list(contents_list), False
    if hasattr(backend, "visible_chars"):
        seen = backend.visible_chars(block, MAX_OBS_TOKENS)
    else:
        seen = common_prefix(block, backend.decode(ids[:MAX_OBS_TOKENS]))
    out, cursor = [], len("\n\n<information>")
    for j, contents in enumerate(contents_list, 1):
        lines = contents.split("\n")
        title, text = lines[0], "\n".join(lines[1:])
        title_start = cursor + len(f"Doc {j}(Title: ")
        text_start = title_start + len(title) + len(") ")
        if block[title_start:title_start + len(title)] != title:
            raise ValueError("the information block does not have the expected layout")
        if title_start < seen:
            part = title[:seen - title_start]
            if text_start < seen:
                part += "\n" + text[:seen - text_start]
            out.append(part)
        cursor = text_start + len(text) + 1
    return out, True


def task_replay(jobs, backend, plan):
    """jobs: {"id", "item", "rollout", "answer", "queries", "golden" (only when J4 hits are wanted)}. v1.2: the RGV
    weight and the J4 hit read only what the agent saw (each observation cut to MAX_OBS_TOKENS tokens); the readings on
    the whole documents are kept as rgv_full and hit_full, with the number of cut observations."""
    shown = top3(backend, [query for job in jobs for query in job["queries"]])
    rows = []
    for job in jobs:
        per_turn = [shown[query] for query in job["queries"]]
        full, visible, cut = [], [], 0
        for turn in per_turn:
            contents = [backend.contents_of(doc) for doc in turn]
            seen, was_cut = visible_contents(contents, backend)
            full += contents
            visible += seen
            cut += int(was_cut)
        weight = sel_core.rgv_weight(job.get("answer"), visible)
        whole = sel_core.rgv_weight(job.get("answer"), full)
        row = {"id": job["id"], "item": job["item"], "rollout": job["rollout"], "shown": per_turn,
               "rgv": [weight.numerator, weight.denominator], "rgv_full": [whole.numerator, whole.denominator],
               "turns_cut": cut}
        if job.get("golden") is not None:
            aliases = classify_answers(job["golden"])
            row["eligible"] = aliases["eligible"]
            row["hit"] = aliases["eligible"] and any(doc_hit(doc_token_string(doc), aliases["matchable"])
                                                     for doc in visible)
            row["hit_full"] = aliases["eligible"] and any(doc_hit(doc_token_string(doc), aliases["matchable"])
                                                          for doc in full)
        rows.append(row)
    return rows


def task_replay_check(jobs, backend, plan):
    """The same queries searched twice: every top 3 (ids and order) must agree."""
    queries = [job["query"] for job in jobs]
    first = top3(backend, queries)
    if hasattr(backend, "searcher"):
        backend.searcher.cache.clear()
    second = top3(backend, queries)
    return [{"id": job["id"], "query": job["query"], "first": first[job["query"]], "second": second[job["query"]],
             "same": first[job["query"]] == second[job["query"]]} for job in jobs]


# ----------------------------------------------------------------------------- adjudication (2.6, 2.12)

def token_tools(backend):
    def count(text):
        return len(backend.encode(text))

    def clip(text, limit):
        ids = backend.encode(text)
        return backend.decode(ids[:limit]) if len(ids) > limit else text

    return count, clip


def prompt_of(job, backend):
    """(prompt text, kept candidate keys) of one adjudication job."""
    count, clip = token_tools(backend)
    contents = backend.contents_of
    mode = job["mode"]
    if mode == "usc":
        return sel_prompts.usc_prompt(job["question"], job["answers"]), []
    if mode == "nocand" or not job.get("cands"):
        return sel_prompts.nocand_prompt(job["question"], [contents(doc) for doc in job.get("nocand_docs", [])]), []
    cands = job["cands"]
    hyp = {}
    if job.get("hyp"):
        if "hyp_docs" not in job:
            raise ValueError(f"{job['id']}: HYP evidence needs hyp_docs, retrieved in one batch beforehand (v1.1)")
        hyp = job["hyp_docs"]
    evidence = {}
    for cand in cands:
        docs, seen = [], set()
        for doc in hyp.get(cand["key"], []) + list(job.get("pool_docs", {}).get(cand["key"], [])):
            if doc not in seen:
                seen.add(doc)
                docs.append(doc)
        evidence[cand["key"]] = [contents(doc) for doc in docs[:6]]
    template = sel_prompts.CHS if mode == "chs" else sel_prompts.ADJ
    text, kept = sel_prompts.adjudication_prompt(job["question"], cands, evidence, count, clip, template)
    return text, [cand["key"] for cand in kept]


def run_adjudication(jobs, backend):
    """One free greedy turn per job (searches executed only for mode chs, at most 2, empty for nosearch), then the
    forced answer turn for every job still without a non-empty answer."""
    reqs = []
    for job in jobs:
        text, kept = prompt_of(job, backend)
        req = _Req(job["id"], backend.encode_prompt(text))
        req.job, req.kept, req.texts, req.searches, req.done, req.answer = job, kept, [], 0, False, None
        req.prompt_tokens, req.gen_tokens, req.forced = len(req.context), 0, False
        reqs.append(req)
    limit_turns = 1 + (sel_prompts.CHS_SEARCHES if any(job["mode"] == "chs" for job in jobs) else 0)
    for t in range(1, limit_turns + 1):
        active = [req for req in reqs if not req.done]
        if not active:
            break
        outputs = backend.generate(active, t, [None] * len(active), [min(sel_prompts.FREE_TOKENS, max_tokens_for(req))
                                                                      for req in active])
        pending = []
        for req, output in zip(active, outputs):
            text = output[0]
            req.gen_tokens += output[1]
            req.texts.append(text)
            req.context += list(backend.encode(text))
            kind, content = parse_action(text)
            if kind == "answer" and content:
                req.answer, req.done = content, True
            elif kind == "search" and req.job["mode"] == "chs" and req.searches < sel_prompts.CHS_SEARCHES:
                pending.append((req, content))
            else:
                req.done = True
        if pending:
            nosearch = [req for req, _ in pending if req.job.get("nosearch")]
            real = [(req, query) for req, query in pending if not req.job.get("nosearch")]
            found = top3(backend, [query for _, query in real])
            for req in nosearch:
                _observe(req, information_block([]), backend.encode)
                req.searches += 1
            for req, query in real:
                _observe(req, information_block([backend.contents_of(doc) for doc in found[query]]), backend.encode)
                req.searches += 1
    for req in reqs:
        req.done = True
    missing = [req for req in reqs if not req.answer]
    if missing:
        for req, answer in zip(missing, forced_answer(missing, backend)):
            req.answer, req.forced = answer, True
            req.gen_tokens += getattr(req, "forced_tokens", 0)
    rows = []
    for req in reqs:
        correct = set(sel_core.gold_keys(req.job["golden"]))
        rows.append({"id": req.job["id"], "item": req.job["item"], "arm": req.job["arm"], "answer": req.answer,
                     "answered": sel_core.answered(req.answer), "em": sel_core.em_of(req.answer, correct),
                     "forced": req.forced, "forced_invalid": bool(getattr(req, "forced_invalid", False)),
                     "kept": req.kept, "searches": req.searches,
                     "prompt_tokens": req.prompt_tokens, "gen_tokens": req.gen_tokens})
    return rows


def task_adjudicate(jobs, backend, plan):
    return run_adjudication(jobs, backend)


def task_build(jobs, backend, plan):
    """CHS episode prompts (no generation): the prompt text and its token count."""
    rows = []
    for job in jobs:
        text, kept = prompt_of(job, backend)
        rows.append({"id": job["id"], "item": job["item"], "prompt": text, "tokens": len(backend.encode(text)),
                     "kept": kept, "golden": job["golden"]})
    return rows


# ----------------------------------------------------------------------------- EGS scoring (2.6)

def task_score(jobs, backend, plan):
    """jobs: {"id", "item", "question", "cands": [{"key", "surface"}], "trajs": [{"rollout", "turns"}]}; per job the
    log-probability of every candidate under every trajectory with a search and under the closed-book prefix."""
    requests, where = [], []
    for job in jobs:
        prefixes = [("closed", sel_prompts.CLOSED_PREFIX)]
        for traj in job["trajs"]:
            searched = [turn["query"] for turn in traj["turns"] if turn.get("action") == "search" and turn.get("query")]
            if not searched:
                continue
            shown = traj.get("shown") or []
            if len(shown) != len(searched):
                raise ValueError(f"{job['id']} rollout {traj['rollout']}: {len(shown)} replayed observations for "
                                 f"{len(searched)} searches")
            observed = {}
            for query, docs in zip(searched, shown):
                observed.setdefault(query, [backend.contents_of(doc) for doc in docs])
            prefixes.append((traj["rollout"], sel_prompts.egs_prefix(traj["turns"], observed.__getitem__)))
        for cand in job["cands"]:
            for label, prefix in prefixes:
                requests.append((job["question"], prefix, sel_prompts.egs_continuation(cand["surface"])))
                where.append((job["id"], cand["key"], label))
    scores = backend.score(requests) if requests else []
    table = {}
    for (job_id, key, label), value in zip(where, scores):
        table.setdefault(job_id, {}).setdefault(key, {})[str(label)] = value
    rows = []
    for job in jobs:
        per = table.get(job["id"], {})
        deltas = {key: [value - found["closed"] for label, value in found.items() if label != "closed"]
                  for key, found in per.items()}
        rows.append({"id": job["id"], "item": job["item"], "logprobs": per, "deltas": deltas})
    return rows


def task_retrieve(jobs, backend, plan):
    """v1.1: the top 3 of many queries in one search pass (HYP evidence); jobs: {"id", "query"}."""
    found = top3(backend, [job["query"] for job in jobs])
    return [{"id": job["id"], "query": job["query"], "docs": found[job["query"]]} for job in jobs]


TASKS = {"sample": task_sample, "closed": task_closed, "replay": task_replay, "replay_check": task_replay_check,
         "adjudicate": task_adjudicate, "score": task_score, "build": task_build, "retrieve": task_retrieve}
MODES = {"sample": "full", "closed": "full", "adjudicate": "full", "replay": "search", "replay_check": "search",
         "retrieve": "search", "build": "text", "score": "score"}


def continuation_start(offsets, start):
    """Index of the first token whose start offset is not before the continuation's first character (2.6)."""
    for index, (left, _right) in enumerate(offsets):
        if left >= start:
            return index
    raise ValueError("no token starts inside the continuation")


# ----------------------------------------------------------------------------- the real backend

class SelBackend:
    """mv_t3.GpuBackend plus decode and teacher-forced scoring; `light` loads only the tokenizer and corpus."""

    def __init__(self, plan, mode="full"):
        from work3 import mv_t3

        self.mode = mode
        if mode != "full":
            from transformers import AutoTokenizer

            from work3.answer_prior_corpus import Corpus
            from work3.rspo_workers import Searcher

            self.plan, self.inner, self.searcher = plan, None, None
            self.tokenizer = AutoTokenizer.from_pretrained(plan["policy"], local_files_only=True, use_fast=True)
            if mode == "search":  # v1.1: no vLLM engine next to the E5 encoder
                search = plan["search"]
                self.searcher = Searcher(plan["e5"], plan["shards"], plan["expected_manifest"], cand=search["cand"],
                                         doc_block=search["doc_block"], query_block=search["query_block"])
            self.corpus = Corpus(plan["corpus"], plan["offsets"])
            self.model = None
            if mode == "score":  # v1.1: teacher forcing with transformers, only the continuation positions
                import torch
                from transformers import AutoModelForCausalLM

                self.torch = torch
                self.model = AutoModelForCausalLM.from_pretrained(plan["policy"], local_files_only=True,
                                                                  torch_dtype=torch.bfloat16).to("cuda").eval()
        else:
            mv_t3.GPU_SEED = plan["gpu_seed"]
            self.inner = mv_t3.GpuBackend(plan)
            self.plan, self.tokenizer = plan, self.inner.tokenizer
            self.searcher, self.corpus = self.inner.searcher, self.inner.corpus

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def visible_chars(self, text, limit):
        """v1.2: how many characters of `text` its first `limit` tokens cover (fast tokenizer offsets)."""
        offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return len(text) if len(offsets) <= limit else offsets[limit - 1][1]

    def encode_prompt(self, content):
        return self.encode(self.chat_text(content))

    def chat_text(self, content):
        return self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True, **self.plan.get("chat_kwargs", {}))

    def generate(self, active, t, seeds, limits, stops=None):
        """mv_t3.GpuBackend.generate; v1.2: with `stops` the same greedy request ends only at those stop strings (the
        forced turn of 2.6: </answer>), so the shared mv_t3 module stays unchanged."""
        if stops is None:
            return self.inner.generate(active, t, seeds, limits)
        inner = self.inner
        params = [inner.sampling(n=1, temperature=0.0 if req.greedy else 1.0, top_p=1.0, top_k=-1, min_p=0.0,
                                 repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                 max_tokens=limit, stop=list(stops), include_stop_str_in_output=True,
                                 stop_token_ids=inner.stops, skip_special_tokens=True, seed=seed, logprobs=None)
                  for req, limit, seed in zip(active, limits, seeds)]
        outputs = inner.engine.generate([{"prompt_token_ids": list(req.context)} for req in active],
                                        sampling_params=params, use_tqdm=False)
        return [(output.outputs[0].text, len(output.outputs[0].token_ids), output.outputs[0].finish_reason,
                 output.outputs[0].stop_reason if isinstance(output.outputs[0].stop_reason, str) else None)
                for output in outputs]

    def retrieve(self, queries):
        return self.searcher.pools(queries)

    def contents_of(self, doc):
        return self.corpus.get(doc)

    def score(self, requests):
        """Sum of the log-probabilities of the continuation tokens (those starting at or after the continuation's
        first character, by the fast tokenizer's offsets), one request at a time (no padding): the hidden states of
        the whole sequence, the output layer and a float32 log-softmax at the continuation positions only."""
        torch, model = self.torch, self.model
        head_layer = model.get_output_embeddings()
        values = []
        with torch.inference_mode():
            for question, prefix, continuation in requests:
                head = self.chat_text(sel_prompts.agent_prompt(question)) + prefix
                encoded = self.tokenizer(head + continuation, add_special_tokens=False, return_offsets_mapping=True)
                ids = encoded["input_ids"]
                first = max(continuation_start(encoded["offset_mapping"], len(head)), 1)
                tokens = torch.tensor([ids], device="cuda")
                hidden = model.base_model(input_ids=tokens).last_hidden_state[0, first - 1:len(ids) - 1]
                logits = head_layer(hidden).float().log_softmax(-1)
                targets = tokens[0, first:].unsqueeze(1)
                values.append(float(logits.gather(1, targets).sum()))
        return values

    def close(self):
        self.corpus.close()


# ----------------------------------------------------------------------------- the worker

def process_unit(task, jobs, backend, plan):
    rows = TASKS[task](jobs, backend, plan)
    if hasattr(backend, "searcher") and hasattr(backend.searcher, "cache"):
        backend.searcher.cache.clear()
    return rows


def worker(args):
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    jobs = {job["id"]: job for job in json_lines(Path(plan["jobs"]).read_text(encoding="utf-8"))}
    status = Path(plan["status"])
    done = 0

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
    parser = argparse.ArgumentParser(prog="python -m work3.sel_gpu")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("worker")
    run.add_argument("--plan", required=True)
    run.add_argument("--rank", type=int, required=True)
    args = parser.parse_args(argv)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
