"""G-H1-1 episodes of the knowledge-randomisation experiment (kr_h1_v2.1): conditions R, F, S, C, CF, CS and the reading
probes PR, PF, PS, run in chunks of 250 questions that are written atomically and skipped on resume. The loop is
backend-injected (generate, retrieve, contents_of, encode) so that it runs on stand-ins; the GPU worker imports
vLLM inside functions only.

Frozen protocol: research/protocols/kr_h1_v2.1.md (sections 2.3 to 2.5).
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from work3.kr_lens import Lens, key_hash, make_lens
from work3.rspo_episode import Traj, finalize, max_tokens_for
from work3.rspo_text import (INVALID_MESSAGE, MAX_MODEL_LEN, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS, MAX_SEARCH_TURNS,
                             STOP_STRINGS, classify_answers, doc_hit, doc_token_string, em_check, information_block,
                             normalize_answer, parse_action, user_message)

CHUNK = 250
K_SHOW = 3
PROBE_POOL = 20
PROBE_LAST_TURN = 3  # forced search turn 1, then at most two more turns
LAST_TURN = MAX_SEARCH_TURNS + 1
# condition -> (group, lens kind, retrieval mode, rollouts, greedy)
CONDITIONS = {"R": ("main", "none", "real", 5, False), "F": ("main", "fic", "real", 5, False),
              "S": ("main", "shuf", "real", 5, False), "C": ("closed", "none", "empty", 3, False),
              "CF": ("closed", "fic", "empty", 3, False), "CS": ("closed", "shuf", "empty", 3, False),
              "PR": ("probe", "none", "empty", 1, True), "PF": ("probe", "fic", "empty", 1, True),
              "PS": ("probe", "shuf", "empty", 1, True)}
GROUPS = {"main": ("R", "F", "S"), "closed": ("C", "CF", "CS"), "probe": ("PR", "PF", "PS")}
AGENT_GROUPS = {"A1": ("main", "closed", "probe")}
DEFAULT_GROUPS = ("main", "closed")
SINGLE_CLOSED = ("C",)


def agent_groups(agent):
    return AGENT_GROUPS.get(agent, DEFAULT_GROUPS)


def group_conditions(agent, group):
    names = GROUPS[group]
    return SINGLE_CLOSED if group == "closed" and agent != "A1" else names


def expected_records(agent, group, n_items):
    """Planned trajectories of one chunk with `n_items` questions (probes depend on the retrieval and are an upper
    bound)."""
    return n_items * sum(CONDITIONS[name][3] for name in group_conditions(agent, group))


def request_seed(group, item, rollout, turn):
    """Section 2.5: the per-request sampling seed. R, F and S share group "main"; C, CF and CS share "closed"."""
    return int(key_hash("sample", group, item, rollout, turn)[:8], 16)


# ----------------------------------------------------------------------------- the lens code path

def world_question(lens, question):
    return user_message(lens.rename(question))


def world_observation(lens, contents_list):
    return information_block([lens.rename(contents) for contents in contents_list])


def world_em(lens, answer, golden):
    return em_check(answer, lens.rename_all(golden))


def probe_prefix(lens, question):
    return f"<search> {lens.rename(question)} </search>"


def pick_probe_doc(pool, golden, contents_of):
    """Section 2.5: the best-ranked of the first 20 passages that contains a matchable alias, or None."""
    info = classify_answers(golden)
    if not info["eligible"]:
        return None
    for doc, _ in pool[:PROBE_POOL]:
        if doc_hit(doc_token_string(contents_of(doc)), info["matchable"]):
            return doc
    return None


# ----------------------------------------------------------------------------- trajectories

@dataclass
class KTraj(Traj):
    cond: str = ""
    group: str = ""
    kind: str = "none"
    lens: object = None
    retrieval: str = "real"
    greedy: bool = False
    turn: int = 1
    last_turn: int = LAST_TURN
    golden_world: list = field(default_factory=list)
    golden_real: list = field(default_factory=list)
    world_info: dict = field(default_factory=dict)
    shown_norm: list = field(default_factory=list)
    hit_seen: bool = False
    probe_doc: object = None
    em_real: int = 0
    ungrounded: bool = False


def _check_prompt(prompt_ids, item):
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"{item}: the initial prompt has {len(prompt_ids)} tokens, more than {MAX_PROMPT_TOKENS}")


def build_trajs(group, agent, items, vocab, encode_prompt, probe_docs=None, contents_of=None, encode=None,
                rollouts=None):
    """All trajectories of one chunk. `encode_prompt(question_text) -> token ids` renders the chat prompt;
    `probe_docs` maps item -> passage id (probes only; items without one are left out); `rollouts` replaces the
    planned number of rollouts (the smoke stage uses 1)."""
    trajs = []
    for entry in items:
        for name in group_conditions(agent, group):
            _, kind, retrieval, planned, greedy = CONDITIONS[name]
            lens = make_lens(vocab, kind, "g1", entry["item"], 0) if kind != "none" else Lens(vocab, "none")
            golden_world = lens.rename_all(entry["golden"])
            prompt_ids = list(encode_prompt(lens.rename(entry["question"])))
            _check_prompt(prompt_ids, entry["item"])
            probe_doc = None
            if group == "probe":
                probe_doc = (probe_docs or {}).get(entry["item"])
                if probe_doc is None:
                    continue
            for number in range(rollouts or planned):
                traj = KTraj(name, kind, entry["item"], entry["dataset"], number, list(prompt_ids), cond=name,
                             group=group, kind=kind, lens=lens, retrieval=retrieval, greedy=greedy,
                             golden_world=golden_world, golden_real=list(entry["golden"]),
                             world_info=classify_answers(golden_world), probe_doc=probe_doc)
                if group == "probe":
                    _force_probe(traj, entry, contents_of, encode)
                trajs.append(traj)
    return trajs


def _observe(traj, turn, text, encode):
    ids = list(encode(text))
    turn["obs_tokens"] = len(ids)
    turn["obs_truncated"] = len(ids) > MAX_OBS_TOKENS
    turn["obs"] = text
    traj.context += ids[:MAX_OBS_TOKENS]


def _force_probe(traj, entry, contents_of, encode):
    """Turn 1 of a probe: the forced search and the renamed fixed passage; generation resumes at turn 2."""
    prefix = probe_prefix(traj.lens, entry["question"])
    turn = {"t": 1, "seed": None, "prompt_tokens": len(traj.context), "gen_tokens": 0, "finish": "forced",
            "stop_str": None, "action": "search", "query": traj.lens.rename(entry["question"]), "pool": None,
            "tie": None, "shown": [traj.probe_doc], "obs_tokens": None, "obs_truncated": None, "obs": None,
            "text": prefix, "hit": True, "useful": True}
    traj.turns.append(turn)
    traj.context += list(encode(prefix))
    contents = contents_of(traj.probe_doc)
    traj.shown_norm.append(normalize_answer(traj.lens.rename(contents)))
    _observe(traj, turn, world_observation(traj.lens, [contents]), encode)
    traj.n_search = 1
    traj.hit_seen = True
    traj.turn, traj.last_turn = 2, PROBE_LAST_TURN


def _apply_generation(traj, t, text, gen_tokens, finish, stop_str, seed, encode):
    kind, content = parse_action(text)
    traj.turns.append({"t": t, "seed": seed, "prompt_tokens": len(traj.context), "gen_tokens": gen_tokens,
                       "finish": finish, "stop_str": stop_str, "action": kind, "query": None, "pool": None,
                       "tie": None, "shown": None, "obs_tokens": None, "obs_truncated": None, "obs": None,
                       "text": text, "hit": None, "useful": None})
    traj.context += list(encode(text))
    if kind == "answer" or t >= traj.last_turn:
        traj.done = True
    traj.turn = t + 1
    return kind, content


def _apply_search(traj, query, shown, contents_list, encode):
    turn = traj.turns[-1]
    turn["query"], turn["shown"] = query, list(shown)
    hit = bool(contents_list) and bool(traj.world_info["eligible"]) and any(
        doc_hit(doc_token_string(traj.lens.rename(c)), traj.world_info["matchable"]) for c in contents_list)
    turn["hit"], turn["useful"] = hit, hit and not traj.hit_seen
    traj.hit_seen = traj.hit_seen or hit
    traj.shown_norm += [normalize_answer(traj.lens.rename(c)) for c in contents_list]
    _observe(traj, turn, world_observation(traj.lens, contents_list), encode)
    traj.n_search += 1


def run_episodes(trajs, generate, retrieve, contents_of, encode, on_turn=None):
    """Run every trajectory to its end, one synchronised turn at a time (section 2.3).

    generate(active, t, seeds, limits) returns (text, generated tokens, finish reason, stop string) per active
    trajectory (`traj.greedy` selects greedy decoding); retrieve(queries) returns {query: (pool, tie)}, called only
    with real-world queries (already un-renamed and sanitised)."""
    for t in range(1, LAST_TURN + 1):
        active = [traj for traj in trajs if not traj.done and traj.turn == t]
        if not active:
            continue
        seeds = [request_seed(traj.group, traj.item, traj.rollout, t) for traj in active]
        outputs = generate(active, t, seeds, [max_tokens_for(traj) for traj in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for traj, seed, (text, gen_tokens, finish, stop_str) in zip(active, seeds, outputs):
            kind, content = _apply_generation(traj, t, text, gen_tokens, finish, stop_str, seed, encode)
            if traj.done:
                continue
            if kind != "search":
                _observe(traj, traj.turns[-1], INVALID_MESSAGE, encode)
                traj.n_invalid += 1
            elif traj.retrieval == "empty":
                traj.turns[-1].update(query=content, shown=[], hit=False, useful=False)
                _observe(traj, traj.turns[-1], information_block([]), encode)
                traj.n_search += 1
            else:
                pending.append((traj, content, traj.lens.unrename_query(content)))
        if pending:
            found = retrieve([real for _, _, real in pending])
            for traj, query, real in pending:
                pool, _tie = found[real]
                shown = [doc for doc, _ in pool[:K_SHOW]]
                _apply_search(traj, query, shown, [contents_of(doc) for doc in shown], encode)
        if on_turn is not None:
            on_turn(t, trajs)


def finish_traj(traj):
    """EM against the world's gold answers (the retrieval-world reading), against the real ones, and the grounding."""
    finalize(traj, traj.golden_world)
    answer = traj.answer
    traj.em_real = em_check(answer, traj.golden_real) if answer else 0
    norm = normalize_answer(answer) if answer else ""
    traj.ungrounded = bool(norm) and not any(norm in shown for shown in traj.shown_norm)


def record_of(traj):
    return {"cond": traj.cond, "group": traj.group, "lens": traj.kind, "seed": getattr(traj.lens, "seed", None),
            "item": traj.item, "dataset": traj.dataset, "rollout": traj.rollout, "turns": traj.turns,
            "answer": traj.answer, "em": traj.em, "em_real": traj.em_real, "done": traj.done,
            "n_search": traj.n_search, "n_invalid": traj.n_invalid, "ungrounded": traj.ungrounded,
            "context_tokens": len(traj.context), "probe_doc": traj.probe_doc}


# ----------------------------------------------------------------------------- chunks on disk

def unit_path(root, agent, group, index):
    return Path(root) / "g1" / agent / group / f"chunk-{index:03d}.jsonl"


def chunks_of(items, size=CHUNK):
    return [items[start:start + size] for start in range(0, len(items), size)]


def unit_list(agents, n_items):
    """[(agent, group, chunk index)] in a fixed order."""
    count = -(-n_items // CHUNK)
    return [(agent, group, index) for agent in agents for group in agent_groups(agent) for index in range(count)]


def write_unit(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_unit(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pending_units(root, agents, n_items):
    return [unit for unit in unit_list(agents, n_items) if not unit_path(root, *unit).is_file()]


def claim(directory, name):
    """True for exactly one caller per name (atomic mkdir)."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(Path(directory) / name)
        return True
    except FileExistsError:
        return False


def process_unit(group, agent, items, vocab, backend, rollouts=None):
    """One chunk: build, run and finish its trajectories; returns the records. `backend` offers encode_prompt,
    encode, generate, retrieve, contents_of and (for probes) pool_of(question) -> pool."""
    probe_docs = None
    if group == "probe":
        probe_docs = {}
        pools = backend.retrieve([entry["question"] for entry in items])
        for entry in items:
            doc = pick_probe_doc(pools[entry["question"]][0], entry["golden"], backend.contents_of)
            if doc is not None:
                probe_docs[entry["item"]] = doc
    trajs = build_trajs(group, agent, items, vocab, backend.encode_prompt, probe_docs, backend.contents_of,
                        backend.encode, rollouts)
    run_episodes(trajs, backend.generate, backend.retrieve, backend.contents_of, backend.encode,
                 getattr(backend, "on_turn", None))
    for traj in trajs:
        finish_traj(traj)
    return [record_of(traj) for traj in trajs]


# ----------------------------------------------------------------------------- GPU worker

def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class GpuBackend:
    """vLLM engine, the exact E5 searcher and the corpus of one worker process."""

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
                          seed=20261205 + plan["rank"], generation_config="vllm")  # engine first, before CUDA use
        search = plan["search"]
        self.searcher = Searcher(plan["e5"], plan["shards"], plan["expected_manifest"], cand=search["cand"],
                                 doc_block=search["doc_block"], query_block=search["query_block"])
        self.corpus = Corpus(plan["corpus"], plan["offsets"])
        self.stops = stop_token_ids(self.tokenizer)

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_prompt(self, question_text):
        return self.encode(self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message(question_text)}], tokenize=False, add_generation_prompt=True,
            **self.plan["chat_kwargs"]))

    def generate(self, active, t, seeds, limits):
        params = [self.sampling(n=1, temperature=0.0 if traj.greedy else 1.0, top_p=1.0, top_k=-1, min_p=0.0,
                                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                max_tokens=limit, stop=list(STOP_STRINGS), include_stop_str_in_output=True,
                                stop_token_ids=self.stops, skip_special_tokens=True,
                                seed=None if traj.greedy else seed)
                  for traj, limit, seed in zip(active, limits, seeds)]
        outputs = self.engine.generate([{"prompt_token_ids": list(traj.context)} for traj in active],
                                       sampling_params=params, use_tqdm=False)
        results = []
        for output in outputs:
            choice = output.outputs[0]
            results.append((choice.text, len(choice.token_ids), choice.finish_reason,
                            choice.stop_reason if isinstance(choice.stop_reason, str) else None))
        return results

    def retrieve(self, queries):
        return self.searcher.pools(queries)

    def contents_of(self, doc):
        return self.corpus.get(doc)

    def close(self):
        self.corpus.close()


def worker(args):
    from work3.kr_vocab import load_vocab
    from work3.wiki_rsi_progress import atomic_json

    plan = _load(args.plan)
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    status = Path(plan["status"])
    items = [json.loads(line) for line in Path(plan["items"]).read_text(encoding="utf-8").splitlines() if line]
    vocab, _ = load_vocab(plan["vocab"])
    root, agent = plan["root"], plan["agent"]
    done = 0

    def write_status(turn, current):
        atomic_json(status, {"rank": plan["rank"], "units_done": done, "turn": turn, "unit": current,
                             "updated_at": int(time.time())})

    write_status(0, None)
    backend = GpuBackend(plan)
    try:
        for _agent, group, index in plan["units"]:
            if unit_path(root, agent, group, index).is_file() or not claim(plan["claims"], f"{group}-{index:03d}"):
                continue
            backend.on_turn = lambda t, every, label=f"{group}-{index:03d}": write_status(t, label)
            records = process_unit(group, agent, chunks_of(items)[index], vocab, backend, plan.get("rollouts"))
            backend.searcher.cache.clear()
            write_unit(unit_path(root, agent, group, index), records)
            done += 1
            write_status(0, None)
    finally:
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
