"""Trajectory state and the synchronised multi-turn loop of the interaction contract, shared by the GPU worker and
the stand-in backend of the dry run. Standard library only; the tokenizer is injected as `encode(text) -> ids`.

Frozen protocol: research/protocols/rspo_diag_v1.md (sections 4.5 to 4.8).
"""

from dataclasses import dataclass, field

from work3.rspo_noise import World, select
from work3.rspo_text import (INVALID_MESSAGE, MAX_MODEL_LEN, MAX_NEW_TOKENS, MAX_OBS_TOKENS, MAX_PROMPT_TOKENS,
                             MAX_SEARCH_TURNS, em_check, extract_answer, information_block, parse_action,
                             request_seed)


@dataclass
class Traj:
    stage: str
    world: str
    item: str
    dataset: str
    rollout: int
    context: list  # token ids of the conversation so far (not written to the record)
    turns: list = field(default_factory=list)
    done: bool = False
    n_search: int = 0
    n_invalid: int = 0
    answer: object = None
    em: int = 0


def new_traj(stage, world, item, dataset, rollout, prompt_ids):
    context = list(prompt_ids)
    if len(context) > MAX_PROMPT_TOKENS:
        raise ValueError(f"{item}: the initial prompt has {len(context)} tokens, more than {MAX_PROMPT_TOKENS}")
    return Traj(stage, world, item, dataset, rollout, context)


def max_tokens_for(traj):
    value = min(MAX_NEW_TOKENS, MAX_MODEL_LEN - len(traj.context) - 1)
    if value < 1:
        raise ValueError(f"{traj.item}: no room left to generate ({len(traj.context)} context tokens)")
    return value


def apply_generation(traj, t, text, gen_tokens, finish, stop_str, seed, encode):
    """Record turn `t`, append the re-tokenised text and say what to do next: (kind, content)."""
    kind, content = parse_action(text)
    traj.turns.append({"t": t, "seed": seed, "prompt_tokens": len(traj.context), "gen_tokens": gen_tokens,
                       "finish": finish, "stop_str": stop_str, "action": kind, "query": None, "pool": None,
                       "tie": None, "shown": None, "obs_tokens": None, "obs_truncated": None, "text": text})
    traj.context += list(encode(text))
    if kind == "answer" or t > MAX_SEARCH_TURNS:  # after the last search turn nothing else is executed
        traj.done = True
    return kind, content


def _observe(traj, turn, observation, encode):
    ids = list(encode(observation))
    turn["obs_tokens"] = len(ids)
    turn["obs_truncated"] = len(ids) > MAX_OBS_TOKENS
    traj.context += ids[:MAX_OBS_TOKENS]


def apply_search(traj, query, pool, tie, shown, contents_list, encode):
    turn = traj.turns[-1]
    _observe(traj, turn, information_block(contents_list), encode)
    turn.update(query=query, pool=[[doc, score] for doc, score in pool], tie=bool(tie), shown=list(shown))
    traj.n_search += 1


def apply_invalid(traj, encode):
    _observe(traj, traj.turns[-1], INVALID_MESSAGE, encode)
    traj.n_invalid += 1


def finalize(traj, golden):
    """Section 4.7: the last <answer> over the generated text; an empty or missing answer scores 0."""
    traj.answer = extract_answer([turn["text"] for turn in traj.turns])
    traj.em = em_check(traj.answer, golden) if traj.answer else 0


def record(traj):
    return {"stage": traj.stage, "world": traj.world, "item": traj.item, "dataset": traj.dataset,
            "rollout": traj.rollout, "turns": traj.turns, "answer": traj.answer, "em": traj.em, "done": traj.done,
            "n_search": traj.n_search, "n_invalid": traj.n_invalid, "context_tokens": len(traj.context)}


def rollout(trajs, generate, retrieve, contents_of, sigma0, encode, on_turn=None):
    """Run every trajectory to its end, one synchronised turn at a time (section 4.6).

    generate(active, t, seeds, limits) returns one (text, generated tokens, finish reason, stop string) per active
    trajectory; retrieve(queries) returns {query: (pool, tie)}. Trajectories of the "sig" world see the perturbed
    top-3 of world ("s2", item, rollout) at `sigma0`; every other world sees the pool's first three."""
    worlds = {}
    for t in range(1, MAX_SEARCH_TURNS + 2):
        active = [traj for traj in trajs if not traj.done]
        if not active:
            break
        seeds = [request_seed(traj.stage, traj.item, traj.rollout, t) for traj in active]
        outputs = generate(active, t, seeds, [max_tokens_for(traj) for traj in active])
        if len(outputs) != len(active):
            raise ValueError(f"turn {t}: {len(outputs)} outputs for {len(active)} requests")
        pending = []
        for traj, seed, (text, gen_tokens, finish, stop_str) in zip(active, seeds, outputs):
            kind, content = apply_generation(traj, t, text, gen_tokens, finish, stop_str, seed, encode)
            if traj.done:
                continue
            if kind == "search":
                pending.append((traj, content))
            else:
                apply_invalid(traj, encode)
        if pending:
            found = retrieve([query for _, query in pending])
            for traj, query in pending:
                pool, tie = found[query]
                if traj.world == "sig":
                    key = (traj.item, traj.rollout)
                    if key not in worlds:
                        worlds[key] = World("s2", traj.item, traj.rollout)
                    shown = select(pool, sigma0, worlds[key])
                else:
                    shown = select(pool, 0.0, None)
                apply_search(traj, query, pool, tie, shown, [contents_of(doc) for doc in shown], encode)
        if on_turn is not None:
            on_turn(t, trajs)
