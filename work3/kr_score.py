"""Teacher-side scoring of the knowledge-randomisation experiment (kr_h1_v2.2, sections 2.3 and 2.6): per-token log
probabilities of a stored trajectory under a model (prompt_logprobs of one forward pass), the mean over each query
span and over the generated text, the centring of query log-ratios and the AUROC. The pure part is standard library;
vLLM is imported inside the worker only.

Frozen protocol: research/protocols/kr_h1_v2.2.md (sections 2.3 and 2.6).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from work3.rspo_text import MAX_OBS_TOKENS, user_message

QUERY = re.compile(r"<search>(.*?)</search>", re.DOTALL)
SCORE_BLOCK = 256


def layout(prompt_text, turns, tokenize, obs_cap=MAX_OBS_TOKENS):
    """The token ids of the whole conversation as the rollout built them (prompt, then per turn the generated text
    and the observation cut to `obs_cap` tokens) and the generated-text entries.

    tokenize(text) -> (ids, offsets) with offsets as (start, end) character spans. A forced probe turn (finish
    "forced") is context, not generated text. Entries: {"t", "lo", "hi", "text", "offsets"}."""
    ids = list(tokenize(prompt_text)[0])
    entries = []
    for turn in turns:
        turn_ids, offsets = tokenize(turn["text"])
        if turn.get("finish") != "forced":
            entries.append({"t": turn["t"], "lo": len(ids), "hi": len(ids) + len(turn_ids), "text": turn["text"],
                            "offsets": list(offsets), "useful": turn.get("useful"), "action": turn.get("action")})
        ids += list(turn_ids)
        if turn.get("obs"):
            ids += list(tokenize(turn["obs"])[0])[:obs_cap]
    return ids, entries


def _mean(values):
    return sum(values) / len(values) if values else None


def query_span(text):
    match = QUERY.search(text)
    return (match.start(1), match.end(1)) if match else None


def read_scores(entries, logprobs):
    """Per trajectory: {"q": [{"t", "k", "m", "n", "useful"}], "g": [sum, n]} from the per-token log probabilities
    (None for the first token). A query token counts when its character span lies inside the span between the tags;
    `k` is the ordinal of the executed search among the trajectory's searches."""
    queries, total, count, ordinal = [], 0.0, 0, 0
    for entry in entries:
        values = logprobs[entry["lo"]:entry["hi"]]
        gen = [value for value in values if value is not None]
        total += sum(gen)
        count += len(gen)
        span = query_span(entry["text"])
        if span is None or entry["action"] != "search":
            continue
        ordinal += 1
        inside = [value for value, (start, end) in zip(values, entry["offsets"])
                  if value is not None and start >= span[0] and end <= span[1]]
        queries.append({"t": entry["t"], "k": ordinal, "m": _mean(inside), "n": len(inside),
                        "useful": bool(entry["useful"])})
    return {"q": queries, "g": [total, count]}


def center(rows):
    """rows: dicts with "item", "world", "k" and "ell" (query log-ratio). Returns {row index: centred ell}; a group of
    one query (same item, world and search ordinal) is left out."""
    groups = {}
    for index, row in enumerate(rows):
        if row["ell"] is not None:
            groups.setdefault((row["item"], row["world"], row["k"]), []).append(index)
    result = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        mean = sum(rows[index]["ell"] for index in members) / len(members)
        for index in members:
            result[index] = rows[index]["ell"] - mean
    return result


def auroc(scores, labels):
    """Exact AUROC as a Fraction: (2 * wins + ties) / (2 * positives * negatives); None without both classes."""
    from fractions import Fraction

    pairs = sorted(zip(scores, labels))
    positives = sum(1 for _, label in pairs if label)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return None
    twice_wins, below, index = 0, 0, 0
    while index < len(pairs):
        end = index
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        pos = sum(1 for _, label in pairs[index:end] if label)
        neg = (end - index) - pos
        twice_wins += 2 * pos * below + pos * neg
        below += neg
        index = end
    return Fraction(twice_wins, 2 * positives * negatives)


# ----------------------------------------------------------------------------- GPU worker

def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_records(records, items, vocab, prompt_of, tokenize, run_logprobs):
    """Score trajectories. prompt_of(question text) -> chat prompt text; run_logprobs(list of id lists) -> per
    sequence a list of per-token log probabilities (None first). Returns one score row per record."""
    from work3.kr_lens import Lens

    out, jobs = [], []
    for record in records:
        lens = Lens(vocab, record["lens"], record["seed"] or "0" * 16)
        question = lens.rename(items[record["item"]]["question"])
        ids, entries = layout(prompt_of(question), record["turns"], tokenize)
        jobs.append((record, ids, entries))
    for start in range(0, len(jobs), SCORE_BLOCK):
        block = jobs[start:start + SCORE_BLOCK]
        logprobs = run_logprobs([ids for _, ids, _ in block])
        for (record, ids, entries), values in zip(block, logprobs):
            out.append({"item": record["item"], "cond": record["cond"], "rollout": record["rollout"],
                        "n_tokens": len(ids), **read_scores(entries, values)})
    return out


def worker(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from work3.kr_g1 import read_unit, write_unit
    from work3.kr_vocab import load_vocab
    from work3.wiki_rsi_progress import atomic_json

    plan = _load(args.plan)
    status = Path(plan["status"])
    tokenizer = AutoTokenizer.from_pretrained(plan["model"], local_files_only=True, use_fast=True)
    items = {}
    for line in Path(plan["items"]).read_text(encoding="utf-8").splitlines():
        if line:
            row = json.loads(line)
            items[row["item"]] = row
    vocab, _ = load_vocab(plan["vocab"])
    engine = LLM(model=plan["model"], tokenizer=plan["model"], dtype="bfloat16", max_model_len=8192,
                 tensor_parallel_size=plan["tp"], gpu_memory_utilization=plan["gpu_memory_utilization"],
                 max_num_seqs=plan["max_num_seqs"], max_num_batched_tokens=plan["max_num_batched_tokens"],
                 enable_prefix_caching=True, seed=20261205, generation_config="vllm")
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)

    def tokenize(text):
        found = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return found["input_ids"], [tuple(span) for span in found["offset_mapping"]]

    def prompt_of(question):
        return tokenizer.apply_chat_template([{"role": "user", "content": user_message(question)}], tokenize=False,
                                             add_generation_prompt=True, **plan["chat_kwargs"])

    def run_logprobs(batch):
        outputs = engine.generate([{"prompt_token_ids": ids} for ids in batch], sampling_params=params,
                                  use_tqdm=False)
        result = []
        for ids, output in zip(batch, outputs):
            row = []
            for token, found in zip(ids, output.prompt_logprobs):
                row.append(None if found is None else found[token].logprob)
            result.append(row)
        return result

    done = 0
    for source, target in plan["units"][args.rank::plan["workers"]]:
        if Path(target).is_file():
            continue
        records = [record for record in read_unit(source) if record["cond"] in plan["conds"]]
        scored = score_records(records, items, vocab, prompt_of, tokenize, run_logprobs)
        write_unit(Path(target), scored)
        done += 1
        atomic_json(status, {"rank": args.rank, "units_done": done, "updated_at": int(time.time())})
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
