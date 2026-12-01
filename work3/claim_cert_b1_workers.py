"""GPU workers of the plan-B second experiment (claim_cert_b1_v1).

Search reuses the first experiment's exact E5 search over the stored wiki-18 shards (never re-encoded). The verify
worker scores every claim with the eight prompts of the protocol (section 4): closed-book yes / no c0, yes / no with
the top 1, 3, 5, 10, 20 passages (c1..c20), and the three-way prompt with the top 1 and 3 passages (n1, n3). Passages
come first, so a claim's prompts share a cached prefix. Batch sizes are the largest that fit (vLLM packs up to
`max_batched_tokens` prompt tokens per step).
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from work3.claim_cert_workers import MAX_MODEL_LEN, NO, PASSAGE_CHARS, TOPK, YES, passage_block, search_worker, \
    single_ids, yes_probability
from work3.wiki_rsi_progress import atomic_json

__all__ = ["search_worker", "verify_worker"]

# Prompts copied word for word from the protocol, section 4.
HEADER = "You are checking a claim against retrieved Wikipedia passages.\n\nPassages:\n{passages}\n\nClaim: {claim}\n\n"
PROMPT_YES = HEADER + "Based only on the passages above, is the claim true? Reply with Yes or No."
PROMPT_CLOSED = "Claim: {claim}\n\nIs the claim true? Reply with Yes or No."
PROMPT_CHOICE = (HEADER + "Based only on the passages above, which is correct?\n"
                 "A. The passages support the claim.\n"
                 "B. The passages contradict the claim.\n"
                 "C. The passages do not contain enough information.\n"
                 "Reply with A, B or C.")
LETTERS = {"A": ("A", " A"), "B": ("B", " B"), "C": ("C", " C")}
# (config, prompt kind, passages read)
PLAN = (("c0", "closed", 0), ("c1", "yes", 1), ("c3", "yes", 3), ("c5", "yes", 5), ("c10", "yes", 10),
        ("c20", "yes", 20), ("n1", "choice", 1), ("n3", "choice", 3))
SHORT_CHARS = PASSAGE_CHARS // 3  # 400: passage text when a prompt exceeds the model length


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def choice_probabilities(logprobs, letter_ids):
    """(P(A), P(B), P(C)) normalised over the first-token top log-probabilities; None when none of them appears."""
    if not logprobs:
        return None
    first = logprobs[0]
    mass = [sum(math.exp(item.logprob) for token, item in first.items() if token in letter_ids[letter])
            for letter in "ABC"]
    total = sum(mass)
    return [value / total for value in mass] if total > 0 else None


def prompt_text(kind, claim, passages):
    if kind == "closed":
        return PROMPT_CLOSED.format(claim=claim)
    return (PROMPT_YES if kind == "yes" else PROMPT_CHOICE).format(passages=passages, claim=claim)


def verify_worker(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from work3.answer_prior_corpus import Corpus

    plan = load(args.plan)
    rank, ranks, tag = args.rank, plan["ranks"], plan["tag"]
    claims = [claim for index, claim in enumerate(load(plan["claims"])) if index % ranks == rank]
    with np.load(plan["search"]) as data:  # load once: NpzFile re-reads an array on every access
        search = data["ids"]
    status = Path(plan["directory"]) / f"status-{tag}-{rank}.json"
    atomic_json(status, {"rank": rank, "done": 0, "total": len(claims), "updated_at": int(time.time())})
    tokenizer = AutoTokenizer.from_pretrained(plan["model"], local_files_only=True, use_fast=True)
    yes_ids, no_ids = single_ids(tokenizer, YES), single_ids(tokenizer, NO)
    letter_ids = {letter: single_ids(tokenizer, variants) for letter, variants in LETTERS.items()}
    if not yes_ids or not no_ids or not all(letter_ids.values()):
        raise ValueError("tokenizer has no single-token Yes / No / A / B / C")
    corpus = Corpus(plan["corpus"], plan["offsets"])

    def encode(kind, claim, contents, k, chars):
        passages = passage_block(contents[:k], chars) if k else ""
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt_text(kind, claim, passages)}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    engine = LLM(model=plan["model"], tokenizer=plan["model"], dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
                 gpu_memory_utilization=plan["gpu_memory"], tensor_parallel_size=plan["tp"],
                 max_num_seqs=plan["max_num_seqs"], max_num_batched_tokens=plan["max_batched_tokens"],
                 enable_prefix_caching=True, seed=20261201 + rank, generation_config="vllm")
    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    truncated = 0
    with (Path(plan["directory"]) / f"{tag}-{rank}.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(claims), plan["chunk"]):
            chunk = claims[start:start + plan["chunk"]]
            prompts, owners = [], []
            for claim in chunk:
                contents = [corpus.get(int(doc)) for doc in search[claim["row"]][:TOPK] if doc >= 0]
                for key, kind, k in PLAN:
                    ids = encode(kind, claim["claim"], contents, k, PASSAGE_CHARS)
                    if len(ids) >= MAX_MODEL_LEN:
                        ids = encode(kind, claim["claim"], contents, k, SHORT_CHARS)
                        truncated += 1
                    prompts.append({"prompt_token_ids": ids[-(MAX_MODEL_LEN - 2):]})
                    owners.append((claim["key"], key, kind, len(ids)))
            outputs = engine.generate(prompts, sampling_params=params, use_tqdm=False)
            rows = {}
            for (key, config, kind, length), output in zip(owners, outputs):
                row = rows.setdefault(key, {"key": key, "scores": {}, "pn": {}, "choice": {}, "parsed": {},
                                            "tokens": {}})
                logprobs = output.outputs[0].logprobs
                if kind == "choice":
                    probabilities = choice_probabilities(logprobs, letter_ids)
                    row["choice"][config] = probabilities
                    row["pn"][config] = 1 / 3 if probabilities is None else probabilities[2]
                    row["parsed"][config] = probabilities is not None
                else:
                    score = yes_probability(logprobs, yes_ids, no_ids)
                    row["scores"][config] = 0.5 if score is None else score
                    row["parsed"][config] = score is not None
                row["tokens"][config] = length
            for claim in chunk:
                stream.write(json.dumps(rows[claim["key"]], ensure_ascii=True) + "\n")
            stream.flush()
            atomic_json(status, {"rank": rank, "done": start + len(chunk), "total": len(claims),
                                 "truncated": truncated, "updated_at": int(time.time())})
    corpus.close()
