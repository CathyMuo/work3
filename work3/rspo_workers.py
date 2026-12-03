"""GPU worker of the retrieval-smoothing diagnostic: one process per GPU with a vLLM replica for the multi-turn
rollouts and, in the same process, exact E5 search over the stored wiki-18 shards (never re-encoded). Third-party
libraries are imported inside functions only.

The vLLM engine is created before this process touches CUDA; the E5 encoder and the search tensors are allocated at
the first search. Frozen protocol: research/protocols/rspo_diag_v1.md (sections 4, 5 and 13).
"""

import json
import time
from pathlib import Path

from work3.rspo_episode import finalize, new_traj, record, rollout
from work3.rspo_noise import make_pool
from work3.rspo_text import CAND_PER_PASS, G, GLOBAL_SEED, M_POOL, MAX_MODEL_LEN, STOP_STRINGS, user_message
from work3.wiki_rsi_progress import atomic_json


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stop_token_ids(tokenizer):
    values = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
              tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    return sorted({value for value in values if isinstance(value, int) and value >= 0})


class Searcher:
    """Exact inner-product search of every query over all stored shards; each query string is searched once."""

    def __init__(self, e5_path, shards, expected_manifest, cand=CAND_PER_PASS, pool=M_POOL, doc_block=1 << 20,
                 query_block=2048):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        self.torch, self.e5_path = torch, str(e5_path)
        self.shards, self.manifests = list(shards), []
        for shard in self.shards:
            manifest = load(shard["manifest"])
            if not manifest.get("complete") or any(manifest.get(key) != value
                                                   for key, value in expected_manifest.items()):
                raise ValueError(f"{shard['manifest']} does not match the stored-index manifest {expected_manifest}")
            self.manifests.append(manifest)
        self.cand, self.pool_size, self.doc_block, self.query_block = cand, pool, doc_block, query_block
        self.cache, self.encoder = {}, None

    def pools(self, queries):
        """{query: (pool, tie at the pool boundary)}."""
        new = [query for query in dict.fromkeys(queries) if query not in self.cache]
        if new:
            self._search(new)
        return {query: self.cache[query] for query in queries}

    def _search(self, queries):
        import numpy as np

        from work3.answer_prior_encode import Encoder, shard_docs

        torch = self.torch
        if self.encoder is None:
            self.encoder = Encoder("e5", self.e5_path, dtype="float16", max_tokens=256)
        vectors = self.encoder.encode(queries, query=True, budget=262144)  # fp32, unit norm, on the GPU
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
                    block = torch.from_numpy(np.array(stored[start:start + self.doc_block])).to("cuda").float()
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
                    del block
        ids, scores = best_ids.cpu().tolist(), best_scores.cpu().tolist()  # float32 -> Python float is exact
        for query, row_ids, row_scores in zip(queries, ids, scores):
            self.cache[query] = make_pool(list(zip(row_ids, row_scores)), self.pool_size)


def rollout_worker(args):
    """Run this card's share of one stage: render the prompts, create the engine, roll every trajectory out and
    write traj-<stage>-<rank>.jsonl. Progress goes to status-<stage>-<rank>.json once per turn."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from work3.answer_prior_corpus import Corpus

    plan = load(args.plan)
    rank, stage, items = plan["rank"], plan["stage"], plan["items"]
    if rank != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {rank}")
    status = Path(plan["status"])
    total = len(items) * len(plan["worlds"]) * G

    def write_status(done, turn):
        atomic_json(status, {"rank": rank, "done": done, "total": total, "turn": turn, "updated_at": int(time.time())})

    write_status(0, 0)
    tokenizer = AutoTokenizer.from_pretrained(plan["policy"], local_files_only=True, use_fast=True)

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    prompt_ids = {entry["item"]: encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(entry["question"])}], tokenize=False, add_generation_prompt=True,
        **plan["chat_kwargs"])) for entry in items}
    settings = plan["vllm"]
    engine = LLM(model=plan["policy"], tokenizer=plan["policy"], dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
                 tensor_parallel_size=1, gpu_memory_utilization=settings["gpu_memory_utilization"],
                 max_num_seqs=settings["max_num_seqs"], max_num_batched_tokens=settings["max_num_batched_tokens"],
                 enable_prefix_caching=True, seed=GLOBAL_SEED + rank, generation_config="vllm")  # engine first
    search = plan["search"]
    searcher = Searcher(plan["e5"], plan["shards"], plan["expected_manifest"], cand=search["cand"],
                        doc_block=search["doc_block"], query_block=search["query_block"])
    corpus = Corpus(plan["corpus"], plan["offsets"])
    trajs = [new_traj(stage, world, entry["item"], entry["dataset"], number, prompt_ids[entry["item"]])
             for entry in items for world in plan["worlds"] for number in range(G)]
    stops = stop_token_ids(tokenizer)

    def generate(active, t, seeds, limits):
        params = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                                 presence_penalty=0.0, frequency_penalty=0.0, max_tokens=limit,
                                 stop=list(STOP_STRINGS), include_stop_str_in_output=True, stop_token_ids=stops,
                                 skip_special_tokens=True, seed=seed) for limit, seed in zip(limits, seeds)]
        outputs = engine.generate([{"prompt_token_ids": list(traj.context)} for traj in active],
                                  sampling_params=params, use_tqdm=False)
        results = []
        for output in outputs:
            choice = output.outputs[0]
            results.append((choice.text, len(choice.token_ids), choice.finish_reason,
                            choice.stop_reason if isinstance(choice.stop_reason, str) else None))
        return results

    def on_turn(t, every):
        write_status(sum(traj.done for traj in every), t)

    rollout(trajs, generate, searcher.pools, corpus.get, plan["sigma0"], encode, on_turn)
    golden = {entry["item"]: entry["golden"] for entry in items}
    with open(plan["out"], "x", encoding="utf-8") as stream:
        for traj in trajs:
            finalize(traj, golden[traj.item])
            stream.write(json.dumps(record(traj), ensure_ascii=False) + "\n")
    corpus.close()
