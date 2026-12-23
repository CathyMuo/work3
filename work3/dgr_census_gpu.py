"""Workers of the G0-C census (work3.dgr_census), started by work3.dgr_run with the Search-R1 interpreter:

    python -m work3.dgr_census_gpu items --test T --train R --panels DIR --out DIR       the questions (pyarrow)
    python -m work3.dgr_census_gpu parquet --items ITEMS --out DIR                       inputs of the verl route
    python -m work3.dgr_census_gpu testset --test T --out FILE                           every test question
    python -m work3.dgr_census_gpu worker --plan PLAN --rank N                           one process of one phase

Phases of a plan: "sample" (one vLLM engine per GPU plays the episodes), "evaluate" (the same, greedy, kept as one
validation record per question: an evaluation of section 2, v1.2), "replay" (CPU: trajectories rebuilt from the
responses a verl run recorded, their queries searched again) and "score" (the policy in fp32 on each GPU). A plan is
cut into chunks; a worker claims a chunk, writes it atomically with a checksum, and a finished chunk is kept, so the
same command resumes. The engine arguments are those of verl's rollout (bfloat16, eager, no prefix cache, length limit
4096 + 500). generation.py generates past </search> and cuts the text there; stopping at </search> gives the same text.
torch, vllm, transformers and pyarrow are imported where they are used; Python 3.9 compatible.
"""

import argparse
import contextlib
import fcntl
import http.client
import json
import os
import sys
import time
import traceback
import urllib.error
from pathlib import Path

from work3 import dgr_census as census
from work3.mv_core import claim, read_chunk, write_chunk

SEARCH_BATCH, SEARCH_TIMEOUT, SEARCH_TRIES, SEARCH_PAUSE = 256, 900, 3, 20.0
MAX_MODEL_LEN = census.MAX_CONTEXT + census.MAX_NEW
VERL_BATCH = 128  # questions per training step (1.2): the verl route's parquet is a whole number of steps
SMOKE_TRAINP = 16
START_STAGGER = 5.0


# ----------------------------------------------------------------------------- questions

def make_item(panel, row, source, prompt, truth, index):
    """One question: its user message, all gold answers in their order, and where it comes from."""
    if len(prompt) != 1 or prompt[0].get("role") != "user":
        raise census.CensusError(f"{panel} row {row}: the prompt is not a single user message")
    golds = truth["target"]
    golds = [golds] if isinstance(golds, str) else [str(gold) for gold in golds]
    if not golds:
        raise census.CensusError(f"{panel} row {row}: no gold answer")
    return {"panel": panel, "row": int(row), "source": str(source), "content": str(prompt[0]["content"]),
            "golds": golds, "index": index}


def write_items(test_path, train_path, panels, out_dir):
    """items.jsonl: S-sub, then TRAIN-P, each in ascending row order. smoke.jsonl: the 256 questions of the smoke
    evaluation in its order, then the first SMOKE_TRAINP of TRAIN-P."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    found = {}
    for panel, path, name, key in (("smoke", test_path, "test_panels.json", "smoke_rows"),
                                   ("ssub", test_path, "test_panels.json", "ssub_rows"),
                                   ("trainp", train_path, "train_panels.json", "trainp_rows")):
        with open(Path(panels) / name, encoding="ascii") as stream:
            rows = json.load(stream)[key]
        rows = rows if panel == "smoke" else sorted(rows)
        table = pq.read_table(path, columns=["data_source", "prompt", "reward_model", "extra_info"])
        items = found[panel] = []
        for row, value in zip(rows, table.take(pa.array(rows, type=pa.int64())).to_pylist()):
            items.append(make_item(panel, row, value["data_source"], value["prompt"],
                                   value["reward_model"]["ground_truth"], (value["extra_info"] or {}).get("index")))
    write_chunk(Path(out_dir) / "items.jsonl", found["ssub"] + found["trainp"])
    write_chunk(Path(out_dir) / "smoke.jsonl", found["smoke"] + found["trainp"][:SMOKE_TRAINP])
    return {panel: len(items) for panel, items in found.items()}


def write_test_items(test_path, out_path, panel="test"):
    """Every row of the test set in file order (row = position), for the evaluations by this module. index as
    work3.dgr_panels.read_parquet_rows reads it, so that the records reproduce the order digest of the panels."""
    import pyarrow.parquet as pq

    table = pq.read_table(test_path, columns=["data_source", "prompt", "reward_model", "extra_info"])
    items = []
    for row, value in enumerate(table.to_pylist()):
        index = (value["extra_info"] or {}).get("index", 0)
        items.append(make_item(panel, row, value["data_source"], value["prompt"],
                               value["reward_model"]["ground_truth"], None if index is None else int(index)))
    write_chunk(Path(out_path), items)
    return {"items": len(items)}


def load_items(path):
    items = read_chunk(path)
    if items is None:
        raise census.CensusError(f"{path} is missing or damaged")
    return items


def verl_rows(items, count):
    """Rows of a parquet file verl reads, whose extra_info.index (verl's group id) is the item position; repeated
    questions with their own index fill the last training batch (they are not read back)."""
    rows = []
    for position in range(count):
        item = items[position % len(items)]
        rows.append({"data_source": item["source"], "prompt": [{"role": "user", "content": item["content"]}],
                     "ability": "fact-reasoning",
                     "reward_model": {"style": "rule", "ground_truth": {"target": item["golds"]}},
                     "extra_info": {"split": "census", "index": position}})
    return rows


def write_parquet(items_path, out_dir):
    """train.parquet (every question, whole batches) and greedy.parquet (S-sub) for the verl route."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    items = load_items(items_path)
    ssub = [item for item in items if item["panel"] == "ssub"]
    count = -(-len(items) // VERL_BATCH) * VERL_BATCH
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(verl_rows(ssub, len(ssub))), str(Path(out_dir) / "greedy.parquet"))
    pq.write_table(pa.Table.from_pylist(verl_rows(items, count)), str(Path(out_dir) / "train.parquet"))
    return {"train_rows": count, "greedy_rows": len(ssub), "steps": count // VERL_BATCH}


# ----------------------------------------------------------------------------- tokenizer

class Codec:
    """The tokenizer calls of Search-R1 (rl_dataset.py, generation.py, main_ppo.py) in one place."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if tokenizer.pad_token_id is None:  # as verl's hf_tokenizer
            tokenizer.pad_token_id, tokenizer.pad_token = tokenizer.eos_token_id, tokenizer.eos_token
        self.pad = tokenizer.pad_token_id

    @classmethod
    def load(cls, model):
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)).check()

    def check(self):
        """What the census relies on, tried on this tokenizer: it pads on the right (generation.py pads the
        observations of a batch and then keeps 500 columns: on the left that would cut them elsewhere), text survives
        encoding and decoding, character ranges belong to the same ids and lie in order, and the answer span decodes
        to the answer."""
        side = getattr(self.tokenizer, "padding_side", "right")
        if side != "right":
            raise census.CensusError(f"the tokenizer pads on the {side}: generation.py would cut the observations "
                                     "at another place than this module")
        turn = "<think> so it is </think> <answer> New York City </answer>"
        text = census.observation(['"Caf\u00e9 Noir"\nOpened in 1998, in New York.', "B\nx y"])[0]
        for sample in (text, turn, "<answer>Rome</answer>"):
            ids, offsets = self.offsets(sample)
            if ids != self.encode(sample) or self.decode(ids) != sample or self.decode_raw(ids) != sample:
                raise census.CensusError(f"the tokenizer does not reproduce {sample!r}")
            if len(offsets) != len(ids) or offsets[-1][1] < len(sample.rstrip()) or any(
                    start > end or end > after for (start, end), (_, after) in zip(offsets, offsets[1:])):
                raise census.CensusError(f"the character ranges of {sample!r} are not in order")
        ids = self.encode(turn)
        span = census.answer_span([[1, ids]], self)
        if span["first"] is None or self.decode(ids[span["first"]:span["last"] + 1]).strip() != "New York City":
            raise census.CensusError(f"the answer span does not decode to the answer: {span}")
        return self

    def strip_pad(self, ids):
        return [token for token in ids if token != self.pad]

    def encode(self, text):
        return self.strip_pad(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def offsets(self, text):
        """Token ids with their character ranges (nothing stripped)."""
        found = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(found["input_ids"]), [tuple(pair) for pair in found["offset_mapping"]]

    def decode(self, ids):
        return self.tokenizer.batch_decode([list(ids)], skip_special_tokens=True)[0]

    def decode_raw(self, ids):
        return self.tokenizer.decode(list(ids))

    def chat(self, content):
        if not self.tokenizer.chat_template:
            return content
        return self.tokenizer.apply_chat_template([{"content": content, "role": "user"}], add_generation_prompt=True,
                                                  tokenize=False)


# ----------------------------------------------------------------------------- retrieval

class Retriever:
    """The first POOL passages of each query. The server answers from a thread pool over one GPU index, and verl only
    ever sends it one request at a time, so the workers take turns through a lock file on the local disk."""

    def __init__(self, url, lock_path, post=None, sleep=time.sleep):
        if post is None:
            from work3.dgr_run import post_json as post
        self.url, self.lock_path, self.post, self.sleep = url, str(lock_path), post, sleep
        self.requests, self.seconds = 0, 0.0

    @contextlib.contextmanager
    def turn(self):
        with open(self.lock_path, "a", encoding="ascii") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _request(self, queries):
        payload = {"queries": queries, "topk": census.POOL, "return_scores": True}
        for attempt in range(1, SEARCH_TRIES + 1):
            try:
                with self.turn():
                    started = time.time()
                    answer = self.post(self.url, payload, SEARCH_TIMEOUT)
                    self.seconds += time.time() - started
                self.requests += 1
                return answer["result"]
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, KeyError) as error:
                if attempt == SEARCH_TRIES:
                    raise
                print(f"search request failed ({type(error).__name__}: {error}), trying again", flush=True)
                self.sleep(SEARCH_PAUSE * attempt)

    def __call__(self, queries):
        out = []
        for start in range(0, len(queries), SEARCH_BATCH):
            part = queries[start:start + SEARCH_BATCH]
            result = self._request(part)
            if len(result) != len(part):
                raise census.CensusError(f"{len(result)} results for {len(part)} queries")
            out += [[(item["document"]["id"], item["document"]["contents"], item["score"]) for item in row]
                    for row in result]
        return out


# ----------------------------------------------------------------------------- sampling

class Engine:
    """vLLM as verl's rollout builds it (vllm_rollout.py), one GPU."""

    def __init__(self, model, options):
        from vllm import LLM, SamplingParams

        self.params = SamplingParams
        self.llm = LLM(model=model, tokenizer=model, dtype="bfloat16", enforce_eager=True, tensor_parallel_size=1,
                       trust_remote_code=False, max_model_len=MAX_MODEL_LEN, seed=0,
                       gpu_memory_utilization=float(options["gpu_memory_utilization"]),
                       max_num_seqs=int(options["max_num_seqs"]),
                       max_num_batched_tokens=int(options["max_num_batched_tokens"]))

    def sampling(self, episode, turn):
        shared = {"n": 1, "max_tokens": census.MAX_NEW, "stop": ["</search>"], "include_stop_str_in_output": True,
                  "top_k": -1}
        if episode.sample == census.GREEDY:
            return self.params(temperature=0.0, top_p=1.0, **shared)
        return self.params(temperature=census.TEMPERATURE, top_p=census.TOP_P, seed=episode.seed(turn), **shared)

    def __call__(self, episodes, turn):
        outputs = self.llm.generate([{"prompt_token_ids": list(episode.context)} for episode in episodes],
                                    [self.sampling(episode, turn) for episode in episodes], use_tqdm=False)
        if len(outputs) != len(episodes):
            raise census.CensusError(f"{len(outputs)} generations for {len(episodes)} requests")
        return [list(output.outputs[0].token_ids) for output in outputs]


def sample_phase(plan):
    items, codec = load_items(plan["items"]), Codec.load(plan["model"])
    search = Retriever(plan["retriever_url"], plan["lock"])
    engine = Engine(plan["model"], plan["engine"])

    def work(chunk):
        episodes = [census.Episode(items[position], sample, codec) for position, sample in chunk["jobs"]]
        return census.run_episodes(episodes, engine, search)
    return work


def evaluate_phase(plan):
    """An evaluation by this module (section 2, v1.2): greedy episodes, one validation record per question, whose
    position is that of the question in the plan's items."""
    items, codec = load_items(plan["items"]), Codec.load(plan["model"])
    search = Retriever(plan["retriever_url"], plan["lock"])
    engine = Engine(plan["model"], plan["engine"])

    def work(chunk):
        if any(sample != census.GREEDY for _, sample in chunk["jobs"]):
            raise census.CensusError("an evaluation decodes greedily")
        episodes = [census.Episode(items[position], sample, codec) for position, sample in chunk["jobs"]]
        records = census.run_episodes(episodes, engine, search)
        return [census.evaluation_row(record, position, items[position]["index"], codec)
                for (position, _), record in zip(chunk["jobs"], records)]
    return work


# ----------------------------------------------------------------------------- the verl route: replay

def recorded_responses(path, key):
    """[(item position, sample, ids, runs, em)] of a run's response file; the samples of a question are numbered in
    file order. key: "pos" (validation, one greedy response per question) or "uid" (training steps)."""
    rows, seen = [], {}
    with open(path, encoding="ascii") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                position = int(record[key])
                number = seen[position] = seen.get(position, -1) + 1
                rows.append((position, census.GREEDY if key == "pos" else number, record["ids"], record["runs"],
                             int(record["score"] >= 0.5)))
    return rows


def replay_phase(plan):
    items, codec = load_items(plan["items"]), Codec.load(plan["model"])
    search = Retriever(plan["retriever_url"], plan["lock"])
    rows = {}
    for path, key in ((plan["greedy"], "pos"), (plan["sampled"], "uid")):
        for row in recorded_responses(path, key):
            rows[(row[0], row[1])] = row

    def work(chunk):
        records, facts = census.rebuild_records([rows[tuple(job)] for job in chunk["jobs"]], items, codec, search)
        print(json.dumps(dict(facts, event="replay", chunk=chunk["name"]), sort_keys=True), flush=True)
        return records
    return work


# ----------------------------------------------------------------------------- scoring

class Scorer:
    """The policy in fp32 (4.5, 7.2). Rows are padded on the right; only the output positions asked for go through
    the output layer."""

    def __init__(self, model, cap):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch, self.cap = torch, int(cap)
        self.model = AutoModelForCausalLM.from_pretrained(model, local_files_only=True, torch_dtype=torch.float32,
                                                          attn_implementation="sdpa").to("cuda").eval()
        kinds = {str(parameter.dtype) for parameter in self.model.parameters()}
        if kinds != {"torch.float32"}:
            raise RuntimeError(f"scoring needs fp32 weights, found {sorted(kinds)}")

    def _logits(self, sequences, counts):
        """Per sequence the logits (count x vocabulary, fp32) at its last `count` positions."""
        torch = self.torch
        width = max(map(len, sequences))
        ids = torch.zeros((len(sequences), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            mask[row, :len(sequence)] = 1
        hidden = self.model.model(input_ids=ids.to("cuda"), attention_mask=mask.to("cuda"),
                                  use_cache=False).last_hidden_state
        for row, (sequence, count) in enumerate(zip(sequences, counts)):
            yield self.model.lm_head(hidden[row, len(sequence) - count:len(sequence)]).float()

    def logprobs(self, rows):
        """Log-probabilities of the last `count` tokens of each (ids, count)."""
        out = [None] * len(rows)
        with self.torch.inference_mode():
            for batch in length_batches([len(ids) - 1 for ids, _ in rows], self.cap):
                logits = self._logits([rows[k][0][:-1] for k in batch], [rows[k][1] for k in batch])
                for k, values in zip(batch, logits):
                    ids, count = rows[k]
                    out[k] = target_logprobs(self.torch, values, ids[-count:])
        return out

    def next_token(self, rows):
        """Rank (1 + tokens with a larger logit) of every candidate after each context, and the top five tokens."""
        out = [None] * len(rows)
        with self.torch.inference_mode():
            for batch in length_batches([len(ids) for ids, _ in rows], self.cap):
                for k, values in zip(batch, self._logits([rows[k][0] for k in batch], [1] * len(batch))):
                    out[k] = token_ranks(self.torch, values[0], rows[k][1])
        return out


def target_logprobs(torch, logits, targets):
    index = torch.tensor(targets, dtype=torch.long, device=logits.device).unsqueeze(-1)
    return torch.log_softmax(logits, dim=-1).gather(-1, index).squeeze(-1).tolist()


def token_ranks(torch, logits, candidates):
    ranks = {token: int((logits > logits[token]).sum().item()) + 1 for token in candidates}
    return ranks, torch.topk(logits, min(5, logits.shape[-1])).indices.tolist()


def length_batches(lengths, cap):
    """Positions in batches of similar length whose padded size stays within `cap` tokens (one row at least)."""
    batches, batch, width = [], [], 0
    for position in sorted(range(len(lengths)), key=lambda k: -lengths[k]):
        if batch and width * (len(batch) + 1) > cap:
            batches.append(batch)
            batch = []
        if not batch:
            width = lengths[position]
        batch.append(position)
    return batches + [batch] if batch else batches


def score_phase(plan):
    items = {(item["panel"], item["row"]): item for item in load_items(plan["items"])}
    codec, scorer = Codec.load(plan["model"]), Scorer(plan["model"], plan["score_tokens"])

    def work(chunk):
        records = read_chunk(chunk["source"])
        if records is None:
            raise census.CensusError(f"{chunk['source']} is missing or damaged")
        return census.score_records(records, items, codec, scorer)
    return work


# ----------------------------------------------------------------------------- one worker process

PHASES = {"sample": sample_phase, "evaluate": evaluate_phase, "replay": replay_phase, "score": score_phase}


def worker(plan_path, rank, phases=PHASES, sleep=time.sleep):
    with open(plan_path, encoding="ascii") as stream:
        plan = json.load(stream)
    sleep(START_STAGGER * rank)  # the engines pick free ports one after another
    chunks, claims = Path(plan["chunks_dir"]), Path(plan["claims_dir"])
    todo = [chunk for chunk in plan["chunks"] if read_chunk(chunks / (chunk["name"] + ".jsonl")) is None]
    work = None
    for chunk in todo:
        if not claim(claims, chunk["name"]):
            continue
        if work is None:
            work = phases[plan["phase"]](plan)
        started = time.time()
        rows = work(chunk)
        write_chunk(chunks / (chunk["name"] + ".jsonl"), rows)
        print(json.dumps({"event": "chunk", "phase": plan["phase"], "chunk": chunk["name"], "rows": len(rows),
                          "seconds": round(time.time() - started, 1)}, sort_keys=True), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="work3.dgr_census_gpu", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, options in (("items", ("--test", "--train", "--panels", "--out")), ("parquet", ("--items", "--out")),
                          ("testset", ("--test", "--out")), ("worker", ("--plan",))):
        command = commands.add_parser(name)
        for option in options:
            command.add_argument(option, required=True)
        if name == "worker":
            command.add_argument("--rank", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "items":
        print(json.dumps({"items": write_items(args.test, args.train, args.panels, args.out)}))
        return 0
    if args.command == "parquet":
        print(json.dumps(write_parquet(args.items, args.out)))
        return 0
    if args.command == "testset":
        print(json.dumps(write_test_items(args.test, args.out)))
        return 0
    try:
        code = worker(args.plan, args.rank)
    except BaseException:  # reported in the worker's log; the exit code stops the phase
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # an engine may hang in its destructors; every finished chunk is already on disk


if __name__ == "__main__":
    sys.exit(main())
