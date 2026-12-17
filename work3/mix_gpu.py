"""mixread_v2: everything that needs torch, transformers or numpy (protocol sections 2.4, 2.6, 2.8-2.10, 2.13).

One job per operating-system process, started by the orchestrator as `python -m work3.mix_gpu job --plan P` with
one visible GPU and its memory share (0.92 / k of the card, set before the first allocation). Job kinds:
  retrieve   2.4: the first 12 passages of every question by exact inner product (reach_gpu's searcher over the
             stored e5 shards) and the normalised query vectors
  score      s(question, answer, pack) for (prompt, target) pairs
  decode     batched greedy answers (the program's own decoder: model forwards with a key-value cache, no engine)
  v5         2.11 V5: batched against one-by-one decoding and scoring
  train      2.8, 2.9: one arm under one seed, the LoRA written as float32
  cap        2.13 F1: the capacity probe of one slot (the slots of one k start every candidate together)
  rehearse   2.13: the full-load rehearsal of one slot
The CPU helpers (passage visible parts, prompt tokenisation, the nearest neighbours of 2.6) run in the orchestrator's
process. torch, transformers, safetensors and numpy are imported inside functions only.

Precision (revision r1): training runs the frozen bfloat16 base under bfloat16 autocast (2.9). Scoring, decoding, V5
and the evaluation side of the capacity probe and the rehearsal run the same weights upcast exactly to float32,
without autocast and without TF32: in bfloat16 the output of a row depended on the shape of its batch (other kernels
and reduction orders, rounded to bfloat16 logits) by more than V5 allows.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from work3 import mix_core, mix_text

ENCODE_BUDGET = 262144
SEARCH_CAND = 64
STATUS_EVERY = 10
TOKENS_EVERY = 1.0


# ----------------------------------------------------------------------------- small file helpers

def read_plan(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=True), encoding="ascii")
    os.replace(temporary, path)


class TokenLog:
    """Non-padded tokens with their time stamps (F2's throughput), appended at most once a second."""

    def __init__(self, path):
        self.path, self.pending, self.last = Path(path), 0, time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, count):
        self.pending += count
        now = time.time()
        if now - self.last >= TOKENS_EVERY:
            self.flush(now)

    def flush(self, now=None):
        if not self.pending:
            return
        now = now or time.time()
        with open(self.path, "a", encoding="ascii") as stream:
            stream.write(json.dumps([round(now, 3), self.pending]) + "\n")
        self.pending, self.last = 0, now


# ----------------------------------------------------------------------------- the prompt store

class Store:
    """The pre-tokenised prompts and targets of prep (ids.bin, int32, and index.jsonl), memory-mapped."""

    def __init__(self, directory):
        import numpy as np

        directory = Path(directory)
        self.ids = np.memmap(directory / "ids.bin", dtype="<i4", mode="r")
        self.index = {}
        for line in (directory / "index.jsonl").read_text(encoding="utf-8").split("\n"):
            if line:
                row = json.loads(line)
                self.index[row["key"]] = (row["offset"], row["length"], row.get("sha256"))

    def get(self, key):
        offset, length, _ = self.index[key]
        return self.ids[offset:offset + length].tolist()

    def length(self, key):
        return self.index[key][1]

    def sha(self, key):
        return self.index[key][2]


# ----------------------------------------------------------------------------- CPU helpers (prep)

def load_tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)


def visible_parts(contents, tokenizer, batch=8192):
    """{doc: (title, cut body)} of 2.4 for {doc: corpus contents}: the bodies encoded in batches without special
    tokens, the first 160 tokens decoded (no clean-up of spaces), a trailing U+FFFD removed."""
    from work3.answer_prior_text import split_contents

    docs = sorted(contents)
    out = {}
    for start in range(0, len(docs), batch):
        part = docs[start:start + batch]
        split = [split_contents(contents[doc]) for doc in part]
        encoded = tokenizer([body for _title, body in split], add_special_tokens=False)["input_ids"]
        decoded = tokenizer.batch_decode([ids[:mix_text.VISIBLE_TOKENS] for ids in encoded],
                                         skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for doc, (title, _body), text in zip(part, split, decoded):
            out[doc] = (title or None, text.rstrip(mix_text.REPLACEMENT))
    return out


def encode_many(tokenizer, texts, batch=4096):
    out = []
    for start in range(0, len(texts), batch):
        out += tokenizer(texts[start:start + batch], add_special_tokens=False)["input_ids"]
    return out


def tokenizer_facts(model):
    """preflight: each ChatML special symbol is one token; the tokenizer's own chat template against 2.4's string
    (recorded only)."""
    tokenizer = load_tokenizer(model)
    single = {}
    for symbol in mix_text.SPECIAL:
        ids = tokenizer(symbol, add_special_tokens=False)["input_ids"]
        single[symbol] = {"ids": ids, "single": len(ids) == 1}
    parts = [("Title", "Body text.")] * 6
    mine = mix_text.chat_prompt(parts, "What is it?")
    try:
        theirs = tokenizer.apply_chat_template(mix_text.messages(parts, "What is it?"), tokenize=False,
                                               add_generation_prompt=True)
        template = {"same": theirs == mine, "length": len(theirs)}
    except Exception as error:  # recorded only
        template = {"same": None, "error": f"{type(error).__name__}: {error}"[:300]}
    return {"special_tokens": single, "chat_template": template,
            "ok": all(value["single"] for value in single.values())}


def neighbors(keys, vectors, count, block=4096):
    """2.6, step 2 with numpy (float64 inner products of the float32 vectors): for every key the `count` other keys
    of largest inner product, ties by key (mix_core.neighbors_exact is the reference)."""
    import numpy as np

    data = np.asarray(vectors, dtype=np.float64)
    order_keys = np.array(keys)
    out = {}
    for start in range(0, len(keys), block):
        scores = data[start:start + block] @ data.T
        for row in range(scores.shape[0]):
            index = start + row
            values = scores[row]
            values[index] = -np.inf
            take = min(count, len(keys) - 1)
            if take <= 0:
                out[keys[index]] = []
                continue
            kth = -np.partition(-values, take - 1)[take - 1]
            candidates = np.nonzero(values >= kth)[0]
            ranked = sorted(candidates.tolist(), key=lambda j: (-values[j], order_keys[j]))
            out[keys[index]] = [keys[j] for j in ranked[:take]]
    return out


# ----------------------------------------------------------------------------- retrieval (2.4)

def searcher(plan):
    """reach_gpu's ReachSearcher (the same exact float32 inner products, pools by (-score, document id)) whose
    encoder also hands back the normalised query vectors."""
    from work3 import reach_gpu
    from work3.answer_prior_encode import Encoder

    base = reach_gpu.searcher_class()
    search = {"cand": SEARCH_CAND, "doc_block": plan["doc_block"], "query_block": plan["query_block"],
              "encode_budget": plan.get("encode_budget", ENCODE_BUDGET)}
    found = base(search, plan["e5"], plan["shards"], plan["expected_manifest"])

    class Capture:
        def __init__(self, inner):
            self.inner, self.vectors = inner, {}

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def encode(self, texts, **options):
            out = self.inner.encode(texts, **options)
            for text, row in zip(texts, out.float().cpu().numpy()):
                self.vectors[text] = row
            return out

    found.encoder = Capture(Encoder("e5", found.e5_path, dtype="float16", max_tokens=256))
    return found


def job_retrieve(plan):
    """plan: queries file (jsonl {item, question}), out (jsonl with a footer) and vectors (.npy, rows in order)."""
    import numpy as np

    from work3.mv_core import json_lines, write_chunk

    rows = json_lines(Path(plan["queries"]).read_text(encoding="utf-8"))
    search = searcher(plan)
    texts = list(dict.fromkeys(row["question"] for row in rows))
    pools = search.pools(texts)
    top = plan["top"]
    out, vectors = [], []
    for row in rows:
        pool, tie = pools[row["question"]]
        out.append({"item": row["item"], "docs": [[int(doc), float(score)] for doc, score in pool[:top]],
                    "tie": bool(tie)})
        vectors.append(search.encoder.vectors[row["question"]])
    matrix = np.asarray(vectors, dtype=np.float32)
    path = Path(plan["vectors"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".tmp"), "wb") as stream:
        np.save(stream, matrix)
    os.replace(path.with_name(path.name + ".tmp"), path)
    write_chunk(Path(plan["out"]), out)
    return {"queries": len(rows), "fallbacks": len(search.fallbacks)}


# ----------------------------------------------------------------------------- the model and its LoRA (2.9)

def setup(plan):
    """torch with the plan's memory share of the one visible card (before any allocation)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fraction = plan.get("memory_fraction")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction), 0)
    return torch


def load_model(plan, evaluate=False):
    """The frozen base in bfloat16 (2.9). evaluate: the same weights upcast exactly to float32 (converted one tensor
    at a time on the card), for scoring and decoding without autocast (revision r1)."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(plan["model"], local_files_only=True, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda")
    if evaluate:
        model.float()
    model.requires_grad_(False)
    model.config.use_cache = False
    return model


def require_float32(model):
    """Scoring and decoding run on the float32 evaluation model only (revision r1; V5)."""
    dtype = model.get_input_embeddings().weight.dtype
    if str(dtype) != "torch.float32":
        raise RuntimeError(f"scoring and decoding need the float32 evaluation model, found {dtype}")


def attach(model, seed, rank=mix_core.LORA_RANK, alpha=mix_core.LORA_ALPHA):
    """Wrap q, k, v, o, gate, up and down of every decoder layer, in layer order, after seeding torch with the
    job's LoRA seed (the same seed gives every arm the same A); reach_train's LoRA class (A by kaiming_uniform_ with
    a = sqrt(5), B zero, float32)."""
    import torch

    from work3 import reach_train

    cls = reach_train.lora_class()
    torch.manual_seed(seed)
    wrapped = []
    for index, layer in enumerate(model.model.layers):
        for owner_name, names in (("self_attn", mix_core.LORA_TARGETS[:4]), ("mlp", mix_core.LORA_TARGETS[4:])):
            owner = getattr(layer, owner_name)
            for name in names:
                module = cls(getattr(owner, name), rank, alpha)
                setattr(owner, name, module)
                wrapped.append((f"model.layers.{index}.{owner_name}.{name}", module))
    return wrapped


def save_lora(wrapped, path):
    from safetensors.torch import save_file

    tensors = {}
    for name, module in wrapped:
        tensors[f"{name}.lora_A"] = module.A.detach().float().cpu().contiguous()
        tensors[f"{name}.lora_B"] = module.B.detach().float().cpu().contiguous()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path.with_name(path.name + ".tmp")), metadata={
        "protocol": mix_core.PROTOCOL, "rank": str(mix_core.LORA_RANK), "alpha": str(mix_core.LORA_ALPHA)})
    os.replace(path.with_name(path.name + ".tmp"), path)


def load_lora(model, path):
    """Attach the saved LoRA (float32, not merged into the frozen base)."""
    import torch
    from safetensors.torch import load_file

    wrapped = attach(model, 0)
    tensors = load_file(str(path))
    with torch.no_grad():
        for name, module in wrapped:
            module.A.copy_(tensors[f"{name}.lora_A"].to(module.A.device))
            module.B.copy_(tensors[f"{name}.lora_B"].to(module.B.device))
    if len(tensors) != 2 * len(wrapped):
        raise ValueError(f"{path}: {len(tensors)} tensors for {len(wrapped)} wrapped modules")
    for _, module in wrapped:
        module.A.requires_grad_(False)
        module.B.requires_grad_(False)
    return wrapped


# ----------------------------------------------------------------------------- scoring (2.8)

def pass_scores(model, rows, pad_id):
    """s of every row [(prompt ids + target ids, number of target tokens)] in one forward (mix_core.score_layout:
    right padding without an attention mask), the output layer at the target positions only, the mean
    log-probability of each row's target tokens (float32). The caller sets the precision: bfloat16 autocast in
    training, the float32 evaluation model in scoring."""
    import torch

    device = "cuda"
    layout, picks, counts = mix_core.score_layout(rows, pad_id)
    tokens = torch.tensor(layout, dtype=torch.long, device=device)
    rows_t = torch.tensor([row for row, _ in picks], dtype=torch.long, device=device)
    cols_t = torch.tensor([column for _, column in picks], dtype=torch.long, device=device)
    hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[rows_t, cols_t - 1]).float()
    picked = torch.log_softmax(logits, dim=-1).gather(1, tokens[rows_t, cols_t].unsqueeze(1)).squeeze(1)
    totals = torch.zeros(len(rows), dtype=torch.float32, device=device).index_add(0, rows_t, picked)
    return totals / torch.tensor(counts, dtype=torch.float32, device=device)


def length_batches(lengths, cap, extra=0):
    """Index batches by length (shortest first) under `cap` padded tokens: (longest + extra) x rows <= cap, at least
    one row (2.13's batch token cap; extra = the 64 new tokens of decoding)."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batches, current, longest = [], [], 0
    for index in order:
        size = lengths[index]
        if current and (max(longest, size) + extra) * (len(current) + 1) > cap:
            batches.append(current)
            current, longest = [], 0
        current.append(index)
        longest = max(longest, size)
    if current:
        batches.append(current)
    return batches


def score_many(model, sequences, cap, pad_id, log=None, fallbacks=None):
    """s for [(ids, target count)] in length-sorted batches under `cap` on the float32 evaluation model (no
    autocast); an out-of-memory batch is redone with half the cap (recorded)."""
    import torch

    require_float32(model)
    out = [None] * len(sequences)
    pending = [length_batches([len(ids) for ids, _ in sequences], cap)]
    current_cap = cap
    while pending:
        batches = pending.pop()
        for position, batch in enumerate(batches):
            failed = None
            try:
                with torch.inference_mode():
                    values = pass_scores(model, [sequences[index] for index in batch], pad_id).tolist()
            except torch.cuda.OutOfMemoryError as error:
                failed = str(error)[:200]
            if failed is not None:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    raise RuntimeError(f"out of memory scoring one sequence: {failed}")
                current_cap = max(1, current_cap // 2)
                if fallbacks is not None:
                    fallbacks.append({"cap": current_cap, "rows": len(batch)})
                lengths = [len(sequences[index][0]) for index in batch]
                again = [[batch[i] for i in sub] for sub in length_batches(lengths, current_cap)]
                pending.append(batches[position + 1:])
                pending.append(again)
                break
            for index, value in zip(batch, values):
                out[index] = value
            if log is not None:
                log.add(sum(len(sequences[index][0]) for index in batch))
    return out


# ----------------------------------------------------------------------------- greedy decoding (2.10)

def greedy_batch(model, prompts, stop_id, pad_id, max_new=mix_core.MAX_NEW_TOKENS):
    """Batched greedy decoding with a key-value cache: left padding, mask and positions of mix_core.decode_layout,
    the output layer on the last position only; each row stops at <|im_end|> (at most 64 new tokens). Returns ([new
    ids without the stop token], generated token count)."""
    import torch

    n = len(prompts)
    layout, mask_rows, position_rows = mix_core.decode_layout(prompts, pad_id)
    tokens = torch.tensor(layout, dtype=torch.long, device="cuda")
    mask = torch.tensor(mask_rows, dtype=torch.long, device="cuda")
    positions = torch.tensor(position_rows, dtype=torch.long, device="cuda")
    out = model.model(input_ids=tokens, attention_mask=mask, position_ids=positions, use_cache=True)
    cache = out.past_key_values
    logits = model.lm_head(out.last_hidden_state[:, -1]).float()
    done = torch.zeros(n, dtype=torch.bool, device="cuda")
    generated = [[] for _ in range(n)]
    last = positions[:, -1]
    made = 0
    for step in range(max_new):
        nxt = logits.argmax(dim=-1)
        made += mix_core.greedy_collect(nxt.tolist(), done.tolist(), stop_id, generated)
        done = done | (nxt == stop_id)
        if bool(done.all()) or step == max_new - 1:
            break
        feed = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        mask = torch.cat([mask, torch.ones((n, 1), dtype=mask.dtype, device="cuda")], dim=1)
        last = last + 1
        out = model.model(input_ids=feed.unsqueeze(1), attention_mask=mask, position_ids=last.unsqueeze(1),
                          past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()
    return generated, made


def decode_many(model, tokenizer, prompts, cap, stop_id, pad_id, log=None, fallbacks=None):
    """Predictions (2.10) for prompt id lists, in length-sorted batches under `cap` padded tokens (prompt + 64 new
    tokens), on the float32 evaluation model (no autocast); an out-of-memory batch is redone with half the cap.
    Returns [(prediction, generated tokens)]."""
    import torch

    require_float32(model)
    out = [None] * len(prompts)
    pending = [length_batches([len(ids) for ids in prompts], cap, mix_core.MAX_NEW_TOKENS)]
    current_cap = cap
    while pending:
        batches = pending.pop()
        for position, batch in enumerate(batches):
            failed = None
            try:
                with torch.inference_mode():
                    ids, made = greedy_batch(model, [prompts[index] for index in batch], stop_id, pad_id)
            except torch.cuda.OutOfMemoryError as error:
                failed = str(error)[:200]
            if failed is not None:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    raise RuntimeError(f"out of memory decoding one prompt: {failed}")
                current_cap = max(1, current_cap // 2)
                if fallbacks is not None:
                    fallbacks.append({"cap": current_cap, "rows": len(batch)})
                lengths = [len(prompts[index]) for index in batch]
                again = [[batch[i] for i in sub] for sub in length_batches(lengths, current_cap,
                                                                           mix_core.MAX_NEW_TOKENS)]
                pending.append(batches[position + 1:])
                pending.append(again)
                break
            texts = tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for index, text, row in zip(batch, texts, ids):
                out[index] = (mix_text.prediction(text), len(row))
            if log is not None:
                log.add(sum(len(prompts[index]) for index in batch) + made)
    return out


def special_ids(tokenizer):
    stop = tokenizer.convert_tokens_to_ids(mix_text.IM_END)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return stop, pad


# ----------------------------------------------------------------------------- jobs: score, decode, v5

def model_for(plan):
    """The float32 evaluation model (revision r1) with the plan's LoRA, if any."""
    torch = setup(plan)
    model = load_model(plan, evaluate=True)
    wrapped = load_lora(model, plan["lora"]) if plan.get("lora") else None
    model.eval()
    return torch, model, wrapped


def job_score(plan):
    """plan: rows [[prompt key, target key]], out (jsonl): one {"p", "t", "s"} per row."""
    from work3.mv_core import write_chunk

    _torch, model, _ = model_for(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    _stop, pad = special_ids(tokenizer)
    rows = plan["rows"]
    sequences = [(store.get(p) + store.get(t), store.length(t)) for p, t in rows]
    fallbacks = []
    values = score_many(model, sequences, plan["cap"], pad, TokenLog(plan["tokens"]), fallbacks)
    write_chunk(Path(plan["out"]), [{"p": p, "t": t, "s": value} for (p, t), value in zip(rows, values)])
    return {"rows": len(rows), "fallbacks": fallbacks}


def job_decode(plan):
    """plan: prompts [prompt key], out (jsonl): one {"p", "pred", "gen", "sha"} per prompt."""
    from work3.mv_core import write_chunk

    _torch, model, _ = model_for(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    stop, pad = special_ids(tokenizer)
    keys = plan["prompts"]
    log = TokenLog(plan["tokens"])
    fallbacks = []
    found = decode_many(model, tokenizer, [store.get(key) for key in keys], plan["cap"], stop, pad, log, fallbacks)
    log.flush()
    write_chunk(Path(plan["out"]), [{"p": key, "pred": pred, "gen": gen, "sha": store.sha(key)}
                                    for key, (pred, gen) in zip(keys, found)])
    return {"prompts": len(keys), "fallbacks": fallbacks}


def job_v5(plan):
    """V5 on the initial model: the predictions and s values of `prompts` / `rows` batched under the plan's cap and
    one by one."""
    _torch, model, _ = model_for(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    stop, pad = special_ids(tokenizer)
    prompts = [store.get(key) for key in plan["prompts"]]
    batched = decode_many(model, tokenizer, prompts, plan["cap"], stop, pad)
    single = [decode_many(model, tokenizer, [ids], 1 << 40, stop, pad)[0] for ids in prompts]
    sequences = [(store.get(p) + store.get(t), store.length(t)) for p, t in plan["rows"]]
    s_batched = score_many(model, sequences, plan["cap"], pad)
    s_single = [score_many(model, [sequence], 1 << 40, pad)[0] for sequence in sequences]
    result = {"prompts": plan["prompts"], "batched": [pred for pred, _ in batched],
              "single": [pred for pred, _ in single], "rows": plan["rows"], "s_batched": s_batched,
              "s_single": s_single, "revision": mix_core.REVISION,
              "dtype": str(model.get_input_embeddings().weight.dtype)}
    write_json_atomic(plan["out"], result)
    return {"prompts": len(prompts), "rows": len(sequences)}


# ----------------------------------------------------------------------------- training (2.8, 2.9)

def job_inputs(plan):
    """The stage data of a training job from prep's files (pairs, U, RAFT questions, targets)."""
    from work3.mv_core import json_lines

    data = json.loads(Path(plan["data"]).read_text(encoding="utf-8"))
    targets = {}
    if plan.get("targets"):
        for row in json_lines(Path(plan["targets"]).read_text(encoding="utf-8")):
            targets[row["item"]] = row["t"]
    return data, targets


def update_passes(spec, store, cap):
    """The forward passes of one update: units of (lengths, payload); a group's four mixed-pack sequences are one
    unit (mix_core.plan_passes)."""
    units = []
    for p, t in spec["single"]:
        units.append(([store.length(p) + store.length(t)], ("single", (p, t))))
    for index, group in enumerate(spec["groups"]):
        cells = [cell for row in group["S"] for cell in row]
        units.append(([store.length(p) + store.length(t) for p, t in cells], ("group", index)))
    return mix_core.plan_passes(units, cap)


class TorchOps:
    @staticmethod
    def relu(x):
        import torch

        return torch.relu(x) if hasattr(x, "dim") else max(x, 0.0)

    @staticmethod
    def maximum(a, b):
        import torch

        return torch.maximum(a, b)

    @staticmethod
    def logaddexp(a, b):
        import torch

        return torch.logaddexp(a, b)


def run_update(model, spec, store, cap, pad_id, arm, log):
    """One update: every pass forward and backward (gradients accumulate); returns the loss parts as floats."""
    import torch

    n_ce, n_groups = spec["n_ce"], spec["n_groups"]
    ce_weight = 1.0 / n_ce
    term_weight = mix_core.TERM_WEIGHT / n_groups if n_groups else 0.0
    total_ce = total_term = 0.0
    active = 0
    for units in update_passes(spec, store, cap):
        rows, singles, groups = [], [], []
        for kind, payload in units:
            if kind == "single":
                p, t = payload
                singles.append(len(rows))
                rows.append((store.get(p) + store.get(t), store.length(t)))
            else:
                group = spec["groups"][payload]
                start = len(rows)
                for p, t in [cell for row in group["S"] for cell in row]:
                    rows.append((store.get(p) + store.get(t), store.length(t)))
                groups.append((start, group))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = pass_scores(model, rows, pad_id)
        loss = s.new_zeros(())
        if singles:
            ce = -s[torch.tensor(singles, device=s.device)].sum() * ce_weight
            loss = loss + ce
            total_ce += float(ce.detach())
        for start, group in groups:
            matrix = [[s[start], s[start + 1]], [s[start + 2], s[start + 3]]]
            ce = -(matrix[0][0] + matrix[1][1]) * ce_weight
            loss = loss + ce
            total_ce += float(ce.detach())
            if arm in mix_core.TERM_ARMS:
                term = mix_core.pair_term(arm, matrix, group["t"], TorchOps)
                value = float(term.detach())
                active += int(value > 0)
                loss = loss + term * term_weight
                total_term += value * term_weight
        loss.backward()
        log.add(sum(len(ids) for ids, _ in rows))
    return {"loss": total_ce + total_term, "ce": total_ce, "term": total_term,
            "active": (active / n_groups) if n_groups else None}


def check_logprobs(model, wrapped, plan, store, pad_id):
    """V6: s of the V5 questions (natural pack, own target) with the LoRA on and off."""
    import torch

    rows = [(store.get(p) + store.get(t), store.length(t)) for p, t in plan["check_rows"]]
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        on = pass_scores(model, rows, pad_id).tolist() if rows else []
        for _, module in wrapped:
            module.enabled = False
        off = pass_scores(model, rows, pad_id).tolist() if rows else []
        for _, module in wrapped:
            module.enabled = True
    return on, off


def job_train(plan):
    """One arm under one seed: the updates of mix_core.job_updates, AdamW (lr 1e-4, betas 0.9/0.999, no weight
    decay), warm-up and cosine (mix_core.lr_at), the global gradient norm clipped to 1.0, the last model kept; an
    out-of-memory update is redone with half the pass cap (recorded, the update keeps its sequences)."""
    torch = setup(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    _stop, pad = special_ids(tokenizer)
    data, targets = job_inputs(plan)
    sizes = mix_core.Sizes(**plan["sizes"])
    model = load_model(plan)
    wrapped = attach(model, plan["lora_seed"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for _, module in wrapped for p in (module.A, module.B)]
    optimizer = torch.optim.AdamW(params, lr=mix_core.PEAK_LR, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
    total = mix_core.update_count(plan["arm"], plan["stage"], sizes)
    raft = set(data.get("raft", []))
    has_target = set(data.get("has_target", []))
    out = Path(plan["out"])
    log = TokenLog(plan["tokens"])
    history, fallbacks, started = [], [], time.time()
    updates = mix_core.job_updates(plan["arm"], plan["seed"], plan["stage"], data["pairs"], data["u"], raft, targets,
                                   sizes, has_target=lambda item: item in has_target)
    for step, spec in enumerate(updates, 1):
        rate = mix_core.lr_at(step, total)
        for group in optimizer.param_groups:
            group["lr"] = rate
        cap = plan["cap"]
        while True:
            optimizer.zero_grad(set_to_none=True)
            failed = None
            try:
                parts = run_update(model, spec, store, cap, pad, plan["arm"], log)
            except torch.cuda.OutOfMemoryError as error:
                failed = str(error)[:200]
            if failed is None:
                break
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if cap <= 1:
                raise RuntimeError(f"out of memory at update {step} with the smallest cap: {failed}")
            cap = max(1, cap // 2)
            fallbacks.append({"update": step, "cap": cap})
        norm = float(torch.nn.utils.clip_grad_norm_(params, mix_core.CLIP_NORM))
        optimizer.step()
        history.append({"update": step, "lr": rate, "grad_norm": norm, **parts})
        if step % STATUS_EVERY == 0 or step == total:
            write_json_atomic(out / "progress.json", {"arm": plan["arm"], "seed": plan["seed"], "update": step,
                                                      "updates": total, "loss": parts["loss"],
                                                      "utc": int(time.time())})
    log.flush()
    on, off = check_logprobs(model, wrapped, plan, store, pad)
    save_lora(wrapped, out / "lora.safetensors")
    losses = [row["loss"] for row in history]
    result = {"arm": plan["arm"], "seed": plan["seed"], "stage": plan["stage"], "updates": len(history),
              "planned": total, "losses": losses, "ce": [row["ce"] for row in history],
              "term": [row["term"] for row in history], "active": [row["active"] for row in history],
              "grad_norm": [row["grad_norm"] for row in history], "check_on": on, "check_off": off,
              "check_differs": on != off, "cap": plan["cap"], "fallbacks": fallbacks,
              "seconds": round(time.time() - started, 1), "v6_window": sizes.v6_window,
              "lora_sha256": sha256_path(out / "lora.safetensors")}
    with open(out / "train_log.jsonl", "w", encoding="ascii") as stream:
        for row in history:
            stream.write(json.dumps(row) + "\n")
    write_json_atomic(out / "result.json", result)
    return {"updates": len(history)}


def sha256_path(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- capacity (2.13 F1) and rehearsal

class Barrier:
    """The slots of one capacity launch meet before every step: each writes <step>-<rank>.json with its result and
    waits until every slot's file is there (the orchestrator stops all of them when one exits with an error)."""

    def __init__(self, directory, rank, size):
        self.directory, self.rank, self.size = Path(directory), rank, size
        self.directory.mkdir(parents=True, exist_ok=True)

    def meet(self, step, payload):
        write_json_atomic(self.directory / f"{step}-{self.rank}.json", payload)
        while True:
            found = [self.directory / f"{step}-{rank}.json" for rank in range(self.size)]
            if all(path.is_file() for path in found):
                return [json.loads(path.read_text(encoding="ascii")) for path in found]
            time.sleep(0.2)


def probe_sequences(plan, store):
    """2.13: the real prompts of PTRAIN and U with the fixed target "N/A" (its ids and the stop token)."""
    target = store.get("tgt|__NA__")
    return [(store.get(key) + target, len(target)) for key in plan["probe_prompts"]]


def probe_passes(sequences, cap, start):
    """Consecutive sequences (cycled from `start`) up to `cap` padded tokens per pass."""
    rows, longest, index = [], 0, start
    while True:
        ids, count = sequences[index % len(sequences)]
        top = max(longest, len(ids))
        if rows and top * (len(rows) + 1) > cap:
            return rows, index
        rows.append((ids, count))
        longest = top
        index += 1
        if len(rows) >= len(sequences):
            return rows, index


def train_probe(model, sequences, cap, pad_id, passes, optimizer=None, params=None, log=None, until=None):
    """`passes` forward and backward passes (or, with `until`, as many as fit before that time) of plain CE on the
    probe sequences; returns (non-padded tokens, seconds, out of memory)."""
    import torch

    torch.cuda.synchronize()
    started, tokens, position, done, oom = time.time(), 0, 0, 0, False
    try:
        while (until is None and done < passes) or (until is not None and time.time() < until):
            rows, position = probe_passes(sequences, cap, position)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = pass_scores(model, rows, pad_id)
            (-s.mean()).backward()
            s = None
            if optimizer is not None:
                torch.nn.utils.clip_grad_norm_(params, mix_core.CLIP_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            count = sum(len(ids) for ids, _ in rows)
            tokens += count
            done += 1
            if log is not None:
                log.add(count)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        oom = True
    seconds = time.time() - started
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None
    if oom:
        torch.cuda.empty_cache()
    return tokens, seconds, oom


def eval_probe(model, tokenizer, prompts, cap, stop, pad, batches, log=None, until=None):
    """Greedy decoding of `batches` full batches under `cap` (or until `until`) on the float32 evaluation model, as
    the evaluation jobs decode; (tokens, seconds, out of memory)."""
    import torch

    require_float32(model)
    torch.cuda.synchronize()
    started, tokens, position, done, oom = time.time(), 0, 0, 0, False
    try:
        while (until is None and done < batches) or (until is not None and time.time() < until):
            rows, longest = [], 0
            while True:
                ids = prompts[position % len(prompts)]
                if rows and (max(longest, len(ids)) + mix_core.MAX_NEW_TOKENS) * (len(rows) + 1) > cap:
                    break
                rows.append(ids)
                longest = max(longest, len(ids))
                position += 1
                if len(rows) >= len(prompts):
                    break
            with torch.inference_mode():
                _ids, made = greedy_batch(model, rows, stop, pad)
            count = sum(len(ids) for ids in rows) + made
            tokens += count
            done += 1
            if log is not None:
                log.add(count)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        oom = True
    seconds = time.time() - started
    if oom:
        torch.cuda.empty_cache()
    return tokens, seconds, oom


def job_cap(plan):
    """One slot of a capacity launch (one k): the training candidates in increasing order, then the fine pass, then
    the evaluation candidates; every candidate starts together on all slots (Barrier) and a candidate that runs out
    of memory on any slot is an overflow (no larger candidate of this k is measured)."""
    torch = setup(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    stop, pad = special_ids(tokenizer)
    model = load_model(plan)
    wrapped = attach(model, plan["lora_seed"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    sequences = probe_sequences(plan, store)
    prompts = [store.get(key) for key in plan["probe_prompts"]]
    barrier = Barrier(plan["barrier"], plan["rank"], plan["size"])
    results = {"train": {}, "eval": {}}
    step = 0

    def measure(kind, cap):
        nonlocal step
        barrier.meet(f"{step}a", {"start": kind, "cap": cap})
        torch.cuda.reset_peak_memory_stats()
        begin = time.time()
        if kind == "train":
            model.train()
            tokens, seconds, oom = train_probe(model, sequences, cap, pad, plan["train_passes"])
        else:
            model.eval()
            tokens, seconds, oom = eval_probe(model, tokenizer, prompts, cap, stop, pad, plan["eval_batches"])
        row = {"cap": cap, "tokens": tokens, "seconds": seconds, "tps": tokens / seconds if seconds and not oom
               else None, "overflow": oom, "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
               "begin": begin, "end": time.time(), "card": plan["card"], "rank": plan["rank"]}
        found = barrier.meet(f"{step}b", row)
        step += 1
        results[kind][str(cap)] = row
        return any(item["overflow"] for item in found)

    coarse = {}
    for cap in mix_core.TRAIN_CAPS:
        coarse[cap] = measure("train", cap)
        if coarse[cap]:
            break
    for cap in mix_core.refine_caps(coarse):
        if measure("train", cap):
            break
    for param in model.parameters():
        param.grad = None
    torch.cuda.empty_cache()
    model.float()  # the evaluation candidates run on the float32 evaluation model, as the evaluation jobs (r1)
    for cap in mix_core.EVAL_CAPS:
        if measure("eval", cap):
            break
    write_json_atomic(plan["out"], results)
    return {"train": len(results["train"]), "eval": len(results["eval"])}


def job_rehearse(plan):
    """2.13: continuous training (with optimizer steps) or decoding on the chosen configuration for the plan's
    seconds, every slot starting together; the token log feeds the steady-state readings."""
    torch = setup(plan)
    store = Store(plan["store"])
    tokenizer = load_tokenizer(plan["model"])
    stop, pad = special_ids(tokenizer)
    model = load_model(plan, evaluate=plan["mode"] != "train")
    wrapped = attach(model, plan["lora_seed"])
    log = TokenLog(plan["tokens"])
    barrier = Barrier(plan["barrier"], plan["rank"], plan["size"])
    barrier.meet("start", {"rank": plan["rank"]})
    until = time.time() + plan["seconds"]
    if plan["mode"] == "train":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        params = [p for _, module in wrapped for p in (module.A, module.B)]
        optimizer = torch.optim.AdamW(params, lr=mix_core.PEAK_LR, betas=(0.9, 0.999), weight_decay=0.0)
        tokens, seconds, oom = train_probe(model, probe_sequences(plan, store), plan["cap"], pad, 0, optimizer, params,
                                           log, until)
    else:
        model.eval()
        prompts = [store.get(key) for key in plan["probe_prompts"]]
        tokens, seconds, oom = eval_probe(model, tokenizer, prompts, plan["cap"], stop, pad, 0, log, until)
    log.flush()
    write_json_atomic(plan["out"], {"tokens": tokens, "seconds": seconds, "overflow": oom, "card": plan["card"],
                                    "rank": plan["rank"]})
    return {"tokens": tokens}


JOBS = {"retrieve": job_retrieve, "score": job_score, "decode": job_decode, "v5": job_v5, "train": job_train,
        "cap": job_cap, "rehearse": job_rehearse}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.mix_gpu")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("job")
    one.add_argument("--plan", required=True)
    args = parser.parse_args(argv)
    plan = read_plan(args.plan)
    result = JOBS[plan["kind"]](plan)
    write_json_atomic(Path(plan["done"]), {"ok": True, "kind": plan["kind"], **(result or {})})
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
