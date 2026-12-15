"""reach_diag_v1 section 2.11: the probe's training side.

Pure helpers (standard library): which examples an arm keeps, the learning-rate schedule and what every step feeds.
The trainer (torch and transformers, imported inside functions only; no peft): a LoRA of rank 16 on q, k, v and o of
every attention layer, 600 steps of 8 retain plus 8 target examples (each step cut into passes by padded tokens), the merge into a complete bfloat16 checkpoint
that vLLM loads, and the three self-checks of V5. One GPU per process, started by the orchestrator as `worker --plan P`; the plan's action is
  train   train one arm (or the smoke test), merge, check, write result.json
  merge   merge the saved LoRA weights again (when the merged checkpoint was removed before evaluation)
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

from work3 import reach_core

RANK, ALPHA = 16, 32
STEPS, WARMUP, PEAK_LR = 600, 30, 1e-4
HALF_BATCH = 8
TOKEN_BUDGET = 32768  # padded tokens per forward pass (operational change O6: resource only)
CLIP = 1.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
CHECK_EXAMPLES = 8
PROGRESS_EVERY = 10
MERGED_MARK = "MERGED_OK"
WEIGHT_SUFFIXES = (".safetensors", ".bin")


# ----------------------------------------------------------------------------- pure helpers

def lr_at(step, steps=STEPS, warmup=WARMUP, peak=PEAK_LR):
    """Step s = 1..steps: peak * s / warmup up to the warmup, then linearly down to 0 at the last step."""
    if step <= warmup:
        return peak * step / warmup
    return peak * (steps - step) / (steps - warmup)


def choose(cands, key_of, sizes, cap=None):
    """2.11: drop the examples longer than max_len (counted), order by key_of(example), at most `per_question` per
    question, at most `cap` (default arm_cap). Returns (kept, counts)."""
    cap = sizes.arm_cap if cap is None else cap
    short = [example for example in cands if example["length"] <= sizes.max_len]
    ordered = sorted(short, key=key_of)
    per, kept, capped = {}, [], 0
    for example in ordered:
        if per.get(example["item"], 0) >= sizes.per_question:
            capped += 1
            continue
        if len(kept) >= cap:
            break
        per[example["item"]] = per.get(example["item"], 0) + 1
        kept.append(example)
    return kept, {"candidates": len(cands), "too_long": len(cands) - len(short), "per_question_cut": capped,
                  "kept": len(kept)}


def sft_key(family):
    return lambda example: reach_core.reach_key("sft", family, example["item"], example["rollout"])


def retain_key(example):
    return reach_core.reach_key("retain", example["item"], example["rollout"])


def shuffled(examples, label):
    out = list(examples)
    random.Random(reach_core.reach_seed("order", label)).shuffle(out)
    return out


def step_sequences(take, more):
    """[(ids, prefix, weight, label)] of one step. weight = 1 / (target tokens of its group), so the summed loss is the
    retain group's token mean plus the target group's: 2.11's objective, however the step is cut into passes."""
    out = []
    for label, group in (("retain", take), ("target", more)):
        count = sum(len(ids) - prefix for ids, prefix in group)
        if count:
            out += [(ids, prefix, 1.0 / count, label) for ids, prefix in group]
    return out


def micro_batches(items, budget=TOKEN_BUDGET):
    """Forward passes of one step (O6): the sequences (item[0] = ids) by length, shortest first (ties keep their
    order), cut so that a pass holds at most `budget` padded tokens and at least one sequence. Only the throughput
    depends on the cut: every target token keeps its weight."""
    order = sorted(range(len(items)), key=lambda index: len(items[index][0]))
    passes, current, longest = [], [], 0
    for index in order:
        size = len(items[index][0])
        if current and max(longest, size) * (len(current) + 1) > budget:
            passes.append(current)
            current, longest = [], 0
        current.append(items[index])
        longest = max(longest, size)
    if current:
        passes.append(current)
    return passes


def step_items(retain, target, step, half=HALF_BATCH):
    """Step s (from 0): retain[8s .. 8s+7] and target[8s .. 8s+7], both cycled; no target examples for RET."""
    take = [retain[(half * step + j) % len(retain)] for j in range(half)] if retain else []
    more = [target[(half * step + j) % len(target)] for j in range(half)] if target else []
    return take, more


def retain_turn(record):
    """The retained turn u of a correct sample: among its search and answer turns, index reach_seed mod count."""
    turns = [turn for turn in record["turns"] if turn["action"] in ("search", "answer")]
    if not turns:
        return None
    return turns[reach_core.reach_seed("ret", record["item"], record["rollout"]) % len(turns)]


def example(arm, label, entry, record, t, target, target_tokens, ctx_before):
    """One training example: the prefix (the turns before t of a recorded trajectory) and the target text."""
    return {"arm": arm, "set": label, "item": record["item"], "rollout": record["rollout"], "question":
            entry["question"], "turns": [turn for turn in record["turns"] if turn["t"] < t], "t": t,
            "prefix_len": ctx_before, "target": target, "length": ctx_before + target_tokens}


def digest_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- the trainer (torch)

class TextBackend:
    """The tokenizer and the corpus, to rebuild the prefixes exactly as the GPU worker built the contexts."""

    def __init__(self, plan, tokenizer):
        from work3.answer_prior_corpus import Corpus

        self.tokenizer, self.plan = tokenizer, plan
        self.corpus = Corpus(plan["corpus"], plan["offsets"])

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def encode_prompt(self, content):
        return self.encode(self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                              add_generation_prompt=True,
                                                              **self.plan.get("chat_kwargs", {})))

    def contents_of(self, doc):
        return self.corpus.get(doc)

    def close(self):
        self.corpus.close()


def tokenized(examples, backend):
    """(ids, prefix length) of every example; the rebuilt prefix must have the recorded length."""
    from work3.reach_gpu import rebuild

    out = []
    for item in examples:
        ids, starts, _blocks = rebuild(item["question"], item["turns"], backend, until=item["t"])
        if item.get("prefix_len") is not None and len(ids) != item["prefix_len"]:
            raise ValueError(f"{item['item']}/{item['rollout']}: rebuilt prefix of {len(ids)} tokens, the sample "
                             f"recorded {item['prefix_len']}")
        out.append((ids + list(backend.encode(item["target"])), len(ids)))
    return out


def lora_class():
    import torch

    class LoRALinear(torch.nn.Module):
        def __init__(self, base, rank, alpha):
            super().__init__()
            self.base, self.scale, self.enabled = base, alpha / rank, True
            device = base.weight.device
            self.A = torch.nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
            torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            if not self.enabled:
                return out
            return out + (self.scale * ((x @ self.A.t()) @ self.B.t())).to(out.dtype)

    return LoRALinear


def attach(model, rank, alpha):
    """Wrap q, k, v and o of every decoder layer, in layer order (so the same seed gives every arm the same A)."""
    cls = lora_class()
    wrapped = []
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        for name in TARGETS:
            module = cls(getattr(attention, name), rank, alpha)
            setattr(attention, name, module)
            wrapped.append((f"model.layers.{index}.self_attn.{name}.weight", module))
    return wrapped


def sequence_loss(model, batch, pad_id):
    """(sum of the cross-entropies of the target tokens, their number) of a micro-batch [(ids, prefix length)]: the
    output layer is applied at the target positions only."""
    import torch

    width = max(len(ids) for ids, _ in batch)
    device = next(model.parameters()).device
    tokens = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    rows, cols = [], []
    for row, (ids, prefix) in enumerate(batch):
        tokens[row, :len(ids)] = torch.tensor(ids, device=device)
        mask[row, :len(ids)] = 1
        rows += [row] * (len(ids) - prefix)
        cols += list(range(prefix, len(ids)))
    hidden = model.model(input_ids=tokens, attention_mask=mask).last_hidden_state
    rows_t, cols_t = torch.tensor(rows, device=device), torch.tensor(cols, device=device)
    logits = model.get_output_embeddings()(hidden[rows_t, cols_t - 1]).float()
    loss = torch.nn.functional.cross_entropy(logits, tokens[rows_t, cols_t], reduction="sum")
    return loss, len(rows)


def pass_loss(model, batch, pad_id):
    """(sum over the target tokens of weight * cross-entropy, {label: that sum as a float}) of one pass
    [(ids, prefix, weight, label)]; the output layer is applied at the target positions only."""
    import torch

    width = max(len(ids) for ids, _, _, _ in batch)
    device = next(model.parameters()).device
    tokens = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    rows, cols, weights, labels = [], [], [], []
    names = sorted({label for _, _, _, label in batch})
    for row, (ids, prefix, weight, label) in enumerate(batch):
        tokens[row, :len(ids)] = torch.tensor(ids, device=device)
        mask[row, :len(ids)] = 1
        rows += [row] * (len(ids) - prefix)
        cols += list(range(prefix, len(ids)))
        weights += [weight] * (len(ids) - prefix)
        labels += [names.index(label)] * (len(ids) - prefix)
    hidden = model.model(input_ids=tokens, attention_mask=mask).last_hidden_state
    rows_t, cols_t = torch.tensor(rows, device=device), torch.tensor(cols, device=device)
    logits = model.get_output_embeddings()(hidden[rows_t, cols_t - 1]).float()
    each = torch.nn.functional.cross_entropy(logits, tokens[rows_t, cols_t], reduction="none")
    weighted = each * torch.tensor(weights, dtype=torch.float32, device=device)
    codes, detached = torch.tensor(labels, device=device), weighted.detach()
    return weighted.sum(), {name: float(detached[codes == index].sum()) for index, name in enumerate(names)}


def mean_loss(model, batch, pad_id):
    import torch

    total, count = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for part in micro_batches(batch, TOKEN_BUDGET):
            loss, n = sequence_loss(model, part, pad_id)
            total += float(loss)
            count += n
    return total / count if count else float("nan")


def weight_files(directory):
    directory = Path(directory)
    found = sorted(directory.glob("*.safetensors"))
    return found if found else sorted(directory.glob("pytorch_model*.bin"))


def merge(policy, out_dir, deltas):
    """Every target matrix read in its stored precision, plus (alpha / r) * B @ A in float32, then bfloat16; every
    other floating tensor bfloat16; same tensor names (and, for safetensors, the same file names). Returns the number
    of target matrices that differ from the original's bfloat16 rounding."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, out = Path(policy), Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files, changed, seen, weight_map, total = weight_files(source), 0, set(), {}, 0
    if not files:
        raise ValueError(f"no weight files in {source}")
    for number, path in enumerate(files, 1):
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as stream:
                tensors = {name: stream.get_tensor(name) for name in stream.keys()}
            name_out = path.name
        else:
            tensors = torch.load(str(path), map_location="cpu", weights_only=True)
            name_out = f"model-{number:05d}-of-{len(files):05d}.safetensors"
        written = {}
        for name, tensor in tensors.items():
            if name in deltas:
                a, b, scale = deltas[name]
                merged = (tensor.to("cuda", torch.float32) + scale * (b @ a)).to(torch.bfloat16).cpu()
                changed += int(not torch.equal(merged, tensor.to(torch.bfloat16)))
                written[name] = merged.contiguous()
                seen.add(name)
            elif tensor.is_floating_point():
                written[name] = tensor.to(torch.bfloat16).contiguous().clone()
            else:
                written[name] = tensor.contiguous().clone()
            weight_map[name] = name_out
            total += written[name].numel() * written[name].element_size()
        save_file(written, str(out / name_out), metadata={"format": "pt"})
    missing = sorted(set(deltas) - seen)
    if missing:
        raise ValueError(f"{len(missing)} target matrices not found in the checkpoint, e.g. {missing[:2]}")
    for path in sorted(source.iterdir()):
        if path.is_file() and not path.name.endswith(WEIGHT_SUFFIXES) and not path.name.endswith(".index.json"):
            shutil.copy2(path, out / path.name)
    if len(files) > 1:
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2), encoding="utf-8")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config["torch_dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / MERGED_MARK).write_text("ok\n", encoding="ascii")
    return changed


def load_examples(path):
    from work3.mv_core import json_lines

    return json_lines(Path(path).read_text(encoding="utf-8"))


def train(plan):
    """One arm: train, save the LoRA weights, merge, check (V5); writes result.json and train_log.jsonl."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(plan["policy"], local_files_only=True, use_fast=True)
    backend = TextBackend(plan, tokenizer)
    retain = tokenized(load_examples(plan["retain"]), backend) if plan.get("retain") else []
    target = tokenized(load_examples(plan["target"]), backend) if plan.get("target") else []
    backend.close()
    retain = shuffled(retain, "retain")
    target = shuffled(target, plan["family"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(plan["policy"], local_files_only=True,
                                                 torch_dtype=torch.bfloat16).to("cuda")
    model.requires_grad_(False)
    model.config.use_cache = False
    torch.manual_seed(plan["seed"])
    wrapped = attach(model, plan["rank"], plan["alpha"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for _, module in wrapped for p in (module.A, module.B)]
    optimizer = torch.optim.AdamW(params, lr=plan["lr"], betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
    steps, half = plan["steps"], plan["half"]
    budget, fallbacks = plan.get("token_budget", TOKEN_BUDGET), []
    check = step_items(retain, target, 0, half)[1 if target else 0][:CHECK_EXAMPLES]
    log, losses = [], []
    for step in range(1, steps + 1):
        rate = lr_at(step, steps, plan["warmup"], plan["lr"])
        for group in optimizer.param_groups:
            group["lr"] = rate
        take, more = step_items(retain, target, step - 1, half)
        sequences = step_sequences(take, more)
        while True:  # O6: out of memory -> the same step again with half the token budget per pass
            optimizer.zero_grad(set_to_none=True)
            parts, failed = {}, None
            try:
                for part in micro_batches(sequences, budget):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, got = pass_loss(model, part, pad_id)
                    loss.backward()
                    for label, value in got.items():
                        parts[label] = parts.get(label, 0.0) + value
                    loss = got = None
            except torch.cuda.OutOfMemoryError as error:
                failed = str(error)[:300]
            if failed is None:
                break
            loss = got = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if budget <= 1:
                raise RuntimeError(f"out of memory with one sequence per pass at step {step}: {failed}")
            budget = max(1, budget // 2)
            fallbacks.append({"step": step, "token_budget": budget})
        norm = float(torch.nn.utils.clip_grad_norm_(params, plan["clip"]))
        optimizer.step()
        total = sum(parts.values())
        losses.append(total)
        log.append({"step": step, "lr": rate, "loss": total, "loss_retain": parts.get("retain"),
                    "loss_target": parts.get("target"), "grad_norm": norm})
        if step % PROGRESS_EVERY == 0 or step == steps:  # what status and the stall watch see
            (out / "progress.json").write_text(json.dumps({"arm": plan["arm"], "step": step, "steps": steps,
                                                           "loss": total, "utc": int(time.time())}), encoding="utf-8")
    (out / "train_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in log), encoding="utf-8")
    model.eval()
    loss_u = mean_loss(model, check, pad_id)
    for _, module in wrapped:
        module.enabled = False
    loss_b = mean_loss(model, check, pad_id)
    deltas = {name: (module.A.detach().float(), module.B.detach().float(), module.scale) for name, module in wrapped}
    torch.save({name: {"A": a.cpu(), "B": b.cpu(), "scale": scale} for name, (a, b, scale) in deltas.items()},
               out / "lora.pt")
    del model, optimizer, params, wrapped
    torch.cuda.empty_cache()
    changed = merge(plan["policy"], plan["merged"], deltas)
    merged = AutoModelForCausalLM.from_pretrained(plan["merged"], local_files_only=True,
                                                  torch_dtype=torch.bfloat16).to("cuda").eval()
    loss_m = mean_loss(merged, check, pad_id)
    finite = all(math.isfinite(value) for value in losses) and all(math.isfinite(value)
                                                                   for value in (loss_b, loss_u, loss_m))
    tolerance = max(0.05, (loss_b - loss_u) / 4) if finite else None
    result = {"arm": plan["arm"], "steps": steps, "retain_examples": len(retain), "target_examples": len(target),
              "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None,
              "losses_finite": all(math.isfinite(value) for value in losses), "changed_matrices": changed,
              "target_matrices": len(deltas), "L_b": loss_b, "L_u": loss_u, "L_m": loss_m, "tolerance": tolerance,
              "merge_kept": bool(finite and abs(loss_m - loss_u) <= tolerance),
              "lora_sha256": digest_file(out / "lora.pt"), "token_budget": budget, "oom_fallbacks": fallbacks,
              "seconds": round(time.time() - started, 1)}
    result["v5"] = result["losses_finite"] and changed > 0 and result["merge_kept"]
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def merge_again(plan):
    import torch

    saved = torch.load(str(Path(plan["out"]) / "lora.pt"), map_location="cpu", weights_only=True)
    deltas = {name: (value["A"].to("cuda"), value["B"].to("cuda"), float(value["scale"]))
              for name, value in saved.items()}
    return {"changed_matrices": merge(plan["policy"], plan["merged"], deltas)}


def main(argv=None):
    """`worker --plan P --rank R` (the form mv_core.spawn starts): the plan's "action" is train or merge."""
    parser = argparse.ArgumentParser(prog="python -m work3.reach_train")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("worker")
    one.add_argument("--plan", required=True)
    one.add_argument("--rank", type=int, default=0)
    args = parser.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    result = train(plan) if plan["action"] == "train" else merge_again(plan)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
