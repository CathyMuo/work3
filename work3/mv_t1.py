"""Trial 1 of the majority-vote diagnostic (mv_diag_v1): the majority-vote phenomenon before and after RL, inference
only. Qwen2.5-3B-Instruct and the same model with the first-stage LoRA of the continual-RLVR run C1, 64 samples per
question on 1,000 frozen reserve questions of the RLVR-MATH parquet, read at the 384-token cap (decision) and at
1,024 (reported).

The data and reading code is standard library only; the GPU worker (`python -m work3.mv_t1 worker`) imports vLLM and
the tokenizer inside functions. Frozen protocol: research/protocols/mv_diag_v1.md (section 3).
"""

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from work3.continual_rlvr_data import (PARQUET_SHA, PROMPT_BOUND, SIZES, digest, last_box, normalize, prompt_ids,
                                       rational, score)
from work3.mv_core import Infeasible, claim, read_chunk, write_chunk, write_json
from work3.mv_votes import (bootstrap_interval, bootstrap_mean_interval, kappa, maj_monte_carlo, mc_seed, median,
                            mv_seed, number, pairwise_auc, pass_at_k, top_wrong)

C1_RUN = "continual-c1-20261123-r2"
C1_ADAPTER = "stage_a_adapter"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_R, LORA_ALPHA = 16, 32
LAYERS = 36
CAP_DECISION, CAP_GENERATION = 384, 1024
VIEWS = {"v384": CAP_DECISION, "v1024": CAP_GENERATION}
MODELS = ("base", "rl")
CONF_QUESTION = ("How confident are you that your final answer above is correct? Reply with a single digit from 0 "
                 "(certainly wrong) to 9 (certainly correct).")
CONF_TOPK = 20
CONF_MASS_MIN = 0.5
CHUNK, VMERGE_CHUNK = 100, 32
MAX_MODEL_LEN = 4096
GPU_SEED = 20261208
RESERVED = SIZES["a_train"] + SIZES["a_dev"]  # 2,176 frozen positions of the C1 pool
VERDICTS = ("PASS_T1", "FAIL_T1", "UNTESTABLE_T1", "INFEASIBLE_T1", "INVALID_T1")


@dataclass(frozen=True)
class Sizes:
    """Section 3: the frozen sizes. Only the tests and the self-test use smaller ones."""

    n_eval: int = 1000
    samples: int = 64
    ks: tuple = (1, 4, 16, 64)
    gate_k: int = 16
    subsets: int = 4000
    vmerge_samples: int = 4
    replicates: int = 10000


# ----------------------------------------------------------------------------- questions (section 3.3)

def read_math_rows(parquet):
    from pyarrow.parquet import ParquetFile

    return [row for batch in ParquetFile(parquet).iter_batches() for row in batch.to_pylist()]


def build_pool(rows):
    """The C1 pool of task a: normalise, keep one stable variant per source question, drop questions whose variants
    disagree on the answer, order by digest("work3-c-v1:" + id) (continual_rlvr_data.split_rows, unchanged)."""
    groups = {}
    for raw in rows:
        case = normalize("a", raw)
        if case:
            groups.setdefault(case["group"], []).append(case)
    pool = []
    for members in groups.values():
        case = min(members, key=lambda row: (row["id"], json.dumps(row["target"], sort_keys=True)))
        if any(row["id"] == case["id"] and row["target"] != case["target"] for row in members):
            continue
        pool.append(case)
    pool.sort(key=lambda row: digest("work3-c-v1:" + row["id"]))
    return pool


def bundle_ids(bundle):
    return {case["id"] for cases in bundle["splits"].values() for case in cases}


def check_bundle(rows, bundle, tokenizer):
    """P1: the a_train and a_dev ids of the bundle are rebuilt from the parquet by the frozen rules."""
    from work3.continual_rlvr_data import split_rows

    rebuilt, _, _ = split_rows(list(rows), "a", tokenizer)
    for name in ("a_train", "a_dev"):
        if [case["id"] for case in rebuilt[name]] != [case["id"] for case in bundle["splits"][name]]:
            raise Infeasible("INFEASIBLE_T1", "BUNDLE_MISMATCH", f"{name} of the bundle is not rebuilt from the parquet")


def eval_set(pool, bundle, token_count, n):
    """The first n pool questions after the 2,176 reserved positions that are in no split of the bundle and whose
    chat prompt has 1 to 768 tokens (section 3.3)."""
    taken = bundle_ids(bundle)
    chosen = []
    for case in pool[RESERVED:]:
        if case["id"] in taken:
            continue
        if 1 <= token_count(case) <= PROMPT_BOUND:
            chosen.append({key: case[key] for key in ("id", "prompt", "target", "task")})
            if len(chosen) == n:
                return chosen
    raise Infeasible("INFEASIBLE_T1", "EVAL_SHORT", f"only {len(chosen)} eligible reserve questions, {n} needed")


def ids_sha256(cases):
    return digest("\n".join(case["id"] for case in cases))


def check_parquet(path):
    from work3.mv_core import sha256_file

    found = sha256_file(path)
    if found != PARQUET_SHA["a"]:
        raise Infeasible("INFEASIBLE_T1", "SHA_MISMATCH_PARQUET", f"parquet SHA-256 {found} is not the frozen one")
    return found


def check_base(model):
    model = Path(model)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    found = (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"))
    if found != ("qwen2", 2048, LAYERS):
        raise Infeasible("INFEASIBLE_T1", "BASE_ARCH", f"base model is {found}, expected qwen2/2048/36")
    if not sorted(model.glob("*.safetensors")) or not (model / "generation_config.json").is_file():
        raise Infeasible("INFEASIBLE_T1", "MISSING_BASE_FILES", "base safetensors or generation_config.json missing")
    return config


def adapter_ok(directory):
    """(usable, reason) of a saved LoRA: r=16, alpha=32, exactly the seven projections, no rslora or dora."""
    directory = Path(directory)
    config_path, weights = directory / "adapter_config.json", directory / "adapter_model.safetensors"
    if not config_path.is_file() or not weights.is_file():
        return False, "adapter_config.json or adapter_model.safetensors missing"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("r") != LORA_R or config.get("lora_alpha") != LORA_ALPHA:
        return False, f"r={config.get('r')} lora_alpha={config.get('lora_alpha')}"
    if sorted(config.get("target_modules") or []) != sorted(TARGET_MODULES):
        return False, f"target_modules {config.get('target_modules')}"
    if config.get("use_rslora") or config.get("use_dora"):
        return False, "rslora or dora enabled"
    return True, None


def find_adapter(root):
    """Section 3.2: reuse the C1 first-stage adapter when it is usable, otherwise retrain."""
    directory = Path(root) / C1_RUN / C1_ADAPTER
    usable, reason = adapter_ok(directory)
    return {"source": "reuse" if usable else "retrain", "path": str(directory) if usable else None,
            "checked": str(directory), "reason": reason}


def stop_ids(model):
    """The base model's eos_token_id from generation_config.json, as the engine of C1 used it."""
    value = json.loads((Path(model) / "generation_config.json").read_text(encoding="utf-8")).get("eos_token_id")
    values = value if isinstance(value, list) else [value]
    if not values or any(not isinstance(item, int) for item in values):
        raise Infeasible("INFEASIBLE_T1", "NO_EOS", f"eos_token_id {value!r}")
    return sorted(set(values))


# ----------------------------------------------------------------------------- sample views (section 3.4)

def generated_length(token_ids, finish, stops):
    """Generated tokens including the stop token, whether or not the engine reports it in token_ids."""
    count = len(token_ids)
    if finish == "stop" and not (token_ids and token_ids[-1] in stops):
        count += 1
    return count


def view(sample, case, cap):
    """(vote key, correct, finished, boxed) of one sample under the cap: a sample is finished when its stop token
    falls within the first `cap` generated tokens; an unfinished sample is None and wrong."""
    finished = bool(sample["stop"]) and sample["n"] <= cap
    if not finished:
        return None, False, False, False
    text = sample["text"]
    box = last_box(text)
    boxed = box != ""
    value = rational(box) if boxed else None
    if value is not None:
        key = "q:" + str(value)
    elif boxed:
        key = "s:" + re.sub(r"\s+", "", box)
    else:
        key = None
    correct = bool(score(case, text))
    if correct != (key == "q:" + case["target"]):
        raise ValueError(f"{case['id']}: vote key and score disagree")
    return key, correct, True, boxed


def confidence(sample):
    """The 0-9 confidence, or None when unreadable (no probe, or digit mass below 0.5)."""
    mass, value = sample.get("mass"), sample.get("conf")
    if mass is None or value is None or mass < CONF_MASS_MIN:
        return None
    return value


def digit_confidence(top, digit_ids):
    """(confidence, mass) from {token id: logprob} of the first answer position."""
    probabilities = {digit: math.exp(top[token]) for digit, token in digit_ids.items() if token in top}
    mass = sum(probabilities.values())
    if mass <= 0:
        return None, 0.0
    return sum(digit * p for digit, p in probabilities.items()) / (9 * mass), mass


# ----------------------------------------------------------------------------- readings (section 3.5)

def question_view(case, samples, cap):
    keys, correct, finished, boxed = [], 0, 0, 0
    for sample in samples:
        key, ok, done, has_box = view(sample, case, cap)
        keys.append(key)
        correct += ok
        finished += done
        boxed += has_box
    return {"keys": keys, "c": correct, "finished": finished, "boxed": boxed}


def model_readings(cases, records, view_name, model, sizes):
    """Per-question and aggregate readings of one model under one view."""
    cap = VIEWS[view_name]
    rows = {}
    for case in cases:
        samples = records[case["id"]]
        if len(samples) != sizes.samples:
            raise ValueError(f"{model} {case['id']}: {len(samples)} samples, {sizes.samples} planned")
        row = question_view(case, samples, cap)
        target = {"q:" + case["target"]}
        row["m"] = top_wrong(row["keys"], target)
        row["maj"] = {}
        for k in sizes.ks:
            if k == 1:
                row["maj"][k] = Fraction(row["c"], sizes.samples)
            else:
                row["maj"][k] = maj_monte_carlo(row["keys"], target, k, mc_seed(view_name, model, case["id"], k),
                                                sizes.subsets)
        row["pass"] = {k: pass_at_k(sizes.samples, row["c"], k) for k in sizes.ks}
        row["flip"] = int(10 * row["c"] >= sizes.samples and row["c"] < row["m"])
        row["kappa"] = kappa(sizes.samples, row["c"], row["m"])
        row["bottom"] = sum(1 for key in row["keys"] if key is None)
        row["tokens"] = sum(sample["n"] for sample in samples)
        row["identical"] = int(len({sample["text"] for sample in samples}) == 1)
        rows[case["id"]] = row
    n = len(cases)
    aggregate = {"questions": n,
                 "pass": {str(k): number(sum((row["pass"][k] for row in rows.values()), Fraction(0)) / n)
                          for k in sizes.ks},
                 "maj": {str(k): number(sum((row["maj"][k] for row in rows.values()), Fraction(0)) / n)
                         for k in sizes.ks},
                 "flip_count": sum(row["flip"] for row in rows.values()),
                 "kappa_median": number(median([row["kappa"] for row in rows.values() if row["kappa"] is not None])),
                 "bottom_share": number(Fraction(sum(row["bottom"] for row in rows.values()), n * sizes.samples)),
                 "unfinished_share": number(Fraction(sum(sizes.samples - row["finished"] for row in rows.values()),
                                                     n * sizes.samples)),
                 "boxed_among_finished": number(Fraction(sum(row["boxed"] for row in rows.values()),
                                                         max(1, sum(row["finished"] for row in rows.values())))),
                 "mean_tokens": round(sum(row["tokens"] for row in rows.values()) / (n * sizes.samples), 2),
                 "questions_all_samples_identical": sum(row["identical"] for row in rows.values()),
                 "c_histogram": [sum(1 for row in rows.values() if row["c"] == value)
                                 for value in range(sizes.samples + 1)]}
    pass_k = sum((row["pass"][sizes.gate_k] for row in rows.values()), Fraction(0)) / n
    maj_k = sum((row["maj"][sizes.gate_k] for row in rows.values()), Fraction(0)) / n
    aggregate["sg"] = number(pass_k - maj_k)
    aggregate["sg_exact"] = pass_k - maj_k
    aggregate["flip_share"] = number(Fraction(aggregate["flip_count"], n))
    return rows, aggregate


def within_question_auroc(cases, records, sizes):
    """Section 3.5: macro within-question AUC of the RL model's confidence at 384, the pooled AUC and readability."""
    per_question, positives, negatives = [], [], []
    eligible, readable = 0, 0
    for case in cases:
        good, bad = [], []
        for sample in records[case["id"]]:
            key, ok, _, _ = view(sample, case, CAP_DECISION)
            if key is None:
                continue
            eligible += 1
            value = confidence(sample)
            if value is None:
                continue
            readable += 1
            (good if ok else bad).append(value)
        positives += good
        negatives += bad
        auc = pairwise_auc(good, bad)
        if auc is not None:
            per_question.append(auc)
    macro = sum(per_question, Fraction(0)) / len(per_question) if per_question else None
    return {"questions": len(per_question), "within_auc": number(macro), "within_auc_exact": macro,
            "pooled_auc": number(pairwise_auc(positives, negatives)),
            "readable_share": number(Fraction(readable, eligible)) if eligible else None,
            "readable_exact": Fraction(readable, eligible) if eligible else None}


def vmerge(cases, records, sizes):
    """Section 3.2: RL pass@1 minus base pass@1 on a_dev, 4 samples each at 384; holds when >= 5 points."""
    counts = {}
    for model in MODELS:
        correct = 0
        for case in cases:
            samples = records[model][case["id"]]
            if len(samples) != sizes.vmerge_samples:
                raise ValueError(f"vmerge {model} {case['id']}: {len(samples)} samples")
            correct += sum(view(sample, case, CAP_DECISION)[1] for sample in samples)
        counts[model] = correct
    total = len(cases) * sizes.vmerge_samples
    holds = 100 * (counts["rl"] - counts["base"]) >= 5 * total
    return {"correct": counts, "samples": total, "pass1": {model: number(Fraction(counts[model], total))
                                                          for model in MODELS},
            "gain": number(Fraction(counts["rl"] - counts["base"], total)), "holds": holds}


def analyse(cases, records, sizes=Sizes()):
    """Sections 3.5 to 3.7 on complete records {model: {question id: samples}}: (summary, verdict, reason)."""
    readings, per_question = {}, {}
    for view_name in VIEWS:
        for model in MODELS:
            rows, aggregate = model_readings(cases, records[model], view_name, model, sizes)
            per_question[(view_name, model)] = rows
            readings.setdefault(view_name, {})[model] = aggregate
    n = len(cases)
    rl, base = per_question[("v384", "rl")], per_question[("v384", "base")]
    flips = [rl[case["id"]]["flip"] for case in cases]
    low, high = bootstrap_interval(flips, sizes.replicates)
    n_flip = sum(flips)
    finished = sum(row["finished"] for row in rl.values())
    boxed = sum(row["boxed"] for row in rl.values())
    base_finished = sum(row["finished"] for row in base.values())
    base_boxed = sum(row["boxed"] for row in base.values())
    won = [case["id"] for case in cases if 10 * (base[case["id"]]["c"] - base[case["id"]]["m"]) >= 3 * sizes.samples]
    total_gain = sum(rl[case["id"]]["c"] - base[case["id"]]["c"] for case in cases)
    won_gain = sum(rl[key]["c"] - base[key]["c"] for key in won)
    sg = readings["v384"]["rl"]["sg_exact"]
    auroc = within_question_auroc(cases, records["rl"], sizes)
    sg_values = [float(rl[case["id"]]["pass"][sizes.gate_k] - rl[case["id"]]["maj"][sizes.gate_k]) for case in cases]
    gates = {
        "p5_boxed": {"boxed": boxed, "finished": finished, "holds": 100 * boxed >= 98 * finished},
        "i_flip": {"count": n_flip, "n": n, "share": number(Fraction(n_flip, n)), "holds": 50 * n_flip >= 3 * n},
        "i_flip_low": {"count": low, "high_count": high, "share": number(Fraction(low, n)), "holds": 25 * low >= n},
        "ii_sg": {"value": number(sg), "holds": sg >= Fraction(8, 100),
                  "interval": [round(value, 6) for value in bootstrap_mean_interval(sg_values, sizes.replicates)]},
        "iii_won_share": {"won_questions": len(won), "won_gain": won_gain, "total_gain": total_gain,
                          "readable": total_gain > 0,
                          "holds": total_gain > 0 and 10 * won_gain >= 3 * total_gain,
                          "base_format_ok": 100 * base_boxed >= 98 * max(1, base_finished)},
    }
    within = auroc["within_auc_exact"]
    if auroc["readable_exact"] is None or auroc["readable_exact"] < Fraction(9, 10) or within is None:
        tier = "DEFERRED"
    elif within <= Fraction(65, 100):
        tier = "KEEP"
    elif within >= Fraction(75, 100):
        tier = "DOWNGRADE"
    else:
        tier = "UNCHANGED"
    for view_name in readings:
        for model in readings[view_name]:
            readings[view_name][model].pop("sg_exact", None)
    auroc.pop("within_auc_exact", None)
    auroc.pop("readable_exact", None)
    summary = {"readings": readings, "gates": gates, "auroc": auroc, "slot2_tier": tier}
    if not gates["p5_boxed"]["holds"]:
        return summary, "UNTESTABLE_T1", "P5: boxed answers below 98% of the RL model's finished samples"
    if gates["i_flip"]["holds"] and gates["i_flip_low"]["holds"] and gates["ii_sg"]["holds"]:
        return summary, "PASS_T1", "flip share, its lower bound and the selection gap pass"
    return summary, "FAIL_T1", "flip share, its lower bound or the selection gap below the frozen threshold"


# ----------------------------------------------------------------------------- units and the GPU worker

def unit_name(mode, model, index):
    return f"{mode}-{model}-{index:03d}"


def unit_path(directory, mode, model, index):
    return Path(directory) / "t1" / mode / model / f"chunk-{index:03d}.jsonl"


def plan_units(directory, mode, model, cases, size):
    return [{"name": unit_name(mode, model, index), "path": str(unit_path(directory, mode, model, index)),
             "ids": [case["id"] for case in chunk]}
            for index, chunk in enumerate(case_chunks(cases, size))]


def case_chunks(cases, size):
    return [cases[start:start + size] for start in range(0, len(cases), size)]


def collect(units):
    """{question id: samples} from complete unit files; raises when a unit is missing or damaged."""
    records = {}
    for unit in units:
        rows = read_chunk(unit["path"])
        if rows is None:
            raise ValueError(f"unit {unit['name']} is missing or damaged")
        for row in rows:
            records[row["id"]] = row["samples"]
    return records


class GpuSampler:
    """vLLM engine of one model on one GPU; samples and confidence probes (section 3.4)."""

    def __init__(self, plan):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.plan, self.sampling = plan, SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(plan["model_path"], local_files_only=True, use_fast=True)
        settings = plan["vllm"]
        self.engine = LLM(model=plan["model_path"], tokenizer=plan["model_path"], dtype="bfloat16",
                          max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
                          gpu_memory_utilization=settings["gpu_memory_utilization"],
                          max_num_seqs=settings["max_num_seqs"],
                          max_num_batched_tokens=settings["max_num_batched_tokens"], enable_prefix_caching=True,
                          seed=GPU_SEED + plan["rank"], generation_config="vllm")
        self.stops = list(plan["stops"])
        self.digits = {}
        for digit in range(10):
            ids = self.tokenizer.encode(str(digit), add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"digit {digit} is not a single token: {ids}")
            self.digits[digit] = ids[0]

    def sample(self, cases, samples, tag):
        params = [self.sampling(n=samples, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                                presence_penalty=0.0, frequency_penalty=0.0, max_tokens=CAP_GENERATION,
                                stop_token_ids=self.stops, skip_special_tokens=True,
                                seed=mv_seed(tag, self.plan["model"], case["id"])) for case in cases]
        prompts = [{"prompt_token_ids": list(prompt_ids(self.tokenizer, case))} for case in cases]
        outputs = self.engine.generate(prompts, sampling_params=params, use_tqdm=False)
        result = []
        for output in outputs:
            rows = []
            for choice in output.outputs:
                ids = list(choice.token_ids)
                rows.append({"text": choice.text, "n": generated_length(ids, choice.finish_reason, set(self.stops)),
                             "stop": choice.finish_reason == "stop", "finish": choice.finish_reason})
            result.append(rows)
        return result

    def probe(self, cases, sampled):
        """Fill conf and mass of every sample that stopped within 1,024 tokens (greedy, one token, top 20)."""
        requests, where = [], []
        for case, rows in zip(cases, sampled):
            for index, row in enumerate(rows):
                row["conf"], row["mass"] = None, None
                if not row["stop"]:
                    continue
                messages = [{"role": "user", "content": case["prompt"]}, {"role": "assistant", "content": row["text"]},
                            {"role": "user", "content": CONF_QUESTION}]
                ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                requests.append({"prompt_token_ids": list(ids)})
                where.append(row)
        if not requests:
            return
        params = self.sampling(n=1, temperature=0.0, max_tokens=1, logprobs=CONF_TOPK, skip_special_tokens=True)
        outputs = self.engine.generate(requests, sampling_params=params, use_tqdm=False)
        for row, output in zip(where, outputs):
            logprobs = output.outputs[0].logprobs
            top = {token: entry.logprob for token, entry in logprobs[0].items()} if logprobs else {}
            row["conf"], row["mass"] = digit_confidence(top, self.digits)


def run_unit(sampler, plan, unit, cases_by_id):
    cases = [cases_by_id[key] for key in unit["ids"]]
    sampled = sampler.sample(cases, plan["samples"], plan["tag"])
    if plan["probe"]:
        sampler.probe(cases, sampled)
    return [{"id": case["id"], "model": plan["model"], "samples": rows} for case, rows in zip(cases, sampled)]


def worker(args):
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["rank"] != args.rank:
        raise ValueError(f"--rank {args.rank} differs from the plan's rank {plan['rank']}")
    cases_by_id = {case["id"]: case for case in
                   (json.loads(line) for line in Path(plan["cases"]).read_text(encoding="utf-8").splitlines() if line)}
    status = Path(plan["status"])
    done = 0
    write_json(status, {"rank": plan["rank"], "units_done": 0, "updated_at": int(time.time())})
    sampler = None
    for unit in plan["units"]:
        if read_chunk(unit["path"]) is not None or not claim(plan["claims"], unit["name"]):
            continue
        if sampler is None:
            sampler = GpuSampler(plan)
        write_chunk(Path(unit["path"]), run_unit(sampler, plan, unit, cases_by_id))
        done += 1
        write_json(status, {"rank": plan["rank"], "units_done": done, "updated_at": int(time.time())})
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
