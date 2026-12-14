"""Advantage wrapper of jia_test_v1, G1 (section 3.4, item 4): install(objective, tokenizer) replaces
verl.trainer.ppo.ray_trainer.compute_advantage, in the process that runs the trainer, by a wrapper that first calls the
original (the trainer is launched with adv_estimator=grpo) and then

- arm A (objective "grpo"): returns the original result unchanged;
- arm B (objective "majority"): replaces the advantages (and the returns, as grpo does) of every sample by the
  normalised mixed credit of section 2.6, computed per uid group from the vote keys of the decoded responses and the
  EM reward (a sample is right when its score is 1), broadcast over the same positions as grpo (broadcast_masks).

Both arms recompute grpo with the same grouping and mask and log the largest difference to verl's own result (the
smoke check of section 2.5), and write one ASCII JSON line per step. Standard library only at import time and
Python 3.9 compatible; the tensors are read with .tolist() and written with .new_tensor(), so stand-ins can test it.
"""

import hashlib
import importlib
import json
import math
import os
import time
from collections import OrderedDict

from work3.jia_votes import EPSILON, HIGH_KS, credit_table, grpo_advantages, mixed_credits, normalise, vote_key
from work3.rspo_text import extract_answer

OBJECTIVES = ("grpo", "majority")
TRAINER_MODULE = "verl.trainer.ppo.ray_trainer"
CHECK_TOLERANCE = 1e-4
RIGHT_TOLERANCE = 1e-6


def group_indices(uids):
    """uid -> sample indices, in order of first appearance."""
    groups = OrderedDict()
    for index, uid in enumerate(uids):
        groups.setdefault(str(uid), []).append(index)
    return groups


def _sign(value):
    return (value > 0) - (value < 0)


def compute(uids, keys, rewards, scores, epsilon=EPSILON, unbiased=True):
    """Pure part of one step. rewards: the per-sample sums that grpo normalises; scores: the EM scores that decide
    right and wrong. Returns (grpo scalars, majority scalars, statistics)."""
    count = len(uids)
    grpo, majority = [0.0] * count, [0.0] * count
    stats = {"groups": 0, "grpo_signal_groups": 0, "high_k_groups": 0, "key_mismatch": 0}
    for indices in group_indices(uids).values():
        stats["groups"] += 1
        for index, value in zip(indices, grpo_advantages([rewards[i] for i in indices], unbiased, epsilon)):
            grpo[index] = value
        right = [abs(float(scores[i]) - 1.0) < RIGHT_TOLERANCE for i in indices]
        group_keys = [keys[i] for i in indices]
        if 0 < sum(right) < len(indices):
            stats["grpo_signal_groups"] += 1
        correct = {key for key, ok in zip(group_keys, right) if ok and key is not None}
        stats["key_mismatch"] += sum(1 for key, ok in zip(group_keys, right)
                                     if (ok and key is None) or (not ok and key is not None and key in correct))
        if len(indices) < 2:
            continue
        table = credit_table(group_keys, correct)
        if any(value != 0 for k in HIGH_KS for value in table.get(k, ())):
            stats["high_k_groups"] += 1
        for index, value in zip(indices, normalise(mixed_credits(group_keys, correct, table=table), unbiased, epsilon)):
            majority[index] = value
    stats["sign_flips"] = sum(1 for a, b in zip(grpo, majority) if _sign(a) != _sign(b))
    return grpo, majority, stats


def questions_sha256(prompt_rows):
    """Hash of the set of distinct prompts of a step (token ids under the attention mask), independent of order."""
    digests = sorted({hashlib.sha256(",".join(map(str, row)).encode("ascii")).hexdigest() for row in prompt_rows})
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(), len(digests)


def _batch_keys(batch):
    try:
        return set(batch.keys())
    except AttributeError:
        return set(batch)


def read_step(data, tokenizer):
    """Lists of one DataProto: uids, vote keys, grpo reward sums, EM scores, the response mask and the prompt rows."""
    batch = data.batch
    names = _batch_keys(batch)
    responses = batch["responses"].tolist()
    attention = batch["attention_mask"].tolist()
    length = len(responses[0]) if responses else 0
    if "response_mask" in names:
        mask = batch["response_mask"].tolist()
    else:
        mask = [row[len(row) - length:] for row in attention]
    if "prompts" in names:
        prompts = batch["prompts"].tolist()
    else:
        prompts = [row[:len(row) - length] for row in batch["input_ids"].tolist()]
    prompt_rows = [[token for token, keep in zip(row, mask_row[:len(row)]) if keep]
                   for row, mask_row in zip(prompts, attention)]
    texts = tokenizer.batch_decode([[token for token, keep in zip(row, mask_row) if keep]
                                    for row, mask_row in zip(responses, mask)], skip_special_tokens=True)
    keys = [vote_key(extract_answer([text])) for text in texts]
    rewards = [float(sum(row)) for row in batch["token_level_rewards"].tolist()]
    scores = [float(sum(row)) for row in batch["token_level_scores"].tolist()] if "token_level_scores" in names \
        else list(rewards)
    uids = [str(uid) for uid in data.non_tensor_batch["uid"]]
    return {"uids": uids, "keys": keys, "rewards": rewards, "scores": scores, "mask": mask, "prompts": prompt_rows}


def broadcast_masks(advantages, response_masks):
    """The mask grpo broadcast over, per sample: the non-zero positions of verl's own advantage row where that row is
    non-zero, else the response mask. In a group whose rewards are all equal, grpo is zero and so is the majority
    credit (all right or all wrong), so every sample that arm B gives a non-zero advantage has its mask read from
    verl's output; the broadcast is then exactly grpo's. Returns (masks, rows whose two masks differ)."""
    masks, differs = [], 0
    for row, fallback in zip(advantages, response_masks):
        nonzero = [1 if value != 0 else 0 for value in row]
        if any(nonzero):
            differs += nonzero != [1 if keep else 0 for keep in fallback]
            masks.append(nonzero)
        else:
            masks.append(fallback)
    return masks, differs


def _is_grpo(args, kwargs):
    value = kwargs.get("adv_estimator", args[0] if args else None)
    value = getattr(value, "value", value)
    return str(value).lower() == "grpo"


class Wrapper:
    """The replacement of compute_advantage; `original` is the function it replaced."""

    def __init__(self, objective, tokenizer, original, log_path=None, epsilon=EPSILON, unbiased=True, start_step=0):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective {objective!r} is not one of {OBJECTIVES}")
        self.objective, self.tokenizer, self.original = objective, tokenizer, original
        self.log_path, self.epsilon, self.unbiased = log_path, float(epsilon), bool(unbiased)
        self.step = int(start_step)

    def __call__(self, data, *args, **kwargs):
        started = time.time()
        if not _is_grpo(args, kwargs):
            raise ValueError("jia_verl: the trainer must run with algorithm.adv_estimator=grpo")
        out = self.original(data, *args, **kwargs)
        self.step += 1
        step = read_step(out, self.tokenizer)
        grpo, majority, stats = compute(step["uids"], step["keys"], step["rewards"], step["scores"], self.epsilon,
                                        self.unbiased)
        advantages = out.batch["advantages"]
        found = advantages.tolist()
        masks, mask_differs = broadcast_masks(found, step["mask"])
        difference = max((abs(value - scalar * keep) for row, scalar, mask_row in zip(found, grpo, masks)
                          for value, keep in zip(row, mask_row)), default=0.0)
        finite = all(math.isfinite(value) for row in found for value in row)
        if self.objective == "majority":
            replaced = advantages.new_tensor([[scalar * keep for keep in mask_row]
                                              for scalar, mask_row in zip(majority, masks)])
            out.batch["advantages"] = replaced
            out.batch["returns"] = replaced
            finite = finite and all(math.isfinite(value) for value in majority)
        digest, questions = questions_sha256(step["prompts"])
        lengths = [sum(1 for keep in row if keep) for row in step["mask"]]
        count = len(step["uids"])
        line = {"step": self.step, "objective": self.objective, "questions_sha256": digest, "questions": questions,
                "reward_mean": sum(step["rewards"]) / count if count else None,
                "score_mean": sum(step["scores"]) / count if count else None,
                "response_length_mean": sum(lengths) / count if count else None,
                "response_length_max": max(lengths, default=None),
                "samples": len(step["uids"]), "groups": stats["groups"],
                "grpo_signal_groups": stats["grpo_signal_groups"], "high_k_groups": stats["high_k_groups"],
                "sign_flips": stats["sign_flips"], "key_mismatch": stats["key_mismatch"],
                "mask_differs": mask_differs, "grpo_max_abs_diff": float(difference), "grpo_check": difference <= CHECK_TOLERANCE,
                "adv_finite": finite, "seconds": round(time.time() - started, 3)}
        if self.log_path:
            with open(self.log_path, "a", encoding="ascii") as stream:
                stream.write(json.dumps(line, ensure_ascii=True, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return out


def install(objective, tokenizer, log_path=None, epsilon=EPSILON, unbiased=True, start_step=0, module=None):
    """Replace compute_advantage of the trainer module (verl.trainer.ppo.ray_trainer unless `module` is given) in this
    process; idempotent. Returns the wrapper."""
    module = module if module is not None else importlib.import_module(TRAINER_MODULE)
    current = module.compute_advantage
    if isinstance(current, Wrapper):
        return current
    wrapper = Wrapper(objective, tokenizer, current, log_path, epsilon, unbiased, start_step)
    module.compute_advantage = wrapper
    return wrapper


def install_from_env(module=None, load_tokenizer=None):
    """install() with the settings jia_train passes through the environment (inherited by the Ray workers)."""
    environ = os.environ
    if load_tokenizer is None:
        def load_tokenizer(path):
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return install(environ["JIA_OBJECTIVE"], load_tokenizer(environ["JIA_TOKENIZER"]), environ.get("JIA_LOG") or None,
                   float(environ.get("JIA_EPSILON", EPSILON)), environ.get("JIA_UNBIASED", "1") == "1",
                   int(environ.get("JIA_START_STEP", "0")), module)
