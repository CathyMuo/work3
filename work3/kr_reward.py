"""Reward of the Rufus-Air style arm (kr_h1_v2.1, sections 1.3, 3.4 and 3.5): the template's own reward multiplied by a
tool gate, 1 when at least two tool calls returned at least one passage. Standard library only; the template's reward
function is loaded from KR_UPSTREAM_REWARD_PATH and KR_UPSTREAM_REWARD_NAME (a file path and a function name, the
custom reward of the template) or, when those are unset, from verl's default scorer.

The tool responses are read from the decoded solution text (`<tool_response> ... </tool_response>` blocks, a success
is a block that contains "Doc 1 (Title:"). When the text of a rollout shows no tool-response markers at all although
the rollout made tool calls, the count is unavailable; the smoke stage checks this through KR_REWARD_LOG.

Frozen protocol: research/protocols/kr_h1_v2.1.md (sections 3.4 and 3.5).
"""

import importlib.util
import json
import os
import re

TOOL_BLOCK = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
SUCCESS_MARK = "Doc 1 (Title:"
MIN_CALLS = 2


def tool_counts(solution_text):
    """(tool-response blocks seen, successful blocks)."""
    blocks = TOOL_BLOCK.findall(solution_text)
    return len(blocks), sum(1 for block in blocks if SUCCESS_MARK in block)


def gated(base_score, solution_text, minimum=MIN_CALLS):
    """The template's score times the tool gate; returns (score, blocks, successes)."""
    blocks, successes = tool_counts(solution_text)
    return (base_score if successes >= minimum else 0.0), blocks, successes


def load_base():
    path, name = os.environ.get("KR_UPSTREAM_REWARD_PATH"), os.environ.get("KR_UPSTREAM_REWARD_NAME")
    if path and name:
        spec = importlib.util.spec_from_file_location("kr_upstream_reward", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, name)
    from verl.utils.reward_score import default_compute_score

    return default_compute_score


def compute_score_ra(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    base = load_base()(data_source, solution_str, ground_truth, extra_info, **kwargs) \
        if extra_info is not None else load_base()(data_source, solution_str, ground_truth, **kwargs)
    value = base["score"] if isinstance(base, dict) else base
    score, blocks, successes = gated(float(value), solution_str)
    log = os.environ.get("KR_REWARD_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"base": float(value), "score": score, "blocks": blocks,
                                     "successes": successes}) + "\n")
    if isinstance(base, dict):
        return {**base, "score": score}
    return score
