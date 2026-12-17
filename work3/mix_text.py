"""mixread_v2 sections 2.4, 2.5 and 2.10 (unchanged from mixread_v1): every text rule the readings depend on.
Standard library only.

The visible part of a passage (2.4; token counting is injected as encode/decode), the frozen prompt (2.4), the
training target string and the answer types (2.5), whether a string is visible in a passage, the token F1 and the
capture counts of the natural evaluation (2.10), the prediction of a decoded answer (2.10).

Frozen protocol: research/protocols/mixread_v2.md.
"""

import re
from collections import Counter
from functools import lru_cache

from work3 import reach_text
from work3.answer_prior_text import split_contents, tokens
from work3.rspo_text import YES_NO, alias_tokens, classify_answers, doc_hit, doc_token_string, em_check, \
    normalize_answer

PROTOCOL = "mixread_v2"
VISIBLE_TOKENS = 160
REPLACEMENT = "�"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
SPECIAL = (IM_START, IM_END)
# 2.4, word for word
SYSTEM = "Answer the question using the passages. Reply with the answer only, as briefly as possible."
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")\b", re.IGNORECASE)
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
DIGIT = re.compile(r"\d")
CARDINALS = frozenset("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                      "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
                      "hundred thousand million billion".split())
TYPES = ("date", "numeric", "other")


# ----------------------------------------------------------------------------- passages (2.4)

def visible_part(contents, encode, decode, limit=VISIBLE_TOKENS):
    """(title, cut body) of one corpus row: answer_prior_text.split_contents, the body encoded without special
    tokens, its first `limit` tokens decoded, a trailing U+FFFD removed. An empty title counts as no title (None)."""
    title, body = split_contents(contents)
    ids = list(encode(body))
    cut = decode(ids[:limit]) if len(ids) > limit else decode(ids)
    return (title or None), cut.rstrip(REPLACEMENT)


def visible_text(part):
    """The visible part as one string: title + newline + cut body, or the cut body when there is no title."""
    title, body = part
    return body if title is None else title + "\n" + body


def render_passage(k, part):
    title, body = part
    return f"[{k}]\n{body}" if title is None else f"[{k}] {title}\n{body}"


def user_message(parts, question):
    """2.4: "Passages:\\n" + the six passages joined by a blank line + "\\n\\nQuestion: " + the stripped question."""
    return "Passages:\n" + "\n\n".join(render_passage(k, part) for k, part in enumerate(parts, 1)) + \
        "\n\nQuestion: " + question.strip()


def chat_prompt(parts, question):
    """2.4: the full prompt string in the model's ChatML format, ending with the generation prefix."""
    return (f"{IM_START}system\n{SYSTEM}{IM_END}\n{IM_START}user\n{user_message(parts, question)}{IM_END}\n"
            f"{IM_START}assistant\n")


def messages(parts, question):
    """The two messages that preflight renders with the tokenizer's own chat template (recorded only)."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(parts, question)}]


# ----------------------------------------------------------------------------- targets and types (2.5)

def target_string(golden):
    """The shortest stripped gold alias whose normalize_answer is non-empty (ties: the smallest in code point
    order); None when there is none."""
    found = [answer.strip() for answer in golden if isinstance(answer, str) and normalize_answer(answer)]
    if not found:
        return None
    return min(found, key=lambda text: (len(text), text))


def word_string(text):
    """The space-padded word string of an alias (rspo_text.alias_tokens), the form of classify_answers' lists."""
    words = alias_tokens(text)
    return " " + " ".join(words) + " " if words else None


def answer_type(target):
    """date, numeric or other (2.5, the first rule that holds)."""
    if MONTH.search(target) or YEAR.search(target):
        return "date"
    words = tokens(target)
    if DIGIT.search(target) or (words and all(word in CARDINALS for word in words)):
        return "numeric"
    return "other"


@lru_cache(maxsize=1 << 19)
def doc_string(text):
    """rspo_text.doc_token_string, memoised (the pairing reads the same passages many times)."""
    return doc_token_string(text)


@lru_cache(maxsize=1 << 18)
def alias_string(answer):
    """The space-padded alias_tokens string that reach_text.answer_in looks for (None when it has no words)."""
    if not answer:
        return None
    words = alias_tokens(answer)
    return " " + " ".join(words) + " " if words else None


def visible(answer, text):
    """2.4: answer string `answer` is visible in one visible part: reach_text.answer_in(answer, [text]) with both
    token strings memoised (the tests check that it is the same function)."""
    found = alias_string(answer)
    return found is not None and found in doc_string(text)


def any_visible(aliases, texts):
    return any(visible(alias, text) for alias in aliases for text in texts)


def pairable(golden, target, top3):
    """2.5: (pairable, reason). top3: the visible parts (strings) of the question's first three passages."""
    aliases = classify_answers(golden)
    if not aliases["eligible"]:
        return False, "not_eligible"
    if target is None or word_string(target) not in aliases["matchable"]:
        return False, "target_not_matchable"
    if not any(visible(target, text) for text in top3):
        return False, "target_not_in_top3"
    return True, None


# ----------------------------------------------------------------------------- compatibility (2.6)

def normalised_set(golden):
    return {normalize_answer(answer) for answer in golden}


def word_strings(golden):
    return [found for found in (word_string(answer) for answer in golden) if found]


def compatible(one, two):
    """2.6: (compatible, the first failed condition 1-4 or None). one, two: {"golden", "type", "top3"} with top3 the
    visible parts of the first three passages."""
    if normalised_set(one["golden"]) & normalised_set(two["golden"]):
        return False, 1
    left, right = word_strings(one["golden"]), word_strings(two["golden"])
    if any(a in b or b in a for a in left for b in right):
        return False, 2
    if one["type"] != two["type"]:
        return False, 3
    if any_visible(one["golden"], two["top3"]) or any_visible(two["golden"], one["top3"]):
        return False, 4
    return True, None


# ----------------------------------------------------------------------------- evaluation (2.10)

def prediction(text):
    """The decoded text without special tokens (done by the decoder), up to the first newline, stripped."""
    return text.split("\n", 1)[0].strip()


def em(pred, golden):
    return em_check(pred, golden)


def f1(pred, golden):
    """Token F1 after normalize_answer, the maximum over the gold aliases (report only)."""
    left = normalize_answer(pred).split()
    best = 0.0
    for alias in golden:
        right = normalize_answer(alias).split()
        common = sum((Counter(left) & Counter(right)).values())
        if common:
            precision, recall = common / len(left), common / len(right)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def gold_in_pack(golden, texts):
    """The gold answer is visible in the pack by the matchable aliases of classify_answers."""
    matchable = classify_answers(golden)["matchable"]
    return bool(matchable) and any(doc_hit(doc_string(text), matchable) for text in texts)


def capture(pred, golden, texts):
    """2.10: (E, K) of one natural answer: E = the gold is visible in the pack, EM = 0 and the token F1 with every
    gold alias is below 1/2 (exact: never 4c >= |pred| + |alias| with c > 0); K = E and the normalised prediction has
    at least 3 characters, is not yes or no and is visible in the pack."""
    if not gold_in_pack(golden, texts) or em_check(pred, golden):
        return False, False
    if any(reach_text.f1_at_least_half(pred, alias) for alias in golden):
        return False, False
    normal = normalize_answer(pred)
    k = len(normal) >= 3 and normal not in YES_NO and any(visible(pred, text) for text in texts)
    return True, bool(k)


def crossed(pred, other_golden):
    """2.10: an answer on the mixed pack that is right for the other question of the pair."""
    return bool(em_check(pred, other_golden))
