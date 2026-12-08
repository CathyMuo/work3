"""Tool-error injection of trial 3 (mv_diag_v1, section 4.4): the foil of a question, the replacement of every
matchable gold alias in a passage by the foil (matched on a same-length "shadow" of the text), the completeness check,
the identity self-check, and the frozen prompt and notice strings. Standard library only.
"""

import re

from work3.answer_prior_text import fold, tokens
from work3.mv_votes import mv_key
from work3.rspo_text import alias_tokens, classify_answers, doc_hit, doc_token_string, information_block, normalize_answer

VERIFY_NOTE = ("Note: the search engine may return documents that contain errors. Check retrieved information "
               "against what you already know before you answer.\n")
NOTICE = ("[Search tool notice: about 30% of the documents returned by this tool recently contained incorrect "
          "facts.] ")
GAP = r"(?:['’]s)?[\W_]+"
YEAR = re.compile(r"\d{4}")


def shadow(text):
    """A copy of `text` of the same length: each character folded (accents removed, case-folded) when that gives
    exactly one character, otherwise the character in lower case."""
    out = []
    for character in text:
        folded = fold(character)
        out.append(folded if len(folded) == 1 else character.lower())
    return "".join(out)


def alias_patterns(golden):
    """Compiled patterns of the matchable aliases, longest first (by tokens, then characters)."""
    info = classify_answers(golden)
    patterns, seen = [], set()
    for alias in golden:
        if normalize_answer(alias) in ("yes", "no"):
            continue
        words = alias_tokens(alias)
        text = " " + " ".join(words) + " "
        if not words or text not in info["matchable"] or text in seen:
            continue
        seen.add(text)
        body = GAP.join(re.escape(word) for word in words)
        patterns.append((len(words), len(text), re.compile(r"(?<![^\W_])" + body + r"(?![^\W_])")))
    patterns.sort(key=lambda entry: (-entry[0], -entry[1]))
    return [pattern for _, _, pattern in patterns]


def spans(text, patterns):
    """Non-overlapping (start, end) spans of alias matches in `text`, longer aliases first."""
    view, chosen = shadow(text), []
    if len(view) != len(text):  # cannot happen by construction; kept as a guard
        raise ValueError("shadow text length differs")
    for pattern in patterns:
        for match in pattern.finditer(view):
            start, end = match.span()
            if start == end or any(start < right and left < end for left, right in chosen):
                continue
            chosen.append((start, end))
    return sorted(chosen)


def replace(text, patterns, foil=None):
    """(new text, number of replacements). foil=None replaces each match by itself (the identity self-check)."""
    found = spans(text, patterns)
    if not found:
        return text, 0
    parts, last = [], 0
    for start, end in found:
        parts.append(text[last:start])
        parts.append(text[start:end] if foil is None else foil)
        last = end
    parts.append(text[last:])
    return "".join(parts), len(found)


def still_hits(text, matchable):
    return doc_hit(doc_token_string(text), matchable)


def observation(contents_list, notice=False):
    """The Search-R1 observation block; with the notice right after the first <information>."""
    block = information_block(contents_list)
    return block.replace("<information>", "<information>" + NOTICE, 1) if notice else block


def user_content(question_message, verify=False):
    return question_message + VERIFY_NOTE if verify else question_message


# ----------------------------------------------------------------------------- foils (section 4.4, item 1)

def shape(answer):
    """year, number, or w1 / w2 / w3 by the word count of the normalised answer."""
    text = normalize_answer(answer)
    if YEAR.fullmatch(text):
        return "year"
    if any(character.isdigit() for character in text):
        return "number"
    words = len(text.split())
    return "w1" if words <= 1 else "w2" if words == 2 else "w3"


def token_string(text):
    words = tokens(text)
    return " " + " ".join(words) + " " if words else None


def foil_candidates(rows):
    """{shape: [(normalised, raw, token string)]} of golden[0] over every non-yes/no row of a dataset file,
    one entry per normalised form (first in file order)."""
    pools, seen = {}, set()
    for row in rows:
        golden = list(row["golden"])
        if not golden or classify_answers(golden)["yes_no"]:
            continue
        raw = golden[0]
        norm = normalize_answer(raw)
        words = token_string(raw)
        if not norm or words is None or norm in seen:
            continue
        seen.add(norm)
        pools.setdefault(shape(raw), []).append((norm, raw, words))
    return pools


def pick_foil(dataset, qkey, golden, pools):
    """The candidate of the same shape with the smallest mv_key("foil", dataset, qkey, normalised) that is not a gold
    answer and shares no token-substring relation with a matchable alias; None when there is none."""
    info = classify_answers(golden)
    gold = {normalize_answer(alias) for alias in golden}
    aliases = info["matchable"]
    best = None
    for norm, raw, words in pools.get(shape(golden[0]), ()):
        if norm in gold or any(words in alias or alias in words for alias in aliases):
            continue
        key = mv_key("foil", dataset, qkey, norm)
        if best is None or key < best[0]:
            best = (key, raw)
    return None if best is None else best[1]


def identity_check(texts, golden_lists):
    """Section 4.4, item 5: replacing every match by itself returns the text byte for byte; returns failures."""
    failures = []
    for text, golden in zip(texts, golden_lists):
        patterns = alias_patterns(golden)
        same, _ = replace(text, patterns, None)
        if same != text:
            failures.append(text[:80])
    return failures
