"""reach_diag_v1 sections 2.5-2.8: every text rule the readings depend on. Standard library only.

Sample classes (2.5), the span extraction `spans`, its filters, the candidate list, the two query templates and
rel_t (2.6), the relabelled turn (2.7), the two hint lines with their placement and the citation check (2.8, 2.11).
The probe refuses to start when this file differs from the one the diagnosis ran with (2.11), so every definition
that a reading depends on lives here; token counting is injected (encode(text) -> ids).

Frozen protocol: research/protocols/reach_diag_v1.md.
"""

import math
import re

from work3.answer_prior_text import BM25_STOP, CONTROL_STOP, token_string, tokens
from work3.rspo_text import ACTION, ANSWER, alias_tokens, classify_answers, doc_token_string, information_block, \
    normalize_answer, prompt_question

PROTOCOL = "reach_diag_v1"

# 2.6, step 2: connector words; step 5: the further sentence-initial words that are dropped
CONNECTORS = frozenset("of the de la le du von van der del di da al el bin ibn".split())
LEAD_DROP = CONTROL_STOP | frozenset("based according however therefore although because so but this that these "
                                     "those here it we i let now first next then thus".split())
HEAD_CHARS = "\"'“‘([{"
TAIL_CHARS = ".,;:!?\"'”’)]}"
RIGHT_BREAK = ",;:!?)]}\"”’"
LEFT_BREAK = "\"“‘([{"
SENTENCE_END = "!?:"
QUOTED = re.compile("[\"“]([^\"“”\\n]{2,80})[\"”]")
WORD = re.compile(r"\S+")
THINK_TAG = re.compile(r"</?think>")
HINT_WORD = re.compile(r"\bhint", re.IGNORECASE)

SPAN_WORDS = 6
QUOTE_WORDS = 8
MAX_SKIP = 2
MIN_NORM_CHARS = 3
MAX_CANDIDATES = 16
PASSAGE_SPANS = 8
MAX_QUERIES = 32
CITE_WORDS = 8
SOURCES = ("think", "title", "passage")

# 2.7 and 2.8, word for word
RELABEL = "<think> I need to find more information about {e}. </think>\n\n<search> {q} </search>"
HINT_R0 = ("\nHint: the answer to the question is \"{g}\". The document titled \"{title}\" above states it. In your "
           "reasoning, quote the sentence from that document that states the answer.\n")
HINT_ME = "\nHint: the answer to the question is \"{g}\".\n"
INFO_OPEN = "\n\n<information>"
INFO_CLOSE = "</information>\n\n"


def norm(text):
    return normalize_answer(text)


# ----------------------------------------------------------------------------- sample classes (2.5)

def f1_at_least_half(answer, alias):
    """Token F1 >= 1/2 after `norm`, as the integer test 4 * c >= |answer| + |alias| (c: multiset intersection)."""
    left, right = norm(answer).split(), norm(alias).split()
    pool, common = {}, 0
    for word in right:
        pool[word] = pool.get(word, 0) + 1
    for word in left:
        if pool.get(word, 0) > 0:
            pool[word] -= 1
            common += 1
    return common > 0 and 4 * common >= len(left) + len(right)


def looks_like_mismatch(answer, golden):
    """R0M: some gold alias has token F1 >= 1/2 with the answer, or one normalised string contains the other."""
    left = norm(answer)
    for alias in golden:
        right = norm(alias)
        if f1_at_least_half(answer, alias):
            return True
        if left and right and (left in right or right in left):
            return True
    return False


def sample_class(record, golden, strict=False):
    """NOANS, CORRECT, INELIG, R0M, R0E or ME (2.5), in this order; `strict` reads the hits with the strict aliases
    (the sensitivity reading of 2.14 only)."""
    if record.get("answer") is None:
        return "NOANS"
    if record.get("em"):
        return "CORRECT"
    aliases = classify_answers(golden)
    if not aliases["eligible"] or (strict and not aliases["strict"]):
        return "INELIG"
    field = "hit_strict" if strict else "hit"
    if any(turn.get(field) for turn in record["turns"] if turn.get("shown") is not None):
        return "R0M" if looks_like_mismatch(record["answer"], golden) else "R0E"
    return "ME"


def answer_turn(record):
    """T of 2.8: the last generated turn that holds an <answer> element (the one extract_answer reads), or None."""
    found = None
    for turn in record["turns"]:
        if ANSWER.search(turn["text"]):
            found = turn["t"]
    return found


# ----------------------------------------------------------------------------- spans (2.6)

def _core(word):
    return word.lstrip(HEAD_CHARS).rstrip(TAIL_CHARS)


def _capital(core):
    return bool(core) and core[0].isalpha() and core[0].isupper()


def _digit(core):
    return bool(core) and core[0].isdigit()


def _connector(core):
    return core.lower() in CONNECTORS


def _right_break(word):
    return bool(word) and (word[-1] in RIGHT_BREAK or (word[-1] == "." and len(_core(word)) > 3))


def _left_break(word):
    return bool(word) and word[0] in LEFT_BREAK


def _sentence_end(word):
    return bool(word) and (word[-1] in SENTENCE_END or (word[-1] == "." and len(_core(word)) > 3))


def _capital_spans(text):
    """Steps 1-6: (start position, span text) of the capitalised spans."""
    raw = [(match.start(), match.group()) for match in WORD.finditer(text)]
    words = [word for _, word in raw]
    cores = [_core(word) for word in words]
    found, i, current = [], 0, None

    def close():
        if current:
            found.append(list(current))

    while i < len(words):
        if current is None:
            if _capital(cores[i]):
                current = [i]
                if _right_break(words[i]):
                    close()
                    current = None
            i += 1
            continue
        if (_capital(cores[i]) or _digit(cores[i])) and not _left_break(words[i]):
            current.append(i)
            if _right_break(words[i]):
                close()
                current = None
            i += 1
            continue
        if _connector(cores[i]):
            j, skipped = i, 0
            while j < len(words) and skipped < MAX_SKIP and _connector(cores[j]) and not _right_break(words[j]) \
                    and not _left_break(words[j]):
                j += 1
                skipped += 1
            if skipped and j < len(words) and _capital(cores[j]) and not _left_break(words[j]):
                current.extend(range(i, j + 1))
                if _right_break(words[j]):
                    close()
                    current = None
                i = j + 1
                continue
        close()
        current = None  # the same word is examined again with no open span
    close()
    out = []
    for indices in found:
        first = indices[0]
        initial = first == 0 or _sentence_end(words[first - 1])
        if initial:
            if len(indices) == 1:
                continue
            if cores[first].lower() in LEAD_DROP:
                indices = indices[1:]
                if not _capital(cores[indices[0]]):
                    continue
        kept = [cores[index] for index in indices][:SPAN_WORDS]
        out.append((raw[indices[0]][0], " ".join(kept)))
    return out


def _quoted_spans(text):
    """Step 7: (start position, span text) of the quoted spans of 1-8 words."""
    out = []
    for match in QUOTED.finditer(text):
        words = match.group(1).strip().split()
        if 1 <= len(words) <= QUOTE_WORDS:
            out.append((match.start(), " ".join(words)))
    return out


def spans(text):
    """2.6, steps 1-7: the spans of one text, by start position (capitalised spans before quoted ones on a tie)."""
    found = [(start, 0, span) for start, span in _capital_spans(text)] + \
        [(start, 1, span) for start, span in _quoted_spans(text)]
    return [span for _, _, span in sorted(found, key=lambda item: (item[0], item[1]))]


def keep_span(span, question, golden):
    """The filters (a)-(d) of 2.6."""
    normal = norm(span)
    if len(normal) < MIN_NORM_CHARS:
        return False
    span_tokens = token_string(span)
    if span_tokens.strip() and span_tokens in token_string(prompt_question(question)):
        return False
    for alias in golden:
        alias_tokens_ = token_string(alias)
        if normal == norm(alias):
            return False
        if alias_tokens_.strip() and span_tokens.strip() and \
                (span_tokens in alias_tokens_ or alias_tokens_ in span_tokens):
            return False
    words = span.split()
    if len(words) == 1 and words[0].lower() in CONTROL_STOP:
        return False
    return True


# ----------------------------------------------------------------------------- candidates and queries (2.6)

def action_start(text):
    """Where the first action element of a turn starts (the end of the text when it has none)."""
    match = ACTION.search(text)
    return match.start() if match else len(text)


def head_of(text):
    """The part of a generated turn before its action element, <think> and </think> replaced by spaces."""
    return THINK_TAG.sub(" ", text[:action_start(text)])


def title_of(visible):
    """The title of a visible part: its first line, stripped, without one leading and one trailing double quote."""
    title = visible.split("\n")[0].strip()
    if title.startswith('"'):
        title = title[1:]
    if title.endswith('"'):
        title = title[:-1]
    return title


def body_of(visible):
    return "\n".join(visible.split("\n")[1:])


def question_words(question):
    return {word for word in tokens(prompt_question(question)) if word not in BM25_STOP}


def candidates(heads, shown, question, golden):
    """C_t (2.6): heads = the heads of turns 1..t in order; shown = the visible parts of the documents shown by the
    executed searches before turn t, in (turn, rank) order. Returns [{"e", "source"}], at most 16."""
    found = []
    for head in heads:
        found += [(span, "think") for span in spans(head) if keep_span(span, question, golden)]
    for visible in shown:
        title = title_of(visible)
        if title and keep_span(title, question, golden):
            found.append((title, "title"))
    if shown:
        asked = question_words(question)
        best, best_overlap = None, -1
        for visible in shown:
            overlap = len(asked & set(tokens(visible)))
            if overlap > best_overlap:
                best, best_overlap = visible, overlap
        passage = [span for span in spans(body_of(best)) if keep_span(span, question, golden)]
        found += [(span, "passage") for span in passage[:PASSAGE_SPANS]]
    out, seen = [], set()
    for span, source in found:
        key = norm(span)
        if key in seen:
            continue
        seen.add(key)
        out.append({"e": span, "source": source})
        if len(out) == MAX_CANDIDATES:
            break
    return out


def relation(question, first_titles):
    """rel_t(q): the question's words without those whose tokens all lie in the title words of the first executed
    search before turn t (first_titles: its visible titles; empty when there is none). None when fewer than 2 words
    remain."""
    title_words = set()
    for title in first_titles:
        title_words |= set(tokens(title))
    kept = []
    for word in prompt_question(question).split():
        found = tokens(word)
        if found and all(item in title_words for item in found):
            continue
        kept.append(word)
    return " ".join(kept) if len(kept) >= 2 else None


def void(query, matchable):
    """A query whose token string holds a matchable gold string is void: no query ever holds the gold answer."""
    text = token_string(query)
    return any(alias in text for alias in matchable)


def template_query(cand, template, rel):
    if template == 1:
        return cand["e"]
    return None if rel is None else cand["e"] + " " + rel


def queries(cands, rel, matchable):
    """Q_t: per candidate T1 then T2, without unusable, void and repeated queries, at most 32. Every candidate gets
    "q1" and "q2" (its usable query of each template, or None); returns (cands, [{"q", "cand", "template"}])."""
    out, seen = [], set()
    for index, cand in enumerate(cands):
        for template in (1, 2):
            query = template_query(cand, template, rel)
            usable = query if query is not None and not void(query, matchable) else None
            cand[f"q{template}"] = usable
            if usable is None or usable in seen or len(out) >= MAX_QUERIES:
                continue
            seen.add(usable)
            out.append({"q": usable, "cand": index, "template": template})
    return cands, out


def leak_bits(count):
    """2.6: log2(|Q_t*| + 1) + 1 bits per relabelled state."""
    return math.log2(count + 1) + 1


def relabel(entity, query):
    return RELABEL.format(e=entity, q=query)


def chosen_query(cand, template):
    """The placebo and PLA query of a candidate: the given template, else T1; None when neither is usable."""
    return cand.get(f"q{template}") or cand.get("q1")


# ----------------------------------------------------------------------------- hints and citations (2.8)

def hint_alias(golden, visible):
    """g of HINT_R0: the first gold alias (original order) whose matchable string lies in the gold document's
    visible part, or None."""
    text = doc_token_string(visible)
    for alias in golden:
        found = classify_answers([alias])["matchable"]
        if found and any(item in text for item in found):
            return alias
    return None


def hint_r0(alias, title):
    return HINT_R0.format(g=alias, title=title)


def hint_me(golden):
    return HINT_ME.format(g=golden[0])


def hinted_block(contents, cut, original_ids, hint, encode):
    """The token ids of an observation block with the hint inside it (2.8): an uncut block is re-encoded with the
    hint before its closing tag and not cut again; a cut block keeps its 500 tokens and gets the hint and the closing
    tag appended. `contents`: the documents of the block; `original_ids`: the ids the context holds for it."""
    if not cut:
        block = information_block(contents)
        if not block.endswith(INFO_CLOSE):
            raise ValueError("the observation block does not end with the closing tag")
        return list(encode(block[:-len(INFO_CLOSE)] + hint + INFO_CLOSE))
    return list(original_ids) + list(encode(hint + INFO_CLOSE))


def ngrams(words, size=CITE_WORDS):
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def cites(text, hit_parts):
    """The reasoning (the part before the action element) shares 8 consecutive words with the visible part of a
    document that hits (both tokenised with answer_prior_text.tokens)."""
    reasoning = ngrams(tokens(head_of(text)))
    if not reasoning:
        return False
    return any(reasoning & ngrams(tokens(part)) for part in hit_parts)


def mentions_hint(text):
    """2.11: a training target never mentions the hint (case-insensitive word start "hint")."""
    return bool(HINT_WORD.search(text))


def answer_in(answer, parts):
    """2.14: whether the answer string (as tokens) lies in any of the visible parts."""
    if not answer:
        return False
    words = alias_tokens(answer)
    if not words:
        return False
    text = " " + " ".join(words) + " "
    return any(text in doc_token_string(part) for part in parts)
