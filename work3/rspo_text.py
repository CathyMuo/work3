"""Pure text rules of the retrieval-smoothing diagnostic (rspo_diag_v1).

Constants, hash keys, the verbatim prompt and observation formats of the Search-R1 v0.3 public training scripts'
interaction contract, EM scoring, answer-string matching and action parsing. Standard library only.

Frozen protocol: research/protocols/rspo_diag_v1.md (sections 2 and 4).
"""

import hashlib
import html
import json
import re
import string
import unicodedata

from work3.answer_prior_text import BM25_STOP, tokens

PROTOCOL = "rspo_diag_v1"
GLOBAL_SEED = 20261203
DATASETS = ("nq", "hotpotqa")
N_PER_DATASET = 1000
G = 5
MAX_SEARCH_TURNS = 4
MAX_NEW_TOKENS = 500
MAX_OBS_TOKENS = 500
MAX_PROMPT_TOKENS = 2048
MAX_MODEL_LEN = 8192
K_SHOW = 3
M_POOL = 50
CAND_PER_PASS = 64
STOP_STRINGS = ("</search>", "</answer>")

# Section 4.4, word for word, including "your want" and the final newline.
TEMPLATE = ("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you "
            "get new information. After reasoning, if you find you lack some knowledge, you can call a search engine "
            "by <search> query </search> and it will return the top searched results between <information> and "
            "</information>. You can search as many times as your want. If you find no further external knowledge "
            "needed, you can directly provide the answer inside <answer> and </answer>, without detailed "
            "illustrations. For example, <answer> Beijing </answer>. Question: {question}\n")
# Section 4.6, item 4: the observation of an invalid action.
INVALID_MESSAGE = ("\nMy previous action is invalid. If I want to search, I should put the query between <search> and "
                   "</search>. If I want to give the final answer, I should put the answer between <answer> and "
                   "</answer>. Let me try again.\n")

ACTION = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
LUCENE_STOP = BM25_STOP
LEADING_ARTICLES = ("a", "an", "the")
YES_NO = ("yes", "no")
ALIAS_MIN_CHARS, STRICT_MIN_CHARS = 3, 5


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def key_hash(*parts):
    """Deterministic ordering key, e.g. key_hash("s1", dataset, qkey)."""
    return sha256_hex(f"{PROTOCOL}|" + "|".join(map(str, parts)))


def question_key(question):
    """Section 4.1, item 2."""
    text = unicodedata.normalize("NFKC", html.unescape(question)).casefold().strip()
    text = text.rstrip("?").strip()
    return sha256_hex(re.sub(r"\s+", " ", text))


def item_key(dataset, qkey):
    return f"{dataset}:{qkey[:16]}"


def request_seed(stage, item, rollout, turn):
    """Section 4.5: the per-request sampling seed; the world is not part of it, so both S2 worlds share seeds."""
    return int(sha256_hex(f"{PROTOCOL}|sample|{GLOBAL_SEED}|{stage}|{item}|{rollout}|{turn}")[:8], 16)


def prompt_question(raw):
    text = raw.strip()
    return text if text.endswith("?") else text + "?"


def user_message(question):
    return TEMPLATE.format(question=question)


def normalize_answer(s):
    """Search-R1's EM normalisation, unchanged."""
    s = s.lower()
    punctuation = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_check(prediction, golden):
    if isinstance(golden, str):
        golden = [golden]
    normalised = normalize_answer(prediction)
    return int(any(normalize_answer(answer) == normalised for answer in golden))


def alias_tokens(alias):
    words = tokens(alias)
    if len(words) >= 2 and words[0] in LEADING_ARTICLES:
        words = words[1:]
    return words


def classify_answers(golden):
    """Section 4.2. "matchable" and "strict" are space-delimited token strings, de-duplicated in order of first
    appearance; "eligible" marks the questions whose answers can be matched against passages."""
    yes_no = any(normalize_answer(answer) in YES_NO for answer in golden)
    matchable, strict = [], []
    for alias in golden:
        if normalize_answer(alias) in YES_NO:
            continue
        words = alias_tokens(alias)
        size = sum(len(word) for word in words)
        if size < ALIAS_MIN_CHARS or (len(words) == 1 and words[0] in LUCENE_STOP):
            continue
        text = " " + " ".join(words) + " "
        if text not in matchable:
            matchable.append(text)
        if size >= STRICT_MIN_CHARS and text not in strict:
            strict.append(text)
    return {"yes_no": yes_no, "matchable": matchable, "strict": strict, "eligible": not yes_no and bool(matchable)}


def doc_token_string(contents):
    return " " + " ".join(tokens(contents)) + " "


def doc_hit(doc_tok, alias_strings):
    return any(alias in doc_tok for alias in alias_strings)


def parse_action(text):
    """The first <search> or <answer> element of one generated turn: (kind, stripped content)."""
    match = ACTION.search(text)
    if match is None:
        return "invalid", None
    return match.group(1), match.group(2).strip()


def extract_answer(texts):
    """The last <answer> element over the generated turns only (never the prompt or observations), or None."""
    found = ANSWER.findall("".join(texts))
    return found[-1].strip() if found else None


def information_block(contents_list):
    """Section 4.6, item 3: the observation of a search, byte for byte as in Search-R1."""
    parts = []
    for j, contents in enumerate(contents_list, 1):
        lines = contents.split("\n")
        title, text = lines[0], "\n".join(lines[1:])
        parts.append(f"Doc {j}(Title: {title}) {text}\n")
    return "\n\n<information>" + "".join(parts).strip() + "</information>\n\n"


def ascii_clip(text, limit):
    """Cut to `limit` characters, then escape to ASCII (JSON string escapes without the quotes)."""
    return json.dumps(str(text)[:limit], ensure_ascii=True)[1:-1]
