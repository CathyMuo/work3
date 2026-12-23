"""G0-C, the census of all-wrong groups and the upper bounds (protocol research/protocols/dgr_p1_v1_2.md, section 4) and
the self-teacher premises of F1 (7.2): everything that needs neither a GPU nor the tokenizer library. The same
episodes, decoded greedily, are one of the two evaluations of section 2 (evaluation_row).

- the interaction contract of 1.2, turn by turn as Search-R1's generation.py applies it (Episode, run_episodes);
- the evidence of a trajectory: which of the 50 stored passages of a query hold a gold answer, and which of the
  three shown ones the policy could read after the 500-token cut of the observation;
- the failure classes READ / NEAR / MISS of wrong greedy answers and of all-wrong groups (4.3), the base rates
  (4.4), the bounds U_QTA and U_DGA (4.5), the path check against the official evaluation (4.2);
- the answer span, the two hints and the statistics of the self-teacher (7.2, 7.3);
- the same trajectory record rebuilt from the token ids of a verl run, for the route of 4.2.

A trajectory record: {"panel", "row", "sample" (-1 greedy), "source", "em", "answer", "official", "segments":
[[1 generated | 0 observation, token ids], ...], "kinds", "queries": [{"q", "ids", "scores", "hits", "whole", "seen",
"seen_whole", "obs_tokens"}], ...}; ranks are 1-based. The scoring rules are Search-R1's (work3.rspo_text).
Standard library only; Python 3.9 compatible. GPU work: work3.dgr_census_gpu.
"""

import hashlib
import json
import re
import string

from work3 import dgr_stats
from work3.dgr_stats import SOURCES6
from work3.rspo_text import INVALID_MESSAGE, YES_NO, em_check, normalize_answer, parse_action

CONTRACT_VERSION = "dgr-census-1"
MAX_TURNS, MAX_NEW, MAX_OBS, MAX_CONTEXT, MAX_RESPONSE = 4, 500, 500, 4096, 4096
SHOWN, POOL = 3, 50
SAMPLES, GREEDY = 5, -1
TEMPERATURE, TOP_P = 1.0, 0.95  # verl's rollout: temperature 1 (1.2) and the top_p of its default configuration
PHI_PATH, DEM_PATH = 0.03, 1.0  # 4.2
RANK_MAX = 3                    # 4.5
U_QTA_MIN, U_DGA_MIN = 1.0, 0.8
PI_DEAD_MIN = 0.20              # 4.6
AUC_MIN, NEGATIVE_MIN = 0.85, 0.80  # 7.2
E_SCALE = 2.0                   # 7.3
POSITION_AGREEMENT_MIN = 0.80   # implementation check of the scoring positions, see position_check
CLASSES = ("READ", "NEAR", "MISS")
VARIANTS = ("main", "untruncated", "whole_word")
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = str.maketrans("", "", string.punctuation)
OPEN, HINT_NONE = "<answer>", "Hint: none."
SEARCH_OPEN, ANSWER_CHARS = "<search>", 200  # as the validation recorder of work3.dgr_verl counts and cuts


class CensusError(ValueError):
    """Inputs the census cannot evaluate."""


# ----------------------------------------------------------------------------- the interaction contract (1.2)

def cut_generated(text):
    """generation.py, _postprocess_responses: a turn ends at its first </search>, else at its first </answer>."""
    for tag in ("</search>", "</answer>"):
        if tag in text:
            return text.split(tag)[0] + tag
    return text


def observation(contents):
    """The observation of a search as generation.py writes it, and per passage the character range (title and text,
    without the "Doc n(Title: " header) it covers in that string."""
    body, spans = "", []
    for number, content in enumerate(contents, 1):
        title, _, text = content.partition("\n")
        header = f"Doc {number}(Title: "
        spans.append((len(body) + len(header), len(body) + len(header) + len(title) + 2 + len(text)))
        body += f"{header}{title}) {text}\n"
    prefix, lead = "\n\n<information>", len(body) - len(body.lstrip())
    shown = body.strip()
    offset = len(prefix) - lead
    limit = len(prefix) + len(shown)
    return (prefix + shown + "</information>\n\n",
            [(min(start + offset, limit), min(end + offset, limit)) for start, end in spans])


def request_seed(panel, row, sample, turn):
    text = f"{CONTRACT_VERSION}|{panel}|{row}|{sample}|{turn}"
    return int(hashlib.sha256(text.encode("ascii")).hexdigest()[:8], 16)


def official_answer(text):
    """qa_em.extract_solution on prompt plus response: the last pair, None with fewer than two. The prompt itself
    holds two pairs, so a response without an answer is judged by the prompt's example answer."""
    found = ANSWER.findall(text)
    return found[-1].strip() if len(found) > 1 else None


# ----------------------------------------------------------------------------- evidence (4.3)

def fast_normalize(text):
    """rspo_text.normalize_answer (Search-R1's EM normalisation), fast enough for millions of passages."""
    return " ".join(ARTICLES.sub(" ", text.lower().translate(PUNCTUATION)).split())


class Golds:
    """The gold answers of a question for matching inside passages; empty normalised answers match nothing."""

    def __init__(self, answers):
        self.plain = sorted({fast_normalize(answer) for answer in answers} - {""})
        self.words = [f" {answer} " for answer in self.plain if answer not in YES_NO]

    def match(self, text):
        """(substring match, whole-word match without yes and no) in one passage."""
        text = fast_normalize(text)
        padded = f" {text} "
        return any(answer in text for answer in self.plain), any(answer in padded for answer in self.words)


def describe_search(query, result, golds, codec):
    """One executed search: (record, token ids of the observation after the cut). `result` holds POOL passages as
    [(id, contents, score)]; the first SHOWN are shown."""
    if len(result) != POOL:
        raise CensusError(f"{len(result)} passages for a query, {POOL} expected")
    record = {"q": query, "ids": [str(item[0]) for item in result],
              "scores": [round(float(item[2]), 6) for item in result], "hits": [], "whole": [], "seen": [],
              "seen_whole": []}
    for rank, item in enumerate(result, 1):
        plain, whole = golds.match(item[1])
        record["hits"] += [rank] * plain
        record["whole"] += [rank] * whole
    text, spans = observation([item[1] for item in result[:SHOWN]])
    ids, offsets = codec.offsets(text)
    record["obs_tokens"] = len(ids)
    end = len(text) if len(ids) <= MAX_OBS else offsets[MAX_OBS - 1][1]
    for rank, (start, stop) in enumerate(spans, 1):
        plain, whole = golds.match(text[start:min(stop, end)]) if start < end else (False, False)
        record["seen"] += [rank] * plain
        record["seen_whole"] += [rank] * whole
    return record, codec.strip_pad(ids[:MAX_OBS])


def visible(record, variant="main"):
    """Evidence is visible: a passage shown to the policy holds a gold answer. main: within the part it could read;
    untruncated: anywhere in the three passages; whole_word: as main, whole words only and never yes or no."""
    if variant == "untruncated":
        return any(rank <= SHOWN for query in record["queries"] for rank in query["hits"])
    key = "seen_whole" if variant == "whole_word" else "seen"
    return any(query[key] for query in record["queries"])


def near(record, variant="main"):
    key = "whole" if variant == "whole_word" else "hits"
    return any(SHOWN < rank <= POOL for query in record["queries"] for rank in query[key])


def evidence_class(records, variant="main"):
    """4.3 for one wrong greedy trajectory ([record]) or an all-wrong group (its five records)."""
    if any(visible(record, variant) for record in records):
        return "READ"
    return "NEAR" if any(near(record, variant) for record in records) else "MISS"


# ----------------------------------------------------------------------------- one trajectory

class Episode:
    """The state of one question under one sample: `context` is what the policy reads next, `segments` the response."""

    def __init__(self, item, sample, codec):
        self.item, self.sample, self.codec = item, sample, codec
        self.prompt_text = codec.chat(item["content"])
        self.prompt_ids = codec.encode(self.prompt_text)
        if len(self.prompt_ids) > MAX_CONTEXT:
            raise CensusError(f"{item['panel']} row {item['row']}: the prompt has {len(self.prompt_ids)} tokens")
        self.context = list(self.prompt_ids)
        self.golds = Golds(item["golds"])
        self.segments, self.kinds, self.queries, self.capped = [], [], [], 0
        self.done, self.pending = False, None

    def seed(self, turn):
        return request_seed(self.item["panel"], self.item["row"], self.sample, turn)

    def _append(self, flag, ids):
        self.segments.append([flag, ids])
        self.context = (self.context + ids)[-MAX_CONTEXT:]

    def take(self, token_ids, final):
        """One generated turn. Returns True when its query has to be searched (observe() must follow)."""
        self.capped += len(token_ids) >= MAX_NEW
        text = cut_generated(self.codec.decode(token_ids))
        self._append(1, self.codec.encode(text))
        kind, content = parse_action(text)
        self.kinds.append(kind)
        if kind == "answer" or final:
            self.done = True
        elif kind == "search":
            self.pending = content
            return True
        else:
            self._append(0, self.codec.encode(INVALID_MESSAGE)[:MAX_OBS])
        return False

    def observe(self, result):
        record, ids = describe_search(self.pending, result, self.golds, self.codec)
        self.queries.append(record)
        self._append(0, ids)
        self.pending = None

    def record(self):
        return finish_record(self.item, self.sample, self.prompt_text, self.segments, self.kinds, self.queries,
                             self.codec, capped=self.capped)


def clip_segments(segments, limit=MAX_RESPONSE):
    """The response as the trainer keeps it: its first `limit` tokens."""
    out, left = [], limit
    for flag, ids in segments:
        if left <= 0:
            break
        out.append([flag, list(ids[:left])])
        left -= len(ids)
    return out


def finish_record(item, sample, prompt_text, segments, kinds, queries, codec, **extra):
    segments = clip_segments(segments)
    response = codec.decode_raw([token for _, ids in segments for token in ids])
    official = official_answer(prompt_text + response)
    span = answer_span(segments, codec)
    return dict(extra, panel=item["panel"], row=item["row"], sample=sample, source=item["source"],
                em=0 if official is None else em_check(official, item["golds"]), official=official,
                answer=span["answer"] if span else None, segments=segments, kinds=kinds, queries=queries,
                searches=len(queries), response_tokens=sum(len(ids) for _, ids in segments))


def evaluation_row(record, position, index, codec):
    """One greedy trajectory as the validation recorder of work3.dgr_verl writes a question (section 2, v1.2): the
    last answer pair of the response text, the <search> tags in it and its length in tokens. EM is the official
    score of prompt plus response, as in the trajectory record. A question without an index has index 0, as in
    verl's dataset."""
    text = codec.decode_raw([token for _, ids in record["segments"] for token in ids])
    answers = ANSWER.findall(text)
    return {"pos": int(position), "source": record["source"], "index": 0 if index is None else int(index),
            "score": float(record["em"]),
            "em": int(record["em"]), "answer": answers[-1].strip()[:ANSWER_CHARS] if answers else None,
            "searches": text.count(SEARCH_OPEN), "response_tokens": record["response_tokens"]}


def run_episodes(episodes, generate, search):
    """Synchronous turns: `generate(episodes, turn)` returns the token ids of each, `search(queries)` the POOL
    passages of each. MAX_TURNS turns with searches, then one last generation without (generation.py)."""
    for turn in range(MAX_TURNS + 1):
        active = [episode for episode in episodes if not episode.done]
        if not active:
            break
        outputs = generate(active, turn)
        waiting = [episode for episode, ids in zip(active, outputs) if episode.take(ids, final=turn == MAX_TURNS)]
        if waiting:
            for episode, result in zip(waiting, search([episode.pending for episode in waiting])):
                episode.observe(result)
    return [episode.record() for episode in episodes]


# ----------------------------------------------------------------------------- records of a verl run (route of 4.2)

def split_runs(ids, runs):
    """[[flag, ids], ...] from a response and the run lengths [[flag, count], ...] of its information mask."""
    segments, position = [], 0
    for flag, count in runs:
        segments.append([1 if flag else 0, list(ids[position:position + count])])
        position += count
    if position != len(ids):
        raise CensusError(f"mask runs cover {position} tokens of {len(ids)}")
    return segments


def executed_queries(segments, codec):
    """(kinds, queries) of a recorded response: a search was executed when an observation follows its turn."""
    kinds, queries = [], []
    for position, (flag, ids) in enumerate(segments):
        if not flag:
            continue
        kind, content = parse_action(codec.decode(ids))
        kinds.append(kind)
        if kind == "search" and position + 1 < len(segments):
            queries.append(content)
    return kinds, queries


def rebuild_records(rows, items, codec, search):
    """Trajectory records from the responses a verl run recorded; the pools come from searching the recorded queries
    again. rows: [(item position, sample, ids, runs, em by verl)]. Returns the records and replay facts."""
    parsed = []
    for position, sample, ids, runs, em in rows:
        segments = split_runs(ids, runs)
        parsed.append((items[position], sample, segments, executed_queries(segments, codec), em))
    results = iter(search([query for _, _, _, (_, queries), _ in parsed for query in queries]))
    records, facts = [], {"queries": 0, "observations_equal": 0, "em_equal": 0, "rows": len(rows)}
    for item, sample, segments, (kinds, queries), em in parsed:
        golds, described = Golds(item["golds"]), []
        seen_ids = {tuple(ids) for flag, ids in segments if not flag}
        for query in queries:
            record, ids = describe_search(query, next(results), golds, codec)
            described.append(record)
            facts["queries"] += 1
            facts["observations_equal"] += tuple(ids) in seen_ids
        record = finish_record(item, sample, codec.chat(item["content"]), segments, kinds, described, codec)
        facts["em_equal"] += record["em"] == em
        records.append(dict(record, em=em))
    return records, facts


# ----------------------------------------------------------------------------- answer span and hints (7.3, 4.5)

def answer_span(segments, codec):
    """The answer span of 7.3: the tokens inside the last <answer>...</answer> of a generated turn, without
    surrounding white space. {"answer", "first", "last" (positions in the response, inclusive; None when no token
    lies inside)} or None without a pair."""
    starts, position = [], 0
    for _, ids in segments:
        starts.append(position)
        position += len(ids)
    for index in range(len(segments) - 1, -1, -1):
        flag, ids = segments[index]
        if not flag:
            continue
        text = codec.decode(ids)
        pairs = list(ANSWER.finditer(text))
        if not pairs:
            continue
        low, high = pairs[-1].span(1)
        found, offsets = codec.offsets(text)
        inside = [k for k, (start, end) in enumerate(offsets)
                  if low <= start and end <= high and text[start:end].strip()] if found == ids else []
        return {"answer": pairs[-1].group(1).strip(), "first": starts[index] + inside[0] if inside else None,
                "last": starts[index] + inside[-1] if inside else None}
    return None


def hinted(content, golds):
    """The user messages of 7.3 with the gold hint and with the empty hint, on a new line after the question."""
    base = content if content.endswith("\n") else content + "\n"
    return f"{base}Hint: the correct answer is {golds[0]}.\n", f"{base}{HINT_NONE}\n"


def answer_opening(prompt_ids, segments, codec):
    """4.5: the policy's context right after the last <answer> it generated. {"context" (token ids), "space" (the
    trajectory writes a space there), "next" (its next token or None)}, or None when it never opened an answer."""
    before = list(prompt_ids)
    found = None
    for flag, ids in segments:
        if flag:
            text = codec.decode(ids)
            cut = text.rfind(OPEN)
            if cut >= 0:
                cut += len(OPEN)
                prefix = codec.encode(text[:cut])
                found = {"context": before[-MAX_CONTEXT:] + prefix, "space": text[cut:cut + 1] == " ",
                         "next": ids[len(prefix)] if ids[:len(prefix)] == prefix and len(ids) > len(prefix) else None}
        before += ids
    return found


def first_tokens(golds, space, codec):
    """First token of every gold answer, written after a space or directly."""
    out = []
    for gold in golds:
        ids = codec.encode((" " if space else "") + gold.strip())
        if gold.strip() and ids[0] not in out:
            out.append(ids[0])
    return out


def telling(gold):
    """The first token of this gold answer says something about it: the answer starts neither with a digit (numbers
    are written digit by digit, after a space the first token is the space alone) nor with an article."""
    words = gold.split()
    return bool(words) and not words[0][0].isdigit() and words[0].lower() not in ("a", "an", "the")


def score_records(records, items, codec, scorer):
    """The scored rows of one chunk of trajectories (4.5 and 7.2). items: {(panel, row): item}. scorer.next_token
    ([(context ids, candidate ids)]) -> [({candidate: rank}, top ids)]; scorer.logprobs([(ids, count)]) -> the
    log-probabilities of the last `count` tokens of each."""
    out, opened, asked, spans, pairs = [], [], [], [], []
    for record in records:
        item = items[(record["panel"], record["row"])]
        key = {"panel": record["panel"], "row": record["row"], "sample": record["sample"]}
        if record["sample"] == GREEDY:
            if record["em"] or evidence_class([record]) != "READ":
                continue
            opening = answer_opening(codec.encode(codec.chat(item["content"])), record["segments"], codec)
            row = dict(key, kind="rank", rank=None, rank_plain=None, rank_any=None, rank_strict=None,
                       top_is_next=None)
            out.append(row)
            if opening:
                plain, space = (first_tokens(item["golds"], flag, codec) for flag in (False, True))
                strict = first_tokens([gold for gold in item["golds"] if telling(gold)], opening["space"], codec)
                opened.append((row, opening, plain, space, strict))
                asked.append((opening["context"], sorted(set(plain + space))))
        elif record["panel"] == "trainp":
            span = answer_span(record["segments"], codec)
            if not span or span["first"] is None:
                continue
            response = [token for _, ids in record["segments"] for token in ids][:span["last"] + 1]
            count = span["last"] - span["first"] + 1
            row = dict(key, kind="teacher", em=record["em"], tokens=count,
                       span_ok=codec.decode(response[-count:]).strip() == span["answer"])
            out.append(row)
            spans.append(row)
            pairs += [(codec.encode(codec.chat(content)) + response, count)
                      for content in hinted(item["content"], item["golds"])]
    if asked:
        for (row, opening, plain, space, strict), (ranks, top) in zip(opened, scorer.next_token(asked)):
            best = {name: min((ranks[token] for token in tokens), default=None) for name, tokens in (
                ("plain", plain), ("space", space), ("any", plain + space), ("strict", strict))}
            row.update(rank=best["space" if opening["space"] else "plain"], rank_plain=best["plain"],
                       rank_any=best["any"], rank_strict=best["strict"], space=opening["space"],
                       top=[codec.decode_raw([token]) for token in top],
                       top_is_next=None if opening["next"] is None else opening["next"] == top[0])
    if pairs:
        values = scorer.logprobs(pairs)
        for index, row in enumerate(spans):
            gold, none = values[2 * index], values[2 * index + 1]
            row.update(s=teacher_score(gold, none), e_mean=(sum(gold) - sum(none)) / len(gold))
    return out


# ----------------------------------------------------------------------------- base rates (4.4)

def group_state(records):
    right = sum(record["em"] for record in records)
    return "dead" if right == 0 else "right" if right == len(records) else "live"


def _share(count, total):
    return 100.0 * count / total if total else None


def _equal_weight(per_source, key):
    values = [per_source[source][key] for source in per_source]
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def base_rates(groups, greedy=None, variant="main"):
    """4.4 for one panel. groups: {row: five records}; greedy: {row: record} or None. Percentages per source and
    their equal-weight means; shares inside all-wrong groups or wrong answers leave out sources without any."""
    sources = {}
    for row, records in groups.items():
        sources.setdefault(records[0]["source"], []).append(row)
    order = [source for source in SOURCES6 if source in sources] + sorted(set(sources) - set(SOURCES6))
    out = {}
    for source in order:
        rows = sources[source]
        states = {row: group_state(groups[row]) for row in rows}
        dead = [row for row in rows if states[row] == "dead"]
        classes = [evidence_class(groups[row], variant) for row in dead]
        entry = {"n": len(rows), "dead_n": len(dead)}
        for state in ("dead", "live", "right"):
            entry[state] = _share(sum(1 for value in states.values() if value == state), len(rows))
        for name in CLASSES:
            entry["dead_" + name] = _share(classes.count(name), len(dead))
        counts = [record["searches"] for row in rows for record in groups[row]]
        entry["searches_mean"] = sum(counts) / len(counts)
        entry["sample_em"] = _share(sum(record["em"] for row in rows for record in groups[row]), len(counts))
        if greedy is not None:
            wrong = [greedy[row] for row in rows if not greedy[row]["em"]]
            classes = [evidence_class([record], variant) for record in wrong]
            entry.update(greedy_em=_share(len(rows) - len(wrong), len(rows)), wrong_n=len(wrong),
                         greedy_searches_mean=sum(greedy[row]["searches"] for row in rows) / len(rows),
                         greedy_no_answer=_share(sum(greedy[row]["answer"] is None for row in rows), len(rows)))
            for name in CLASSES:
                entry["wrong_" + name] = _share(classes.count(name), len(wrong))
        out[source] = entry
    keys = [key for key in out[order[0]] if key not in ("n", "dead_n", "wrong_n")]
    return {"sources": out, "equal_weight": {key: _equal_weight(out, key) for key in keys}}


# ----------------------------------------------------------------------------- path check (4.2)

def path_check(em, official_em, sources):
    """4.2: flip rate of the greedy EM against the official evaluation on the same questions and the difference of
    the six-set equal-weight EM. em, official_em, sources: {row: value}. Since v1.2 the official evaluation is the
    official greedy path on these questions."""
    if set(em) != set(official_em) or set(em) != set(sources) or not em:
        raise CensusError("the two evaluations cover different questions")
    panel = {}
    for row in sorted(em):
        panel.setdefault(sources[row], []).append(row)
    phi = dgr_stats.flip_rate(em, official_em, sorted(em))
    difference = dgr_stats.m6(em, panel) - dgr_stats.m6(official_em, panel)
    return {"rows": len(em), "flips": sum(em[row] != official_em[row] for row in em), "phi": phi,
            "em": dgr_stats.m6(em, panel), "em_official": dgr_stats.m6(official_em, panel),
            "em_difference": difference, "phi_max": PHI_PATH, "em_difference_max": DEM_PATH,
            "consistent": phi <= PHI_PATH and abs(difference) <= DEM_PATH}


# ----------------------------------------------------------------------------- bounds (4.5)

def probability(flags_by_source):
    """P(event) in percent under equal weight of the six sources; {source: [flags]}."""
    missing = [source for source in SOURCES6 if not flags_by_source.get(source)]
    if missing:
        raise CensusError(f"no questions of {missing}")
    return 100.0 * sum(sum(map(bool, flags_by_source[source])) / len(flags_by_source[source])
                       for source in SOURCES6) / len(SOURCES6)


def event_rates(greedy, variant="main", converted=None):
    """The probabilities 4.5 needs, in percent, from the S-sub greedy trajectories. converted(row): the gold first
    token ranks within RANK_MAX (asked for the wrong READ trajectories only)."""
    names = ("visible", "visible_right", "near", "read") + (("read_converted",) if converted else ())
    events = {name: {} for name in names}
    for row, record in greedy.items():
        shown, wrong = visible(record, variant), not record["em"]
        kind = evidence_class([record], variant) if wrong else None
        flags = {"visible": shown, "visible_right": shown and not wrong, "near": kind == "NEAR", "read": kind == "READ",
                 "read_converted": bool(converted) and kind == "READ" and converted(row)}
        for name in names:
            events[name].setdefault(record["source"], []).append(flags[name])
    p = {name: probability(flags) for name, flags in events.items()}
    p["a_vis"] = p["visible_right"] / p["visible"] if p["visible"] else 0.0
    return p


def bounds(greedy, ranks, rank_key="rank"):
    """4.5. ranks: {row: {rank_key: best rank of a gold first token, None without an opened answer}} for the wrong
    READ trajectories. Conditional probabilities are taken under the same equal weighting as the rest."""
    def converted(row):
        if row not in ranks:
            raise CensusError(f"row {row} (READ) was not scored")
        rank = ranks[row][rank_key]
        return rank is not None and rank <= RANK_MAX

    p = event_rates(greedy, "main", converted)
    rho = p["read_converted"] / p["read"] if p["read"] else 0.0
    u_qta, u_dga = p["near"] * p["a_vis"], p["read"] * rho
    return {"p_visible": p["visible"], "a_vis": p["a_vis"], "p_wrong_near": p["near"], "p_wrong_read": p["read"],
            "rho_conv": rho, "U_QTA": u_qta, "U_DGA": u_dga, "U_QTA_min": U_QTA_MIN, "U_DGA_min": U_DGA_MIN,
            "qta_ok": u_qta >= U_QTA_MIN, "dga_ok": u_dga >= U_DGA_MIN}


def position_check(ranks):
    """The scoring positions line up with the generation: where the scored context reproduces the trajectory's
    tokens, the policy's top token under fp32 is almost always the token the greedy run wrote next."""
    known = [row["top_is_next"] for row in ranks.values() if row.get("top_is_next") is not None]
    share = sum(known) / len(known) if known else None
    return {"checked": len(known), "agreement": share, "min": POSITION_AGREEMENT_MIN,
            "ok": share is None or share >= POSITION_AGREEMENT_MIN}


# ----------------------------------------------------------------------------- self-teacher (7.2)

def teacher_score(gold_logprobs, none_logprobs):
    """s of 7.2: the mean over the answer span of clip(e / 2, -1, 1), e = log p(gold hint) - log p(empty hint)."""
    if not gold_logprobs or len(gold_logprobs) != len(none_logprobs):
        raise CensusError("the two scorings of an answer span differ in length or are empty")
    values = [max(-1.0, min(1.0, (a - b) / E_SCALE)) for a, b in zip(gold_logprobs, none_logprobs)]
    return sum(values) / len(values)


def auc(positive, negative):
    """P(positive > negative) + P(equal) / 2, from mid-ranks."""
    if not positive or not negative:
        return None
    values = sorted([(value, 1) for value in positive] + [(value, 0) for value in negative])
    total, start = 0.0, 0
    while start < len(values):
        end = start
        while end < len(values) and values[end][0] == values[start][0]:
            end += 1
        total += sum(flag for _, flag in values[start:end]) * (start + 1 + end) / 2.0
        start = end
    count = len(positive)
    return (total - count * (count + 1) / 2.0) / (count * len(negative))


def deciles(values):
    """The 10, 50 and 90 percent points (nearest rank), for the report."""
    values = sorted(values)
    return [values[max(0, -(-len(values) * share // 10) - 1)] for share in (1, 5, 9)] if values else None


def teacher_validity(groups, scores, variant="main"):
    """7.2 on the TRAIN-P samples. scores: {(row, sample): s} for the trajectories with an answer span."""
    right, wrong, read, unscored = [], [], [], 0
    for row, records in groups.items():
        read_dead = group_state(records) == "dead" and evidence_class(records, variant) == "READ"
        for record in records:
            s = scores.get((row, record["sample"]))
            if s is None:
                unscored += 1
                continue
            (right if record["em"] else wrong).append(s)
            if read_dead:
                read.append(s)
    area = auc(right, wrong)
    negative = sum(s < 0 for s in read) / len(read) if read else None
    return {"right_n": len(right), "wrong_n": len(wrong), "unscored": unscored, "auc": area, "auc_min": AUC_MIN,
            "s_right_mean": sum(right) / len(right) if right else None, "s_right_deciles": deciles(right),
            "s_wrong_mean": sum(wrong) / len(wrong) if wrong else None, "s_wrong_deciles": deciles(wrong),
            "read_dead_wrong_n": len(read), "s_read_dead_deciles": deciles(read),
            "read_dead_negative": negative, "negative_min": NEGATIVE_MIN,
            "ok": area is not None and area >= AUC_MIN and negative is not None and negative >= NEGATIVE_MIN}


# ----------------------------------------------------------------------------- the report

def group_records(records):
    """({row: records by sample}, {row: greedy record}) of one panel."""
    groups, greedy = {}, {}
    for record in records:
        if record["sample"] == GREEDY:
            greedy[record["row"]] = record
        else:
            groups.setdefault(record["row"], []).append(record)
    for row, members in groups.items():
        members.sort(key=lambda record: record["sample"])
        if [record["sample"] for record in members] != list(range(SAMPLES)):
            raise CensusError(f"row {row}: samples {[record['sample'] for record in members]}")
    return groups, greedy


def analyse(records, ranks, teacher, pi_dead_train):
    """Everything 4.4, 4.5 and 7.2 ask for. records: all trajectories; ranks: {S-sub row: rank row}; teacher:
    {(TRAIN-P row, sample): s}; pi_dead_train: the dry run's share (4.6)."""
    ssub, greedy = group_records([record for record in records if record["panel"] == "ssub"])
    trainp, _ = group_records([record for record in records if record["panel"] == "trainp"])
    if set(ssub) != set(greedy):
        raise CensusError("the S-sub samples and greedy runs cover different questions")
    main = bounds(greedy, ranks)
    validity = teacher_validity(trainp, teacher)
    readings = {}
    for key in ("rank_plain", "rank_any", "rank_strict"):  # strict: only the gold answers telling() accepts count
        other = bounds(greedy, ranks, key)
        readings["first_token_" + key] = {name: other[name] for name in ("rho_conv", "U_DGA", "dga_ok")}
    for variant in VARIANTS[1:]:  # without rho, which was scored for the READ class of the main reading
        p = event_rates(greedy, variant)
        value = p["near"] * p["a_vis"]
        readings[variant] = {"a_vis": p["a_vis"], "p_wrong_near": p["near"], "p_wrong_read": p["read"],
                             "U_QTA": value, "qta_ok": value >= U_QTA_MIN}
    pi_ok = pi_dead_train is not None and pi_dead_train >= PI_DEAD_MIN
    premises = {"F2_U_QTA": main["qta_ok"], "F1_U_DGA": main["dga_ok"], "F1_pi_dead_train": pi_ok,
                "F1_teacher": validity["ok"]}
    premises.update(F2=premises["F2_U_QTA"], F1=main["dga_ok"] and pi_ok and validity["ok"])
    return {"base_rates": {"ssub": base_rates(ssub, greedy), "trainp": base_rates(trainp)},
            "base_rates_whole_word": {"ssub": base_rates(ssub, greedy, "whole_word"),
                                      "trainp": base_rates(trainp, None, "whole_word")},
            "bounds": main, "bounds_other_readings": readings, "position_check": position_check(ranks),
            "teacher": validity, "pi_dead_train": pi_dead_train, "premises": premises,
            "counts": record_counts(records)}


def record_counts(records):
    """What the records themselves show (reported only)."""
    queries = [query for record in records for query in record["queries"]]
    return {"trajectories": len(records), "queries": len(queries),
            "observations_cut": sum(query["obs_tokens"] > MAX_OBS for query in queries),
            "invalid_turns": sum(record["kinds"].count("invalid") for record in records),
            "empty_queries": sum(not query["q"] for query in queries),
            "no_answer": sum(record["answer"] is None for record in records),
            "right_without_answer": sum(record["answer"] is None and record["em"] == 1 for record in records),
            "official_differs": sum(record["answer"] is not None and record["answer"] != record["official"]
                                    for record in records),
            "turns_at_length_cap": sum(record.get("capped") or 0 for record in records),
            "response_at_cap": sum(record["response_tokens"] >= MAX_RESPONSE for record in records)}


def question_rows(records):
    """The per-question results as strings in ascending row order: greedy EM, the class of a wrong greedy answer,
    the number of right samples and the class of an all-wrong group ("-" where it does not apply)."""
    out = {}
    for panel in ("ssub", "trainp"):
        groups, greedy = group_records([record for record in records if record["panel"] == panel])
        rows = sorted(groups)
        entry = {"rows": rows, "right_of_5": "".join(str(sum(r["em"] for r in groups[row])) for row in rows),
                 "dead_class": "".join(evidence_class(groups[row])[0] if group_state(groups[row]) == "dead" else "-"
                                       for row in rows)}
        if greedy:
            entry["greedy_em"] = "".join(str(greedy[row]["em"]) for row in rows)
            entry["wrong_class"] = "".join("-" if greedy[row]["em"] else evidence_class([greedy[row]])[0]
                                           for row in rows)
        out[panel] = entry
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
