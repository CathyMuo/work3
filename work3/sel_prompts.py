"""sel_diag_v1 section 2.6: the frozen prompt texts and how the evidence is laid out in them.

Every template is ASCII and verbatim from the protocol. Token counting is injected (count(text) -> int) so the same
code runs with the real tokenizer on the factory machine and with a character counter in the tests.
"""

from work3.rspo_text import TEMPLATE, information_block, prompt_question

BLOCK_TOKENS = 500  # per candidate's documents (as one observation of the agent contract)
PROMPT_TOKENS = 6144  # the whole adjudication prompt
NOCAND_DOCS = 6
FORCED_PREFIX = "\n<answer>"
FORCED_TOKENS = 64
FORCED_STOP = "</answer>"  # v1.2: the forced turn stops only at </answer> (2.6), never at </search>
FORCED_NOT_ANSWER = ("<search>", "</search>", "<information>", "</information>")  # v1.2: a search is no answer
FREE_TOKENS = 500
CHS_SEARCHES = 2
POOL_DOCS_CHS = 2

ADJ = ("Answer the given question. Different attempts proposed the candidate answers below, each with documents "
       "retrieved for it. You must conduct reasoning inside <think> and </think> first. Then decide which candidate, "
       "if any, the documents support, and provide the final answer inside <answer> and </answer>, without detailed "
       "illustrations. The final answer may be one of the candidates or a different answer. For example, "
       "<answer> Beijing </answer>. Question: {question}\n{blocks}")
CHS_SENTENCE = ("You may call a search engine by <search> query </search> at most 2 times to check the candidates, "
                "and it will return the top searched results between <information> and </information>.")
ADJ_SECOND_SENTENCE = ("Different attempts proposed the candidate answers below, each with documents retrieved for "
                       "it.")
NOCAND = ("Answer the given question using the documents below. You must conduct reasoning inside <think> and "
          "</think> first, and then provide the final answer inside <answer> and </answer>, without detailed "
          "illustrations. For example, <answer> Beijing </answer>. Question: {question}\nDocuments:\n{docs}")
USC = ("Answer the given question. Different attempts gave the answers below. You must conduct reasoning inside "
       "<think> and </think> first. Then select the answer that is most consistent with the others and provide it "
       "inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. "
       "Question: {question}\nAnswers:\n{answers}")
CANDIDATE_BLOCK = "\nCandidate {i}: {surface}\nDocuments for candidate {i}:\n{docs}"


def chs_template():
    """ADJ with the search sentence inserted after its second sentence (section 2.12)."""
    anchor = ADJ_SECOND_SENTENCE + " "
    if anchor not in ADJ:
        raise ValueError("the ADJ template lost its second sentence")
    return ADJ.replace(anchor, anchor + CHS_SENTENCE + " ", 1)


CHS = chs_template()


def doc_lines(contents_list):
    """information_block without its tags: "Doc j(Title: t) text\\n" per document; "(none)\\n" without documents."""
    if not contents_list:
        return "(none)\n"
    parts = []
    for j, contents in enumerate(contents_list, 1):
        lines = contents.split("\n")
        title, text = lines[0], "\n".join(lines[1:])
        parts.append(f"Doc {j}(Title: {title}) {text}\n")
    return "".join(parts)


def clip_docs(contents_list, count, clip_tokens, limit=BLOCK_TOKENS):
    """Drop documents from the end until the block fits `limit` tokens; a single document longer than the limit is
    cut to its first tokens (clip_tokens(text, n) -> text). v1.2: the length is that of the rendered block (with its
    "Doc 1(Title: ...)" head), so the block itself never exceeds `limit`."""
    docs = list(contents_list)
    while len(docs) > 1 and count(doc_lines(docs)) > limit:
        docs.pop()
    if docs and count(doc_lines(docs)) > limit:
        keep = limit
        while True:
            clipped = clip_tokens(docs[0], keep)
            excess = count(doc_lines([clipped])) - limit
            if excess <= 0 or keep <= 1:
                break
            keep = max(1, keep - excess)
        docs = [clipped]
    return docs


def forced_answer_text(text):
    """v1.2: the answer of the forced turn (2.6): the generation before </answer>, stripped; a generation that is a
    search (or an observation) instead of an answer counts as no answer (bottom)."""
    answer = text.split(FORCED_STOP)[0].strip()
    if any(tag in answer for tag in FORCED_NOT_ANSWER):
        return "", True
    return answer, False


def adjudication_prompt(question, cands, evidence, count, clip_tokens, template=ADJ, limit=PROMPT_TOKENS):
    """cands in prompt order (already shuffled), evidence: {key: [contents ...]}. Candidates are dropped by votes
    (fewest first, later in H first) until the prompt fits; returns (prompt, kept candidates)."""
    blocks = {cand["key"]: clip_docs(evidence.get(cand["key"], []), count, clip_tokens) for cand in cands}
    kept = list(cands)
    while True:
        text = template.format(question=prompt_question(question), blocks="".join(
            CANDIDATE_BLOCK.format(i=i, surface=cand["surface"], docs=doc_lines(blocks[cand["key"]]))
            for i, cand in enumerate(kept, 1)))
        if count(text) <= limit or len(kept) == 1:
            return text, kept
        drop = min(range(len(kept)), key=lambda index: (kept[index]["votes"], -kept[index].get("rank", index)))
        kept.pop(drop)


def nocand_prompt(question, docs):
    return NOCAND.format(question=prompt_question(question), docs=doc_lines(docs[:NOCAND_DOCS]).rstrip("\n")
                         if docs else "(none)")


def usc_prompt(question, answers):
    return USC.format(question=prompt_question(question),
                      answers="".join(f"{n}. {answer}\n" for n, answer in enumerate(answers, 1)))


def hyp_query(question, surface):
    """The fixed template query of HYP evidence (2.5): the question, a space and the candidate's surface string."""
    return prompt_question(question) + " " + surface


def agent_prompt(question):
    return TEMPLATE.format(question=prompt_question(question))


def egs_prefix(turns, contents_of_query):
    """The assistant prefix of one trajectory: "<search> q </search>" plus its replayed observation per executed
    search, then "<answer>". turns: [{"action", "query"}]; contents_of_query(query) -> [contents of the top 3]."""
    parts = []
    for turn in turns:
        if turn.get("action") == "search" and turn.get("query"):
            parts.append(f"<search> {turn['query']} </search>" + information_block(contents_of_query(turn["query"])))
    return "".join(parts) + "<answer>"


CLOSED_PREFIX = "<answer>"


def egs_continuation(surface):
    return " " + surface + " </answer>"


def is_ascii_all():
    return all(text.isascii() for text in (ADJ, CHS, NOCAND, USC, CANDIDATE_BLOCK, FORCED_PREFIX))
