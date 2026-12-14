"""sel_diag_v1 section 2.6: the frozen templates and the evidence layout (sel_prompts)."""

import unittest

from work3 import sel_prompts
from work3.sel_prompts import (ADJ, CHS, CHS_SENTENCE, adjudication_prompt, clip_docs, doc_lines, egs_continuation,
                               egs_prefix, nocand_prompt, usc_prompt)


def count(text):
    return len(text)


def clip(text, limit):
    return text[:limit]


class Templates(unittest.TestCase):
    def test_ascii_and_verbatim_starts(self):
        self.assertTrue(sel_prompts.is_ascii_all())
        self.assertTrue(ADJ.startswith("Answer the given question. Different attempts proposed the candidate answers"))
        self.assertIn("Question: {question}\n{blocks}", ADJ)
        self.assertEqual(sel_prompts.FORCED_PREFIX, "\n<answer>")

    def test_chs_sentence_after_the_second_sentence(self):
        self.assertIn("retrieved for it. " + CHS_SENTENCE + " You must conduct reasoning", CHS)
        self.assertEqual(CHS.replace(CHS_SENTENCE + " ", ""), ADJ)

    def test_doc_lines(self):
        self.assertEqual(doc_lines([]), "(none)\n")
        self.assertEqual(doc_lines(["Title A\nbody one", "Title B\nbody two"]),
                         "Doc 1(Title: Title A) body one\nDoc 2(Title: Title B) body two\n")

    def test_clip_docs(self):
        docs = ["T\n" + "x" * 30, "U\n" + "y" * 30, "V\n" + "z" * 30]
        self.assertEqual(len(clip_docs(docs, count, clip, limit=100)), 2)
        single = clip_docs(["T\n" + "x" * 300], count, clip, limit=50)
        # v1.2: the rendered block (with its "Doc 1(Title: T) " head) fits the limit, not only the document
        self.assertEqual(count(doc_lines(single)), 50)
        self.assertTrue(("T\n" + "x" * 300).startswith(single[0]))

    def test_candidates_dropped_until_it_fits(self):
        cands = [{"key": "a", "surface": "Alpha", "votes": 4, "rank": 0},
                 {"key": "b", "surface": "Beta", "votes": 2, "rank": 1},
                 {"key": "c", "surface": "Gamma", "votes": 2, "rank": 2}]
        evidence = {key: ["T\n" + "w" * 200] for key in "abc"}
        text, kept = adjudication_prompt("who", cands, evidence, count, clip, limit=1200)
        self.assertEqual([cand["key"] for cand in kept], ["a", "b"])  # Gamma: fewest votes, later in H
        self.assertIn("Candidate 1: Alpha\nDocuments for candidate 1:\nDoc 1(Title: T) ", text)
        self.assertIn("Question: who?\n", text)

    def test_nocand_usc_and_egs(self):
        self.assertTrue(nocand_prompt("who", []).endswith("Documents:\n(none)"))
        self.assertIn("Answers:\n1. x\n2. x\n3. y\n", usc_prompt("who", ["x", "x", "y"]))
        prefix = egs_prefix([{"action": "search", "query": "q1"}, {"action": "answer", "query": None}],
                            lambda query: ["T\nbody"])
        self.assertTrue(prefix.startswith("<search> q1 </search>\n\n<information>Doc 1(Title: T) body"))
        self.assertTrue(prefix.endswith("<answer>"))
        self.assertEqual(egs_continuation("Paris"), " Paris </answer>")


if __name__ == "__main__":
    unittest.main()
