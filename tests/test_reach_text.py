"""reach_diag_v1 sections 2.5-2.8: the text rules (reach_text)."""

import unittest

from work3 import reach_text as rt
from work3.rspo_text import classify_answers, information_block, prompt_question

QUESTION = "Which topic is unrelated here?"
GOLD = ["zzz qqq"]


def kept(text, question=QUESTION, golden=GOLD):
    return [span for span in rt.spans(text) if rt.keep_span(span, question, golden)]


def chars(text):
    return list(text)


class Spans(unittest.TestCase):
    def test_protocol_examples(self):
        first = "The film was directed by Christopher Nolan, who was born in London. Based on this, I should search " \
                "for Nolan."
        self.assertEqual(rt.spans(first), ["Christopher Nolan", "London", "I", "Nolan"])
        self.assertEqual(kept(first), ["Christopher Nolan", "London", "Nolan"])
        second = "He attended the University of California, Berkeley and met J. K. Rowling in St. Louis."
        self.assertEqual(kept(second), ["University of California", "Berkeley", "J K Rowling", "St Louis"])
        third = 'She wrote the novel "the remains of the day" in 1989.'
        self.assertEqual(kept(third), ["the remains of the day"])

    def test_connectors_and_breaks(self):
        self.assertEqual(kept("We saw the Duke of York yesterday."), ["Duke of York"])
        self.assertEqual(kept("We saw the Bank of the West today."), ["Bank of the West"])
        # three connectors in a row are more than the two that may be skipped
        self.assertEqual(kept("We saw Bank of the de la West today."), ["Bank", "West"])
        self.assertEqual(kept("We met Mary (Jones) there."), ["Mary", "Jones"])

    def test_sentence_initial_rules(self):
        self.assertEqual(kept("However John Smith left early."), ["John Smith"])
        self.assertEqual(kept("Paris is big."), [])  # one sentence-initial word
        self.assertEqual(kept("It rained. Then Anna Bell came."), ["Anna Bell"])
        self.assertEqual(kept("However the man came."), [])  # left without a capital first word

    def test_six_words_at_most(self):
        self.assertEqual(kept("We met Alpha Beta Gamma Delta Epsilon Zeta Eta there."),
                         ["Alpha Beta Gamma Delta Epsilon Zeta"])

    def test_quoted_spans(self):
        self.assertEqual(rt.spans('He said "one two three four five six seven eight nine" then.'), [])
        self.assertEqual(rt.spans('Read "small things" today.'), ["small things"])


class Filters(unittest.TestCase):
    def test_four_filters(self):
        self.assertFalse(rt.keep_span("Al", QUESTION, GOLD))  # (a) fewer than 3 characters after norm
        self.assertFalse(rt.keep_span("Unrelated", QUESTION, GOLD))  # (b) inside the question
        self.assertFalse(rt.keep_span("Christopher Nolan", QUESTION, ["Christopher Nolan"]))  # (c) equal
        self.assertFalse(rt.keep_span("Nolan", QUESTION, ["Christopher Nolan"]))  # (c) inside an alias
        self.assertFalse(rt.keep_span("Christopher Nolan Films", QUESTION, ["Christopher Nolan"]))  # (c) holds it
        self.assertFalse(rt.keep_span("Which", "Unrelated?", GOLD))  # (d) one control word
        self.assertTrue(rt.keep_span("Which Way", "Unrelated?", GOLD))
        self.assertTrue(rt.keep_span("London", QUESTION, GOLD))


class Candidates(unittest.TestCase):
    def test_order_sources_and_dedupe(self):
        heads = [rt.head_of("<think> I think Alpha Centauri matters. </think>\n<search> x </search>")]
        shown = ['"Beta Page"\nWe know Gamma Ray is here and Alpha Centauri too.']
        found = rt.candidates(heads, shown, QUESTION, GOLD)
        self.assertEqual([(c["e"], c["source"]) for c in found],
                         [("Alpha Centauri", "think"), ("Beta Page", "title"), ("Gamma Ray", "passage")])

    def test_sixteen_at_most(self):
        names = [f"Name{chr(65 + i)} Person" for i in range(20)]
        head = "We met " + ", ".join(names) + " today."
        self.assertEqual(len(rt.candidates([head], [], QUESTION, GOLD)), rt.MAX_CANDIDATES)

    def test_passage_with_most_overlap_and_its_tie(self):
        question = "Which river flows through Cairo?"
        low = '"Doc A"\nWe saw Alpha Place here.'
        high = '"Doc B"\nThe river through Cairo passes Beta Place.'
        found = rt.candidates([], [low, high], question, GOLD)
        self.assertIn(("Beta Place", "passage"), [(c["e"], c["source"]) for c in found])
        self.assertNotIn(("Alpha Place", "passage"), [(c["e"], c["source"]) for c in found])
        tie = rt.candidates([], [low, '"Doc C"\nWe saw Gamma Place here.'], question, GOLD)
        self.assertIn(("Alpha Place", "passage"), [(c["e"], c["source"]) for c in tie])

    def test_title_quotes(self):
        self.assertEqual(rt.title_of('"Inception (film)"\nbody'), "Inception (film)")
        self.assertEqual(rt.title_of(' Plain \nbody'), "Plain")


class Templates(unittest.TestCase):
    def test_relation_drops_title_words(self):
        question = "Who directed the film Inception in 2010"
        words = [word for word in prompt_question(question).split() if word != "Inception"]
        self.assertEqual(rt.relation(question, ["Inception"]), " ".join(words))
        self.assertEqual(rt.relation(question, []), prompt_question(question))
        self.assertIsNone(rt.relation("Inception film", ["Inception"]))  # one word left
        self.assertIsNone(rt.relation("Inception", ["Inception"]))

    def test_void_unusable_repeated_and_cap(self):
        matchable = classify_answers(["Christopher Nolan"])["matchable"]
        cands = [{"e": "Christopher Nolan Films"}, {"e": "Emma Thomas"}, {"e": "Emma Thomas"}]
        cands, found = rt.queries(cands, None, matchable)
        self.assertIsNone(cands[0]["q1"])
        self.assertIsNone(cands[1]["q2"])  # rel is None: T2 unusable
        self.assertEqual([(q["q"], q["cand"], q["template"]) for q in found], [("Emma Thomas", 1, 1)])
        many = [{"e": f"Person{chr(65 + i)} Name"} for i in range(20)]
        _, found = rt.queries(many, "who is it", matchable)
        self.assertEqual(len(found), rt.MAX_QUERIES)
        self.assertEqual([q["template"] for q in found[:2]], [1, 2])
        self.assertTrue(rt.void("about christopher nolan", matchable))

    def test_leak_bits(self):
        self.assertAlmostEqual(rt.leak_bits(32), 6.044394119358453)


class Strings(unittest.TestCase):
    def test_frozen_strings(self):
        self.assertEqual(rt.relabel("Emma Thomas", "Emma Thomas producer"),
                         "<think> I need to find more information about Emma Thomas. </think>\n\n"
                         "<search> Emma Thomas producer </search>")
        self.assertEqual(rt.hint_r0("Paris", "France"),
                         '\nHint: the answer to the question is "Paris". The document titled "France" above states '
                         'it. In your reasoning, quote the sentence from that document that states the answer.\n')
        self.assertEqual(rt.hint_me(["Paris", "City of Light"]), '\nHint: the answer to the question is "Paris".\n')

    def test_hint_alias_order(self):
        visible = '"France"\nThe capital is Paris and the City of Light.'
        self.assertEqual(rt.hint_alias(["Lutetia", "City of Light", "Paris"], visible), "City of Light")
        self.assertIsNone(rt.hint_alias(["Lyon"], visible))


class Placement(unittest.TestCase):
    def test_uncut_block(self):
        contents = ['"T"\nshort text', '"U"\nmore text']
        block = information_block(contents)
        out = rt.hinted_block(contents, False, chars(block), "HINT", chars)
        self.assertEqual("".join(out), block[:-len(rt.INFO_CLOSE)] + "HINT" + rt.INFO_CLOSE)

    def test_cut_block(self):
        contents = ['"T"\n' + "long " * 50]
        original = chars(information_block(contents))[:30]
        out = rt.hinted_block(contents, True, original, "HINT", chars)
        self.assertEqual(out, original + chars("HINT" + rt.INFO_CLOSE))


class Citations(unittest.TestCase):
    PART = '"Doc"\nalpha beta gamma delta epsilon zeta eta theta iota kappa'

    def test_seven_words_fail_eight_pass(self):
        seven = "<think> alpha beta gamma delta epsilon zeta eta </think>\n<answer> x </answer>"
        eight = "<think> so alpha beta gamma delta epsilon zeta eta theta </think>\n<answer> x </answer>"
        self.assertFalse(rt.cites(seven, [self.PART]))
        self.assertTrue(rt.cites(eight, [self.PART]))

    def test_words_inside_the_action_do_not_count(self):
        text = "<think> no </think>\n<answer> alpha beta gamma delta epsilon zeta eta theta </answer>"
        self.assertFalse(rt.cites(text, [self.PART]))

    def test_mentions_hint(self):
        self.assertTrue(rt.mentions_hint("As the HINT says"))
        self.assertTrue(rt.mentions_hint("the hints say"))
        self.assertFalse(rt.mentions_hint("a chintz sofa"))


class Classes(unittest.TestCase):
    def test_f1_boundary_and_substring(self):
        self.assertTrue(rt.f1_at_least_half("red blue", "red green"))  # 4*1 >= 2 + 2
        self.assertFalse(rt.f1_at_least_half("red blue black", "red green"))  # 4*1 < 3 + 2
        self.assertTrue(rt.looks_like_mismatch("Nolan", ["Christopher Nolan"]))
        self.assertFalse(rt.looks_like_mismatch("Spielberg", ["Christopher Nolan"]))

    def test_order(self):
        golden = ["Christopher Nolan"]
        hit = {"t": 1, "action": "search", "shown": [1], "hit": True, "hit_strict": True, "text": ""}
        miss = {"t": 1, "action": "search", "shown": [1], "hit": False, "hit_strict": False, "text": ""}
        unexecuted = {"t": 5, "action": "search", "shown": None, "hit": True, "text": ""}
        self.assertEqual(rt.sample_class({"answer": None, "em": 0, "turns": [hit]}, golden), "NOANS")
        self.assertEqual(rt.sample_class({"answer": "x", "em": 1, "turns": [hit]}, golden), "CORRECT")
        self.assertEqual(rt.sample_class({"answer": "no", "em": 0, "turns": [hit]}, ["yes"]), "INELIG")
        self.assertEqual(rt.sample_class({"answer": "Nolan", "em": 0, "turns": [hit]}, golden), "R0M")
        self.assertEqual(rt.sample_class({"answer": "Spielberg", "em": 0, "turns": [hit]}, golden), "R0E")
        self.assertEqual(rt.sample_class({"answer": "Spielberg", "em": 0, "turns": [miss, unexecuted]}, golden),
                         "ME")

    def test_answer_turn(self):
        record = {"turns": [{"t": 1, "text": "<search> q </search>"}, {"t": 2, "text": "<answer> a </answer>"}]}
        self.assertEqual(rt.answer_turn(record), 2)
        self.assertIsNone(rt.answer_turn({"turns": [{"t": 1, "text": "<search> q </search>"}]}))

    def test_answer_in(self):
        self.assertTrue(rt.answer_in("Paris", ['"France"\nThe capital is Paris.']))
        self.assertFalse(rt.answer_in("Lyon", ['"France"\nThe capital is Paris.']))
        self.assertFalse(rt.answer_in(None, ['"France"\nParis']))


if __name__ == "__main__":
    unittest.main()
