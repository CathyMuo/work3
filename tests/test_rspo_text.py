"""rspo_diag_v1: text rules, hash keys and the fixed test vectors."""

import hashlib
import unittest

from work3 import answer_prior_text, p1_agent, rspo_text as t

QUESTION = "who got the first nobel prize in physics"
QKEY = "c6e6747373d81b71235ec19ada439f0b5f3a4cd70e6f4b304df43c6d51130983"
ITEM = "nq:c6e6747373d81b71"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class VectorTest(unittest.TestCase):
    def test_question_key_and_variant(self):
        self.assertEqual(t.question_key(QUESTION), QKEY)
        self.assertEqual(t.question_key("  Who got the first Nobel Prize in Physics?? "), QKEY)
        self.assertEqual(t.question_key("Who  got the first\nnobel prize in &#112;hysics ?"), QKEY)

    def test_item_key_and_sort_keys(self):
        self.assertEqual(t.item_key("nq", QKEY), ITEM)
        self.assertEqual(t.key_hash("s1", "nq", QKEY), "d3b00155bba521cdb799638878caee2ed9927e13e9fa32fa244ef5df025d3117")
        self.assertEqual(t.key_hash("s2n", ITEM), digest("rspo_diag_v1|s2n|" + ITEM))

    def test_request_seeds(self):
        self.assertEqual(t.request_seed("s1", ITEM, 0, 1), 287931288)
        self.assertEqual(t.request_seed("s2", ITEM, 4, 5), 1366894666)

    def test_template(self):
        self.assertEqual(len(t.TEMPLATE.encode("ascii")), 575)
        self.assertEqual(digest(t.TEMPLATE), "325187b4e28848fc12d41dfcb958bf9376b3735630d67686c140b65d1b76d578")
        self.assertEqual(digest(t.user_message(QUESTION + "?")),
                         "1757028af757cbc387e2841b22fd67c6d9d5f73effeb9cdcc9882ad013ef11d3")
        self.assertTrue(t.TEMPLATE.endswith("Question: {question}\n"))
        self.assertIn("as your want.", t.TEMPLATE)

    def test_invalid_message(self):
        self.assertEqual(len(t.INVALID_MESSAGE.encode("ascii")), 218)
        self.assertEqual(digest(t.INVALID_MESSAGE), "2b4e05101bcbf539265251f74e7730289cf105d94dff9a05193061e9b0f050ba")

    def test_information_block(self):
        contents = ['"Wilhelm Röntgen"\nWilhelm Conrad Röntgen was a German physicist.\n'
                    "He won the first Nobel Prize in Physics.",
                    "Nobel Prize in Physics\nThe Nobel Prize in Physics is awarded annually.",
                    '"1901 Nobel Prize"\nThe 1901 prizes were the first.']
        expected = ('\n\n<information>Doc 1(Title: "Wilhelm Röntgen") Wilhelm Conrad Röntgen was a German '
                    "physicist.\nHe won the first Nobel Prize in Physics.\nDoc 2(Title: Nobel Prize in Physics) The "
                    'Nobel Prize in Physics is awarded annually.\nDoc 3(Title: "1901 Nobel Prize") The 1901 prizes '
                    "were the first.</information>\n\n")
        found = t.information_block(contents)
        self.assertEqual(found, expected)
        self.assertEqual(digest(found), "a1b64cceb66ca7c5f4ec2d59d8d8dd79c9e95e69a2e97500131ff87f75efe3a9")


class NormalisationTest(unittest.TestCase):
    CASES = ["", "The Beatles", "a cat", "An Apple a Day", "  Multiple   spaces  here ", "U.S.A.", "AC/DC",
             "Jay-Z", "Hello, World!", "“quoted”", "‘single’", "Bob's car", "the the the",
             "Theater", "banana", "100%", "3.14", "Röntgen", "tab\tand\nnewline", "!!!", "a.n.d", "(1901)",
             "Mr. O'Brien", "yes", "No.", "St. Louis"]

    def test_normalize_matches_search_r1(self):
        self.assertGreaterEqual(len(self.CASES), 20)
        for case in self.CASES:
            self.assertEqual(t.normalize_answer(case), p1_agent.normalize_answer(case), case)

    def test_em_matches_search_r1(self):
        pairs = [(a, b) for a in self.CASES for b in ("the beatles", "A Cat", "usa", "röntgen", "3.14")]
        for prediction, golden in pairs:
            self.assertEqual(t.em_check(prediction, [golden, "zzz"]), p1_agent.em_check(prediction, [golden, "zzz"]))
        self.assertEqual(t.em_check("The Beatles!", ["beatles"]), 1)
        self.assertEqual(t.em_check("Beatle", ["beatles"]), 0)

    def test_tokens_are_the_shared_function(self):
        self.assertIs(t.tokens, answer_prior_text.tokens)
        self.assertEqual(t.tokens("Röntgen Café"), ["rontgen", "cafe"])
        self.assertEqual(t.tokens("Bob's and Anne’s"), ["bob", "and", "anne"])
        self.assertEqual(t.tokens("New-York City"), ["new", "york", "city"])


class MatchableTest(unittest.TestCase):
    def test_short_aliases_are_not_matchable(self):
        for alias in ("U.S.", "UK", "3", "it", "the", "and"):
            self.assertFalse(t.classify_answers([alias])["eligible"], alias)

    def test_matchable_aliases(self):
        self.assertEqual(t.classify_answers(["AC/DC"])["matchable"], [" ac dc "])
        self.assertEqual(t.classify_answers(["Jay-Z"])["matchable"], [" jay z "])
        self.assertEqual(t.classify_answers(["100"])["matchable"], [" 100 "])
        self.assertEqual(t.classify_answers(["The Beatles", "Beatles", "beatles!"])["matchable"], [" beatles "])

    def test_leading_article_is_dropped_only_from_longer_aliases(self):
        self.assertEqual(t.alias_tokens("The Beatles"), ["beatles"])
        self.assertEqual(t.alias_tokens("A New Hope"), ["new", "hope"])
        self.assertEqual(t.alias_tokens("The"), ["the"])

    def test_yes_no_questions_are_not_matchable(self):
        for golden in (["yes"], ["No."], ["Yes", "Paris"]):
            found = t.classify_answers(golden)
            self.assertTrue(found["yes_no"], golden)
            self.assertFalse(found["eligible"], golden)
        self.assertFalse(t.classify_answers(["Paris"])["yes_no"])

    def test_strict_aliases_need_five_characters(self):
        found = t.classify_answers(["Jay-Z", "AC/DC", "Beatles"])
        self.assertEqual(found["matchable"], [" jay z ", " ac dc ", " beatles "])
        self.assertEqual(found["strict"], [" beatles "])

    def test_doc_hit_respects_word_boundaries(self):
        self.assertFalse(t.doc_hit(t.doc_token_string("A partial view"), [" art "]))
        self.assertTrue(t.doc_hit(t.doc_token_string("Born in New-York, USA"), [" new york "]))
        self.assertTrue(t.doc_hit(t.doc_token_string('"Pablo Picasso"\nA painter.'), [" pablo picasso "]))
        self.assertFalse(t.doc_hit(t.doc_token_string("York is not New"), [" new york "]))


class ParsingTest(unittest.TestCase):
    def test_first_match_wins(self):
        self.assertEqual(t.parse_action("x <search> a </search> <answer> b </answer>"), ("search", "a"))
        self.assertEqual(t.parse_action("<answer> b </answer><search> a </search>"), ("answer", "b"))
        self.assertEqual(t.parse_action("<search>open <answer> c </answer>"), ("answer", "c"))

    def test_content_across_lines_and_empty_query(self):
        self.assertEqual(t.parse_action("<search>line one\nline two\n</search>"), ("search", "line one\nline two"))
        self.assertEqual(t.parse_action("<search>   </search>"), ("search", ""))

    def test_half_tags_are_invalid(self):
        for text in ("<search> a", "a </search>", "<answer> a </search>", "no tags at all"):
            self.assertEqual(t.parse_action(text), ("invalid", None), text)

    def test_extract_answer_takes_the_last_one(self):
        texts = ["<answer> first </answer>", "more <search> q </search>", "<answer> last </answer>"]
        self.assertEqual(t.extract_answer(texts), "last")
        self.assertIsNone(t.extract_answer(["nothing here"]))
        self.assertEqual(t.extract_answer(["<answer></answer>"]), "")

    def test_prompt_question(self):
        self.assertEqual(t.prompt_question("  who is it  "), "who is it?")
        self.assertEqual(t.prompt_question("who is it?"), "who is it?")
        self.assertEqual(t.prompt_question("who is it? \n"), "who is it?")

    def test_ascii_clip(self):
        self.assertEqual(t.ascii_clip("Röntgen\n", 100), "R\\u00f6ntgen\\n")
        self.assertEqual(t.ascii_clip("abcdef", 3), "abc")
        self.assertTrue(t.ascii_clip("中文" * 10, 5).isascii())


if __name__ == "__main__":
    unittest.main()
