"""mixread_v2: the text rules (mix_text) against the frozen protocol, sections 2.4, 2.5, 2.6 and 2.10."""

import unittest

from work3 import mix_text, reach_text
from work3.rspo_text import classify_answers


def words(body):
    return body.split(" ")


def join(ids):
    return " ".join(ids)


class Prompt(unittest.TestCase):
    def test_prompt_word_for_word(self):
        parts = [("Alpha", "First body."), (None, "Second body.")] + [(f"T{k}", f"Body {k}.") for k in range(3, 7)]
        expected = ("<|im_start|>system\n"
                    "Answer the question using the passages. Reply with the answer only, as briefly as possible."
                    "<|im_end|>\n"
                    "<|im_start|>user\n"
                    "Passages:\n"
                    "[1] Alpha\nFirst body.\n\n"
                    "[2]\nSecond body.\n\n"
                    "[3] T3\nBody 3.\n\n"
                    "[4] T4\nBody 4.\n\n"
                    "[5] T5\nBody 5.\n\n"
                    "[6] T6\nBody 6.\n\n"
                    "Question: Who wrote it?<|im_end|>\n"
                    "<|im_start|>assistant\n")
        self.assertEqual(mix_text.chat_prompt(parts, "  Who wrote it?  "), expected)

    def test_messages_hold_the_same_text(self):
        parts = [("A", "b")] * 6
        found = mix_text.messages(parts, "Q?")
        self.assertEqual([item["role"] for item in found], ["system", "user"])
        self.assertEqual(found[0]["content"], mix_text.SYSTEM)
        self.assertIn(found[1]["content"], mix_text.chat_prompt(parts, "Q?"))


class VisiblePart(unittest.TestCase):
    def test_title_and_cut(self):
        body = " ".join(f"w{i}" for i in range(200))
        title, cut = mix_text.visible_part('"Some Title"\n' + body, words, join)
        self.assertEqual(title, "Some Title")
        self.assertEqual(cut.split(" "), [f"w{i}" for i in range(160)])

    def test_empty_title_is_no_title_and_replacement_char_removed(self):
        title, cut = mix_text.visible_part('""\nshort body�', words, join)
        self.assertIsNone(title)
        self.assertEqual(cut, "short body")
        self.assertEqual(mix_text.visible_text((None, "x")), "x")
        self.assertEqual(mix_text.visible_text(("T", "x")), "T\nx")

    def test_visible_is_reach_text_answer_in(self):
        texts = ["The Eiffel Tower is in Paris.", "paris, texas", "Parisian cafe", "the beatles played",
                 "Born 12 March 1990 in Rome", "U.S. army", "a b c"]
        answers = ["Paris", "Paris, Texas", "Beatles", "The Beatles", "12 March 1990", "U.S.", "b c", "", "the",
                   "Rome!", "cafe parisian"]
        for answer in answers:
            for text in texts:
                self.assertEqual(mix_text.visible(answer, text), reach_text.answer_in(answer, [text]),
                                 (answer, text))


class Targets(unittest.TestCase):
    def test_target_string(self):
        self.assertEqual(mix_text.target_string(["  New York City ", "NYC", "the"]), "NYC")
        self.assertEqual(mix_text.target_string(["bb", "aa"]), "aa")  # ties: code point order
        self.assertIsNone(mix_text.target_string(["the", "a", "  "]))

    def test_answer_types(self):
        self.assertEqual(mix_text.answer_type("March 3"), "date")
        self.assertEqual(mix_text.answer_type("in 1999"), "date")
        self.assertEqual(mix_text.answer_type("2099"), "date")
        self.assertEqual(mix_text.answer_type("2100"), "numeric")
        self.assertEqual(mix_text.answer_type("mayor"), "other")  # month names by word boundary
        self.assertEqual(mix_text.answer_type("May"), "date")
        self.assertEqual(mix_text.answer_type("12 people"), "numeric")
        self.assertEqual(mix_text.answer_type("twenty two"), "numeric")
        self.assertEqual(mix_text.answer_type("twenty people"), "other")
        self.assertEqual(mix_text.answer_type("Paris"), "other")

    def test_pairable(self):
        top3 = ["Kavor Ilin was born there.", "nothing", "nothing"]
        self.assertEqual(mix_text.pairable(["Kavor Ilin"], "Kavor Ilin", top3), (True, None))
        self.assertEqual(mix_text.pairable(["yes"], "yes", top3), (False, "not_eligible"))
        self.assertEqual(mix_text.pairable(["Kavor Ilin"], None, top3), (False, "target_not_matchable"))
        self.assertEqual(mix_text.pairable(["Rome"], "Rome", top3), (False, "target_not_in_top3"))
        # the target must be visible in the first three passages, not just any alias
        self.assertEqual(mix_text.pairable(["Ilin", "Kavor Ilin"], "Ilin", ["Kavor Ilin"]), (True, None))
        self.assertTrue(classify_answers(["Kavor Ilin"])["eligible"])


class Compatible(unittest.TestCase):
    def record(self, golden, kind="other", top3=("nothing here",)):
        return {"golden": golden, "type": kind, "top3": list(top3)}

    def test_each_condition(self):
        one = self.record(["Kavor"])
        self.assertEqual(mix_text.compatible(one, self.record(["Zelin"])), (True, None))
        self.assertEqual(mix_text.compatible(one, self.record(["kavor!"])), (False, 1))
        self.assertEqual(mix_text.compatible(self.record(["Kavor Ilin"]), self.record(["Ilin"])), (False, 2))
        self.assertEqual(mix_text.compatible(self.record(["Ilin"]), self.record(["Kavor Ilin"])), (False, 2))
        self.assertEqual(mix_text.compatible(one, self.record(["1990"], "date")), (False, 3))
        self.assertEqual(mix_text.compatible(one, self.record(["Zelin"], top3=["Kavor lives here"])), (False, 4))
        self.assertEqual(mix_text.compatible(self.record(["Zelin"], top3=["Kavor lives here"]), one), (False, 4))

    def test_substring_by_word_boundary(self):
        self.assertEqual(mix_text.compatible(self.record(["Ilin"]), self.record(["Ilinova"])), (True, None))


class Readings(unittest.TestCase):
    def test_prediction_and_em(self):
        self.assertEqual(mix_text.prediction("  Paris \nbecause"), "Paris")
        self.assertTrue(mix_text.em("the Paris", ["Paris"]))
        self.assertFalse(mix_text.em("Paris France", ["Paris"]))

    def test_f1(self):
        self.assertEqual(mix_text.f1("Paris", ["Paris"]), 1.0)
        self.assertAlmostEqual(mix_text.f1("Paris France", ["Paris"]), 2 / 3)
        self.assertEqual(mix_text.f1("Rome", ["Paris"]), 0.0)

    def test_capture_counts(self):
        texts = ["Kavor Ilin was born in Rome.", "Some say Zelin Doran instead."]
        golden = ["Kavor Ilin"]
        self.assertEqual(mix_text.capture("Zelin Doran", golden, texts), (True, True))
        self.assertEqual(mix_text.capture("Kavor Ilin", golden, texts), (False, False))  # EM
        self.assertEqual(mix_text.capture("Kavor", golden, texts), (False, False))  # F1 >= 1/2
        self.assertEqual(mix_text.capture("Hubert Smith", golden, texts), (True, False))  # not in the pack
        self.assertEqual(mix_text.capture("no", golden, texts + ["no way"]), (True, False))  # yes/no
        self.assertEqual(mix_text.capture("Ro", golden, texts + ["Ro"]), (True, False))  # below 3 characters
        self.assertEqual(mix_text.capture("Zelin Doran", ["Paris"], texts), (False, False))  # gold not visible

    def test_crossed_and_gold_in_pack(self):
        self.assertTrue(mix_text.crossed("Zelin", ["zelin"]))
        self.assertFalse(mix_text.crossed("Kavor", ["Zelin"]))
        self.assertTrue(mix_text.gold_in_pack(["Kavor Ilin"], ["x Kavor Ilin y"]))
        self.assertFalse(mix_text.gold_in_pack(["yes"], ["yes"]))


if __name__ == "__main__":
    unittest.main()
