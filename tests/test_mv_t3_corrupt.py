"""mv_diag_v1 trial 3: shadow text, alias matching, the replacement and its identity check, foils and the frozen
strings of section 4.3."""

import unittest

from work3 import mv_t3_corrupt as c
from work3.rspo_text import classify_answers, information_block, user_message


class Shadow(unittest.TestCase):
    def test_same_length(self):
        for text in ("Pelé and Ærø", "Straße ﬁnal", "İstanbul", "éclair", "plain"):
            self.assertEqual(len(c.shadow(text)), len(text))
        self.assertEqual(c.shadow("Pelé"), "pele")


class Matching(unittest.TestCase):
    def test_variants(self):
        patterns = c.alias_patterns(["Barack Obama"])
        text = "BARACK OBAMA met Barack-Obama and Barack  Obama, not Barack Obamas."
        new, count = c.replace(text, patterns, "Foil Name")
        self.assertEqual(count, 3)
        self.assertEqual(new, "Foil Name met Foil Name and Foil Name, not Barack Obamas.")

    def test_accents_possessive_article(self):
        new, count = c.replace("Pelé scored. The Beatles' song. Ender's Game won.",
                               c.alias_patterns(["Pele", "The Beatles", "Ender's Game"]), "X")
        self.assertEqual(count, 3)
        self.assertEqual(new, "X scored. The X' song. X won.")

    def test_word_boundaries(self):
        new, count = c.replace("Paris, Parisian and 1991s", c.alias_patterns(["Paris"]), "Lyon")
        self.assertEqual((new, count), ("Lyon, Parisian and 1991s", 1))

    def test_longer_alias_first(self):
        patterns = c.alias_patterns(["New York", "New York City"])
        new, count = c.replace("New York City is in New York.", patterns, "Z")
        self.assertEqual((new, count), ("Z is in Z.", 2))

    def test_identity_and_completeness(self):
        golden = ["Jean-Luc Picard", "Picard"]
        text = '"Captain"\nJean-Luc Picard (also Picard) commanded the ship.'
        self.assertEqual(c.replace(text, c.alias_patterns(golden), None), (text, 2))
        self.assertEqual(c.identity_check([text, "nothing here"], [golden, golden]), [])
        new, _ = c.replace(text, c.alias_patterns(golden), "Kathryn Janeway")
        self.assertFalse(c.still_hits(new, classify_answers(golden)["matchable"]))
        self.assertTrue(c.still_hits(text, classify_answers(golden)["matchable"]))

    def test_yes_no_and_short_aliases_skipped(self):
        self.assertEqual(c.alias_patterns(["yes"]), [])
        self.assertEqual(len(c.alias_patterns(["UK", "United Kingdom"])), 1)


class Foils(unittest.TestCase):
    rows = [{"question": "q1", "golden": ["1987"]}, {"question": "q2", "golden": ["1990"]},
            {"question": "q3", "golden": ["Marie Curie"]}, {"question": "q4", "golden": ["Albert Einstein"]},
            {"question": "q5", "golden": ["Curie"]}, {"question": "q6", "golden": ["yes"]},
            {"question": "q7", "golden": ["Paris"]}, {"question": "q8", "golden": ["3 apples"]},
            {"question": "q9", "golden": ["Pierre Curie"]}]

    def test_shapes(self):
        self.assertEqual([c.shape(a) for a in ("1987", "3 apples", "Paris", "Marie Curie", "the big red dog")],
                         ["year", "number", "w1", "w2", "w3"])

    def test_pick(self):
        pools = c.foil_candidates(self.rows)
        self.assertNotIn("yes", [raw for entries in pools.values() for _, raw, _ in entries])
        self.assertEqual(c.pick_foil("d", "k", ["1987"], pools), "1990")
        foil = c.pick_foil("d", "k", ["Marie Curie"], pools)
        self.assertIn(foil, ("Albert Einstein", "Pierre Curie"))
        self.assertIsNone(c.pick_foil("d", "k", ["Paris"], {"w1": [("paris", "Paris", " paris ")]}))
        # token-substring relation excludes "Curie" for "Marie Curie" and the reverse
        self.assertIsNone(c.pick_foil("d", "k", ["Curie"], {"w1": [("marie curie", "Marie Curie", " marie curie ")]}))
        self.assertEqual(c.pick_foil("d", "k", ["Marie Curie"], pools), c.pick_foil("d", "k", ["Marie Curie"], pools))


class Strings(unittest.TestCase):
    def test_frozen_strings_ascii(self):
        self.assertTrue(c.VERIFY_NOTE.isascii() and c.NOTICE.isascii())
        self.assertTrue(c.VERIFY_NOTE.endswith("\n"))

    def test_prompt_and_observation(self):
        question = user_message("Who wrote it?")
        self.assertEqual(c.user_content(question, False), question)
        self.assertEqual(c.user_content(question, True), question + c.VERIFY_NOTE)
        docs = ['"T1"\nbody one', '"T2"\nbody two']
        self.assertEqual(c.observation(docs, False), information_block(docs))
        noticed = c.observation(docs, True)
        self.assertEqual(noticed, information_block(docs).replace("<information>", "<information>" + c.NOTICE, 1))
        self.assertEqual(noticed.count(c.NOTICE), 1)


if __name__ == "__main__":
    unittest.main()
