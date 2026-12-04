import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import NAMES, make_vocab  # noqa: E402

from work3 import kr_g1  # noqa: E402
from work3.kr_lens import (Lens, Vocab, check_bijection, key_hash, length_bin, make_lens, roundtrip_ok,  # noqa: E402
                           shape_of, void_word, world_seed)
from work3.rspo_text import em_check, information_block, user_message  # noqa: E402

VOCAB = make_vocab()[0]
TEXT = "Smith met Jones and McDonald in Iowa; SMITH and smith left. Wu was 3 years old, Henderson too."


class LensTest(unittest.TestCase):
    def test_bijection_and_no_fixed_points_in_three_worlds(self):
        for index in range(3):
            for kind in ("fic", "shuf"):
                self.assertEqual(check_bijection(VOCAB, kind, world_seed("t", kind, index)), [])

    def test_fic_targets_are_outside_the_real_vocabulary(self):
        lens = Lens(VOCAB, "fic", "0123456789abcdef")
        for key in VOCAB.canon:
            target, _ = lens.forward(key)
            self.assertNotIn(target, VOCAB.canon)
            self.assertEqual(length_bin(len(target)), length_bin(len(key)))
            self.assertEqual(lens.backward(target), key)

    def test_shuf_targets_stay_in_the_bucket_and_move(self):
        lens = Lens(VOCAB, "shuf", "fedcba9876543210")
        for key in VOCAB.canon:
            target, _ = lens.forward(key)
            self.assertNotEqual(target, key)
            self.assertEqual(VOCAB.shuf_of[target], VOCAB.shuf_of[key])

    def test_rename_then_unrename_restores_up_to_case_folding(self):
        for kind in ("fic", "shuf"):
            lens = Lens(VOCAB, kind, "1111222233334444")
            renamed = lens.rename(TEXT)
            self.assertNotEqual(renamed, TEXT)
            self.assertEqual(lens.unrename_query(renamed).casefold(), TEXT.casefold())
            self.assertTrue(roundtrip_ok(lens, TEXT))

    def test_case_shape_of_each_occurrence_is_kept(self):
        lens = Lens(VOCAB, "fic", "1111222233334444")
        for word in ("Smith", "smith", "SMITH"):
            out = lens.rename(word)
            self.assertEqual(shape_of(out), shape_of(word), (word, out))

    def test_non_name_words_numbers_and_punctuation_are_untouched(self):
        lens = Lens(VOCAB, "fic", "1111222233334444")
        out = lens.rename("In 1999, Iowa had 3 towns; (see page 12).")
        self.assertEqual(out, "In 1999, Iowa had 3 towns; (see page 12).")

    def test_sanitising_applies_to_the_fictional_lens_only(self):
        fic, shuf = Lens(VOCAB, "fic", "5555666677778888"), Lens(VOCAB, "shuf", "5555666677778888")
        query = "Smith born"
        out = fic.unrename_query(query)  # "Smith" does not exist in the renamed world
        self.assertNotIn("smith", out.casefold())
        self.assertTrue(out.split()[0].casefold().startswith(VOCAB.void_prefix))
        self.assertEqual(out.split()[0], void_word(VOCAB.void_prefix, fic.seed, "smith").capitalize())
        self.assertEqual(out.split()[1], "born")
        # for the permutation lens a real name is itself a renamed name and goes back through the inverse
        self.assertNotEqual(shuf.unrename_query(query).split()[0].casefold(), "smith")
        self.assertIn(shuf.unrename_query(query).split()[0].casefold(), VOCAB.canon)

    def test_interface_text_is_not_renamed(self):
        lens = Lens(VOCAB, "shuf", "9999aaaabbbbcccc")
        block = kr_g1.world_observation(lens, ['"Smith"\nSmith met Jones.'])
        self.assertTrue(block.startswith("\n\n<information>Doc 1(Title: "))
        self.assertIn("</information>", block)
        self.assertNotIn("Smith met Jones", block)
        question = kr_g1.world_question(lens, "Who is Smith?")
        self.assertTrue(question.startswith("Answer the given question."))
        self.assertIn("<search> query </search>", question)

    def test_identity_lens_is_byte_identical_to_the_rspo_functions(self):
        lens = Lens(VOCAB, "none")
        for text in (TEXT, "Who is Smith?", ""):
            self.assertEqual(kr_g1.world_question(lens, text), user_message(text))
        contents = ['"Smith"\nSmith met Jones.', '"Wu"\nline1\nline2']
        self.assertEqual(kr_g1.world_observation(lens, contents), information_block(contents))
        self.assertEqual(kr_g1.world_observation(lens, []), information_block([]))
        for answer in ("Smith", "the smith", "x"):
            self.assertEqual(kr_g1.world_em(lens, answer, ["Smith", "Jones"]), em_check(answer, ["Smith", "Jones"]))

    def test_worlds_are_deterministic_and_the_two_lenses_are_independent(self):
        a, b = Lens(VOCAB, "shuf", "0000000000000001"), Lens(VOCAB, "shuf", "0000000000000001")
        c = Lens(VOCAB, "shuf", "0000000000000002")
        self.assertEqual(a.rename(TEXT), b.rename(TEXT))
        self.assertNotEqual(a.rename(TEXT), c.rename(TEXT))
        self.assertNotEqual(Lens(VOCAB, "fic", "0000000000000001").params("f3", 13),
                            Lens(VOCAB, "shuf", "0000000000000001").params("f3", 13))
        self.assertEqual(world_seed("g1", "nq:abc", 0), key_hash("seed", "g1", "nq:abc", 0)[:16])
        self.assertEqual(len(world_seed("g1", "nq:abc", 0)), 16)
        self.assertNotEqual(world_seed("g1", "nq:abc", 0), world_seed("train", "nq:abc", 0))

    def test_retrieval_is_equivariant_by_construction(self):
        passages = [f'"T"\n{name} was born in the city.' for name in NAMES[:12]]
        for kind in ("fic", "shuf"):
            lens = Lens(VOCAB, kind, "abcdabcdabcdabcd")
            for number in range(3):
                real_query = f"where was {NAMES[number + 2]} born"
                world_query = lens.rename(real_query)
                self.assertEqual(lens.unrename_query(world_query).casefold(), real_query.casefold())
                real_hits = [i for i, p in enumerate(passages) if NAMES[number + 2].casefold() in p.casefold()]
                shown = [lens.rename(passages[i]) for i in real_hits]
                self.assertTrue(all(lens.rename(NAMES[number + 2]).casefold() in text.casefold() for text in shown))

    def test_vocabulary_rejects_duplicates_and_singleton_shuffle_buckets(self):
        with self.assertRaises(ValueError):
            Vocab([("ab", "Ab", 5), ("ab", "Ab", 5)], {})
        with self.assertRaises(ValueError):
            Vocab([("smith", "Smith", 9)], {1: ["dowil"]})
        rows = [(f"name{chr(97 + i)}", f"Name{chr(97 + i)}", 10 + 3 * i) for i in range(8)]
        fic = {1: [f"zz{chr(97 + i)}q" for i in range(8)]}
        small = Vocab(rows, fic, min_bucket=3)
        self.assertGreaterEqual(min(small.shuffle_sizes().values()), 3)
        self.assertEqual(sum(small.shuffle_sizes().values()), 8)
        self.assertEqual(check_bijection(small, "shuf", "0" * 16), [])
        self.assertEqual(make_lens(small, "none", "g1", "x", 0).rename("Namea"), "Namea")


if __name__ == "__main__":
    unittest.main()
