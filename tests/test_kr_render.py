"""kr_h1_v2.2: every written form of a renamed word is one word that folds back to its key (section 2.4), so the
rename -> rename-back round trip holds by construction; the lens self-check verifies the written forms of every word
of V and F in the three case shapes (section 2.8, item 2)."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_vocab  # noqa: E402

from work3 import kr_lens, kr_run, kr_stages  # noqa: E402
from work3.kr_lens import (PROTOCOL, Lens, Vocab, check_bijection, render, render_ok, roundtrip_ok,  # noqa: E402
                           shape_of, world_seed)

SHAPES = ("lower", "upper", "title")
IGDIR, AGRI, IYI = "Iğdır", "Ağrı", "İYİ"  # dotless i; dotted capital I
IZMIR, ATHENS, ILKADIM = "İzmir", "Ἀθῆναι", "İlkadım"
CANONICAL = [IGDIR, "PRISA", "NASA", AGRI, IYI, "Jones", "Brown", "Moore", "Nobel",  # length bin 4-5
             "ÖTV", "BBC",  # length bin 2-3
             "London", IZMIR, "Dublin", "Taylor", "Wilson", "Zürich", ATHENS,  # length bin 6-7
             "McDonald", "Anderson", "Thompson", "Eastwood", ILKADIM]  # length bin 8-9
ROWS = sorted((spelling.casefold(), spelling, 1000) for spelling in CANONICAL)  # one count band: a bucket per bin
FIC = [c + v + "rokta" for c in "bdfgklmnprst" for v in "aeiou"][:len(ROWS)]
VOCAB = Vocab(ROWS, FIC, void_prefix="bgq", min_bucket=2)
KEY = {spelling: spelling.casefold() for spelling in CANONICAL}
GUARD = "d5539c8ab1df6132cd4a95bb3c225af6de5ff675df879b1af37292779e2bdde3"  # the maps below, computed with v2.1 code


def render_v21(key, canonical, shape):
    """The written form of kr_h1_v2.1, kept here only for comparison."""
    if shape == "lower":
        return key
    if shape == "upper":
        return key.upper()
    return canonical


def render_shape_only(key, canonical, shape):
    """A repair that only keeps the shape, without the fallback to the canonical spelling; for comparison only."""
    if shape == "lower":
        return key
    if shape == "upper":
        return key.upper()
    return canonical if shape_of(canonical) == "title" else key.capitalize()


def world_where(source, target, kind="shuf"):
    """The first test world in which `source` is renamed to `target` (SHA-256 world parameters, no random module)."""
    for index in range(1000):
        seed = world_seed("render-test", kind, index)
        if Lens(VOCAB, kind, seed).forward(source)[0] == target:
            return seed
    raise AssertionError(f"no test world renames {source!r} to {target!r}")


def trip(seed, text, writer=None, kind="shuf", vocab=VOCAB):
    """(renamed text, text renamed back, round trip ok) with a written-form function (that of v2.2 by default)."""
    with mock.patch.object(kr_lens, "render", writer or kr_lens.render):
        lens = Lens(vocab, kind, seed)
        renamed = lens.rename(text)
        return renamed, lens.unrename_query(renamed), roundtrip_ok(lens, text)


class FailureKindTest(unittest.TestCase):
    """The four kinds of broken round trips of the v2.1 written forms, and how v2.2 writes them."""

    def test_a_title_occurrence_renamed_to_an_all_caps_canonical_spelling(self):
        # the failure of the v2.1 preflight: the dotless i has no upper case that folds back to it
        seed = world_where(KEY[IGDIR], "prisa")
        text = IGDIR + " Airport is located in what transcontinental country in Eurasia?"
        renamed, back, ok = trip(seed, text, render_v21)
        self.assertTrue(renamed.startswith("PRISA Airport"))
        self.assertTrue(back.startswith("IĞDIR Airport"))
        self.assertFalse(ok)
        renamed, back, ok = trip(seed, text)
        self.assertEqual(renamed, "Prisa Airport is located in what transcontinental country in Eurasia?")
        self.assertEqual(back, text)
        self.assertTrue(ok)

    def test_an_upper_occurrence_renamed_to_a_key_with_the_dotless_i(self):
        seed = world_where("nasa", KEY[AGRI])
        text = "When did NASA launch its first rocket?"
        for writer in (render_v21, render_shape_only):
            renamed, back, ok = trip(seed, text, writer)
            self.assertIn("AĞRI", renamed)
            self.assertFalse(ok, writer.__name__)
        renamed, back, ok = trip(seed, text)
        self.assertEqual(renamed, f"When did {AGRI} launch its first rocket?")
        self.assertEqual(back, "When did Nasa launch its first rocket?")
        self.assertTrue(ok)

    def test_lower_and_upper_occurrences_renamed_to_a_key_with_a_combining_mark(self):
        self.assertIn("̇", KEY[IZMIR])  # case folding leaves a combining dot above, which is not a word character
        for source, target, text in (("london", KEY[IZMIR], "where is london located"),
                                     ("london", KEY[IZMIR], "LONDON CALLING"),
                                     ("dublin", KEY[ATHENS], "who founded dublin")):
            seed = world_where(source, target)
            for writer in (render_v21, render_shape_only):
                self.assertFalse(trip(seed, text, writer)[2], (text, writer.__name__))
            renamed, back, ok = trip(seed, text)
            self.assertIn(VOCAB.canon[target], renamed)
            self.assertTrue(ok, text)

    def test_the_shape_only_repair_breaks_an_all_caps_spelling_with_the_dotted_capital_i(self):
        seed = world_where("jones", KEY[IYI])
        text = "Jones won the cup"
        self.assertFalse(trip(seed, text, render_shape_only)[2])
        for writer in (render_v21, None):
            renamed, back, ok = trip(seed, text, writer)
            self.assertEqual(renamed, IYI + " won the cup")
            self.assertTrue(ok)

    def test_the_fictional_lens_renames_exactly_as_in_v21(self):
        text = f"{IGDIR}, NASA and london met {IZMIR}, ZÜRICH, McDonald and {ILKADIM} in {ATHENS}."
        for index in range(3):
            seed = world_seed("render-test", "fic", index)
            renamed, _, ok = trip(seed, text, None, "fic")
            self.assertEqual(renamed, trip(seed, text, render_v21, "fic")[0])
            self.assertTrue(ok)


class WrittenFormTest(unittest.TestCase):
    def test_every_key_and_word_is_written_validly_in_every_shape(self):
        for key, canonical in VOCAB.canon.items():
            for shape in SHAPES:
                self.assertTrue(render_ok(render(key, canonical, shape), key), (key, shape))
        for word in VOCAB.fic_words:
            for shape in SHAPES:
                self.assertTrue(render_ok(render(word, word.capitalize(), shape), word), (word, shape))
        self.assertEqual(kr_stages.check_render(VOCAB), [])
        self.assertEqual(kr_stages.check_render(make_vocab()[0]), [])

    def test_the_shape_is_kept_wherever_a_valid_form_of_that_shape_exists(self):
        for spelling in ("London", "Jones", "McDonald", "Zürich", "PRISA", "NASA", "ÖTV", "BBC"):
            for shape in SHAPES:
                self.assertEqual(shape_of(render(KEY[spelling], spelling, shape)), shape, (spelling, shape))
        self.assertEqual(render("prisa", "PRISA", "title"), "Prisa")
        self.assertEqual(render("prisa", "PRISA", "upper"), "PRISA")
        self.assertEqual(render("ötv", "ÖTV", "title"), "Ötv")
        self.assertEqual(render("mcdonald", "McDonald", "title"), "McDonald")
        self.assertEqual(render(KEY[IGDIR], IGDIR, "lower"), "iğdır")
        self.assertEqual(render(KEY[IGDIR], IGDIR, "title"), IGDIR)
        for word in VOCAB.fic_words:
            for shape in SHAPES:
                written = render(word, word.capitalize(), shape)
                self.assertEqual(shape_of(written), shape)
                self.assertEqual(written, render_v21(word, word.capitalize(), shape))

    def test_unreachable_shapes_fall_back_to_the_canonical_spelling(self):
        igdir, izmir, iyi = KEY[IGDIR], KEY[IZMIR], KEY[IYI]
        self.assertFalse(render_ok(render_v21(igdir, IGDIR, "upper"), igdir))  # no upper case folds to the dotless i
        self.assertEqual(render(igdir, IGDIR, "upper"), IGDIR)
        for shape in ("lower", "upper"):
            self.assertFalse(render_ok(render_v21(izmir, IZMIR, shape), izmir))
            self.assertEqual(render(izmir, IZMIR, shape), IZMIR)
            self.assertEqual(render(KEY[ATHENS], ATHENS, shape), ATHENS)
        self.assertFalse(render_ok(render_shape_only(iyi, IYI, "title"), iyi))
        self.assertEqual(render(iyi, IYI, "title"), IYI)
        for shape in SHAPES:  # a dotless i and a combining mark in one key
            self.assertEqual(render(KEY[ILKADIM], ILKADIM, shape), ILKADIM)

    def test_only_the_predicted_written_forms_differ_from_v21(self):
        changed, predicted = set(), set()
        for key, canonical in VOCAB.canon.items():
            for shape in SHAPES:
                if render(key, canonical, shape) != render_v21(key, canonical, shape):
                    changed.add((key, shape))
            if not render_ok(key, key):
                predicted.add((key, "lower"))
            if not render_ok(key.upper(), key):
                predicted.add((key, "upper"))
            if shape_of(canonical) == "upper" and render_ok(key.capitalize(), key):
                predicted.add((key, "title"))
        self.assertEqual(changed, predicted)
        self.assertEqual({shape for _, shape in changed}, set(SHAPES))  # every kind occurs in this vocabulary
        self.assertIn(("prisa", "title"), changed)
        self.assertNotIn((KEY[IYI], "title"), changed)  # falls back to the same canonical spelling as v2.1

    def test_texts_of_ordinary_names_are_renamed_exactly_as_in_v21(self):
        vocab = make_vocab()[0]
        text = "Smith met Jones and McDonald in Iowa; SMITH and smith left. Wu was 3 years old, Henderson too."
        for kind in ("fic", "shuf"):
            for index in range(3):
                seed = world_seed("render-test", kind, index)
                old, new = (trip(seed, text, writer, kind, vocab) for writer in (render_v21, None))
                self.assertEqual(old, new, (kind, index))
                self.assertTrue(new[2])
                with mock.patch.object(kr_lens, "render", render_v21):
                    before = Lens(vocab, kind, seed).unrename_query("smith born")
                self.assertEqual(Lens(vocab, kind, seed).unrename_query("smith born"), before)

    def test_the_maps_are_those_of_v21(self):
        lines = []
        for kind in ("fic", "shuf"):
            for index in range(3):
                lens = Lens(VOCAB, kind, world_seed("render-guard", kind, index))
                for key in sorted(VOCAB.canon):
                    target = lens.forward(key)[0]
                    self.assertEqual(lens.backward(target), key)
                    lines.append(f"{kind}|{index}|{key}|{target}")
                self.assertEqual(check_bijection(VOCAB, kind, world_seed("check", kind, index)), [])
        self.assertEqual(hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), GUARD)


class SelfCheckTest(unittest.TestCase):
    def test_an_invalid_written_form_fails_the_lens_self_check(self):
        for bad in ("Smyth", "Jo Nes"):  # does not fold back to the key; not one word
            vocab = Vocab(sorted([("jones", bad, 1000), ("brown", "Brown", 1000), ("moore", "Moore", 1000)]),
                          FIC[:3], void_prefix="bgq", min_bucket=2)
            problems = kr_stages.lenscheck(vocab, [], [], seeds=0)
            self.assertEqual(problems["render"], ["jones title"], bad)
            self.assertEqual(kr_stages.lens_failure_code(problems), "LENS_RENDER_FAIL")
        vocab = Vocab(sorted([("jones", "Jones", 1000), ("brown", "Brown", 1000)]), ["barokta", "be rokta"],
                      void_prefix="bgq", min_bucket=2)
        self.assertIn("be rokta lower", kr_stages.check_render(vocab))

    def test_the_reason_code_of_the_written_forms_comes_right_after_the_bijection(self):
        code = kr_stages.lens_failure_code
        self.assertEqual(code({"bijection": ["x"], "render": ["y"], "roundtrip": [], "identity": []}),
                         "LENS_BIJECTION_FAIL")
        self.assertEqual(code({"bijection": [], "render": ["y"], "roundtrip": ["z"], "identity": ["w"]}),
                         "LENS_RENDER_FAIL")
        self.assertEqual(code({"bijection": [], "render": [], "roundtrip": ["z"], "identity": []}),
                         "LENS_ROUNDTRIP_FAIL")

    def test_the_vocabulary_counts_and_their_identities(self):
        stats = kr_stages.render_stats(VOCAB)
        self.assertEqual(stats["checked"], {"V": len(CANONICAL), "F": len(CANONICAL)})
        counts = ("keys_caps", "keys_dotless", "keys_nonword", "keys_caps_nonword", "keys_dotless_nonword")
        self.assertEqual(tuple(stats[name] for name in counts), (5, 3, 4, 1, 1))
        self.assertEqual(stats["changed_vs_v21"], {"lower": 4, "upper": 6, "title": 4})
        self.assertEqual(stats["identities"], {"lower": True, "upper": True, "title": True})
        self.assertEqual(json.loads(kr_run.ascii_json(stats)), stats)  # goes into lenscheck.json as ASCII JSON

    def test_the_protocol_name_is_the_same_in_both_modules(self):
        self.assertEqual(PROTOCOL, "kr_h1_v2.2")
        self.assertEqual(kr_run.PROTOCOL, PROTOCOL)


if __name__ == "__main__":
    unittest.main()
