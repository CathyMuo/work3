import itertools
import json
import string
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import NAMES, make_corpus, make_vocab  # noqa: E402

from work3 import kr_vocab  # noqa: E402
from work3.kr_lens import Vocab, check_bijection, void_word  # noqa: E402


def count(texts):
    stats = {}
    for text in texts:
        kr_vocab.count_text(text, stats)
    return stats


def chosen(texts):
    return {key: canonical for key, canonical, _ in kr_vocab.select_vocabulary(count(texts))}


class VocabTest(unittest.TestCase):
    def test_sentence_initial_rules(self):
        initial = lambda text, word: kr_vocab.is_initial(text, text.index(word))  # noqa: E731
        self.assertTrue(initial("Smith left", "Smith"))
        self.assertTrue(initial("He left. Smith came", "Smith"))
        self.assertTrue(initial('He said: "Smith came"', "Smith"))
        self.assertTrue(initial("What? (Smith came)", "Smith"))
        self.assertTrue(initial('"Title"\nSmith was', "Smith"))
        self.assertFalse(initial("then Smith came", "Smith"))
        self.assertFalse(initial("the town of Smith", "Smith"))
        self.assertFalse(initial("a, Smith", "Smith"))

    def test_initial_occurrences_do_not_count(self):
        stats = count(['"T"\nSmith met Smith. Smith met Smith.'])
        self.assertEqual(stats["smith"][:2], [2, 0])  # the two sentence-initial ones are skipped

    def test_thresholds_ratio_roman_numerals_and_stop_words(self):
        body = lambda w, n, cap=True: " ".join(f"the {w.capitalize() if cap else w}" for _ in range(n))  # noqa: E731
        self.assertIn("smith", chosen([body("smith", 3)]))
        self.assertNotIn("smith", chosen([body("smith", 2)]))  # fewer than three
        mixed = body("smith", 19) + " " + body("smith", 1, cap=False)
        self.assertIn("smith", chosen([mixed]))  # 19 of 20 capitalised: ratio 0.95
        mixed = body("smith", 18) + " " + body("smith", 2, cap=False)
        self.assertNotIn("smith", chosen([mixed]))  # 18 of 20: ratio 0.9
        for word in ("xii", "li", "mm", "january", "monday", "title", "question", "i", "bc"):
            self.assertNotIn(word, chosen([body(word, 5)]), word)
        self.assertNotIn("x", chosen([body("x", 5)]))  # length one

    def test_canonical_spelling_is_the_most_frequent_capitalisation(self):
        text = " ".join(["the McDonald"] * 3 + ["the Mcdonald"] * 2 + ["the MCDONALD"] * 1)
        self.assertEqual(chosen([text])["mcdonald"], "McDonald")
        text = " ".join(["the McDonald"] * 2 + ["the Mcdonald"] * 3)
        self.assertEqual(chosen([text])["mcdonald"], "Mcdonald")

    def test_unicode_letters_form_words(self):
        self.assertIn("éric", chosen(["the Éric " * 4]))

    def test_vocabulary_of_the_fixture_corpus(self):
        vocab, rows, _ = make_vocab()
        self.assertEqual({key for key, _, _ in rows}, {name.casefold() for name in NAMES})
        self.assertEqual(vocab.canon["mcdonald"], "McDonald")
        self.assertNotIn("iowa", vocab.canon)

    def test_fictional_pool_has_the_proved_size_and_a_unique_syllable_cut(self):
        counts = kr_vocab.syllable_counts(7)
        self.assertEqual((counts[4], counts[5], counts[7]), (10 ** 4, 4 * 10 ** 5, 6 * 10 ** 7))
        self.assertEqual(counts[7], 100 * counts[5] + 2000 * counts[4])
        self.assertEqual(kr_vocab.fic_capacity(), 60_000_000)
        for length in (4, 5):  # unrank is a bijection onto the strings of that shape
            words = [kr_vocab.unrank_fic(index, length) for index in range(kr_vocab.fic_capacity(length))]
            self.assertEqual(len(set(words)), counts[length])
            self.assertTrue(all(kr_vocab.is_fic_shape(word, length) and "y" not in word for word in words))
        with self.assertRaises(ValueError):
            kr_vocab.unrank_fic(kr_vocab.fic_capacity())
        for word in ("babab", "bacdefg", "babybab", "abababa", "bababa", "BABABAB", "bababaa"):
            self.assertFalse(kr_vocab.is_fic_shape(word), word)
        for word in ("bababab", "babadaz", "bazkuvo", "babedaz"):
            self.assertTrue(kr_vocab.is_fic_shape(word), word)
    def test_fictional_words_are_seven_letters_y_free_and_outside_the_corpus(self):
        stats = count(make_corpus())
        all_words = set(stats)
        taken = {kr_vocab.unrank_fic(index) for index in range(40)}  # pool words that the corpus uses
        words = kr_vocab.make_fictional(500, all_words | taken)
        self.assertEqual(len(words), 500)
        self.assertEqual(len(set(words)), 500)
        for word in words:
            self.assertTrue(kr_vocab.is_fic_shape(word) and "y" not in word)
            self.assertNotIn(word, all_words | taken)
            self.assertIn(word[1], "aeiou")
        self.assertEqual(words, kr_vocab.make_fictional(500, all_words | taken))  # deterministic

    def test_capacity_is_checked_before_any_word_is_made_and_fails_with_the_numbers(self):
        with mock.patch.object(kr_vocab, "fic_capacity", return_value=50):
            occupied = {kr_vocab.unrank_fic(index) for index in range(10)}
            report = kr_vocab.capacity_report(40, occupied)
            self.assertEqual((report["pool_size"], report["w7"], report["free"], report["ok"]), (50, 10, 40, True))
            words = kr_vocab.make_fictional(40, occupied)  # exactly the free words, no more
            self.assertEqual(set(words), {kr_vocab.unrank_fic(index) for index in range(10, 50)})
            with self.assertRaises(kr_vocab.VocabError) as raised:
                kr_vocab.make_fictional(41, occupied)
            self.assertEqual(raised.exception.code, kr_vocab.FAIL_FIC_SPACE)
            self.assertIn("41", str(raised.exception))
            self.assertIn("|W_7| = 10", str(raised.exception))

    def test_a_vocabulary_that_overflows_the_short_length_space_passes_in_v2(self):
        """v1 needed a 2-3 letter fictional word for every 2-3 letter name and ran out; every two- and three-letter
        string being a name is the extreme case (18,252 names against 2,772 candidate words)."""
        letters = string.ascii_lowercase
        keys = ["".join(pair) for pair in itertools.product(letters, repeat=2)]
        keys += ["".join(triple) for triple in itertools.product(letters, repeat=3)]
        stats = {key: [5, 0, 5, None] for key in keys}
        rows, fic, manifest = kr_vocab.build_from_stats(stats, 1, 0)
        expected = [key for key in keys if key not in kr_vocab.STOP and not kr_vocab.ROMAN.match(key)]
        self.assertGreater(len(expected), 17000)
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(manifest["bin_sizes"][0], len(expected))
        self.assertEqual(len(fic), len(rows))
        self.assertEqual({len(word) for word in fic}, {7})
        vocab = Vocab(rows, fic, void_prefix=manifest["void_prefix"])
        for kind in ("fic", "shuf"):
            self.assertEqual(check_bijection(vocab, kind, "0123456789abcdef"), [])

    def test_titles_and_company_forms_are_stop_words(self):
        body = " ".join(f"the {word.capitalize()}" for word in ("mr", "dr", "inc", "ltd", "st", "mt", "sgt", "rev") * 4)
        self.assertEqual(chosen([body]), {})
        self.assertIn("smith", chosen([" ".join(["the Smith"] * 4 + ["the Dr"] * 4)]))

    def test_void_prefix_search_starts_at_three_letters_and_is_the_first_free_one(self):
        def reference(words):
            for level in range(3, 8):
                for letters in itertools.product(string.ascii_lowercase, repeat=level):
                    if letters[1] not in "aeiou" and not any(w.startswith("".join(letters)) for w in words):
                        return "".join(letters)

        words = {"alpha", "beta"}
        prefix, _ = kr_vocab.pick_void_prefix(words)
        self.assertEqual((prefix, len(prefix)), ("aba", 3))
        self.assertEqual(prefix, reference(words))
        words |= {"abbey", "abbot"}  # the first candidate is taken
        self.assertEqual(kr_vocab.pick_void_prefix(words)[0], reference(words))

    def test_void_prefix_exists_when_every_two_letter_prefix_is_taken(self):
        two = {a + b + "x" for a in string.ascii_lowercase for b in string.ascii_lowercase}
        self.assertEqual(len({word[:2] for word in two}), 676)
        prefix, _ = kr_vocab.pick_void_prefix(two)
        self.assertEqual(len(prefix), 3)
        self.assertFalse(any(word.startswith(prefix) for word in two))

    def test_void_prefix_goes_deeper_when_every_three_letter_prefix_is_taken(self):
        three = {"".join(letters) + "e" for letters in itertools.product(string.ascii_lowercase, repeat=3)}
        prefix, tried = kr_vocab.pick_void_prefix(three)
        self.assertEqual(len(prefix), 4)
        self.assertGreater(tried, 26 * 21 * 26)
        self.assertFalse(any(word.startswith(prefix) for word in three))
        with self.assertRaises(kr_vocab.VocabError) as raised:
            kr_vocab.pick_void_prefix(three, 3, 3)
        self.assertEqual(raised.exception.code, kr_vocab.FAIL_VOID_PREFIX)

    def test_void_words_never_collide_with_the_pool_or_the_corpus(self):
        two = {a + b + "x" for a in string.ascii_lowercase for b in string.ascii_lowercase}
        prefix, _ = kr_vocab.pick_void_prefix(two)
        for key in ("smith", "jones", "x" * 20):
            word = void_word(prefix, "0123456789abcdef", key)
            self.assertEqual(len(word), len(prefix) + 10)
            self.assertNotIn(word[1], "aeiou")  # a pool word has a vowel in second place
            self.assertFalse(any(candidate.startswith(prefix) for candidate in two))

    def test_vocab_json_is_written_on_failure_with_every_number(self):
        stats = count(make_corpus())
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(kr_vocab, "fic_capacity", return_value=20):
            with self.assertRaises(kr_vocab.VocabError):
                kr_vocab.build_stats(stats, 123, 456, directory)
            report = json.loads((Path(directory) / "vocab.json").read_text())
            self.assertFalse(report["ok"])
            self.assertEqual(report["code"], kr_vocab.FAIL_FIC_SPACE)
            self.assertEqual((report["rows_scanned"], report["corpus_bytes"]), (123, 456))
            self.assertEqual(report["distinct_words"], len(stats))
            self.assertEqual(report["n_keys"], len(NAMES))
            self.assertEqual(sum(report["length_histogram"].values()), len(NAMES))
            self.assertEqual(sum(report["length_bin_sizes"]), len(NAMES))
            self.assertEqual(report["capacity"], {"pool_size": 20, "w7": 0, "e7": 0, "x7": 0, "free": 20,
                                                  "need": len(NAMES), "ok": False})
            self.assertEqual(len(report["void_prefix"]), 3)
            self.assertFalse((Path(directory) / "V.tsv").exists())

    def test_vocab_json_is_written_on_success_and_matches_the_manifest(self):
        stats = count(make_corpus())
        with tempfile.TemporaryDirectory() as directory:
            manifest = kr_vocab.build_stats(stats, 10, 0, directory)
            report = json.loads((Path(directory) / "vocab.json").read_text())
            self.assertTrue(report["ok"])
            self.assertEqual((report["n_keys"], report["void_prefix"]), (manifest["n_keys"], manifest["void_prefix"]))
            self.assertEqual((report["v_sha256"], report["f_sha256"]), (manifest["v_sha256"], manifest["f_sha256"]))
            self.assertTrue(report["capacity"]["ok"])
            self.assertEqual(report["capacity"]["pool_size"], 60_000_000)
            self.assertIn("void_prefix_tried", report)

    def test_an_empty_vocabulary_also_leaves_vocab_json(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(kr_vocab.VocabError):
                kr_vocab.build_stats(count(["just some lower case words here"]), 1, 0, directory)
            self.assertEqual(json.loads((Path(directory) / "vocab.json").read_text())["code"], "VOCAB_EMPTY")

    def test_tables_round_trip_and_verify_their_hashes(self):
        stats = count(make_corpus())
        rows, fic, manifest = kr_vocab.build_from_stats(stats, 10, 0)
        with tempfile.TemporaryDirectory() as directory:
            written = kr_vocab.write_tables(directory, rows, fic, manifest)
            vocab, loaded = kr_vocab.load_vocab(directory)
            self.assertEqual(len(vocab), len(rows))
            self.assertEqual(loaded["v_sha256"], written["v_sha256"])
            (Path(directory) / "V.tsv").write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(kr_vocab.VocabError):
                kr_vocab.load_vocab(directory)

    def test_scanning_a_corpus_file_gives_the_same_statistics_in_any_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wiki.jsonl"
            path.write_text("".join(json.dumps({"id": i, "contents": text}) + "\n"
                                    for i, text in enumerate(make_corpus())), encoding="utf-8")
            whole = {}
            kr_vocab.merge_stats(whole, kr_vocab.scan_range((str(path), 0, path.stat().st_size))[0])
            parts = {}
            for start, end in kr_vocab.byte_ranges(path, 7):
                kr_vocab.merge_stats(parts, kr_vocab.scan_range((str(path), start, end))[0])
            self.assertEqual(kr_vocab.select_vocabulary(whole), kr_vocab.select_vocabulary(parts))


if __name__ == "__main__":
    unittest.main()
