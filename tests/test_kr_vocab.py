import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import NAMES, make_corpus, make_vocab  # noqa: E402

from work3 import kr_vocab  # noqa: E402
from work3.kr_lens import N_BINS, length_bin  # noqa: E402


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

    def test_fictional_words_fit_their_bin_and_miss_the_corpus(self):
        stats = count(make_corpus())
        rows = kr_vocab.select_vocabulary(stats)
        counts = [0] * N_BINS
        for key, _, _ in rows:
            counts[length_bin(len(key))] += 1
        fic = kr_vocab.make_fictional(counts, set(stats), "qz")
        seen = set()
        for index, words in fic.items():
            self.assertEqual(len(words), counts[index])
            for word in words:
                self.assertEqual(length_bin(len(word)), index)
                self.assertNotIn(word, stats)
                self.assertFalse(word.startswith("qz"))
                self.assertTrue(word.isascii() and word.isalpha() and word == word.lower())
                self.assertNotIn(word, seen)
                seen.add(word)
        self.assertEqual(fic, kr_vocab.make_fictional(counts, set(stats), "qz"))  # deterministic

    def test_a_bin_that_cannot_be_filled_fails_with_a_reason_code(self):
        everything = {a + b for a in "abcdefghijklmnopqrstuvwxyz" for b in "abcdefghijklmnopqrstuvwxyz"}
        everything |= {a + b + c for a in "abcdefghijklmnopqrstuvwxyz" for b in "abcdefghijklmnopqrstuvwxyz"
                       for c in "abcdefghijklmnopqrstuvwxyz"}
        with self.assertRaises(kr_vocab.VocabError) as raised:
            kr_vocab.make_fictional([5, 0, 0, 0, 0, 0], everything, "qz")
        self.assertEqual(raised.exception.code, kr_vocab.FAIL_FIC_SPACE)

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
