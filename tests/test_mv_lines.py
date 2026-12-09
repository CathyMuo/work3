"""mv_diag_v1 regression: JSON Lines are cut only at "\\n". json.dumps(ensure_ascii=False) leaves U+0085, U+2028 and
U+2029 unescaped inside strings, and str.splitlines() also cuts there (the cause of the mv-t3-run1 worker crash)."""

import json
import random
import string
import tempfile
import unittest
from pathlib import Path

from work3 import mv_core, mv_diag

SEPARATORS = ("\x85", " ", " ")
ESCAPED_BREAKS = ("\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e")


def old_parse(text):
    """The reader before the fix, kept here as the reference it must agree with."""
    return [json.loads(line) for line in text.splitlines() if line]


def random_text(generator, extra=()):
    alphabet = list(string.printable) + ["é", "中", "😀", " "] + list(ESCAPED_BREAKS) + list(extra)
    return "".join(generator.choice(alphabet) for _ in range(generator.randint(0, 40)))


class Separators(unittest.TestCase):
    def rows(self):
        return [{"id": 0, "text": 'endings with "\x85."</think>'},
                {"id": 1, "text": "a b", "turns": [{"t": "c d"}]},
                {"id": 2, "text": "\x85  ", "key ": "value"},
                {"id": 3, "text": "plain"}]

    def test_chunk_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunk-000.jsonl"
            mv_core.write_chunk(path, self.rows())
            self.assertEqual(mv_core.read_chunk(path), self.rows())
            body = path.read_bytes().decode("utf-8")
            self.assertTrue(all(separator in body for separator in SEPARATORS))  # written unescaped

    def test_old_reader_breaks_on_them(self):
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows())
        with self.assertRaises(json.JSONDecodeError):
            old_parse(text)
        self.assertEqual(mv_core.json_lines(text), self.rows())

    def test_load_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows()),
                            encoding="utf-8")
            self.assertEqual(mv_diag.load_lines(path), self.rows())

    def test_crlf_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_bytes(b'{"id": "a"}\r\n{"id": "b"}\r\n')
            self.assertEqual(mv_diag.load_lines(path), [{"id": "a"}, {"id": "b"}])


class SameAsBefore(unittest.TestCase):
    def test_identical_without_separators(self):
        generator = random.Random(20261209)
        for _ in range(2000):
            rows = [{"id": index, "text": random_text(generator), "turns": [{"t": random_text(generator)}]}
                    for index in range(generator.randint(0, 6))]
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            self.assertFalse(any(separator in text for separator in SEPARATORS))
            self.assertEqual(mv_core.json_lines(text), old_parse(text))
            self.assertEqual(mv_core.json_lines(text), rows)

    def test_old_reader_never_returns_other_rows(self):
        generator = random.Random(9)
        for _ in range(2000):
            rows = [{"id": index, "text": random_text(generator, SEPARATORS)} for index in range(3)]
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            self.assertEqual(mv_core.json_lines(text), rows)
            if any(separator in text for separator in SEPARATORS):
                with self.assertRaises(json.JSONDecodeError):
                    old_parse(text)
            else:
                self.assertEqual(old_parse(text), rows)

    def test_json_escapes_the_other_breaks(self):
        for character in ESCAPED_BREAKS:
            self.assertNotEqual(json.dumps(character, ensure_ascii=False)[1:-1], character)
        for character in SEPARATORS:
            self.assertEqual(json.dumps(character, ensure_ascii=False)[1:-1], character)


if __name__ == "__main__":
    unittest.main()
