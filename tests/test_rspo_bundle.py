"""rspo_diag_v1: the ASCII text bundle, its parts and its checks."""

import json
import tempfile
import unittest
from pathlib import Path

from work3 import rspo_bundle as b
from work3.rspo_diag import unpack


def small():
    return [("rspo_summary.json", (json.dumps({"verdict": "NO-GO", "list": [1, 2]}, indent=1) + "\n").encode()),
            ("examples.jsonl", b'{"a": 1}\n{"b": "\\u00e9"}\n'), ("note.txt", b"plain text without a final newline"),
            ("empty.jsonl", b"")]


def large():
    return [("inputs.json", (json.dumps({"x": list(range(40000))}, indent=1) + "\n").encode()),
            ("rspo_summary.json", b'{\n "k": "v"\n}\n')]


HEADER = {"run": "rspo-diag-x", "repo_revision": "abc", "created_utc": "2026-12-03T00:00:00Z", "verdict": "NO-GO"}


class BuildTest(unittest.TestCase):
    def test_round_trip_is_byte_exact(self):
        data = b.build(HEADER, small())
        self.assertTrue(data.isascii())
        header, sections = b.parse(data.decode())
        self.assertEqual(header["verdict"], "NO-GO")
        self.assertEqual(header["sections"], [name for name, _ in small()])
        for found, (name, original) in zip(sections, small()):
            self.assertEqual((found["path"], found["content"]), (name, original))
            self.assertTrue(found["sha256_ok"] and found["canonical_ok"] and found["ok"], name)
            self.assertEqual(found["bytes"], len(original))
        self.assertTrue(data.startswith(b.MAGIC.encode()))

    def test_non_ascii_sections_are_refused(self):
        with self.assertRaises(ValueError):
            b.build(HEADER, [("a.txt", "caf\u00e9\n".encode("utf-8"))])
        with self.assertRaises(ValueError):
            b.build({**HEADER, "run": "caf\u00e9"}, [])
        with self.assertRaises(ValueError):
            b.build({**HEADER, "run": "two\nlines"}, [])

    def test_pasted_text_still_verifies_canonically(self):
        text = b.build(HEADER, small()).decode()
        pasted = "intro text\n" + "".join(line.strip() + "  \r\n\r\n" if line.startswith(" ") else line + "\r\n"
                                          for line in text.split("\n"))
        _, sections = b.parse(pasted)
        self.assertEqual(len(sections), 4)
        self.assertTrue(all(section["canonical_ok"] and section["ok"] for section in sections), sections)
        self.assertFalse(sections[0]["sha256_ok"])
        changed = text.replace('"verdict": "NO-GO"', '"verdict": "PASS_TO_A4"')
        self.assertNotEqual(changed, text)
        self.assertFalse(b.parse(changed)[1][0]["ok"])

    def test_broken_bundles_raise(self):
        data = b.build(HEADER, small()).decode()
        with self.assertRaises(b.BundleError):
            b.parse(data[:data.index("===== END rspo_summary.json")])
        doubled = data + b.section("note.txt", b"again\n")
        with self.assertRaises(b.BundleError):
            b.parse(doubled)
        with self.assertRaises(b.BundleError):
            b.parse("no magic line here")
        for name in ("../escape.txt", "/etc/passwd", "a b.txt", "a/../b", "a//b", "..hidden"):
            with self.assertRaises(b.BundleError, msg=name):
                b.check_name(name)
        unsafe = data.replace("BEGIN note.txt", "BEGIN ../note.txt").replace("END note.txt", "END ../note.txt")
        with self.assertRaises(b.BundleError):
            b.parse(unsafe)


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.data = b.build(HEADER, large())
        self.parts = b.split(self.data)
        self.texts = [part.decode() for part in self.parts]

    def test_parts_are_within_the_limit(self):
        self.assertGreater(len(self.data), b.PART_MAX)
        self.assertGreater(len(self.parts), 1)
        self.assertTrue(all(len(part) <= b.PART_MAX and part.isascii() for part in self.parts))
        self.assertTrue(all(part.startswith(b"# work3 rspo bundle part ") for part in self.parts))
        self.assertEqual([b.part_index(text) for text in self.texts], list(range(1, len(self.parts) + 1)))
        self.assertEqual(b.part_names(len(self.parts))[0], f"return_bundle.part1of{len(self.parts)}.txt")

    def test_small_bundles_stay_whole(self):
        data = b.build(HEADER, small())
        self.assertEqual(b.split(data), [data])
        self.assertEqual(b.part_names(1), ["return_bundle.txt"])
        self.assertIsNone(b.part_index(data.decode()))

    def test_join_restores_the_bytes(self):
        self.assertEqual(b.join(self.texts), self.data)
        crlf = [text.replace("\n", "\r\n") for text in self.texts]
        self.assertEqual(b.join(crlf), self.data)
        self.assertEqual(b.join(["\r\n\r\n".join(crlf)]), self.data)  # several parts pasted into one file
        self.assertEqual(b.join([self.texts[0] + "\n\n", *self.texts[1:]]), self.data)

    def test_missing_reordered_and_edited_parts_are_detected(self):
        with self.assertRaises(b.BundleError):
            b.join(self.texts[:-1])
        with self.assertRaises(b.BundleError):
            b.join(self.texts[::-1])
        edited = [self.texts[0].replace("123", "124", 1), *self.texts[1:]]
        self.assertNotEqual(edited[0], self.texts[0])
        with self.assertRaises(b.BundleError):
            b.join(edited)
        with self.assertRaises(b.BundleError):
            b.join(["no header at all"])

    def test_overlong_line_is_refused(self):
        with self.assertRaises(ValueError):
            b.split(b"x" * (b.PART_MAX + 10) + b"\n")


class UnpackTest(unittest.TestCase):
    def test_unpack_joins_sorts_and_verifies(self):
        data = b.build(HEADER, large())
        parts = b.split(data)
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for index, part in enumerate(parts, 1):
                path = Path(folder) / f"p{len(parts) - index}.txt"  # file order differs from part order
                path.write_bytes(part)
                paths.append(path)
            report = unpack(paths, Path(folder) / "out")
            self.assertTrue(report["ok"], report)
            self.assertEqual((Path(folder) / "out" / "inputs.json").read_bytes(), large()[0][1])

    def test_unpack_single_file_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "return_bundle.txt"
            path.write_bytes(b.build(HEADER, small()))
            self.assertTrue(unpack([path], Path(folder) / "ok")["ok"])
            path.write_bytes(b.build(HEADER, small()).replace(b"plain text", b"plain TEXT"))
            report = unpack([path], Path(folder) / "bad")
            self.assertFalse(report["ok"])
            self.assertTrue((Path(folder) / "bad" / "note.txt.mismatch").is_file())


if __name__ == "__main__":
    unittest.main()
