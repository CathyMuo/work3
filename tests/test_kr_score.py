import re
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_vocab  # noqa: E402

from work3 import kr_score  # noqa: E402
from work3.kr_score import auroc, center, layout, query_span, read_scores  # noqa: E402


def tokenize(text):
    """Whitespace tokens with character offsets."""
    found = [(m.group(0), (m.start(), m.end())) for m in re.finditer(r"\S+", text)]
    return [word for word, _ in found], [span for _, span in found]


TURNS = [{"t": 1, "text": "<think> hm </think> <search> who wrote it </search>", "obs": "\n\n<information>"
          "Doc 1(Title: A) one two three</information>\n\n", "action": "search", "useful": True},
         {"t": 2, "text": "<answer> Lee </answer>", "obs": None, "action": "answer", "useful": None}]


class ScoreTest(unittest.TestCase):
    def test_query_span_is_between_the_tags(self):
        text = "<think> hm </think> <search> who wrote it </search>"
        start, end = query_span(text)
        self.assertEqual(text[start:end], " who wrote it ")
        self.assertIsNone(query_span("<answer> x </answer>"))

    def test_layout_cuts_observations_and_skips_forced_turns(self):
        ids, entries = layout("PROMPT TEXT", TURNS, tokenize, obs_cap=3)
        self.assertEqual(entries[0]["lo"], 2)
        self.assertEqual(ids[2:2 + len(entries[0]["offsets"])][0], "<think>")
        self.assertEqual(len(ids), 2 + len(entries[0]["offsets"]) + 3 + len(entries[1]["offsets"]))
        forced = [{"t": 1, "text": "<search> q </search>", "finish": "forced", "obs": "A B", "action": "search"},
                  {"t": 2, "text": "<answer> x </answer>", "obs": None, "action": "answer"}]
        ids, entries = layout("P", forced, tokenize)
        self.assertEqual([entry["t"] for entry in entries], [2])

    def test_scores_split_into_query_tokens_and_generated_text(self):
        ids, entries = layout("PROMPT TEXT", TURNS, tokenize)
        logprobs = [None] + [-1.0] * (len(ids) - 1)
        first = entries[0]
        for position, (word, token) in enumerate(zip(first["text"].split(), range(len(first["offsets"])))):
            logprobs[first["lo"] + position] = {"who": -2.0, "wrote": -4.0, "it": -6.0}.get(word, -1.0)
        scores = read_scores(entries, logprobs)
        self.assertEqual(len(scores["q"]), 1)
        query = scores["q"][0]
        self.assertEqual((query["t"], query["k"], query["n"], query["useful"]), (1, 1, 3, True))
        self.assertAlmostEqual(query["m"], -4.0)
        self.assertEqual(scores["g"][1], len(first["offsets"]) + len(entries[1]["offsets"]))
        self.assertAlmostEqual(scores["g"][0], sum(v for v in logprobs[first["lo"]:first["hi"]]) +
                               sum(logprobs[entries[1]["lo"]:entries[1]["hi"]]))

    def test_the_first_token_without_a_log_probability_is_ignored(self):
        _, entries = layout("P", TURNS, tokenize)
        scores = read_scores(entries, [None] * 100)
        self.assertEqual(scores["g"], [0, 0])
        self.assertIsNone(scores["q"][0]["m"])

    def test_centering_leaves_out_single_query_groups_and_subtracts_the_group_mean(self):
        rows = [{"item": "a", "world": "orig", "k": 1, "ell": 1.0}, {"item": "a", "world": "orig", "k": 1, "ell": 3.0},
                {"item": "a", "world": "orig", "k": 2, "ell": 5.0}, {"item": "a", "world": "sigma", "k": 1, "ell": 2.0},
                {"item": "b", "world": "orig", "k": 1, "ell": None}, {"item": "b", "world": "orig", "k": 1, "ell": 4.0},
                {"item": "b", "world": "orig", "k": 1, "ell": 6.0}]
        shifted = center(rows)
        self.assertEqual(shifted, {0: -1.0, 1: 1.0, 5: -1.0, 6: 1.0})

    def test_auroc_is_exact_and_counts_ties_as_half(self):
        self.assertEqual(auroc([1, 2, 3, 4], [0, 0, 1, 1]), Fraction(1))
        self.assertEqual(auroc([4, 3, 2, 1], [0, 0, 1, 1]), Fraction(0))
        self.assertEqual(auroc([1, 1, 1, 1], [0, 1, 0, 1]), Fraction(1, 2))
        self.assertEqual(auroc([1, 2, 2, 3], [0, 0, 1, 1]), Fraction(7, 8))
        self.assertIsNone(auroc([1, 2], [1, 1]))
        self.assertIsNone(kr_score.auroc([], []))

    def test_scoring_records_end_to_end_with_stand_in_model(self):
        vocab = make_vocab()[0]
        record = {"item": "nq:1", "cond": "R", "rollout": 0, "lens": "none", "seed": None, "turns": TURNS}
        items = {"nq:1": {"question": "who wrote it?"}}

        def run(batch):
            return [[None] + [-0.5] * (len(ids) - 1) for ids in batch]

        rows = kr_score.score_records([record], items, vocab, lambda q: f"PROMPT {q}", tokenize, run)
        self.assertEqual(rows[0]["item"], "nq:1")
        self.assertAlmostEqual(rows[0]["q"][0]["m"], -0.5)
        self.assertGreater(rows[0]["n_tokens"], 10)


if __name__ == "__main__":
    unittest.main()
