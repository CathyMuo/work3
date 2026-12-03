"""rspo_diag_v1: the interaction contract turn by turn."""

import unittest

from work3 import rspo_episode as e
from work3.rspo_noise import World, select
from work3.rspo_text import INVALID_MESSAGE, information_block, request_seed

DOCS = {doc: f'"Title {doc}"\nText of document {doc}.' for doc in range(100)}
POOL = [(doc, 1.0 - doc / 1000) for doc in range(50)]


def encode(text):
    """One id per whitespace-separated word, so that lengths are easy to predict."""
    return [len(word) for word in text.split()]


def traj(world="det", prompt=3):
    return e.new_traj("s1", world, "nq:abc", "nq", 0, list(range(prompt)))


def generate(z, t, text, **kwargs):
    return e.apply_generation(z, t, text, kwargs.get("gen_tokens", 5), "stop", None, kwargs.get("seed", 1), encode)


class StepTest(unittest.TestCase):
    def test_search_turn_appends_text_and_observation(self):
        z = traj()
        kind, content = generate(z, 1, "think <search> who </search>")
        self.assertEqual((kind, content), ("search", "who"))
        self.assertFalse(z.done)
        e.apply_search(z, content, POOL, True, [0, 1, 2], [DOCS[0], DOCS[1], DOCS[2]], encode)
        observation = information_block([DOCS[0], DOCS[1], DOCS[2]])
        self.assertEqual(z.context, [0, 1, 2] + encode("think <search> who </search>") + encode(observation))
        turn = z.turns[-1]
        self.assertEqual((turn["query"], turn["shown"], turn["tie"], turn["obs_truncated"]),
                         ("who", [0, 1, 2], True, False))
        self.assertEqual(turn["obs_tokens"], len(encode(observation)))
        self.assertEqual(turn["pool"][0], [0, 1.0])
        self.assertEqual(turn["prompt_tokens"], 3)
        self.assertEqual(z.n_search, 1)

    def test_long_observation_is_cut_to_500_tokens(self):
        z = traj()
        generate(z, 1, "<search> q </search>")
        before = len(z.context)
        long_doc = "Title\n" + "word " * 900
        e.apply_search(z, "q", POOL, False, [0, 1, 2], [long_doc, DOCS[1], DOCS[2]], encode)
        self.assertEqual(len(z.context) - before, 500)
        self.assertTrue(z.turns[-1]["obs_truncated"])
        self.assertGreater(z.turns[-1]["obs_tokens"], 500)

    def test_invalid_turn_appends_the_message(self):
        z = traj()
        self.assertEqual(generate(z, 1, "I do not know")[0], "invalid")
        e.apply_invalid(z, encode)
        self.assertEqual(z.context, [0, 1, 2] + encode("I do not know") + encode(INVALID_MESSAGE))
        self.assertEqual((z.n_invalid, z.turns[-1]["obs_tokens"]), (1, len(encode(INVALID_MESSAGE))))
        self.assertIsNone(z.turns[-1]["pool"])

    def test_answer_ends_the_trajectory(self):
        z = traj()
        generate(z, 1, "<answer> x </answer>")
        self.assertTrue(z.done)

    def test_fifth_turn_never_searches(self):
        z = traj()
        for t in range(1, 5):
            generate(z, t, "<search> q </search>")
            self.assertFalse(z.done)
            e.apply_search(z, "q", POOL, False, [0, 1, 2], [DOCS[0], DOCS[1], DOCS[2]], encode)
        kind, _ = generate(z, 5, "<search> again </search>")
        self.assertEqual((kind, z.done), ("search", True))
        self.assertEqual(z.turns[-1]["action"], "search")
        self.assertIsNone(z.turns[-1]["pool"])
        self.assertEqual(z.n_search, 4)

    def test_limits(self):
        with self.assertRaises(ValueError):
            e.new_traj("s1", "det", "nq:abc", "nq", 0, list(range(2049)))
        e.new_traj("s1", "det", "nq:abc", "nq", 0, list(range(2048)))
        z = traj(prompt=2000)
        self.assertEqual(e.max_tokens_for(z), 500)
        z.context = [0] * 8000
        self.assertEqual(e.max_tokens_for(z), 191)
        z.context = [0] * 8191
        with self.assertRaises(ValueError):
            e.max_tokens_for(z)

    def test_finalize_and_record(self):
        z = traj()
        generate(z, 1, "<answer> The Beatles </answer>")
        e.finalize(z, ["beatles"])
        self.assertEqual((z.answer, z.em), ("The Beatles", 1))
        row = e.record(z)
        self.assertEqual(set(row), {"stage", "world", "item", "dataset", "rollout", "turns", "answer", "em", "done",
                                    "n_search", "n_invalid", "context_tokens"})
        self.assertNotIn("context", row)
        self.assertEqual(row["context_tokens"], len(z.context))
        self.assertEqual(set(row["turns"][0]), {"t", "seed", "prompt_tokens", "gen_tokens", "finish", "stop_str",
                                                "action", "query", "pool", "tie", "shown", "obs_tokens",
                                                "obs_truncated", "text"})

    def test_empty_or_missing_answer_scores_zero(self):
        for text in ("<answer>  </answer>", "no answer"):
            z = traj()
            generate(z, 5, text)
            e.finalize(z, ["the"])  # normalises to the empty string
            self.assertEqual(z.em, 0, text)
        self.assertIsNone(z.answer)


class RolloutTest(unittest.TestCase):
    def test_worlds_share_seeds_and_differ_only_in_shown_documents(self):
        trajs = [e.new_traj("s2", world, "nq:abc", "nq", r, [0]) for world in ("det", "sig") for r in range(5)]
        calls = []

        def stub(active, t, seeds, limits):
            calls.append((t, list(seeds), list(limits)))
            text = "<search> q </search>" if t < 3 else "<answer> x </answer>"
            return [(text, 4, "stop", None) for _ in active]

        turns = []
        e.rollout(trajs, stub, lambda queries: {q: (POOL, False) for q in queries}, DOCS.__getitem__, 5.0, encode,
                  on_turn=lambda t, every: turns.append((t, sum(z.done for z in every))))
        self.assertEqual(turns, [(1, 0), (2, 0), (3, 10)])
        self.assertTrue(all(z.done for z in trajs))
        for t, seeds, _ in calls:
            self.assertEqual(seeds[:5], seeds[5:])
            self.assertEqual(seeds[:5], [request_seed("s2", "nq:abc", r, t) for r in range(5)])
        det, sig = trajs[:5], trajs[5:]
        self.assertTrue(all(z.turns[0]["shown"] == [0, 1, 2] for z in det))
        for z in sig:
            self.assertEqual(z.turns[0]["shown"], select(POOL, 5.0, World("s2", "nq:abc", z.rollout)))
            self.assertEqual(z.turns[1]["shown"], z.turns[0]["shown"])  # same query, same world
        self.assertTrue(any(z.turns[0]["shown"] != [0, 1, 2] for z in sig))

    def test_invalid_actions_and_the_final_turn(self):
        trajs = [e.new_traj("s1", "det", "nq:abc", "nq", 0, [0])]
        e.rollout(trajs, lambda active, t, seeds, limits: [("nothing", 1, "stop", None)],
                  lambda queries: {}, DOCS.__getitem__, 0.0, encode)
        z = trajs[0]
        self.assertEqual((len(z.turns), z.n_invalid, z.done), (5, 4, True))
        self.assertIsNone(z.turns[-1]["obs_tokens"])

    def test_output_count_must_match(self):
        trajs = [e.new_traj("s1", "det", "nq:abc", "nq", 0, [0])]
        with self.assertRaises(ValueError):
            e.rollout(trajs, lambda *_: [], lambda queries: {}, DOCS.__getitem__, 0.0, encode)


if __name__ == "__main__":
    unittest.main()
