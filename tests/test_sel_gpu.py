"""sel_diag_v1: the GPU worker's episode logic with a fake backend (sel_gpu)."""

import unittest

from work3 import sel_gpu


class FakeBackend:
    """Character-level tokens; generate() replays scripted outputs keyed by (request item, turn index)."""

    def __init__(self, script, docs=None):
        self.script, self.calls, self.docs = script, [], docs or {}
        self.seen = {}

    def encode(self, text):
        return [ord(char) for char in text]

    def decode(self, ids):
        return "".join(chr(value) for value in ids)

    def encode_prompt(self, content):
        return self.encode("<user>" + content + "<assistant>")

    def generate(self, active, t, seeds, limits):
        out = []
        for req in active:
            index = self.seen.get(req.item, 0)
            self.seen[req.item] = index + 1
            text = self.script[req.item][index]
            self.calls.append((req.item, t, seeds[0] if seeds else None))
            out.append((text, len(text), "stop", None))
        return out

    def retrieve(self, queries):
        return {query: ([(f"doc-{query}-{rank}", 1.0) for rank in range(5)], False) for query in queries}

    def contents_of(self, doc):
        return self.docs.get(doc, f"Title {doc}\nbody of {doc}")

    def score(self, requests):
        return [float(len(continuation)) if prefix == "<answer>" else 10.0 + len(continuation)
                for _question, prefix, continuation in requests]


ENTRY = {"item": "nq:1", "dataset": "nq", "question": "who", "golden": ["Paris"]}


class Agent(unittest.TestCase):
    def test_search_then_answer(self):
        backend = FakeBackend({"nq:1": ["<think>x</think><search> capital </search>",
                                        "<answer> Paris </answer>"]})
        rows = sel_gpu.task_sample([ENTRY], backend, {"collection": "t0pp", "samples": 1, "greedy": False})
        self.assertEqual(rows[0]["key"], "paris")
        self.assertEqual(rows[0]["em"], 1)
        self.assertEqual([turn["query"] for turn in rows[0]["turns"]], ["capital", None])
        self.assertIsNotNone(backend.calls[0][2])  # sampled turns carry a seed

    def test_fifth_turn_search_is_not_executed(self):
        backend = FakeBackend({"nq:1": ["<search> q </search>"] * 5})
        rows = sel_gpu.task_sample([ENTRY], backend, {"collection": "t0pp", "samples": 1, "greedy": False})
        self.assertEqual(rows[0]["n_search"], 4)
        self.assertIsNone(rows[0]["answer"])


class Adjudication(unittest.TestCase):
    def job(self, mode, **extra):
        return {"id": "BOTH|nq:1", "item": "BOTH|nq:1", "arm": "BOTH", "question": "who", "golden": ["Paris"],
                "mode": mode, "cands": [{"key": "paris", "surface": "Paris", "votes": 3, "rank": 0},
                                        {"key": "rome", "surface": "Rome", "votes": 2, "rank": 1}],
                "hyp": True, "pool_docs": {"paris": ["d1"]},
                "hyp_docs": {"paris": ["h-paris-0", "h-paris-1"], "rome": ["h-rome-0"]}, **extra}

    def test_hyp_needs_batched_docs(self):
        backend = FakeBackend({"BOTH|nq:1": ["<answer> Paris </answer>"]})
        job = self.job("adj")
        job.pop("hyp_docs")
        with self.assertRaises(ValueError):
            sel_gpu.run_adjudication([job], backend)
        backend.retrieve = None  # v1.1: adjudication never searches outside the chs mode
        text, kept = sel_gpu.prompt_of(self.job("adj"), backend)
        self.assertIn("Doc 1(Title: Title h-paris-0) body of h-paris-0", text)
        self.assertEqual(kept, ["paris", "rome"])

    def test_forced_turn_when_no_answer(self):
        backend = FakeBackend({"BOTH|nq:1": ["<think>hmm</think><search> x </search>", "Paris </answer>"]})
        row = sel_gpu.run_adjudication([self.job("adj")], backend)[0]
        self.assertEqual(row["answer"], "Paris")
        self.assertTrue(row["forced"])
        self.assertEqual(row["searches"], 0)  # a search is never executed outside the chs mode
        self.assertEqual(row["em"], 1)

    def test_chs_executes_at_most_two_searches(self):
        backend = FakeBackend({"BOTH|nq:1": ["<search> a </search>", "<search> b </search>", "<search> c </search>",
                                             "Rome </answer>"]})
        row = sel_gpu.run_adjudication([self.job("chs")], backend)[0]
        self.assertEqual(row["searches"], 2)
        self.assertTrue(row["forced"])
        self.assertEqual(row["em"], 0)

    def test_nosearch_observes_nothing(self):
        backend = FakeBackend({"BOTH|nq:1": ["<search> a </search>", "<answer> Paris </answer>"]})
        row = sel_gpu.run_adjudication([self.job("chs", nosearch=True)], backend)[0]
        self.assertEqual((row["searches"], row["answer"], row["forced"]), (1, "Paris", False))

    def test_free_answer_kept(self):
        backend = FakeBackend({"BOTH|nq:1": ["<think>ok</think><answer> Rome </answer>"]})
        row = sel_gpu.run_adjudication([self.job("adj")], backend)[0]
        self.assertEqual((row["answer"], row["forced"]), ("Rome", False))


class Replay(unittest.TestCase):
    def test_replay_rgv_and_hits(self):
        backend = FakeBackend({}, docs={"doc-q-0": "Paris\nParis is the capital"})
        job = {"id": "judge|nq:1|0", "item": "nq:1", "rollout": 0, "answer": "Paris", "queries": ["q"],
               "golden": ["Paris"]}
        row = sel_gpu.task_replay([job], backend, {})[0]
        self.assertEqual(row["shown"], [["doc-q-0", "doc-q-1", "doc-q-2"]])
        self.assertEqual(row["rgv"], [1, 1])
        self.assertTrue(row["eligible"])
        self.assertTrue(row["hit"])

    def test_continuation_start(self):
        offsets = [(0, 3), (3, 6), (6, 9)]
        self.assertEqual(sel_gpu.continuation_start(offsets, 6), 2)
        self.assertEqual(sel_gpu.continuation_start(offsets, 5), 2)  # a token straddling the start is excluded
        with self.assertRaises(ValueError):
            sel_gpu.continuation_start(offsets, 10)

    def test_score_deltas(self):
        backend = FakeBackend({})
        backend.retrieve = None  # v1.1: scoring never searches; it uses the replayed observations
        job = {"id": "EGS|nq:1", "item": "nq:1", "question": "who", "cands": [{"key": "paris", "surface": "Paris"}],
               "trajs": [{"rollout": 0, "turns": [{"action": "search", "query": "q"}], "shown": [["d1", "d2", "d3"]]},
                         {"rollout": 1, "turns": [{"action": "answer", "query": None}], "shown": []}]}
        row = sel_gpu.task_score([job], backend, {})[0]
        self.assertEqual(row["deltas"], {"paris": [10.0]})  # only the trajectory with a search
        job["trajs"][0]["shown"] = []
        with self.assertRaises(ValueError):
            sel_gpu.task_score([job], backend, {})

    def test_retrieve_is_one_batch(self):
        backend = FakeBackend({})
        calls = []
        inner = backend.retrieve
        backend.retrieve = lambda queries: calls.append(list(queries)) or inner(queries)
        rows = sel_gpu.task_retrieve([{"id": "1", "query": "b"}, {"id": "2", "query": "a"},
                                      {"id": "3", "query": "b"}], backend, {})
        self.assertEqual(calls, [["a", "b"]])
        self.assertEqual(rows[1]["docs"], ["doc-a-0", "doc-a-1", "doc-a-2"])
        self.assertEqual(sel_gpu.MODES["score"], "score")
        self.assertEqual(sel_gpu.MODES["replay"], "search")  # no vLLM engine next to the E5 encoder


if __name__ == "__main__":
    unittest.main()
