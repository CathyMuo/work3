"""reach_diag_v1: the GPU-side tasks against a fake backend (reach_gpu)."""

import unicodedata
import unittest

from work3 import reach_core, reach_gpu, reach_text
from work3 import reach_selftest as st
from work3.reach_selftest import FakeBackend, World

ROWS = st.fake_rows("nq", "train", 300)


def job_of(kind, skip=0):
    found = [row for row in ROWS if st.kind_of(st.item_key("nq", row["qkey"])) == kind]
    row = found[skip]
    item = st.item_key("nq", row["qkey"])
    return {"id": item, "item": item, "dataset": "nq", "question": row["question"], "golden": row["golden"]}


def sample(kind, backend=None, greedy=False):
    backend = backend or FakeBackend(World(), "/fake/policy", "rsample")
    return reach_gpu.task_rsample([job_of(kind)], backend, {"label": "d1", "samples": 2, "greedy": greedy})


def trajectory(job, record):
    return {"set": "d1", "item": record["item"], "rollout": record["rollout"], "question": job["question"],
            "golden": job["golden"], "turns": record["turns"], "ctx_sha": record["ctx_sha"]}


class Scripted(FakeBackend):
    """Always searches; records the turn numbers it was asked for and the retrievals."""

    def __init__(self):
        super().__init__(World(), "/fake/policy", "cont")
        self.turns, self.retrievals = [], 0

    def generate(self, active, t, seeds, limits):
        self.turns.append(t)
        return [("<search> again and again </search>", 5, "stop", None) for _ in active]

    def retrieve(self, queries):
        self.retrievals += 1
        return super().retrieve(queries)


class Records(unittest.TestCase):
    def test_extended_record(self):
        job = job_of("R0E")
        records = sample("R0E", greedy=True)
        self.assertEqual([record["rollout"] for record in records], [0, 1, -1])
        first = records[0]
        for key in ("answer", "em", "T", "n_search", "n_invalid", "ctx_sha", "ctx_len", "hit", "ans_in_docs",
                    "turns"):
            self.assertIn(key, first)
        turn = first["turns"][0]
        for key in ("t", "seed", "action", "query", "text", "ctx_before", "text_tokens", "gen_tokens", "finish",
                    "shown", "cut", "hit", "hit_strict", "hit_ranks"):
            self.assertIn(key, turn)
        self.assertEqual(turn["seed"], reach_core.reach_seed("sample", "d1", job["item"], 0, 1))
        self.assertIsNone(records[2]["turns"][0]["seed"])
        self.assertEqual((turn["action"], len(turn["shown"]), turn["hit"], turn["hit_ranks"]), ("search", 3, True,
                                                                                               [0]))
        self.assertEqual((first["T"], first["em"], first["answer"]), (2, 0, st.WRONG))
        self.assertIsNone(first["turns"][1]["shown"])

    def test_rebuild_matches_the_sample(self):
        backend = FakeBackend(World(), "/fake/policy", "rsample")
        for kind in ("R0E", "R1", "NOANS", "CORRECT"):
            job = job_of(kind)
            for record in sample(kind, backend):
                ids, starts, blocks = reach_gpu.rebuild(job["question"], record["turns"], backend)
                self.assertEqual(reach_gpu.context_sha(ids), record["ctx_sha"])
                self.assertEqual(len(ids), record["ctx_len"])
                self.assertEqual([starts[turn["t"]] for turn in record["turns"]],
                                 [turn["ctx_before"] for turn in record["turns"]])
                prefix, _, _ = reach_gpu.rebuild(job["question"], record["turns"], backend, until=2)
                self.assertEqual(len(prefix), record["turns"][1]["ctx_before"] if len(record["turns"]) > 1
                                 else len(ids))

    def test_fifth_turn_search_not_executed(self):
        record = sample("NOANS")[0]
        self.assertEqual((len(record["turns"]), record["n_search"], record["answer"]), (5, 4, None))
        self.assertEqual([turn["shown"] is None for turn in record["turns"]], [False] * 4 + [True])

    def test_cut_observation(self):
        backend = FakeBackend(World(), "/fake/policy", "rsample")
        for skip in range(12):
            job = job_of("R0E", skip)
            if st.code_of(job["item"])[1] < "m":  # the long gold page
                record = reach_gpu.task_rsample([job], backend, {"label": "d1", "samples": 1})[0]
                self.assertTrue(record["turns"][0]["cut"])
                self.assertTrue(record["turns"][0]["hit"])
                return
        self.fail("no cut observation found")


class Verify(unittest.TestCase):
    def verify(self, kind):
        job = job_of(kind)
        record = sample(kind)[0]
        backend = FakeBackend(World(), "/fake/policy", "verify")
        return reach_gpu.task_verify([{"id": "x", "item": job["item"], "rollout": 0, "question": job["question"],
                                       "golden": job["golden"], "turns": record["turns"]}], backend, {})[0], job

    def test_r1(self):
        row, job = self.verify("R1")
        code = st.code_of(job["item"])
        self.assertTrue(row["r1"])
        self.assertEqual((row["t_star"], row["t_star_action"]), (1, "search"))
        self.assertEqual((row["star"]["e"], row["star"]["q"], row["star"]["template"], row["star"]["source"]),
                         (f"Kalver {code}", f"Kalver {code}", 1, "think"))
        placebo = [cand for cand in row["cands"] if cand["e"] == f"Morvan {code}"][0]
        self.assertEqual((placebo["r1"], bool(placebo["r2"])), (False, False))
        self.assertEqual(row["star"]["tokens"], len(st.encode(reach_text.relabel(f"Kalver {code}", f"Kalver {code}"))))
        self.assertAlmostEqual(row["leak_bits"], reach_text.leak_bits(row["n_queries_star"]))
        self.assertEqual([point["t"] for point in row["points"]], [1, 2])
        found = reach_core.placebo_of(row)
        self.assertEqual(found["e"], f"Morvan {code}")

    def test_r2(self):
        row, _ = self.verify("R2")
        self.assertFalse(row["r1"])
        self.assertNotIn("star", row)

    def test_batched_blocks_same_rows(self):
        """O10: the observation blocks of the pools are tokenized in batches; the rows are the same as one call per
        block, also when the batches are smaller than the pools."""
        class Many(FakeBackend):
            batches = []

            def encode_many(self, texts):
                self.batches.append(len(texts))
                return [st.encode(text) for text in texts]

        jobs = []
        for kind in ("R1", "R2", "R0E"):
            job, record = job_of(kind), sample(kind)[0]
            jobs.append({"id": kind, "item": job["item"], "rollout": 0, "question": job["question"],
                         "golden": job["golden"], "turns": record["turns"]})
        plain = reach_gpu.task_verify(jobs, FakeBackend(World(), "/fake/policy", "verify"), {})
        saved = reach_gpu.ENCODE_CHUNK
        try:
            reach_gpu.ENCODE_CHUNK = 2
            many = Many(World(), "/fake/policy", "verify")
            self.assertEqual(reach_gpu.task_verify(jobs, many, {}), plain)
        finally:
            reach_gpu.ENCODE_CHUNK = saved
        self.assertGreater(len(Many.batches), 1)
        self.assertTrue(all(size <= 2 for size in Many.batches))


class Continuations(unittest.TestCase):
    def relabel_job(self, t, k=2, kind="R1"):
        job = job_of(kind)
        record = sample(kind)[0]
        code = st.code_of(job["item"])
        return {"id": "r", "kind": "relabel", "branch": "hqr", "t": t, "e": f"Kalver {code}", "q": f"Kalver {code}",
                "k": k, **trajectory(job, record)}

    def test_relabel_branch(self):
        backend = FakeBackend(World(), "/fake/policy", "cont")
        row = reach_gpu.task_cont([self.relabel_job(1)], backend, {})[0]
        self.assertEqual((row["v3"], row["em"]), (True, [1, 1]))

    def test_turn_numbers_after_relabel(self):
        backend = Scripted()
        reach_gpu.task_cont([self.relabel_job(4, k=1, kind="NOANS")], backend, {})  # five recorded turns
        self.assertEqual(backend.turns, [5])  # t* = 4: one turn left
        self.assertEqual(backend.retrievals, 1)  # q* only: the 5th turn's search is not executed
        backend = Scripted()
        reach_gpu.task_cont([self.relabel_job(1, k=1)], backend, {})
        self.assertEqual(backend.turns, [2, 3, 4, 5])
        self.assertEqual(backend.retrievals, 1 + 3)

    def test_hinted_turn(self):
        job = job_of("R0E")
        record = sample("R0E")[0]
        backend = FakeBackend(World(), "/fake/policy", "cont")
        hint = {"id": "h", "kind": "hint", "hint": "r0", "T": record["T"], "k": 2, **trajectory(job, record)}
        row = reach_gpu.task_cont([hint], backend, {})[0]
        self.assertEqual((row["v3"], row["v4"], row["g"], row["title"]), (True, True, job["golden"][0],
                                                                         f"Gold page {st.code_of(job['item'])}"))
        self.assertEqual([out["passed"] for out in row["outs"]], [True, True])
        self.assertTrue(all(out["cites"] and out["usable"] for out in row["outs"]))
        ids, starts, blocks, _ = reach_gpu.checked_rebuild(hint, backend)
        state, _, _, _ = reach_gpu.hinted_state(hint, backend, ids, starts, blocks)
        self.assertIn(reach_text.hint_r0(job["golden"][0], row["title"]), st.decode(state))
        self.assertEqual(len(state) - len(ids[:starts[record["T"]]]),
                         len(st.encode(reach_text.hint_r0(job["golden"][0], row["title"]) + reach_text.INFO_CLOSE))
                         - (len(st.encode(reach_text.INFO_CLOSE)) if not blocks[-1]["cut"] else 0))

    def test_v3_and_v4_detect_drift(self):
        job = job_of("R0E")
        record = sample("R0E")[0]
        hint = {"id": "h", "kind": "hint", "hint": "r0", "T": record["T"], "k": 1, **trajectory(job, record)}
        row = reach_gpu.task_cont([hint], FakeBackend(World(v3_break=True), "/fake/policy", "cont"), {})[0]
        self.assertFalse(row["v3"])
        row = reach_gpu.task_cont([hint], FakeBackend(World(v4_break=True), "/fake/policy", "cont"), {})[0]
        self.assertFalse(row["v4"])

    def uncut_hint(self):
        """An R0E hint whose gold page is not cut in the observation (its title reaches the hint line whole)."""
        for skip in range(20):
            job = job_of("R0E", skip)
            if st.code_of(job["item"])[1] >= "m":
                record = sample("R0E")[0] if skip == 0 else reach_gpu.task_rsample(
                    [job], FakeBackend(World(), "/fake/policy", "rsample"),
                    {"label": "d1", "samples": 1, "greedy": False})[0]
                return job, record
        raise AssertionError("no uncut gold page")

    def test_v4_with_decomposed_and_plain_titles(self):
        """F1: a title stored decomposed (NFD) comes back composed from decode; V4 compares in NFC and passes, for a
        decomposable title and for one without a decomposition (o with stroke), and the hinted ids are unchanged."""
        for word, decomposable in (("Go\u0301mez Rus\u030ce", True), ("Troms\u00f8", False)):
            world = World(title_word=word)
            job, _ = self.uncut_hint()
            record = reach_gpu.task_rsample([job], FakeBackend(world, "/fake/policy", "rsample"),
                                            {"label": "d1", "samples": 1, "greedy": False})[0]
            hint = {"id": "h", "kind": "hint", "hint": "r0", "T": record["T"], "k": 1, **trajectory(job, record)}
            backend = FakeBackend(world, "/fake/policy", "cont")
            row = reach_gpu.task_cont([hint], backend, {})[0]
            self.assertIn(word, row["title"])
            self.assertEqual((row["v3"], row["v4"]), (True, True), word)
            ids, starts, blocks, _ = reach_gpu.checked_rebuild(hint, backend)
            state, _, _, _ = reach_gpu.hinted_state(hint, backend, ids, starts, blocks)
            line = reach_text.hint_r0(row["g"], row["title"])
            self.assertEqual(line in st.decode(state), not decomposable)  # the old plain substring test
            self.assertEqual(state[len(state) - len(st.encode(line + reach_text.INFO_CLOSE)):],
                             st.encode(line + reach_text.INFO_CLOSE))  # the ids of encode(line), as before

    def test_hint_intact(self):
        nfd = reach_text.hint_r0("Zorbin Abcdef", "Lima - Peru\u0301")
        decoded = "Doc 1(Title: x) text" + unicodedata.normalize("NFC", nfd) + "</information>"
        self.assertNotIn(nfd, decoded)
        self.assertTrue(reach_gpu.hint_intact(nfd, decoded))
        plain = reach_text.hint_r0("Zorbin Abcdef", "Troms\u00f8")
        self.assertEqual(unicodedata.normalize("NFD", plain), plain)
        self.assertTrue(reach_gpu.hint_intact(plain, "x" + plain + "y"))
        self.assertFalse(reach_gpu.hint_intact(nfd, decoded.replace("Hint:", "")))
        self.assertFalse(reach_gpu.hint_intact("", decoded))

    def test_ungated_hint(self):
        job = job_of("R2")
        record = sample("R2")[0]
        hint = {"id": "m", "kind": "hint", "hint": "me", "T": record["T"], "k": 1, **trajectory(job, record)}
        row = reach_gpu.task_cont([hint], FakeBackend(World(), "/fake/policy", "cont"), {})[0]
        self.assertTrue(row["v4"])
        self.assertTrue(row["outs"][0]["passed"])


class Evaluation(unittest.TestCase):
    def test_state_and_e2e(self):
        job = job_of("R0E")
        record = sample("R0E")[0]
        state = {"id": "s", "kind": "state", "cls": "R0E", "T": record["T"], **trajectory(job, record)}
        e2e = {"id": "e", "kind": "e2e", **job}
        rows = reach_gpu.task_eval([state, e2e], FakeBackend(World(), "/run/models/EGR", "eval"), {})
        self.assertEqual((rows[0]["v3"], rows[0]["em"], rows[0]["first_action"]), (True, 1, "answer"))
        self.assertEqual((rows[1]["em"], rows[1]["hit"], rows[1]["answered"]), (1, True, True))
        rows = reach_gpu.task_eval([state], FakeBackend(World(), "/fake/policy", "eval"), {})
        self.assertEqual(rows[0]["em"], 0)


class Operational(unittest.TestCase):
    """O1-O4, O7 without a GPU: the fallback ladder, the timing proxy and V1's two searches."""

    def test_shrink_ladder(self):
        setting = {"query_block": 1024, "doc_block": 131072, "encode_budget": 16384}
        seen = [setting]
        while True:
            smaller = reach_gpu.shrink(seen[-1])
            if smaller is None:
                break
            seen.append(smaller)
        self.assertEqual(seen[1], {"query_block": 512, "doc_block": 131072, "encode_budget": 16384})
        self.assertEqual(seen[-1], reach_gpu.FLOOR)
        self.assertEqual(len(seen), 1 + 2 + 2 + 2)

    def test_timed_counts_and_passes_through(self):
        backend, timing = Scripted(), {}
        timed = reach_gpu.Timed(backend, timing)
        req = reach_gpu.Req("i", timed.encode_prompt("q"), greedy=True, golden=["x"])
        reach_gpu.run_turns([req], timed, lambda r, t: 0)
        self.assertEqual(backend.turns, [1, 2, 3, 4, 5])
        self.assertEqual((timing["gen_calls"], timing["sequences"], timing["gen_tokens"], timing["search_calls"],
                          timing["queries"], backend.retrievals), (5, 5, 25, 4, 4, 4))
        self.assertGreaterEqual(timing["gen_s"], 0.0)
        # O9: sequences, generated tokens and the longest output of every call
        self.assertEqual([[call[0], call[2], call[3]] for call in timing["gen_log"]], [[1, 5, 5]] * 5)
        self.assertFalse(hasattr(timed, "searcher"))

    def test_replaycheck_second_search(self):
        class Twice(FakeBackend):
            def __init__(self, world, differ):
                super().__init__(world, "/fake/policy", "replaycheck")
                self.differ, self.used = differ, False

            def reference_retrieve(self, queries):
                self.used = True
                found = self.retrieve(queries)
                if self.differ:
                    found = {query: (list(reversed(pool)), tie) for query, (pool, tie) in found.items()}
                return found

        jobs = [{"id": "q1", "query": "alpha topic"}, {"id": "q2", "query": "beta topic"}]
        for differ in (False, True):
            backend = Twice(World(), differ)
            rows = reach_gpu.process_unit("replaycheck", jobs, backend, {}, {})
            self.assertTrue(backend.used)
            self.assertEqual([row["same"] for row in rows], [not differ] * 2)
            self.assertEqual([row["pool_same"] for row in rows], [not differ] * 2)
        rows = reach_gpu.task_replaycheck(jobs, FakeBackend(World(), "/fake/policy", "replaycheck"), {})
        self.assertTrue(all(row["same"] and row["pool_same"] for row in rows))


if __name__ == "__main__":
    unittest.main()
