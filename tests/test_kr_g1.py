import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_vocab, toy_retriever, whitespace_encode  # noqa: E402

from work3 import kr_g1  # noqa: E402
from work3.kr_lens import Lens, key_hash, world_seed  # noqa: E402
from work3.rspo_text import INVALID_MESSAGE, information_block  # noqa: E402

VOCAB = make_vocab()[0]
PASSAGES = ['"Smith"\nSmith lived in the town of Dover with Jones.', '"Jones"\nJones was born in the city of Leeds.',
            '"Moore"\nMoore left the river town.', '"Other"\nnothing about names here at all.',
            '"Wilson"\nWilson Brown and Taylor met.']
ITEMS = [{"item": f"nq:{i:04d}", "dataset": "nq", "qkey": str(i), "question": q, "golden": g, "order": i,
          "name_answer": True}
         for i, (q, g) in enumerate([("where did Smith live?", ["Dover"]), ("who was born in Leeds with Jones?",
                                                                             ["Jones", "Mr Jones"]),
                                     ("what is nothing?", ["Wilson"])])]


class Backend:
    """A scripted model: first turn searches for the last words of the question, the second answers `answer`."""

    def __init__(self, answer="Dover", search_first=True, probe_answer="Dover"):
        self.answer, self.search_first, self.probe_answer = answer, search_first, probe_answer
        self.retrieve_calls, self.generate_calls, self.contents = [], [], PASSAGES
        self._retrieve = toy_retriever([p.replace("\n", " ") for p in PASSAGES])
        self.encode = whitespace_encode

    def encode_prompt(self, question_text):
        return ["PROMPT"] + kr_g1.user_message(question_text).split()

    def generate(self, active, t, seeds, limits):
        self.generate_calls.append([(traj.cond, traj.item, traj.rollout, t, seed, traj.greedy)
                                    for traj, seed in zip(active, seeds)])
        out = []
        for traj in active:
            question = " ".join(traj.context).split("Question:")[1].split("</information>")[0]
            if traj.cond.startswith("P"):
                out.append((f"<answer> {self.probe_answer} </answer>", 6, "stop", "</answer>"))
            elif t == 1 and self.search_first:
                out.append((f"<think>x</think> <search> {' '.join(question.split()[-4:-1])} </search>", 9, "stop",
                            "</search>"))
            else:
                out.append((f"<answer> {self.answer} </answer>", 6, "stop", "</answer>"))
        return out

    def retrieve(self, queries):
        self.retrieve_calls.append(list(queries))
        return self._retrieve(queries)

    def contents_of(self, doc):
        return self.contents[doc]


def run_group(group, agent="A1", items=ITEMS, backend=None, rollouts=None):
    backend = backend or Backend()
    return backend, kr_g1.process_unit(group, agent, items, VOCAB, backend, rollouts)


class G1Test(unittest.TestCase):
    def test_conditions_and_counts_of_the_main_group(self):
        _, records = run_group("main")
        by_cond = {}
        for row in records:
            by_cond[row["cond"]] = by_cond.get(row["cond"], 0) + 1
        self.assertEqual(by_cond, {"R": 15, "F": 15, "S": 15})
        self.assertEqual(kr_g1.expected_records("A1", "main", 3), 45)
        self.assertEqual(kr_g1.expected_records("A1", "closed", 3), 27)
        self.assertEqual(kr_g1.expected_records("A2", "closed", 3), 9)
        self.assertEqual(kr_g1.agent_groups("A1"), ("main", "closed", "probe"))
        self.assertEqual(kr_g1.agent_groups("A2"), ("main", "closed"))

    def test_queries_reach_the_retriever_in_real_names_and_passages_come_back_renamed(self):
        backend, records = run_group("main")
        real = [row for row in records if row["cond"] == "R" and row["item"] == "nq:0000"][0]
        fic = [row for row in records if row["cond"] == "F" and row["item"] == "nq:0000"][0]
        self.assertTrue(backend.retrieve_calls)
        lens = Lens(VOCAB, "fic", fic["seed"])
        shown = [t for t in fic["turns"] if t["obs"]][0]
        self.assertIn(lens.rename("Smith").casefold(), shown["obs"].casefold())
        self.assertNotIn("smith", shown["obs"].casefold())
        self.assertIn("Doc 1(Title: ", shown["obs"])  # interface text intact
        self.assertEqual(real["turns"][0]["obs"], information_block([PASSAGES[i] for i in real["turns"][0]["shown"]]))
        self.assertEqual(real["turns"][0]["shown"], fic["turns"][0]["shown"])  # same documents, only renamed

    def test_all_queries_of_renamed_worlds_are_unrenamed_before_retrieval(self):
        backend, _ = run_group("main")
        flat = {q for call in backend.retrieve_calls for q in call}
        # the model wrote renamed words in F and S; the retriever never sees a fictional word
        fic_words = set(VOCAB.fic_index)
        for query in flat:
            self.assertFalse(fic_words & set(query.casefold().split()), query)

    def test_gold_answers_are_renamed_per_world_and_both_ems_are_kept(self):
        backend = Backend(answer="Jones")
        _, records = run_group("main", backend=backend, items=ITEMS[1:2])
        real = [row for row in records if row["cond"] == "R"][0]
        fic = [row for row in records if row["cond"] == "F"][0]
        self.assertEqual((real["em"], real["em_real"]), (1, 1))
        # the model answers the real name in the renamed world: wrong there, right against the real gold
        self.assertEqual((fic["em"], fic["em_real"]), (0, 1))

    def test_seeds_are_shared_across_worlds_of_a_group_and_follow_the_formula(self):
        backend, _ = run_group("main")
        seeds = {}
        for call in backend.generate_calls:
            for cond, item, rollout, t, seed, _ in call:
                seeds.setdefault((item, rollout, t), set()).add(seed)
        self.assertTrue(all(len(value) == 1 for value in seeds.values()))
        self.assertEqual(kr_g1.request_seed("main", "nq:0000", 2, 1),
                         int(key_hash("sample", "main", "nq:0000", 2, 1)[:8], 16))
        self.assertNotEqual(kr_g1.request_seed("closed", "nq:0000", 2, 1), kr_g1.request_seed("main", "nq:0000", 2, 1))
        self.assertTrue(key_hash("sample", "main", "a", 0, 1).startswith(
            __import__("hashlib").sha256("kr_h1_v1|sample|main|a|0|1".encode()).hexdigest()[:8]))

    def test_closed_book_returns_the_empty_block_and_never_retrieves(self):
        backend, records = run_group("closed")
        self.assertEqual(backend.retrieve_calls, [])
        self.assertEqual({row["cond"] for row in records}, {"C", "CF", "CS"})
        self.assertEqual(len(records), 27)
        for row in records:
            self.assertEqual(row["turns"][0]["obs"], information_block([]))
            self.assertEqual(row["n_search"], 1)
        _, records = run_group("closed", agent="A2")
        self.assertEqual({row["cond"] for row in records}, {"C"})
        self.assertEqual(len(records), 9)

    def test_the_world_of_a_closed_condition_matches_its_main_condition(self):
        _, main = run_group("main")
        _, closed = run_group("closed")
        for item in ITEMS:
            f_seed = [r["seed"] for r in main if r["cond"] == "F" and r["item"] == item["item"]][0]
            cf_seed = [r["seed"] for r in closed if r["cond"] == "CF" and r["item"] == item["item"]][0]
            self.assertEqual(f_seed, cf_seed)
            self.assertEqual(f_seed, world_seed("g1", item["item"], 0))

    def test_probe_prefix_fixed_passage_and_greedy_decoding(self):
        backend = Backend()
        _, records = run_group("probe", backend=backend)
        self.assertEqual({row["cond"] for row in records}, {"PR", "PF", "PS"})
        row = [r for r in records if r["cond"] == "PF" and r["item"] == "nq:0000"][0]
        lens = Lens(VOCAB, "fic", row["seed"])
        first = row["turns"][0]
        self.assertEqual(first["text"], f"<search> {lens.rename(ITEMS[0]['question'])} </search>")
        self.assertEqual(first["finish"], "forced")
        self.assertEqual(first["shown"], [row["probe_doc"]])
        self.assertEqual(first["obs"], information_block([lens.rename(PASSAGES[row["probe_doc"]])]))
        self.assertTrue(all(call[-1] is True for calls in backend.generate_calls for call in calls))
        self.assertEqual(row["turns"][1]["t"], 2)
        self.assertEqual(backend.generate_calls[0][0][3], 2)  # generation starts at turn 2

    def test_probe_passage_is_the_best_ranked_of_the_first_twenty_with_an_alias(self):
        pool = [(3, 1.0), (1, 0.9), (0, 0.8)]
        found = kr_g1.pick_probe_doc(pool, ["Dover"], lambda doc: PASSAGES[doc])
        self.assertEqual(found, 0)
        self.assertIsNone(kr_g1.pick_probe_doc(pool, ["Atlantis"], lambda doc: PASSAGES[doc]))
        self.assertIsNone(kr_g1.pick_probe_doc(pool, ["yes"], lambda doc: PASSAGES[doc]))
        late = [(3, 1.0)] * 20 + [(0, 0.5)]
        self.assertIsNone(kr_g1.pick_probe_doc(late, ["Dover"], lambda doc: PASSAGES[doc]))

    def test_probe_stops_after_two_more_turns_and_later_searches_are_empty(self):
        class Searching(Backend):
            def generate(self, active, t, seeds, limits):
                return [("<search> again </search>", 4, "stop", "</search>") for _ in active]

        backend = Searching()
        _, records = run_group("probe", backend=backend, items=ITEMS[:1])
        for row in records:
            self.assertEqual([t["t"] for t in row["turns"]], [1, 2, 3])
            self.assertEqual(row["turns"][1]["obs"], information_block([]))
            self.assertEqual(row["turns"][1]["shown"], [])

    def test_five_turn_limit_and_invalid_actions(self):
        class Rambling(Backend):
            def generate(self, active, t, seeds, limits):
                return [("I do not know", 3, "stop", None) for _ in active]

        _, records = run_group("main", backend=Rambling(), items=ITEMS[:1])
        for row in records:
            self.assertEqual(len(row["turns"]), kr_g1.LAST_TURN)
            self.assertEqual(row["turns"][0]["obs"], INVALID_MESSAGE)
            self.assertEqual(row["n_invalid"], kr_g1.LAST_TURN - 1)
            self.assertIsNone(row["answer"])

    def test_useful_queries_and_ungrounded_answers(self):
        _, records = run_group("main", items=ITEMS[:1])
        real = [row for row in records if row["cond"] == "R"][0]
        search = real["turns"][0]
        self.assertTrue(search["hit"] and search["useful"])  # the passage about Smith contains "Dover"
        self.assertFalse(real["ungrounded"])
        _, records = run_group("main", backend=Backend(answer="Atlantis"), items=ITEMS[:1])
        self.assertTrue(all(row["ungrounded"] for row in records))

    def test_smoke_rollout_override(self):
        _, records = run_group("main", rollouts=1)
        self.assertEqual(len(records), 9)

    def test_chunks_are_written_atomically_and_resumed(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            todo = kr_g1.pending_units(root, ["A1", "A2"], 600)
            self.assertEqual(len(todo), (3 + 2) * 3)
            _, records = run_group("closed", items=ITEMS[:1])
            kr_g1.write_unit(kr_g1.unit_path(root, "A1", "main", 1), records)
            self.assertEqual(len(kr_g1.pending_units(root, ["A1", "A2"], 600)), 14)
            self.assertNotIn(("A1", "main", 1), kr_g1.pending_units(root, ["A1", "A2"], 600))
            self.assertEqual(kr_g1.read_unit(kr_g1.unit_path(root, "A1", "main", 1)), json.loads(
                json.dumps(records)))
            self.assertFalse(list(root.rglob("*.tmp")))
            claims = root / "claims"
            self.assertTrue(kr_g1.claim(claims, "main-001"))
            self.assertFalse(kr_g1.claim(claims, "main-001"))
            self.assertEqual([len(chunk) for chunk in kr_g1.chunks_of(list(range(600)))], [250, 250, 100])


if __name__ == "__main__":
    unittest.main()
