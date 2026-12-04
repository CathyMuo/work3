import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_vocab  # noqa: E402

from work3 import kr_eval, kr_reward, kr_tool, p1_agent  # noqa: E402
from work3.kr_lens import Lens, world_seed  # noqa: E402

VOCAB, ROWS, _ = make_vocab()
PASSAGES = ['"Smith"\nSmith lived in Dover with Jones.', '"Jones"\nJones was born in Leeds.']


class Upstream:
    """The upstream search tool: records the queries and returns the formatted passages for them."""

    def __init__(self):
        self.seen = []

    async def create(self, instance_id=None, **kwargs):
        return instance_id

    async def execute(self, instance_id, parameters, **kwargs):
        self.seen.append(list(parameters["query_list"]))
        return json.dumps({"result": p1_agent.passages_to_string(PASSAGES)}), 0.0, {"n": 1}

    async def release(self, instance_id, **kwargs):
        return None


def call(tool, kwargs, queries):
    async def go():
        await tool.create("i1", create_kwargs=kwargs)
        out = await tool.execute("i1", {"query_list": queries})
        await tool.release("i1")
        return out

    return asyncio.run(go())


class ToolTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        import os
        from work3 import kr_vocab
        from kr_fixtures import make_corpus

        stats = {}
        for text in make_corpus():
            kr_vocab.count_text(text, stats)
        rows, fic, manifest = kr_vocab.build_from_stats(stats, 1, 0)
        kr_vocab.write_tables(self.directory.name, rows, fic, manifest)
        os.environ["KR_VOCAB_DIR"] = self.directory.name
        kr_tool.shared_vocab.cache_clear()
        self.tool_class = kr_tool.make_tool_class(Upstream)

    def tearDown(self):
        self.directory.cleanup()

    def test_identity_lens_returns_the_upstream_response_untouched(self):
        plain, wrapped = Upstream(), self.tool_class()
        expected = call(plain, {}, ["who lived with Smith"])
        for kwargs in ({}, {"kr_lens": "none", "kr_seed": ""}):
            wrapped = self.tool_class()
            self.assertEqual(call(wrapped, kwargs, ["who lived with Smith"]), expected)
            self.assertEqual(wrapped.seen, [["who lived with Smith"]])

    def test_renamed_rows_unrename_queries_and_rename_passages(self):
        seed = world_seed("train", "nq:abc", 0)
        lens = Lens(VOCAB, "fic", seed)
        tool = self.tool_class()
        query = lens.rename("who lived with Smith")
        response, reward, metrics = call(tool, {"kr_lens": "fic", "kr_seed": seed}, [query])
        self.assertEqual(tool.seen, [["who lived with Smith"]])
        result = json.loads(response)["result"]
        self.assertIn("Doc 1 (Title: ", result)  # interface text is not renamed
        self.assertNotIn("Smith", result)
        self.assertIn(lens.rename("Smith").casefold(), result.casefold())
        self.assertEqual((reward, metrics), (0.0, {"n": 1}))

    def test_a_real_name_in_a_fictional_query_is_sanitised(self):
        seed = world_seed("train", "nq:abc", 0)
        tool = self.tool_class()
        call(tool, {"kr_lens": "fic", "kr_seed": seed}, ["Smith and the town"])
        self.assertTrue(tool.seen[0][0].casefold().startswith(VOCAB.void_prefix))

    def test_map_text_handles_the_shapes_of_a_response(self):
        shout = str.upper
        self.assertEqual(kr_tool.map_text("abc", shout), "ABC")
        self.assertEqual(kr_tool.map_text(('{"result": "abc"}', 1), shout), ('{"result": "ABC"}', 1))

        class Answer:
            text = "abc"

        self.assertEqual(kr_tool.map_text(Answer(), shout).text, "ABC")
        self.assertEqual(kr_tool.queries_of({"query_list": "one"}), ["one"])


class RewardTest(unittest.TestCase):
    BLOCK = '<tool_response>\n{"result": "Doc 1 (Title: A) text"}\n</tool_response>'
    EMPTY = '<tool_response>\n{"result": "No search results found."}\n</tool_response>'

    def test_tool_counts_and_gate(self):
        text = f"a {self.BLOCK} b {self.BLOCK} c {self.EMPTY}"
        self.assertEqual(kr_reward.tool_counts(text), (3, 2))
        self.assertEqual(kr_reward.gated(1.0, text), (1.0, 3, 2))
        self.assertEqual(kr_reward.gated(1.0, f"a {self.BLOCK} {self.EMPTY}"), (0.0, 2, 1))
        self.assertEqual(kr_reward.gated(0.0, text)[0], 0.0)
        self.assertEqual(kr_reward.gated(1.0, "no tools")[0], 0.0)
        self.assertEqual(kr_reward.gated(1.0, f"{self.BLOCK}", minimum=1)[0], 1.0)

    def test_reward_calls_the_template_function_then_gates(self):
        import os
        with tempfile.TemporaryDirectory() as root:
            module = Path(root) / "upstream_reward.py"
            module.write_text("def score(data_source, solution_str, ground_truth, extra_info=None, **kw):\n"
                              "    return 1.0 if '<answer> right </answer>' in solution_str else 0.0\n")
            log = Path(root) / "log.jsonl"
            os.environ.update(KR_UPSTREAM_REWARD_PATH=str(module), KR_UPSTREAM_REWARD_NAME="score",
                              KR_REWARD_LOG=str(log))
            try:
                two = f"{self.BLOCK}{self.BLOCK}<answer> right </answer>"
                one = f"{self.BLOCK}<answer> right </answer>"
                self.assertEqual(kr_reward.compute_score_ra("nq", two, {}, {}), 1.0)
                self.assertEqual(kr_reward.compute_score_ra("nq", one, {}, {}), 0.0)
                self.assertEqual(kr_reward.compute_score_ra("nq", f"{self.BLOCK}{self.BLOCK}<answer> wrong </answer>",
                                                            {}, {}), 0.0)
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual([row["successes"] for row in rows], [2, 1, 2])
            finally:
                for name in ("KR_UPSTREAM_REWARD_PATH", "KR_UPSTREAM_REWARD_NAME", "KR_REWARD_LOG"):
                    os.environ.pop(name, None)


class FakeClients:
    def __init__(self):
        self.calls = []

    async def search(self, arguments):
        self.calls.append(arguments["query_list"])
        passages = [[PASSAGES[0], PASSAGES[1]] for _ in arguments["query_list"]]
        return p1_agent.format_results(passages), passages


class EvalTest(unittest.TestCase):
    def test_lens_search_wraps_the_callback_both_ways(self):
        lens = Lens(VOCAB, "shuf", "0f0f0f0f0f0f0f0f")
        clients = FakeClients()
        content, passages = asyncio.run(kr_eval.lens_search(clients, lens)({"query_list": [lens.rename("Smith")]}))
        self.assertEqual(clients.calls, [["Smith"]])
        self.assertNotIn("Smith", content)
        self.assertEqual(passages[0][0], lens.rename(PASSAGES[0]))
        self.assertEqual(content, p1_agent.format_results(passages))
        plain = asyncio.run(kr_eval.lens_search(clients, None)({"query_list": ["Smith"]}))
        self.assertEqual(plain[0], p1_agent.format_results([[PASSAGES[0], PASSAGES[1]]]))

    def test_an_episode_is_scored_against_the_world_gold_and_grounding_is_recorded(self):
        entry = {"item": "nq:1", "dataset": "nq", "question": "q", "golden": ["Dover"]}
        lens = Lens(VOCAB, "fic", "1234123412341234")
        golden = lens.rename_all(["Dover", "Smith"])
        clients = FakeClients()

        class Renderer:
            def render(self, messages, gen):
                return "|".join(str(m["content"]) for m in messages)

            def ntok(self, text):
                return len(text.split())

        texts = iter(['<tool_call>{"name": "search", "arguments": {"query_list": ["Smith"]}}</tool_call>',
                      f"<answer> {lens.rename('Smith')} </answer>"])

        async def generate(prompt, max_new):
            return next(texts), "stop"

        async def go():
            return await p1_agent.run_episode([p1_agent.message("user", "q")], Renderer(), generate,
                                              kr_eval.lens_search(clients, lens))

        episode = asyncio.run(go())
        row = kr_eval.eval_row(entry, "lens", 1, episode, golden)
        self.assertEqual((row["em"], row["n_tool"], row["answered"], row["ungrounded"]), (1, 1, True, False))
        self.assertEqual(row["world"], "lens")
        self.assertEqual(len(clients.calls), 1)
        self.assertTrue(clients.calls[0][0].casefold().startswith(VOCAB.void_prefix))  # a real name is sanitised

    def test_pending_chunks_follow_the_files_on_disk(self):
        with tempfile.TemporaryDirectory() as root:
            todo = kr_eval.pending(root, "KR", 50, 3125)
            self.assertEqual(len(todo), 4 * 13)
            path = kr_eval.eval_unit_path(root, "KR", 50, ("lens", 2), 5)
            self.assertTrue(str(path).endswith("lens2/chunk-005.jsonl"))
            from work3.kr_g1 import write_unit
            write_unit(path, [{"item": "x"}])
            self.assertEqual(len(kr_eval.pending(root, "KR", 50, 3125)), 4 * 13 - 1)
            self.assertEqual(kr_eval.load_rows(root, "KR", 50), [{"item": "x"}])


if __name__ == "__main__":
    unittest.main()
