"""The census workers without a GPU: question records, the tokenizer calls, the retrieval client (batches, retries,
turns between workers), the arguments given to vLLM, batching for the scorer, claiming and resuming of chunks, and the
verl route's inputs. The torch parts are compared with values worked out by hand where torch is installed."""

import contextlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # not "tests.": another package may own that name

from dgr_census_fakes import EOS, FakeCodec, corpus, item
from work3 import dgr_census as dc
from work3 import dgr_census_gpu as gpu
from work3.mv_core import read_chunk, write_chunk

try:
    import torch
except ImportError:
    torch = None


def answer(queries, topk):
    return {"result": [[{"document": {"id": key, "contents": text}, "score": score}
                        for key, text, score in corpus(query)[:topk]] for query in queries]}


class Items(unittest.TestCase):
    def test_make_item(self):
        prompt = [{"role": "user", "content": "Q\n"}]
        found = gpu.make_item("ssub", 7, "nq", prompt, {"target": ["a", "b"]}, 3)
        self.assertEqual(found, {"panel": "ssub", "row": 7, "source": "nq", "content": "Q\n", "golds": ["a", "b"],
                                 "index": 3})
        self.assertEqual(gpu.make_item("ssub", 7, "nq", prompt, {"target": "a"}, 3)["golds"], ["a"])
        for bad in (prompt * 2, [{"role": "system", "content": "Q"}]):
            with self.assertRaises(dc.CensusError):
                gpu.make_item("ssub", 7, "nq", bad, {"target": ["a"]}, 3)
        with self.assertRaises(dc.CensusError):
            gpu.make_item("ssub", 7, "nq", prompt, {"target": []}, 3)

    def test_verl_rows(self):
        items = [item(row=5, golds=("a", "b")), item(row=9)]
        rows = gpu.verl_rows(items, 3)
        self.assertEqual([row["extra_info"]["index"] for row in rows], [0, 1, 2])
        self.assertEqual(rows[2]["prompt"], rows[0]["prompt"])  # a filler with its own index
        self.assertEqual(rows[0]["reward_model"]["ground_truth"], {"target": ["a", "b"]})
        self.assertEqual(rows[0]["prompt"], [{"role": "user", "content": items[0]["content"]}])


class Tokenizer:
    """The calls Codec makes, with one token per character."""

    chat_template, pad_token_id, eos_token_id, pad_token, eos_token = "x", 0, 1, "<p>", "<e>"

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        assert add_special_tokens is False
        out = {"input_ids": [ord(char) if char != "~" else 0 for char in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(k, k + 1) for k in range(len(text))]
        return out

    def batch_decode(self, rows, skip_special_tokens=False):
        assert skip_special_tokens
        return ["".join(chr(token) for token in row if token > 1) for row in rows]

    def decode(self, ids):
        return "".join(chr(token) if token > 1 else "<s>" for token in ids)

    def apply_chat_template(self, chat, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        return f"<{chat[0]['role']}>{chat[0]['content']}<assistant>"


class CodecCalls(unittest.TestCase):
    def test_calls(self):
        codec = gpu.Codec(Tokenizer())
        self.assertEqual(codec.encode("a~b"), [97, 98])  # padding ids drop out, as in the trainer's tensors
        self.assertEqual(codec.offsets("ab"), ([97, 98], [(0, 1), (1, 2)]))
        self.assertEqual((codec.decode([97, 1, 0]), codec.decode_raw([97, 1])), ("a", "a<s>"))
        self.assertEqual(codec.chat("hi"), "<user>hi<assistant>")
        plain = Tokenizer()
        plain.chat_template, plain.pad_token_id = None, None
        codec = gpu.Codec(plain)
        self.assertEqual((codec.chat("hi"), codec.pad), ("hi", 1))

    def test_check(self):
        self.assertIsInstance(gpu.Codec(Tokenizer()).check(), gpu.Codec)

        class Lossy(Tokenizer):
            def batch_decode(self, rows, skip_special_tokens=False):
                return [text.replace("  ", " ").replace(" </", "</") for text in super().batch_decode(rows, True)]

        class Shifted(Tokenizer):
            def __call__(self, text, **options):
                out = super().__call__(text, **options)
                if "offset_mapping" in out:
                    out["offset_mapping"] = [(0, 0)] * len(text)
                return out

        for broken in (Lossy, Shifted):
            with self.assertRaises(dc.CensusError):
                gpu.Codec(broken()).check()

    def test_left_padding_is_refused(self):
        """generation.py pads a batch of observations and then keeps the first 500 columns: with padding on the left
        a short observation would lose its end, which this module does not reproduce."""
        right, left = Tokenizer(), Tokenizer()
        right.padding_side, left.padding_side = "right", "left"
        self.assertIsInstance(gpu.Codec(right).check(), gpu.Codec)
        with self.assertRaisesRegex(dc.CensusError, "pads on the left"):
            gpu.Codec(left).check()


class Retrieval(unittest.TestCase):
    def client(self, post, scratch):
        self.pauses = []
        return gpu.Retriever("http://h/retrieve", Path(scratch) / "lock", post, self.pauses.append)

    def test_batches(self):
        calls = []

        def post(url, payload, timeout):
            calls.append((url, len(payload["queries"]), payload["topk"], payload["return_scores"], timeout))
            return answer(payload["queries"], payload["topk"])

        with tempfile.TemporaryDirectory() as scratch:
            client = self.client(post, scratch)
            out = client([f"q{k}" for k in range(300)])
        self.assertEqual(calls, [("http://h/retrieve", 256, 50, True, 900), ("http://h/retrieve", 44, 50, True, 900)])
        self.assertEqual((len(out), out[299][0], len(out[0])), (300, corpus("q299")[0], 50))

    def test_retry_and_give_up(self):
        failures = [OSError("reset"), ValueError("cut")]

        def post(url, payload, timeout):
            if failures:
                raise failures.pop()
            return answer(payload["queries"], payload["topk"])

        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(len(self.client(post, scratch)(["q"])), 1)
            self.assertEqual(self.pauses, [20.0, 40.0])
            failures[:] = [OSError("reset")] * 3
            with self.assertRaises(OSError):
                self.client(post, scratch)(["q"])

    def test_missing_results(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaises(dc.CensusError):
                self.client(lambda url, payload, timeout: {"result": []}, scratch)(["q"])


class EngineCalls(unittest.TestCase):
    def test_arguments(self):
        seen = {}

        class LLM:
            def __init__(self, **options):
                seen["options"] = options

            def generate(self, prompts, params, use_tqdm):
                seen["prompts"], seen["params"], seen["tqdm"] = prompts, params, use_tqdm
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=(5, EOS))]) for _ in prompts]

        module = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **options: options)
        with mock.patch.dict(sys.modules, {"vllm": module}):
            engine = gpu.Engine("/m", {"gpu_memory_utilization": 0.78, "max_num_seqs": 512,
                                       "max_num_batched_tokens": 32768})
        codec = FakeCodec()
        episodes = [dc.Episode(item(), dc.GREEDY, codec), dc.Episode(item(), 3, codec)]
        self.assertEqual(engine(episodes, 2), [[5, EOS], [5, EOS]])
        self.assertEqual(seen["options"]["max_model_len"], 4596)
        self.assertEqual((seen["options"]["dtype"], seen["options"]["enforce_eager"]), ("bfloat16", True))
        self.assertNotIn("generation_config", seen["options"])  # unknown to vLLM 0.6.3
        greedy, sampled = seen["params"]
        self.assertEqual((greedy["temperature"], greedy["top_p"], greedy["max_tokens"]), (0.0, 1.0, 500))
        self.assertEqual((sampled["temperature"], sampled["top_p"], sampled["top_k"]), (1.0, 0.95, -1))
        self.assertEqual(sampled["seed"], dc.request_seed("ssub", 0, 3, 2))
        self.assertEqual((sampled["stop"], sampled["include_stop_str_in_output"]), (["</search>"], True))
        self.assertEqual(seen["prompts"][0], {"prompt_token_ids": episodes[0].context})


class Evaluate(unittest.TestCase):
    """Section 2 of protocol v1.2: the evaluation phase of the workers."""

    def phase(self, scratch, turns):
        items = [item(row=row, source=("nq", "popqa")[row % 2]) for row in range(4)]
        write_chunk(Path(scratch) / "items.jsonl", items)
        codec = FakeCodec()
        seen = {}

        class Engine:
            def __init__(self, model, options):
                seen["engine"] = (model, options)

            def __call__(self, episodes, turn):
                seen.setdefault("samples", []).extend(episode.sample for episode in episodes)
                return [codec.encode(turns[episode.item["row"]][turn]) + [EOS] for episode in episodes]

        plan = {"items": str(Path(scratch) / "items.jsonl"), "model": "/m", "retriever_url": "u", "lock": "l",
                "engine": {"max_num_seqs": 8}}
        with mock.patch.object(gpu, "Engine", Engine), mock.patch.object(gpu.Codec, "load", lambda model: codec), \
                mock.patch.object(gpu, "Retriever", lambda url, lock: lambda queries: [
                    corpus(query, {2: '"T"\nParis'}) for query in queries]):
            return gpu.PHASES["evaluate"](plan), seen

    def test_rows(self):
        turns = {0: ["<answer> Paris </answer>"], 1: ["<search> q </search>", "<answer> Rome </answer>"],
                 3: ["<search> q </search>", "<answer> Paris </answer>"]}
        with tempfile.TemporaryDirectory() as scratch:
            work, seen = self.phase(scratch, turns)
            rows = work({"name": "c", "jobs": [[3, dc.GREEDY], [0, dc.GREEDY], [1, dc.GREEDY]]})
        self.assertEqual([(row["pos"], row["index"], row["source"], row["em"], row["answer"], row["searches"])
                          for row in rows],
                         [(3, 3, "popqa", 1, "Paris", 1), (0, 0, "nq", 1, "Paris", 0), (1, 1, "popqa", 0, "Rome", 1)])
        self.assertEqual(set(rows[0]), {"pos", "source", "index", "score", "em", "answer", "searches",
                                        "response_tokens"})
        self.assertEqual((seen["engine"], set(seen["samples"])), (("/m", {"max_num_seqs": 8}), {dc.GREEDY}))

    def test_sampled_jobs_are_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            work, _ = self.phase(scratch, {})
            with self.assertRaisesRegex(dc.CensusError, "decodes greedily"):
                work({"name": "c", "jobs": [[0, dc.GREEDY], [1, 2]]})

    def test_testset_command(self):
        with mock.patch.object(gpu, "write_test_items", lambda test, out: {"items": (test, out)}), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(gpu.main(["testset", "--test", "/t.parquet", "--out", "/o.jsonl"]), 0)
        self.assertEqual(json.loads(printed.getvalue()), {"items": ["/t.parquet", "/o.jsonl"]})


class Batches(unittest.TestCase):
    def test_length_batches(self):
        lengths = [5, 100, 40, 40, 30, 7]
        batches = gpu.length_batches(lengths, 100)
        self.assertEqual(sorted(k for batch in batches for k in batch), list(range(6)))
        self.assertEqual(batches[0], [1])
        self.assertTrue(all(len(b) * max(lengths[k] for k in b) <= 100 for b in batches))
        self.assertEqual(gpu.length_batches([500], 100), [[0]])
        self.assertEqual(gpu.length_batches([], 100), [])


class Worker(unittest.TestCase):
    def test_claims_and_resume(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            plan = {"phase": "sample", "chunks": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
                    "chunks_dir": str(root / "chunks"), "claims_dir": str(root / "claims")}
            (root / "plan.json").write_text(json.dumps(plan))
            write_chunk(root / "chunks" / "a.jsonl", [{"old": 1}])
            (root / "claims" / "b").mkdir(parents=True)  # taken by another worker
            made, pauses = [], []

            def phase(value):
                made.append(value["phase"])
                return lambda chunk: [{"chunk": chunk["name"]}]

            with contextlib.redirect_stdout(io.StringIO()):
                gpu.worker(root / "plan.json", 2, {"sample": phase}, pauses.append)
                self.assertEqual((made, pauses), (["sample"], [10.0]))
                self.assertEqual(read_chunk(root / "chunks" / "a.jsonl"), [{"old": 1}])
                self.assertIsNone(read_chunk(root / "chunks" / "b.jsonl"))
                self.assertEqual(read_chunk(root / "chunks" / "c.jsonl"), [{"chunk": "c"}])
                gpu.worker(root / "plan.json", 0, {"sample": phase}, pauses.append)
            self.assertEqual(made, ["sample"])  # nothing left to do: no engine is built

    def test_recorded_responses(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "r.jsonl"
            path.write_text("".join(json.dumps(dict(row, ids=[5], runs=[[1, 1]])) + "\n" for row in (
                {"uid": "4", "score": 1.0}, {"uid": "2", "score": 0.0}, {"uid": "4", "score": 0.0})))
            self.assertEqual([row[:2] + row[4:] for row in gpu.recorded_responses(path, "uid")],
                             [(4, 0, 1), (2, 0, 0), (4, 1, 0)])
            path.write_text(json.dumps({"pos": 3, "score": 1.0, "ids": [5], "runs": [[1, 1]]}) + "\n")
            self.assertEqual(gpu.recorded_responses(path, "pos"), [(3, dc.GREEDY, [5], [[1, 1]], 1)])


@unittest.skipIf(torch is None, "torch is not installed")
class TorchParts(unittest.TestCase):
    """exp of the logits ln 1, ln 2, ln 5: probabilities 1/8, 2/8, 5/8."""

    ROW = [math.log(1), math.log(2), math.log(5)]

    def test_logprobs_and_ranks(self):
        logits = torch.tensor([self.ROW, self.ROW[::-1]], dtype=torch.float32)
        values = gpu.target_logprobs(torch, logits, [2, 1])
        self.assertAlmostEqual(values[0], math.log(5 / 8), places=5)
        self.assertAlmostEqual(values[1], math.log(2 / 8), places=5)
        self.assertEqual(gpu.token_ranks(torch, logits[0], [0, 1, 2]), ({0: 3, 1: 2, 2: 1}, [2, 1, 0]))

    def test_positions(self):
        """A model whose next-token logits favour (token + 1): the log-probabilities belong to the last tokens and
        padding of shorter rows changes nothing."""
        class Inner:
            def __call__(self, input_ids, attention_mask, use_cache):
                hidden = torch.nn.functional.one_hot((input_ids + 1) % 8, 8).float() * attention_mask.unsqueeze(-1)
                return types.SimpleNamespace(last_hidden_state=hidden)

        scorer = gpu.Scorer.__new__(gpu.Scorer)
        scorer.torch, scorer.cap = torch, 64
        scorer.model = types.SimpleNamespace(model=Inner(), lm_head=lambda hidden: hidden * 10.0)
        with mock.patch.object(torch.Tensor, "to", lambda tensor, *a, **k: tensor):
            values = scorer.logprobs([([1, 2, 3, 4], 2), ([5, 6, 1], 2)])
            ranks = scorer.next_token([([1, 2], [3, 4]), ([6], [7])])
        high = 10 - math.log(math.exp(10) + 7)
        low = -math.log(math.exp(10) + 7)
        for found, expected in zip(values[0] + values[1], (high, high, high, low)):
            self.assertAlmostEqual(found, expected, places=4)
        self.assertEqual((ranks[0][0][3], ranks[1][0][7], ranks[0][1][0]), (1, 1, 3))


if __name__ == "__main__":
    unittest.main()
