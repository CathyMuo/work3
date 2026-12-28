"""四次呈现首试的纯标准库回归测试。"""

from contextlib import redirect_stderr, redirect_stdout
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from work3 import neighbor_pilot as n
from work3 import neighbor_pilot_gpu as gpu


def sample(i=0):
    return {"ctx": f"开头{i} 接续情景{i} 事件{i}", "endings": ["甲", "乙", "丙", "丁"], "label": i % 4,
            "activity_label": "活动", "source_id": f"s{i}", "split": "train"}


class InputTests(unittest.TestCase):
    def test_index_bases_and_roundtrip(self):
        original = sample(2)
        for answer, base in ((2, 0), ("3", 1), ("C", 0), ("丙", 0)):
            item = n.parse_train(dict(original, label=answer, golden_answers=["丙"]), base)
            self.assertEqual(item["choices"][item["gold"]], "丙")
        ctx = original["ctx"]
        data = {"question": ctx + "\nA. 甲\nB. 乙\nC. 丙\nD. 丁", "golden_answers": ["C"]}
        self.assertEqual(n.parse_train(data, 0)["text"], item["text"])
        data = {"question": ctx, "metadata": {"choices": original["endings"]}, "answer": "丙"}
        self.assertEqual(n.parse_train(data, 0)["text"], item["text"])

    def test_reject_bad_inputs(self):
        for update in ({"label": -1}, {"label": True}, {"label": 4}, {"golden_answers": ["丁"]},
                       {"label": None}, {"split": "test"}, {"endings": ["a"] * 4},
                       {"endings": None}, {"ctx": "<|im_end|>"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                n.parse_train(dict(sample(), **update), 0)
        with self.assertRaises(ValueError):
            n.rendered("拼接 A. 甲 B. 乙 C. 丙 D. 丁")
        with self.assertRaises(ValueError):
            n.rendered("题\nA. 甲\nA. 甲\nB. 乙\nC. 丙\nD. 丁")

    def test_mapping_independent_of_input_order(self):
        row = sample(2)
        original = n.parse_train(row, 0)
        for p in n.PERMUTATIONS:
            changed = dict(row, label=p.index(2), endings=[row["endings"][i] for i in p])
            self.assertEqual(original, n.parse_train(changed, 0))
        self.assertEqual(n.winner([0.] * 4), 0)
        with self.assertRaises(ValueError):
            n.winner([0, 0, 0, float("nan")])

    def test_formal_keys_ignore_labels(self):
        arc = {"question": {"stem": "问题", "choices": [{"text": s} for s in "乙甲丙"]}, "answerKey": "C"}
        self.assertEqual(n.audit_key(arc), n.audit_key({"question": "问题", "choices": list("甲乙丙")}))
        self.assertEqual(n.audit_key({"text": "原始排重键"})["text"], "原始排重键")
        with self.assertRaises(ValueError):
            n.audit_key({"id": 17})

    def test_same_context_and_external_source_propagate(self):
        items = [n.parse_train(sample(i), 0) for i in range(11)]
        old = n.audit_key(dict(sample(80), source_id="s0"))
        banned = n.audit_key(dict(sample(81), source_id="s1"))
        no_id = n.audit_key({"ctx": sample(2)["ctx"], "endings": list("天地玄黄")})
        splits, report = n.split_rows(items, "neighbor", (2, 2, 2, 2), [old], [banned, no_id])
        self.assertEqual((report["old"], report["excluded"]), (1, 2))
        for stage in ("plan", "judge"):
            self.assertTrue(all(r["context"] != sample(0)["ctx"] for r in splits[stage]))
        for part in splits.values():
            self.assertFalse(any(r["context"] in (sample(1)["ctx"], sample(2)["ctx"]) for r in part))


class DesignTests(unittest.TestCase):
    def test_physical_shard_and_fit_batch_check(self):
        class Tokenizer:
            pad_token_id = 0

            def encode(self, message, **kwargs):
                return list(map(ord, message))

            def __call__(self, messages, **kwargs):
                return {"input_ids": [self.encode(m) for m in messages]}

            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"] + "\n"

        cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, power_draw=lambda rank: 240000,
                               max_memory_allocated=lambda: 512, get_device_name=lambda rank: "模拟")
        batch_sizes = []

        def score(reader, inputs, pad, letters):
            batch_sizes.append(len(inputs))
            return [[1., 2., 3., 4.] for _ in inputs]

        item = dict(n.parse_train(sample(), 0), key="k")
        reader = (Tokenizer(), None, list(map(ord, n.LETTERS)))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), \
                patch.object(gpu, "load_reader", return_value=reader), patch.object(gpu, "score", score):
            path = Path(tmp) / "rank.jsonl"
            stats = gpu.collect_rank(None, 0, "fit", n.blind([item]), path)
            key, entries = json.loads(path.read_text())
        self.assertEqual(stats["distinct"], len(n.layouts(key)))
        self.assertEqual([tuple(p) for p, _ in entries], n.layouts(key))
        self.assertEqual(batch_sizes, [len(entries), 1, 1, 1, 1])
        self.assertEqual(stats["check"]["flips"], 0)

    def test_exposures_and_remap(self):
        for seed in n.SEEDS:
            orders = n.pools("k", seed)
            self.assertEqual(orders, n.pools("k", seed))
            for name, pool in orders.items():
                self.assertEqual(len(set(pool)), 4)
                if name != "random":
                    self.assertTrue(all(set(column) == set(range(4)) for column in zip(*pool)))
            edges = [(a, b) for row in orders["balanced"] for a, b in zip(row, row[1:])]
            self.assertEqual(set(edges), {(a, b) for a in range(4) for b in range(4) if a != b})
            self.assertEqual(len(edges), 12)
        for p in n.PERMUTATIONS:
            self.assertEqual(n.centered(p, p), [-1.5, -.5, .5, 1.5])
        self.assertLessEqual(len(n.layouts("k")), 24)

    def test_direction_and_controls(self):
        row = dict(n.parse_train(sample(), 0), key="k")
        perms = n.pools("k", 17)["balanced"]
        scores = {p: [float(i) for i in p] for p in n.layouts("k")}
        a, b = perms[0][:2]
        scores[perms[0]][1] += 4
        x = n.features(n.blind([row])[0], 17, scores)
        forward = x[n.METHOD][b][a]
        self.assertEqual(forward[-4:-2], [4., 0.])
        self.assertEqual(x[n.METHOD][a][b][-4:-2], [0., -4.])
        self.assertEqual(x["nonadjacent"][b][a][-4:-2], [0., 0.])
        self.assertEqual(x[n.ABLATION][b][a][-4:], [0.] * 4)
        self.assertEqual(x[n.ABLATION][b][a][:-4], forward[:-4])
        self.assertNotEqual(x["shuffle"], x[n.METHOD])
        self.assertTrue(all(len(v) == 20 for h in n.HEADS for r in x[h] for v in r))
        self.assertEqual(len(n.controls(x, n.learn_priors([x]))), 9)
        self.assertEqual(set(n.blind([row])[0]), {"choices", "context", "key"})

    def test_mechanism_and_tie(self):
        counts = {a: [3, 3] for a in n.ARMS}
        counts[n.METHOD][0] = 999
        self.assertEqual(n.select(counts)[0], n.BASELINES[0])
        counts[n.ABLATION][1] = 4
        baseline, config = n.select(counts)
        self.assertEqual((baseline, config[n.ABLATION], config[n.METHOD]), (n.ABLATION, 1, 0))
        row = {"high_shift": True, "scores": {n.ABLATION: 0, n.METHOD: 1}}
        self.assertFalse(n.mechanism([row])[0])
        self.assertFalse(n.mechanism([row, dict(row, high_shift=False)])[0])
        self.assertTrue(n.mechanism([row, {"high_shift": False, "scores": {n.ABLATION: 1, n.METHOD: 0}}])[0])


class FakeReaders:
    def __init__(self, model, path):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def collect(self, stage, items):
        if any(set(i) != {"context", "choices", "key"} for i in items):
            raise AssertionError("推理收到多余字段")
        if stage in ("plan", "judge") and not (self.path / "selection.json").exists():
            raise AssertionError("开区前缺锁定记录")
        results = {i["key"]: {p: list(p) for p in n.layouts(i["key"])} for i in items}
        ranks = []
        for rank in range(4):
            part = items[rank::4]
            ranks.append({"rank": rank, "n": len(part), "distinct": sum(len(results[i["key"]]) for i in part),
                          "tokens": 100, "check": {"letter_ids": [1, 2, 3, 4], "pairs": 4, "flips": 0,
                                                  "boundary": True, "max_error": 0}})
            (self.path / f"{stage}-{rank}.jsonl").write_text("[]\n")
        return results, ranks


def fake_fit(xs, labels, seed, path):
    if len(labels) != 4 or len(xs) != 4:
        raise AssertionError("拟合越区")
    path.write_text(str(seed))
    return {h: [0, 1] for h in n.HEADS}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for scope in (patch("work3.pilot_common._snapshot", return_value=None),
                      patch.object(gpu, "Readers", FakeReaders), patch.object(gpu, "fit_heads", fake_fit),
                      patch.object(gpu, "predict_heads", lambda models, xs: [dict(models) for _ in xs]),
                      patch.object(n, "SIZES", (4, 4, 4, 4)), redirect_stdout(io.StringIO()),
                      redirect_stderr(io.StringIO())):
            scope.__enter__()
            self.addCleanup(scope.__exit__, None, None, None)

    def fixture(self):
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 3584,
                                                       "num_hidden_layers": 28}))
        (model / "mock.safetensors").write_bytes(b"x")
        train = self.root / "train.jsonl"
        train.write_text("".join(json.dumps(sample(i)) + "\n" for i in range(16)))
        inventory = self.root / "inventory.json"
        inventory.write_text(json.dumps({"meta": {"run": "claim-cert-b1-inventory"},
                             "root": [{"name": "hellaswag", "data_files": ["train.jsonl"],
                                       "truncated": False, "bytes": train.stat().st_size}]}))
        paths = [self.root / f"formal{i}.jsonl" for i in range(3)]
        for i, path in enumerate(paths):
            path.write_text("".join(json.dumps({"text": f"正式{i}-{j}"}) + "\n" for j in range(3)))
        return list(map(str, ["--run", "--out", self.root / "new", "--train", train, "--model", model,
                              "--inventory-only", inventory, "--excluded", *paths]))

    def test_full_run_and_protection(self):
        argv = self.fixture()
        self.assertEqual(n.main(argv), 0)
        dest = self.root / "new"
        for stage in ("plan", "judge"):
            metrics = json.loads((dest / f"{stage}_metrics.json").read_text())
            self.assertEqual(metrics["total"][n.METHOD][1], 12)
            self.assertEqual(metrics["baseline"], n.BASELINES[0])
            self.assertEqual(metrics["u"]["numerator"], 0)
            self.assertTrue((dest / f"return_{stage}/index.json").is_file())
            with gzip.open(dest / f"{stage}_rows.jsonl.gz") as stream:
                rows = list(map(json.loads, stream))
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(len(r["choice_id"]) == len(n.ARMS) for r in rows))
        before = (dest / "selection.json").read_bytes()
        self.assertEqual(n.main(argv), 1)
        self.assertEqual((dest / "selection.json").read_bytes(), before)

    def test_planning_stop_keeps_judge_closed(self):
        argv = self.fixture()
        with patch.object(n, "evaluate", return_value={"decision": "PREMISE_FAILED"}):
            self.assertEqual(n.main(argv), 0)
        self.assertTrue((self.root / "new/return_plan/index.json").is_file())
        self.assertFalse((self.root / "new/judge-0.jsonl").exists())

    def test_missing_asset_stop_package(self):
        argv = self.fixture()
        Path(argv[-1]).unlink()
        self.assertEqual(n.main(argv), 1)
        self.assertTrue((self.root / "new/failure.log").is_file())
        self.assertTrue((self.root / "new/return_stop/index.json").is_file())

    def test_cli(self):
        shell = Path(n.__file__).resolve().parents[1] / "scripts/run_neighbor_pilot.sh"
        for args, expected in (([], 0), (["--selftest"], 0), (["--help"], 0), (["--run"], 2)):
            result = subprocess.run(["bash", str(shell), *args], cwd=self.root, text=True, capture_output=True)
            self.assertEqual(result.returncode, expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
