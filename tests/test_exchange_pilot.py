"""不加载 torch、NumPy、模型或厂内文件。用真实 CLI 和替代的四卡边界跑通小型全链路。"""
import base64
from contextlib import redirect_stdout, redirect_stderr
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from work3 import exchange_pilot as e, exchange_pilot_data as data, exchange_pilot_gpu as gpu
from work3 import pilot_common as common


def unpack(directory):
    manifest = json.loads((directory / "index.json").read_text())
    content = b""
    for part in manifest["parts"]:
        b = (directory / part["file"]).read_bytes()
        if len(b) != part["bytes"] or len(b) > 81920 or hashlib.sha256(b).hexdigest() != part["sha256"]:
            raise AssertionError("分片散列不符")
        content += b
    if len(content) != manifest["bytes"] or hashlib.sha256(content).hexdigest() != manifest["sha256"]:
        raise AssertionError("整包散列不符")
    return json.loads(gzip.decompress(base64.b64decode(content, validate=True)))


class Common(unittest.TestCase):
    def test_clusters_transitive_overlap(self):
        rows = [{"text": f"题号{i}", "source": "train", "group": [f"ID{i}", f"ctx{i}"]} for i in range(12)]
        rows.append({"text": "A b c d e f g h i j k l m n", "source": "train"})
        exclude = [{"text": "题号0", "group": ["ID1", "ctx2"]}, "a b c d e f g h i j k l m n o"]
        history = [{"text": "相同来源", "group": "ID3"}]
        splits, report = common.split_rows(rows, "exchange", (3, 2, 2, 2), history, exclude)
        found = [r["text"] for split in splits.values() for r in split]
        self.assertEqual(set(found), {f"题号{i}" for i in range(3, 12)})
        self.assertEqual(report["counts"], {"fit": 3, "tune": 2, "plan": 2, "judge": 2})
        self.assertNotIn("题号3", [r["text"] for s in ("plan", "judge") for r in splits[s]])
        self.assertEqual(splits, common.split_rows(rows[::-1], "exchange", (3, 2, 2, 2), history, exclude)[0])
        with self.assertRaises(ValueError):
            common.split_rows(rows, "exchange", (3, 2, 2, 3), history, exclude)

    def test_bootstrap_and_power(self):
        self.assertAlmostEqual(common.paired_ci([1., -1.])["mean"], 0.)
        self.assertGreater(common._wilson(0, 128), .02)
        self.assertLess(common._wilson(0, 512), .02)
        with self.assertRaises(ValueError):
            common.paired_ci([math.nan])
        small = common._power([0, 1, 0], [0., 0., 0.], .01, 100)
        self.assertLess(small["power"], .8)
        self.assertEqual(small["seed_sd_upper"], .003)

    def test_fail_closed_and_gates(self):
        rows = [{"key": str(i), "seed": s, "scores": {"M": 1, "B": 0, "A": 0}, "u": 1,
                 "groups": {"x": str(i % 2)}} for i in range(4) for s in common.SEEDS]

        def evaluate(stage="judge", ok=True):
            return common.evaluate(rows, "M", "B", "A", .01, 1000, ok, stage)

        self.assertEqual(evaluate("plan")["decision"], "OPEN_JUDGE")
        self.assertEqual(evaluate()["decision"], "PRIORITY")
        self.assertEqual(evaluate(ok=False)["decision"], "INCONCLUSIVE")
        for r in rows:
            r["scores"].update(M=0, B=1)
            r["u"] = 0
        self.assertEqual(evaluate()["decision"], "HARM")
        rows.pop()
        with self.assertRaises(ValueError):
            evaluate()
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            evaluate()

    def test_pack_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "run"
            with self.assertRaisesRegex(ValueError, "私有内容"):
                with common.PilotRun(out, "exchange") as run:
                    run.pack("plan", {"decision": "OPEN_JUDGE"}, [common.digest(str(i)) for i in range(3500)])
                    raise ValueError("私有内容")
            self.assertGreater(len(list((out / "return_plan").glob("part-*"))), 1)
            self.assertEqual(len(unpack(out / "return_plan")["rows"]), 3500)
            failure = unpack(out / "return_stop")
            self.assertEqual(failure["metrics"]["decision"], "STOP")
            self.assertNotIn("私有内容", str(failure))
            self.assertIn("私有内容", (out / "failure.log").read_text())


class Exchange(unittest.TestCase):
    def test_reader_worker(self):
        calls = []

        class Reader:
            def __init__(self, **options):
                calls.append(options)

            def generate(self, prompts, params, use_tqdm):
                calls.append((len(prompts), params.max_tokens))
                output = SimpleNamespace(text="short\nignored", token_ids=(1, 2), finish_reason="stop")
                return [SimpleNamespace(finished=True, prompt=p, prompt_token_ids=[3], outputs=[output])
                        for p in prompts]

        fake = SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda: 128))
        module = SimpleNamespace(LLM=Reader, SamplingParams=SimpleNamespace)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"vllm": module}), \
                patch.object(gpu, "device", return_value=fake):
            folder = Path(tmp)
            row = {"parts": [[None, "fragment"]] * 20, "question": "example"}
            (folder / "fit-1.jsonl").write_text((json.dumps(row) + "\n") * 2)
            predictions, stats = gpu.read_answers(1, "model", folder, [("key", "prompt")])
            self.assertEqual(predictions["key"], ("short", "stop"))
            self.assertEqual(calls[0]["max_num_batched_tokens"], 131072)
            self.assertEqual(calls[1:], [(2, 8), (1, 8), (1, 32)])
            self.assertEqual(stats["audit_tokens"], 9)
            self.assertEqual(stats["output_tokens"], 2)

    def test_visible_gold_and_truncation(self):
        row = {"parts": [(None, "Parisian"), ("Paris", "city"), (None, "earth")],
               "full": ["Parisian", "Paris\ncity", "earth Paris"]}
        labels = e.annotate(row, ["The Paris"])
        self.assertEqual(labels["hit_mask"], [0, 1, 0])
        self.assertEqual(labels["full_mask"], [0, 1, 1])
        self.assertTrue(labels["short"])
        self.assertFalse(any(labels["long_mask"]))

    def test_actions_and_order(self):
        order = list(reversed(range(20)))
        for index in range(75):
            deltas = [float(i == index) for i in range(75)]
            picked = gpu.choose_action(order[:5], order, deltas, None)
            self.assertEqual(picked["docs"][-1], order[5 + index % 15])
            self.assertNotIn(order[index // 15], picked["docs"])
        self.assertEqual(gpu.choose_action(order[:5], order, [0.] * 75, None)["docs"], order[:5])
        with self.assertRaises(ValueError):
            gpu.choose_action(order[:5], order, [math.inf] * 75, None)
        with self.assertRaises(ValueError):
            e.hit([1] * 20, {"docs": [1] * 5})

    def test_training_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "train.jsonl"
            line = json.dumps({"question": " A  Ｂ? ", "id": "train_0", "golden_answers": ["one"]})
            p.write_text(line)
            r = data.read_train(p)[0]
            self.assertEqual(r["text"], "a b")
            self.assertEqual(r["source"], "triviaqa")
            p.write_text(line + "\n" + line)
            with self.assertRaises(ValueError):
                data.read_train(p)

    def test_cli_offline(self):
        script = common.ROOT / "scripts/run_exchange_pilot.sh"
        with tempfile.TemporaryDirectory() as tmp:
            for args, status in (([], 0), (["--help"], 0), (["--selftest"], 0), (["--invalid"], 2),
                                 (["--run", "--out", "missing"], 1), (["--run", "--out", "missing"], 1)):
                result = subprocess.run(["bash", str(script), *args], cwd=tmp, capture_output=True)
                self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(unpack(Path(tmp) / "missing/return_stop")["metrics"]["decision"], "STOP")

    def fake_launch(self, worker, jobs):
        self.assertEqual(len(jobs), 4)
        result = []
        for rank, args in enumerate(jobs):
            if worker is gpu.retrieve:
                _, out, stage, items = args
                self.stages.add(stage)
                with (out / f"{stage}-{rank}.jsonl").open("x") as stream:
                    for key, question in items:
                        self.assertNotIn("answer", question)
                        docs = ["other"] * 20
                        docs[5] = "answer"
                        r = dict(question=question, key=key, ids=list(range(20)), names=list(range(20)),
                                 parts=[[None, d] for d in docs], full=docs)
                        stream.write(json.dumps(r) + "\n")
                result.append(dict(parity=0., batch_max_error=0.))
            elif worker is gpu.fit:
                out, keys, masks = args
                self.assertTrue(all(mask[5] for mask in masks))
                self.assertEqual(len(keys), 8)
                path = out / f"fake{rank}.pt"
                path.write_bytes(b"weights")
                result.append({"models": {path.stem: common.fingerprint(path)}})
            elif worker is gpu.predict:
                _, stage, keys, grid = args
                self.assertEqual(stage == "tune", grid is None)
                choice = {"docs": list(range(5))}
                raw = {"keep": choice, "e5": choice}
                for arm in e.LEARNED:
                    for g in ((0, 1) if grid is None else (grid[arm],)):
                        docs = [1, 2, 3, 4, 5] if arm == "exchange" and g == 1 else list(range(5))
                        raw[f"{arm}-{g}"] = {"docs": docs}
                result.append(({k: [raw] * 3 for k in keys}, {}))
            else:
                self.assertIs(worker, gpu.read_answers)
                _, _, requests = args
                result.append(({k: ("answer" if "\nanswer" in p else "other", "stop") for k, p in requests}, {}))
        return result

    def exercise(self, stop):
        self.stages = set()
        items = [{"text": str(i), "source": "triviaqa", "question": f"question {i}", "gold": ["answer"]}
                 for i in range(20)]
        splits, _ = common.split_rows(items, "exchange", (8, 4, 4, 4), [], [])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            run = Path(tmp) / "run"
            gate = patch.object(e, "evaluate", return_value={"decision": "PREMISE_FAILED"}) if stop else \
                patch.object(e, "evaluate", wraps=e.evaluate)
            with patch.object(e, "assets", return_value=(splits, 1000)), patch.object(e, "verify_assets"), \
                    patch.object(gpu, "launch", side_effect=self.fake_launch), gate:
                self.assertEqual(e.main(["--run", "--out", str(run)]), 0)
            plan = unpack(run / "return_plan")
            self.assertEqual(plan["selection"]["grid"]["exchange"], 1)
            self.assertEqual(plan["selection"]["baseline"], "list_mmr")
            if stop:
                self.assertNotIn("judge", self.stages)
                self.assertFalse((run / "return_judge").exists())
            else:
                judge = unpack(run / "return_judge")
                self.assertEqual(judge["metrics"]["decision"], "PRIORITY")
                self.assertEqual(judge["cost"]["reader"]["logical"], 36)
                self.assertEqual(judge["cost"]["reader"]["physical"], 8)
                self.assertEqual(judge["metrics"]["direction"]["EM"]["vs_B"]["mean"], 1)
                self.assertEqual(judge["metrics"]["total"]["exchange"], [12, 12])
                self.assertEqual(judge["metrics"]["direction"]["rescue"], 12)
                self.assertNotIn("question 1", str(judge))

    def test_end_to_end(self):
        self.exercise(False)

    def test_no_judge_after_stop(self):
        self.exercise(True)


if __name__ == "__main__":
    unittest.main()
