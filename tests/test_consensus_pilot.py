"""首试真实命令、旧题重建、条件校正和四卡分片的标准库回归。"""

import base64
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

from work3 import consensus_pilot as pilot
from work3 import consensus_pilot_data as data
from work3 import consensus_pilot_gpu as gpu
from work3 import consensus_pilot_rank as rank
from work3.pilot_common import SEEDS, digest, split_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_consensus_pilot.sh"


def answer(value, text="2+3=5", finish="stop"):
    return dict(text=text + r"\boxed{" + value + "}", length=13, logprob=-.35, finish=finish)


def samples(high=False):
    body = "1+2=3+4=7*8=56" if high else "2+3=5"
    return [answer("91", body) for _ in range(5)] + [answer("93") for _ in range(3)]


def fixture(gold="93", nplan=4):
    def row(stage, i):
        return dict(text=f"私有题面 {stage} {i}", key=digest(stage + str(i)), subject="a", level="1",
                    source="hendrycks_math", gold=gold if stage in ("plan", "judge") else "91")
    return {stage: [row(stage, i) for i in range(n)] for stage, n in
            (("fit", 20), ("tune", 4), ("plan", nplan), ("judge", 4))}


def fake_collect(run, stage, model, rows, check):
    records = {(r["key"], seed): samples("fit" not in r["text"] or r["text"].endswith("0"))
               for r in rows for seed in SEEDS}
    return records, {"ranks": [{"check": {"single_batch_equal": True}} for _ in range(4)]}


def unpack(path):
    index = json.loads((path / "index.json").read_text())
    parts = []
    for desc in index["parts"]:
        blob = (path / desc["file"]).read_bytes()
        if not (len(blob) == desc["bytes"] <= 80 * 1024 and hashlib.sha256(blob).hexdigest() == desc["sha256"]):
            raise ValueError("分片不符")
        parts.append(blob)
    payload = b"".join(parts)
    if len(payload) != index["bytes"] or hashlib.sha256(payload).hexdigest() != index["sha256"]:
        raise ValueError("总散列不符")
    return json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))


class DataTests(unittest.TestCase):
    def test_mask_reference_and_invalid(self):
        rows = [dict(problem=str(i), type="Counting", level="Level 3", solution=s) for i, s in
                enumerate([r"\boxed{2} \boxed{\frac{2}{4}}", r"\boxed{2\text{ m}}", r"\boxed{2", r"\boxed{1 2}"])]
        items, raw, counts = data.training(rows)
        self.assertEqual(len(raw), 4)
        self.assertEqual([r["gold"] for r in items], ["1/2"])
        self.assertEqual(counts["no_last_box"], 1)
        self.assertEqual(counts["non_rational"], 2)
        with self.assertRaises(ValueError):
            data.training([dict(rows[0], level=6)])
        with self.assertRaises(ValueError):
            data.training([dict(rows[0], solution=" ")])

    def test_old_p0a(self):
        problems = [dict(level=i // 200 + 1, id=digest(str(i))[:16], problem=str(i)) for i in range(1000)]
        plan = dict(settings=dict(samples=8), problems=problems)
        raw = {p["id"]: (p["problem"], str(p["level"])) for p in problems}
        self.assertEqual(len(data.old_p0a(plan, raw)), 1000)
        problems[-1]["problem"] = "新题"
        with self.assertRaises(ValueError):
            data.old_p0a(plan, raw)

    def test_history_rebuild_and_panel_lock(self):
        rows = [{"messages": [{"role": "user", "content": str(i)}], "ground_truth": "3"}
                for i in range(3500)]
        tokenizer = Record(apply_chat_template=lambda *args, **kwargs: [1])
        pool = data.mv_t1.build_pool(rows)
        reserve = pool[2176:]
        cases = sorted(reserve, key=lambda c: digest(data.BUDGET_VERSION + ":" + c["id"]))[:256]
        panel = {"protocol": data.BUDGET_VERSION, "math_revision": data.c1.REVISIONS["a"],
                 "math_sha256": data.c1.PARQUET_SHA["a"], "excluded_bundle_sha256": data.BUNDLE_SHA,
                 "tokenizer_sha256": {}, "cases": cases}
        expected = digest(json.dumps(panel, ensure_ascii=False, indent=2) + "\n")
        with patch.object(data.mv_t1, "check_parquet"), patch.object(data.mv_t1, "read_math_rows", return_value=rows), \
                patch.object(data.c1, "load_prompt_tokenizer", return_value=tokenizer), \
                patch.object(data.c1, "tokenizer_fingerprint", return_value={}):
            with self.assertRaises(ValueError):
                data.old_rlvr("old", "tokenizer")
            with patch.object(data, "BUDGET_SHA", expected):
                old, info = data.old_rlvr("old", "tokenizer")
        self.assertEqual(len(old), 2176 + 256 + 1000)
        self.assertEqual(info["mv_t1"], 1000)
        self.assertEqual(old[2176], cases[0]["prompt"].split("\n")[0])
        self.assertEqual(old[-1], pool[3175]["prompt"].split("\n")[0])

    def test_partitions_and_blind_columns(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            test = root / "test-00000.jsonl"
            test.write_text('{"problem":"a","solution":"b"}\n')
            (root / "train.json").write_text("[]")
            (root / "train-test-ignore.txt").touch()
            self.assertEqual(data.partitions(root)["test"], [test])
            self.assertEqual(list(data.records(test, ["problem"])), [{"problem": "a"}])

    def test_exposure_boundaries(self):
        items = [dict(text=str(i), source="math", stratum=str(i % 2)) for i in range(31)]
        history = [str(i) for i in range(20)]
        splits, report = split_rows(items, "consensus", (5, 5, 5, 5), history, ["20"])
        self.assertEqual(report["fresh"], 10)
        self.assertEqual({r["text"] for r in splits["plan"] + splits["judge"]}, {str(i) for i in range(21, 31)})
        with self.assertRaises(ValueError):
            split_rows(items, "consensus", (5, 5, 5, 5), history, ["20", "21"])


class RankTests(unittest.TestCase):
    def test_group_and_mask(self):
        self.assertEqual(rank.parsed(r"\boxed{1,000}"), "1000")
        self.assertEqual(rank.parsed(r"\boxed{3} \boxed{2"), "3")
        self.assertIsNone(rank.parsed(r"\boxed{3} \boxed{2m}"))
        self.assertIsNone(rank.parsed(r"\boxed{\frac{1}{0}}"))
        group = rank.group_routes("原题", [answer(".5", "原题 0.5"), answer(r"\frac{1}{2}", "1/2")] +
                                  [answer("1 km")] * 6)
        self.assertEqual(list(group), ["1/2"])
        self.assertFalse(group["1/2"][0].numbers)
        self.assertFalse(group["1/2"][1].numbers)
        self.assertEqual(rank.overlap(set(), set(), {}), 0.)

    def test_conditional_and_order(self):
        groups = rank.group_routes("题面", samples(True))
        reverse = rank.group_routes("题面", list(reversed(samples(True))))
        self.assertEqual(groups, reverse)
        c = next(c for c in rank.candidates(groups, {}) if c.answer == "91")
        self.assertEqual(c.shared, 1.)
        self.assertEqual(c.clusters, 1)
        heads = {"xz": [2.] + [0.] * 11, "z": [.75] + [0.] * 6, "shuffle": [0.] * 12}
        features = rank.features(c, heads)
        self.assertEqual(features[rank.METHOD][-3:], (1.25, 1.25, 0.))
        self.assertEqual(features["direct"][-3:], (2., 2., 0.))
        self.assertEqual(features["z"], c.z)
        singleton = rank.candidates({"91": groups["91"][:1]}, {})[0]
        self.assertEqual(rank.features(singleton, heads)[rank.METHOD][-3:], (0., 0., 1.))

    def test_folds_and_no_label_in_prediction(self):
        splits = fixture()
        records, _ = fake_collect(None, "", None, splits["fit"], None)
        pools = pilot.pools(splits["fit"], records, 17)
        gold = {k: "91" for k in pools}
        with patch.object(rank, "fit_pairs", wraps=rank.fit_pairs) as pairs:
            model = rank.fit(pools, gold, .001, 17)
        self.assertEqual([len(call.args[0]) for call in pairs.call_args_list], [16] * 5 + [20])
        withheld = [set(pools) - set(call.args[0]) for call in pairs.call_args_list[:5]]
        self.assertEqual(set.union(*withheld), set(pools))
        rates = {arm: .001 for arm in rank.LEARNED}
        lock = {"selected": rates, "baseline": "majority"}
        row = splits["plan"][0]
        a = pilot.score(row, samples(True), 17, {.001: model}, lock)
        b = pilot.score(dict(row, gold="91"), samples(True), 17, {.001: model}, lock)
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertEqual((a["u"], b["u"]), (1, 0))
        abstain = pilot.score(row, [answer("x", finish="length")] * 8, 17, {.001: model}, lock)
        self.assertEqual((abstain["valid_count"], abstain["parse_fail"], abstain["truncated"]), (0, 8, 8))
        self.assertFalse(any(abstain["scores"].values()))

    def test_no_pair_labels(self):
        with self.assertRaises(ValueError):
            rank.train_linear([[([1.], 1, 1.)]], .001, 17, pair=True)


class BackendTests(unittest.TestCase):
    @staticmethod
    def output(index, prompt):
        choice = Record(token_ids=[1, 3], finish_reason="stop", stop_reason=3, text=r"\boxed{3}",
                        logprobs=[{1: Record(logprob=-.1)}, {3: Record(logprob=-.3)}])
        return Record(prompt_token_ids=prompt, request_id=str(index), outputs=[choice], finished=True)

    def test_vllm_request_path_and_duplicate_shard(self):
        seen = []

        def generate(prompts, sampling_params, use_tqdm):
            seen.extend(sampling_params)
            return [self.output(i, p["prompt_token_ids"]) for i, p in enumerate(prompts)]

        output = io.StringIO()
        rows = [{"key": "alpha"}, {"key": "beta"}]
        self.assertEqual(gpu.generate(Record(generate=generate), Record, rows,
                                      {"alpha": [6], "beta": [9]}, [3], output), 96)
        self.assertEqual(len({s.seed for s in seen}), 48)
        self.assertTrue(all(s.max_tokens == 768 and s.temperature == .8 and s.top_p == .95 for s in seen))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.gz"
            path.write_bytes(gzip.compress(output.getvalue().encode()))
            results = {(r["key"], seed): [None] * 8 for r in rows for seed in SEEDS}
            self.assertEqual(gpu.read_shard(path, ["alpha", "beta"], results), (48, 96, 48))
            self.assertAlmostEqual(results["alpha", 17][0]["logprob"], -.2)
            payload = output.getvalue().splitlines(keepends=True)
            path.write_bytes(gzip.compress(("".join(payload[:-1]) + payload[0]).encode()))
            with self.assertRaises(ValueError):
                gpu.read_shard(path, ["alpha", "beta"], results)

    def test_faults(self):
        example = self.output(0, [1])
        with self.assertRaises(ValueError):
            gpu.checked_output(example, [2])
        example.outputs[0].logprobs[0][1].logprob = float("nan")
        with self.assertRaises(ValueError):
            gpu.checked_output(example, [1])

    def test_rank_worker_with_fake_backend(self):
        tok = Record(eos_token_id=151645, apply_chat_template=lambda *a, **k: [8, 12])

        class Tokenizer:
            eos_token_id = tok.eos_token_id

            def apply_chat_template(self, *args, **kwargs):
                return tok.apply_chat_template(*args, **kwargs)

            def __len__(self):
                return 151646

        def generate(prompts, **kwargs):
            return [self.output(i, item["prompt_token_ids"]) for i, item in enumerate(prompts)]

        cuda = Record(device_count=lambda: 1, is_bf16_supported=lambda: True, get_device_name=lambda: "H800",
                      max_memory_allocated=lambda: 10)
        auto = Record(from_pretrained=lambda *a, **k: Tokenizer())
        llm = Record(LLM=lambda **k: Record(generate=generate), SamplingParams=Record)
        modules = {"torch": Record(cuda=cuda), "transformers": Record(AutoTokenizer=auto), "vllm": llm}
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", modules), redirect_stdout(io.StringIO()):
            plan = Path(tmp) / "plan.json"
            (Path(tmp) / "generation_config.json").write_text('{"eos_token_id":151645}')
            plan.write_text(json.dumps(dict(model=tmp, check=["a", "b"], rows=[dict(key="q", text="c")])))
            gpu.worker(plan)
            results = {("q", seed): [None] * 8 for seed in SEEDS}
            self.assertEqual(gpu.read_shard(plan.with_suffix(".jsonl.gz"), ["q"], results), (24, 48, 48))
            report = json.loads(plan.with_suffix(".report.json").read_text())
            self.assertEqual(report["check"]["generated"], 6)


class EntryTests(unittest.TestCase):
    def test_cli_to_two_real_packages(self):
        with TemporaryDirectory() as tmp, patch.object(data, "load", return_value=(fixture(), {"model": gpu.fingerprint(SCRIPT)})), \
                patch.object(gpu, "collect", side_effect=fake_collect) as collect, redirect_stdout(io.StringIO()):
            dest = Path(tmp) / "run"
            self.assertEqual(pilot.main(["--run", "--out", str(dest), "--model", str(SCRIPT)]), 0)
            self.assertEqual([c.args[1] for c in collect.call_args_list], ["plan", "judge"])
            plan, judge = unpack(dest / "return_plan"), unpack(dest / "return_judge")
            self.assertEqual(plan["metrics"]["decision"], "OPEN_JUDGE")
            self.assertEqual(plan["lock"], judge["lock"])
            self.assertEqual(judge["metrics"]["total"]["majority"], [0, 12])
            self.assertEqual(judge["metrics"]["u"]["numerator"], 12)
            self.assertNotIn("私有题面", str(judge))
            self.assertNotIn("selectors", judge)
            with self.assertRaises(FileExistsError):
                pilot.main(["--run", "--out", str(dest)])

    def test_premise_fails_before_judge(self):
        with TemporaryDirectory() as tmp, patch.object(data, "load", return_value=(fixture("91", 100), {})), \
                patch.object(gpu, "collect", side_effect=fake_collect) as collect, redirect_stdout(io.StringIO()):
            dest = Path(tmp) / "run"
            self.assertEqual(pilot.main(["--run", "--out", str(dest)]), 0)
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(unpack(dest / "return_plan")["metrics"]["decision"], "PREMISE_FAILED")
            self.assertFalse((dest / "return_judge").exists())

    def test_script_from_arbitrary_directory_and_stop(self):
        with TemporaryDirectory() as tmp:
            def command(*args):
                return subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp, text=True, capture_output=True)
            self.assertEqual(command().returncode, 0)
            self.assertEqual(command("--help").returncode, 0)
            self.assertEqual(command("--run").returncode, 2)
            self.assertEqual(command("--out", "unused").returncode, 2)
            self.assertNotEqual(command("--run", "--out", "bad").returncode, 0)
            result = unpack(Path(tmp) / "bad/return_stop")
            self.assertEqual(result["metrics"]["decision"], "STOP")
            self.assertIn("math", result["assets"]["missing"])


if __name__ == "__main__":
    unittest.main()
