"""仅标准库的四进程替身、独立计费、裁决及回传测试。"""
import base64
from contextlib import redirect_stderr, redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_kv_pilot_data import Tokenizer, article
from work3 import kv_pilot as pilot
from work3 import kv_pilot_judge as judge
from work3 import pilot_common as common
from work3.kv_pilot_gpu import Layout

SCRIPT = common.ROOT / "scripts/run_kv_pilot.sh"


class FakeEngine:
    """替身只收到提示词元，计数用实际分片大小复算。"""
    def run(self, batch, arm, offset, validate):
        if any(set(row) != {7, 42} or row[-1] != 42 for row in batch):
            raise AssertionError("提示串入无关内容")
        layout = Layout.make(batch, arm == "dense")
        b, w, n = len(batch), layout.cache_width, layout.width
        scale = 57344
        kv = b * w * scale
        meta = b * (8 + w + 128) + 1024
        check = None
        if validate:
            check = dict(kind="original" if arm == "dense" else "masked", steps=4, passed=True,
                         max_abs=.125, rmse=.01, top1_gap=0, seconds=1., peak_bytes=kv * 2,
                         absolute_starts=list(layout.lengths), physical_start=w)
        stats = dict(batch_size=b, valid_samples=b, generated_tokens=b, nonempty_samples=b,
                     prompt_tokens=sum(map(len, batch)), padded_prefix_tokens=b*n, prefix_width=n,
                     cache_width=w, kv_bytes=kv, dense_kv_bytes=b*n*scale, metadata_bytes=meta,
                     padding_bytes=sum(layout.padding)*scale, persistent_bytes=kv+meta, index_bytes=0,
                     last_input_bytes=8*b,
                     final_kv_bytes=b*(w+1)*scale, swaps=b*112 if arm in judge.SWAP else 0,
                     invalid=0, temporary_index_bytes=64, baseline_bytes=10000, peak_bytes=kv+20000,
                     selection_peak_bytes=kv, decode_peak_bytes=kv+16000, validation=check,
                     pool_checks=list(range(28)), tokens_per_s=b, decode_steps=1, decode_slots=b)
        stats.update({k: 1. for k in judge.TIMES})
        return ["替身输出"] * b, [1] * b, stats


def fake_worker(model, rank, channel, out):
    channel.send(("ready", {"rank": rank}))
    pilot._serve(FakeEngine(), channel)
    channel.close()


def read_package(folder):
    index = pilot.load_json(folder / "index.json")
    chunks = []
    for entry in index["parts"]:
        raw = (folder / entry["file"]).read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise AssertionError("分包损坏")
        chunks.append(raw)
    content = b"".join(chunks)
    if hashlib.sha256(content).hexdigest() != index["sha256"]:
        raise AssertionError("总包损坏")
    return json.loads(gzip.decompress(base64.b64decode(content, validate=True)))


def costs_for(arm, offset):
    batch = [[7]*2049 + [42], [7]*2048 + [42]]
    return FakeEngine().run(batch, arm, offset, False)[-1]


class JudgeTests(unittest.TestCase):
    def test_layout_per_rank_and_padding(self):
        records = [dict(cluster=str(i), bucket="short" if i < 128 else "long",
                        ids=range(2049 + i*30 if i < 128 else 6145 + (i-128)*80)) for i in range(256)]
        seen = []
        for shard in judge.schedule(records):
            self.assertEqual(sum(map(len, shard)), 64)
            for batch in shard:
                Layout.make([r["ids"] for r in batch], False)
                seen.extend(r["cluster"] for r in batch)
        self.assertEqual(len(set(seen)), 256)

    def test_independent_byte_and_swap_audit(self):
        batch = [{"ids": range(2050)}, {"ids": range(2049)}]
        stats = costs_for("joint", 0)
        judge.audit_call(batch, "joint", 0, [1, 1], stats, False)
        for key in ("kv_bytes", "metadata_bytes", "swaps", "padding_bytes", "invalid", "decode_slots"):
            with self.assertRaisesRegex(ValueError, key):
                judge.audit_call(batch, "joint", 0, [1, 1], dict(stats, **{key: stats[key]+1}), False)
        with self.assertRaisesRegex(ValueError, "四步校验"):
            judge.audit_call(batch, "joint", 0, [1, 1], stats, True)

    def test_pool_check_and_drop(self):
        costs = [dict(costs_for(arm, offset), arm=arm, offset=offset, rank=r, batch=0)
                 for r in range(4) for arm, offset in judge.CALLS]
        self.assertEqual(judge.audit_costs(costs, "smoke", 8)["dense"]["samples"], 8)
        costs[-1]["pool_checks"][0] += 1
        with self.assertRaisesRegex(ValueError, "候选池"):
            judge.audit_costs(costs, "smoke", 8)
        with self.assertRaisesRegex(ValueError, "不全"):
            judge.audit_costs(costs[:-1], "smoke", 8)

    def test_pairing_threshold_and_strongest(self):
        rows = []
        for i in range(256):
            scores = {"dense": (1, 1)}
            for o in judge.OFFSETS:
                for a in judge.COMPRESSED:
                    value = int(a == "joint" and 3*i + o//16 < 31)
                    scores[f"{a}.{o}"] = (value, value)
            rows.append(dict(cluster=i, bucket="short" if i < 128 else "long", scores=scores))
        cost = {"joint": dict(peak_bytes=5, persistent_bytes=3),
                "dense": dict(peak_bytes=6, persistent_bytes=4)}
        def fake_ci(columns):
            self.assertEqual(len(columns["opportunity"]), 256)
            return {k: {"mean": sum(v)/len(v)} for k, v in columns.items()}
        with patch.object(common, "_bootstrap", side_effect=fake_ci):
            passed = judge.decide(rows, "pilot", cost, "snap")
            self.assertEqual(passed["decision"], "PRIORITY")
            self.assertEqual((passed["rescue_hits"], passed["paired_windows"]), (31, 768))
            rows[10]["scores"]["joint.0"] = (0, 0)
            self.assertFalse(judge.decide(rows, "pilot", cost, "snap")["gates"]["opportunity"])
            for r in rows:
                r["scores"]["entropy.0"] = (1, 1)
            failed = judge.decide(rows, "pilot", cost, "snap")
            self.assertFalse(failed["gates"]["beats_all"])
            self.assertEqual(failed["decision"], "RESEARCH_STOP")
            with self.assertRaises(ValueError):
                judge.decide(rows[:-1], "pilot", cost, "snap")


class EntryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cwd_missing_and_exclusive(self):
        (self.root / "work3.py").write_text("raise SystemExit(99)", encoding="utf-8")
        out = self.root / "bad"
        cfg = self.root / "config.json"
        pilot.save_local(cfg, {"candidates": {"qasper_train": [str(cfg)]}})
        def invoke(*args):
            return subprocess.run(["bash", str(SCRIPT), *args], cwd=self.root, capture_output=True,
                                  env={"KV_PYTHON": sys.executable}, timeout=30).returncode
        self.assertEqual(invoke("--help"), 0)
        self.assertEqual(invoke("--pilot", "--out", out, "--config", cfg), 2)
        options = ("--preflight", "--config", cfg, "--out", out)
        self.assertEqual(invoke(*options), 1)
        stop = read_package(out / "return_stop")
        self.assertEqual(stop["metrics"]["decision"], "STOP")
        self.assertIn("model", stop["inventory"]["missing"])
        self.assertEqual(stop["inventory"]["available"]["qasper_train"], [True])
        before = common.fingerprint(out / "return_stop/index.json")
        self.assertEqual(invoke(*options), 1)
        self.assertEqual(before, common.fingerprint(out / "return_stop/index.json"))
        self.assertNotIn(str(self.root), json.dumps(stop))

    def test_path_boundaries(self):
        link = self.root / "link"
        link.symlink_to(self.root, target_is_directory=True)
        for path in (link / "run", self.root / "a/../b", common.ROOT / "tests/bad"):
            with self.assertRaises(ValueError):
                pilot.check_out(path, None)
        with self.assertRaises(ValueError):
            pilot.check_out(self.root / "nested", self.root)
        cfg = self.root / "local.json"
        pilot.save_local(cfg, {"model": str(self.root)})
        with redirect_stderr(io.StringIO()):
            self.assertEqual(pilot.main(["--preflight", "--config", str(cfg),
                                         "--out", str(self.root / "nested")]), 1)
        self.assertFalse((self.root / "nested").exists())

    def test_model_index_path_and_missing_shard(self):
        config = dict(model_type="qwen2", hidden_size=3584, num_hidden_layers=28,
                      num_attention_heads=28, num_key_value_heads=4, vocab_size=152064,
                      architectures=["Qwen2ForCausalLM"], max_position_embeddings=32768)
        pilot.save_local(self.root / "config.json", config)
        for file in ("tokenizer_config.json", "tokenizer.json", "weights.safetensors"):
            (self.root / file).touch()
        index = self.root / "model.safetensors.index.json"
        for file in ("missing.safetensors", "../weights.safetensors", "weights.safetensors"):
            index.write_text(json.dumps({"weight_map": {"layer": file}}), encoding="utf-8")
            if file == "weights.safetensors":
                self.assertEqual(pilot.verify_model(self.root), 32768)
            else:
                with self.assertRaises(ValueError):
                    pilot.verify_model(self.root)

    def test_child_error_sanitized(self):
        out = self.root / "partial"
        reader, writer = pilot.mp.Pipe(duplex=False)
        self.addCleanup(reader.close)
        self.addCleanup(writer.close)
        writer.send(("error", "RuntimeError", {"sha256": "a"*64}))
        with patch.object(common, "_snapshot", return_value=None), redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                with pilot.Run(out, "smoke") as run:
                    run.write("progress", {"generations": 3})
                    list(pilot.receive([reader], run))
        packet = read_package(out / "return_stop")
        self.assertEqual(packet["progress"]["generations"], 3)
        self.assertEqual(packet["worker_error"]["rank"], 0)
        self.assertFalse((out / "complete.json").exists())

    def test_real_entry_four_process_substitutes(self):
        # 只替代模型、库版本及大权重，实际走原生题、四进程、三阶段和包校验。
        train, keys = self.root / "train.json", self.root / "keys.json"
        model = self.root / "model"
        model.mkdir()
        pilot.save_local(train, [article(i, 2080 if i < 148 else 6200) for i in range(296)])
        pilot.save_local(keys, {key: dict(source="测试清单", verified_empty=True, paper_ids=[],
                                         question_ids=[], questions=[]) for key in ("history", "formal")})
        cfg = self.root / "local.json"
        pilot.save_local(cfg, dict(qasper_version="0.3", split="train", model_id=pilot.MODEL,
                                   qasper_train=str(train), train_sha256=common.fingerprint(train)["sha256"],
                                   model=str(model), exclusions=str(keys)))
        fp = common.fingerprint
        def fake_fp(path):
            if Path(path) == model:
                return dict(bytes=15_000_000_000, sha256="1"*64)
            return fp(path)
        version = dict(protocol_sha256="a"*64, commit="2"*40, seeds=[],
                       packages=dict(transformers="4.56.2", torch="2.6.0", tokenizers="1"))
        def invoke(mode, name, prev=None):
            opts = ["--"+mode, "--config", str(cfg), "--out", str(self.root / name)]
            if prev:
                opts += ["--prior", str(self.root / prev)]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return pilot.main(opts)
        with patch.object(pilot, "_worker", fake_worker), patch.object(pilot, "_tokenizer", return_value=Tokenizer()), \
                patch.object(pilot, "verify_model", return_value=32768), patch.object(pilot, "package", return_value="1"), \
                patch.object(common, "_identity", side_effect=lambda _: dict(version)), \
                patch.object(common, "fingerprint", side_effect=fake_fp), patch.object(common, "_snapshot", return_value=None):
            self.assertEqual(invoke("preflight", "check"), 0)
            self.assertEqual(invoke("smoke", "smoke", "check"), 0)
            self.assertEqual(invoke("pilot", "run", "smoke"), 0)
            with cfg.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            self.assertEqual(invoke("smoke", "drift", "check"), 1)
        expected = [("smoke", "smoke", 8, "READY_PILOT"), ("run", "plan", 32, "OPEN_JUDGE"),
                    ("run", "pilot", 256, "RESEARCH_STOP")]
        for folder, stage, n, decision in expected:
            packet = read_package(self.root / folder / ("return_" + stage))
            self.assertEqual(len(packet["rows"]), n)
            self.assertEqual(packet["metrics"]["generations"], n*31)
            self.assertEqual(packet["metrics"]["decision"], decision)
            self.assertEqual(len(packet["devices"]), 4)
            body = json.dumps(packet, ensure_ascii=False)
            for private in ("正文", "隐藏答案", "替身输出", str(self.root)):
                self.assertNotIn(private, body)
        self.assertTrue((self.root / "drift/return_stop/index.json").exists())
