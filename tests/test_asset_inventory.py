"""Tests of the read-only asset inventory: the file and text readers, the scan, the readiness rules, the process
and interpreter discovery, the sandbox probe's shape and the whole selftest. Standard library only."""

import ast
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from work3 import asset_formats as formats
from work3 import asset_inventory as inventory

REPO = Path(__file__).resolve().parents[1]


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def footer_file(directory, meta_fields):
    meta = formats.compact("struct", meta_fields)
    return write(Path(directory) / "x.parquet", b"PAR1" + b"\x07" * 5 + meta + len(meta).to_bytes(4, "little") +
                 b"PAR1")


class ParquetFooterTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_every_thrift_type_is_skipped_and_nested_columns_are_not_top_level(self):
        schema = [{4: ("binary", b"schema"), 5: ("i32", 3)},
                  {1: ("i32", 6), 3: ("i32", 1), 4: ("binary", b"a")},
                  {3: ("i32", 1), 4: ("binary", b"b"), 5: ("i32", 2)},
                  {1: ("i32", 1), 4: ("binary", b"b1")},
                  {1: ("i32", 1), 4: ("binary", b"b2")},
                  {1: ("i32", 2), 4: ("binary", "c\u00e9".encode())}]
        groups = [{1: ("list", ("struct", [])), 2: ("i64", 10), 3: ("i64", 3_000_000_000)},
                  {1: ("list", ("struct", [])), 2: ("i64", 10), 3: ("i64", 2)}]
        path = footer_file(self.root, {
            1: ("i32", -1), 2: ("list", ("struct", schema)), 3: ("i64", 3_000_000_002), 4: ("list", ("struct", groups)),
            5: ("list", ("struct", [{1: ("binary", b"k"), 2: ("binary", b"v" * 300)}])),
            6: ("binary", b"parquet-cpp-arrow version 19.0.0"),
            7: ("list", ("struct", [{1: ("struct", {})}] * 20)),
            8: ("bool", True), 9: ("bool", False), 10: ("double", -1.5), 11: ("list", ("bool", [True, False, True])),
            12: ("map", ("binary", "i32", [(b"x", -7), (b"y", 70000)])), 13: ("map", ("binary", "i32", [])),
            40: ("list", ("i32", list(range(-10, 10)))), 41: ("byte", -3), 42: ("set", ("i16", [1, -2]))})
        found = formats.parquet_footer(path)
        self.assertEqual(found["rows"], 3_000_000_002)
        self.assertEqual(found["rows_in_groups"], 3_000_000_002)
        self.assertEqual(found["row_groups"], 2)
        self.assertEqual(found["columns"], ["a", "b", "c\u00e9"])
        self.assertEqual(found["created_by"], "parquet-cpp-arrow version 19.0.0")

    def test_decoder_returns_values(self):
        data = formats.compact("struct", {1: ("bool", True), 2: ("i32", -5), 20: ("binary", b"z"),
                                          21: ("list", ("i64", [1 << 40, -(1 << 40)]))})
        self.assertEqual(formats.Compact(data).struct(), {1: True, 2: -5, 20: b"z", 21: [1 << 40, -(1 << 40)]})

    def test_selftest_writer_round_trips(self):
        path = write(self.root / "w.parquet", formats.parquet_bytes(4, ["p", "q"]))
        found = formats.parquet_footer(path)
        self.assertEqual((found["rows"], found["columns"], found["row_groups"]), (4, ["p", "q"], 1))

    def test_broken_files_raise_format_errors(self):
        good = formats.parquet_bytes(4, ["p"])
        for name, data in (("magic", b"PAR0" + good[4:]), ("tiny", b"PAR1PAR1"),
                           ("length", good[:-8] + (10 ** 6).to_bytes(4, "little") + b"PAR1"),
                           ("truncated", b"PAR1" + b"\x15\x02" + (2).to_bytes(4, "little") + b"PAR1")):
            with self.subTest(name=name), self.assertRaises(formats.FormatError):
                formats.parquet_footer(write(self.root / f"{name}.parquet", data))

    def test_deep_nesting_is_refused(self):
        data = bytes([0x19]) * 200  # list of lists of lists ...
        with self.assertRaises(formats.FormatError):
            formats.Compact(data).value(formats.LIST)


class HeaderTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_faiss_flat_header(self):
        path = write(self.root / "e5_Flat.index", formats.faiss_header_bytes(768, 21015324) + b"\x00" * 8)
        self.assertEqual(formats.faiss_header(path), {"fourcc": "IxFI", "d": 768, "ntotal": 21015324,
                                                      "metric": "inner_product"})
        l2 = write(self.root / "l2.index", formats.faiss_header_bytes(16, 5, inner_product=False))
        self.assertEqual(formats.faiss_header(l2)["metric"], "l2")

    def test_implausible_faiss_header(self):
        path = write(self.root / "odd.index", b"IxFI" + struct.pack("<iq", -1, 5) + b"\x00" * 40)
        self.assertEqual(formats.faiss_header(path)["d"], None)
        with self.assertRaises(formats.FormatError):
            formats.faiss_header(write(self.root / "bin.index", b"\x00\x01\x02\x03" + b"\x00" * 40))

    def test_safetensors_and_npy(self):
        path = write(self.root / "m.safetensors", formats.safetensors_bytes({"a": ("BF16", (3, 4)),
                                                                            "b": ("F32", (5,))}))
        self.assertEqual(formats.safetensors_summary(path), {"tensors": 2, "params": 17,
                                                             "dtypes": {"BF16": 1, "F32": 1}})
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (12, 768), }"
        header += b" " * (64 - 10 - len(header) - 1) + b"\n"
        npy = write(self.root / "v.npy", b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header)
        self.assertEqual(formats.npy_shape(npy), (12, 768))

    def test_count_lines(self):
        cases = {"a": (b"1\n2\n", 2), "b": (b"1\n2", 2), "c": (b"", 0), "d": (b"\n", 1)}
        for name, (data, expected) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(formats.count_lines(write(self.root / name, data), 100), expected)
        self.assertIsNone(formats.count_lines(write(self.root / "big", b"x" * 101), 100))


class ScriptTest(unittest.TestCase):
    SCRIPT = ("#!/bin/bash\nexport DATA_DIR='/data/nq search'\nBASE=${MODEL_ROOT:-/models}/Qwen2.5-3B\n"
              "STAMP=$(date +%s)\nlocal_var=1 # comment\n"
              "python3 -m verl.trainer.main_ppo \\\n"
              "    data.train_files=\"$DATA_DIR/train.parquet\" \\\n"
              "    data.val_files=[$DATA_DIR/a.parquet,$DATA_DIR/b.parquet] \\\n"
              "    actor_rollout_ref.model.path=$BASE \\\n"
              "    +trainer.val_before_train=False trainer.experiment_name=run-$STAMP \\\n"
              "    --config-name=x 2>&1 | tee log.txt\n")

    def test_variables_and_expansion(self):
        variables = formats.shell_variables(self.SCRIPT)
        self.assertEqual(variables["DATA_DIR"], "/data/nq search")
        self.assertEqual(variables["local_var"], "1")
        self.assertEqual(formats.expand("$BASE/x", variables), ("/models/Qwen2.5-3B/x", []))
        self.assertEqual(formats.expand("${MISSING}/y", variables), ("${MISSING}/y", ["MISSING"]))
        self.assertEqual(formats.expand("run-$STAMP", variables), ("run-$STAMP", ["STAMP"]))
        self.assertEqual(formats.expand("$(pwd)/x", {}), ("$(pwd)/x", ["$(...)"]))

    def test_overrides(self):
        found = dict(formats.overrides(self.SCRIPT))
        self.assertEqual(found["data.train_files"], "$DATA_DIR/train.parquet")
        self.assertEqual(found["data.val_files"], "[$DATA_DIR/a.parquet,$DATA_DIR/b.parquet]")
        self.assertEqual(found["+trainer.val_before_train"], "False")
        self.assertNotIn("verl.trainer.main_ppo", found)
        self.assertNotIn("-config-name", found)

    def test_path_values(self):
        self.assertEqual(formats.path_values("[/a/x.parquet, rel/y.parquet]"), ["/a/x.parquet", "rel/y.parquet"])
        self.assertEqual(formats.path_values("grpo"), [])
        self.assertEqual(formats.path_values("http://host/x.json"), [])
        self.assertEqual(formats.path_values("./ckpt"), ["./ckpt"])


class RedactionTest(unittest.TestCase):
    def test_secrets_are_removed(self):
        args = ["python", "--hf-token", "abc", "HF_TOKEN=xyz", "trainer.api_key=k", "plain=hf_" + "a" * 30,
                "https://user:pass@host/repo.git", "data.train_files=/x.parquet", "--password=pw"]
        self.assertEqual(formats.redact_args(args), [
            "python", "--hf-token", formats.REDACTED, "HF_TOKEN=" + formats.REDACTED,
            "trainer.api_key=" + formats.REDACTED, "plain=" + formats.REDACTED,
            "https://" + formats.REDACTED + "@host/repo.git", "data.train_files=/x.parquet",
            "--password=" + formats.REDACTED])


class ProcTextTest(unittest.TestCase):
    def test_mounts_stat_and_smi(self):
        mounts = formats.parse_mounts("proc /proc proc rw 0 0\n/dev/sdb1 /data\\040set ext4 rw 0 0\n"
                                      "tmpfs /dev/shm tmpfs rw 0 0\n")
        self.assertEqual([row["mount"] for row in mounts], ["/data set", "/dev/shm"])
        stat = formats.parse_stat("42 (ray::Worker (x) y) S 7 42 42 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 999 1 2 3")
        self.assertEqual((stat["comm"], stat["ppid"], stat["start_ticks"]), ("ray::Worker (x) y", 7, 999))
        rows = formats.csv_rows("0, NVIDIA H800, PCIe, 81559, 5\n\n", ("index", "name", "total", "used"))
        self.assertEqual(rows, [{"index": "0", "name": "NVIDIA H800, PCIe", "total": "81559", "used": "5"}])
        self.assertEqual(formats.smi_versions("Driver Version: 535.1   CUDA Version: 12.2"), ("535.1", "12.2"))
        self.assertEqual((formats.number("[N/A]"), formats.number("3"), formats.number("2.5")), (None, 3, 2.5))

    def test_roles(self):
        cases = {"python3 -m verl.trainer.main_ppo a.b=1": "verl_driver", "ray::WorkerDict.generate": "ray",
                 "/x/ray/core/src/ray/raylet/raylet --x": "ray", "python search_r1/search/retrieval_server.py":
                 "retriever", "bash train_grpo.sh": "trainer", "python -m sglang.launch_server": "sglang",
                 "sleep 100": None, "python -m work3.asset_inventory run": None}
        for text, role in cases.items():
            with self.subTest(text=text):
                self.assertEqual(inventory.classify({"args": text.split()}), role)


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def environment(self, path, venv=True):
        (path / "bin").mkdir(parents=True)
        os.symlink(sys.executable, path / "bin" / "python")
        if venv:
            write(path / "pyvenv.cfg", "home = /usr/bin\n")
        return path / "bin" / "python"

    def test_conda_envs_registry_and_processes(self):
        base = self.root / "conda"
        first = self.environment(base / "envs" / "drzero")
        second = self.environment(base / "envs" / "searchr1")
        registered = self.environment(self.root / "elsewhere" / "rl")
        write(base / "envs" / "broken" / "bin" / "python", "not executable")
        registry = write(self.root / "environments.txt", f"{registered.parent.parent}\n\n")
        table = [{"pid": 9, "args": ["python", "-m", "verl.trainer.main_ppo"], "exe": str(first)}]
        found = inventory.discover_interpreters([], table, (str(base),), str(registry), (), current=False)
        self.assertEqual([entry["sources"] for entry in found],
                         [["process:verl_driver", "conda:drzero"], ["conda:searchr1"], ["registry:rl"]])
        self.assertEqual([entry["python"] for entry in found], [str(first), str(second), str(registered)])

    def test_import_plan(self):
        interpreters = [
            {"python": "/a", "sources": ["conda:other"], "packages": {"torch": "2", "vllm": "0.8"}},
            {"python": "/b", "sources": ["conda:searchr1"], "packages": {"torch": "2", "verl": "0.1"}},
            {"python": "/c", "sources": ["process:verl_driver"], "packages": {"torch": "2", "verl": "0.5"}},
            {"python": "/d", "sources": ["system"], "packages": {"numpy": "1"}},
            {"python": "/e", "sources": ["conda:broken"], "error": "timeout"}]
        repos = [{"path": "/w/Search-R1", "verl_vendored": True}, {"path": "/w/drzero", "verl_vendored": True},
                 {"path": "/w/work3", "verl_vendored": False}]
        keepalive = {"drivers": [{"repo": "/w/drzero", "python": "/c"}]}
        plan = inventory.import_plan(interpreters, repos, keepalive)
        self.assertEqual(plan, [("/c", None), ("/b", None), ("/a", None), ("/b", "/w/Search-R1"),
                                ("/c", "/w/drzero")])

    def test_driver_logs_from_files_and_tee(self):
        log = write(self.root / "run" / "train.log", "step:3 - timing_s/step:10.0\n")
        direct = {"pid": 1, "fds": {1: str(log), 2: "/dev/null"}, "comm": "python", "args": [], "cwd": None}
        piped = {"pid": 2, "fds": {1: "pipe:[5]", 2: "pipe:[5]"}, "comm": "python", "args": [], "cwd": None}
        tee = {"pid": 3, "fds": {0: "pipe:[5]"}, "comm": "tee", "args": ["tee", "-a", "train.log"],
               "cwd": str(self.root / "run")}
        self.assertEqual(inventory.driver_logs(direct, [direct]), [str(log)])
        self.assertEqual(inventory.driver_logs(piped, [piped, tee]), [str(log)])
        facts = inventory.log_facts(log)
        self.assertEqual((facts["last_step"], facts["step_seconds"]["median"]), (3, 10.0))


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_symlinked_models_checkpoints_and_rules(self):
        elsewhere = self.root / "disk" / "models"
        write(elsewhere / "Qwen3-4B" / "config.json", "{}")
        write(elsewhere / "Qwen3-4B" / "model.safetensors", formats.safetensors_bytes({"w": ("BF16", (2,))}))
        workspace = self.root / "ws"
        workspace.mkdir()
        os.symlink(elsewhere, workspace / "models")
        write(workspace / "run" / "ckpt" / "global_step_5" / "x.pt", b"0")
        write(workspace / "run" / "ckpt" / "global_step_15" / "x.pt", b"0")
        write(workspace / "a" / "continual" / "math.parquet", formats.parquet_bytes(2, ["p"]))
        write(workspace / "a" / "other" / "math.parquet", formats.parquet_bytes(2, ["p"]))
        write(workspace / "a" / "aime24.jsonl", "{}\n")
        write(workspace / "a" / "claimed.jsonl", "{}\n")
        write(workspace / "lora" / "adapter_config.json", json.dumps({"r": 16, "lora_alpha": 32}))
        scan = inventory.Scan()
        stats = scan.walk(workspace, 4)
        self.assertIsNone(stats["truncated"])
        self.assertEqual([Path(path).name for path in scan.models.values()], ["Qwen3-4B"])
        self.assertEqual(scan.steps, {str(workspace / "run" / "ckpt"): {5, 15}})
        self.assertEqual([Path(path).parent.name for path, _ in scan.data["math.rlvr_math"].values()],
                         ["continual"])
        self.assertEqual([Path(path).name for path, _ in scan.data["math.aime"].values()], ["aime24.jsonl"])
        self.assertEqual(len(scan.adapters), 1)
        models = inventory.model_facts(scan)
        self.assertEqual(models["wanted"]["Qwen3-4B"], [str(workspace / "models" / "Qwen3-4B")])
        self.assertEqual(models["found"][0]["params"], 2)
        groups = inventory.checkpoint_facts("(scan)", {key: sorted(value) for key, value in scan.steps.items()})
        self.assertEqual((groups["groups"][0]["count"], groups["groups"][0]["last"]), (2, 15))

    def test_truncation_and_depth(self):
        for index in range(30):
            write(self.root / f"d{index}" / "f.txt", "x")
        scan = inventory.Scan()
        self.assertEqual(scan.walk(self.root, 3, max_entries=10)["truncated"], "entries")
        deep = inventory.Scan()
        write(self.root / "x" / "y" / "z" / "continual" / "math.parquet", formats.parquet_bytes(1, ["p"]))
        deep.walk(self.root, 2)
        self.assertNotIn("math.rlvr_math", deep.data)

    def test_one_odd_file_does_not_lose_the_others(self):
        deep = write(self.root / "deep.json", "[" * 200000 + "]" * 200000)
        good = write(self.root / "good.jsonl", "{}\n{}\n")
        scan = inventory.Scan()
        scan.data = {"agent.tool_calling": {"a": (str(deep), "file"), "b": (str(good), "file")}}
        rows = inventory.data_facts(scan, inventory.Budget())["agent.tool_calling"]
        self.assertEqual([row.get("rows") for row in rows], [None, 2])
        self.assertIn("error", rows[0])

    def test_directory_summary(self):
        root = self.root / "code_contests"
        write(root / "train-00000-of-00002.parquet", formats.parquet_bytes(3, ["a"]))
        write(root / "train-00001-of-00002.parquet", formats.parquet_bytes(4, ["a"]))
        write(root / "test-00000-of-00001.parquet", formats.parquet_bytes(1, ["a"]))
        write(root / "meta" / "info.json", "[1, 2]")
        found = inventory.summarize_dir(root, inventory.Budget())
        self.assertEqual(found["by_split"]["train"], {"files": 2, "bytes": found["by_split"]["train"]["bytes"],
                                                      "rows": 7})
        self.assertEqual(found["by_split"]["test"]["rows"], 1)
        self.assertEqual(found["by_subdir"]["meta"]["rows"], 0)
        self.assertEqual(found["files"], 4)


class ReadinessTest(unittest.TestCase):
    def test_empty_inventory_is_unknown(self):
        ready = inventory.readiness({})
        self.assertEqual(ready["groups"]["shared"]["items"]["gpus_4x80g"]["state"], "unknown")
        self.assertEqual(ready["groups"]["math_tir"]["items"]["sandbox"]["state"], "unknown")
        self.assertEqual(set(ready["models"].values()), {"unknown"})
        self.assertEqual(set(ready["data"].values()), {"unknown"})

    def base(self, truncated=None):
        return {"scan": {"roots": [{"root": "/w", "truncated": truncated}]}, "data": {key: [] for key in
                                                                                     inventory.DATA_KEYS},
                "models": {"wanted": {name: [] for name in inventory.WANTED_MODELS}}, "interpreters": [],
                "repos": [], "imports": []}

    def test_missing_versus_unknown_follows_scan_completeness(self):
        self.assertEqual(inventory.readiness(self.base())["data"]["code.code_contests"], "missing")
        self.assertEqual(inventory.readiness(self.base("seconds"))["data"]["code.code_contests"], "unknown")
        self.assertEqual(inventory.readiness(self.base("seconds"))["models"]["Qwen3-4B"], "unknown")

    def test_gpus_sandbox_and_chain(self):
        found = self.base()
        found["gpus"] = {"ok": True, "gpus": [{"name": "NVIDIA H800", "memory_total_mib": 81559}] * 3}
        found["sandbox"] = {"steps": {name: {"ok": name != "seccomp_filter", "error": "x"} for name in
                                      inventory.SANDBOX_STEPS}, "cpus_usable": 192}
        modules = {name: {"ok": True} for name in ("torch", "ray", "vllm", "verl.trainer.main_ppo")}
        modules["verl"] = {"ok": True, "tools": ["base_tool"], "config_keys": {"lora_rank": ["a.yaml"]}}
        found["imports"] = [{"python": "/p", "repo": "/w/Search-R1", "modules": modules}]
        ready = inventory.readiness(found)
        self.assertEqual(ready["groups"]["shared"]["items"]["gpus_4x80g"]["state"], "missing")
        sandbox = ready["groups"]["code"]["items"]["sandbox"]
        self.assertEqual((sandbox["state"], sandbox["needs"]), ("missing", ["seccomp_filter"]))
        self.assertEqual(ready["groups"]["shared"]["items"]["verl_chain_imports"]["state"], "available")
        self.assertEqual(ready["groups"]["searchr1_chain"]["items"]["imports"]["state"], "available")
        self.assertEqual(ready["groups"]["math_tir"]["items"]["multi_turn_trainer"]["state"], "missing")
        modules["sglang"], modules["vllm"] = {"ok": True}, {"ok": False, "error": "ImportError"}
        self.assertEqual(inventory.readiness(found)["groups"]["shared"]["items"]["verl_chain_imports"]["state"],
                         "available")
        found["gpus"] = {"ok": False, "error": "FileNotFoundError: nvidia-smi"}
        self.assertEqual(inventory.readiness(found)["groups"]["shared"]["items"]["gpus_4x80g"]["state"], "unknown")

    def test_skipped_imports_leave_import_items_unknown(self):
        found = self.base()
        found["interpreters"] = [{"python": "/p", "sources": ["conda:x"], "packages": {"torch": "2", "verl": "0.4"}}]
        items = inventory.readiness(found)["groups"]
        self.assertEqual(items["shared"]["items"]["verl_chain_imports"]["state"], "missing")
        self.assertEqual(items["math_rlvr"]["items"]["trainer"]["state"], "missing")
        found["imports"] = None
        items = inventory.readiness(found)["groups"]
        self.assertEqual(items["shared"]["items"]["verl_chain_imports"]["state"], "unknown")
        self.assertEqual(items["math_rlvr"]["items"]["trainer"]["state"], "unknown")
        self.assertEqual(items["math_tir"]["items"]["multi_turn_trainer"]["state"], "unknown")

    def test_found_but_unread_files(self):
        found = self.base()
        found["data"]["math.rlvr_math"] = [{"kind": "file", "path": "/w/continual/math.parquet", "rows": None}]
        found["data"]["search.e5_index"] = [{"kind": "file", "path": "/w/e5_Flat.index", "faiss": None}]
        groups = inventory.readiness(found)["groups"]
        self.assertEqual(groups["math_rlvr"]["items"]["train_data"]["state"], "available")
        self.assertEqual(groups["search"]["items"]["index"]["state"], "unknown")
        found["data"]["search.e5_index"][0]["faiss"] = {"ntotal": 21015324, "d": 768}
        self.assertEqual(inventory.readiness(found)["groups"]["search"]["items"]["index"]["state"], "available")


class SandboxProbeTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
    def test_probe_reports_every_step(self):
        with tempfile.TemporaryDirectory() as scratch:
            found = inventory.sandbox_facts(Path(scratch))
        self.assertNotIn("error", found, found)
        self.assertEqual(set(found["steps"]), set(inventory.SANDBOX_STEPS) | {"rlimit_nproc"})
        self.assertTrue(all(isinstance(step["ok"], bool) for step in found["steps"].values()))
        self.assertNotIn("\\u0000", json.dumps(found))


class EntryTest(unittest.TestCase):
    def test_selftest_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            passed, checks = inventory.selftest(directory)
            self.assertEqual(os.listdir(directory), [])
        self.assertTrue(passed, checks)

    def test_refuses_an_output_path_that_is_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = write(Path(directory) / "out", "x")
            self.assertEqual(inventory.main(["run", "--out", str(target), "--skip-imports"]), inventory.EXIT_USAGE)

    def test_refuses_a_directory_holding_other_files(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ("inventory.json", "readiness.json", "return_bundle.part2of3.txt", "scratch-ab_12"):
                write(out / name, "x")
            self.assertEqual(inventory.foreign_entries(out), [])
            write(out / "return_bundle.txt.bak", "x")
            write(out / "scratch" / "keep.txt", "x")
            self.assertEqual(inventory.foreign_entries(out), ["return_bundle.txt.bak", "scratch"])
            self.assertEqual(inventory.main(["run", "--out", str(out), "--skip-imports"]), inventory.EXIT_USAGE)
            self.assertTrue((out / "scratch" / "keep.txt").is_file())

    def test_code_files_cover_every_work3_import(self):
        imported = set()
        for name in ("work3/asset_inventory.py", "work3/asset_formats.py"):
            tree = ast.parse((REPO / name).read_text(encoding="utf-8"))
            imported |= {f"work3/{node.module.split('.')[1]}.py" for node in ast.walk(tree)
                         if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("work3.")}
        self.assertLessEqual(imported, set(inventory.CODE_FILES))
        for name in inventory.CODE_FILES:
            self.assertTrue((REPO / name).is_file(), name)

    def test_scan_root_argument(self):
        self.assertEqual(inventory._scan_root("/data/sets:6"), ("/data/sets", 6))
        self.assertEqual(inventory._scan_root("/data/sets"), ("/data/sets", 4))


if __name__ == "__main__":
    unittest.main()
