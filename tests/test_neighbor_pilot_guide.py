"""用合成数据执行指南里的无卡命令，验证失败后不能沿用旧的放行状态。"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from test_neighbor_pilot import sample
from work3.claim_cert_diag import bundle_bytes
from work3.pilot_common import ROOT


class GuideTests(unittest.TestCase):
    def setUp(self):
        guide = (ROOT / "docs/factory/neighbor_pilot.md").read_text(encoding="utf-8")
        blocks = re.findall(r"^```bash\n(.*?)^```", guide, re.MULTILINE | re.DOTALL)
        self.check = next(block for block in blocks if "prepare(report, args)" in block)
        self.restore = next(block for block in blocks if "--unpack" in block)
        self.launch = next(block for block in blocks if "run_neighbor_pilot.sh --run" in block)
        tmp = tempfile.TemporaryDirectory(prefix="邻接 首试 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("hellaswag", "mmlu", "arc", "openbookqa", "model", "scripts"):
            (self.root / name).mkdir()
        # 只提供版本元数据。调用启动块时切换到临时目录，替身只回显参数。
        for name in ("torch", "transformers", "safetensors"):
            dist = self.root / f"{name}-0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text(f"Name: {name}\nVersion: 0\n")
        (self.root / "scripts/run_neighbor_pilot.sh").write_text('printf "参数 %s\\n" "$@"\n')
        model = self.root / "model"
        (model / "config.json").write_text(json.dumps(
            {"model_type": "qwen2", "hidden_size": 3584, "num_hidden_layers": 28}))
        (model / "mock.safetensors").write_bytes(b"x")
        self.train = self.root / "hellaswag/train.jsonl"
        self.inventory = self.root / "inventory.json"
        self.inventory.write_text(json.dumps({
            "meta": {"run": "claim-cert-b1-inventory"},
            "root": [{"name": "hellaswag", "data_files": ["train.jsonl"],
                      "truncated": False, "bytes": 10_000_000}]}))
        for name in ("mmlu", "arc", "openbookqa"):
            (self.root / name / "test.jsonl").write_text("".join(
                json.dumps({"text": f"题{name}{i}\n甲\n乙"}) + "\n" for i in range(2)))
        self.env = dict(os.environ, NEIGHBOR_PYTHON=sys.executable, PYTHONPATH=tmp.name,
                        DATA=tmp.name, MODEL=str(model), INVENTORY=str(self.inventory),
                        BUNDLE=str(self.root / "bundle.txt"), RESTORE=str(self.root / "恢复"))

    def shell(self, block):
        return subprocess.run(["bash", "-c", block], cwd=ROOT, env=self.env,
                              text=True, capture_output=True, timeout=60)

    def test_restore_and_preflight(self):
        Path(self.env["BUNDLE"]).write_bytes(bundle_bytes({}, [("inventory.json", self.inventory.read_bytes())]))
        result = self.shell(self.restore)
        self.assertEqual(result.returncode, 0, result.stderr)
        restored = Path(self.env["RESTORE"]) / "inventory.json"
        self.assertEqual(restored.read_bytes(), self.inventory.read_bytes())
        self.env["INVENTORY"] = str(restored)
        with self.train.open("w") as f:
            for i in range(7168):
                f.write(json.dumps(sample(i)) + "\n")
        result = self.shell(self.check + '\ncd "$DATA" || exit 1\n' + self.launch)
        self.assertEqual(result.returncode, 0, result.stderr)
        selected = next(line for line in result.stdout.splitlines() if line.startswith("selected "))
        self.assertEqual(json.loads(selected.split(" ", 1)[1]),
                         {"fit": 4096, "tune": 512, "plan": 512, "judge": 2048})
        self.assertIn("CPU 资产与划分检查通过", result.stdout)
        self.assertIn("参数 --run", result.stdout)
        self.assertIn(f"参数 {restored}\n", result.stdout)
        self.assertIn(f"参数 {self.train}\n", result.stdout)

    def test_stop_without_launch(self):
        self.train.write_text("".join(json.dumps(sample(i)) + "\n" for i in range(4)))
        for error in ("合规题簇 4/7168", "FileNotFoundError"):
            with self.subTest(error=error):
                if error == "FileNotFoundError":
                    (self.root / "arc/test.jsonl").unlink()
                result = self.shell("neighbor_checked=1\n" + self.check + '\ncd "$DATA" || exit 1\n' + self.launch)
                self.assertIn(error, result.stderr)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CPU 资产与划分检查通过", result.stdout)
                self.assertNotIn("参数 --run", result.stdout)
