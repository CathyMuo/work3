"""F3 (protocol section 5): the extrapolation formula is exact at both ends, and the tensor-name mapping pairs INIT's
separate lm_head with BASE0's tied embedding and refuses anything that is not one to one. The safetensors paths run
only where torch and safetensors are installed."""

import json
import tempfile
import unittest
from pathlib import Path

from work3 import dgr_extrap as dx

try:
    import torch
    from safetensors.torch import save_file
except ImportError:  # the local machine has neither; the factory does
    torch = None

SHAPES = {"model.embed_tokens.weight": [6, 4], "model.layers.0.mlp.up_proj.weight": [8, 4], "model.norm.weight": [4]}


class Formula(unittest.TestCase):
    def test_exact_ends(self):
        for theta0, theta1 in ((0.1, 0.7), (-3.3e-3, 2.9e-2), (1e-8, -5.0), (0.3, 0.3)):
            self.assertEqual(dx.value_at(theta0, theta1, 0.0), theta0)
            self.assertEqual(dx.value_at(theta0, theta1, 1.0), theta1)

    def test_values(self):
        self.assertAlmostEqual(dx.value_at(1.0, 3.0, 1.5), 4.0)
        self.assertAlmostEqual(dx.value_at(1.0, 3.0, 1.15), 3.3)
        self.assertAlmostEqual(dx.value_at(1.0, 3.0, 0.25), 1.5)
        self.assertEqual(dx.ALPHAS, (1.15, 1.30, 1.50))


class Mapping(unittest.TestCase):
    def test_untied_init_against_tied_base(self):
        init = dict(SHAPES, **{"lm_head.weight": [6, 4]})
        pairs, problems = dx.plan(init, SHAPES, base_tied=True)
        self.assertEqual(problems, [])
        self.assertEqual(dict(pairs)["lm_head.weight"], "model.embed_tokens.weight")
        self.assertEqual(len(pairs), 4)

    def test_lm_head_needs_a_tied_base(self):
        init = dict(SHAPES, **{"lm_head.weight": [6, 4]})
        pairs, problems = dx.plan(init, SHAPES, base_tied=False)
        self.assertEqual(problems, [{"problem": "missing_in_base", "name": "lm_head.weight"}])

    def test_base_with_its_own_lm_head(self):
        both = dict(SHAPES, **{"lm_head.weight": [6, 4]})
        pairs, problems = dx.plan(both, both, base_tied=False)
        self.assertEqual((problems, dict(pairs)["lm_head.weight"]), ([], "lm_head.weight"))

    def test_shape_and_name_mismatches(self):
        init = dict(SHAPES, **{"model.norm.weight": [5]})
        _, problems = dx.plan(init, SHAPES, base_tied=True)
        self.assertEqual(problems[0]["problem"], "shape")
        base = dict(SHAPES, **{"model.extra.weight": [2]})
        _, problems = dx.plan(SHAPES, base, base_tied=True)
        self.assertEqual(problems, [{"problem": "missing_in_init", "name": "model.extra.weight"}])

    def test_no_weights(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaises(dx.ExtrapError):
                dx.weight_map(scratch)


@unittest.skipIf(torch is None, "torch and safetensors are not installed")
class Checkpoints(unittest.TestCase):
    def write(self, directory, tensors, tied, shards):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}), encoding="ascii")
        (directory / "tokenizer.json").write_text("{}", encoding="ascii")
        weight_map = {}
        for shard, names in shards.items():
            save_file({name: tensors[name] for name in names}, str(directory / shard), metadata={"format": "pt"})
            weight_map.update({name: shard for name in names})
        (directory / dx.INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}), encoding="ascii")

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        root = Path(self.scratch.name)
        generator = torch.Generator().manual_seed(0)
        base = {name: torch.randn(shape, generator=generator).to(torch.bfloat16) for name, shape in SHAPES.items()}
        init = {name: torch.randn(shape, generator=generator) for name, shape in SHAPES.items()}
        init["lm_head.weight"] = torch.randn([6, 4], generator=generator)
        self.base, self.init = root / "base", root / "init"
        self.write(self.base, base, True, {"model.safetensors": list(base)})
        self.write(self.init, init, False, {"model-00001-of-00002.safetensors": ["model.embed_tokens.weight",
                                                                                "lm_head.weight"],
                                            "model-00002-of-00002.safetensors": ["model.layers.0.mlp.up_proj.weight",
                                                                                "model.norm.weight"]})
        self.tensors = (base, init)

    def tearDown(self):
        self.scratch.cleanup()

    def test_selfcheck(self):
        out = dx.selfcheck(self.init, self.base, Path(self.scratch.name) / "scratch")
        self.assertTrue(out["pass"], out)
        self.assertEqual(out["tensors"], 4)

    def test_extrapolate_values_and_format(self):
        target = Path(self.scratch.name) / "alpha"
        manifest = dx.extrapolate(self.init, self.base, 1.5, target)
        self.assertTrue(manifest["lm_head_from_embedding"])
        self.assertEqual(sorted(manifest["shards"]), ["model-00001-of-00002.safetensors",
                                                      "model-00002-of-00002.safetensors"])
        base, init = self.tensors
        reader = dx.Reader(target)
        head = reader.get("lm_head.weight")
        theta0 = base["model.embed_tokens.weight"].float()
        expected = theta0 + 1.5 * (init["lm_head.weight"] - theta0)
        self.assertTrue(torch.allclose(head, expected, atol=1e-6))
        self.assertEqual(head.dtype, torch.float32)
        reader.close()
        self.assertTrue((target / "tokenizer.json").is_file())
        with self.assertRaises(dx.ExtrapError):
            dx.extrapolate(self.init, self.base, 1.5, target)

    def test_compare(self):
        self.assertTrue(dx.compare(self.init, self.init)["equal"])
        out = dx.compare(self.init, self.base)
        self.assertFalse(out["equal"])
        self.assertEqual(out["only_a"], ["lm_head.weight"])


if __name__ == "__main__":
    unittest.main()
