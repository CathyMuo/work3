"""LoRA merge of trial 1 (mv_diag_v1, section 3.2): W' = W + (alpha / r) * B @ A for every target module, computed in
float32 and cast back to the base dtype; every other tensor and every non-weight file of the base model is copied
unchanged. Does not use peft. torch and safetensors are imported inside merge() only.
"""

import json
import re
import shutil
from pathlib import Path

from work3.mv_t1 import LAYERS, LORA_ALPHA, LORA_R, TARGET_MODULES, adapter_ok

LORA_KEY = re.compile(r"(?:base_model\.model\.)?(?P<module>.+?)\.lora_(?P<part>[AB])(?:\.default)?\.weight")


def base_key(adapter_key):
    """(base weight name, "A" or "B") of a saved peft key, e.g.
    base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight -> (model.layers.0.self_attn.q_proj.weight, A)."""
    match = LORA_KEY.fullmatch(adapter_key)
    if match is None:
        raise ValueError(f"not a LoRA weight: {adapter_key}")
    return match.group("module") + ".weight", match.group("part")


def expected_modules():
    names = set()
    for layer in range(LAYERS):
        for module in TARGET_MODULES:
            block = "self_attn" if module.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp"
            names.add(f"model.layers.{layer}.{block}.{module}.weight")
    return names


def pair_keys(adapter_keys):
    """{base weight: {"A": key, "B": key}}; every key must be a LoRA weight and every pair complete."""
    pairs = {}
    for key in adapter_keys:
        name, part = base_key(key)
        pairs.setdefault(name, {})
        if part in pairs[name]:
            raise ValueError(f"two {part} weights for {name}")
        pairs[name][part] = key
    incomplete = [name for name, parts in pairs.items() if set(parts) != {"A", "B"}]
    if incomplete:
        raise ValueError(f"incomplete LoRA pairs: {incomplete[:3]}")
    return pairs


def merge(base_dir, adapter_dir, out_dir):
    """Write the merged model to out_dir (must not exist yet); returns a report with the merged module count."""
    import torch
    from safetensors.torch import load_file, save_file

    base_dir, adapter_dir, out_dir = Path(base_dir), Path(adapter_dir), Path(out_dir)
    usable, reason = adapter_ok(adapter_dir)
    if not usable:
        raise ValueError(f"adapter not usable: {reason}")
    scale = LORA_ALPHA / LORA_R
    adapter = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs = pair_keys(adapter)
    if set(pairs) != expected_modules():
        raise ValueError(f"adapter covers {len(pairs)} modules, expected {len(expected_modules())}")
    temporary = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    merged = set()
    for shard in sorted(base_dir.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for name in list(tensors):
            if name not in pairs:
                continue
            weight = tensors[name]
            lora_a, lora_b = adapter[pairs[name]["A"]], adapter[pairs[name]["B"]]
            delta = lora_b.to(torch.float32) @ lora_a.to(torch.float32)
            if delta.shape != weight.shape:
                raise ValueError(f"{name}: delta {tuple(delta.shape)} does not match {tuple(weight.shape)}")
            tensors[name] = (weight.to(torch.float32) + scale * delta).to(weight.dtype).contiguous()
            merged.add(name)
        save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(temporary / shard.name),
                  metadata={"format": "pt"})
    if merged != set(pairs):
        raise ValueError(f"merged {len(merged)} modules, the adapter has {len(pairs)}")
    copied = []
    for path in sorted(base_dir.iterdir()):
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, temporary / path.name)
            copied.append(path.name)
    temporary.rename(out_dir)
    return {"merged_modules": len(merged), "scale": scale, "copied_files": copied,
            "shards": [path.name for path in sorted(out_dir.glob("*.safetensors"))]}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(merge(args.base, args.adapter, args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
