"""F3 task-vector extrapolation and exact checkpoint comparison (protocol research/protocols/dgr_p1_v1_2.md, sections
5.1, 5.2 and the dry-run weight check of 4.6):

    python -m work3.dgr_extrap extrapolate --init DIR --base DIR --alpha A --out DIR
        theta(alpha) = theta0 + alpha (theta1 - theta0) per tensor in float32, theta1 = INIT, theta0 = BASE0; INIT
        keeps lm_head apart from the embeddings while BASE0 ties them, so the theta0 of lm_head.weight is BASE0's
        embedding matrix; every other tensor must match by name and shape one to one. Saved in INIT's format: the
        same safetensors shards, index and non-weight files, every tensor in INIT's dtype.
    python -m work3.dgr_extrap selfcheck --init DIR --base DIR --scratch DIR
        5.2: alpha = 1 gives INIT tensor by tensor exactly and alpha = 0 gives BASE0 on the shared tensors exactly
        (both in memory for every tensor), and the alpha = 1 checkpoint written to disk reads back equal to INIT.
    python -m work3.dgr_extrap compare --a DIR --b DIR
        Name sets, shapes and exact equality of two checkpoints (the dry run's last step against INIT).

The formula is evaluated as theta0 + alpha d for alpha < 0.5 and theta1 - (1 - alpha) d otherwise (d = theta1 -
theta0): the same value up to rounding, and exact at both ends. The mapping and the formula are pure functions; the
tensor input and output need torch and safetensors (imported inside functions). Python 3.9 compatible.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"
BIN_INDEX_NAME = "pytorch_model.bin.index.json"
BIN_SINGLE_NAME = "pytorch_model.bin"
LM_HEAD, EMBED = "lm_head.weight", "model.embed_tokens.weight"
ALPHAS = (1.15, 1.30, 1.50)


class ExtrapError(ValueError):
    """The two checkpoints cannot be combined as the protocol requires (technical stop)."""


def value_at(theta0, theta1, alpha):
    """theta(alpha) for numbers or tensors, exact at alpha = 0 and alpha = 1."""
    difference = theta1 - theta0
    if alpha < 0.5:
        return theta0 + alpha * difference
    return theta1 - (1.0 - alpha) * difference


def plan(init_shapes, base_shapes, base_tied):
    """[(init name, base name)] pairing every INIT tensor with its theta0, and the list of problems (empty when the
    names and shapes correspond one to one, lm_head.weight taking the tied embedding when BASE0 ties them)."""
    pairs, problems, used = [], [], set()
    for name in sorted(init_shapes):
        if name in base_shapes:
            source = name
        elif name == LM_HEAD and base_tied and EMBED in base_shapes:
            source = EMBED
        else:
            problems.append({"problem": "missing_in_base", "name": name})
            continue
        if list(init_shapes[name]) != list(base_shapes[source]):
            problems.append({"problem": "shape", "name": name, "init": list(init_shapes[name]),
                             "base": list(base_shapes[source])})
            continue
        pairs.append((name, source))
        used.add(source)
    for name in sorted(set(base_shapes) - used):
        problems.append({"problem": "missing_in_init", "name": name})
    return pairs, problems


# ----------------------------------------------------------------------------- checkpoint access

def weight_map(directory):
    """{tensor name: shard file name} of a checkpoint: safetensors (sharded or single) first, else PyTorch .bin
    (only read, for the comparison of a checkpoint the trainer saved in that format)."""
    directory = Path(directory)
    for index_name in (INDEX_NAME, BIN_INDEX_NAME):
        if (directory / index_name).is_file():
            with open(directory / index_name, encoding="utf-8") as stream:
                return dict(json.load(stream)["weight_map"])
    if (directory / SINGLE_NAME).is_file():
        from safetensors import safe_open

        with safe_open(str(directory / SINGLE_NAME), framework="pt") as handle:
            return {name: SINGLE_NAME for name in handle.keys()}
    if (directory / BIN_SINGLE_NAME).is_file():
        return {name: BIN_SINGLE_NAME for name in _load_bin(directory / BIN_SINGLE_NAME)}
    raise ExtrapError(f"{directory}: no weights ({INDEX_NAME}, {SINGLE_NAME}, {BIN_INDEX_NAME} or {BIN_SINGLE_NAME})")


def _load_bin(path):
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # torch without weights_only
        return torch.load(str(path), map_location="cpu")


def shapes(directory, mapping=None):
    mapping = mapping if mapping is not None else weight_map(directory)
    found = {}
    for shard in sorted(set(mapping.values())):
        if shard.endswith(".bin"):
            for name, tensor in _load_bin(Path(directory) / shard).items():
                if mapping.get(name) == shard:
                    found[name] = list(tensor.shape)
            continue
        from safetensors import safe_open

        with safe_open(str(Path(directory) / shard), framework="pt") as handle:
            for name in handle.keys():
                if mapping.get(name) == shard:
                    found[name] = list(handle.get_slice(name).get_shape())
    return found


class Reader:
    """Reads tensors of a checkpoint shard by shard, keeping one shard open at a time."""

    def __init__(self, directory, mapping=None):
        self.directory = Path(directory)
        self.mapping = mapping if mapping is not None else weight_map(directory)
        self.shard, self.handle, self.context, self.loaded = None, None, None, None

    def get(self, name):
        shard = self.mapping[name]
        if shard != self.shard:
            self.close()
            if shard.endswith(".bin"):
                self.loaded = _load_bin(self.directory / shard)
            else:
                from safetensors import safe_open

                self.context = safe_open(str(self.directory / shard), framework="pt")
                self.handle = self.context.__enter__()
            self.shard = shard
        return self.loaded[name] if self.loaded is not None else self.handle.get_tensor(name)

    def close(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
        self.shard, self.handle, self.context, self.loaded = None, None, None, None


def _tied(directory):
    try:
        with open(Path(directory) / "config.json", encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError):
        return None
    return bool(config.get("tie_word_embeddings", False))


def prepare(init_dir, base_dir):
    init_map, base_map = weight_map(init_dir), weight_map(base_dir)
    init_shapes, base_shapes = shapes(init_dir, init_map), shapes(base_dir, base_map)
    base_tied = _tied(base_dir)
    pairs, problems = plan(init_shapes, base_shapes, bool(base_tied))
    # Section 5.1: INIT keeps lm_head apart from the embeddings. Check the tensors, not the
    # config flag: the factory INIT's config.json says tie_word_embeddings=true (the
    # Qwen2.5 download it was built from) while its checkpoint stores lm_head.weight and
    # model.embed_tokens.weight as two tensors. A checkpoint with only one of them is tied.
    if LM_HEAD not in init_shapes and EMBED in init_shapes and _tied(init_dir):
        problems.append({"problem": "init_ties_embeddings"})
    if problems:
        raise ExtrapError(json.dumps({"problems": problems[:20], "count": len(problems)}, ensure_ascii=True))
    return init_map, base_map, pairs, base_tied


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extrapolate(init_dir, base_dir, alpha, out_dir):
    """Write theta(alpha) in INIT's format to out_dir (created, must not exist). Returns a manifest."""
    import torch
    from safetensors.torch import save_file

    init_dir, base_dir, out_dir = Path(init_dir), Path(base_dir), Path(out_dir)
    if out_dir.exists():
        raise ExtrapError(f"{out_dir} exists")
    init_map, base_map, pairs, base_tied = prepare(init_dir, base_dir)
    if any(not shard.endswith(".safetensors") for shard in init_map.values()):
        raise ExtrapError(f"{init_dir}: extrapolation writes INIT's format and needs safetensors shards")
    source_of = dict(pairs)
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    weight_files = set(init_map.values())
    for item in sorted(init_dir.iterdir()):
        if item.is_file() and item.name not in weight_files:
            shutil.copy2(item, partial / item.name)
    init_reader, base_reader = Reader(init_dir, init_map), Reader(base_dir, base_map)
    nonfinite, shards = [], {}
    try:
        for shard in sorted(weight_files):
            tensors = {}
            for name in sorted(name for name, owner in init_map.items() if owner == shard):
                theta1 = init_reader.get(name)
                theta0 = base_reader.get(source_of[name])
                value = value_at(theta0.to(torch.float32), theta1.to(torch.float32), float(alpha)).to(theta1.dtype)
                if not bool(torch.isfinite(value).all()):
                    nonfinite.append(name)
                tensors[name] = value.contiguous()
            save_file(tensors, str(partial / shard), metadata={"format": "pt"})
            shards[shard] = sha256_file(partial / shard)
    finally:
        init_reader.close()
        base_reader.close()
    if nonfinite:
        raise ExtrapError(f"non-finite values in {nonfinite[:5]}")
    os.replace(partial, out_dir)
    return {"alpha": float(alpha), "tensors": len(pairs), "lm_head_from_embedding": source_of.get(LM_HEAD) == EMBED,
            "base_tied": base_tied, "shards": shards}


def compare(dir_a, dir_b):
    """Exact comparison by tensor name: names on one side only, shape and dtype differences, unequal tensors (when
    the dtypes differ, b is cast to a's dtype before comparing)."""
    import torch

    map_a, map_b = weight_map(dir_a), weight_map(dir_b)
    reader_a, reader_b = Reader(dir_a, map_a), Reader(dir_b, map_b)
    out = {"only_a": sorted(set(map_a) - set(map_b)), "only_b": sorted(set(map_b) - set(map_a)), "shape": [],
           "dtype": [], "unequal": [], "max_abs_diff": 0.0, "tensors": 0}
    try:
        for name in sorted(set(map_a) & set(map_b), key=lambda key: (map_a[key], key)):
            a, b = reader_a.get(name), reader_b.get(name)
            out["tensors"] += 1
            if list(a.shape) != list(b.shape):
                out["shape"].append(name)
                continue
            if a.dtype != b.dtype:
                out["dtype"].append([name, str(a.dtype), str(b.dtype)])
                b = b.to(a.dtype)
            if not torch.equal(a, b):
                out["unequal"].append(name)
                difference = float((a.to(torch.float32) - b.to(torch.float32)).abs().max().item())
                out["max_abs_diff"] = max(out["max_abs_diff"], difference)
    finally:
        reader_a.close()
        reader_b.close()
    out["equal"] = not (out["only_a"] or out["only_b"] or out["shape"] or out["unequal"])
    return out


def selfcheck(init_dir, base_dir, scratch):
    """Section 5.2. Returns {"pass": bool, ...}; the alpha = 1 copy written under scratch is removed afterwards."""
    import torch

    init_map, base_map, pairs, base_tied = prepare(init_dir, base_dir)
    init_reader, base_reader = Reader(init_dir, init_map), Reader(base_dir, base_map)
    one_bad, zero_bad = [], []
    try:
        for name, source in sorted(pairs, key=lambda pair: (init_map[pair[0]], pair[0])):
            theta1, theta0 = init_reader.get(name), base_reader.get(source)
            t1, t0 = theta1.to(torch.float32), theta0.to(torch.float32)
            if not torch.equal(value_at(t0, t1, 1.0).to(theta1.dtype), theta1):
                one_bad.append(name)
            at_zero = value_at(t0, t1, 0.0)
            if not torch.equal(at_zero, t0) or not torch.equal(at_zero.to(theta0.dtype), theta0):
                zero_bad.append(name)
    finally:
        init_reader.close()
        base_reader.close()
    target = Path(scratch) / "alpha_1.0"
    if target.exists():
        shutil.rmtree(target)
    written = extrapolate(init_dir, base_dir, 1.0, target)
    disk = compare(init_dir, target)
    files_equal = all(sha256_file(Path(init_dir) / item.name) == sha256_file(item)
                      for item in sorted(target.iterdir()) if item.name not in set(init_map.values()))
    shutil.rmtree(target)
    return {"pass": not one_bad and not zero_bad and disk["equal"] and files_equal, "tensors": len(pairs),
            "alpha1_unequal": one_bad[:20], "alpha0_unequal": zero_bad[:20], "disk": disk,
            "non_weight_files_equal": files_equal, "base_tied": base_tied, "written_shards": len(written["shards"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("extrapolate")
    one.add_argument("--init", required=True)
    one.add_argument("--base", required=True)
    one.add_argument("--alpha", type=float, required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--result", required=True)
    one = sub.add_parser("selfcheck")
    one.add_argument("--init", required=True)
    one.add_argument("--base", required=True)
    one.add_argument("--scratch", required=True)
    one.add_argument("--result", required=True)
    one = sub.add_parser("compare")
    one.add_argument("--a", required=True)
    one.add_argument("--b", required=True)
    one.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "extrapolate":
            result = extrapolate(args.init, args.base, args.alpha, args.out)
            ok = True
        elif args.command == "selfcheck":
            result = selfcheck(args.init, args.base, args.scratch)
            ok = result["pass"]
        else:
            result = compare(args.a, args.b)
            ok = result["equal"]
    except ExtrapError as error:
        result, ok = {"error": str(error)[:4000]}, False
    Path(args.result).write_text(json.dumps(result, ensure_ascii=True, indent=1, sort_keys=True) + "\n",
                                 encoding="ascii")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
