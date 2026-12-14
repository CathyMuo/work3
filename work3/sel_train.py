"""sel_diag_v1 sections 2.12 and 2.13: the trainer side.

  prepare  (run under the Search-R1 interpreter) training and validation parquet files cloned from one row of the
           factory's training parquet: only the user message text and reward_model.ground_truth.target change
  stub     the empty retrieval server of the `nosearch` arm (level 1: an empty list per query; level 2: three
           "(no result)" documents per query)
and the pure helpers that adapt jia_diag.compose_overrides to one sel_diag_v1 launch.
"""

import argparse
import copy
import hashlib
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PROTOCOL = "sel_diag_v1.2"
START_KEYS = ("data.max_start_length",)
PROMPT_KEYS = ("data.max_prompt_length",)
CHS_START = 4096
CHS_PROMPT = 7168
NO_RESULT = "(no result)\n(no result)"


class SchemaError(ValueError):
    pass


# ----------------------------------------------------------------------------- overrides

def split_override(text):
    key, _, value = text.partition("=")
    return key, value


def current_value(overrides, name):
    for text in overrides:
        key, value = split_override(text)
        if key.lstrip("+") == name:
            return value
    return None


def as_int(value):
    try:
        return int(str(value).strip("'\""))
    except (TypeError, ValueError):
        return None


def chs_extras(plan, overrides):
    """(extra overrides, reasons) of the CHS episodes: at most 2 searches, room for the long episode prompts."""
    keys = set(plan["config_keys"]) | {split_override(text)[0].lstrip("+") for text in overrides}
    turns = sorted(key for key in keys if key == "max_turns" or key.endswith(".max_turns"))
    extras, reasons = {}, []
    if not turns:
        reasons.append("no max_turns key in the trainer config")
    for key in turns:
        extras[key] = "2"
    for names, floor in ((START_KEYS, CHS_START), (PROMPT_KEYS, CHS_PROMPT)):
        for key in names:
            if key in keys:
                value = as_int(current_value(overrides, key))
                if value is None or value < floor:
                    extras[key] = str(floor)
    return extras, reasons


def adapt_overrides(overrides, plan, *, seed, extras=None):
    """jia_diag.compose_overrides output with this protocol's project name, the launch's trainer seed on every seed
    key, and the extras (replaced in place when present, appended otherwise)."""
    replace = {key: str(seed) for key in plan["seed_keys"]}
    replace["trainer.project_name"] = PROTOCOL
    replace.update(extras or {})
    known = set(plan["config_keys"])
    result, seen = [], set()
    for text in overrides:
        key, value = split_override(text)
        name = key.lstrip("+")
        if name in replace:
            result.append(f"{key}={replace[name]}")
            seen.add(name)
        else:
            result.append(text)
    for name, value in replace.items():
        if name not in seen:
            result.append(f"{name}={value}" if name in known else f"++{name}={value}")
    return result


# ----------------------------------------------------------------------------- parquet rows

def clone_row(template, prompt, target, index):
    """The template row with the first user message replaced by `prompt` and the target by `target`."""
    row = copy.deepcopy(template)
    messages = row.get("prompt")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict) \
            or "content" not in messages[0]:
        raise SchemaError("the template row has no prompt list with a content field")
    user = next((message for message in messages if message.get("role") == "user"), None)
    if user is None:
        raise SchemaError("the template row has no user message")
    user["content"] = prompt
    reward = row.get("reward_model")
    if not isinstance(reward, dict) or not isinstance(reward.get("ground_truth"), dict) \
            or "target" not in reward["ground_truth"]:
        raise SchemaError("the template row has no reward_model.ground_truth.target")
    reward["ground_truth"]["target"] = list(target)
    extra = row.get("extra_info")
    if isinstance(extra, dict) and "index" in extra:
        extra["index"] = index
    return row


def ordered_rows(rows, seed, count, val_rows):
    """The rows in random.Random(seed) order, cycled to `count` training rows; validation = the first val_rows."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    if not order:
        raise SchemaError("no rows")
    train = [rows[order[index % len(order)]] for index in range(count)]
    val = [rows[order[index % len(order)]] for index in range(val_rows)]
    return train, val


def file_sha256(path):
    """v1.2: the SHA-256 of a written parquet file (section 4: train_inputs.json carries the parquet hashes)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(args.template)
    if table.num_rows < 1:
        raise SchemaError("the template parquet is empty")
    template = table.slice(0, 1).to_pylist()[0]
    items = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").split("\n") if line]
    built = [clone_row(template, item["prompt"], item["target"], index) for index, item in enumerate(items)]
    train, val = ordered_rows(built, args.seed, args.count, args.val_rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train, schema=table.schema), out / "train.parquet")
    pq.write_table(pa.Table.from_pylist(val, schema=table.schema), out / "val.parquet")
    result = {"rows": len(items), "train": len(train), "val": len(val), "columns": table.column_names,
              "seed": args.seed, "sha256": {name: file_sha256(out / name) for name in ("train.parquet", "val.parquet")}}
    Path(args.result).write_text(json.dumps(result), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- the empty retriever

def stub_documents(level, count, return_scores):
    if level == 1:
        return []
    docs = [{"id": "none", "contents": NO_RESULT} for _ in range(3)]
    return [{"document": doc, "score": 0.0} for doc in docs] if return_scores else docs


def stub_response(body, level):
    queries = body.get("queries") or []
    return {"result": [stub_documents(level, len(queries), bool(body.get("return_scores"))) for _ in queries]}


def make_handler(level):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = {}
            data = json.dumps(stub_response(body, level)).encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    return Handler


def stub(args):
    server = HTTPServer(("127.0.0.1", args.port), make_handler(args.level))
    server.serve_forever()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m work3.sel_train")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prepare")
    one.add_argument("--template", required=True)
    one.add_argument("--rows", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--count", type=int, required=True)
    one.add_argument("--val-rows", type=int, required=True)
    one.add_argument("--result", required=True)
    two = commands.add_parser("stub")
    two.add_argument("--port", type=int, required=True)
    two.add_argument("--level", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    try:
        return prepare(args) if args.command == "prepare" else stub(args)
    except SchemaError as error:
        print(json.dumps({"ok": False, "reason": "DATA_SCHEMA", "detail": str(error)}))
        return 5


if __name__ == "__main__":
    sys.exit(main())
