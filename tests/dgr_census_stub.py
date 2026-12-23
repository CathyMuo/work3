"""Census workers on stand-ins, started as real processes by the tests of dgr_run (python -m dgr_census_stub ...).
The policy looks at the row number: row % 10 in 0..3 answers right after seeing the answer, 4 and 5 answer wrong after
seeing it, 6 and 7 answer wrong with the answer at rank 9, 8 and 9 never answer."""

import json
import os
import sys
import time
from pathlib import Path

from dgr_census_fakes import EOS, StableCodec, corpus
from work3 import dgr_census as census
from work3 import dgr_census_gpu as gpu

CODEC = StableCodec()


def search(queries):
    pools = {"seen": {2: "T\nParis"}, "near": {9: "T\nParis"}, "blind": {}}
    return [corpus(query, pools[query.split()[0]]) for query in queries]


def turns(row):
    kind = row % 10
    query = "seen" if kind < 6 else "near" if kind < 8 else "blind"
    answer = "Paris" if kind < 4 else "Rome"
    return ["<search>" + query + " it</search>"] * (1 if kind < 8 else 5) + [f"<answer> {answer} </answer>"]


def generate(episodes, turn):
    return [CODEC.encode(turns(episode.item["row"])[turn]) + [EOS] for episode in episodes]


class Scorer:
    def next_token(self, rows):
        rome, paris = CODEC.encode(" Rome")[0], CODEC.encode(" Paris")[0]
        return [({token: 2 if token == paris else 50 for token in candidates}, [rome, paris])
                for _, candidates in rows]

    def logprobs(self, rows):
        """The gold hint raises the right answer and lowers the wrong one."""
        out = []
        for ids, count in rows:
            text = CODEC.decode(ids)
            hint, right = "the correct answer is" in text, text.rstrip("<").endswith("Paris")
            out.append([(-0.5 if right else -4.0) if hint else -1.0] * count)
        return out


def sample_phase(plan):
    items = gpu.load_items(plan["items"])
    return lambda chunk: census.run_episodes(
        [census.Episode(items[position], sample, CODEC) for position, sample in chunk["jobs"]], generate, search)


def evaluate_phase(plan):
    """As work3.dgr_census_gpu.evaluate_phase; CENSUS_STUB_OTHER names a run whose answers to rows 3 and 13 differ."""
    items = gpu.load_items(plan["items"])
    name = os.environ.get("CENSUS_STUB_OTHER")
    other = bool(name) and f"/{name}/" in plan["chunks_dir"]

    def work(chunk):
        records = census.run_episodes([census.Episode(items[position], sample, CODEC)
                                       for position, sample in chunk["jobs"]], generate, search)
        rows = [census.evaluation_row(record, position, items[position]["index"], CODEC)
                for (position, _), record in zip(chunk["jobs"], records)]
        return [dict(row, em=1 - row["em"], score=1.0 - row["score"]) if other and row["pos"] in (3, 13) else row
                for row in rows]
    return work


def replay_phase(plan):
    items, rows = gpu.load_items(plan["items"]), {}
    for path, key in ((plan["greedy"], "pos"), (plan["sampled"], "uid")):
        rows.update({row[:2]: row for row in gpu.recorded_responses(path, key)})
    return lambda chunk: census.rebuild_records([rows[tuple(job)] for job in chunk["jobs"]], items, CODEC, search)[0]


def score_phase(plan):
    items = {(item["panel"], item["row"]): item for item in gpu.load_items(plan["items"])}
    return lambda chunk: census.score_records(gpu.read_chunk(chunk["source"]), items, CODEC, Scorer())


def main():
    arguments = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    if sys.argv[1] == "parquet":
        items = gpu.load_items(arguments["--items"])
        print(json.dumps({"steps": -(-len(items) // gpu.VERL_BATCH)}))
        return 0
    if sys.argv[1] == "testset":  # the stand-in test file holds the questions themselves
        gpu.write_chunk(Path(arguments["--out"]), gpu.load_items(arguments["--test"]))
        return 0
    if os.environ.get("CENSUS_STUB_FAIL") and arguments["--rank"] == "1":
        print("engine out of memory")
        return 3
    if os.environ.get("CENSUS_STUB_HANG"):  # an engine that never comes up
        print("loading the engine", flush=True)
        time.sleep(600)
    code = gpu.worker(arguments["--plan"], int(arguments["--rank"]),
                      {"sample": sample_phase, "evaluate": evaluate_phase, "replay": replay_phase,
                       "score": score_phase}, lambda seconds: None)
    if os.environ.get("CENSUS_STUB_LINGER"):  # a worker that has done its chunks and does not exit
        time.sleep(600)
    return code


if __name__ == "__main__":
    sys.exit(main())
