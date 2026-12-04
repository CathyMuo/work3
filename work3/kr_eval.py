"""G-H1-2 evaluation of one checkpoint (kr_h1_v1, section 3.6): greedy episodes of the Dr. Zero solver on the development
set against a running SGLang server and the real retrieval service, with the renaming lens wrapped around the search
callback. Chunks of 250 questions per world are written atomically and skipped on resume.

    python -m work3.kr_eval run --run-dir DIR --arm KR --step 50 --gen-url URL --search-url URL --tokenizer DIR ...

Third-party libraries (httpx, transformers) are imported inside functions; the episode logic is `work3.p1_agent`.
Frozen protocol: research/protocols/kr_h1_v1.md (section 3.6).
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from work3 import p1_agent as agent
from work3.kr_g1 import CHUNK, chunks_of, read_unit, write_unit
from work3.kr_lens import Lens, world_seed
from work3.rspo_text import normalize_answer

WORLDS = (("real", 0), ("lens", 0), ("lens", 1), ("lens", 2))
STAGE = "g2eval"


def unit_name(world, index):
    kind, number = world
    return f"{kind}{number}" if kind == "lens" else "real"


def eval_dir(root, arm, step):
    return Path(root) / "g2" / "eval" / f"{arm}_step{step}"


def eval_unit_path(root, arm, step, world, index):
    return eval_dir(root, arm, step) / unit_name(world, index) / f"chunk-{index:03d}.jsonl"


def world_question(entry, vocab, kind, lens_kind, number):
    """(question text, gold aliases) of one item in one world; the real world keeps them as they are."""
    if kind == "real":
        return entry["question"], list(entry["golden"])
    lens = Lens(vocab, lens_kind, world_seed(STAGE, entry["item"], number))
    return lens.rename(entry["question"]), lens.rename_all(entry["golden"])


def lens_search(clients, lens):
    """The search callback of p1_agent with the lens wrapped around it: queries un-renamed, passages renamed, the
    result formatted by the upstream format function."""
    async def search(arguments):
        if lens is None or not isinstance(arguments, dict) or not isinstance(arguments.get("query_list"), list):
            return await clients.search(arguments)
        real = {**arguments, "query_list": [lens.unrename_query(query) for query in arguments["query_list"]]}
        content, passages = await clients.search(real)
        if passages is None:
            return content, None
        renamed = [[lens.rename(text) for text in block] for block in passages]
        return agent.format_results(renamed), renamed

    return search


def eval_row(entry, kind, number, ep, golden):
    """One evaluation row from a finished episode."""
    last = ep.messages[-1]["content"] if ep.messages else ""
    text = last if isinstance(last, str) else json.dumps(last)
    found = agent.re.findall(agent.ANSWER_PATTERN, text, agent.re.DOTALL)
    answer = found[-1].strip() if found else ""
    shown = [normalize_answer(passage) for blocks in ep.tool_results.values() for block in (blocks or [])
             for passage in block]
    norm = normalize_answer(answer)
    return {"item": entry["item"], "dataset": entry["dataset"], "world": kind, "index": number,
            "em": agent.em_check(agent.extract_pred(text), golden), "answered": bool(answer), "answer": answer,
            "n_tool": ep.new_tool_calls, "turns": ep.turns, "finish": ep.finish, "parse_errors": ep.parse_errors,
            "ungrounded": bool(norm) and not any(norm in passage for passage in shown),
            "format_fail": (not answer) or ep.parse_errors > 0}


async def run_chunk(items, world, vocab, lens_kind, template_rows, renderer, clients, concurrency, build_messages):
    kind, number = world
    gate = asyncio.Semaphore(concurrency)

    async def one(entry):
        question, golden = world_question(entry, vocab, kind, lens_kind, number)
        lens = None if kind == "real" else Lens(vocab, lens_kind, world_seed(STAGE, entry["item"], number))
        async with gate:
            ep = await agent.run_episode(build_messages(entry, question, golden), renderer, clients.generate,
                                         lens_search(clients, lens))
        return eval_row(entry, kind, number, ep, golden)

    return await asyncio.gather(*[one(entry) for entry in items])


class GreedyClients:
    """The P1 clients with greedy decoding for evaluation."""

    def __init__(self, gen_url, model_name, search_url, concurrency):
        from work3.p1_run import Clients

        class Greedy(Clients):
            async def generate(self, prompt, max_new):
                payload = {"model": self.model_name, "prompt": prompt, "max_tokens": max_new,
                           "presence_penalty": 0.0, "frequency_penalty": 0.0, "temperature": 0.0, "top_p": 1.0,
                           "stream": False}
                for attempt in range(5):
                    try:
                        reply = await self.client.post(self.gen_url, json=payload)
                        choice = reply.json()["choices"][0]
                        return choice["text"], str(choice.get("finish_reason") or "stop")
                    except Exception:  # noqa: BLE001 - retried, then raised
                        if attempt == 4:
                            raise
                        await asyncio.sleep(2 ** attempt)

        self.inner = Greedy(gen_url, model_name, search_url, concurrency)
        self.generate, self.search = self.inner.generate, self.inner.search

    async def close(self):
        await self.inner.client.aclose()


def pending(root, arm, step, n_items):
    count = -(-n_items // CHUNK)
    return [(world, index) for world in WORLDS for index in range(count)
            if not eval_unit_path(root, arm, step, world, index).is_file()]


async def run_all(args, items, vocab, build_messages):
    from transformers import AutoTokenizer

    tools, _ = agent.upstream_tool_schemas(args.tool_config)
    renderer = agent.Renderer(AutoTokenizer.from_pretrained(args.tokenizer), tools)
    clients = GreedyClients(args.gen_url, args.model_name, args.search_url, args.concurrency)
    chunks = chunks_of(items)
    try:
        for world, index in pending(args.run_dir, args.arm, args.step, len(items)):
            rows = await run_chunk(chunks[index], world, vocab, args.lens, None, renderer, clients, args.concurrency,
                                   build_messages)
            write_unit(eval_unit_path(args.run_dir, args.arm, args.step, world, index), rows)
            print(f"[kr_eval] {args.arm} step{args.step} {unit_name(world, index)} chunk {index} done", flush=True)
    finally:
        await clients.close()


def load_rows(root, arm, step):
    """Every evaluation row of a checkpoint, in file order; the world label of the lens worlds is "lens"."""
    rows = []
    base = eval_dir(root, arm, step)
    for path in sorted(base.glob("*/chunk-*.jsonl")) if base.is_dir() else []:
        rows += read_unit(path)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    for name in ("run-dir", "arm", "gen-url", "search-url", "tokenizer", "lens", "items", "vocab", "templates"):
        one.add_argument(f"--{name}", required=True)
    one.add_argument("--step", type=int, required=True)
    one.add_argument("--model-name", default="kr-solver")
    one.add_argument("--tool-config")
    one.add_argument("--concurrency", type=int, default=256)
    args = parser.parse_args(argv)
    from work3.kr_data import build_row, read_items
    from work3.kr_vocab import load_vocab

    items = read_items(args.items)
    vocab, _ = load_vocab(args.vocab)
    templates = json.loads(Path(args.templates).read_text(encoding="utf-8"))

    def build_messages(entry, question, golden):
        template = templates.get(entry["dataset"]) or templates["nq"]
        prompt = build_row(template, question, golden)["prompt"]
        return [agent.message(str(m["role"]), str(m["content"])) for m in prompt]

    asyncio.run(run_all(args, items, vocab, build_messages))
    return 0


if __name__ == "__main__":
    sys.exit(main())
