"""Search tool of the training chain with the renaming lens (kr_h1_v2.2, section 3.2). The tool is a thin subclass of the
upstream search tool: `create` reads the row's lens (`kr_lens`, `kr_seed`), `execute` renames the queries back
(and sanitises them for the fictional lens), calls the upstream tool unchanged, and renames the passages of what it
returns. With lens "none" the upstream result is returned untouched.

The upstream class is named by the environment variable KR_UPSTREAM_TOOL as `module:Class` (default
`verl.tools.search_tool:SearchTool`); the vocabulary directory by KR_VOCAB_DIR. Frozen protocol:
research/protocols/kr_h1_v2.2.md (section 3.2).
"""

import importlib
import json
import os
from functools import lru_cache

from work3.kr_lens import Lens

DEFAULT_UPSTREAM = "verl.tools.search_tool:SearchTool"


def load_upstream(spec=None):
    module, _, name = (spec or os.environ.get("KR_UPSTREAM_TOOL") or DEFAULT_UPSTREAM).partition(":")
    return getattr(importlib.import_module(module), name)


@lru_cache(maxsize=1)
def shared_vocab(directory):
    from work3.kr_vocab import load_vocab

    return load_vocab(directory)[0]


def map_text(response, function):
    """Applies `function` to the text of an upstream tool response: a string, a tuple whose first item is the text, or
    an object with a `text` attribute. A JSON object with a string "result" has that string mapped."""
    if isinstance(response, tuple) and response:
        return (map_text(response[0], function), *response[1:])
    if isinstance(response, str):
        try:
            parsed = json.loads(response)
        except ValueError:
            return function(response)
        if isinstance(parsed, dict) and isinstance(parsed.get("result"), str):
            parsed["result"] = function(parsed["result"])
            return json.dumps(parsed)
        return function(response)
    if hasattr(response, "text") and isinstance(response.text, str):
        response.text = map_text(response.text, function)
    return response


def queries_of(parameters):
    value = parameters.get("query_list")
    return [value] if isinstance(value, str) else list(value or [])


def lens_query_parameters(lens, parameters):
    """The parameters the real retriever must see: every query un-renamed (and void-sanitised for "fic")."""
    if lens.kind == "none" or "query_list" not in parameters:
        return parameters
    return {**parameters, "query_list": [lens.unrename_query(query) for query in queries_of(parameters)]}


def make_tool_class(upstream):
    class LensSearchTool(upstream):
        """Upstream search tool plus the renaming lens of the row."""

        async def create(self, instance_id=None, **kwargs):
            create_kwargs = kwargs.get("create_kwargs", kwargs) or {}
            lens_name = create_kwargs.get("kr_lens", "none") or "none"
            seed = create_kwargs.get("kr_seed", "") or "0" * 16
            if not hasattr(self, "_kr_lenses"):
                self._kr_lenses = {}
            vocab = shared_vocab(os.environ["KR_VOCAB_DIR"]) if lens_name != "none" else None
            result = await super().create(instance_id, **kwargs)
            key = result[0] if isinstance(result, tuple) else (instance_id or result)
            self._kr_lenses[key] = Lens(vocab, lens_name, seed) if lens_name != "none" else None
            return result

        async def execute(self, instance_id, parameters, **kwargs):
            lens = getattr(self, "_kr_lenses", {}).get(instance_id)
            if lens is None:
                return await super().execute(instance_id, parameters, **kwargs)
            response = await super().execute(instance_id, lens_query_parameters(lens, parameters), **kwargs)
            return map_text(response, lens.rename)

        async def release(self, instance_id, **kwargs):
            getattr(self, "_kr_lenses", {}).pop(instance_id, None)
            return await super().release(instance_id, **kwargs)

    return LensSearchTool


def __getattr__(name):
    if name == "LensSearchTool":
        tool = make_tool_class(load_upstream())
        globals()["LensSearchTool"] = tool
        return tool
    raise AttributeError(name)


def parity_check(upstream_tool, lens_tool, queries, run):
    """Section 3.8, item 3: the lens-0 tool returns exactly the upstream bytes for the recorded queries.
    `run(tool, parameters)` executes one call and returns the response; returns the indices that differ."""
    bad = []
    for index, query in enumerate(queries):
        parameters = {"query_list": [query]}
        if run(upstream_tool, parameters) != run(lens_tool, parameters):
            bad.append(index)
    return bad
