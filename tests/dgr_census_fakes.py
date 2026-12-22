"""Stand-ins for the census tests: a tokenizer that splits text like the policy's (a leading space belongs to the word
after it, punctuation runs stay together), a scripted policy and a small retrieval corpus."""

import re

PIECE = re.compile(r"</?|>| ?\w+|\s+| ?[^\w\s<>]+")
PAD, EOS = 0, 1


class FakeCodec:
    """Same calls as dgr_census_gpu.Codec."""

    def __init__(self):
        self.vocabulary, self.pieces = {}, ["<pad>", "<eos>"]

    def _id(self, piece):
        if piece not in self.vocabulary:
            self.vocabulary[piece] = len(self.pieces)
            self.pieces.append(piece)
        return self.vocabulary[piece]

    def strip_pad(self, ids):
        return [token for token in ids if token != PAD]

    def offsets(self, text):
        found = list(PIECE.finditer(text))
        return [self._id(match.group()) for match in found], [match.span() for match in found]

    def encode(self, text):
        return self.offsets(text)[0]

    def decode(self, ids):
        return "".join(self.pieces[token] for token in ids if token not in (PAD, EOS))

    def decode_raw(self, ids):
        return "".join(self.pieces[token] for token in ids)

    def chat(self, content):
        return f"[user]{content}[assistant]\n"


def corpus(query, special=None, size=50):
    """`size` passages of a query; special {rank: text} replaces passages."""
    special = special or {}
    return [(f"{query}-{rank}", special.get(rank, f'"Title {rank}"\nfiller passage number {rank}'), 1.0 - rank / 100)
            for rank in range(1, size + 1)]


PROMPT = ("Answer the given question. You can directly provide the answer inside <answer> and </answer>, without "
          "detailed illustrations. For example, <answer> Beijing </answer>. Question: {}\n")


def item(panel="ssub", row=0, source="nq", golds=("Paris",), question="where is it?"):
    return {"panel": panel, "row": row, "source": source, "content": PROMPT.format(question), "golds": list(golds),
            "index": row}


class Script:
    """A policy that writes the given turns; each output ends with the end-of-text token."""

    def __init__(self, codec, turns):
        self.codec, self.turns, self.contexts = codec, turns, []

    def __call__(self, episodes, turn):
        self.contexts.append([list(episode.context) for episode in episodes])
        return [self.codec.encode(self.turns[(episode.item["row"], episode.sample)][turn]) + [EOS]
                for episode in episodes]


def record(row, em, sample=-1, panel="ssub", source="nq", hits=(), seen=(), answer="x", searches=1, whole=None):
    """A trajectory record with one query."""
    return {"panel": panel, "row": row, "sample": sample, "source": source, "em": em, "answer": answer,
            "official": answer, "kinds": ["search", "answer"], "segments": [], "searches": searches, "capped": 0,
            "response_tokens": 10,
            "queries": [{"q": "q", "ids": [], "scores": [], "hits": list(hits), "seen": list(seen), "obs_tokens": 9,
                         "whole": list(hits if whole is None else whole),
                         "seen_whole": list(seen if whole is None else [r for r in seen if r in whole])}]}


class StableCodec(FakeCodec):
    """Token ids that do not depend on the process: the bytes of the piece."""

    def _id(self, piece):
        return int.from_bytes(b"\x01" + piece.encode("utf-8"), "big")

    def _piece(self, token):
        return {PAD: "<pad>", EOS: "<eos>"}.get(token) or token.to_bytes((token.bit_length() + 7) // 8, "big")[1:].decode()

    def decode(self, ids):
        return "".join(self._piece(token) for token in ids if token not in (PAD, EOS))

    def decode_raw(self, ids):
        return "".join(self._piece(token) for token in ids)
