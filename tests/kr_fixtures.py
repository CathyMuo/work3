"""Shared stand-ins of the kr_h1_v2 tests: a small corpus, the vocabulary built from it and a toy retriever."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from work3 import kr_vocab  # noqa: E402

NAMES = ["Ng", "Wu", "Smith", "Jones", "Brown", "Taylor", "Wilson", "Moore", "McDonald", "Anderson",
         "Thompson", "Richardson", "Washington", "Montgomery", "Fitzgerald", "Christopherson", "Livingston",
         "Henderson", "Alexander", "Cunningham", "Bartholomew", "Rutherford", "Hargreaves", "Pemberton",
         "Featherstonehaugh", "Winchester", "Eastwood", "Northcott", "Ashworth", "Kingsley", "Lancaster", "Blackwood", "Holloway"]
COMMON = ["the", "famous", "lived", "town", "then", "left", "and", "was", "born", "city", "river", "film"]


def make_corpus():
    """Passages in the wiki-18 layout ("Title" line, then text); every name occurs five times in the middle of
    sentences, always capitalised, plus a few sentence-initial and lower-case uses of ordinary words."""
    passages = []
    for number, name in enumerate(NAMES):
        for repeat in range(5):
            passages.append(f'"Title {number} {repeat}"\nThe famous {name} lived in the town. Then {name} left the '
                            f"city and the river was quiet. A film about {name} was born in 19{repeat}0.")
    passages.append('"Sentence"\nSmith is initial here. Iowa and Rome are not enough.\nSmith started a line.')
    return passages


def make_vocab(min_bucket=100):
    from work3.kr_lens import Vocab

    stats = {}
    for text in make_corpus():
        kr_vocab.count_text(text, stats)
    rows, fic, manifest = kr_vocab.build_from_stats(stats, len(make_corpus()), 0)
    return Vocab(rows, fic, void_prefix=manifest["void_prefix"], min_bucket=min_bucket), rows, stats


def toy_retriever(passages):
    """retrieve(queries) -> {query: (pool, tie)}: documents ranked by the number of shared lower-cased words."""
    def retrieve(queries):
        out = {}
        for query in queries:
            words = set(query.casefold().split())
            scored = sorted(((doc, float(len(words & set(text.casefold().split()))))
                             for doc, text in enumerate(passages)), key=lambda pair: (-pair[1], pair[0]))
            out[query] = (scored[:50], False)
        return out

    return retrieve


def whitespace_encode(text):
    return text.split()
