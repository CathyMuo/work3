"""The G0-C census: Search-R1's turn contract, visible and near evidence, group states and failure classes, the base
rates, the path check, the arithmetic of the bounds, the scoring positions, the self-teacher statistics and the
records rebuilt from a verl run. Expected numbers are worked out by hand in the comments."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # not "tests.": another package may own that name

from dgr_census_fakes import FakeCodec, Script, corpus, item, record
from work3 import dgr_census as dc
from work3 import dgr_stats
from work3.rspo_text import INVALID_MESSAGE, information_block, normalize_answer

SIX = dgr_stats.SOURCES6


def play(turns, golds=("Paris",), pools=None, codec=None, question="where is it?"):
    """One greedy episode; pools {query: {rank: text}}. Returns (record, script, codec)."""
    codec = codec or FakeCodec()
    script = Script(codec, {(0, dc.GREEDY): turns})
    episodes = [dc.Episode(item(golds=golds, question=question), dc.GREEDY, codec)]
    records = dc.run_episodes(episodes, script, lambda queries: [corpus(q, (pools or {}).get(q)) for q in queries])
    return records[0], script, codec


class Contract(unittest.TestCase):
    def test_cut(self):
        self.assertEqual(dc.cut_generated("a</search>b</search>"), "a</search>")
        self.assertEqual(dc.cut_generated("<answer>x</answer> <search>q</search> z"),
                         "<answer>x</answer> <search>q</search>")  # the search tag comes first in the rule
        self.assertEqual(dc.cut_generated("<answer>x</answer> more"), "<answer>x</answer>")
        self.assertEqual(dc.cut_generated("plain"), "plain")

    def test_observation_text_and_ranges(self):
        contents = ['"T1"\nbody one', '"T2"\nbody\ntwo', "no body"]
        text, spans = dc.observation(contents)
        self.assertEqual(text, information_block(contents))
        self.assertEqual([text[a:b] for a, b in spans], ['"T1") body one', '"T2") body\ntwo', "no body)"])
        text, spans = dc.observation(["T\nbody  ", "U\n  "])  # the block is stripped at its end only
        self.assertEqual(text, information_block(["T\nbody  ", "U\n  "]))
        self.assertEqual([text[a:b] for a, b in spans], ["T) body  ", "U)"])

    def test_search_then_answer(self):
        result, script, codec = play(["<think>a</think><search> q one </search>", "<answer> Paris </answer>"],
                                     pools={"q one": {2: '"Paris"\ncity'}})
        self.assertEqual((result["em"], result["answer"], result["official"]), (1, "Paris", "Paris"))
        self.assertEqual((result["kinds"], result["searches"]), (["search", "answer"], 1))
        self.assertEqual([flag for flag, _ in result["segments"]], [1, 0, 1])
        shown = [content for _, content, _ in corpus("q one", {2: '"Paris"\ncity'})[:3]]
        self.assertEqual(codec.decode(result["segments"][1][1]), information_block(shown))
        prompt = codec.encode(codec.chat(item()["content"]))
        self.assertEqual(script.contexts[0], [prompt])
        self.assertEqual(script.contexts[1], [prompt + result["segments"][0][1] + result["segments"][1][1]])
        self.assertEqual(result["response_tokens"], sum(len(ids) for _, ids in result["segments"]))

    def test_evaluation_row(self):
        """Section 2 of protocol v1.2: a greedy trajectory as the validation recorder of the official path writes a
        question."""
        result, _, codec = play(["<think>a</think><search> q one </search>", "<answer> Paris </answer>"],
                                pools={"q one": {2: '"Paris"\ncity'}})
        row = dc.evaluation_row(result, 7, 3, codec)
        self.assertEqual(row, {"pos": 7, "source": "nq", "index": 3, "score": 1.0, "em": 1, "answer": "Paris",
                               "searches": 1, "response_tokens": result["response_tokens"]})
        self.assertIsInstance(row["score"], float)
        self.assertEqual(dc.evaluation_row(result, 7, None, codec)["index"], 0)  # as verl's dataset numbers it
        wrong, _, codec = play(["<search> a </search>", "<search> b </search>", "<answer> " + "x" * 300 + " </answer>"])
        row = dc.evaluation_row(wrong, 0, 0, codec)
        self.assertEqual((row["em"], row["score"], row["searches"], len(row["answer"])), (0, 0.0, 2, 200))
        silent, _, codec = play(["<search> a </search>"] * 5 + ["no tags"])
        row = dc.evaluation_row(silent, 0, 0, codec)
        # the official recorder counts the tags of the text; the query of the last generation is never sent
        self.assertEqual((row["em"], row["answer"], row["searches"], silent["searches"]), (0, None, 5, 4))

    def test_text_after_the_first_search_tag_is_dropped(self):
        result, _, codec = play(["<search>q</search> <answer>Paris</answer>", "<answer>Rome</answer>"])
        self.assertEqual(codec.decode(result["segments"][0][1]), "<search>q</search>")
        self.assertEqual((result["em"], result["answer"]), (0, "Rome"))

    def test_answer_before_a_search_ends_the_trajectory(self):
        """The first element decides the action, while the text up to </search> stays in the response."""
        result, _, codec = play(["<answer>Paris</answer> text <search>q</search>"])
        self.assertEqual((result["kinds"], result["searches"], result["em"]), (["answer"], 0, 1))
        self.assertEqual(codec.decode(result["segments"][0][1]), "<answer>Paris</answer> text <search>q</search>")

    def test_invalid_turn(self):
        result, _, codec = play(["nothing", "<answer>Rome</answer>"])
        self.assertEqual(codec.decode(result["segments"][1][1]), INVALID_MESSAGE)
        self.assertEqual((result["kinds"], result["searches"]), (["invalid", "answer"], 0))

    def test_five_generations_at_most(self):
        """Four turns with searches, then one generation whose search is not executed."""
        result, script, _ = play(["<search>q</search>"] * 5)
        self.assertEqual((len(script.contexts), result["searches"], len(result["segments"])), (5, 4, 9))
        self.assertEqual(result["kinds"], ["search"] * 5)
        self.assertEqual((result["answer"], result["official"], result["em"]), (None, "Beijing", 0))

    def test_no_answer_is_judged_by_the_prompt(self):
        """Search-R1's rule on prompt plus response: without an answer the example of the prompt is extracted."""
        self.assertEqual(play(["<search>q</search>"] * 5, golds=("Beijing",))[0]["em"], 1)
        result, _, _ = play(["nothing"] * 5, golds=("and",))  # the invalid-action message holds a pair as well
        self.assertEqual((result["official"], result["em"], result["answer"]), ("and", 1, None))
        self.assertIsNone(dc.official_answer("<answer>one</answer>"))

    def test_observation_cut(self):
        """Tokens beyond 500 are neither shown nor visible as evidence."""
        filler = "word " * 600
        pools = {"q": {1: "T\n" + filler, 2: "U\nParis is here"}}
        result, _, codec = play(["<search>q</search>", "<answer>x</answer>"], pools=pools)
        query = result["queries"][0]
        self.assertEqual(len(result["segments"][1][1]), dc.MAX_OBS)
        self.assertGreater(query["obs_tokens"], dc.MAX_OBS)
        self.assertEqual((query["hits"], query["seen"]), ([2], []))
        self.assertFalse(dc.visible(result))
        self.assertTrue(dc.visible(result, "untruncated"))
        self.assertEqual(dc.evidence_class([result]), "MISS")  # rank 2 is not a near miss of 4.3

    def test_context_and_response_limits(self):
        long = "word " * 498
        pools = {"q": {1: "T\n" + "text " * 600}}
        question = "why " * 60
        result, script, codec = play([long + "<search>q</search>"] * 5, pools=pools, question=question)
        self.assertTrue(all(len(context[0]) <= dc.MAX_CONTEXT for context in script.contexts))
        self.assertEqual(len(script.contexts[4][0]), dc.MAX_CONTEXT)
        self.assertEqual(result["response_tokens"], dc.MAX_RESPONSE)
        self.assertGreater(result["capped"], 0)
        whole = codec.encode(codec.chat(item(question=question)["content"])) + [t for _, ids in result["segments"] for t in ids]
        self.assertEqual(script.contexts[2][0], whole[:len(script.contexts[2][0])])

    def test_seeds(self):
        self.assertEqual(dc.request_seed("ssub", 3, 1, 0), dc.request_seed("ssub", 3, 1, 0))
        self.assertEqual(len({dc.request_seed(p, r, s, t) for p in ("ssub", "trainp") for r in range(20)
                              for s in range(5) for t in range(5)}), 1000)

    def test_prompt_limit(self):
        with self.assertRaises(dc.CensusError):
            dc.Episode(dict(item(), content="word " * 4200), 0, FakeCodec())


class Evidence(unittest.TestCase):
    def test_normalisation_equals_search_r1(self):
        rng = random.Random(3)
        letters = "aAbtheTHEn .,-'\"()\u00e9\u4e2d\u0130\n\t0"
        for _ in range(3000):
            text = "".join(rng.choice(letters) for _ in range(rng.randrange(24)))
            self.assertEqual(dc.fast_normalize(text), normalize_answer(text), repr(text))

    def test_match(self):
        golds = dc.Golds(["The Beatles", "a", "U.S."])
        self.assertEqual(golds.plain, ["beatles", "us"])  # "a" is empty after the normalisation
        self.assertEqual(golds.match("beatles' records"), (True, True))
        self.assertEqual(golds.match("a famous house"), (True, False))  # "us" inside words only
        self.assertEqual(golds.match("nothing"), (False, False))
        self.assertEqual(dc.Golds(["no"]).match("north no south"), (True, False))
        self.assertEqual(dc.Golds(["the"]).match("anything"), (False, False))

    def test_pool_size_is_checked(self):
        with self.assertRaises(dc.CensusError):
            dc.describe_search("q", corpus("q", size=49), dc.Golds(["x"]), FakeCodec())

    def test_stored_pool(self):
        query, ids = dc.describe_search("q", corpus("q", {3: "Paris\nx", 4: "y\nParis", 50: "z\nparis!"}),
                                        dc.Golds(["Paris"]), FakeCodec())
        self.assertEqual((query["hits"], query["seen"], len(query["ids"]), len(query["scores"])),
                         ([3, 4, 50], [3], 50, 50))
        self.assertEqual((query["ids"][0], query["scores"][0], query["obs_tokens"]), ("q-1", 0.99, len(ids)))

    def test_classes(self):
        read, late, miss = record(1, 0, hits=(2, 9), seen=(2,)), record(1, 0, hits=(4,)), record(1, 0)
        edge = record(1, 0, hits=(3,))  # in the top three but cut off: neither visible nor at ranks 4 to 50
        self.assertEqual([dc.evidence_class([r]) for r in (read, late, miss, edge)], ["READ", "NEAR", "MISS", "MISS"])
        self.assertEqual(dc.evidence_class([edge], "untruncated"), "READ")
        self.assertEqual(dc.evidence_class([miss, late, read]), "READ")  # one visible trajectory is enough
        self.assertEqual(dc.evidence_class([miss, late, miss]), "NEAR")
        self.assertEqual(dc.evidence_class([record(1, 0, hits=(50,))]), "NEAR")
        self.assertEqual(dc.evidence_class([record(1, 0, hits=(2,), seen=(2,), whole=())], "whole_word"), "MISS")
        self.assertEqual(dc.evidence_class([dict(miss, queries=[], searches=0, answer=None)]), "MISS")

    def test_group_states(self):
        for scores, state in (((0,) * 5, "dead"), ((1,) * 5, "right"), ((0, 0, 1, 0, 0), "live")):
            self.assertEqual(dc.group_state([record(1, em, k) for k, em in enumerate(scores)]), state)


def group(row, scores, source="nq", panel="ssub", **evidence):
    return [record(row, em, k, panel, source, **evidence) for k, em in enumerate(scores)]


class Rates(unittest.TestCase):
    def test_base_rates(self):
        """nq: rows 0 dead READ, 1 dead NEAR, 2 live, 3 right. popqa: 10 dead MISS, 11 live."""
        groups = {0: group(0, (0,) * 5, seen=(1,), hits=(1,)), 1: group(1, (0,) * 5, hits=(7,)),
                  2: group(2, (1, 0, 0, 0, 0)), 3: group(3, (1,) * 5), 10: group(10, (0,) * 5, "popqa"),
                  11: group(11, (1, 1, 0, 0, 0), "popqa", searches=3)}
        greedy = {0: record(0, 0, seen=(1,), hits=(1,)), 1: record(1, 1), 2: record(2, 0, answer=None), 3: record(3, 1),
                  10: record(10, 1, source="popqa"), 11: record(11, 1, source="popqa")}
        out = dc.base_rates(groups, greedy)
        nq, popqa, mean = out["sources"]["nq"], out["sources"]["popqa"], out["equal_weight"]
        self.assertEqual((nq["dead"], nq["live"], nq["right"]), (50.0, 25.0, 25.0))
        self.assertEqual((nq["dead_READ"], nq["dead_NEAR"], nq["dead_MISS"]), (50.0, 50.0, 0.0))
        self.assertEqual((popqa["dead"], popqa["dead_MISS"], popqa["searches_mean"]), (50.0, 100.0, 2.0))
        self.assertEqual((nq["wrong_READ"], nq["wrong_MISS"], nq["greedy_em"], nq["greedy_no_answer"]),
                         (50.0, 50.0, 50.0, 25.0))
        self.assertIsNone(popqa["wrong_READ"])  # popqa has no wrong greedy answer
        self.assertEqual((mean["dead"], mean["dead_READ"], mean["wrong_READ"]), (50.0, 25.0, 50.0))
        self.assertEqual(nq["sample_em"], 100.0 * 6 / 20)
        self.assertEqual(list(dc.base_rates({1: group(1, (0,) * 5, "hotpotqa"), 2: group(2, (0,) * 5)})["sources"]),
                         ["nq", "hotpotqa"])

    def test_path_check(self):
        sources = {row: SIX[row % 6] for row in range(600)}
        base = {row: int(row % 3 == 0) for row in range(600)}
        self.assertTrue(dc.path_check(base, dict(base), sources)["consistent"])
        flipped = dict(base)
        for row in range(18):  # 18 of 600 = 3.0%; rows 0..17 hold 6 ones and 12 zeros: EM +6/600 = +1.0 point
            flipped[row] = 1 - base[row]
        out = dc.path_check(flipped, base, sources)
        self.assertEqual((out["flips"], out["phi"]), (18, 0.03))
        self.assertAlmostEqual(out["em_difference"], 1.0)
        self.assertEqual(out["consistent"], abs(out["em_difference"]) <= 1.0)
        flipped[18] = 1 - base[18]
        self.assertFalse(dc.path_check(flipped, base, sources)["consistent"])
        biased = {row: 1 if row in (1, 2, 4, 5, 7, 8, 10) else base[row] for row in base}  # 7 flips up: +1.17 points
        out = dc.path_check(biased, base, sources)
        self.assertEqual((out["flips"], out["consistent"]), (7, False))
        with self.assertRaises(dc.CensusError):
            dc.path_check({1: 1}, base, sources)


def ssub(spec):
    """Greedy trajectories with the same mix in each of the six sources: spec = {kind: count per source}."""
    kinds = {"right_seen": dict(em=1, seen=(1,), hits=(1,)), "right_blind": dict(em=1),
             "read": dict(em=0, seen=(1,), hits=(1,)), "near": dict(em=0, hits=(9,)), "miss": dict(em=0)}
    out, row = {}, 0
    for source in SIX:
        for kind, count in spec.items():
            for _ in range(count):
                out[row] = record(row, source=source, **kinds[kind])
                row += 1
    return out


class Bounds(unittest.TestCase):
    SPEC = {"right_seen": 6, "right_blind": 1, "read": 2, "near": 4, "miss": 7}  # 20 questions per source

    def test_arithmetic(self):
        greedy = ssub(self.SPEC)
        read = [row for row, value in greedy.items() if not value["em"] and value["queries"][0]["seen"]]
        ranks = {row: {"rank": 3 if k % 4 else 4, "rank_plain": None} for k, row in enumerate(read)}
        out = dc.bounds(greedy, ranks)
        # visible 8/20, right among them 6/20 -> a_vis 0.75; near 4/20 -> U_QTA 20 x 0.75 = 15
        # read 2/20; 12 trajectories, ranks 4,3,3,3,4,3,3,3,4,3,3,3 -> 9 within three -> rho 0.75, U_DGA 7.5
        for name, value in (("p_visible", 40.0), ("a_vis", 0.75), ("p_wrong_near", 20.0), ("U_QTA", 15.0),
                            ("p_wrong_read", 10.0), ("rho_conv", 0.75), ("U_DGA", 7.5)):
            self.assertAlmostEqual(out[name], value, msg=name)
        self.assertTrue(out["qta_ok"] and out["dga_ok"])
        none = dc.bounds(greedy, ranks, "rank_plain")  # never opened: counted, never converted
        self.assertEqual((none["rho_conv"], none["U_DGA"], none["dga_ok"]), (0.0, 0.0, False))
        with self.assertRaises(dc.CensusError):
            dc.bounds(greedy, {})

    def test_lines(self):
        """near 1/40 and a_vis 0.4 give exactly U_QTA = 1.0; one question less visible-right falls below."""
        greedy = ssub({"right_seen": 4, "read": 6, "near": 1, "miss": 29})
        ranks = {row: {"rank": 9} for row, value in greedy.items() if value["queries"][0]["seen"] and not value["em"]}
        out = dc.bounds(greedy, ranks)
        self.assertAlmostEqual(out["U_QTA"], 1.0)
        self.assertFalse(out["dga_ok"])
        greedy = ssub({"right_seen": 3, "read": 7, "near": 1, "miss": 29})
        ranks = {row: {"rank": 9} for row, value in greedy.items() if value["queries"][0]["seen"] and not value["em"]}
        self.assertFalse(dc.bounds(greedy, ranks)["qta_ok"])  # 2.5 x 0.3 = 0.75

    def test_equal_weight(self):
        """Unequal source sizes: every source counts one sixth."""
        greedy = ssub({"near": 1, "right_seen": 1})
        for row in range(100, 108):
            greedy[row] = record(row, 1, source="nq")
        out = dc.bounds(greedy, {})
        self.assertAlmostEqual(out["p_wrong_near"], (10.0 + 5 * 50.0) / 6)
        self.assertAlmostEqual(out["a_vis"], 1.0)
        with self.assertRaises(dc.CensusError):
            dc.bounds({0: record(0, 1)}, {})  # five sources missing

    def test_position_check(self):
        rows = {row: {"top_is_next": row != 0} for row in range(5)}
        self.assertEqual(dc.position_check(rows)["agreement"], 0.8)
        self.assertTrue(dc.position_check(rows)["ok"])
        self.assertFalse(dc.position_check({0: {"top_is_next": False}, 1: {"top_is_next": None}})["ok"])
        self.assertTrue(dc.position_check({})["ok"])


class Teacher(unittest.TestCase):
    def test_score(self):
        # e = 1.0, -5.0, 0.5 -> /2 clipped: 0.5, -1, 0.25 -> mean -0.08333
        self.assertAlmostEqual(dc.teacher_score([-1.0, -6.0, -0.5], [-2.0, -1.0, -1.0]), -0.25 / 3)
        for pair in (([], []), ([1.0], [1.0, 2.0])):
            with self.assertRaises(dc.CensusError):
                dc.teacher_score(*pair)

    def test_auc(self):
        self.assertEqual(dc.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(dc.auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(dc.auc([1, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(dc.auc([2, 5, 5], [1, 5]), 4 / 6)  # pairs: 1,0,1,.5,1,.5 = 4 of 6
        self.assertIsNone(dc.auc([], [1]))
        rng = random.Random(1)
        for _ in range(50):
            a, b = [rng.randrange(6) for _ in range(9)], [rng.randrange(6) for _ in range(7)]
            brute = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / 63
            self.assertAlmostEqual(dc.auc(a, b), brute)

    def test_validity(self):
        groups = {0: group(0, (0,) * 5, panel="trainp", seen=(1,), hits=(1,)),
                  1: group(1, (1,) * 5, panel="trainp"), 2: group(2, (0,) * 5, panel="trainp"),
                  3: group(3, (1, 0, 0, 0, 0), panel="trainp", seen=(1,), hits=(1,))}
        scores = {(0, k): -0.5 for k in range(4)}
        scores.update({(0, 4): 0.1, (2, 0): 0.9})
        scores.update({(1, k): 0.4 for k in range(5)})
        out = dc.teacher_validity(groups, scores)
        # right: five 0.4; wrong: four -0.5, one 0.1, one 0.9 -> AUC 5/6; READ dead: 4 of 5 below zero
        self.assertAlmostEqual(out["auc"], 5 / 6)
        self.assertEqual((out["read_dead_negative"], out["read_dead_wrong_n"], out["unscored"]), (0.8, 5, 9))
        self.assertFalse(out["ok"])
        scores[(2, 0)] = -0.9
        self.assertTrue(dc.teacher_validity(groups, scores)["ok"])
        self.assertEqual(out["s_right_deciles"], [0.4, 0.4, 0.4])
        self.assertEqual(dc.deciles(list(range(1, 11))), [1, 5, 9])

    def test_hints(self):
        gold, none = dc.hinted("Question: who?\n", ["Ann Lee", "Lee"])
        self.assertEqual(gold, "Question: who?\nHint: the correct answer is Ann Lee.\n")
        self.assertEqual(none, "Question: who?\nHint: none.\n")


class Positions(unittest.TestCase):
    def test_answer_span(self):
        codec = FakeCodec()
        first, last = "<answer> Rome </answer>", "so <answer> New York  </answer>"
        segments = [[1, codec.encode("<search>q</search>")], [0, codec.encode("<answer>no</answer>")],
                    [1, codec.encode(first + last)]]
        span = dc.answer_span(segments, codec)
        response = [token for _, ids in segments for token in ids]
        self.assertEqual(span["answer"], "New York")
        self.assertEqual(codec.decode(response[span["first"]:span["last"] + 1]), " New York")
        self.assertIsNone(dc.answer_span([[1, codec.encode("<answer>open")], [0, codec.encode(last)]], codec))
        self.assertIsNone(dc.answer_span([[1, codec.encode("<answer>  </answer>")]], codec)["first"])

    def test_answer_opening(self):
        codec = FakeCodec()
        prompt = codec.encode("prompt text")
        segments = [[1, codec.encode("<search>q</search>")], [0, codec.encode("observation")],
                    [1, codec.encode("<answer> Rome </answer>")]]
        found = dc.answer_opening(prompt, segments, codec)
        self.assertEqual(codec.decode(found["context"]), "prompt text<search>q</search>observation<answer>")
        self.assertEqual((found["space"], codec.decode([found["next"]])), (True, " Rome"))
        self.assertFalse(dc.answer_opening(prompt, [[1, codec.encode("<answer>Rome")]], codec)["space"])
        self.assertIsNone(dc.answer_opening(prompt, segments[:2], codec))
        self.assertIsNone(dc.answer_opening(prompt, [[1, codec.encode("<answer>")]], codec)["next"])

    def test_first_tokens(self):
        codec = FakeCodec()
        tokens = dc.first_tokens(["New York", "NYC", "New Jersey", " "], True, codec)
        self.assertEqual([codec.decode([token]) for token in tokens], [" New", " NYC"])
        self.assertEqual(codec.decode(dc.first_tokens(["New York"], False, codec)), "New")

    def test_telling(self):
        """The strict reading leaves out gold answers whose first token is a digit, the space before one, or an
        article."""
        self.assertEqual([gold for gold in ("Paris", "1998", " 12 March 1998", "The Beatles", "an apple", "A",
                                            "$5 million", "3D printing", "theatre", " ", "")
                          if dc.telling(gold)], ["Paris", "$5 million", "theatre"])


class FakeScorer:
    """Ranks: the position in `order`; log-probability of a token: -1, or -1 - penalty with the gold hint."""

    def __init__(self, codec, order, penalty):
        self.codec, self.order, self.penalty = codec, order, penalty

    def next_token(self, rows):
        order = [self.codec.encode(piece)[0] for piece in self.order]
        return [({token: order.index(token) + 1 if token in order else 99 for token in candidates}, order[:5])
                for _, candidates in rows]

    def logprobs(self, rows):
        out = []
        for ids, count in rows:
            hint = "the correct answer is" in self.codec.decode(ids)
            out.append([-1.0 - (self.penalty if hint else 0.0)] * count)
        return out


class Scoring(unittest.TestCase):
    def test_score_records(self):
        codec = FakeCodec()
        pools = {"q": {1: "T\nParis"}}
        search = lambda queries: [corpus(q, pools.get(q)) for q in queries]
        items = [item(row=0), item(row=1), item(panel="trainp", row=0)]
        script = Script(codec, {(0, -1): ["<search>q</search>", "<answer> Rome </answer>"],
                                (1, -1): ["<search>q</search>"] * 5,
                                (0, 0): ["<answer> New York </answer>"], (0, 1): ["<search>x</search>"] * 5})
        jobs = [(items[0], -1), (items[1], -1), (items[2], 0), (items[2], 1)]
        records = dc.run_episodes([dc.Episode(one, sample, codec) for one, sample in jobs], script, search)
        rows = dc.score_records(records, {(one["panel"], one["row"]): one for one in items}, codec,
                                FakeScorer(codec, [" Rome", "Paris", " Paris"], 3.0))
        first, second, teacher = rows
        self.assertEqual((first["rank"], first["rank_plain"], first["rank_any"], first["top_is_next"]),
                         (3, 2, 2, True))  # the trajectory writes a space, so " Paris" is the gold first token
        self.assertEqual(first["top"], [" Rome", "Paris", " Paris"])
        self.assertEqual((second["row"], second["rank"], second["top_is_next"]), (1, None, None))  # never answered
        self.assertEqual((teacher["tokens"], teacher["span_ok"], teacher["s"], teacher["e_mean"]),
                         (2, True, -1.0, -3.0))
        self.assertEqual(len(rows), 3)  # the TRAIN-P sample without an answer is not scored
        self.assertEqual(first["rank_strict"], 3)  # "Paris" tells: the strict reading is the main one here

    def test_strict_reading(self):
        """A wrong year where the passage shows the right one: the gold first token is within three (a number's
        first token says little), and the strict reading does not count it. A second gold that tells is counted."""
        codec = FakeCodec()
        search = lambda queries: [corpus(q, {1: "T\nIt opened in 1998 in Lyon."}) for q in queries]
        items = [item(row=0, golds=("1998",)), item(row=1, golds=("1998", "Lyon"))]
        script = Script(codec, {(row, -1): ["<search>q</search>", "<answer> 1997 </answer>"] for row in (0, 1)})
        records = dc.run_episodes([dc.Episode(one, -1, codec) for one in items], script, search)
        rows = dc.score_records(records, {(one["panel"], one["row"]): one for one in items}, codec,
                                FakeScorer(codec, [" 1997", " 1998", " Lyon"], 0.0))
        self.assertEqual([(row["rank"], row["rank_any"], row["rank_strict"]) for row in rows],
                         [(2, 2, None), (2, 2, 3)])
        greedy = ssub({"right_seen": 1})
        for row, source in enumerate(SIX):  # one wrong READ question per source, all with the first row's ranks
            greedy[1000 + row] = record(1000 + row, 0, source=source, hits=(1,), seen=(1,))
        ranks = {row: rows[0] for row in greedy if row >= 1000}
        self.assertEqual([dc.bounds(greedy, ranks, key)["rho_conv"] for key in ("rank", "rank_strict")], [1.0, 0.0])


class Rebuild(unittest.TestCase):
    def test_records_of_a_verl_run(self):
        """Token ids and mask runs, as the hook records them, give back the sampler's own record."""
        codec = FakeCodec()
        pools = {"q": {1: "T\nParis", 9: "U\nParis"}}
        search = lambda queries: [corpus(q, pools.get(q)) for q in queries]
        turns = [["<search>q</search>", "bad", "<search> r </search>", "<answer> Rome </answer>"],
                 ["<search>q</search>"] * 5]
        for own in turns:
            original, _, _ = play(own, pools=pools, codec=codec)
            ids = [token for _, part in original["segments"] for token in part]
            runs = [[flag, len(part)] for flag, part in original["segments"]]
            records, facts = dc.rebuild_records([(0, dc.GREEDY, ids, runs, original["em"])], [item()], codec, search)
            self.assertEqual(records[0], {key: value for key, value in original.items() if key != "capped"})
            self.assertEqual((facts["em_equal"], facts["observations_equal"]), (1, facts["queries"]))

    def test_runs_must_cover_the_response(self):
        with self.assertRaises(dc.CensusError):
            dc.split_runs([5, 6, 7], [[1, 2]])


class Report(unittest.TestCase):
    def data(self):
        records = [value for value in ssub(Bounds.SPEC).values()]
        for value in list(records):
            records += group(value["row"], (value["em"],) * 5, value["source"], hits=value["queries"][0]["hits"],
                             seen=value["queries"][0]["seen"])
        for row, source in enumerate(("nq", "hotpotqa") * 10):
            records += group(row, (row % 4 < 2,) * 5, source, "trainp", hits=(1,), seen=(1,))
        ranks = {row: {"rank": 1, "rank_plain": 1, "rank_any": 1, "rank_strict": None, "top_is_next": True}
                 for row, value in ssub(Bounds.SPEC).items() if value["queries"][0]["seen"] and not value["em"]}
        teacher = {(row, k): 0.5 if row % 4 < 2 else -0.5 for row in range(20) for k in range(5)}
        return records, ranks, teacher

    def test_analyse(self):
        records, ranks, teacher = self.data()
        out = dc.analyse(records, ranks, teacher, 0.25)
        self.assertEqual((out["bounds"]["rho_conv"], out["teacher"]["auc"]), (1.0, 1.0))
        self.assertEqual(out["premises"], {"F2_U_QTA": True, "F1_U_DGA": True, "F1_pi_dead_train": True,
                                           "F1_teacher": True, "F2": True, "F1": True})
        self.assertFalse(dc.analyse(records, ranks, teacher, 0.19)["premises"]["F1"])
        self.assertEqual(set(out["bounds_other_readings"]), {
            "first_token_rank_plain", "first_token_rank_any", "first_token_rank_strict", "untruncated", "whole_word"})
        strict = out["bounds_other_readings"]["first_token_rank_strict"]  # reported, the premise reads the main one
        self.assertEqual((strict["rho_conv"], strict["U_DGA"], strict["dga_ok"]), (0.0, 0.0, False))
        self.assertEqual(out["counts"]["trajectories"], 120 * 6 + 100)
        self.assertEqual(list(out["base_rates"]["trainp"]["sources"]), ["nq", "hotpotqa"])

    def test_question_rows(self):
        out = dc.question_rows(self.data()[0])
        self.assertEqual({len(out["ssub"][key]) for key in ("greedy_em", "wrong_class", "right_of_5", "dead_class")},
                         {120})
        self.assertEqual(out["ssub"]["wrong_class"][:20], "-" * 7 + "RR" + "NNNN" + "M" * 7)
        self.assertEqual(out["trainp"]["dead_class"][:4], "--RR")
        self.assertNotIn("greedy_em", out["trainp"])

    def test_incomplete_groups(self):
        records, ranks, teacher = self.data()
        with self.assertRaises(dc.CensusError):
            dc.analyse(records[:-1], ranks, teacher, 0.3)


if __name__ == "__main__":
    unittest.main()
