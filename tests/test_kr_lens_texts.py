"""kr_h1_v2.1: the fictional pool also avoids the words of the lensed question and answer texts; the self-check covers
the development set and the training table; the training source follows protocol 3.3; the RA arm and the optional
G-H1-1 arms are never skipped."""

import argparse
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr_fixtures import make_corpus  # noqa: E402

from work3 import kr_data, kr_run, kr_stages, kr_vocab, rspo_data  # noqa: E402
from work3.kr_lens import Lens, Vocab, sha256_hex, text_keys, world_seed  # noqa: E402


def stats_of(texts):
    stats = {}
    for text in texts:
        kr_vocab.count_text(text, stats)
    return stats


def build(extra=frozenset()):
    stats = stats_of(make_corpus())
    rows, fic, manifest = kr_vocab.build_from_stats(stats, 1, 0, None, extra)
    return stats, rows, fic, Vocab(rows, fic, void_prefix=manifest["void_prefix"])


def entry(stage, item, word):
    return {"stage": stage, "item": item, "question": f"Is {word.capitalize()} a place?",
            "golden": [word.capitalize(), "no"]}


class ExclusionTest(unittest.TestCase):
    def test_a_word_of_the_texts_that_is_in_the_pool_is_excluded_and_the_round_trip_then_passes(self):
        stats, rows, fic, vocab = build()
        word = fic[0]  # the first fictional word under the v2 rule
        items = [{"item": "triviaqa:1", "question": f"is {word.capitalize()} a name?", "golden": [word.capitalize()]}]
        lens_items = [entry("g2eval", "nq:2", word), entry("train", "hotpotqa:3", word)]
        before = kr_stages.lenscheck(vocab, items, [], lens_items=lens_items)
        self.assertEqual(before["roundtrip"], ["triviaqa:1", "g2eval:nq:2", "train:hotpotqa:3"])  # the defect of v2
        extra = kr_vocab.lens_words(items + lens_items)
        self.assertIn(word, extra)
        stats, rows2, fic2, vocab2 = build(frozenset(extra))
        self.assertEqual(rows2, rows)
        self.assertNotIn(word, fic2)
        self.assertEqual(len(fic2), len(rows2))
        self.assertFalse(set(fic2) & (set(stats) | extra))
        self.assertEqual(kr_stages.lenscheck(vocab2, items, [], lens_items=lens_items),
                         {"bijection": [], "render": [], "roundtrip": [], "identity": []})

    def test_the_two_words_of_the_failed_preflight_sit_in_the_pool(self):
        self.assertEqual(kr_vocab.unrank_fic(18_336_138), "marocko")
        self.assertEqual(kr_vocab.unrank_fic(50_114_171), "naplese")
        for word in ("marocko", "naplese"):
            self.assertTrue(kr_vocab.is_fic_shape(word))
        stats = stats_of(make_corpus())
        words = kr_vocab.make_fictional(2000, set(stats), {"marocko", "naplese"})
        self.assertEqual(len(words), 2000)
        self.assertFalse({"marocko", "naplese"} & set(words))

    def test_the_lensed_texts_are_taken_into_the_report(self):
        word = build()[2][0]
        report = {}
        extra = frozenset({word, "nowhere", "ma"})
        with tempfile.TemporaryDirectory() as directory:
            manifest = kr_vocab.build_stats(stats_of(make_corpus()), 1, 0, directory, extra, "ab" * 32)
            report = json.loads((Path(directory) / "vocab.json").read_text())
        for source in (manifest, report):
            self.assertEqual((source["lens_words"], source["lens_items_sha256"]), (3, "ab" * 32))
            self.assertEqual(source["lens_words_sha256"], sha256_hex("\n".join(sorted(extra))))
            self.assertEqual((source["e7"], source["x7"]), (2, 2))  # "nowhere" has the shape of a pool word too
        self.assertEqual(report["e7_words"], sorted([word, "nowhere"]))
        self.assertEqual(report["e7_words_total"], 2)
        self.assertEqual((report["capacity"]["e7"], report["capacity"]["x7"]), (2, 2))

    def test_capacity_stays_far_above_the_need_with_the_numbers_of_the_factory(self):
        with mock.patch.object(kr_vocab, "occupied_pool_words", side_effect=lambda words: set(words)):
            w = set(range(176_257))
            for e7 in (0, 100_000, 1_000_000):
                report = kr_vocab.capacity_report(1_390_006, w, set(range(176_257, 176_257 + e7)))
                self.assertTrue(report["ok"])
                self.assertEqual((report["w7"], report["e7"], report["x7"]), (176_257, e7, 176_257 + e7))
                self.assertGreaterEqual(report["free"] / report["need"], 42)
            self.assertEqual(kr_vocab.capacity_report(1_390_006, w)["free"], 59_823_743)
        self.assertGreater(kr_vocab.fic_capacity(), 59_000_000)

    def test_too_many_excluded_words_fail_with_the_numbers(self):
        with mock.patch.object(kr_vocab, "fic_capacity", return_value=50):
            taken = {kr_vocab.unrank_fic(index) for index in range(10)}
            extra = {kr_vocab.unrank_fic(index) for index in range(10, 20)}
            words = kr_vocab.make_fictional(30, taken, extra)  # exactly the 30 words that are left
            self.assertEqual(set(words), {kr_vocab.unrank_fic(index) for index in range(20, 50)})
            with self.assertRaises(kr_vocab.VocabError) as raised:
                kr_vocab.make_fictional(31, taken, extra)
            self.assertEqual(raised.exception.code, kr_vocab.FAIL_FIC_SPACE)
            self.assertIn("|X_7| = 20", str(raised.exception))
            self.assertIn("|W_7| = 10", str(raised.exception))
            self.assertIn("|E_7| = 10", str(raised.exception))
            overlap = taken | {kr_vocab.unrank_fic(index) for index in range(5, 15)}
            self.assertEqual(kr_vocab.capacity_report(1, taken, overlap)["e7"], 5)  # a word of W is not counted twice

    def test_the_sample_size_counts_the_excluded_words_too(self):
        stats = stats_of(make_corpus())
        v2_order = kr_vocab.make_fictional(500, set(stats))
        extra = set(v2_order[:300])  # the words the v2 sample would pick first
        words = kr_vocab.make_fictional(200, set(stats), extra)
        self.assertEqual((len(words), len(set(words))), (200, 200))
        self.assertFalse(set(words) & extra)
        self.assertFalse(set(words) & set(stats))

    def test_a_short_sample_is_an_error_not_a_short_list(self):
        with mock.patch.object(kr_vocab.random.Random, "sample", return_value=[0, 1, 2]):
            with self.assertRaises(kr_vocab.VocabError) as raised:
                kr_vocab.make_fictional(5, set())
        self.assertEqual(raised.exception.code, kr_vocab.FAIL_FIC_SAMPLE)

    def test_without_excluded_texts_the_list_is_the_one_of_v2(self):
        stats = stats_of(make_corpus())
        taken = set(stats) | {kr_vocab.unrank_fic(index) for index in range(40)}
        seed = int(sha256_hex(f"kr_h1_v1|{kr_vocab.FIC_SEED}|{kr_vocab.FIC_LENGTH}")[:16], 16)
        w7 = len(kr_vocab.occupied_pool_words(taken))
        expected = []
        for index in random.Random(seed).sample(range(kr_vocab.fic_capacity()), 500 + w7):
            word = kr_vocab.unrank_fic(index)
            if word not in taken:
                expected.append(word)
        expected = expected[:500]
        self.assertEqual(kr_vocab.make_fictional(500, taken), expected)
        self.assertEqual(kr_vocab.make_fictional(500, taken, frozenset()), expected)
        self.assertEqual(kr_vocab.make_fictional(500, taken, set()), expected)

    def test_both_word_takers_agree_on_unusual_texts(self):
        text = "Marocko NAPLESE MarocKo Kelvin x2y a_b café ÉCOLE Maße 1999 -- it's"
        stats = {}
        kr_vocab.count_text(text, stats)
        self.assertEqual(text_keys(text), set(stats))
        self.assertIn("marocko", text_keys(text))
        self.assertEqual({"marocko", "naplese"} & text_keys(text), {"marocko", "naplese"})
        self.assertNotIn("1999", text_keys(text))
        self.assertTrue(text_keys("a_b") == {"a", "b"})

    def test_names_and_the_void_prefix_do_not_depend_on_the_excluded_texts(self):
        stats = stats_of(make_corpus())
        plain = kr_vocab.build_from_stats(stats, 1, 0)
        extra = frozenset(plain[1][:5]) | {"nowhere", "bgq"}
        other = kr_vocab.build_from_stats(stats, 1, 0, None, extra)
        self.assertEqual(plain[0], other[0])
        self.assertEqual(plain[2]["void_prefix"], other[2]["void_prefix"])
        self.assertEqual(plain[2]["bin_sizes"], other[2]["bin_sizes"])
        self.assertNotEqual(plain[1], other[1])


class LensCheckTest(unittest.TestCase):
    def test_development_and_training_texts_are_checked_in_their_worlds(self):
        _, _, fic, vocab = build()
        word = fic[3]
        for stage in ("g2eval", "train"):
            found = kr_stages.lenscheck(vocab, [], [], lens_items=[entry(stage, "x:1", word)])
            self.assertEqual(found["roundtrip"], [f"{stage}:x:1"])  # only the fictional lens renames it back wrongly
        self.assertEqual(kr_stages.LENS_WORLDS, {"g2eval": 3, "train": 1})
        clean = kr_stages.lenscheck(vocab, [], [], lens_items=[entry("g1", "x:1", word)])
        self.assertEqual(clean["roundtrip"], [])  # the G-H1-1 rows are checked as items, not through this list
        ok = [entry("g2eval", "x:2", "nowhere"), entry("train", "x:3", "nowhere")]
        self.assertEqual(kr_stages.lenscheck(vocab, [], [], lens_items=ok)["roundtrip"], [])

    def test_a_collision_that_shows_in_a_later_world_only_is_found(self):
        _, _, fic, vocab = build()
        # a word is a problem in a world exactly when it is the image of some name, which holds in every world;
        # check that the three evaluation worlds are the ones of kr_eval
        item = {"stage": "g2eval", "item": "nq:9", "question": "q", "golden": ["a"]}
        seen = []
        real = Lens

        def spy(vocab, kind, *seed):
            seen.extend(seed)
            return real(vocab, kind, *seed)

        with mock.patch.object(kr_stages, "Lens", spy):
            kr_stages.lenscheck(vocab, [], [], seeds=0, lens_items=[item])
        for number in range(3):
            self.assertIn(world_seed("g2eval", "nq:9", number), seen)
        self.assertEqual(len([s for s in seen if s in {world_seed("g2eval", "nq:9", n) for n in range(3)}]), 6)

    def test_the_reason_code_follows_the_kind_of_problem(self):
        code = kr_stages.lens_failure_code
        self.assertEqual(code({"bijection": ["x"], "roundtrip": ["y"], "identity": []}), "LENS_BIJECTION_FAIL")
        self.assertEqual(code({"bijection": [], "roundtrip": ["y"], "identity": ["z"]}), "LENS_ROUNDTRIP_FAIL")
        self.assertEqual(code({"bijection": [], "roundtrip": [], "identity": ["z"]}), "IDENTITY_PARITY_FAIL")
        self.assertEqual(code({}), "STAGE_ERROR")

    def test_the_stage_reports_the_code_of_the_problem_in_lenscheck_json(self):
        class Exit5:
            def run(self, *args, **kwargs):
                return 5

        for problems, wanted in (({"bijection": [], "roundtrip": ["a"], "identity": []}, "LENS_ROUNDTRIP_FAIL"),
                                 ({"bijection": ["a"], "roundtrip": [], "identity": []}, "LENS_BIJECTION_FAIL"),
                                 ({"bijection": [], "roundtrip": [], "identity": ["a"]}, "IDENTITY_PARITY_FAIL"),
                                 ({"bijection": [], "render": ["a"], "roundtrip": ["b"], "identity": []},
                                  "LENS_RENDER_FAIL")):
            with tempfile.TemporaryDirectory() as directory:
                ctx = make_ctx(directory, Exit5())
                kr_run.write_atomic(ctx.path("lenscheck.json"), json.dumps({"ok": False, "problems": problems}))
                with self.assertRaises(kr_run.StageError) as raised:
                    kr_stages.stage_lenscheck(ctx, kr_run.SPECS["LENSCHECK"])
                self.assertEqual(raised.exception.code, wanted)
                self.assertTrue(raised.exception.selfcheck)


# ----------------------------------------------------------------------------- a run directory with real small files

SETS = [(name, split) for name, split in kr_data.G1_SETS] + [kr_data.BAMBOOGLE]


def flash_rows(name, count, extra_alias=None):
    out = []
    for i in range(count):
        golden = [f"Answer {i}"] + ([extra_alias] if extra_alias else [])
        out.append({"id": f"{name}-{i}", "question": f"{name} question {i} about Smith", "golden_answers": golden})
    return out


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))


def make_ctx(directory, executor, **inputs):
    root = Path(directory) / "kr-h1-t"
    for sub in ("stages", "logs", "vocab", "g1", "g2"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    base = {"run": "kr-h1-t", "head": "abc", "fingerprint": "f" * 64,
            "env": {"AP_PYTHON": "/ap/python", "DRZERO_PY": "/dz/python", "DRZERO_DIR": str(Path(directory) / "dz"),
                    "KR_CKPT_ROOT": str(Path(directory) / "ck"), "WIKI_RSI_ROOT": ""},
            "paths": {}, "template": {"train_batch_size": 10}}
    base.update(inputs)
    kr_run.write_atomic(root / "inputs.json", json.dumps(base))
    return kr_run.Ctx(root, argparse.Namespace(), executor=executor)


class InProcessExecutor:
    """Runs the two commands of VOCAB in this process, as the real ones would run in a child, and records them."""

    def __init__(self, root):
        self.root, self.calls, self.lens_items_before_build = Path(root), [], None

    def run(self, name, argv, env, cwd, log, hang=None, watch=(), timeout=None):
        self.calls.append(list(argv))
        with redirect_stdout(io.StringIO()):
            if "work3.kr_data" in argv:
                return kr_data.main(argv[argv.index("work3.kr_data") + 1:])
            if "work3.kr_vocab" in argv:
                self.lens_items_before_build = (self.root / "vocab" / "lens_items.jsonl").is_file()
                return kr_vocab.main(argv[argv.index("work3.kr_vocab") + 1:] + ["--workers", "2"])
        raise AssertionError(argv)


class VocabStageTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name)
        self.word = build()[2][0]  # a pool word that v2 would have used as a fictional name
        for name, split in SETS:
            write_jsonl(base / "data" / name / f"{split}.jsonl", flash_rows(
                name, 125 if name == "bamboogle" else 1200, self.word.capitalize() if name == "popqa" else None))
        for name in ("nq", "hotpotqa"):
            write_jsonl(base / "data" / name / "train.jsonl", flash_rows(name, 2000, self.word.capitalize()))
        corpus = base / "wiki.jsonl"
        corpus.write_text("".join(json.dumps({"id": i, "contents": text}) + "\n" for i, text in
                                  enumerate(make_corpus())), encoding="utf-8")
        self.paths = {"data_root": str(base / "data"), "corpus": str(corpus), "train_parquet": None}
        self.patch = mock.patch.object(rspo_data, "MIN_UNIQUE", 1500)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.directory.cleanup)

    def context(self, source="flashrag"):
        root = Path(self.directory.name) / "kr-h1-t"
        executor = InProcessExecutor(root)
        ctx = make_ctx(self.directory.name, executor, paths=self.paths)
        kr_run.write_atomic(ctx.path("s0.json"), json.dumps({"checks": {"train_rows": {"detail": {
            "train_source": source}}}}))
        return ctx, executor

    def test_the_samples_are_drawn_first_and_their_words_are_excluded(self):
        ctx, executor = self.context()
        result = kr_stages.stage_vocab(ctx, kr_run.SPECS["VOCAB"])
        self.assertIn("vocab/lens_items.jsonl", result["outputs"])
        self.assertTrue(executor.lens_items_before_build)
        first, second = executor.calls
        self.assertIn("lens-texts", first)
        self.assertEqual(second[second.index("--lens-items") + 1], str(ctx.path("vocab", "lens_items.jsonl")))
        rows = [json.loads(line) for line in ctx.path("vocab", "lens_items.jsonl").read_text().splitlines()]
        self.assertEqual({row["stage"] for row in rows}, {"g1", "g2eval", "train"})
        self.assertEqual([sum(row["stage"] == s for row in rows) for s in ("g1", "g2eval", "train")],
                         [3000, 3125, 3000])
        self.assertTrue(set(rows[0]) == {"stage", "item", "question", "golden"})
        record = ctx.inputs["lens_texts"]
        self.assertEqual((record["g1"]["n"], record["g2eval"]["n"], record["train"]["n"]), (3000, 3125, 3000))
        self.assertEqual(record["train"]["source"], "flashrag")
        digest = hashlib.sha256(ctx.path("vocab", "lens_items.jsonl").read_bytes()).hexdigest()
        self.assertEqual(record["items_sha256"], digest)
        saved = json.loads(ctx.path("inputs.json").read_text())
        self.assertEqual(saved["lens_texts"], record)
        # the same samples as a direct call of the frozen rules
        sets = [(name, kr_data.read_set(self.paths["data_root"], name, split)[0]) for name, split in kr_data.G1_SETS]
        direct = kr_data.sample_g1(sets)
        self.assertEqual(record["g1"]["keys_sha256"], kr_data.keys_sha256(direct))
        self.assertEqual(ctx.inputs["g1_sample"]["keys_sha256"], kr_data.keys_sha256(direct))
        # the colliding word is excluded, the vocabulary is the one of the corpus alone
        manifest = json.loads(ctx.path("vocab", "manifest.json").read_text())
        report = json.loads(ctx.path("vocab", "vocab.json").read_text())
        fic = ctx.path("vocab", "F.tsv").read_text().split()
        self.assertNotIn(self.word, fic)
        self.assertIn(self.word, report["e7_words"])
        self.assertEqual(manifest["lens_items_sha256"], digest)
        self.assertEqual(report["x7"], report["w7"] + report["e7"])
        self.assertEqual(manifest["n_keys"], len(kr_vocab.select_vocabulary(stats_of(make_corpus()))))
        vocab, _ = kr_vocab.load_vocab(ctx.path("vocab"))
        for entry_ in rows:
            self.assertFalse(set(fic) & kr_vocab.lens_words([entry_]), entry_["item"])
        # and the self-check of the three lists passes
        items = kr_data.read_items(ctx.path("g1", "items.jsonl"))
        self.assertEqual(kr_stages.lenscheck(vocab, items, [], lens_items=[
            row for row in rows if row["stage"] in kr_stages.LENS_WORLDS]),
            {"bijection": [], "render": [], "roundtrip": [], "identity": []})

    def test_a_training_source_other_than_the_one_of_s0_fails_the_stage(self):
        ctx, executor = self.context(source="parquet")
        with self.assertRaises(kr_run.StageError) as raised:
            kr_stages.stage_vocab(ctx, kr_run.SPECS["VOCAB"])
        self.assertEqual(raised.exception.code, "LENS_TEXTS_SOURCE")
        self.assertTrue(raised.exception.selfcheck)
        self.assertEqual(len(executor.calls), 1)  # nothing was built

    def test_prep_refuses_questions_that_differ_from_the_ones_whose_words_were_excluded(self):
        ctx, _ = self.context()
        kr_stages.stage_vocab(ctx, kr_run.SPECS["VOCAB"])
        run_dir = ctx.root
        script = Path(self.directory.name) / "iter1_solver.sh"
        script.write_text("batch=10\npython -m x data.train_batch_size=$batch\n")
        inputs = json.loads(ctx.path("inputs.json").read_text())
        inputs["template"] = {"script": str(script), "train_batch_size": 10}
        kr_run.write_atomic(ctx.path("g1", "lens.json"), json.dumps({"lens": "fic"}))
        template = {"data_source": "nq", "prompt": [{"role": "user", "content": "Question: Who?\n"}],
                    "reward_model": {"ground_truth": {"target": ["x"]}}, "extra_info": {}}
        rows = [dict(template, data_source=name) for name in ("nq", "hotpotqa")]

        def run(lens_texts):
            kr_run.write_atomic(ctx.path("inputs.json"), json.dumps({**inputs, "lens_texts": lens_texts}))
            with mock.patch.object(kr_data, "read_parquet_rows", return_value=rows), \
                    mock.patch.object(kr_data, "write_parquet_rows", side_effect=RuntimeError("guard passed")):
                return kr_data.command_tables(run_dir)

        good = json.loads(json.dumps(inputs["lens_texts"]))
        for part in ("train", "g2eval", "g1"):
            bad = json.loads(json.dumps(good))
            bad[part]["keys_sha256"] = "0" * 64
            with self.assertRaises(kr_data.DataError) as raised:
                run(bad)
            self.assertEqual(raised.exception.code, "LENS_TEXTS_MISMATCH", part)
        other_source = json.loads(json.dumps(good))
        other_source["train"]["source"] = "parquet"
        with self.assertRaises(kr_data.DataError) as raised:
            run(other_source)
        self.assertEqual(raised.exception.code, "LENS_TEXTS_MISMATCH")
        with self.assertRaisesRegex(RuntimeError, "guard passed"):
            run(good)


# ----------------------------------------------------------------------------- the training source (protocol 3.3)

class TrainSourceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        for name in rspo_data.DATASETS:
            write_jsonl(self.root / name / "train.jsonl", [
                {"id": f"{name}{i}", "question": f"flash {name} {i}", "golden_answers": ["x"]} for i in range(40)])
        self.parquet = self.root / "train.parquet"
        self.parquet.write_bytes(b"stand-in")
        self.stand_in = [{"data_source": name, "question": f"parquet {name} {i}", "golden_answers": ["x"]}
                         for name in rspo_data.DATASETS for i in range(60)]

    def resolve(self, parquet, rows=None, min_unique=30):
        with mock.patch.object(rspo_data, "_parquet_rows", lambda path: iter(self.stand_in if rows is None else rows)):
            return kr_data.resolve_kr_train(self.root, str(parquet) if parquet else None, min_unique)

    def test_the_search_r1_parquet_comes_first_when_it_holds_both_sets(self):
        found = self.resolve(self.parquet)
        self.assertEqual(found["source"], "parquet")
        self.assertEqual(len(found["rows"]["nq"]), 60)
        self.assertEqual(len(found["other"]["nq"]), 40)

    def test_the_flashrag_files_are_used_when_there_is_no_usable_parquet(self):
        for parquet in (None, self.root / "absent.parquet"):
            found = self.resolve(parquet)
            self.assertEqual(found["source"], "flashrag", parquet)
            self.assertEqual(len(found["rows"]["hotpotqa"]), 40)
        short = [row for row in self.stand_in if row["data_source"] == "nq"] + self.stand_in[:5]
        self.assertEqual(self.resolve(self.parquet, short)["source"], "flashrag")  # hotpotqa short in the parquet
        self.assertIsNone(self.resolve(self.parquet, short, min_unique=50)["source"])  # and flashrag short as well

    def test_the_default_rule_of_the_other_experiments_is_unchanged(self):
        with mock.patch.object(rspo_data, "_parquet_rows", lambda path: iter(self.stand_in)):
            both = rspo_data.resolve_train(self.root, [str(self.parquet)], min_unique=30)
            self.assertEqual(both["source"], "flashrag")
            self.assertEqual(rspo_data.resolve_train(self.root, [str(self.parquet)], 30, prefer="parquet")["source"],
                             "parquet")
            with self.assertRaises(ValueError):
                rspo_data.resolve_train(self.root, [], 30, prefer="other")

    def test_the_experiment_asks_for_the_parquet_in_every_place_that_resolves_a_source(self):
        self.assertEqual(kr_data.TRAIN_PREFER, "parquet")
        calls = []

        def spy(data_root, paths, min_unique=0, prefer="flashrag"):
            calls.append(prefer)
            return {"source": None, "rows": {"nq": [], "hotpotqa": []}, "stats": {}, "other": None}

        with mock.patch.object(rspo_data, "resolve_train", spy):
            kr_data.resolve_kr_train(self.root, None)
        self.assertEqual(calls, ["parquet"])
        source = Path(kr_data.__file__).read_text(encoding="utf-8")
        self.assertNotIn("resolve_train(", source.replace("rspo_data.resolve_train(", ""))


# ----------------------------------------------------------------------------- the arms that are never skipped

class Recorder:
    def __init__(self, effects=None):
        self.calls, self.effects = [], effects or {}

    def run(self, name, argv, env, cwd, log, hang=None, watch=(), timeout=None):
        self.calls.append([str(item) for item in argv])
        for key, effect in self.effects.items():
            if key in self.calls[-1]:
                return effect()
        return 0


class RaStageTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def context(self, smoke, table=True, hits=True, effects=None):
        ctx = make_ctx(self.directory.name, Recorder(effects))
        kr_run.write_atomic(ctx.path("g2", "smoke.json"), json.dumps({"grpo": "ok", "kr": "ok", "ra": smoke}))
        data = ctx.path("g2", "data")
        data.mkdir(parents=True)
        if table:
            (data / "ra.parquet").write_bytes(b"table")
        if hits:
            (data / "ra_hits.json").write_text("{}")
        return ctx

    def run_stage(self, ctx, training=None):
        trained = []

        def fake_training(ctx_, stage, arm, steps, smoke=False):
            trained.append((arm, steps, smoke))
            if training:
                training(ctx_, arm, steps, smoke)

        def fake_stage(arm, steps):
            return lambda ctx_, spec: fake_training(ctx_, "TRAIN_RA", arm, steps)

        with mock.patch.object(kr_stages, "run_training", fake_training), \
                mock.patch.object(kr_stages, "make_train_stage", fake_stage), \
                mock.patch.object(kr_stages, "make_eval_stage", lambda step, arms: (lambda c, s: trained.append(
                    ("eval", step, arms)))):
            try:
                return kr_stages.stage_train_ra(ctx, kr_run.SPECS["TRAIN_RA"]), trained
            finally:
                self.trained = trained

    def test_a_good_smoke_record_goes_straight_to_the_training_and_the_evaluation(self):
        ctx = self.context("ok")
        result, trained = self.run_stage(ctx)
        self.assertEqual(trained, [("ra", 50, False), ("ra", 100, False), ("eval", 100, ("ra",))])
        self.assertEqual(result["outputs"], ["g2/eval_done_100_ra.json"])
        self.assertFalse(ctx.path("g2", "ra_skipped.json").exists())

    def test_a_failed_smoke_record_is_done_again_and_a_working_one_lets_the_arm_run(self):
        ctx = self.context("failed: boom")

        def smoke_counts(ctx_, arm, steps, smoke):
            if smoke:
                kr_run.write_atomic(ctx_.path("g2", "ra_reward_log.jsonl"), json.dumps({"successes": 3}) + "\n")

        _, trained = self.run_stage(ctx, smoke_counts)
        self.assertEqual(trained[0], ("ra", 2, True))
        self.assertEqual(trained[1:], [("ra", 50, False), ("ra", 100, False), ("eval", 100, ("ra",))])
        self.assertEqual(json.loads(ctx.path("g2", "smoke.json").read_text())["ra"], "ok")

    def test_a_smoke_run_that_fails_again_fails_the_stage_and_writes_no_skip_file(self):
        ctx = self.context("failed: boom")

        def fails(ctx_, arm, steps, smoke):
            raise kr_run.StageError("STAGE_ERROR", "bad", retry=True, exit_code=1)

        with self.assertRaises(kr_run.StageError) as raised:
            self.run_stage(ctx, fails)
        self.assertEqual(raised.exception.code, "SMOKE_FAIL")
        self.assertTrue(raised.exception.retry)
        self.assertFalse(ctx.path("g2", "ra_skipped.json").exists())
        self.assertEqual(self.trained, [("ra", 2, True)])

    def test_a_memory_error_in_the_smoke_run_keeps_its_code_for_the_fallback_ladder(self):
        ctx = self.context("failed: boom")

        def memory(ctx_, arm, steps, smoke):
            raise kr_run.StageError("OOM", "memory", retry=True, exit_code=137)

        with self.assertRaises(kr_run.StageError) as raised:
            self.run_stage(ctx, memory)
        self.assertEqual(raised.exception.code, "OOM")

    def test_a_missing_tool_count_is_a_failure_that_is_not_retried(self):
        ctx = self.context("RA_TOOLCOUNT_UNAVAILABLE")
        with self.assertRaises(kr_run.StageError) as raised:
            self.run_stage(ctx)
        self.assertEqual(raised.exception.code, "RA_TOOLCOUNT_UNAVAILABLE")
        self.assertTrue(raised.exception.selfcheck)
        self.assertFalse(ctx.path("g2", "ra_skipped.json").exists())
        self.assertNotIn(("ra", 50, False), self.trained)

    def test_a_table_that_cannot_be_made_fails_the_stage(self):
        ctx = self.context("ok", table=False, hits=False)
        with self.assertRaises(kr_run.StageError) as raised:
            self.run_stage(ctx)
        self.assertEqual(raised.exception.code, "RA_TABLE_FAIL")
        calls = ctx.executor.calls
        self.assertTrue(any("ra-filter" in call for call in calls))  # the closed-book filter is redone first
        self.assertFalse(ctx.path("g2", "ra_skipped.json").exists())
        self.assertEqual(self.trained, [])

    def test_a_missing_table_is_made_again_from_the_hits_and_the_arm_then_runs(self):
        ctx = self.context("ok", table=False, hits=True)
        made = lambda: (ctx.path("g2", "data", "ra.parquet").write_bytes(b"t"), 0)[1]  # noqa: E731
        ctx.executor.effects["ra-table"] = made
        _, trained = self.run_stage(ctx)
        self.assertEqual(trained[0], ("ra", 50, False))
        self.assertEqual([call for call in ctx.executor.calls if "ra-filter" in call], [])  # the hits were there

    def test_the_optional_arms_record_every_agent_as_done_or_missing(self):
        ctx = make_ctx(self.directory.name, Recorder(), models={"qwen3_4b": "/m/q"})
        ran = []
        with mock.patch.object(kr_stages, "run_g1_units", lambda c, stage, agent, root, items, **kw: ran.append(agent)):
            kr_stages.stage_g1_optional(ctx, kr_run.SPECS["G1_OPTIONAL"])
        self.assertEqual(ran, ["A3"])
        self.assertEqual(json.loads(ctx.path("g1", "optional_done.json").read_text()),
                         {"A3": "done", "A4": "MISSING_MODEL"})
        ctx = make_ctx(Path(self.directory.name) / "b", Recorder(), models={"qwen3_4b": "/m/q", "A4": "/m/a4"})
        ran.clear()
        with mock.patch.object(kr_stages, "run_g1_units", lambda c, stage, agent, root, items, **kw: ran.append(agent)):
            kr_stages.stage_g1_optional(ctx, kr_run.SPECS["G1_OPTIONAL"])
        self.assertEqual(ran, ["A3", "A4"])
        self.assertEqual(json.loads(ctx.path("g1", "optional_done.json").read_text()), {"A3": "done", "A4": "done"})


class NoDeadlineTest(unittest.TestCase):
    def test_no_code_file_of_the_run_has_a_deadline_or_a_skip_for_time(self):
        root = Path(kr_stages.__file__).resolve().parents[1]
        for relative in kr_stages.CODE_FILES:
            text = (root / relative).read_text(encoding="utf-8", errors="replace").lower()
            self.assertNotIn("deadline", text, relative)
            self.assertNotIn("skipped_deadline", text, relative)
        run = (root / "work3" / "kr_run.py").read_text(encoding="utf-8")
        self.assertEqual(run.count("skip_stage("), 2)  # its definition and the one protocol skip
        self.assertIn('"SKIPPED_PROTOCOL"', run)
        guide = (root / "docs" / "factory" / "kr_h1.md").read_text(encoding="utf-8")
        self.assertNotIn("soft-deadline", guide)
        self.assertNotIn("SKIPPED_DEADLINE", guide)

    def test_the_code_fingerprint_covers_the_files_of_this_revision(self):
        self.assertIn("work3/kr_data.py", kr_stages.CODE_FILES)
        self.assertIn("work3/rspo_data.py", kr_stages.CODE_FILES)


if __name__ == "__main__":
    unittest.main()
