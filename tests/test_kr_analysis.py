import unittest
from fractions import Fraction

from work3 import kr_analysis as an

REPS = 400


def make_items(n_m, n_u, sets=("nq", "popqa")):
    items, tables = {}, {"R": {}, "C": {}, "F": {}}
    for kind, count, closed in (("m", n_m, [1, 1, 0]), ("u", n_u, [0, 0, 0])):
        for number in range(count):
            key = f"{sets[number % len(sets)]}:{kind}{number}"
            items[key] = {"dataset": sets[number % len(sets)], "name_answer": True}
            tables["C"][key] = list(closed)
    return items, tables


def fill(tables, items, d_m, d_u):
    """R sums 5 where the lens rows lose d (per item) correct rollouts; d_m / d_u are lists per item."""
    for kind, diffs in (("m", d_m), ("u", d_u)):
        keys = [key for key in items if f":{kind}" in key]
        for key, d in zip(keys, diffs):
            tables["R"][key] = [1] * 5
            tables["F"][key] = [1] * (5 - d) + [0] * d


class StudentTest(unittest.TestCase):
    def test_double_difference_is_exact_at_the_threshold(self):
        items, tables = make_items(100, 100)
        fill(tables, items, [1] * 30 + [0] * 70, [0] * 100)  # sum d_M - sum d_U = 30 -> D = 20 * 30 / 100 = 6
        side = an.student_side(items, tables, "F", reps=REPS)
        self.assertEqual(side["D"], Fraction(6))
        self.assertEqual((side["n_M"], side["n_U"]), (100, 100))
        fill(tables, items, [1] * 29 + [0] * 71, [0] * 100)
        self.assertEqual(an.student_side(items, tables, "F", reps=REPS)["D"], Fraction(29 * 20, 100))
        self.assertFalse(an.student_side(items, tables, "F", reps=REPS)["pass"])

    def test_a_clear_effect_passes_and_a_small_sample_does_not(self):
        items, tables = make_items(150, 150)
        fill(tables, items, [3] * 150, [0] * 150)
        side = an.student_side(items, tables, "F", reps=REPS)
        self.assertEqual(side["D"], Fraction(60))
        self.assertTrue(side["pass"])
        self.assertGreater(side["D_low"], 2)
        items, tables = make_items(99, 150)
        fill(tables, items, [3] * 99, [0] * 150)
        side = an.student_side(items, tables, "F", reps=REPS)
        self.assertFalse(side["pass"])
        self.assertFalse(side["enough"])

    def test_the_memorised_and_unknown_sets_follow_the_closed_book_counts(self):
        items = {k: {"dataset": "nq", "name_answer": True} for k in "abcd"}
        items["e"] = {"dataset": "nq", "name_answer": False}
        closed = {"a": [1, 1, 0], "b": [1, 1, 1], "c": [1, 0, 0], "d": [0, 0, 0], "e": [1, 1, 1]}
        self.assertEqual(an.memorised_sets(items, closed), (["a", "b"], ["d"]))

    def test_bootstrap_is_deterministic_for_a_seed_and_uses_the_protocol_percentiles(self):
        strata = {"nq": [0, 1, 0, 1, 1], "popqa": [1, 1, 0]}
        self.assertEqual(an.boot_sums(strata, 1000, 7), an.boot_sums(strata, 1000, 7))
        self.assertNotEqual(an.boot_sums(strata, 1000, 7), an.boot_sums(strata, 1000, 8))
        full = an.boot_sums(strata, an.BOOTSTRAP, an.SEED_G1)
        self.assertEqual(len(full), 10000)
        self.assertEqual(an.quantile_pair(full), (full[250], full[9749]))
        self.assertEqual(an.SEED_G1, 20261205)
        self.assertEqual(an.SEED_G2, 20261206)
        self.assertEqual(sorted(full), full)
        self.assertTrue(0 <= min(full) <= max(full) <= 8)  # a stratum keeps its size

    def test_lens_tax_gate_on_the_probe_items(self):
        items = {f"nq:{i}": {"dataset": "nq", "name_answer": True} for i in range(300)}
        closed = {key: [0, 0, 0] for key in items}
        tables = {"C": closed}
        same = {key: 1 for key in items}
        result = an.lens_tax(items, tables, same, same, "fic", reps=REPS)
        self.assertEqual((result["n_probe"], result["tau"], result["pass"]), (300, 0, True))
        few = {key: 1 for key in list(items)[:199]}
        self.assertFalse(an.lens_tax(items, tables, few, few, "fic", reps=REPS)["pass"])
        enough = {key: 1 for key in list(items)[:200]}
        self.assertTrue(an.lens_tax(items, tables, enough, enough, "fic", reps=REPS)["pass"])
        lens = dict(same)
        for key in list(items)[:9]:
            lens[key] = 0  # 9 / 300 = 3.0 points
        result = an.lens_tax(items, tables, same, lens, "fic", reps=REPS)
        self.assertEqual(result["tau"], Fraction(3))
        lens = dict(same)
        for key in list(items)[:10]:
            lens[key] = 0
        self.assertFalse(an.lens_tax(items, tables, same, lens, "fic", reps=REPS)["pass"])  # 3.33 > 3.0

    def test_reidentification_rate_and_the_minimum_of_correct_rollouts(self):
        items = {f"nq:{i}": {"dataset": "nq", "name_answer": True} for i in range(100)}
        plain = {key: [1, 0, 0] if number < 100 else [0, 0, 0] for number, key in enumerate(items)}
        # 100 correct of 300 rollouts; the lens condition has 25 of 300 real-name answers: rho = 0.25
        lens = {key: [1, 0, 0] if number < 25 else [0, 0, 0] for number, key in enumerate(items)}
        result = an.reidentification(items, plain, lens)
        self.assertEqual(result["rho"], Fraction(1, 4))
        self.assertTrue(result["pass"])
        lens = {key: [1, 0, 0] if number < 26 else [0, 0, 0] for number, key in enumerate(items)}
        self.assertFalse(an.reidentification(items, plain, lens)["pass"])
        plain = {key: [1, 0, 0] if number < 99 else [0, 0, 0] for number, key in enumerate(items)}
        self.assertFalse(an.reidentification(items, plain, {key: [0, 0, 0] for key in items})["pass"])

    def test_main_lens_choice(self):
        def stats(tau_f, pass_f, tau_s, pass_s, rho_f=True, rho_s=True):
            return {"fic": {"tax": {"pass": pass_f, "tau": Fraction(tau_f)}, "rho": {"pass": rho_f}},
                    "shuf": {"tax": {"pass": pass_s, "tau": Fraction(tau_s)}, "rho": {"pass": rho_s}}}

        self.assertIsNone(an.choose_lens(stats(1, False, 1, True, rho_s=False)))
        self.assertEqual(an.choose_lens(stats(2, True, 1, True)), "shuf")
        self.assertEqual(an.choose_lens(stats(1, True, 2, True)), "fic")
        self.assertEqual(an.choose_lens(stats(Fraction(11, 10), True, 1, True)), "shuf")  # differ by 0.1
        self.assertEqual(an.choose_lens(stats(Fraction(109, 100), True, 1, True)), "fic")  # differ by less than 0.1
        self.assertEqual(an.choose_lens(stats(5, False, 1, True)), "shuf")
        self.assertEqual(an.choose_lens(stats(1, True, 5, False)), "fic")


def teacher_tables(p_orig_negatives=2, sigma_ells=(-1, 0, 0, 0, 1), correct=3, n_items=100):
    student, teacher, ems = {}, {}, {}
    orig_ells = {0: -2, 1: -1, 2: 0, 3: 1, 4: 2}
    for item in range(n_items):
        for cond, ells in (("R", [orig_ells[r] for r in range(5)]), ("F", list(sigma_ells))):
            for rollout in range(5):
                key = (f"nq:{item}", cond, rollout)
                right = rollout < correct
                student[key] = {"q": [{"t": 1, "k": 1, "m": -1.0, "n": 3, "useful": True}], "g": [-10.0, 10]}
                teacher[key] = {"q": [{"t": 1, "k": 1, "m": -1.0 + ells[rollout], "n": 3, "useful": True}],
                                "g": [-8.0 if right else -12.0, 10]}
                ems[key] = int(right)
    return student, teacher, ems


class TeacherTest(unittest.TestCase):
    def test_teacher_side_gates(self):
        student, teacher, ems = teacher_tables()
        side = an.teacher_side(student, teacher, ems, "F")
        self.assertEqual((side["P_orig"], side["P_sigma"]), (Fraction(2, 5), Fraction(1, 5)))
        self.assertEqual(side["auroc"], Fraction(1))
        self.assertTrue(side["pass"])
        student, teacher, ems = teacher_tables(sigma_ells=(-2, -1, 0, 1, 2))  # P_sigma = P_orig
        self.assertFalse(an.teacher_side(student, teacher, ems, "F")["pass"])
        student, teacher, ems = teacher_tables(sigma_ells=(-1, -1, 0, 0, 1))  # 0.4 > 0.75 * 0.4
        self.assertFalse(an.teacher_side(student, teacher, ems, "F")["pass"])
        student, teacher, ems = teacher_tables(n_items=90)  # fewer than 200 useful queries per world
        self.assertFalse(an.teacher_side(student, teacher, ems, "F")["pass"])

    def test_teacher_side_needs_enough_correct_and_wrong_rounds(self):
        student, teacher, ems = teacher_tables(correct=4)  # wrong rounds: 100 < 200
        self.assertFalse(an.teacher_side(student, teacher, ems, "F")["enough"])


class VerdictTest(unittest.TestCase):
    def test_validity(self):
        good = {"unit_tests": True, "lenscheck": True, "identity_parity": True,
                "completion": {"A1": {"R": (15000, 15000), "C": (8911, 9000)}}, "format": {"A1": (9, 10)}}
        self.assertEqual(an.g1_validity(good), (True, []))
        bad = {**good, "completion": {"A1": {"R": (14849, 15000)}}}
        self.assertEqual(an.g1_validity(bad), (False, ["completion:A1:R"]))
        self.assertEqual(an.g1_validity({**good, "format": {"A1": (89, 100)}})[1], ["format:A1"])
        self.assertEqual(an.g1_validity({**good, "unit_tests": False})[1], ["unit_tests"])
        self.assertEqual(an.g1_validity({**good, "identity_parity": False})[1], ["identity_parity"])

    def test_g1_verdicts(self):
        cases = [((False, "fic", True, True), "G1_INCOMPLETE"), ((True, None, True, True), "G1_LENS_FAIL"),
                 ((True, "fic", True, True), "G1_PASS_BOTH"), ((True, "fic", True, False), "G1_PASS_STUDENT"),
                 ((True, "shuf", False, True), "G1_PASS_TEACHER"), ((True, "fic", False, False), "G1_NO_PHENOMENON")]
        for args, expected in cases:
            self.assertEqual(an.g1_verdict(*args), expected)
        self.assertEqual(set(an.G1_VERDICTS), {expected for _, expected in cases})
        self.assertFalse(an.g2_should_run("G1_LENS_FAIL"))
        self.assertFalse(an.g2_should_run("G1_INCOMPLETE"))
        self.assertTrue(an.g2_should_run("G1_NO_PHENOMENON"))

    def test_decision_table_row_by_row(self):
        table = [("G1_INCOMPLETE", "G2_NOT_RUN", "INCOMPLETE"), ("G1_LENS_FAIL", "G2_NOT_RUN", "H1_STOP_LENS"),
                 ("G1_PASS_STUDENT", "G2_FULL_PASS", "H1_GO_RL"), ("G1_PASS_BOTH", "G2_FULL_PASS", "H1_GO_RL_AND_OPD"),
                 ("G1_PASS_STUDENT", "G2_WEAK_PASS", "H1_WEAK_RL"), ("G1_PASS_BOTH", "G2_WEAK_PASS", "H1_WEAK_RL"),
                 ("G1_PASS_BOTH", "G2_FAIL", "H1_OPD_ONLY"), ("G1_PASS_STUDENT", "G2_FAIL", "H1_STOP_TRAINING"),
                 ("G1_PASS_TEACHER", "G2_FULL_PASS", "H1_OPD_ONLY"), ("G1_PASS_TEACHER", "G2_FAIL", "H1_OPD_ONLY"),
                 ("G1_NO_PHENOMENON", "G2_WEAK_PASS", "H1_STOP_NO_PHENOMENON"),
                 ("G1_NO_PHENOMENON", "G2_FAIL", "H1_STOP_NO_PHENOMENON"),
                 ("G1_PASS_STUDENT", "G2_INCOMPLETE", "PENDING"), ("G1_PASS_BOTH", "G2_INCOMPLETE", "PENDING")]
        for g1, g2, expected in table:
            self.assertEqual(an.decide(g1, g2), expected, (g1, g2))
            self.assertTrue(an.next_step(expected))
        self.assertEqual(set(an.NEXT_STEPS), {row[2] for row in table})


def readout(lens, real, macro=Fraction(0), popqa=Fraction(0), kr_rate=Fraction(1, 2), base_rate=Fraction(1, 2)):
    def diff(low_diff):
        return {"diff": low_diff[0], "low": low_diff[1]}

    return {"pairs": {"KR-GRPO": {"lens": diff(lens), "real": diff(real), "multihop_macro": macro, "popqa": popqa}},
            "arms": {"KR": {"rates": {"ungrounded_rate": kr_rate}}, "GRPO": {"rates": {"ungrounded_rate": base_rate}}}}


class G2Test(unittest.TestCase):
    def gates(self, **kw):
        return an.g2_gates(readout(**kw))

    def test_gate_a_lens_world(self):
        ok = (Fraction(5), Fraction(1, 100))
        self.assertTrue(self.gates(lens=ok, real=(Fraction(0), Fraction(0)))["a"])
        self.assertFalse(self.gates(lens=(Fraction(499, 100), Fraction(1)), real=(0, 0))["a"])
        self.assertFalse(self.gates(lens=(Fraction(9), Fraction(0)), real=(0, 0))["a"])  # lower bound must exceed 0

    def test_gate_b_real_world(self):
        lens = (Fraction(9), Fraction(1))
        self.assertTrue(self.gates(lens=lens, real=(Fraction(-1, 2), Fraction(-3, 2)))["b"])
        self.assertFalse(self.gates(lens=lens, real=(Fraction(-51, 100), Fraction(-1)))["b"])
        self.assertFalse(self.gates(lens=lens, real=(Fraction(0), Fraction(-151, 100)))["b"])

    def test_gate_c_needs_any_one_of_three(self):
        base = dict(lens=(Fraction(9), Fraction(1)), real=(Fraction(0), Fraction(0)))
        self.assertFalse(self.gates(**base)["c"])
        self.assertTrue(self.gates(macro=Fraction(3, 2), **base)["c"])
        self.assertFalse(self.gates(macro=Fraction(149, 100), **base)["c"])
        self.assertTrue(self.gates(popqa=Fraction(2), **base)["c"])
        self.assertTrue(self.gates(kr_rate=Fraction(7, 20), base_rate=Fraction(1, 2), **base)["c"])
        self.assertFalse(self.gates(kr_rate=Fraction(36, 100), base_rate=Fraction(1, 2), **base)["c"])

    def test_g2_verdicts_and_validity(self):
        full, weak, fail = ({"a": True, "b": True, "c": True}, {"a": True, "b": True, "c": False},
                            {"a": False, "b": True, "c": True})
        self.assertEqual(an.g2_verdict("G1_PASS_STUDENT", True, full, True), "G2_FULL_PASS")
        self.assertEqual(an.g2_verdict("G1_PASS_STUDENT", True, weak, True), "G2_WEAK_PASS")
        self.assertEqual(an.g2_verdict("G1_PASS_STUDENT", True, fail, True), "G2_FAIL")
        self.assertEqual(an.g2_verdict("G1_PASS_STUDENT", False, full, True), "G2_INCOMPLETE")
        self.assertEqual(an.g2_verdict("G1_PASS_STUDENT", True, full, False), "G2_INCOMPLETE")
        self.assertEqual(an.g2_verdict("G1_LENS_FAIL", True, full, True), "G2_NOT_RUN")
        self.assertEqual(set(an.G2_VERDICTS), {"G2_NOT_RUN", "G2_INCOMPLETE", "G2_FULL_PASS", "G2_WEAK_PASS",
                                               "G2_FAIL"})
        good = {"steps": {"GRPO": 100, "KR": 100}, "no_nan": True, "convert_ok": True, "tool_parity": True,
                "template_parity": True, "reward_parity": True, "config_diff": True,
                "completion": {"KR": {"real": (3125, 3125), "lens": (9375, 9375)}}}
        self.assertEqual(an.g2_validity(good), (True, []))
        self.assertEqual(an.g2_validity({**good, "steps": {"GRPO": 100, "KR": 90}})[1], ["steps:KR"])
        self.assertEqual(an.g2_validity({**good, "no_nan": False})[1], ["no_nan"])
        short = {**good, "completion": {"KR": {"real": (3093, 3125), "lens": (9375, 9375)}}}
        self.assertEqual(an.g2_validity(short)[1], ["completion:KR:real"])

    def test_paired_difference_is_exact_in_points_and_thirds(self):
        def rows(values, lens_values):
            out = []
            for number, (value, lens_value) in enumerate(zip(values, lens_values)):
                item, dataset = f"i{number}", ("nq", "popqa")[number % 2]
                out.append({"item": item, "dataset": dataset, "world": "real", "em": value})
                out += [{"item": item, "dataset": dataset, "world": "lens", "em": 1 if w < lens_value else 0}
                        for w in range(3)]
            return out

        kr, grpo = rows([1] * 140 + [0] * 60, [3] * 100 + [0] * 100), rows([1] * 100 + [0] * 100, [3] * 70 + [0] * 130)
        real = an.paired_difference(kr, grpo, "real", reps=REPS)
        self.assertEqual((real["n"], real["diff"]), (200, Fraction(100 * 40, 200)))
        lens = an.paired_difference(kr, grpo, "lens", reps=REPS)
        self.assertEqual(lens["diff"], Fraction(100 * 90, 600))  # thirds: 30 items x 3 / (3 * 200)... exact fraction
        self.assertLessEqual(lens["low"], lens["diff"])
        self.assertLessEqual(lens["diff"], lens["high"])

    def test_multihop_macro_and_rates(self):
        def row(item, dataset, em, **kw):
            return {"item": item, "dataset": dataset, "world": "real", "em": em, "answered": True, "ungrounded": False,
                    "n_tool": 1, "format_fail": False, **kw}

        sets = an.MULTIHOP
        a = [row(f"{d}{i}", d, 1 if i < 3 else 0) for d in sets for i in range(4)]
        b = [row(f"{d}{i}", d, 1 if i < 1 else 0) for d in sets for i in range(4)]
        self.assertEqual(an.macro_difference(a, b), Fraction(50))
        rates = an.episode_rates([row("x", "nq", 1, ungrounded=True), row("y", "nq", 0, n_tool=0),
                                  row("z", "nq", 0, answered=False, format_fail=True)])
        self.assertEqual(rates["ungrounded_rate"], Fraction(1, 2))
        self.assertEqual(rates["mean_tool_calls"], Fraction(2, 3))
        self.assertEqual(rates["format_failure_rate"], Fraction(1, 3))


if __name__ == "__main__":
    unittest.main()
