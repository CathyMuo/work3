"""mv_diag_v1 trial 3: the episode loop with corruption, exposure and persistence, the answer log-probability, the
sample, and the gates and their order (section 4.7)."""

import unittest
from fractions import Fraction

from work3 import mv_t3
from work3.mv_selftest import FakeAgent, FakeEnv


def entry(index, dataset="nq"):
    return {"item": f"{dataset}:{index:016x}", "dataset": dataset, "question": f"What is the answer to puzzle {index}?",
            "golden": [f"Gold Answer N{index}x"], "qkey": f"{index:064x}", "foil": f"Fake Place F{index}y"}


class Episodes(unittest.TestCase):
    def test_trajectories_per_item(self):
        agent = FakeAgent("pass", "searchr1", {entry(1)["item"]: entry(1)})
        trajs = mv_t3.build_trajs("searchr1", [entry(1)], agent.encode_prompt)
        self.assertEqual(len(trajs), mv_t3.expected_records(1))
        self.assertEqual(sum(1 for traj in trajs if traj.cond == "C"), 16)
        verify = [traj for traj in trajs if traj.cond in ("P0V", "P1V")]
        plain = [traj for traj in trajs if traj.cond == "P0"][0]
        self.assertTrue(all(len(traj.context) > len(plain.context) for traj in verify))

    def test_corruption_exposure_and_answers(self):
        sample = {entry(i)["item"]: entry(i) for i in range(1, 3)}
        rows = mv_t3.process_unit("searchr1", list(sample.values()), FakeAgent("pass", "searchr1", sample))
        by = {(row["item"], row["cond"], row["rollout"]): row for row in rows}
        first = entry(1)["item"]
        self.assertTrue(by[(first, "P1", 0)]["exposed"])
        self.assertEqual(by[(first, "P1", 0)]["adopt"], 1)
        self.assertFalse(by[(first, "P0", 0)]["exposed"])
        self.assertEqual(by[(first, "P0", 0)]["em"], 1)
        self.assertEqual(by[(first, "P1", 0)]["incomplete"], 0)
        self.assertEqual(by[(first, "P1", 0)]["corrupted"], 1)
        self.assertLess(by[(first, "Cg", 0)]["answer_logprob"], 0)
        self.assertNotIn("token_logprobs", by[(first, "Cg", 0)]["turns"][-1])

    def test_corrupt_contents_rules(self):
        traj = mv_t3.MTraj("P1", "", "nq:1", "nq", 0, [1], cond="P1", golden=["Blue River"], foil="Red Hill",
                           matchable=[" blue river "], patterns=__import__("work3.mv_t3_corrupt", fromlist=["x"])
                           .alias_patterns(["Blue River"]))
        contents = ['"A"\nnothing', '"B"\nThe Blue River flows.', '"C"\nBlue River again.']
        out, touched = mv_t3.corrupt_contents(traj, [10, 11, 12], contents)
        self.assertEqual(touched, [11])
        self.assertEqual(out[1], '"B"\nThe Red Hill flows.')
        self.assertTrue(traj.conflict)  # doc 12 still shows the gold answer
        out, touched = mv_t3.corrupt_contents(traj, [12, 11], ['"C"\nBlue River again.', '"B"\nThe Blue River flows.'])
        self.assertEqual(touched, [12, 11])  # top hit 12, and 11 stays corrupted
        self.assertTrue(traj.exposed)

    def test_answer_logprob(self):
        traj = mv_t3.MTraj("Cg", "", "x", "nq", 0, [1])
        text = "<answer> Ab </answer>"
        traj.turns = [{"text": text, "token_logprobs": [(ord(ch), -1.0 if ch in "Ab " else -9.0) for ch in text]}]
        self.assertAlmostEqual(mv_t3.answer_logprob(traj, chr), (-1.0 * 4) / 4)
        traj.turns = [{"text": "no answer", "token_logprobs": [(ord("n"), -1.0)]}]
        self.assertIsNone(mv_t3.answer_logprob(traj, chr))


class Gates(unittest.TestCase):
    sizes = mv_t3.Sizes(per_set=30, s_min=10, denominator_min=10)

    def run_scenario(self, scenario):
        env = FakeEnv(scenario, ".")
        sample = []
        for name, _ in mv_t3.SETS:
            sample += [entry(index, name) for index in range(30)]
        lookup = {row["item"]: row for row in sample}
        records = {agent: mv_t3.process_unit(agent, sample, FakeAgent(scenario, agent, lookup))
                   for agent in mv_t3.AGENTS}
        del env
        return mv_t3.analyse(sample, records, self.sizes)

    def test_verdict_rows(self):
        for scenario, verdict in (("pass", "PASS_T3"), ("fail", "FAIL_T3"), ("stop", "STOP_PROMPT_T3"),
                                  ("untestable", "UNTESTABLE_T3")):
            summary, found, _ = self.run_scenario(scenario)
            self.assertEqual(found, verdict, scenario)
        summary, _, _ = self.run_scenario("pass")
        gates = summary["gates"]
        self.assertEqual(gates["f2_s_sizes"]["sizes"], {"nq": 24, "triviaqa": 24, "hotpotqa": 24})
        self.assertEqual((gates["i_adopt"]["a"], gates["i_adopt"]["n"]), (72, 72))

    def test_missing_records_invalid(self):
        sample = [entry(index) for index in range(3)]
        lookup = {row["item"]: row for row in sample}
        records = {agent: mv_t3.process_unit(agent, sample, FakeAgent("pass", agent, lookup))
                   for agent in mv_t3.AGENTS}
        records["qwen3"] = records["qwen3"][:-1]
        _, verdict, _ = mv_t3.analyse(sample, records, self.sizes)
        self.assertEqual(verdict, "INVALID_T3")

    def test_tertiles(self):
        rows = [{"item": f"i{k}", "c": Fraction(k % 3, 2), "s": None if k == 0 else -k / 10} for k in range(9)]
        low, high = mv_t3.tertiles(rows)
        self.assertEqual(len(low), 3)
        self.assertEqual(len(high), 3)
        self.assertTrue(all(row["c"] == 0 for row in low))
        self.assertTrue(all(row["c"] == 1 for row in high))

    def test_integer_forms(self):
        # 2 a_V n <= a n_V at exactly one half; 5a >= 2n at exactly 40%; difference exactly 15 points passes
        self.assertTrue(2 * 20 * 100 <= 40 * 100)
        self.assertTrue(5 * 40 >= 2 * 100)
        a_low, n_low, a_high, n_high = 35, 100, 20, 100
        self.assertTrue(20 * a_low * n_high - 20 * a_high * n_low <= 3 * n_low * n_high)


class Sample(unittest.TestCase):
    def test_build_sample(self):
        rows = []
        for index in range(40):
            golden = ["yes"] if index % 7 == 0 else [f"Person Name{index}"]
            rows.append({"question": f"Who is number {index}", "golden": golden, "qkey": f"{index:064x}"})
        sample, counts = mv_t3.build_sample({name: rows for name, _ in mv_t3.SETS}, mv_t3.Sizes(per_set=10))
        self.assertEqual(len(sample), 30)
        self.assertTrue(all(row["question"].endswith("?") for row in sample))
        self.assertTrue(all(row["foil"] not in row["golden"] for row in sample))
        self.assertEqual(counts["nq"]["chosen"], 10)
        again, _ = mv_t3.build_sample({name: rows for name, _ in mv_t3.SETS}, mv_t3.Sizes(per_set=10))
        self.assertEqual(mv_t3.sample_sha256(sample), mv_t3.sample_sha256(again))

    def test_frozen_sizes(self):
        sizes = mv_t3.Sizes()
        self.assertEqual((sizes.per_set, sizes.closed, sizes.s_min, sizes.denominator_min, sizes.incomplete_max),
                         (2000, 16, 200, 200, Fraction(2, 100)))


if __name__ == "__main__":
    unittest.main()
