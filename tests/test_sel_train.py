"""sel_diag_v1 sections 2.12-2.13: trainer helpers (sel_train)."""

import io
import json
import unittest

from work3 import sel_train

PLAN = {"seed_keys": ["actor_rollout_ref.actor.seed"], "config_keys": ["max_turns", "data.max_start_length",
                                                                         "data.max_prompt_length",
                                                                         "actor_rollout_ref.actor.seed"]}


class Overrides(unittest.TestCase):
    def test_chs_extras(self):
        extras, reasons = sel_train.chs_extras(PLAN, ["max_turns=4", "data.max_start_length=2048",
                                                      "data.max_prompt_length=8192"])
        self.assertEqual(reasons, [])
        self.assertEqual(extras, {"max_turns": "2", "data.max_start_length": "4096"})
        _extras, reasons = sel_train.chs_extras({"config_keys": []}, [])
        self.assertTrue(reasons)

    def test_adapt_overrides(self):
        found = sel_train.adapt_overrides(["trainer.project_name=jia_test_v2", "actor_rollout_ref.actor.seed=1",
                                           "max_turns=4"], PLAN, seed=77,
                                          extras={"max_turns": "2", "new.key": "x"})
        self.assertEqual(found, ["trainer.project_name=sel_diag_v1.1", "actor_rollout_ref.actor.seed=77",
                                 "max_turns=2", "++new.key=x"])


class Rows(unittest.TestCase):
    TEMPLATE = {"data_source": "nq", "prompt": [{"role": "user", "content": "old"}], "ability": "fact-reasoning",
                "reward_model": {"style": "rule", "ground_truth": {"target": ["old"]}},
                "extra_info": {"split": "train", "index": 3}}

    def test_clone_row(self):
        row = sel_train.clone_row(self.TEMPLATE, "new prompt", ["Paris"], 9)
        self.assertEqual(row["prompt"][0]["content"], "new prompt")
        self.assertEqual(row["reward_model"]["ground_truth"]["target"], ["Paris"])
        self.assertEqual(row["extra_info"]["index"], 9)
        self.assertEqual(self.TEMPLATE["prompt"][0]["content"], "old")  # the template is not changed
        with self.assertRaises(sel_train.SchemaError):
            sel_train.clone_row({"prompt": "flat"}, "x", ["y"], 0)

    def test_ordered_rows_cycle(self):
        train, val = sel_train.ordered_rows(["a", "b", "c"], 5, 7, 2)
        self.assertEqual(len(train), 7)
        self.assertEqual(train[:3], train[3:6])
        self.assertEqual(val, train[:2])
        self.assertEqual(sel_train.ordered_rows(["a", "b", "c"], 5, 7, 2), (train, val))


class Stub(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(sel_train.stub_response({"queries": ["a", "b"]}, 1), {"result": [[], []]})
        two = sel_train.stub_response({"queries": ["a"], "return_scores": True}, 2)["result"][0]
        self.assertEqual(len(two), 3)
        self.assertEqual(two[0]["document"]["contents"], sel_train.NO_RESULT)

    def test_handler(self):
        """The request handler driven without a socket (this sandbox refuses even loopback connections)."""
        body = json.dumps({"queries": ["q"], "topk": 3}).encode("ascii")
        handler = sel_train.make_handler(1).__new__(sel_train.make_handler(1))
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
        handler.request_version, handler.requestline, handler.command = "HTTP/1.1", "POST /retrieve HTTP/1.1", "POST"
        handler.client_address, handler.close_connection = ("127.0.0.1", 0), True
        handler.do_POST()
        head, _, payload = handler.wfile.getvalue().partition(b"\r\n\r\n")
        self.assertIn(b"200", head.split(b"\r\n")[0])
        self.assertEqual(json.loads(payload), {"result": [[]]})

if __name__ == "__main__":
    unittest.main()
