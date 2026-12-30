"""Guard the initial benchmark replay separately from the historical experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from initial_routing import initial_rows, replay, summarize
from bridge.adaptive_eval import CHOICES, SyntheticConfig, SyntheticWorkload, generate_table


def fixture(kind="qualified"):
    return SyntheticWorkload("held-out", "test", (0.1,), [
        SyntheticConfig(choice, index + 1, kind if index == 2 else "qualified")
        for index, choice in enumerate(CHOICES + (("coreml-layout", "cpuOnly"),))])


class InitialRoutingTests(unittest.TestCase):
    def test_shortlist_keeps_extra_and_defers_source(self):
        w = fixture()
        self.assertEqual(initial_rows(w, CHOICES[2]), [w.configs[i] for i in (0, 2, 5)])

    def test_bad_challenger_expands(self):
        for kind in ("crashed", "correctness_failed", "provisional"):
            w = fixture(kind)
            self.assertEqual(initial_rows(w, CHOICES[2]), [w.configs[i] for i in (0, 2, 1, 3, 5)])

    def test_reject_invalid_inputs(self):
        w = fixture()
        w.configs.append(w.configs[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            initial_rows(w)
        w.configs.pop(0)
        with self.assertRaisesRegex(ValueError, "CPU reference"):
            initial_rows(w)
        with self.assertRaises(ValueError):
            replay([])
        with self.assertRaises(ValueError):
            summarize(1, 0)

    def test_unsafe_and_missing_are_reported(self):
        for choice in (CHOICES[2], CHOICES[4], None):
            result = replay([fixture("crashed")], selector=lambda *a, **kw: choice)
            self.assertEqual(result["unsafe_choices"], int(choice is not None))
            self.assertEqual(result["no_choice"], int(choice is None))
            self.assertIsNone(result["p95_regret"])

    def test_cold_start(self):
        result = replay(generate_table(n_train=0))
        self.assertEqual(result["attempted_configs"], 240)
        self.assertEqual(result["work_reduction"], 0)

    def test_failed_records_last_and_test_rows_never_learned(self):
        w = fixture("crashed")
        w.split = "train"
        with patch("initial_routing.AdaptivePredictorMirror") as predictor:
            predictor.return_value.estimate.return_value = None
            replay([w, fixture()])
            calls = predictor.return_value.record.call_args_list
            self.assertEqual([c.args[1] for c in calls], [w.configs[i].choice for i in (0, 1, 3, 5, 2)])
            self.assertEqual(calls[-1].args[2:], (0., False))

    def test_default_replay(self):
        result = summarize(20261228, 1)
        self.assertEqual(result["attempted_configs"], 168)
        self.assertAlmostEqual(result["p95_regret"], .42551389826)
        self.assertEqual(result["unsafe_choices"] + result["no_choice"], 0)

    def test_summary_pools_attempts(self):
        results = summarize(30000, 2)
        self.assertEqual(results["test_workloads"], 120)
        self.assertEqual(results["exhaustive_initial_configs"], 480)
        self.assertAlmostEqual(results["work_reduction"], 1-results["attempted_configs"]/480)
