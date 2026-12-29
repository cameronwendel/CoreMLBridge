"""Agent 08 adaptive_eval tests: Swift-mirror characterization + synthetic
held-out harness invariants.  Offline/stdin only; no Swift, no benchmarks.

Numbers pinned in TestHeldOutEvaluation are the deterministic synthetic
actuals for seed 20261228 (see AGENT-08.md).  They are regression pins for
this harness, NOT hardware results and NOT the TARGETS in docs/PERFORMANCE.
"""
import json
import math
import unittest

from bridge.adaptive_eval import (
    CONFIDENCE_SEMANTICS, CPU_ONLY, TABLE_KIND, TARGETS, WF1_DIMENSIONS,
    AdaptivePredictorMirror, Observation, SyntheticConfig, SyntheticWorkload,
    _percentile, _train_predictor, background_block_reason, evaluate,
    exploration_shortlist, generate_table, initial_challenger, recommend,
    route_choice, wf12_vector, wf2_from_graph,
)
from bridge.graph import build_graph

ALL = ("coreml", "all")
GPU = ("coreml", "cpuAndGPU")
ANE = ("coreml", "cpuAndNeuralEngine")


def strong_predictor(cpu_ms=10.0, fast_ms=5.0, at=0.4):
    predictor = AdaptivePredictorMirror()
    for _ in range(12):
        predictor.record([at], CPU_ONLY, cpu_ms, True)
        predictor.record([at + 0.01], ALL, fast_ms, True)
    return predictor


class ManualGraph:
    @staticmethod
    def make(dynamic=True):
        dim = {"dynamic": "batch"} if dynamic else {"unknown": True}
        return build_graph(
            capture_method="fx",
            nodes=[
                {"id": "n0", "op": "placeholder", "inputs": [],
                 "attrs": {"name": "x"}, "dtype": "float32",
                 "shape": [dim, {"fixed": 4}], "component": "vision"},
                {"id": "n1", "op": "call_function", "inputs": ["n0"],
                 "attrs": {"target": "relu"}, "dtype": "float32",
                 "shape": [dim, {"fixed": 4}], "component": "vision"},
            ],
            inputs=[{"name": "x", "nodeId": "n0"}],
            outputs=[{"name": "output", "nodeId": "n1"}],
            state=[{"name": "vision.weight", "kind": "parameter",
                    "dtype": "float32", "shape": [1, 4]}],
        )


class PredictorMirrorTests(unittest.TestCase):
    def test_context_choice_and_failures(self):
        predictor = AdaptivePredictorMirror()
        for _ in range(12):
            predictor.record([0.0], ALL, 100.0, True)
            predictor.record([1.0], ALL, 1000.0, True)
        near = predictor.estimate([0.0], ALL)
        far = predictor.estimate([1.0], ALL)
        self.assertLess(near[0], far[0])
        self.assertIsNone(predictor.estimate([0.0], CPU_ONLY))
        self.assertIsNone(predictor.estimate([0.0, 0.0], ALL))
        for _ in range(10):
            predictor.record([0.0], ALL, math.nan, False)
        failed = predictor.estimate([0.0], ALL)
        self.assertLess(failed[1], near[1])
        self.assertGreater(failed[0], 0)

    def test_invalid_inputs_bounds_and_capacity(self):
        predictor = AdaptivePredictorMirror()
        for value in [math.nan, math.inf, -0.1, 1.1]:
            predictor.record([value], ALL, 5.0, True)
            self.assertIsNone(predictor.estimate([value], ALL))
        predictor.record([], ALL, 5.0, True)
        predictor.record([0.5] * 65, ALL, 5.0, True)
        predictor.record([0.0], ALL, math.inf, True)
        self.assertEqual(predictor.samples, [])
        for _ in range(300):
            predictor.record([0.0], ALL, 10.0, True)
        result = predictor.estimate([0.0], ALL)
        self.assertEqual(result[2], 256)
        self.assertAlmostEqual(result[0], 10.0, places=4)
        self.assertTrue(0.0 <= result[1] <= 1.0)

    def test_single_dimension_change_reduces_confidence(self):
        predictor = AdaptivePredictorMirror()
        original = [0.0] * 32
        changed = list(original)
        changed[0] = 1.0
        for _ in range(10):
            predictor.record(original, ALL, 100.0, True)
        near = predictor.estimate(original, ALL)
        far = predictor.estimate(changed, ALL)
        self.assertLess(far[1], near[1] * 0.1)

    def test_recent_measurements_dominate(self):
        predictor = AdaptivePredictorMirror()
        for _ in range(100):
            predictor.record([0.5], ALL, 100.0, True)
        for _ in range(100):
            predictor.record([0.5], ALL, 200.0, True)
        self.assertGreater(predictor.estimate([0.5], ALL)[0], 175.0)

    def test_confidence_is_not_a_probability(self):
        self.assertIn("NOT a probability", CONFIDENCE_SEMANTICS)
        predictor = strong_predictor()
        estimate = predictor.estimate([0.4], CPU_ONLY)
        self.assertTrue(0.0 <= estimate[1] <= 1.0)


class ExplorationMirrorTests(unittest.TestCase):
    def test_bounded_and_unknown_preferred(self):
        eligible = [CPU_ONLY, ALL, GPU, ("source", "cpuOnly"), ALL]
        estimates = {ALL: (100.0, 0.9, 20), GPU: (1000.0, 0.9, 20)}
        self.assertEqual(
            exploration_shortlist(eligible, CPU_ONLY, estimates, 1),
            [CPU_ONLY, ("source", "cpuOnly")])
        self.assertEqual(
            exploration_shortlist([CPU_ONLY, ALL, GPU], CPU_ONLY, estimates, 1),
            [CPU_ONLY, ALL])

    def test_coverage_invalid_and_incumbent_missing(self):
        eligible = [CPU_ONLY, ALL, GPU, ("source", "cpuOnly")]
        chosen = {exploration_shortlist(eligible, CPU_ONLY, {}, r * 4)[1]
                  for r in range(3)}
        self.assertEqual(chosen, {ALL, GPU, ("source", "cpuOnly")})
        self.assertEqual(exploration_shortlist([ALL], CPU_ONLY, {}, 0), [])
        self.assertEqual(exploration_shortlist([CPU_ONLY], CPU_ONLY, {}, -1),
                         [CPU_ONLY])
        bad = {ALL: (math.nan, 1.0, 1), GPU: (100.0, 1.0, 10)}
        # A malformed estimate ranks behind a valid one.
        self.assertEqual(
            exploration_shortlist([CPU_ONLY, ALL, GPU], CPU_ONLY, bad, -1),
            [CPU_ONLY, GPU])


class PerformanceSelectionMirrorTests(unittest.TestCase):
    def test_lock_wins_even_without_measurements_or_on_failure(self):
        self.assertEqual(recommend([], "chat", manual_lock=ALL), ALL)
        failed = Observation(choice=ALL, workload="chat", completion_ms=1.0,
                             succeeded=False, qualified=False)
        self.assertEqual(recommend([failed], "chat", manual_lock=ALL), ALL)

    def test_unqualified_and_wrong_workload_never_win(self):
        choice = ALL
        missing = Observation(choice=choice, workload="chat",
                              completion_ms=10.0, qualified=True)
        bad = Observation(choice=choice, workload="other",
                          completion_ms=10.0, first_visible_ms=5.0,
                          qualified=False)
        self.assertIsNone(recommend([missing, bad], "chat"))
        self.assertIsNone(
            recommend([missing, bad], "other", goal="fastestCompletion"))

    def test_balanced_start_and_completion_goals(self):
        slow = Observation(choice=ALL, workload="chat", completion_ms=6000.0,
                           first_visible_ms=1250.0, qualified=True)
        quick = Observation(choice=CPU_ONLY, workload="chat",
                            completion_ms=10000.0, first_visible_ms=250.0,
                            qualified=True)
        profile = [slow, quick]
        self.assertEqual(recommend(profile, "chat"), CPU_ONLY)
        self.assertEqual(
            recommend(profile, "chat", goal="fastestCompletion"), ALL)
        self.assertEqual(
            recommend(profile, "chat", goal="fastestStart"), CPU_ONLY)
        self.assertEqual(
            recommend(profile, "chat", manual_lock=ALL), ALL)


class RoutingMirrorTests(unittest.TestCase):
    def route(self, predictor=None, **overrides):
        kwargs = dict(
            manual_lock=None, base_choice=CPU_ONLY,
            eligible={CPU_ONLY, ALL},
            report_medians={CPU_ONLY: 10.0, ALL: 10.5},
            history=[], live_predictor=predictor or strong_predictor(),
            features=[0.4], generation=False, goal="balanced")
        kwargs.update(overrides)
        return route_choice(**kwargs)

    def test_manual_lock_first(self):
        self.assertEqual(self.route(manual_lock=ALL), (ALL, "manualLock"))

    def test_unqualified_candidate_never_predicted(self):
        choice, _basis = self.route(report_medians={CPU_ONLY: 10.0})
        self.assertEqual(choice, CPU_ONLY)

    def test_predicted_transfer_when_gates_pass(self):
        self.assertEqual(self.route(), (ALL, "predicted"))

    def test_generation_gate_blocks_transfer(self):
        self.assertEqual(self.route(generation=True), (CPU_ONLY, "measured"))

    def test_measured_history_overrides_prediction(self):
        history = []
        for _ in range(3):
            history.append(Observation(choice=CPU_ONLY, workload="k",
                                       completion_ms=10.0, qualified=True))
            history.append(Observation(choice=ALL, workload="k",
                                       completion_ms=5.0, qualified=True))
        self.assertEqual(self.route(history=history), (CPU_ONLY, "measured"))

    def test_last_failure_blocks_candidate(self):
        history = [Observation(choice=ALL, workload="k", completion_ms=5.0,
                               succeeded=False, qualified=True)]
        self.assertEqual(self.route(history=history), (CPU_ONLY, "measured"))

    def test_initial_challenger_requires_cpu_and_confident_alternative(self):
        predictor = AdaptivePredictorMirror()
        self.assertIsNone(initial_challenger(predictor, [1.0]))
        for _ in range(12):
            for policy, choice in (("cpuOnly", CPU_ONLY), ("cpuAndGPU", GPU),
                                   ("cpuAndNeuralEngine", ANE), ("all", ALL)):
                predictor.record([1.0], choice,
                                 6.0 if policy == "cpuAndNeuralEngine" else 10.0,
                                 True)
        self.assertEqual(initial_challenger(predictor, [1.0]), ANE)
        self.assertIsNone(initial_challenger(predictor, [0.0]))


class BackgroundEligibilityMirrorTests(unittest.TestCase):
    def base(self, **kw):
        context = dict(paused=False, sleeping=False, busy=False,
                       memory_pressure=False, thermal_pressure=False,
                       low_power_mode=False, require_power=True,
                       plugged_in=True, optimize_now=False, idle_seconds=3600,
                       idle_minutes=5, use_schedule=False, in_window=True)
        context.update(kw)
        return context

    def test_busy_blocks_and_unknown_power_fails_closed(self):
        self.assertEqual(background_block_reason(self.base(busy=True)),
                         "An active request has priority.")
        self.assertIsNotNone(background_block_reason(self.base(plugged_in=False)))
        self.assertIsNone(background_block_reason(self.base()))

    def test_optimize_now_bypasses_idle_not_safeguards(self):
        self.assertIsNone(background_block_reason(
            self.base(optimize_now=True, idle_seconds=0)))
        self.assertIsNotNone(background_block_reason(
            self.base(optimize_now=True, busy=True)))
        self.assertIsNotNone(background_block_reason(
            self.base(optimize_now=True, thermal_pressure=True)))


class HeldOutEvaluationTests(unittest.TestCase):
    def test_generator_deterministic_and_split_disjoint(self):
        first, second = generate_table(), generate_table()
        self.assertEqual(
            [(w.workload_id, w.features) for w in first],
            [(w.workload_id, w.features) for w in second])
        train_ids = {w.workload_id for w in first if w.split == "train"}
        test_ids = {w.workload_id for w in first if w.split == "test"}
        self.assertFalse(train_ids & test_ids)
        train_features = {w.features for w in first if w.split == "train"}
        predictor = _train_predictor(first)
        self.assertTrue(all(tuple(s["features"]) in train_features
                            for s in predictor.samples))

    def test_learn_records_explicit_correctness_failures(self):
        workload = SyntheticWorkload(
            workload_id="train-000", split="train", features=(0.5,),
            configs=[
                SyntheticConfig(CPU_ONLY, 10.0, "qualified"),
                SyntheticConfig(ALL, 1.0, "correctness_failed"),
                SyntheticConfig(GPU, 9.0, "crashed"),
            ])
        predictor = _train_predictor([workload])
        recorded = {(s["choice"], s["succeeded"]) for s in predictor.samples}
        self.assertEqual(recorded, {(CPU_ONLY, True), (GPU, False), (ALL, False)})
        self.assertIsNone(predictor.estimate([0.5], ALL))

    def test_failed_trap_is_never_selected(self):
        train = SyntheticWorkload(
            workload_id="train-000", split="train", features=(0.5,),
            configs=[SyntheticConfig(CPU_ONLY, 10.0, "qualified"),
                     SyntheticConfig(ALL, 5.0, "qualified"),
                     SyntheticConfig(GPU, 9.0, "qualified")])
        test = SyntheticWorkload(
            workload_id="test-000", split="test", features=(0.5,),
            configs=[SyntheticConfig(CPU_ONLY, 10.0, "qualified"),
                     SyntheticConfig(ALL, 1.0, "correctness_failed"),
                     SyntheticConfig(GPU, 8.0, "qualified")])
        # Repeat train so the ungated challenger is the failed trap choice.
        table = [train] * 1 + [test]
        predictor = _train_predictor(table)
        for _ in range(11):
            predictor.record([0.5], ALL, 5.0, True)
        result = evaluate(table, predictor)
        row = result["rows"][0]
        self.assertTrue(row["failed_trap_present"])
        self.assertEqual(row["selected_kind"], "qualified")
        self.assertEqual(
            result["actual_synthetic"]["promotions_of_failed_configs"], 0)

    def test_actual_synthetic_values_pinned_separate_from_targets(self):
        result = evaluate()
        self.assertEqual(result["table_kind"], "synthetic")
        self.assertEqual(TABLE_KIND, "synthetic")
        self.assertIn("agent09", result["benchmark_result_schema_status"])
        self.assertEqual(result["targets"], TARGETS)
        actual = result["actual_synthetic"]
        selected = actual["predictor_selected"]
        gated = actual["swift_gated_initial"]
        self.assertEqual(actual["n_test_workloads"], 60)
        # Deterministic synthetic actuals (seed 20261228), pinned as
        # regression values; the TARGETS they are compared against live
        # in result["targets"] and are not asserted here as achieved.
        self.assertAlmostEqual(selected["workload_reduction_vs_exhaustive"], 0.6)
        self.assertEqual(selected["mean_configs_measured"], 2.0)
        self.assertEqual(selected["mean_configs_exhaustive"], 5.0)
        self.assertAlmostEqual(
            selected["median_latency_regret_vs_best_eligible"], 0.0)
        self.assertAlmostEqual(selected["p95_overhead_proxy"],
                               0.4274459796980708, places=9)
        self.assertGreater(selected["p95_overhead_proxy"],
                           TARGETS["p95_overhead_proxy_vs_best_eligible"])
        self.assertEqual(selected["promotions_of_failed_configs"], 0)
        self.assertEqual(selected["promotions_in_trap_workloads"], 0)
        self.assertGreater(selected["n_trap_workloads"], 0)
        self.assertGreater(gated["challenger_coverage_gate"], 0.0)
        self.assertGreater(gated["workload_reduction_vs_exhaustive"], 0.0)
        self.assertEqual(gated["promotions_of_failed_configs"], 0)
        self.assertEqual(actual["promotions_of_failed_configs"], 0)
        for row in result["rows"] + result["rows_swift_gated_initial"]:
            self.assertIn(row["selected_kind"], (None, "qualified"))

    def test_percentile_linear_interpolation(self):
        self.assertAlmostEqual(_percentile([0.0, 10.0], 95), 9.5)
        self.assertIsNone(_percentile([], 50))
        self.assertEqual(_percentile([3.0], 95), 3.0)


class Wf2ProposalTests(unittest.TestCase):
    def test_wf2_wrapper_shape_and_cgf1(self):
        graph = ManualGraph.make()
        result = wf2_from_graph(graph)
        self.assertTrue(result["key"].startswith("wf2:"))
        self.assertEqual(result["status"], "proposal")
        self.assertFalse(result["supersedes_wf1"])
        self.assertTrue(result["graph_fingerprint"].startswith("cgf1:"))
        self.assertEqual(len(result["graph_fingerprint"]), len("cgf1:") + 64)
        self.assertEqual(result["vector_dimensions"], 12)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in result["vector"]))
        self.assertEqual(result["vector"],
                         wf2_from_graph(ManualGraph.make())["vector"])

    def test_dynamic_and_unknown_dims_are_distinguished(self):
        dynamic = wf2_from_graph(ManualGraph.make(dynamic=True))
        unknown = wf2_from_graph(ManualGraph.make(dynamic=False))
        self.assertNotEqual(dynamic["vector"], unknown["vector"])
        self.assertGreater(dynamic["features"]["dynamicDimCountLog"], 0)
        self.assertEqual(dynamic["features"]["unknownDimCountLog"], 0)
        self.assertGreater(unknown["features"]["unknownDimCountLog"], 0)
        self.assertEqual(unknown["features"]["dynamicDimCountLog"], 0)

    def test_wf2_is_content_free(self):
        result = wf2_from_graph(ManualGraph.make())
        blob = result["key"] + json.dumps(result["features"])
        self.assertNotIn("vision", blob)
        self.assertNotIn("relu", blob)
        self.assertNotIn("n0", blob)

    def test_wf12_concatenation_fits_predictor_cap(self):
        self.assertEqual(WF1_DIMENSIONS, 45)  # 1+8+11+9+16 in Swift source
        wf1 = [0.0] * WF1_DIMENSIONS
        wf2 = wf2_from_graph(ManualGraph.make())["vector"]
        combined = wf12_vector(wf1, wf2)
        self.assertEqual(len(combined), 57)
        self.assertLessEqual(len(combined), AdaptivePredictorMirror.MAX_DIMENSIONS)
        with self.assertRaises(ValueError):
            wf12_vector([0.0] * 44, wf2)
        with self.assertRaises(ValueError):
            wf12_vector(wf1, wf2[:-1])


if __name__ == "__main__":
    unittest.main()
