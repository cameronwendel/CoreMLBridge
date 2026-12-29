"""Agent 09 bench_schema tests: BenchmarkResult / HardwareEvidence.

Stdlib only, synthetic samples: no benchmarks, no Instruments, no trace
files, no downloads, no Swift.  Trace-correlation cases use only the
aggregate counts / offsets recorded in docs/agents/TRACE-FINDINGS-09.md.
"""

import copy
import unittest

from bridge.bench_schema import (
    BenchmarkResult,
    HardwareEvidence,
    percentile_ms,
    rows_overlapping_prediction,
    summarize_samples,
    unavailable_telemetry,
    validate_benchmark_dict,
    validate_hardware_evidence_dict,
)

CONTROLLED = {"controlled": True, "scheme": "rotated", "detail": "8 rounds, rotated order"}


def planned_evidence():
    return HardwareEvidence(
        "planned", "vision", "cpuAndNeuralEngine",
        digests={"packageSha256": "a" * 64},
        reason="compute plan prefers Neural Engine; runtime attribution absent")


def verified_kwargs(**overrides):
    kwargs = dict(
        trace_ref="cpu-ane.trace (local, gitignored)",
        cpu_control_trace_ref="cpu.trace (local, gitignored)",
        prediction_interval={
            "pid": 98900,
            "startUtc": "2026-12-28T23:31:40.808060+00:00",
            "endUtc": "2026-12-28T23:31:40.967038+00:00"},
        reason="ANE activity rows attributed to the prediction interval")
    kwargs.update(overrides)
    return kwargs


def benchmark(**overrides):
    kwargs = dict(
        cold_samples_ms=[12.0],
        warm_samples_ms=[1.0, 2.0, 3.0, 4.0],
        order=copy.deepcopy(CONTROLLED),
        qualified=True,
        quality="Matches validated reference")
    kwargs.update(overrides)
    return BenchmarkResult("coreml", "cpuAndNeuralEngine", "vit batch-1", **kwargs)


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation_known_values(self):
        samples = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile_ms(samples, 50), 2.5)
        self.assertAlmostEqual(percentile_ms(samples, 95), 3.85)
        self.assertAlmostEqual(percentile_ms(samples, 99), 3.97)
        self.assertEqual(percentile_ms(samples, 0), 1.0)
        self.assertEqual(percentile_ms(samples, 100), 4.0)
        self.assertEqual(percentile_ms([7.0], 95), 7.0)

    def test_empty_and_out_of_range_raise(self):
        with self.assertRaises(ValueError):
            percentile_ms([], 50)
        with self.assertRaises(ValueError):
            percentile_ms([1.0], 101)

    def test_summarize_empty_section(self):
        summary = summarize_samples([])
        self.assertEqual(summary["n"], 0)
        self.assertIsNone(summary["medianMs"])
        self.assertIsNone(summary["p95Ms"])


class BenchmarkResultTests(unittest.TestCase):
    def test_cold_warm_independent_and_summaries_from_warm_only(self):
        result = benchmark()
        data = result.to_dict()
        self.assertEqual(data["cold"]["samplesMs"], [12.0])
        self.assertEqual(data["cold"]["medianMs"], 12.0)
        self.assertEqual(data["warm"]["samplesMs"], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(data["warm"]["medianMs"], 2.5)  # cold 12.0 not pooled in
        self.assertAlmostEqual(data["warm"]["p95Ms"], 3.85)
        self.assertAlmostEqual(data["warm"]["p99Ms"], 3.97)
        self.assertEqual((data["nCold"], data["nWarm"]), (1, 4))
        self.assertEqual(validate_benchmark_dict(data), [])

    def test_round_trip_from_dict(self):
        data = benchmark().to_dict()
        again = BenchmarkResult.from_dict(copy.deepcopy(data))
        self.assertEqual(again.to_dict(), data)

    def test_missing_telemetry_reported_unavailable_not_invented(self):
        data = benchmark().to_dict()
        self.assertEqual(data["telemetry"], unavailable_telemetry())
        self.assertFalse(data["telemetry"]["energy"]["available"])
        self.assertFalse(data["telemetry"]["thermal"]["available"])
        self.assertIsNone(data["peakMemoryBytes"])
        for device in ("cpu", "gpu", "ane"):
            self.assertEqual(data["activity"][device]["status"], "unavailable")
        self.assertEqual(data["evidenceLevel"], "unverified")

    def test_tampered_summary_rejected(self):
        data = benchmark().to_dict()
        data["warm"]["medianMs"] = 12.0  # value if cold were pooled/wrong section
        errors = validate_benchmark_dict(data)
        self.assertTrue(any("warm.medianMs" in e for e in errors), errors)
        with self.assertRaises(ValueError):
            BenchmarkResult.from_dict(data)

    def test_n_mismatch_rejected(self):
        data = benchmark().to_dict()
        data["nWarm"] = 99
        self.assertTrue(any("nCold/nWarm" in e for e in validate_benchmark_dict(data)))

    def test_negative_and_nan_samples_rejected(self):
        for bad in ([-1.0], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                benchmark(warm_samples_ms=bad)

    def test_inference_only_requires_validation_excluded(self):
        data = benchmark().to_dict()
        data["timing"]["validationExcluded"] = False
        errors = validate_benchmark_dict(data)
        self.assertTrue(any("validationExcluded" in e for e in errors), errors)
        # An honestly labelled pipeline scope may include validation time.
        data["timing"]["scope"] = "pipeline"
        data["qualified"] = False
        self.assertEqual(validate_benchmark_dict(data), [])

    def test_qualified_requires_controlled_order(self):
        with self.assertRaises(ValueError):
            benchmark(order={"controlled": False, "scheme": "unknown", "detail": None})

    def test_qualified_requires_cold_and_warm(self):
        with self.assertRaises(ValueError):
            benchmark(cold_samples_ms=[])
        with self.assertRaises(ValueError):
            benchmark(warm_samples_ms=[])

    def test_provisional_cold_only_result_is_valid(self):
        result = benchmark(cold_samples_ms=[9.0], warm_samples_ms=[],
                           qualified=False, quality="Provisional: cold only")
        data = result.to_dict()
        self.assertEqual(data["warm"]["n"], 0)
        self.assertIsNone(data["warm"]["p99Ms"])
        self.assertEqual(validate_benchmark_dict(data), [])

    def test_peak_memory_flag_value_consistency(self):
        data = benchmark().to_dict()
        data["peakMemoryBytes"] = 123456  # flag still unavailable
        self.assertTrue(any("peakMemoryBytes present" in e
                            for e in validate_benchmark_dict(data)))
        data["telemetry"]["peakMemory"] = {"available": True, "reason": "sampler"}
        self.assertEqual(validate_benchmark_dict(data), [])
        data["peakMemoryBytes"] = None  # available flag without a value
        self.assertTrue(any("requires peakMemoryBytes" in e
                            for e in validate_benchmark_dict(data)))

    def test_unavailable_flag_with_value_rejected(self):
        data = benchmark().to_dict()
        data["telemetry"]["energy"] = {"available": False, "value": 3.2,
                                       "reason": "invented?"}
        self.assertTrue(any("unavailable but carries a value" in e
                            for e in validate_benchmark_dict(data)))

    def test_activity_status_requires_matching_telemetry_flag(self):
        data = benchmark().to_dict()
        data["activity"]["ane"] = {"status": "observed", "reason": "trace rows"}
        self.assertTrue(any("activity.ane=observed" in e
                            for e in validate_benchmark_dict(data)))
        data["telemetry"]["aneActivity"] = {"available": True, "reason": "trace export"}
        self.assertEqual(validate_benchmark_dict(data), [])

    def test_unknown_policy_rejected(self):
        data = benchmark().to_dict()
        data["policy"] = "everything"
        self.assertTrue(any("policy must be" in e for e in validate_benchmark_dict(data)))


class HardwareEvidenceTests(unittest.TestCase):
    def test_planned_evidence_valid_without_trace(self):
        data = planned_evidence().to_dict()
        self.assertEqual(validate_hardware_evidence_dict(data), [])
        self.assertEqual(data["level"], "planned")

    def test_verified_with_trace_control_and_interval_valid(self):
        evidence = HardwareEvidence("verified", "vision", "cpu-ane", **verified_kwargs())
        self.assertEqual(validate_hardware_evidence_dict(evidence.to_dict()), [])

    def test_verified_without_trace_ref_rejected(self):
        with self.assertRaises(ValueError) as caught:
            HardwareEvidence("verified", "vision", "cpu-ane",
                             **verified_kwargs(trace_ref=None))
        self.assertIn("traceRef", str(caught.exception))
        bad = {"level": "verified", "component": "vision", "policy": "cpu-ane",
               "reason": "claimed"}
        errors = validate_hardware_evidence_dict(bad)
        self.assertTrue(any("traceRef" in e for e in errors), errors)

    def test_verified_without_cpu_control_rejected(self):
        with self.assertRaises(ValueError):
            HardwareEvidence("verified", "vision", "cpu-ane",
                             **verified_kwargs(cpu_control_trace_ref=None))

    def test_verified_without_prediction_interval_rejected(self):
        with self.assertRaises(ValueError):
            HardwareEvidence("verified", "vision", "cpu-ane",
                             **verified_kwargs(prediction_interval=None))

    def test_beneficial_requires_benefit_ref_beyond_verified(self):
        with self.assertRaises(ValueError):
            HardwareEvidence("beneficial", "vision", "cpu-ane", **verified_kwargs())
        evidence = HardwareEvidence("beneficial", "vision", "cpu-ane",
                                    benefit_ref="matched benchmark record",
                                    **verified_kwargs())
        self.assertEqual(evidence.level, "beneficial")

    def test_bad_digest_and_inverted_interval_rejected(self):
        data = planned_evidence().to_dict()
        data["digests"] = {"packageSha256": "not-a-digest"}
        self.assertTrue(any("packageSha256" in e
                            for e in validate_hardware_evidence_dict(data)))
        data = planned_evidence().to_dict()
        data["predictionInterval"] = {
            "pid": 1, "startUtc": "2026-12-28T23:31:41Z",
            "endUtc": "2026-12-28T23:31:40Z"}
        self.assertTrue(any("endUtc precedes" in e
                            for e in validate_hardware_evidence_dict(data)))

    def test_unknown_level_and_case_rejected(self):
        data = planned_evidence().to_dict()
        for bad_level in ("Verified", "proven"):
            data["level"] = bad_level
            self.assertTrue(any("level must be" in e
                                for e in validate_hardware_evidence_dict(data)))

    def test_unverified_and_blocked_require_reason(self):
        for level in ("unverified", "blocked"):
            with self.assertRaises(ValueError):
                HardwareEvidence(level, "vision", "cpu-ane", reason=None)
            evidence = HardwareEvidence(level, "vision", "cpu-ane",
                                        reason="attribution absent in trace")
            self.assertEqual(evidence.level, level)

    def test_evidence_embedded_in_benchmark_must_agree(self):
        result = benchmark(hardware_evidence=planned_evidence())
        data = result.to_dict()
        self.assertEqual(data["evidenceLevel"], "planned")
        self.assertEqual(validate_benchmark_dict(data), [])
        data["evidenceLevel"] = "verified"  # claim exceeds embedded planned evidence
        self.assertTrue(any("evidenceLevel must match" in e
                            for e in validate_benchmark_dict(data)))

    def test_benchmark_evidence_level_verified_without_evidence_rejected(self):
        data = benchmark().to_dict()
        data["evidenceLevel"] = "verified"
        self.assertTrue(any("requires hardwareEvidence" in e
                            for e in validate_benchmark_dict(data)))


class TraceCorrelationTests(unittest.TestCase):
    """Aggregate offsets from TRACE-FINDINGS-09.md (no trace rows copied)."""

    def test_cpu_ane_rows_do_not_overlap_prediction_interval(self):
        overlaps, total = rows_overlapping_prediction(
            "2026-12-28T18:31:33.765-05:00",
            "2026-12-28T23:31:40.808060+00:00",
            "2026-12-28T23:31:40.967038+00:00",
            [(3.415231, 0.590615083), (4.017029, 0.020266291)])
        self.assertEqual((overlaps, total), (0, 2))

    def test_cpu_row_does_not_overlap_prediction_interval(self):
        overlaps, total = rows_overlapping_prediction(
            "2026-12-28T18:31:05.802-05:00",
            "2026-12-28T23:31:13.102038+00:00",
            "2026-12-28T23:31:13.201216+00:00",
            [(2.642961, 0.02244125)])
        self.assertEqual((overlaps, total), (0, 1))

    def test_overlapping_row_would_count(self):
        overlaps, total = rows_overlapping_prediction(
            "2026-12-28T18:31:33.765-05:00",
            "2026-12-28T23:31:40.808060+00:00",
            "2026-12-28T23:31:40.967038+00:00",
            [(7.1, 0.05)])
        self.assertEqual((overlaps, total), (1, 1))


if __name__ == "__main__":
    unittest.main()
