"""Agent 07 quantization schema + quality-gate tests (synthetic only).

No quantization run, no coremltools/torch, no real checkpoint: every
output below is a hand-built synthetic row.  The label-flip test
reproduces the *lesson* of the prior-session probe (documented, not
re-verified here): an int4-style candidate that matches on calibration
examples but flips a held-out eval label must be rejected and rolled
back.
"""
import unittest

from bridge.optimization import precision_profile_for
from bridge.quantization import (
    OptimizationCandidate, PrecisionProfile, QualityThresholds,
    SplitOverlapError, decide_candidate_on_gate, encoder_precision_profile,
    evaluate_and_decide, evaluate_quality_gate, legacy_optimization_profile,
    validate_candidate_dict, validate_splits,
)

BASE_DIGEST = "sha256-" + "a" * 64
CAND_DIGEST = "sha256-" + "b" * 64
CAL = ["cal-1", "cal-2"]
EVAL = ["eval-1", "eval-2", "eval-3", "eval-4"]


def make_candidate(**overrides):
    fields = {
        "base_artifact_digest": BASE_DIGEST,
        "base_artifact_ref": "library/base/Model.mlpackage",
        "transform_id": "linear-quantize:int8:per_channel",
        "candidate_artifact_ref": "library/experiment-int8/Model.mlpackage",
        "candidate_artifact_digest": CAND_DIGEST,
        "precision_profile": PrecisionProfile(
            weights_precision="int8", activations_precision="float16",
            state_precision="float16"),
    }
    fields.update(overrides)
    return OptimizationCandidate(**fields)


class PrecisionProfileTests(unittest.TestCase):
    def test_separate_precisions_round_trip(self):
        profile = PrecisionProfile(
            weights_precision="int8", activations_precision="float16",
            state_precision="float32",
            sensitive_layer_overrides={"encoder.layer.0": "float32"})
        data = profile.to_dict()
        self.assertEqual(data["weightsPrecision"], "int8")
        self.assertEqual(data["activationsPrecision"], "float16")
        self.assertEqual(data["statePrecision"], "float32")
        self.assertEqual(data["sensitiveLayerOverrides"], {"encoder.layer.0": "float32"})
        self.assertEqual(data["weightQuantizationMode"], "linear_symmetric")
        self.assertEqual(data["weightQuantizationGranularity"], "per_channel")
        self.assertTrue(data["profileId"].startswith("qp1:"))
        self.assertEqual(PrecisionProfile.from_dict(data), profile)
        self.assertEqual(PrecisionProfile.from_dict(data).signature(), profile.signature())

    def test_float_weights_carry_no_quantization_config(self):
        profile = PrecisionProfile(weights_precision="float16")
        self.assertIsNone(profile.to_dict()["weightQuantizationMode"])
        with self.assertRaisesRegex(ValueError, "apply only when"):
            PrecisionProfile(weights_precision="float16",
                               weight_quantization_mode="linear_symmetric")

    def test_invalid_precision_and_overrides_rejected(self):
        with self.assertRaisesRegex(ValueError, "weightsPrecision"):
            PrecisionProfile(weights_precision="int3")
        with self.assertRaisesRegex(ValueError, "activationsPrecision"):
            PrecisionProfile(activations_precision="auto")
        with self.assertRaisesRegex(ValueError, "sensitiveLayerOverrides"):
            PrecisionProfile(sensitive_layer_overrides={"": "float32"})
        with self.assertRaisesRegex(ValueError, "sensitiveLayerOverrides"):
            PrecisionProfile(sensitive_layer_overrides={"layer": "int3"})
        with self.assertRaisesRegex(ValueError, "weightQuantizationMode"):
            PrecisionProfile(weights_precision="int8", weight_quantization_mode="kmeans")
        with self.assertRaisesRegex(ValueError, "weightQuantizationGranularity"):
            PrecisionProfile(weights_precision="int8", weight_quantization_granularity="row")

    def test_from_dict_rejects_unknown_field_and_tampered_id(self):
        data = PrecisionProfile().to_dict()
        data["surpriseField"] = 1
        with self.assertRaisesRegex(ValueError, "unknown PrecisionProfile fields"):
            PrecisionProfile.from_dict(data)
        tampered = PrecisionProfile().to_dict()
        tampered["profileId"] = "qp1:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "does not match"):
            PrecisionProfile.from_dict(tampered)

    def test_encoder_profile_mirrors_legacy_auto_rule(self):
        bert = encoder_precision_profile("auto", model_type="bert")
        self.assertEqual((bert.weights_precision, bert.activations_precision,
                          bert.state_precision), ("float32", "float32", "float32"))
        from bridge.pipeline import _effective_auto_precision
        self.assertEqual(encoder_precision_profile("auto", model_type="qwen3"), bert)
        self.assertEqual(_effective_auto_precision("embedding", "qwen3"), "float32")
        self.assertEqual(_effective_auto_precision("generation", "qwen3"), "float16")
        other = encoder_precision_profile("auto", model_type="gpt2")
        self.assertEqual(other.weights_precision, "float16")
        explicit = encoder_precision_profile("float32", model_type="bert")
        self.assertEqual(explicit.weights_precision, "float32")
        with self.assertRaisesRegex(ValueError, "Unsupported conversion precision"):
            encoder_precision_profile("int8")

    def test_legacy_profiles(self):
        for label in ("int8", "int4", "mixed"):
            profile = legacy_optimization_profile(label)
            self.assertEqual(profile.weights_precision, label)
            self.assertEqual(profile.activations_precision, "float16")
            self.assertEqual(profile.state_precision, "float16")
            self.assertEqual(profile.sensitive_layer_overrides, {})
        with self.assertRaisesRegex(ValueError, "Choose int8, int4 or mixed"):
            legacy_optimization_profile("float16")
        with self.assertRaisesRegex(ValueError, "baseComputePrecision"):
            legacy_optimization_profile("int8", base_compute_precision="int8")
        # The legacy optimize() module surfaces the same mapping.
        self.assertEqual(precision_profile_for("int4").weights_precision, "int4")


class OptimizationCandidateTests(unittest.TestCase):
    def test_round_trip_and_ids(self):
        candidate = make_candidate()
        data = candidate.to_dict()
        self.assertTrue(data["candidateId"].startswith("oc1:"))
        self.assertEqual(data["precisionProfileId"],
                         candidate.precision_profile.signature())
        self.assertIs(data["originalImmutable"], True)
        restored = OptimizationCandidate.from_dict(data)
        self.assertEqual(restored.to_dict(), data)
        self.assertEqual(validate_candidate_dict(data), [])

    def test_original_must_be_separate_artifact(self):
        with self.assertRaisesRegex(ValueError, "immutable and candidates are separate"):
            make_candidate(candidate_artifact_ref="library/base/Model.mlpackage")
        with self.assertRaisesRegex(ValueError, "not a separate artifact"):
            make_candidate(candidate_artifact_digest=BASE_DIGEST)

    def test_invalid_fields_rejected(self):
        with self.assertRaisesRegex(ValueError, "sha256 digest"):
            make_candidate(base_artifact_digest="not-a-digest")
        with self.assertRaisesRegex(ValueError, "transformId"):
            make_candidate(transform_id="  ")
        with self.assertRaisesRegex(ValueError, "validationVerdict"):
            make_candidate(validation_verdict="probably-fine")

    def test_from_dict_rejects_immutable_false_and_tampered_id(self):
        data = make_candidate().to_dict()
        data["originalImmutable"] = False
        with self.assertRaisesRegex(ValueError, "originalImmutable"):
            OptimizationCandidate.from_dict(data)
        tampered = make_candidate().to_dict()
        tampered["candidateId"] = "oc1:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "candidateId does not match"):
            OptimizationCandidate.from_dict(tampered)

    def test_additive_metadata_is_the_only_extension_point(self):
        candidate = make_candidate()
        extended = candidate.with_metadata({"ane.pattern": "transpose-elim"})
        self.assertEqual(extended.metadata, {"ane.pattern": "transpose-elim"})
        self.assertEqual(candidate.metadata, {})  # original unchanged
        self.assertEqual(extended.candidate_id(), candidate.candidate_id())
        with self.assertRaisesRegex(ValueError, "collides with a canonical"):
            candidate.with_metadata({"candidateArtifactRef": "elsewhere"})
        with self.assertRaisesRegex(ValueError, "JSON-serializable"):
            candidate.with_metadata({"ane.bad": object()})

    def test_with_validation_returns_new_candidate(self):
        candidate = make_candidate()
        updated = candidate.with_validation("validated", quality_report_ref="reports/q1.json")
        self.assertEqual(candidate.validation_verdict, "not-validated")
        self.assertEqual(updated.validation_verdict, "validated")
        self.assertEqual(updated.quality_report_ref, "reports/q1.json")
        self.assertEqual(updated.candidate_id(), candidate.candidate_id())


class SplitAndThresholdTests(unittest.TestCase):
    def test_disjoint_splits_counted(self):
        counts = validate_splits(CAL, EVAL)
        self.assertEqual(counts, {"calibrationExampleCount": 2, "evalExampleCount": 4})

    def test_overlap_duplicates_and_empty_rejected(self):
        with self.assertRaises(SplitOverlapError):
            validate_splits(["a", "b"], ["b", "c"])
        with self.assertRaises(SplitOverlapError):
            validate_splits(["a", "a"], EVAL)
        with self.assertRaises(SplitOverlapError):
            validate_splits([], EVAL)
        with self.assertRaises(SplitOverlapError):
            validate_splits(CAL, [])

    def test_threshold_ranges_and_preregistration(self):
        with self.assertRaisesRegex(ValueError, "at least one quality threshold"):
            QualityThresholds()
        with self.assertRaisesRegex(ValueError, "minLabelAgreement"):
            QualityThresholds(min_label_agreement=1.5)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            QualityThresholds(max_wer=float("nan"))
        thresholds = QualityThresholds(min_label_agreement=1.0, max_wer=0.1)
        restored = QualityThresholds.from_dict(thresholds.to_dict())
        self.assertEqual(restored.to_dict(), thresholds.to_dict())
        with self.assertRaisesRegex(ValueError, "unknown threshold fields"):
            QualityThresholds.from_dict({"schemaVersion": "0.1", "minIt": 0.5})

    def test_output_length_must_match_eval_split(self):
        with self.assertRaisesRegex(ValueError, "align with the eval split"):
            evaluate_quality_gate(
                "vision", ["cat"], ["cat"], calibration_ids=CAL, eval_ids=EVAL,
                thresholds=QualityThresholds(min_label_agreement=1.0))


class ClassificationGateTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = QualityThresholds(
            min_label_agreement=1.0, max_mean_probability_divergence=0.05)
        self.baseline = [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]

    def gate(self, candidate, thresholds=None):
        return evaluate_and_decide(
            make_candidate(), "classification", self.baseline, candidate,
            calibration_ids=CAL, eval_ids=EVAL,
            thresholds=thresholds or self.thresholds)

    def test_matching_candidate_accepted(self):
        gate, decision = self.gate([row[:] for row in self.baseline])
        self.assertTrue(gate.passed)
        self.assertEqual(gate.metrics["labelAgreement"], 1.0)
        self.assertEqual(decision.decision, "accept")
        self.assertEqual(decision.candidate.validation_verdict, "validated")
        self.assertEqual(decision.selected_artifact_ref,
                         "library/experiment-int8/Model.mlpackage")

    def test_int4_style_held_out_label_flip_rejected_and_rolled_back(self):
        # Calibration-style rows match exactly; one held-out eval label flips.
        candidate = [[0.9, 0.1], [0.1, 0.9], [0.2, 0.8], [0.2, 0.8]]
        last_validated = make_candidate(
            transform_id="linear-quantize:int8:per_channel",
            candidate_artifact_ref="library/validated-int8/Model.mlpackage",
            candidate_artifact_digest="sha256-" + "c" * 64,
            validation_verdict="validated")
        gate, decision = evaluate_and_decide(
            make_candidate(transform_id="linear-quantize:int4:per_channel"),
            "classification", self.baseline, candidate,
            calibration_ids=CAL, eval_ids=EVAL, thresholds=self.thresholds,
            last_validated_candidate=last_validated)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.verdict, "rejected")
        self.assertEqual(gate.metrics["labelAgreement"], 0.75)
        self.assertEqual(decision.decision, "reject-rollback")
        self.assertEqual(decision.candidate.validation_verdict, "rejected")
        self.assertEqual(decision.selected_artifact_ref,
                         "library/validated-int8/Model.mlpackage")
        self.assertEqual(decision.rollback_to_candidate_id, last_validated.candidate_id())

    def test_probability_divergence_rejected_even_when_labels_match(self):
        candidate = [[0.55, 0.45], [0.45, 0.55], [0.55, 0.45], [0.45, 0.55]]
        gate, decision = self.gate(candidate)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.metrics["labelAgreement"], 1.0)
        self.assertGreater(gate.metrics["meanAbsoluteProbabilityDivergence"], 0.05)
        self.assertEqual(decision.candidate.validation_verdict, "rejected")

    def test_rollback_without_last_validated_selects_base(self):
        gate, decision = self.gate([[0.1, 0.9]] * 4)
        self.assertFalse(gate.passed)
        self.assertEqual(decision.selected_artifact_ref, "library/base/Model.mlpackage")
        self.assertEqual(decision.selected_artifact_digest, BASE_DIGEST)
        self.assertIsNone(decision.rollback_to_candidate_id)

    def test_no_applicable_threshold_fails_closed(self):
        gate = evaluate_quality_gate(
            "classification", self.baseline, self.baseline,
            calibration_ids=CAL, eval_ids=EVAL,
            thresholds=QualityThresholds(max_wer=0.1))
        self.assertFalse(gate.passed)
        self.assertTrue(any("failing closed" in f for f in gate.failures))

    def test_benchmark_ref_never_promotes_or_blocks(self):
        failing = [[0.1, 0.9]] * 4
        candidate = make_candidate(benchmark_ref="benchmarks/int8-fast.json")
        gate, decision = evaluate_and_decide(
            candidate, "classification", self.baseline, failing,
            calibration_ids=CAL, eval_ids=EVAL, thresholds=self.thresholds)
        self.assertFalse(gate.passed)
        self.assertEqual(decision.decision, "reject-rollback")
        self.assertIs(decision.to_dict()["benchmarkConsidered"], False)
        # And acceptance needs no benchmark ref at all.
        gate2, decision2 = self.gate([row[:] for row in self.baseline])
        self.assertTrue(gate2.passed)
        self.assertIsNone(decision2.candidate.benchmark_ref)
        self.assertEqual(decision2.decision, "accept")

    def test_gate_for_other_candidate_cannot_decide(self):
        gate = evaluate_quality_gate(
            "classification", self.baseline, self.baseline,
            calibration_ids=CAL, eval_ids=EVAL, thresholds=self.thresholds,
            candidate_id="oc1:" + "0" * 64)
        with self.assertRaisesRegex(ValueError, "different candidate"):
            decide_candidate_on_gate(make_candidate(), gate)


class OtherTaskGateTests(unittest.TestCase):
    def test_embedding_cosine_pass_and_fail(self):
        baseline = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
        thresholds = QualityThresholds(min_mean_embedding_cosine_similarity=0.99,
                                       min_embedding_cosine_similarity=0.99)
        gate = evaluate_quality_gate("embedding", baseline, [r[:] for r in baseline],
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertTrue(gate.passed, gate.failures)
        self.assertAlmostEqual(gate.metrics["minCosineSimilarity"], 1.0)
        flipped = [[0.0, 1.0]] * 4
        gate = evaluate_quality_gate("embedding", baseline, flipped,
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertFalse(gate.passed)
        self.assertLess(gate.metrics["meanCosineSimilarity"], 0.99)

    def test_embedding_zero_vector_is_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "zero norm"):
            evaluate_quality_gate(
                "embedding", [[0.0, 0.0]] * 4, [[1.0, 0.0]] * 4,
                calibration_ids=CAL, eval_ids=EVAL,
                thresholds=QualityThresholds(min_mean_embedding_cosine_similarity=0.9))

    def test_generation_logit_and_perplexity_interface(self):
        baseline = [{"logits": [[2.0, 0.0], [0.0, 2.0]], "tokenIds": [0, 1]}] * 4
        thresholds = QualityThresholds(max_mean_logit_divergence=0.1,
                                       max_perplexity_increase_ratio=1.05)
        gate = evaluate_quality_gate("generation", baseline, [dict(x) for x in baseline],
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertTrue(gate.passed, gate.failures)
        self.assertEqual(gate.metrics["perplexityIncreaseRatio"], 1.0)
        self.assertGreater(gate.metrics["candidatePerplexity"], 1.0)
        bad = [{"logits": [[0.0, 2.0], [2.0, 0.0]], "tokenIds": [0, 1]}] * 4
        gate = evaluate_quality_gate("generation", baseline, bad,
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertFalse(gate.passed)
        self.assertGreater(gate.metrics["perplexityIncreaseRatio"], 1.05)

    def test_asr_wer_pass_and_fail(self):
        baseline = ["the cat sat"] * 4
        thresholds = QualityThresholds(max_wer=0.0)
        gate = evaluate_quality_gate("asr", baseline, list(baseline),
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.metrics["wer"], 0.0)
        gate = evaluate_quality_gate("asr", baseline, ["a dog ran fast"] * 4,
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertFalse(gate.passed)
        self.assertAlmostEqual(gate.metrics["wer"], 4 / 3)

    def test_vision_label_agreement(self):
        baseline = ["cat", {"label": "dog"}, 3, {"probabilities": [0.1, 0.9]}]
        thresholds = QualityThresholds(min_label_agreement=1.0)
        gate = evaluate_quality_gate("vision", baseline, list(baseline),
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertTrue(gate.passed, gate.failures)
        gate = evaluate_quality_gate("vision", baseline, ["dog", "dog", 3, "x"],
                                     calibration_ids=CAL, eval_ids=EVAL, thresholds=thresholds)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.metrics["labelAgreement"], 0.5)


if __name__ == "__main__":
    unittest.main()
