"""Fake-strategy tests for bridge.convert (Agent 03 slice).

No torch, no coremltools, no real converters, no downloads: strategies and
validators are in-memory fakes returning/raising canned outcomes.  These
tests therefore prove classification/planning semantics only -- never real
pretrained conversion coverage.
"""
import copy
import unittest

from bridge.convert import (
    ConversionPlan, ConversionResult, FailureInfo, IdenticalRetryError,
    IngestBlockedError, PrecisionConversionError, ResourceConversionError,
    ShapeConversionError, StrategyRegistry, StrategySpec, UnsupportedOpError,
    assert_publishable, classify_exception, default_registry,
    failures_from_graph, failures_from_ingest_diagnostics, manifest_ref_from,
    plan_candidates, plan_conversion, published_status_fields,
    run_conversion, run_with_retries, validate_result_dict,
)
from bridge.graph import CaptureError as GraphCaptureError
from bridge.graph_capture import CaptureError as CaptureModuleCaptureError
from bridge.graph import build_graph


def make_graph(*, unsupported=None, input_shape=None):
    return build_graph(
        capture_method="fx",
        nodes=[
            {"id": "n0", "op": "placeholder", "inputs": [],
             "attrs": {"name": "x"}, "dtype": "float32",
             "shape": input_shape or [{"dynamic": "batch"}, {"fixed": 4}],
             "component": "vision"},
            {"id": "n1", "op": "call_function", "inputs": ["n0"],
             "attrs": {"target": "relu"}, "dtype": "float32",
             "shape": [{"dynamic": "batch"}, {"fixed": 4}], "component": "vision"},
            {"id": "n2", "op": "call_module", "inputs": ["n1"],
             "attrs": {"target": "head"}, "dtype": "float32",
             "shape": [{"fixed": 2}], "component": "head"},
        ],
        inputs=[{"name": "x", "nodeId": "n0",
                 "shape": input_shape or [{"dynamic": "batch"}, {"fixed": 4}]}],
        outputs=[{"name": "output", "nodeId": "n2"}],
        unsupported_ops=unsupported or [],
    )


MANIFEST = {"repository": "org/model", "revision": "a" * 40, "family": "bert",
            "task": "embedding", "format": "mlprogram", "length": 128}


def registry_with(spec, fn):
    registry = StrategyRegistry()
    registry.register(spec, fn)
    return registry


def full_fake(calls):
    def run(ctx):
        calls.append(ctx)
        eligible = ctx["eligibleComponents"] or ["Model.mlpackage"]
        return {"mlpackageRefs": [f"{c}.mlpackage" for c in eligible],
                "componentsConverted": eligible, "validated": True}
    return run


class RegistryAndPlanTests(unittest.TestCase):
    def test_register_get_duplicate_unknown(self):
        registry = StrategyRegistry()
        spec = StrategySpec("fake", "mlprogram")
        registry.register(spec, lambda ctx: {})
        self.assertIs(registry.get("fake"), spec)
        with self.assertRaises(ValueError):
            registry.register(spec)
        with self.assertRaises(ValueError):
            registry.get("nope")

    def test_builtin_specs_mirror_pipeline_branches(self):
        registry = default_registry()
        ids = registry.ids()
        self.assertIn("mlprogram-auto", ids)
        self.assertIn("mlprogram-float32", ids)
        self.assertEqual(registry.get("source-fallback").kind, "fallback")
        plan = plan_conversion(registry, MANIFEST, strategy_ids=["bert-direct"])
        self.assertEqual(plan.exporter_format, "bert-direct")
        self.assertEqual(plan.precision, "float32")
        # FP32 retry is a *different* signature from the auto/float16 attempt.
        auto = plan_conversion(registry, MANIFEST, strategy_ids=["mlprogram-auto"],
                               precision="float16")
        fp32 = plan_conversion(registry, MANIFEST, strategy_ids=["mlprogram-float32"])
        self.assertNotEqual(auto.signature(), fp32.signature())

    def test_plan_consumes_graph_dimensions_distinctly(self):
        graph = make_graph(input_shape=[{"dynamic": "batch"}, {"fixed": 4},
                                        {"unknown": True}])
        spec = StrategySpec("fake", "mlprogram")
        registry = registry_with(spec, lambda ctx: {})
        plan = plan_conversion(registry, MANIFEST, graph)
        dims = plan.shape_specialization["x"]
        self.assertEqual(dims[0], {"dynamic": "batch"})
        self.assertEqual(dims[1], {"fixed": 4})
        self.assertEqual(dims[2], {"unknown": True})
        self.assertEqual(plan.graph_fingerprint, graph["fingerprint"])
        self.assertTrue(plan.graph_fingerprint.startswith("cgf1:"))
        self.assertEqual(plan.component_targets, ["vision", "head"])

    def test_ingest_ready_status_none_never_persisted(self):
        # R1/R2/R3: Agent-01-shaped inspection dict, in-memory only.
        ingest = {"repository": "org/model", "revision": "sha256-" + "b" * 64,
                  "family": "bert", "task": "embedding", "status": None,
                  "ingestionStatus": "ready", "format": "safetensors",
                  "diagnostics": [], "validated": False}
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake([]))
        plan = plan_conversion(registry, ingest, make_graph())
        self.assertEqual(plan.manifest_ref["weightFormat"], "safetensors")
        self.assertEqual(plan.exporter_format, "mlprogram")
        self.assertEqual(plan.manifest_ref["revisionKind"], "sha256-unspecified")
        self.assertNotIn("status", plan.to_dict()["manifestRef"])
        # Explicit basis is honoured when the caller states it (R3).
        ref = manifest_ref_from(ingest, revision_kind="sha256-metadata-inspection")
        self.assertEqual(ref["revisionKind"], "sha256-metadata-inspection")
        # A pipeline-shaped dict (format=exporter mode) has no weight format.
        pipeline_ref = manifest_ref_from(MANIFEST)
        self.assertIsNone(pipeline_ref["weightFormat"])
        self.assertEqual(pipeline_ref["revisionKind"], "hub-sha")

    def test_ingest_blocked_diagnostics_preserved_and_refused(self):
        ingest = {"repository": "org/model", "revision": "sha256-" + "b" * 64,
                  "family": "x", "task": "embedding", "status": "blocked",
                  "ingestionStatus": "blocked", "format": "gguf",
                  "diagnostics": [{"code": "unsupported_format_gguf",
                                   "severity": "error",
                                   "message": "GGUF unsupported",
                                   "action": "Choose safetensors"}]}
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake([]))
        with self.assertRaises(IngestBlockedError) as caught:
            plan_candidates(registry, ingest)
        failures = caught.exception.failures
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].failure_class, "unsupported-op")
        self.assertEqual(failures[0].op, "unsupported_format_gguf")
        self.assertEqual(failures[0].details["diagnosticCode"],
                         "unsupported_format_gguf")
        # Warnings alone do not block.
        warn = dict(ingest, ingestionStatus="ready", status=None,
                    diagnostics=[{"code": "missing_processor", "severity": "warning",
                                  "message": "n/a", "action": "n/a"}])
        self.assertTrue(plan_candidates(registry, warn))

    def test_plan_candidates_dedupe_identical_signatures(self):
        registry = registry_with(StrategySpec("fake", "mlprogram"), lambda ctx: {})
        plans = plan_candidates(registry, MANIFEST, strategy_ids=["fake", "fake"])
        self.assertEqual(len(plans), 1)
        # retryBudget alone does not change identity (guard semantics).
        other = ConversionPlan(plans[0].manifest_ref, "fake", retry_budget=9,
                               exporter_format=plans[0].exporter_format)
        self.assertEqual(plans[0].signature(), other.signature())


class FullPartialUnsupportedTests(unittest.TestCase):
    def test_full_validated(self):
        calls = []
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake(calls))
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "full")
        self.assertTrue(result.validated)
        self.assertEqual(result.validation_status, "validated")
        self.assertEqual(result.manifest_status, "full")
        self.assertEqual(result.components_converted, ["vision", "head"])
        self.assertEqual(result.components_failed, [])
        self.assertEqual(len(result.mlpackage_refs), 2)
        self.assertEqual(len(calls), 1)

    def test_partial_validated_is_hybrid_not_full(self):
        def partial(ctx):
            return {"mlpackageRefs": ["vision.mlpackage"],
                    "componentsConverted": ["vision"], "validated": True}
        registry = registry_with(StrategySpec("fake", "mlprogram"), partial)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "partial")
        self.assertEqual(result.manifest_status, "hybrid")
        self.assertEqual(result.components_failed, ["head"])
        self.assertNotEqual(result.manifest_status, "full")

    def test_graph_unsupported_op_preserved_and_caps_coverage(self):
        # Strategy (wrongly) claims both components; runner must downgrade
        # the blocked head component and keep the op failure visible.
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake([]))
        graph = make_graph(unsupported=[{"op": "aten::nonzero", "nodeId": "n2",
                                         "reason": "data dependent"}])
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "partial")
        self.assertEqual(result.components_converted, ["vision"])
        self.assertEqual(result.components_failed, ["head"])
        self.assertEqual(result.failure.failure_class, "unsupported-op")
        self.assertEqual(result.failure.op, "aten::nonzero")
        self.assertEqual(result.failure.node_id, "n2")
        self.assertEqual(result.failure.component, "head")
        self.assertEqual(result.failure.reason, "data dependent")

    def test_graph_unsupported_all_components_strategy_not_called(self):
        calls = []
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake(calls))
        graph = make_graph(unsupported=[
            {"op": "op_a", "nodeId": "n1", "reason": "x"},
            {"op": "op_b", "nodeId": "n2", "reason": "y"}])
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(calls, [])
        self.assertEqual([f.op for f in result.failures], ["op_a", "op_b"])
        self.assertEqual(result.manifest_status, "blocked")

    def test_declared_supported_op_is_not_a_failure(self):
        spec = StrategySpec("fake", "mlprogram", supported_ops=("aten::nonzero",))
        registry = registry_with(spec, full_fake([]))
        graph = make_graph(unsupported=[{"op": "aten::nonzero", "nodeId": "n2",
                                         "reason": "handled by fake"}])
        self.assertEqual(failures_from_graph(graph, spec), [])
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "full")

    def test_unsupported_op_exception_classified_with_op_name(self):
        def boom(ctx):
            raise UnsupportedOpError("aten::nonzero", "data dependent",
                                     node_id="n2", component="head")
        registry = registry_with(StrategySpec("fake", "mlprogram"), boom)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.failure.failure_class, "unsupported-op")
        self.assertEqual(result.failure.op, "aten::nonzero")
        self.assertEqual(result.failure.component, "head")
        self.assertEqual(result.mlpackage_refs, [])


class ValidationIndependenceTests(unittest.TestCase):
    def _run(self, validate=None, raw=None):
        if raw is not None:
            def fake(ctx):
                return raw
        else:
            fake = full_fake([])
        registry = registry_with(StrategySpec("fake", "mlprogram"), fake)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        # Strategies without an explicit verdict need the validator path.
        return run_conversion(plan, registry=registry, graph=graph, validate=validate)

    def test_validation_failed_not_promoted(self):
        result = self._run(validate=lambda req: {"validationStatus": "validation-failed",
                                                 "diagnostic": "output differs"})
        self.assertEqual(result.outcome, "full")  # coverage independent...
        self.assertFalse(result.validated)
        self.assertEqual(result.validation_status, "validation-failed")
        self.assertEqual(result.manifest_status, "blocked")  # ...never promoted
        fields = published_status_fields(result)
        self.assertEqual(fields["status"], "blocked")
        self.assertEqual(fields["components"], [])
        self.assertTrue(assert_publishable(
            {"status": fields["status"], "validated": False}))

    def test_package_alone_is_not_completion(self):
        # Ref + no validation verdict at all: X1 semantics at result level.
        result = self._run(raw={"mlpackageRefs": ["vision.mlpackage", "head.mlpackage"],
                                "componentsConverted": ["vision", "head"]})
        self.assertEqual(result.outcome, "full")
        self.assertEqual(result.validation_status, "not-validated")
        self.assertFalse(result.validated)
        self.assertEqual(result.manifest_status, "blocked")
        self.assertIsNotNone(result.manifest_status)

    def test_unavailable_validation_is_not_validated_not_failed(self):
        result = self._run(validate=lambda req: (False, "Saved package comparison unavailable: boom"))
        self.assertEqual(result.validation_status, "not-validated")
        self.assertEqual(result.manifest_status, "blocked")

    def test_validator_exception_is_validation_failed(self):
        def bad(req):
            raise ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        result = self._run(validate=bad)
        self.assertEqual(result.validation_status, "validation-failed")
        failure = [f for f in result.failures if f.failure_class == "validation"][0]
        self.assertIn("validatorCauseClass", failure.details)


class FailureClassificationTests(unittest.TestCase):
    def test_capture_error_from_graph_capture_module(self):
        self.assertIs(GraphCaptureError, CaptureModuleCaptureError)
        exc = GraphCaptureError("onnx", "dependency", "onnx missing",
                                cause=ImportError("No module named onnx"),
                                module_type="Tiny",
                                unsupported_ops=[{"op": "aten::item", "nodeId": "n1"}])
        info = classify_exception(exc)
        self.assertEqual(info.failure_class, "capture")
        self.assertEqual(info.details["captureMethod"], "onnx")
        self.assertEqual(info.details["phase"], "dependency")
        self.assertEqual(info.details["unsupportedOps"][0]["op"], "aten::item")

        def boom(ctx):
            raise exc
        registry = registry_with(StrategySpec("fake", "mlprogram"), boom)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.failure.failure_class, "capture")

    def test_structured_and_builtin_exception_table(self):
        cases = [
            (UnsupportedOpError("some.op"), "unsupported-op", "some.op"),
            (ShapeConversionError("dimension mismatch"), "shape", None),
            (PrecisionConversionError("float16 overflow"), "precision", None),
            (ResourceConversionError("disk full"), "resource", None),
            (MemoryError("out of memory"), "resource", None),
            (ImportError("No module named coremltools"), "tool-version", None),
            (ValueError("output shape rank mismatch"), "shape", None),
            (ValueError("unsupported precision dtype"), "precision", None),
            (RuntimeError("something entirely unexpected"), "unknown", None),
        ]
        for exc, expected_class, expected_op in cases:
            with self.subTest(exc=type(exc).__name__, expected=expected_class):
                info = classify_exception(exc)
                self.assertEqual(info.failure_class, expected_class)
                self.assertEqual(info.op, expected_op)

    def test_failure_info_requires_op_for_unsupported(self):
        with self.assertRaises(ValueError):
            FailureInfo("unsupported-op", "no op name")
        with self.assertRaises(ValueError):
            FailureInfo("nonsense-class", "x")

    def test_shape_failure_unknown_input_when_fixed_required(self):
        spec = StrategySpec("fake", "mlprogram", requires_fixed_shapes=True)
        calls = []
        registry = registry_with(spec, full_fake(calls))
        graph = make_graph(input_shape=[{"unknown": True}, {"fixed": 4}])
        graph["nodes"][0]["shape"] = [{"unknown": True}, {"fixed": 4}]
        # Re-fingerprint so only the shape rule fires.
        from bridge.graph import fingerprint_graph
        graph["fingerprint"] = fingerprint_graph(graph)
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.failure.failure_class, "shape")
        self.assertEqual(calls, [])

    def test_fingerprint_mismatch_blocks_execution(self):
        calls = []
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake(calls))
        graph = make_graph()
        graph["nodes"][1]["attrs"] = {"target": "tampered"}
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.failure.failure_class, "validation")
        self.assertIn("fingerprint", result.failure.reason.lower())
        self.assertEqual(calls, [])

    def test_ingest_diagnostics_helper_severity_filter(self):
        failures = failures_from_ingest_diagnostics({"diagnostics": [
            {"code": "missing_tokenizer", "severity": "error",
             "message": "no tokenizer", "action": "add it"},
            {"code": "code_files_ignored", "severity": "warning",
             "message": "ignored", "action": "none"}]})
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].details["diagnosticCode"], "missing_tokenizer")


class RetryGuardTests(unittest.TestCase):
    def test_identical_retry_prevented_before_second_call(self):
        calls = []

        def failing(ctx):
            calls.append(ctx)
            raise PrecisionConversionError("float16 overflow")

        registry = registry_with(
            StrategySpec("fake", "mlprogram", precision="float16"), failing)
        graph = make_graph()
        plan_a = plan_conversion(registry, MANIFEST, graph, retry_budget=3)
        plan_b = copy.deepcopy(plan_a)
        plan_b.retry_budget = 0  # budget change must not defeat the guard
        self.assertEqual(plan_a.signature(), plan_b.signature())
        with self.assertRaises(IdenticalRetryError):
            run_with_retries([plan_a, plan_b], registry=registry, graph=graph)
        self.assertEqual(len(calls), 1)

    def test_fp32_retry_allowed_and_succeeds(self):
        attempts = {"n": 0}

        def flaky(ctx):
            attempts["n"] += 1
            raise PrecisionConversionError("float16 overflow")

        def fixed(ctx):
            attempts["n"] += 1
            return {"mlpackageRefs": ["a.mlpackage", "b.mlpackage"],
                    "componentsConverted": ["vision", "head"], "validated": True}

        registry = StrategyRegistry()
        registry.register(StrategySpec("p16", "mlprogram", precision="float16"), flaky)
        registry.register(StrategySpec("p32", "mlprogram", precision="float32"), fixed)
        graph = make_graph()
        plans = plan_candidates(registry, MANIFEST, graph, retry_budget=1)
        result = run_with_retries(plans, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "full")
        self.assertEqual(result.strategy_id, "p32")
        self.assertEqual(attempts["n"], 2)
        self.assertEqual([a["strategyId"] for a in result.attempts], ["p16", "p32"])
        self.assertEqual(result.attempts[0]["failureClass"], "precision")

    def test_run_with_retries_retains_every_attempt_failure_in_order(self):
        # R-A2: the returned result (and hence the sidecar built from it)
        # must carry every attempt's FailureInfo in order, not last-only.
        def first(ctx):
            raise PrecisionConversionError("float16 overflow first")

        def second(ctx):
            raise RuntimeError("second boom")

        registry = StrategyRegistry()
        registry.register(StrategySpec("p16", "mlprogram", precision="float16"), first)
        registry.register(StrategySpec("p32", "mlprogram", precision="float32"), second)
        graph = make_graph()
        plans = plan_candidates(registry, MANIFEST, graph, retry_budget=1)
        result = run_with_retries(plans, registry=registry, graph=graph)
        self.assertEqual([a["strategyId"] for a in result.attempts], ["p16", "p32"])
        self.assertEqual([f.reason for f in result.failures],
                         ["float16 overflow first", "second boom"])
        self.assertEqual([f.failure_class for f in result.failures],
                         ["precision", "unknown"])
        self.assertEqual(result.failure.reason, "float16 overflow first")

    def test_retry_budget_zero_runs_only_first(self):
        calls = []
        registry = StrategyRegistry()
        registry.register(StrategySpec("a", "mlprogram"), full_fake(calls))
        registry.register(StrategySpec("b", "mlprogram"), full_fake(calls))
        graph = make_graph()
        plans = plan_candidates(registry, MANIFEST, graph, retry_budget=0)
        result = run_with_retries(plans, registry=registry, graph=graph)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result.attempts), 1)


class FallbackIndependenceTests(unittest.TestCase):
    def test_fallback_success_is_not_conversion_coverage(self):
        def boom(ctx):
            raise UnsupportedOpError("aten::nonzero", "blocked")

        def fallback(ctx):
            return {"kind": "source", "ref": "source/checkpoint", "diagnostic": "source ok"}

        registry = registry_with(StrategySpec("fake", "mlprogram"), boom)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph, fallback=fallback)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.mlpackage_refs, [])
        self.assertEqual(result.fallback["status"], "alternative")
        self.assertEqual(result.fallback["kind"], "source")
        self.assertEqual(result.manifest_status, "alternative")
        self.assertEqual(result.failure.failure_class, "unsupported-op")

    def test_fallback_failure_does_not_mask_primary(self):
        def boom(ctx):
            raise UnsupportedOpError("aten::nonzero", "blocked")

        def fallback(ctx):
            raise RuntimeError("source load exploded")

        registry = registry_with(StrategySpec("fake", "mlprogram"), boom)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph, fallback=fallback)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.failure.failure_class, "unsupported-op")
        self.assertEqual(result.fallback["status"], "failed")
        self.assertEqual(result.manifest_status, "blocked")

    def test_source_fallback_plan_outcome_stays_failed(self):
        def source_only(ctx):
            return {"ref": "source/checkpoint", "diagnostic": "loaded"}

        registry = registry_with(
            StrategySpec("source-fallback", "source-only", precision=None,
                         kind="fallback"), source_only)
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.mlpackage_refs, [])
        self.assertEqual(result.fallback["status"], "alternative")
        self.assertEqual(result.manifest_status, "alternative")

    def test_spec_only_builtin_strategy_is_tool_version_failure(self):
        registry = default_registry()
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph, strategy_ids=["mlprogram-auto"])
        result = run_conversion(plan, registry=registry, graph=graph)
        self.assertEqual(result.outcome, "failed")
        self.assertEqual(result.failure.failure_class, "tool-version")


class ResultSchemaTests(unittest.TestCase):
    def test_result_json_round_trip_and_validation(self):
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake([]))
        graph = make_graph()
        plan = plan_conversion(registry, MANIFEST, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        data = result.to_dict()
        self.assertEqual(validate_result_dict(data), [])
        restored = ConversionResult.from_dict(data)
        self.assertEqual(restored.to_dict(), data)

    def test_invalid_full_status_rejected(self):
        bad = {"schemaVersion": "0.1", "strategyId": "x", "outcome": "full",
               "validationStatus": "not-validated", "validated": False,
               "mlpackageRefs": ["a.mlpackage"], "componentsConverted": ["root"],
               "componentsTotal": ["root"], "componentsFailed": [],
               "failure": None, "failures": [], "fallback": None,
               "manifestStatus": "full", "exporterFormat": "mlprogram",
               "weightFormat": None, "graphFingerprint": None,
               "reportRef": None, "diagnostic": None, "attempts": []}
        self.assertTrue(validate_result_dict(bad))
        with self.assertRaises(ValueError):
            ConversionResult.from_dict(bad)

    def test_assert_publishable_x1_repro(self):
        # The X1 defect shape: schema-1 text manifest with no status at all.
        with self.assertRaises(ValueError):
            assert_publishable({"schema": 1, "validated": False, "labels": []})
        with self.assertRaises(ValueError):
            assert_publishable({"schema": 2, "status": None, "validated": False})
        self.assertTrue(assert_publishable(
            {"schema": 1, "status": "blocked", "validated": False}))

    def test_published_fields_split_format_from_weight_format(self):
        ingest = {"repository": "org/model", "revision": "sha256-" + "c" * 64,
                  "family": "bert", "task": "embedding", "status": None,
                  "ingestionStatus": "ready", "format": "safetensors",
                  "diagnostics": []}
        registry = registry_with(StrategySpec("fake", "mlprogram"), full_fake([]))
        graph = make_graph()
        plan = plan_conversion(registry, ingest, graph)
        result = run_conversion(plan, registry=registry, graph=graph)
        fields = published_status_fields(result)
        self.assertEqual(fields["format"], "mlprogram")       # exporter mode (R2)
        self.assertEqual(fields["weightFormat"], "safetensors")  # weight format
        self.assertEqual(fields["status"], "full")
        self.assertTrue(assert_publishable(fields))


if __name__ == "__main__":
    unittest.main()
