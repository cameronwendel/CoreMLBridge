"""Agent 05 runtime slice tests: capabilities, persistent sessions,
failure containment, routing (manual locks / blocked / X1 / cgf1),
result schema, and subprocess crash simulation. Stdlib + fakes plus an
instrumented synthetic text_source stub; one real-model reuse test uses a
locally built synthetic tiny Bert fixture and skips without torch.
"""

import tempfile
import time
import unittest
from pathlib import Path

import bridge.runtime as runtime_module
from bridge.runtime import (
    CancelToken,
    EngineTimeout,
    ExecutionPlan,
    FakeEngine,
    ManualLock,
    PersistentEngineSession,
    RuntimeCapabilities,
    TextSourceEngine,
    plan_execution,
    probe_capabilities,
    run_fake_engine_subprocess,
)


def caps(**overrides):
    """Deterministic capability map: named engines available, rest not."""
    result = {engine: RuntimeCapabilities(engine, False, reason="test unavailable")
              for engine in ("coreml", "mlx", "torch-cpu", "torch-mps", "llamacpp")}
    for engine, available in overrides.items():
        result[engine] = RuntimeCapabilities(
            engine, available, version="test-1",
            persistent_session=engine != "llamacpp",
            crash_isolated=engine == "llamacpp")
    return result


def diag(code, message="diag"):
    return {"code": code, "severity": "error", "message": message, "action": "act"}


class CapabilityTests(unittest.TestCase):
    def test_exploding_probes_never_crash_and_report_unavailable(self):
        def boom():
            raise RuntimeError("probe exploded hf_123456789")

        result = probe_capabilities({"coreml": boom, "torch-cpu": boom})
        self.assertEqual(set(result),
                         {"coreml", "mlx", "torch-cpu", "torch-mps", "llamacpp"})
        for engine_id in ("coreml", "torch-cpu"):
            self.assertFalse(result[engine_id].available)
            self.assertIn("probe failed", result[engine_id].reason)
        # Unprobed engines are never silently claimed available.
        self.assertFalse(result["mlx"].available)
        self.assertEqual(result["mlx"].reason, "not probed")

    def test_probe_overrides_shape_and_flags(self):
        result = probe_capabilities({
            "coreml": True,
            "llamacpp": {"available": True, "version": "9", "devices": ["cpu"],
                         "crashIsolated": True},
            "mps": lambda: RuntimeCapabilities("torch-mps", True, devices=("mps",)),
        })
        self.assertTrue(result["coreml"].available)
        self.assertTrue(result["torch-mps"].available)  # alias resolved
        data = result["llamacpp"].to_dict()
        self.assertEqual(data["engine"], "llamacpp")
        self.assertTrue(data["crashIsolated"])
        self.assertEqual(data["devices"], ["cpu"])
        self.assertFalse(result["mlx"].available)

    def test_empty_overrides_all_unavailable(self):
        result = probe_capabilities({})
        self.assertTrue(all(not c.available for c in result.values()))

    def test_default_spec_probes_do_not_raise(self):
        # Real find_spec-based probes (torch-mps excluded: it imports
        # torch to check the backend; covered by injected-probe tests).
        probes = runtime_module._default_probes()
        for engine_id in ("coreml", "mlx", "torch-cpu", "llamacpp"):
            capability = probes[engine_id]()
            self.assertIsInstance(capability, RuntimeCapabilities)
            self.assertEqual(capability.engine, engine_id)
            self.assertIsInstance(capability.available, bool)
        self.assertTrue(probes["llamacpp"]().crash_isolated)


class PersistentSessionTests(unittest.TestCase):
    def session(self, engine):
        return PersistentEngineSession(engine, capabilities=engine.capabilities())

    def test_load_once_same_model_and_policy(self):
        engine = FakeEngine("torch-cpu")
        session = self.session(engine)
        first = session.run("model-a", {"text": "hi"})
        second = session.run("model-a", {"text": "again"})
        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(engine.load_count, 1)
        self.assertEqual(session.loads, 1)
        self.assertEqual(engine.predict_count, 2)
        self.assertEqual(second.output["text"], "again")

    def test_policy_change_reloads_and_closes_previous(self):
        engine = FakeEngine("coreml")
        session = self.session(engine)
        session.run("model-a", {}, policy="all")
        session.run("model-a", {}, policy="cpuOnly")
        self.assertEqual(engine.load_count, 2)
        self.assertEqual(len(engine.closed), 1)

    def test_unavailable_engine_contained_without_load(self):
        engine = FakeEngine("mlx", available=False)
        session = self.session(engine)
        result = session.run("model-a", {})
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(engine.load_count, 0)
        self.assertEqual(engine.predict_count, 0)

    def test_runtime_error_contained_redacted_and_session_survives(self):
        engine = FakeEngine("torch-cpu", behaviour="error")
        session = self.session(engine)
        result = session.run("model-a", {})
        self.assertEqual(result.status, "failed")
        self.assertIn("[redacted]", result.error)
        self.assertNotIn("sig=secret", result.error)
        engine.behaviour = "ok"
        self.assertTrue(session.run("model-a", {}).ok)
        self.assertEqual(engine.load_count, 1)  # plain failure kept session

    def test_memory_error_contained_and_handle_evicted(self):
        engine = FakeEngine("torch-cpu", behaviour="memory")
        session = self.session(engine)
        result = session.run("model-a", {})
        self.assertEqual(result.status, "memory_error")
        self.assertFalse(session.resident)
        engine.behaviour = "ok"
        self.assertTrue(session.run("model-a", {}).ok)
        self.assertEqual(engine.load_count, 2)  # reloaded after eviction

    def test_precancelled_token_never_calls_engine(self):
        engine = FakeEngine("torch-cpu")
        session = self.session(engine)
        token = CancelToken()
        token.cancel()
        result = session.run("model-a", {}, cancel_token=token)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(engine.predict_count, 0)

    def test_hang_times_out_cooperatively(self):
        engine = FakeEngine("torch-cpu", behaviour="hang")
        session = self.session(engine)
        result = session.run("model-a", {}, timeout_s=0.05)
        self.assertEqual(result.status, "timeout")

    def test_hang_cancelled_by_token(self):
        engine = FakeEngine("torch-cpu", behaviour="hang")
        session = self.session(engine)
        token = CancelToken()
        token.cancel()
        result = session.run("model-a", {}, cancel_token=token, timeout_s=5)
        self.assertEqual(result.status, "cancelled")

    def test_late_ok_result_rejected_after_deadline(self):
        engine = FakeEngine("torch-cpu", behaviour="late_ok", delay_s=0.08)
        session = self.session(engine)
        result = session.run("model-a", {}, timeout_s=0.02)
        self.assertEqual(result.status, "timeout")
        self.assertIsNone(result.output)

    def test_bad_output_contained(self):
        engine = FakeEngine("torch-cpu", behaviour="bad_output")
        session = self.session(engine)
        result = session.run("model-a", {})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "invalid_output")

    def test_load_error_contained(self):
        engine = FakeEngine("torch-cpu", behaviour="load_error")
        session = self.session(engine)
        result = session.run("model-a", {})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "load_failed")

    def test_blocked_plan_never_calls_engine(self):
        engine = FakeEngine("torch-cpu")
        session = self.session(engine)
        plan = plan_execution({"status": "blocked", "hasSource": True,
                               "diagnostics": [diag("missing_tokenizer")]},
                              caps(**{"torch-cpu": True}))
        result = session.run("model-a", {}, plan=plan)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(engine.predict_count, 0)

    def test_plan_engine_mismatch_refuses_silent_switch(self):
        engine = FakeEngine("torch-cpu")
        session = self.session(engine)
        plan = plan_execution({"status": "full", "components": ["Model.mlpackage"],
                               "validated": True},
                              caps(coreml=True, **{"torch-cpu": True}))
        self.assertEqual(plan.engine, "coreml")
        result = session.run("model-a", {}, plan=plan)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.error_code, "engine_mismatch")
        self.assertEqual(engine.predict_count, 0)

    def test_result_schema_handoff_blocked_and_fallback_flag(self):
        engine = FakeEngine("torch-cpu")
        session = self.session(engine)
        plan = plan_execution({"status": "alternative", "hasSource": True,
                               "weightFormat": "safetensors"},
                              caps(**{"torch-cpu": True}))
        result = session.run("model-a", {"text": "x"}, plan=plan)
        data = result.to_dict()
        self.assertTrue(result.ok)
        self.assertIsNone(data["handoffOverheadMs"])
        self.assertEqual(data["handoffOverheadStatus"], "blocked")
        self.assertTrue(data["fallback"])
        self.assertEqual(data["executionKind"], "alternative")
        self.assertFalse(data["claimsCoreMLConversion"])
        self.assertFalse(data["plan"]["claimsCoreMLConversion"])


class RoutingTests(unittest.TestCase):
    def test_full_record_routes_coreml_without_conversion_claim(self):
        plan = plan_execution(
            {"status": "full", "components": ["Model.mlpackage"], "validated": True},
            caps(coreml=True))
        self.assertEqual((plan.engine, plan.kind), ("coreml", "coreml"))
        self.assertFalse(plan.manual_lock)
        self.assertFalse(plan.to_dict()["claimsCoreMLConversion"])

    def test_manual_lock_wins_and_survives_primary_failure(self):
        lock = ManualLock("coreml", "cpuAndNeuralEngine")
        plan = plan_execution(
            {"status": "full", "components": ["Model.mlpackage"], "validated": True},
            caps(coreml=True, **{"torch-cpu": True}),
            manual_lock=lock, conversion_outcome="failed",
            primary_failure="ane plan empty")
        self.assertEqual(plan.engine, "coreml")
        self.assertEqual(plan.kind, "coreml")
        self.assertTrue(plan.manual_lock)
        self.assertEqual(plan.policy, "cpuAndNeuralEngine")

    def test_manual_lock_unavailable_blocks_without_silent_switch(self):
        plan = plan_execution(
            {"status": "full", "components": ["Model.mlpackage"], "validated": True},
            caps(**{"torch-cpu": True}),  # coreml unavailable
            manual_lock={"engine": "coreml", "policy": "all"})
        self.assertEqual(plan.engine, "coreml")
        self.assertEqual(plan.kind, "blocked")
        self.assertTrue(plan.manual_lock)
        self.assertFalse(plan.available)

    def test_failed_conversion_routes_alternative_never_coreml(self):
        plan = plan_execution(
            {"status": "full", "components": ["Model.mlpackage"], "validated": True,
             "hasSource": True, "weightFormat": "safetensors"},
            caps(coreml=True, **{"torch-cpu": True}),
            conversion_outcome="failed")
        self.assertEqual((plan.engine, plan.kind), ("torch-cpu", "alternative"))
        data = plan.to_dict()
        self.assertFalse(data["claimsCoreMLConversion"])
        self.assertIsNone(data["handoffOverheadMs"])
        self.assertEqual(data["handoffOverheadStatus"], "blocked")
        self.assertIn("primary_failed_fallback",
                      [d["code"] for d in data["diagnostics"]])

    def test_partial_conversion_is_not_full(self):
        record = {"status": "hybrid", "components": ["Model.mlpackage"],
                  "hasSource": True, "weightFormat": "safetensors"}
        plan = plan_execution(record, caps(coreml=True, **{"torch-cpu": True}),
                              conversion_outcome="partial")
        self.assertEqual(plan.kind, "alternative")
        self.assertIn("partial_conversion_not_full",
                      [d["code"] for d in plan.diagnostics])

    def test_missing_status_never_full_x1(self):
        # Schema-2-style published record with no status (X1): Swift would
        # default this to "full"; the router must not.
        record = {"schema": 2, "hasSource": True, "weightFormat": "safetensors",
                  "components": ["Model.mlpackage"]}
        plan = plan_execution(record, caps(coreml=True, **{"torch-cpu": True}))
        self.assertNotEqual(plan.kind, "coreml")
        self.assertEqual((plan.engine, plan.kind), ("torch-cpu", "alternative"))
        self.assertIn("missing_status_not_runnable",
                      [d["code"] for d in plan.diagnostics])
        # A manual coreml lock cannot promote it either.
        locked = plan_execution(record, caps(coreml=True),
                                manual_lock=ManualLock("coreml"))
        self.assertEqual(locked.kind, "blocked")
        self.assertTrue(locked.manual_lock)

    def test_blocked_gguf_visible_and_routes_llamacpp_fallback(self):
        diagnostics = [diag("unsupported_format_gguf", "GGUF recognized but unsupported")]
        record = {"status": "blocked", "format": "gguf", "hasSource": True,
                  "diagnostics": diagnostics, "diagnostic": "GGUF recognized"}
        plan = plan_execution(record, caps(llamacpp=True))
        self.assertEqual((plan.engine, plan.kind), ("llamacpp", "alternative"))
        self.assertEqual([d["code"] for d in plan.diagnostics],
                         ["unsupported_format_gguf"])  # preserved verbatim
        self.assertFalse(plan.to_dict()["claimsCoreMLConversion"])
        # Without the runtime it stays blocked but visible.
        blocked = plan_execution(record, caps())
        self.assertEqual(blocked.kind, "blocked")
        self.assertIsNone(blocked.engine)
        self.assertEqual([d["code"] for d in blocked.diagnostics],
                         ["unsupported_format_gguf"])

    def test_blocked_mlx_routes_mlx_engine(self):
        record = {"status": "blocked", "weightFormat": "mlx", "hasSource": True,
                  "diagnostics": [diag("unsupported_format_mlx")]}
        plan = plan_execution(record, caps(mlx=True))
        self.assertEqual((plan.engine, plan.kind), ("mlx", "alternative"))

    def test_quantized_blocked_never_auto_routes_torch(self):
        record = {"status": "blocked", "weightFormat": "safetensors",
                  "quantized": True, "hasSource": True,
                  "diagnostics": [diag("quantized_unsupported")]}
        plan = plan_execution(record, caps(**{"torch-cpu": True}))
        self.assertEqual(plan.kind, "blocked")

    def test_custom_code_never_routes_anywhere(self):
        record = {"status": "blocked", "customCode": True, "hasSource": True,
                  "diagnostics": [diag("custom_code_unsupported")]}
        plan = plan_execution(record, caps(mlx=True, **{"torch-cpu": True}),
                              manual_lock=ManualLock("torch-cpu"))
        self.assertEqual(plan.kind, "blocked")
        self.assertTrue(plan.manual_lock)  # lock recorded, not executed

    def test_cgf1_fingerprint_does_not_promote(self):
        record = {"hasSource": True, "weightFormat": "safetensors"}  # no status
        plan = plan_execution(record, caps(coreml=True, **{"torch-cpu": True}),
                              workload_fingerprint="cgf1:deadbeef")
        self.assertNotEqual(plan.kind, "coreml")
        data = plan.to_dict()
        self.assertEqual(data["workloadFingerprint"], "cgf1:deadbeef")
        self.assertEqual(data["workloadFingerprintRole"], "descriptor-only")
        self.assertFalse(data["promotesPastValidation"])

    def test_unknown_status_blocked(self):
        plan = plan_execution({"status": "banana"}, caps(coreml=True))
        self.assertEqual(plan.kind, "blocked")
        self.assertIn("unknown_status", [d["code"] for d in plan.diagnostics])

    def test_alternative_status_routes_source_not_coreml(self):
        record = {"status": "alternative", "hasSource": True,
                  "weightFormat": "safetensors", "components": []}
        plan = plan_execution(record, caps(coreml=True, **{"torch-cpu": True}))
        self.assertEqual((plan.engine, plan.kind), ("torch-cpu", "alternative"))


class StubTextSource:
    """Instrumented SYNTHETIC stand-in for the ``bridge.text_source`` backend.

    The adapter under test (``TextSourceEngine`` + ``PersistentEngineSession``)
    is real; only the weights/backend are synthetic: ``load`` returns a
    sentinel object and ``infer`` echoes its arguments. Counting is done with
    ints (plus test-only recordings), never with real model execution.
    """

    def __init__(self):
        self.model = object()
        self.load_calls = 0
        self.infer_calls = 0
        self.loaded_folders = []
        self.infer_model_ids = set()
        self.last_infer = None
        self.behaviour = "ok"
        self.on_infer = None

    def load(self, folder, task):
        self.load_calls += 1
        self.loaded_folders.append((str(folder), task))
        if self.behaviour == "load_error":
            raise RuntimeError("stub load failure")
        return self.model

    def infer(self, source, task, text, limit, length, model=None):
        self.infer_calls += 1
        self.infer_model_ids.add(id(model))
        self.last_infer = {"source": str(source), "task": task, "text": text,
                           "limit": limit, "length": length, "model": model}
        if self.on_infer is not None:
            self.on_infer()
        if self.behaviour == "error":
            raise RuntimeError("stub infer failure")
        if self.behaviour == "memory":
            raise MemoryError("stub memory exhausted")
        if self.behaviour == "bad_output":
            return ["not", "a", "mapping"]
        if self.behaviour == "slow":
            time.sleep(0.05)
        return {"text": text, "outputTokens": 0, "task": task,
                "length": length, "limit": limit}


class TextSourceEngineTests(unittest.TestCase):
    """Real TextSourceEngine adapter over an instrumented synthetic backend.

    These tests prove load-once reuse, containment, cancellation/timeout and
    the 100-request soak through the REAL adapter + session code. They do
    not execute real weights (labeled synthetic); see
    RealModelTextSourceTests for the real-model reuse check.
    """

    def make(self, stub=None, *, task="embedding", length=8, available=True):
        stub = stub or StubTextSource()
        engine = TextSourceEngine(task, length, text_source=stub,
                                  available=available)
        return stub, engine, PersistentEngineSession(engine)

    def test_load_once_reuse_across_repeated_requests(self):
        stub, engine, session = self.make()
        results = [session.run("/tmp/src", {"text": f"req-{i}", "limit": 3})
                   for i in range(3)]
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual(stub.load_calls, 1)
        self.assertEqual(engine.load_count, 1)
        self.assertEqual(session.loads, 1)
        self.assertEqual(stub.infer_calls, 3)
        self.assertEqual(engine.predict_count, 3)
        self.assertEqual(stub.infer_model_ids, {id(stub.model)})
        self.assertEqual(stub.loaded_folders, [("/tmp/src", "embedding")])
        self.assertEqual(stub.last_infer["task"], "embedding")
        self.assertEqual(stub.last_infer["length"], 8)
        self.assertEqual(results[1].output["text"], "req-1")
        self.assertTrue(session.resident)

    def test_direct_predict_uses_resident_model_and_close_releases(self):
        stub, engine, _session = self.make()
        handle = engine.load("/tmp/src")
        self.assertIs(handle["model"], stub.model)
        out = engine.predict(handle, {"text": "hi", "limit": 2})
        self.assertEqual(out["text"], "hi")
        self.assertIs(stub.last_infer["model"], stub.model)
        engine.close(handle)
        self.assertIsNone(handle["model"])
        self.assertEqual(engine.close_count, 1)
        engine.close(handle)  # idempotent: no double release/count
        self.assertEqual(engine.close_count, 1)

    def test_unload_releases_and_next_run_reloads(self):
        stub, engine, session = self.make()
        handle = session.load("/tmp/src")
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        session.unload()
        self.assertFalse(session.resident)
        self.assertIsNone(handle["model"])
        self.assertEqual(engine.close_count, 1)
        self.assertTrue(session.run("/tmp/src", {"text": "y"}).ok)
        self.assertEqual(stub.load_calls, 2)
        session.unload()
        session.unload()  # destroying an empty session is a no-op
        self.assertEqual(engine.close_count, 2)

    def test_policy_change_reloads_and_closes_previous(self):
        stub, engine, session = self.make()
        session.run("/tmp/src", {"text": "a"}, policy="cpuOnly")
        session.run("/tmp/src", {"text": "b"}, policy="other")
        self.assertEqual(stub.load_calls, 2)
        self.assertEqual(engine.close_count, 1)

    def test_package_folder_resolves_nested_source_dir(self):
        stub, _engine, session = self.make()
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            source = package / "source"
            source.mkdir()
            (source / "config.json").write_text("{}")
            result = session.run(str(package), {"text": "hi"})
            self.assertTrue(result.ok)
            self.assertEqual(stub.loaded_folders, [(str(source), "embedding")])

    def test_load_failure_contained_then_recovers(self):
        stub = StubTextSource()
        stub.behaviour = "load_error"
        stub, engine, session = self.make(stub)
        result = session.run("/tmp/src", {"text": "x"})
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_code, "load_failed")
        self.assertFalse(session.resident)
        self.assertEqual(stub.infer_calls, 0)
        stub.behaviour = "ok"
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        self.assertEqual(stub.load_calls, 2)

    def test_unavailable_engine_never_loads(self):
        stub, engine, session = self.make(available=False)
        result = session.run("/tmp/src", {"text": "x"})
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(stub.load_calls, 0)
        self.assertEqual(stub.infer_calls, 0)

    def test_construction_rejects_unknown_task_length_and_engine(self):
        stub = StubTextSource()
        with self.assertRaises(ValueError):
            TextSourceEngine("banana", 8, text_source=stub)
        for bad_length in (0, -1, True, "8", None):
            with self.assertRaises(ValueError):
                TextSourceEngine("embedding", bad_length, text_source=stub)
        with self.assertRaises(ValueError):
            TextSourceEngine("embedding", 8, text_source=stub, engine_id="mlx")
        # Aliases that the frozen router maps to torch-cpu are accepted.
        engine = TextSourceEngine("embedding", 8, text_source=stub,
                                  engine_id="source", available=True)
        self.assertEqual(engine.engine_id, "torch-cpu")
        self.assertTrue(engine.capabilities().available)
        self.assertTrue(engine.capabilities().persistent_session)

    def test_invalid_requests_never_reach_infer_and_session_survives(self):
        stub, engine, session = self.make()
        self.assertTrue(session.run("/tmp/src", {"text": "ok"}).ok)
        self.assertEqual(stub.infer_calls, 1)
        for bad_request in ({}, {"text": ""}, {"text": 123}, {"text": None},
                            {"text": "x", "limit": 0},
                            {"text": "x", "limit": True},
                            {"text": "x", "limit": "3"}):
            result = session.run("/tmp/src", bad_request)
            self.assertEqual(result.status, "failed", bad_request)
            self.assertEqual(stub.infer_calls, 1, bad_request)
        non_mapping = session.run("/tmp/src", ["not", "a", "mapping"])
        self.assertEqual(non_mapping.status, "failed")
        self.assertEqual(non_mapping.error_code, "invalid_request")
        self.assertTrue(session.resident)
        self.assertEqual(stub.load_calls, 1)  # failures kept the resident model
        self.assertTrue(session.run("/tmp/src", {"text": "again"}).ok)

    def test_invalid_output_contained_and_session_survives(self):
        stub, engine, session = self.make()
        stub.behaviour = "bad_output"
        result = session.run("/tmp/src", {"text": "x"})
        self.assertEqual(result.status, "failed")
        self.assertTrue(session.resident)
        stub.behaviour = "ok"
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        self.assertEqual(stub.load_calls, 1)

    def test_ordinary_error_survives_memory_error_evicts(self):
        stub, engine, session = self.make()
        stub.behaviour = "error"
        result = session.run("/tmp/src", {"text": "x"})
        self.assertEqual(result.status, "failed")
        self.assertTrue(session.resident)
        stub.behaviour = "ok"
        closes_before = engine.close_count
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        self.assertEqual(stub.load_calls, 1)  # ordinary failure kept session
        stub.behaviour = "memory"
        result = session.run("/tmp/src", {"text": "x"})
        self.assertEqual(result.status, "memory_error")
        self.assertFalse(session.resident)
        self.assertEqual(engine.close_count, closes_before + 1)
        stub.behaviour = "ok"
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        self.assertEqual(stub.load_calls, 2)  # reloaded after eviction

    def test_precancelled_and_cancel_during_infer(self):
        stub, engine, session = self.make()
        token = CancelToken()
        token.cancel()
        result = session.run("/tmp/src", {"text": "x"}, cancel_token=token)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(stub.infer_calls, 0)
        self.assertEqual(stub.load_calls, 0)
        # Cancellation arriving while infer runs is honored cooperatively
        # at the adapter boundary: the output is discarded, session kept.
        token2 = CancelToken()
        stub.on_infer = token2.cancel
        result = session.run("/tmp/src", {"text": "x"}, cancel_token=token2)
        self.assertEqual(result.status, "cancelled")
        self.assertIsNone(result.output)
        self.assertTrue(session.resident)
        stub.on_infer = None
        self.assertTrue(session.run("/tmp/src", {"text": "x"}).ok)
        self.assertEqual(stub.load_calls, 1)

    def test_timeout_before_infer_and_late_return_discarded(self):
        stub, engine, session = self.make()
        handle = engine.load("/tmp/src")
        with self.assertRaises(EngineTimeout):
            engine.predict(handle, {"text": "x"}, deadline=time.monotonic() - 1)
        self.assertEqual(stub.infer_calls, 0)
        stub.behaviour = "slow"
        result = session.run("/tmp/src", {"text": "x"}, timeout_s=0.01)
        self.assertEqual(result.status, "timeout")
        self.assertIsNone(result.output)
        self.assertTrue(session.resident)

    def test_unknown_engine_plan_refused_no_silent_switch(self):
        stub, engine, session = self.make()
        plan = ExecutionPlan(engine="unknown-engine", policy="default",
                             kind="alternative")
        result = session.run("/tmp/src", {"text": "x"}, plan=plan)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.error_code, "engine_mismatch")
        self.assertEqual(stub.load_calls, 0)
        self.assertEqual(stub.infer_calls, 0)

    def test_manual_lock_authoritative_through_session(self):
        stub, engine, session = self.make()
        record = {"status": "full", "components": ["Model.mlpackage"],
                  "validated": True, "hasSource": True,
                  "weightFormat": "safetensors"}
        locked = plan_execution(
            record, caps(coreml=True, **{"torch-cpu": True}),
            manual_lock=ManualLock("torch-cpu", "cpuOnly"),
            conversion_outcome="failed", primary_failure="primary failed")
        self.assertEqual((locked.engine, locked.kind), ("torch-cpu", "alternative"))
        self.assertTrue(locked.manual_lock)
        result = session.run("/tmp/src", {"text": "x"}, plan=locked)
        self.assertTrue(result.ok)
        data = result.to_dict()
        self.assertTrue(data["fallback"])
        self.assertFalse(data["claimsCoreMLConversion"])
        self.assertIsNone(data["handoffOverheadMs"])
        self.assertEqual(data["handoffOverheadStatus"], "blocked")
        # A locked-but-unavailable engine blocks; it never switches to torch.
        blocked = plan_execution(
            record, caps(**{"torch-cpu": True}),
            manual_lock=ManualLock("coreml", "all"))
        self.assertEqual(blocked.kind, "blocked")
        result = session.run("/tmp/src", {"text": "x"}, plan=blocked)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(stub.infer_calls, 1)  # only the locked ok run above

    def test_failed_primary_transitions_explicitly_to_alternative(self):
        stub, engine, session = self.make()
        record = {"status": "full", "components": ["Model.mlpackage"],
                  "validated": True, "hasSource": True,
                  "weightFormat": "safetensors"}
        primary = plan_execution(record, caps(coreml=True, **{"torch-cpu": True}))
        self.assertEqual(primary.engine, "coreml")
        refused = session.run("/tmp/src", {"text": "x"}, plan=primary)
        self.assertEqual(refused.status, "unavailable")
        self.assertEqual(refused.error_code, "engine_mismatch")
        self.assertEqual(stub.infer_calls, 0)  # no silent engine switch
        alternative = plan_execution(
            record, caps(coreml=True, **{"torch-cpu": True}),
            conversion_outcome="failed", primary_failure="primary failed")
        self.assertEqual((alternative.engine, alternative.kind),
                         ("torch-cpu", "alternative"))
        result = session.run("/tmp/src", {"text": "x"}, plan=alternative)
        self.assertTrue(result.ok)
        self.assertTrue(result.to_dict()["fallback"])
        self.assertFalse(result.to_dict()["claimsCoreMLConversion"])

    def test_soak_100_requests_load_once_no_unbounded_state(self):
        stub, engine, session = self.make()

        def retained_sizes(obj):
            # Production session/engine must not accumulate per-request
            # collections. The injected stub is test instrumentation and
            # is excluded by name.
            return {name: len(value) for name, value in vars(obj).items()
                    if isinstance(value, (list, dict, set))
                    and name != "_text_source"}

        # Baseline is taken after the first (loading) request so the one
        # resident handle is part of the baseline; retained collections
        # must then stay constant over the remaining 99 requests.
        first = session.run("/tmp/src", {"text": "soak-0"})
        self.assertTrue(first.ok, first.error)
        session_sizes_before = retained_sizes(session)
        engine_sizes_before = retained_sizes(engine)
        for i in range(1, 100):
            result = session.run("/tmp/src", {"text": f"soak-{i}"})
            self.assertTrue(result.ok, i)
            self.assertEqual(result.output["text"], f"soak-{i}")
        self.assertEqual(stub.load_calls, 1)
        self.assertEqual(engine.load_count, 1)
        self.assertEqual(session.loads, 1)
        self.assertEqual(stub.infer_calls, 100)
        self.assertEqual(engine.predict_count, 100)
        self.assertEqual(stub.infer_model_ids, {id(stub.model)})
        self.assertEqual(engine.close_count, 0)
        self.assertEqual(retained_sizes(session), session_sizes_before)
        self.assertEqual(retained_sizes(engine), engine_sizes_before)
        session.unload()
        self.assertEqual(engine.close_count, 1)
        self.assertFalse(session.resident)


class RealModelTextSourceTests(unittest.TestCase):
    """Real-model reuse check with a SYNTHETIC tiny Bert fixture.

    Random-initialized tiny Bert weights built locally (mirrors
    test_modalities.TextFallbackTests): real transformers/torch execution
    through the real ``bridge.text_source`` backend, but no downloaded
    checkpoint. Skipped when torch/transformers/tokenizers unavailable.
    """

    def test_real_tiny_bert_load_once_reuse(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
            from transformers import BertConfig, BertModel
        except ImportError:
            self.skipTest("Requires Transformers, torch and tokenizers")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            config = BertConfig(vocab_size=8, hidden_size=8,
                                intermediate_size=16, num_hidden_layers=1,
                                num_attention_heads=2,
                                max_position_embeddings=16)
            BertModel(config, add_pooling_layer=False).eval().save_pretrained(
                src, safe_serialization=True)
            tok = Tokenizer(models.WordLevel(
                {"[UNK]": 0, "hello": 1, "test": 2, "again": 3, "[PAD]": 4},
                unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(src / "tokenizer.json"))
            engine = TextSourceEngine("embedding", 8)
            session = PersistentEngineSession(engine)
            handle = session.load(str(src))
            for _ in range(3):
                result = session.run(str(src), {"text": "hello test"})
                self.assertTrue(result.ok, result.error)
                self.assertEqual(len(result.output["vector"]), 8)
            self.assertEqual(engine.load_count, 1)
            self.assertEqual(session.loads, 1)
            self.assertEqual(engine.predict_count, 3)
            session.unload()
            self.assertFalse(session.resident)
            self.assertIsNone(handle["model"])


class SubprocessContainmentTests(unittest.TestCase):
    def test_subprocess_ok(self):
        result = run_fake_engine_subprocess("torch-cpu", "m", {"text": "hi"},
                                            behaviour="ok", timeout_s=10)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output["text"], "hi")

    def test_subprocess_abort_is_crash_and_parent_survives(self):
        result = run_fake_engine_subprocess("llamacpp", "m", {},
                                            behaviour="abort", timeout_s=10)
        self.assertEqual(result.status, "crash")
        self.assertIsNotNone(result.error_code)
        # Parent process is unaffected and can still run in-process work.
        engine = FakeEngine("torch-cpu")
        session = PersistentEngineSession(engine, capabilities=engine.capabilities())
        self.assertTrue(session.run("m", {"text": "after"}).ok)

    def test_subprocess_hard_timeout_kills_hung_engine(self):
        result = run_fake_engine_subprocess("llamacpp", "m", {},
                                            behaviour="hang", timeout_s=0.5)
        self.assertEqual(result.status, "timeout")

    def test_subprocess_memory_error_classified(self):
        result = run_fake_engine_subprocess("torch-cpu", "m", {},
                                            behaviour="memory", timeout_s=10)
        self.assertEqual(result.status, "memory_error")


if __name__ == "__main__":
    unittest.main()
