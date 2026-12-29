"""Hybrid execution runtime contracts: capabilities, sessions, routing.

Agent 05 slice (see docs/agents/AGENT-05.md). This module implements the
Python side of the Hermes-owned ExecutionPlan / RuntimeCapabilities
contracts in docs/INTERFACES.md v0.1, plus a persistent-session interface
with failure containment. It is stdlib-only at import time and loads no
model weights itself: real text execution is delegated lazily by
``TextSourceEngine`` to ``bridge.text_source`` (whose torch/transformers
imports stay inside that module's functions). ``FakeEngine`` here is the
test/simulation engine used to prove containment semantics and to drive
the subprocess crash simulation. ``TextSourceEngine`` is the only real
engine wired in this module; no Core ML/MLX/llamacpp engine is exposed
as wired here.

Non-negotiable semantics encoded here:

- An unavailable engine never crashes the caller: capability probing
  catches every probe failure, and session runs return a classified
  ``RuntimeResult`` instead of raising engine exceptions.
- Manual locks are authoritative across failures and retries. A lock is
  never silently dropped or switched away from because an engine failed
  or is unavailable; the plan stays pinned to the locked engine and is
  reported blocked/unavailable instead.
- Fallback (alternative) execution is reported as ``kind="alternative"``
  with ``claimsCoreMLConversion=False`` -- never as Core ML conversion.
  Even a Core ML *execution* plan carries ``claimsCoreMLConversion=False``
  (executing a package is not converting a checkpoint).
- Blocked records stay visible with their diagnostics (Hermes R4):
  routing preserves the Agent 01 diagnostic list verbatim in the plan.
- X1: a missing/``None`` published ``status`` is never treated as
  runnable or ``"full"`` (Swift ``Model.swift`` defaults schema-2 missing
  status to ``"full"``; this router must not). Missing status can at
  most route to an available alternative engine from retained source.
- A ``cgf1:`` workload fingerprint is a descriptor only (R5). It is
  carried on the plan for identification but never promotes a record
  past validation, status, or capability gates.
- The result schema carries ``handoffOverheadMs`` /
  ``handoffOverheadStatus="blocked"``: the field exists, the measured
  value stays BLOCKED until a Hermes benchmark window.
"""

import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

__all__ = [
    "KNOWN_ENGINES",
    "CancelToken",
    "EngineCancelled",
    "EngineTimeout",
    "EngineUnavailable",
    "ExecutionPlan",
    "FakeEngine",
    "InferenceEngine",
    "ManualLock",
    "PersistentEngineSession",
    "RuntimeCapabilities",
    "RuntimeResult",
    "TextSourceEngine",
    "default_policy",
    "normalize_engine_id",
    "normalize_manual_lock",
    "plan_execution",
    "probe_capabilities",
    "run_fake_engine_subprocess",
    "sanitize_error",
]

# Canonical engine ids. ``mps`` is the torch MPS backend, so it is a
# distinct capability flag from ``torch-cpu``.
KNOWN_ENGINES = ("coreml", "mlx", "torch-cpu", "torch-mps", "llamacpp")

_ENGINE_ALIASES = {
    "mps": "torch-mps",
    "torchmps": "torch-mps",
    "torch_mps": "torch-mps",
    "torch_cpu": "torch-cpu",
    "torchcpu": "torch-cpu",
    "cpu": "torch-cpu",
    "source": "torch-cpu",
    "transformers": "torch-cpu",
    "llama.cpp": "llamacpp",
    "llama_cpp": "llamacpp",
    "llama-cpp": "llamacpp",
}

_WEIGHT_FORMATS = {"gguf", "mlx", "pytorch", "safetensors", "safetensors-sharded"}

# Weight format -> the alternative engine that can execute it as-is.
# Deliberately narrow: GGUF only via llamacpp, MLX only via mlx.
_FORMAT_TO_ALTERNATIVE = {"gguf": "llamacpp", "mlx": "mlx"}


def normalize_engine_id(engine):
    """Return the canonical engine id for ``engine`` (aliases resolved)."""
    text = str(engine).strip().lower()
    return _ENGINE_ALIASES.get(text, text)


def default_policy(engine):
    """Default compute policy string for an engine id."""
    engine_id = normalize_engine_id(engine)
    return {
        "coreml": "all",
        "torch-cpu": "cpuOnly",
        "torch-mps": "mps",
    }.get(engine_id, "default")


def sanitize_error(message):
    """Redact secrets from an error string, mirroring Python/worker.py.

    Hub exceptions can include bearer tokens or temporary signed download
    URLs; strip both and truncate to the worker's 1000-character budget.
    """
    text = str(message or "")
    text = re.sub(r"hf_[A-Za-z0-9]{8,}", "[redacted]", text)
    text = re.sub(r"(https?://[^?\s]+)\?\S+", r"\1", text)
    return text[:1000]


class EngineUnavailable(RuntimeError):
    """The requested engine/runtime is not available."""


class EngineCancelled(RuntimeError):
    """Cooperative cancellation was requested."""


class EngineTimeout(RuntimeError):
    """Cooperative deadline exceeded inside an engine."""


class CancelToken:
    """Thread-safe cooperative cancellation flag passed to engines."""

    def __init__(self):
        self._event = threading.Event()

    def cancel(self):
        self._event.set()

    @property
    def cancelled(self):
        return self._event.is_set()

    # Alias matching common token spellings.
    @property
    def is_cancelled(self):
        return self._event.is_set()

    def check(self):
        if self._event.is_set():
            raise EngineCancelled("cancelled")


@dataclass(frozen=True)
class RuntimeCapabilities:
    """RuntimeCapabilities v0.1: {engine, available, version, devices,
    persistentSession, crashIsolated} plus an optional reason."""

    engine: str
    available: bool
    version: str | None = None
    devices: tuple = ()
    persistent_session: bool = False
    crash_isolated: bool = False
    reason: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "engine", normalize_engine_id(self.engine))
        object.__setattr__(self, "devices", tuple(self.devices or ()))

    def to_dict(self):
        return {
            "engine": self.engine,
            "available": bool(self.available),
            "version": self.version,
            "devices": list(self.devices),
            "persistentSession": bool(self.persistent_session),
            "crashIsolated": bool(self.crash_isolated),
            "reason": self.reason,
        }


def _spec_version(package):
    """(spec_present, version) without importing the package."""
    try:
        present = importlib.util.find_spec(package) is not None
    except Exception:
        present = False
    version = None
    if present:
        try:
            version = importlib.metadata.version(package)
        except Exception:
            version = None
    return present, version


def _default_probes():
    """Real capability probes. Each is wrapped by probe_capabilities, so
    a probe failure degrades to ``available=False`` and never raises."""

    def coreml():
        present, version = _spec_version("coremltools")
        return RuntimeCapabilities(
            "coreml", present, version,
            devices=("cpu", "gpu", "ane") if present else (),
            persistent_session=True, crash_isolated=False,
            reason=None if present else "coremltools package not found")

    def mlx():
        present, version = _spec_version("mlx")
        return RuntimeCapabilities(
            "mlx", present, version,
            devices=("gpu",) if present else (),
            persistent_session=True, crash_isolated=False,
            reason=None if present else "mlx package not found")

    def torch_cpu():
        present, version = _spec_version("torch")
        return RuntimeCapabilities(
            "torch-cpu", present, version,
            devices=("cpu",) if present else (),
            persistent_session=True, crash_isolated=False,
            reason=None if present else "torch package not found")

    def torch_mps():
        present, version = _spec_version("torch")
        if not present:
            return RuntimeCapabilities("torch-mps", False, None,
                                       reason="torch package not found")
        try:
            import torch

            available = bool(torch.backends.mps.is_available())
        except Exception:
            available = False
        return RuntimeCapabilities(
            "torch-mps", available, version,
            devices=("mps",) if available else (),
            persistent_session=True, crash_isolated=False,
            reason=None if available else "MPS backend not available")

    def llamacpp():
        present, version = _spec_version("llama_cpp")
        return RuntimeCapabilities(
            "llamacpp", present, version,
            devices=("cpu",) if present else (),
            persistent_session=False, crash_isolated=True,
            reason=None if present else "llama_cpp package not found")

    return {"coreml": coreml, "mlx": mlx, "torch-cpu": torch_cpu,
            "torch-mps": torch_mps, "llamacpp": llamacpp}


def _coerce_capability(engine_id, value):
    """Coerce an injected probe result to RuntimeCapabilities."""
    if isinstance(value, RuntimeCapabilities):
        return value
    if isinstance(value, bool):
        return RuntimeCapabilities(engine_id, value,
                                   persistent_session=engine_id != "llamacpp",
                                   crash_isolated=engine_id == "llamacpp",
                                   reason=None if value else "reported unavailable")
    if isinstance(value, Mapping):
        return RuntimeCapabilities(
            value.get("engine", engine_id),
            bool(value.get("available", False)),
            version=value.get("version"),
            devices=tuple(value.get("devices") or ()),
            persistent_session=bool(value.get("persistentSession", False)),
            crash_isolated=bool(value.get("crashIsolated", False)),
            reason=value.get("reason"))
    raise TypeError(f"unsupported capability probe result for {engine_id!r}")


def probe_capabilities(overrides=None):
    """Probe every known engine; never raises.

    ``overrides`` maps engine id to a probe callable, a bool, a dict, or
    a RuntimeCapabilities (used by tests and by lead wiring). When
    overrides are supplied, engines absent from the map are reported
    unavailable with reason ``"not probed"`` -- an unprobed engine is
    never silently claimed available. Any probe exception is contained
    as ``available=False`` with the exception class as the reason.
    """
    if overrides is None:
        probes = _default_probes()
        probed = set(KNOWN_ENGINES)
    else:
        probes = {}
        probed = set()
        for engine_id, value in dict(overrides).items():
            canonical = normalize_engine_id(engine_id)
            probed.add(canonical)
            if callable(value):
                probes[canonical] = value
            else:
                probes[canonical] = (lambda v: lambda: v)(value)
    capabilities = {}
    for engine_id in KNOWN_ENGINES:
        if engine_id not in probed:
            capabilities[engine_id] = RuntimeCapabilities(
                engine_id, False, reason="not probed")
            continue
        try:
            capabilities[engine_id] = _coerce_capability(
                engine_id, probes[engine_id]())
        except Exception as exc:  # containment: probing must never crash
            capabilities[engine_id] = RuntimeCapabilities(
                engine_id, False, reason=sanitize_error(
                    f"probe failed: {type(exc).__name__}"))
    return capabilities


@dataclass(frozen=True)
class ManualLock:
    """A user's authoritative engine+policy lock (Swift EngineChoice)."""

    engine: str
    policy: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "engine", normalize_engine_id(self.engine))
        if not self.policy:
            object.__setattr__(self, "policy", default_policy(self.engine))

    def to_dict(self):
        return {"engine": self.engine, "policy": self.policy}


def normalize_manual_lock(value):
    """Coerce a lock spec (ManualLock/dict/tuple) to ManualLock or None."""
    if value is None:
        return None
    if isinstance(value, ManualLock):
        return value
    if isinstance(value, Mapping):
        if not value.get("engine"):
            return None
        return ManualLock(value["engine"], value.get("policy"))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return ManualLock(value[0], value[1])
    engine = getattr(value, "engine", None)
    if engine:
        return ManualLock(engine, getattr(value, "policy", None))
    raise ValueError("manual lock must name an engine")


@dataclass
class ExecutionPlan:
    """ExecutionPlan v0.1: engine + policy + manual-lock flag, plus the
    routing class. ``kind`` is ``coreml`` (primary Core ML execution),
    ``alternative`` (fallback execution, never a conversion claim), or
    ``blocked`` (no execution planned; diagnostics stay visible)."""

    engine: str | None
    policy: str
    kind: str
    manual_lock: bool = False
    locked_engine: str | None = None
    available: bool = False
    reason: str = ""
    diagnostics: list = field(default_factory=list)
    weight_format: str = "unknown"
    validated: bool = False
    workload_fingerprint: str | None = None
    conversion_outcome: str | None = None

    def __post_init__(self):
        if self.engine:
            self.engine = normalize_engine_id(self.engine)
        if self.locked_engine:
            self.locked_engine = normalize_engine_id(self.locked_engine)
        self.diagnostics = [dict(d) if isinstance(d, Mapping) else
                            {"code": "diagnostic", "message": str(d)}
                            for d in (self.diagnostics or [])]

    @property
    def is_fallback(self):
        return self.kind == "alternative"

    def to_dict(self):
        data = {
            "schemaVersion": 1,
            "engine": self.engine,
            "policy": self.policy,
            "manualLock": bool(self.manual_lock),
            "lockedEngine": self.locked_engine,
            "kind": self.kind,
            "available": bool(self.available),
            "reason": self.reason,
            "diagnostics": [dict(d) for d in self.diagnostics],
            "weightFormat": self.weight_format,
            "validated": bool(self.validated),
            "conversionOutcome": self.conversion_outcome,
            # Fallback execution is never Core ML conversion coverage,
            # and an execution plan never claims a conversion happened.
            "claimsCoreMLConversion": False,
            "promotesPastValidation": False,
            "handoffOverheadMs": None,
            "handoffOverheadStatus": "blocked",
        }
        if self.workload_fingerprint is not None:
            data["workloadFingerprint"] = self.workload_fingerprint
            data["workloadFingerprintRole"] = "descriptor-only"
        return data


@dataclass
class RuntimeResult:
    """One contained execution outcome. Engine failures are classified
    here, never raised through the session API."""

    status: str  # ok|failed|cancelled|timeout|memory_error|unavailable|blocked|crash
    engine: str | None = None
    output: dict | None = None
    error: str | None = None
    error_code: str | None = None
    elapsed_ms: float = 0.0
    plan: ExecutionPlan | None = None
    diagnostics: list = field(default_factory=list)

    @property
    def ok(self):
        return self.status == "ok"

    def to_dict(self):
        plan = self.plan.to_dict() if self.plan is not None else None
        return {
            "status": self.status,
            "engine": self.engine,
            "result": self.output,
            "output": self.output,
            "error": self.error,
            "errorCode": self.error_code,
            "elapsedMilliseconds": self.elapsed_ms,
            "plan": plan,
            "executionKind": self.plan.kind if self.plan else None,
            "fallback": bool(self.plan and self.plan.kind == "alternative"),
            "claimsCoreMLConversion": False,
            "diagnostics": [dict(d) for d in self.diagnostics],
            "handoffOverheadMs": None,
            "handoffOverheadStatus": "blocked",
        }


class InferenceEngine(Protocol):
    """Unified engine protocol consumed by PersistentEngineSession."""

    engine_id: str

    def load(self, model_ref: str) -> Any:
        """Load a model once; return an opaque session handle."""
        ...

    def predict(self, handle: Any, request: Mapping, *,
                cancel_token: CancelToken | None = None,
                deadline: float | None = None) -> Mapping:
        """Run one request against a loaded handle (cooperative)."""
        ...

    def close(self, handle: Any) -> None:
        """Release a handle obtained from load()."""
        ...


def _check_cooperative(cancel_token, deadline):
    if cancel_token is not None and cancel_token.cancelled:
        raise EngineCancelled("cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise EngineTimeout("deadline exceeded")


class FakeEngine:
    """Programmable in-process fake engine for tests and simulation.

    Behaviours: ``ok`` (optionally delayed), ``slow`` (delayed ok),
    ``late_ok`` (returns ok after the delay ignoring deadline, to prove
    post-hoc timeout rejection), ``hang`` (polls cancellation/deadline
    forever), ``error``, ``memory``, ``abort`` (SIGABRT -- only safe in a
    subprocess), ``bad_output``, ``load_error``. ``behaviour`` is mutable
    so a test can flip a live session between runs.
    """

    BEHAVIOURS = {"ok", "slow", "late_ok", "hang", "error", "memory",
                  "abort", "bad_output", "load_error"}

    def __init__(self, engine_id="torch-cpu", *, behaviour="ok", delay_s=0.0,
                 available=True, version="fake-1", devices=(),
                 persistent_session=True, crash_isolated=False, output=None):
        if behaviour not in self.BEHAVIOURS:
            raise ValueError(f"unknown fake behaviour {behaviour!r}")
        self.engine_id = normalize_engine_id(engine_id)
        self.behaviour = behaviour
        self.delay_s = float(delay_s)
        self._capabilities = RuntimeCapabilities(
            self.engine_id, available, version, devices=tuple(devices),
            persistent_session=persistent_session,
            crash_isolated=crash_isolated,
            reason=None if available else "fake engine unavailable")
        self._output = output
        self.load_count = 0
        self.predict_count = 0
        self.closed = []

    def capabilities(self):
        return self._capabilities

    def load(self, model_ref):
        if not self._capabilities.available:
            raise EngineUnavailable(
                f"{self.engine_id} runtime is unavailable")
        if self.behaviour == "load_error":
            raise RuntimeError("fake load failure hf_1234567890")
        self.load_count += 1
        return {"engine": self.engine_id, "model": str(model_ref),
                "seq": self.load_count}

    def _wait(self, seconds, cancel_token, deadline, ignore_deadline=False):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not ignore_deadline:
                _check_cooperative(cancel_token, deadline)
            time.sleep(min(0.005, max(0.0, end - time.monotonic())))
        if not ignore_deadline:
            _check_cooperative(cancel_token, deadline)
        elif cancel_token is not None and cancel_token.cancelled:
            raise EngineCancelled("cancelled")

    def predict(self, handle, request, *, cancel_token=None, deadline=None):
        self.predict_count += 1
        behaviour = self.behaviour
        if behaviour == "abort":
            os.abort()
        if behaviour == "error":
            raise RuntimeError(
                "fake engine boom hf_1234567890 "
                "https://example.test/model?sig=secret")
        if behaviour == "memory":
            raise MemoryError("fake memory exhausted")
        if behaviour == "bad_output":
            return ["not", "a", "mapping"]
        if behaviour == "hang":
            while True:
                _check_cooperative(cancel_token, deadline)
                time.sleep(0.005)
        if behaviour in ("slow", "late_ok"):
            self._wait(self.delay_s, cancel_token, deadline,
                       ignore_deadline=behaviour == "late_ok")
        elif self.delay_s:
            self._wait(self.delay_s, cancel_token, deadline)
        else:
            _check_cooperative(cancel_token, deadline)
        if self._output is not None:
            return dict(self._output)
        return {"text": str(request.get("text", "")) if isinstance(request, Mapping) else "",
                "engine": self.engine_id,
                "model": handle.get("model") if isinstance(handle, Mapping) else None}

    def close(self, handle):
        self.closed.append(handle)


class TextSourceEngine:
    """Real ``InferenceEngine`` adapter over ``bridge.text_source``.

    This is the one genuinely wired engine in this module: it executes
    retained text checkpoints on the torch CPU backend (canonical engine
    id ``torch-cpu``; the frozen ``source``/``transformers`` aliases map
    here). It is alternative/source execution only -- routing it through
    ``plan_execution`` yields ``kind="alternative"`` and
    ``claimsCoreMLConversion=False``; this adapter itself never claims a
    Core ML conversion.

    Contract with the session:

    - ``load(model_ref)`` calls ``text_source.load(source_folder, task)``
      exactly once per call. ``PersistentEngineSession`` keys residency by
      (model_ref, policy), so repeated runs with the same key reuse the
      resident handle without re-entering this method. ``model_ref`` is
      the source folder (containing ``config.json``/``tokenizer.json``);
      a published package folder whose only config lives under ``source/``
      is resolved to that nested folder. The policy is part of the
      session key but has no distinct text_source meaning and is not
      forwarded.
    - ``predict(handle, request)`` calls
      ``text_source.infer(source, task, text, limit, length, model)``
      with the resident model. ``request`` carries ``text`` (required,
      non-empty string) and ``limit`` (optional positive int, default
      64, mirroring ``text_source.run``); ``task``/``length`` are bound
      at construction because they select the loaded model class and the
      context length, so they must not vary silently per request.
    - ``close(handle)`` drops the resident model reference (idempotent).

    Cooperative cancellation/deadline are checked before and after the
    synchronous ``text_source.infer`` call, and ``PersistentEngineSession``
    additionally discards late results. Honest limitation: an in-flight
    torch forward/generate cannot be interrupted in-process; a cancel or
    deadline arriving during ``infer`` is honored when ``infer`` returns
    (output discarded), not instantly. Hard interruption remains the
    worker-process SIGTERM path owned by Hermes (see the Worker patch
    spec in the Wave 6A Agent B report).

    Only scalar counters are retained (``load_count``/``predict_count``/
    ``close_count``); no per-request outputs or handles accumulate, so a
    long-lived session's retained state does not grow with request count.

    ``text_source`` is an injection seam for tests: pass any object with
    ``load``/``infer`` matching ``bridge.text_source``. The default
    imports the real ``bridge.text_source`` lazily (that module imports
    torch/transformers only inside its functions).
    """

    SUPPORTED_TASKS = ("embedding", "classification", "generation")

    def __init__(self, task, length, *, text_source=None,
                 engine_id="torch-cpu", available=None):
        if task not in self.SUPPORTED_TASKS:
            raise ValueError(
                f"unsupported text task {task!r}; expected one of "
                f"{self.SUPPORTED_TASKS}")
        if isinstance(length, bool) or not isinstance(length, int) \
                or length < 1:
            raise ValueError("length must be a positive int")
        normalized = normalize_engine_id(engine_id)
        if normalized != "torch-cpu":
            raise ValueError(
                "TextSourceEngine executes only via torch-cpu "
                f"(got {engine_id!r}); refusing to expose an unwired engine")
        self.engine_id = normalized
        self.task = task
        self.length = length
        self._text_source = text_source
        self._available = available
        self.load_count = 0
        self.predict_count = 0
        self.close_count = 0

    def _module(self):
        if self._text_source is not None:
            return self._text_source
        try:
            from . import text_source
        except ImportError:  # loaded as a top-level module, not a package
            import bridge.text_source as text_source
        return text_source

    def capabilities(self):
        if self._available is not None:
            return RuntimeCapabilities(
                self.engine_id, bool(self._available),
                version=None, devices=("cpu",) if self._available else (),
                persistent_session=True, crash_isolated=False,
                reason=None if self._available
                else "text source runtime reported unavailable")
        present = {}
        versions = {}
        for package in ("torch", "transformers", "tokenizers"):
            present[package], versions[package] = _spec_version(package)
        missing = [name for name, ok in present.items() if not ok]
        available = not missing
        return RuntimeCapabilities(
            self.engine_id, available,
            version=versions["torch"] or versions["transformers"],
            devices=("cpu",) if available else (),
            persistent_session=True, crash_isolated=False,
            reason=None if available else
            "text source runtime unavailable: missing "
            + ", ".join(missing))

    @staticmethod
    def _resolve_source_folder(folder):
        folder = Path(folder)
        if (folder / "config.json").is_file():
            return folder
        nested = folder / "source"
        if (nested / "config.json").is_file():
            return nested
        return folder  # let the backend produce the precise error

    def load(self, model_ref):
        if isinstance(model_ref, Path):
            folder = model_ref
        elif isinstance(model_ref, str) and model_ref.strip():
            folder = Path(model_ref)
        else:
            raise ValueError(
                "model_ref must be a non-empty source folder path")
        source = self._resolve_source_folder(folder)
        try:
            model = self._module().load(source, self.task)
        except ImportError as exc:
            raise EngineUnavailable(
                f"{self.engine_id} runtime is unavailable: {exc}") from exc
        self.load_count += 1
        return {"source": source, "task": self.task,
                "length": self.length, "model": model}

    def predict(self, handle, request, *, cancel_token=None, deadline=None):
        _check_cooperative(cancel_token, deadline)
        if not isinstance(request, Mapping):
            raise ValueError("request must be a mapping")
        if not isinstance(handle, Mapping) or handle.get("model") is None:
            raise EngineUnavailable(
                "text source model is not resident "
                "(never loaded or already closed)")
        text = request.get("text", "")
        if not isinstance(text, str) or not text:
            raise ValueError("request['text'] must be a non-empty string")
        limit = request.get("limit", 64)
        if isinstance(limit, bool) or not isinstance(limit, int) \
                or limit < 1:
            raise ValueError("request['limit'] must be a positive int")
        _check_cooperative(cancel_token, deadline)
        self.predict_count += 1
        try:
            result = self._module().infer(
                handle["source"], self.task, text, limit, self.length,
                handle["model"])
        except ImportError as exc:
            raise EngineUnavailable(
                f"{self.engine_id} runtime is unavailable: {exc}") from exc
        _check_cooperative(cancel_token, deadline)
        if not isinstance(result, Mapping):
            raise ValueError("text_source.infer returned a non-mapping result")
        return dict(result)

    def close(self, handle):
        if not isinstance(handle, Mapping):
            return
        if handle.get("model") is None:
            return  # already released; close is idempotent
        try:
            handle["model"] = None
        except TypeError:
            return
        self.close_count += 1


class PersistentEngineSession:
    """Load-once persistent session over one engine (actor-like).

    Mirrors the Swift InferenceEngine discipline: at most one handle is
    resident, keyed by (model_ref, policy); loading a different key
    closes the previous handle. ``run`` serializes on an internal lock
    and contains every engine failure as a classified RuntimeResult.
    A MemoryError poisons the handle (evicted, so the next run reloads);
    cancellation, timeout, and ordinary failures keep the session.
    """

    def __init__(self, engine, capabilities=None):
        self.engine = engine
        self.engine_id = normalize_engine_id(
            getattr(engine, "engine_id", "unknown"))
        if capabilities is None and hasattr(engine, "capabilities"):
            try:
                capabilities = engine.capabilities()
            except Exception:
                capabilities = None
        self.capabilities = capabilities
        self._lock = threading.RLock()
        self._key = None
        self._handle = None
        self.loads = 0

    @property
    def resident(self):
        return self._handle is not None

    def _evict_locked(self):
        handle, self._handle, self._key = self._handle, None, None
        if handle is not None:
            try:
                self.engine.close(handle)
            except Exception:
                pass

    def load(self, model_ref, *, policy=None):
        """Return the resident handle, loading once per (model, policy).

        Raises whatever the engine raises on load failure; use ``run``
        for the contained path.
        """
        key = (str(model_ref), policy or default_policy(self.engine_id))
        with self._lock:
            if self._handle is not None and self._key == key:
                return self._handle
            if self.capabilities is not None and not self.capabilities.available:
                raise EngineUnavailable(
                    f"{self.engine_id} runtime is unavailable")
            self._evict_locked()
            handle = self.engine.load(str(model_ref))
            self._handle, self._key = handle, key
            self.loads += 1
            return handle

    def unload(self):
        with self._lock:
            self._evict_locked()

    close = unload

    def run(self, model_ref, request, *, policy=None, timeout_s=None,
            cancel_token=None, plan=None):
        """Run one request; always returns a RuntimeResult, never raises
        for engine failures."""
        start = time.perf_counter()
        diagnostics = [dict(d) for d in plan.diagnostics] if plan else []

        def result(status, output=None, error=None, code=None):
            return RuntimeResult(
                status=status, engine=self.engine_id, output=output,
                error=sanitize_error(error) if error else None,
                error_code=code,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                plan=plan, diagnostics=diagnostics)

        if not isinstance(request, Mapping):
            return result("failed", error="request must be a mapping",
                          code="invalid_request")
        if timeout_s is not None and timeout_s < 0:
            return result("failed", error="timeout_s must be >= 0",
                          code="invalid_request")
        if plan is not None:
            if plan.kind == "blocked":
                return result("blocked",
                              error=plan.reason or "execution plan is blocked",
                              code="blocked_plan")
            if plan.engine and normalize_engine_id(plan.engine) != self.engine_id:
                return result(
                    "unavailable",
                    error=(f"plan engine {plan.engine} does not match "
                           f"session engine {self.engine_id}; "
                           "refusing to switch engines silently"),
                    code="engine_mismatch")
            policy = policy or plan.policy
        if cancel_token is not None and cancel_token.cancelled:
            return result("cancelled", error="cancelled", code="cancelled")
        with self._lock:
            deadline = (time.monotonic() + timeout_s
                        if timeout_s is not None else None)
            try:
                self.load(model_ref, policy=policy)
            except EngineUnavailable as exc:
                return result("unavailable", error=str(exc),
                              code="unavailable")
            except MemoryError as exc:
                return result("memory_error", error=str(exc) or "memory exhausted",
                              code="memory_error")
            except EngineCancelled:
                return result("cancelled", error="cancelled", code="cancelled")
            except EngineTimeout:
                return result("timeout", error="deadline exceeded", code="timeout")
            except Exception as exc:
                return result("failed", error=str(exc) or type(exc).__name__,
                              code="load_failed")
            if cancel_token is not None and cancel_token.cancelled:
                return result("cancelled", error="cancelled", code="cancelled")
            if deadline is not None and time.monotonic() >= deadline:
                return result("timeout", error="deadline exceeded", code="timeout")
            try:
                output = self.engine.predict(
                    self._handle, request,
                    cancel_token=cancel_token, deadline=deadline)
            except EngineCancelled:
                return result("cancelled", error="cancelled", code="cancelled")
            except EngineTimeout:
                return result("timeout", error="deadline exceeded", code="timeout")
            except MemoryError as exc:
                self._evict_locked()
                return result("memory_error",
                              error=str(exc) or "memory exhausted",
                              code="memory_error")
            except EngineUnavailable as exc:
                return result("unavailable", error=str(exc), code="unavailable")
            except Exception as exc:
                return result("failed", error=str(exc) or type(exc).__name__,
                              code="engine_error")
            if deadline is not None and time.monotonic() > deadline:
                # Uncooperative engine returned late: discard the result.
                return result("timeout",
                              error="engine returned after the deadline; "
                                    "result discarded",
                              code="timeout")
            if not isinstance(output, Mapping):
                return result("failed",
                              error="engine returned a non-mapping result",
                              code="invalid_output")
            return result("ok", output=dict(output))


def _capabilities_map(capabilities):
    """Normalize capabilities input to {engine_id: entry}."""
    if capabilities is None:
        return {}
    if isinstance(capabilities, Mapping):
        return {normalize_engine_id(k): v for k, v in capabilities.items()}
    result = {}
    for entry in capabilities:
        engine_id = getattr(entry, "engine", None)
        if engine_id:
            result[normalize_engine_id(engine_id)] = entry
    return result


def _cap_available(caps_map, engine_id):
    entry = caps_map.get(normalize_engine_id(engine_id))
    if entry is None:
        return False
    if isinstance(entry, RuntimeCapabilities):
        return bool(entry.available)
    if isinstance(entry, Mapping):
        return bool(entry.get("available", False))
    return bool(entry)


def _record_diagnostics(record):
    diagnostics = []
    for entry in record.get("diagnostics") or []:
        if isinstance(entry, Mapping):
            diagnostics.append(dict(entry))
        else:
            diagnostics.append({"code": "diagnostic", "message": str(entry)})
    headline = record.get("diagnostic")
    if isinstance(headline, str) and headline and not diagnostics:
        diagnostics.append({"code": "record_diagnostic", "severity": "error",
                            "message": headline})
    return diagnostics


def _weight_format(record):
    value = record.get("weightFormat")
    if isinstance(value, str) and value:
        return value.lower()
    # Agent 01 inspection dicts currently use ``format`` for the weight
    # format; published bridge.json ``format`` is the exporter mode
    # (R2). Only reinterpret it when it is unambiguously a weight format.
    fmt = record.get("format")
    if isinstance(fmt, str) and fmt.lower() in _WEIGHT_FORMATS:
        return fmt.lower()
    return "unknown"


def _has_custom_code(record, diagnostics):
    if record.get("customCode") or record.get("auto_map") or record.get("autoMap"):
        return True
    return any(isinstance(d, Mapping) and d.get("code") == "custom_code_unsupported"
               for d in diagnostics)


def _engine_can_run(engine_id, weight_format):
    if weight_format in _FORMAT_TO_ALTERNATIVE:
        return _FORMAT_TO_ALTERNATIVE[weight_format] == normalize_engine_id(engine_id)
    return normalize_engine_id(engine_id) == "torch-cpu"


def plan_execution(record, capabilities=None, *, manual_lock=None,
                   conversion_outcome=None, primary_failure=None,
                   allow_fallback=True, workload_fingerprint=None):
    """Route a record to an ExecutionPlan (see module docstring).

    ``record`` is a published bridge.json-like dict or an Agent 01
    inspection dict. ``conversion_outcome``/``primary_failure`` describe
    a failed Core ML attempt: without a manual lock that routes to an
    available alternative engine (reported as alternative, never as
    conversion); with a lock the locked engine stays pinned.
    """
    caps = _capabilities_map(capabilities)
    lock = normalize_manual_lock(manual_lock)
    if not isinstance(record, Mapping):
        return ExecutionPlan(
            engine=lock.engine if lock else None,
            policy=lock.policy if lock else "default",
            kind="blocked", manual_lock=lock is not None,
            locked_engine=lock.engine if lock else None,
            reason="no model record to route",
            diagnostics=[{"code": "invalid_record", "severity": "error",
                          "message": "Execution routing needs a model record."}],
            workload_fingerprint=workload_fingerprint,
            conversion_outcome=conversion_outcome)

    diagnostics = _record_diagnostics(record)
    weight_format = _weight_format(record)
    status = record.get("status")
    validated = bool(record.get("validated", False))
    has_source = bool(record.get("hasSource", False))
    components = record.get("components") or []

    def extra(code, severity, message):
        return diagnostics + [{"code": code, "severity": severity,
                               "message": message}]

    def plan(engine, kind, available, reason, diags=None, policy=None):
        return ExecutionPlan(
            engine=engine,
            policy=policy or (lock.policy if lock and lock.engine == engine
                              else default_policy(engine) if engine else "default"),
            kind=kind, manual_lock=lock is not None,
            locked_engine=lock.engine if lock else None,
            available=available, reason=reason,
            diagnostics=diagnostics if diags is None else diags,
            weight_format=weight_format, validated=validated,
            workload_fingerprint=workload_fingerprint,
            conversion_outcome=conversion_outcome)

    def locked_blocked(reason, diags=None):
        return plan(lock.engine, "blocked", False, reason, diags,
                    policy=lock.policy)

    def alternative_engine(include_torch):
        mapped = _FORMAT_TO_ALTERNATIVE.get(weight_format)
        if mapped:
            return mapped if _cap_available(caps, mapped) else None
        if include_torch and has_source and _cap_available(caps, "torch-cpu"):
            return "torch-cpu"
        return None

    # Safety gate first: custom-code records never execute anywhere.
    if _has_custom_code(record, diagnostics):
        diags = extra("custom_code_unsupported", "error",
                      "Custom-code records are never routed to any engine.")
        if lock:
            return locked_blocked(
                "manual lock preserved, but custom-code records never run", diags)
        return plan(None, "blocked", False,
                    "custom-code record is blocked from execution", diags)

    # X1: missing status is not runnable and not full.
    if status is None:
        diags = extra(
            "missing_status_not_runnable", "error",
            "Published status is missing; treated as not runnable/full (X1).")
        if lock and normalize_engine_id(lock.engine) == "coreml":
            return locked_blocked(
                "manual lock preserved, but a missing status is never "
                "treated as runnable/full Core ML (X1)", diags)
        if lock and _engine_can_run(lock.engine, weight_format) \
                and _cap_available(caps, lock.engine):
            return plan(lock.engine, "alternative", True,
                        "manual lock routes missing-status record to the "
                        "locked alternative engine (not Core ML)", diags,
                        policy=lock.policy)
        if lock:
            return locked_blocked(
                "manual lock preserved; locked engine cannot run this "
                "record as an alternative", diags)
        engine = alternative_engine(include_torch=True) if allow_fallback else None
        if engine:
            return plan(engine, "alternative", True,
                        "missing status routed to alternative execution "
                        "only; never Core ML full", diags)
        return plan(None, "blocked", False,
                    "missing published status is not runnable (X1) "
                    "and no alternative engine is available", diags)

    if status == "blocked":
        # Blocked records stay visible with diagnostics (R4); recognized
        # weight formats may still execute as disclosed fallback.
        if lock:
            if _engine_can_run(lock.engine, weight_format) \
                    and weight_format in _FORMAT_TO_ALTERNATIVE \
                    and _cap_available(caps, lock.engine):
                return plan(lock.engine, "alternative", True,
                            "manual lock routes blocked record to its "
                            "alternative engine; diagnostics preserved", policy=lock.policy)
            return locked_blocked(
                "manual lock preserved; blocked record has no runnable "
                "locked alternative", diagnostics)
        engine = alternative_engine(include_torch=False) if allow_fallback else None
        if engine:
            return plan(engine, "alternative", True,
                        "blocked for conversion/ingestion; alternative "
                        "execution only, never Core ML conversion")
        return plan(None, "blocked", False,
                    "blocked record stays visible with diagnostics; no "
                    "available alternative engine for its weight format")

    if status == "alternative":
        engine = alternative_engine(include_torch=True)
        if lock:
            if normalize_engine_id(lock.engine) == engine \
                    and _cap_available(caps, lock.engine):
                return plan(lock.engine, "alternative", True,
                            "manual lock matches the alternative engine",
                            policy=lock.policy)
            return locked_blocked(
                "manual lock preserved; locked engine is not the "
                "available alternative for this record")
        if engine and allow_fallback:
            return plan(engine, "alternative", True,
                        "record is published as alternative-only")
        return plan(None, "blocked", False,
                    "alternative-only record has no available alternative engine")

    if status in ("full", "legacy", "hybrid"):
        conversion_failed = conversion_outcome == "failed" or primary_failure is not None
        if conversion_outcome == "partial" and not conversion_failed:
            diags = extra("partial_conversion_not_full", "error",
                          "Partial conversion is not full Core ML execution; "
                          "component-level hybrid routing is not in this slice.")
            if lock:
                kind = "coreml" if normalize_engine_id(lock.engine) == "coreml" else "alternative"
                return plan(lock.engine, kind, _cap_available(caps, lock.engine),
                            "manual lock preserved across partial conversion", diags,
                            policy=lock.policy)
            engine = alternative_engine(include_torch=True) if allow_fallback else None
            if engine:
                return plan(engine, "alternative", True,
                            "partial conversion falls back to whole-model "
                            "alternative execution", diags)
            return plan(None, "blocked", False,
                        "partial conversion is not runnable as full Core ML", diags)
        if conversion_failed:
            diags = extra("primary_failed_fallback", "error",
                          "Primary/Core ML attempt failed; any fallback is "
                          "alternative execution, never conversion.")
            if primary_failure:
                diags = diags + [{"code": "primary_failure", "severity": "error",
                                  "message": sanitize_error(str(primary_failure))}]
            if lock:
                kind = "coreml" if normalize_engine_id(lock.engine) == "coreml" else "alternative"
                return plan(lock.engine, kind, _cap_available(caps, lock.engine),
                            "manual lock is authoritative across failures; "
                            "not switching engines", diags, policy=lock.policy)
            engine = alternative_engine(include_torch=True) if allow_fallback else None
            if engine:
                return plan(engine, "alternative", True,
                            "failed conversion routed to alternative execution", diags)
            return plan(None, "blocked", False,
                        "failed conversion and no alternative engine available", diags)
        if not components:
            diags = extra("missing_components", "error",
                          "No Core ML components are published for this record.")
            engine = alternative_engine(include_torch=True) if allow_fallback else None
            if lock:
                if _engine_can_run(lock.engine, weight_format) \
                        and _cap_available(caps, lock.engine) \
                        and normalize_engine_id(lock.engine) != "coreml":
                    return plan(lock.engine, "alternative", True,
                                "manual lock routes to alternative; no Core ML "
                                "components published", diags, policy=lock.policy)
                return locked_blocked(
                    "manual lock preserved; no Core ML components published", diags)
            if engine:
                return plan(engine, "alternative", True,
                            "no Core ML components; alternative execution only", diags)
            return plan(None, "blocked", False,
                        "no Core ML components and no alternative engine", diags)
        # Runnable Core ML record with components.
        if lock:
            locked = normalize_engine_id(lock.engine)
            if not _cap_available(caps, locked):
                return locked_blocked(
                    "manual lock preserved; locked engine is unavailable "
                    "(not switching silently)")
            kind = "coreml" if locked == "coreml" else "alternative"
            return plan(lock.engine, kind, True,
                        "manual lock is authoritative", policy=lock.policy)
        if _cap_available(caps, "coreml"):
            return plan("coreml", "coreml", True,
                        "published Core ML components with an available runtime")
        engine = alternative_engine(include_torch=True) if allow_fallback else None
        if engine:
            return plan(engine, "alternative", True,
                        "Core ML runtime unavailable; alternative execution only")
        return plan(None, "blocked", False,
                    "Core ML runtime unavailable and no alternative engine available")

    diags = extra("unknown_status", "error",
                  f"Unrecognized published status {status!r}.")
    if lock:
        return locked_blocked("manual lock preserved; unknown status is not runnable", diags)
    return plan(None, "blocked", False, "unknown published status is not runnable", diags)


_CHILD_CODE = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from bridge.runtime import EngineCancelled, EngineTimeout, EngineUnavailable, FakeEngine

spec = json.loads(sys.stdin.read() or "{}")
engine = FakeEngine(spec.get("engine", "torch-cpu"), behaviour=spec.get("behaviour", "ok"),
                    delay_s=float(spec.get("delaySeconds", 0)))
deadline = None
if spec.get("hangUseDeadline") and spec.get("deadlineSeconds") is not None:
    deadline = time.monotonic() + float(spec["deadlineSeconds"])
try:
    handle = engine.load(spec.get("model", "fake-model"))
    output = engine.predict(handle, spec.get("request") or {},
                            deadline=deadline)
    print(json.dumps({"status": "ok", "result": output}), flush=True)
except (EngineCancelled, EngineTimeout, EngineUnavailable, MemoryError, RuntimeError) as exc:
    print(json.dumps({"status": "error", "errorType": type(exc).__name__,
                      "error": str(exc)}), flush=True)
"""


def _python_dir():
    # bridge/runtime.py -> Python/
    return str(Path(__file__).resolve().parent.parent)


def run_fake_engine_subprocess(engine_id, model_ref, request, *,
                               behaviour="ok", delay_s=0.0, timeout_s=5.0,
                               hang_use_deadline=False, deadline_s=None):
    """Run a FakeEngine in a child process and contain its failure.

    Slice-level crash-isolation simulation for engines declared
    ``crashIsolated`` (e.g. llamacpp): the parent survives aborts,
    hard timeouts, and spawn failures, returning a classified
    RuntimeResult (``crash``/``timeout``/...). Real isolated workers
    reuse this envelope behind the lead-coordinated worker patch spec.
    """
    start = time.perf_counter()
    payload = {"engine": normalize_engine_id(engine_id), "behaviour": behaviour,
               "model": str(model_ref), "request": dict(request) if isinstance(request, Mapping) else {},
               "delaySeconds": float(delay_s), "hangUseDeadline": bool(hang_use_deadline),
               "deadlineSeconds": deadline_s}
    env = dict(os.environ)
    env["PYTHONPATH"] = _python_dir() + os.pathsep + env.get("PYTHONPATH", "")
    def result(status, output=None, error=None, code=None, diagnostics=None):
        return RuntimeResult(status=status, engine=normalize_engine_id(engine_id),
                             output=output, error=sanitize_error(error) if error else None,
                             error_code=code,
                             elapsed_ms=(time.perf_counter() - start) * 1000,
                             diagnostics=diagnostics or [])

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD_CODE, _python_dir()],
            input=json.dumps(payload), text=True, capture_output=True,
            timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired:
        return result("timeout",
                      error=f"isolated engine exceeded {timeout_s}s; subprocess terminated",
                      code="timeout")
    except OSError as exc:
        return result("unavailable", error=str(exc) or type(exc).__name__,
                      code="spawn_failed")

    diagnostics = [{"code": "subprocess_exit", "returnCode": completed.returncode}]
    parsed = None
    for line in (completed.stdout or "").strip().splitlines():
        try:
            parsed = json.loads(line)
            break
        except ValueError:
            continue
    if completed.returncode != 0 or parsed is None:
        detail = (completed.stderr or "").strip().splitlines()
        tail = detail[-1] if detail else "no parseable result line"
        return result("crash",
                      error=f"isolated engine exited rc={completed.returncode}: {tail}",
                      code="crash", diagnostics=diagnostics)
    if parsed.get("status") == "ok" and isinstance(parsed.get("result"), Mapping):
        return result("ok", output=dict(parsed["result"]), diagnostics=diagnostics)
    error_type = parsed.get("errorType", "")
    status = {"MemoryError": "memory_error", "EngineTimeout": "timeout",
              "EngineCancelled": "cancelled",
              "EngineUnavailable": "unavailable"}.get(error_type, "failed")
    return result(status, error=parsed.get("error") or error_type or "engine error",
                  code=error_type or "engine_error", diagnostics=diagnostics)
