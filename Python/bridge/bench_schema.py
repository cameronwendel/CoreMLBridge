"""Common BenchmarkResult / HardwareEvidence schemas (Agent 09 slice).

This module implements the Python side of the Hermes-owned contracts in
``docs/INTERFACES.md`` v0.1 (BenchmarkResult owned by Agent 09, additive
evolution from the Swift ``BenchmarkResult`` seed in
``Sources/BridgeKit/Benchmark.swift``) plus the HardwareEvidence outcome
taxonomy of ``ANE-VERIFICATION.md`` / ``docs/PERFORMANCE.md``.  It is a
*proposal* for Hermes ratification: INTERFACES.md is not edited here and
Swift ``Benchmark.swift`` is not edited here (a patch spec is recorded in
``docs/agents/AGENT-09.md``).  Stdlib only; no model loads, no Instruments,
no tracing permissions required to construct or validate a record.

Non-negotiable semantics encoded here:

- Cold and warm runs are stored and summarised independently.  Warm
  statistics (median/p95/p99) are computed from warm samples only; cold
  samples are never pooled into them, and a stored summary that disagrees
  with the samples is rejected.
- Inference-only numbers exclude validation overhead: ``timing.scope``
  ``"inference-only"`` is only valid together with
  ``timing.validationExcluded=True``.  A pipeline/end-to-end scope must be
  labelled as such and may not claim inference-only.
- Measurement order is recorded (``order.controlled`` / ``order.scheme``)
  and is required to be controlled for a ``qualified`` result.
- Missing telemetry is reported unavailable, never invented: energy,
  thermal, peak-memory and per-device activity default to unavailable /
  not-measured with a reason.  An unavailable flag carrying a value, or an
  available peak-memory flag without a value, is rejected.
- Hardware levels follow Available < Compatible < Requested < Planned <
  Verified < Beneficial, plus ``unverified``/``blocked`` outcomes.
  A compute plan is at most ``planned``.  ``verified`` (and ``beneficial``,
  which builds on it) is rejected without a trace reference, a CPU-control
  trace reference, a prediction interval with PID, and a reason describing
  the attribution.  An ANE speedup alone never establishes Verified --
  ``beneficial`` additionally requires a separate benefit reference.
- Percentiles use linear interpolation on the sorted sample index
  (rank = p/100 * (n-1)).  Note the legacy Swift median picks
  ``sorted[n/2]`` (upper median for even n); the Swift patch spec must
  align the two or keep the legacy field distinct (see AGENT-09.md).
"""

import copy
import math
import re
from datetime import datetime

__all__ = [
    "SCHEMA_VERSION",
    "KNOWN_POLICIES",
    "HARDWARE_LEVELS",
    "ACTIVITY_STATUSES",
    "BenchmarkResult",
    "HardwareEvidence",
    "level_rank",
    "percentile_ms",
    "summarize_samples",
    "unavailable_telemetry",
    "validate_benchmark_dict",
    "validate_hardware_evidence_dict",
    "rows_overlapping_prediction",
]

SCHEMA_VERSION = "0.1"

# Swift ComputePolicy raw values (Inference.swift) plus the ane-probe.py
# policy spellings, so records from either producer validate.
KNOWN_POLICIES = (
    "cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "requireANEPlan", "all",
    "cpu", "cpu-ane", "cpu-gpu",
)

HARDWARE_LEVELS = (
    "available", "compatible", "requested", "planned",
    "verified", "beneficial", "unverified", "blocked",
)

ACTIVITY_STATUSES = ("observed", "not-observed", "unavailable", "not-measured")

ACTIVITY_DEVICES = ("cpu", "gpu", "ane")

TIMING_SCOPES = ("inference-only", "pipeline", "end-to-end")

ORDER_SCHEMES = ("fixed", "rotated", "randomized", "single-config", "unknown")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_KEYS = ("packageSha256", "inputsSha256", "expectedSha256")


def level_rank(level):
    """Rank in Available<...<Beneficial; unverified/blocked rank -1."""
    if level in ("available", "compatible", "requested", "planned",
                 "verified", "beneficial"):
        return ("available", "compatible", "requested", "planned",
                "verified", "beneficial").index(level)
    return -1


# ---- sample statistics -----------------------------------------------------

def percentile_ms(samples, p):
    """Linear-interpolation percentile of a non-empty sample list."""
    values = sorted(float(s) for s in samples)
    if not values:
        raise ValueError("percentile of an empty sample list")
    if not 0 <= p <= 100:
        raise ValueError(f"percentile must be in [0, 100], got {p!r}")
    rank = (p / 100.0) * (len(values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return values[int(rank)]
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def summarize_samples(samples):
    """Summary dict for one (cold or warm) sample series."""
    values = [float(s) for s in (samples or [])]
    if not values:
        return {"n": 0, "samplesMs": [], "medianMs": None, "p95Ms": None,
                "p99Ms": None, "minMs": None, "maxMs": None}
    return {"n": len(values), "samplesMs": values,
            "medianMs": percentile_ms(values, 50),
            "p95Ms": percentile_ms(values, 95),
            "p99Ms": percentile_ms(values, 99),
            "minMs": min(values), "maxMs": max(values)}


def _finite_nonneg(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) >= 0)


def _close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def _parse_utc(text):
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---- telemetry availability ------------------------------------------------

def unavailable_telemetry(reason="not measured in this run"):
    """All-unavailable telemetry block: honest absence, no invented values."""
    return {
        "energy": {"available": False, "reason": reason},
        "thermal": {"available": False, "reason": reason},
        "peakMemory": {"available": False, "reason": reason},
        "cpuActivity": {"available": False, "reason": reason},
        "gpuActivity": {"available": False, "reason": reason},
        "aneActivity": {"available": False, "reason": reason},
    }


def _availability_errors(name, block, errors):
    if not isinstance(block, dict):
        errors.append(f"telemetry.{name} must be an object")
        return
    if block.get("available") not in (True, False):
        errors.append(f"telemetry.{name}.available must be a boolean")
        return
    if block.get("available") is False:
        if block.get("value") is not None:
            errors.append(f"telemetry.{name} is unavailable but carries a value")
        if not str(block.get("reason") or "").strip():
            errors.append(f"telemetry.{name} unavailable requires a reason")
    else:
        if "value" in block and block.get("value") is not None:
            value = block["value"]
            if isinstance(value, (int, float)) and not _finite_nonneg(value):
                errors.append(f"telemetry.{name}.value must be finite and >= 0")


# ---- HardwareEvidence ------------------------------------------------------

def _hardware_errors(data):
    errors = []
    if not isinstance(data, dict):
        return ["hardwareEvidence must be an object"]
    if data.get("schemaVersion", SCHEMA_VERSION) != SCHEMA_VERSION:
        errors.append(f"schemaVersion must be {SCHEMA_VERSION!r}")
    level = data.get("level")
    if level not in HARDWARE_LEVELS:
        errors.append(f"level must be one of {HARDWARE_LEVELS}, got {level!r}")
    if not str(data.get("component") or "").strip():
        errors.append("component is required")
    policy = data.get("policy")
    if policy not in KNOWN_POLICIES:
        errors.append(f"policy must be one of {KNOWN_POLICIES}, got {policy!r}")
    if not str(data.get("reason") or "").strip():
        errors.append("reason is required (describe attribution or why unverified/blocked)")
    digests = data.get("digests") or {}
    if not isinstance(digests, dict):
        errors.append("digests must be an object")
    else:
        for key, value in digests.items():
            if key not in _DIGEST_KEYS:
                errors.append(f"digests.{key} is not a known digest field")
            elif not (isinstance(value, str) and _SHA256_RE.match(value)):
                errors.append(f"digests.{key} must be a 64-char lowercase sha256 hex digest")
    interval = data.get("predictionInterval")
    if interval is not None:
        if not isinstance(interval, dict):
            errors.append("predictionInterval must be an object")
        else:
            start = _parse_utc(interval.get("startUtc"))
            end = _parse_utc(interval.get("endUtc"))
            if start is None or end is None:
                errors.append("predictionInterval needs parseable startUtc/endUtc")
            elif end < start:
                errors.append("predictionInterval endUtc precedes startUtc")
            pid = interval.get("pid")
            if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0):
                errors.append("predictionInterval.pid must be a positive int")
    if level in ("verified", "beneficial"):
        # Verified requires attributable trace activity during a correct
        # prediction, correlated against a CPU-only control
        # (ANE-VERIFICATION.md / PERFORMANCE.md).  No trace ref, no claim.
        if not str(data.get("traceRef") or "").strip():
            errors.append(f"level={level} requires a traceRef")
        if not str(data.get("cpuControlTraceRef") or "").strip():
            errors.append(f"level={level} requires a cpuControlTraceRef")
        if not isinstance(interval, dict) or not interval.get("startUtc") \
                or not interval.get("endUtc") or not interval.get("pid"):
            errors.append(f"level={level} requires predictionInterval with pid/startUtc/endUtc")
    if level == "beneficial" and not str(data.get("benefitRef") or "").strip():
        errors.append("level=beneficial requires a benefitRef (measured benefit, separate from attribution)")
    return errors


def validate_hardware_evidence_dict(data):
    """Return a list of validation errors ([] means valid)."""
    return _hardware_errors(data)


class HardwareEvidence:
    __slots__ = ("level", "component", "policy", "trace_ref",
                 "cpu_control_trace_ref", "benefit_ref", "digests",
                 "revision", "prediction_interval", "reason")

    def __init__(self, level, component, policy, *, trace_ref=None,
                 cpu_control_trace_ref=None, benefit_ref=None, digests=None,
                 revision=None, prediction_interval=None, reason=None):
        self.level = level
        self.component = component
        self.policy = policy
        self.trace_ref = trace_ref
        self.cpu_control_trace_ref = cpu_control_trace_ref
        self.benefit_ref = benefit_ref
        self.digests = dict(digests or {})
        self.revision = revision
        self.prediction_interval = copy.deepcopy(prediction_interval)
        self.reason = reason
        errors = _hardware_errors(self.to_dict())
        if errors:
            raise ValueError("invalid HardwareEvidence: " + "; ".join(errors))

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION, "level": self.level,
                "component": self.component, "policy": self.policy,
                "traceRef": self.trace_ref,
                "cpuControlTraceRef": self.cpu_control_trace_ref,
                "benefitRef": self.benefit_ref,
                "digests": dict(self.digests), "revision": self.revision,
                "predictionInterval": copy.deepcopy(self.prediction_interval),
                "reason": self.reason}

    @classmethod
    def from_dict(cls, data):
        errors = _hardware_errors(data)
        if errors:
            raise ValueError("invalid HardwareEvidence: " + "; ".join(errors))
        return cls(data.get("level"), data.get("component"), data.get("policy"),
                   trace_ref=data.get("traceRef"),
                   cpu_control_trace_ref=data.get("cpuControlTraceRef"),
                   benefit_ref=data.get("benefitRef"),
                   digests=data.get("digests"), revision=data.get("revision"),
                   prediction_interval=data.get("predictionInterval"),
                   reason=data.get("reason"))


# ---- BenchmarkResult -------------------------------------------------------

def _section_errors(name, section, errors):
    if not isinstance(section, dict):
        errors.append(f"{name} must be an object")
        return
    samples = section.get("samplesMs")
    if not isinstance(samples, list):
        errors.append(f"{name}.samplesMs must be a list")
        return
    for sample in samples:
        if not _finite_nonneg(sample):
            errors.append(f"{name}.samplesMs entries must be finite and >= 0, got {sample!r}")
            return
    expected = summarize_samples(samples)
    if section.get("n") != expected["n"]:
        errors.append(f"{name}.n must equal len({name}.samplesMs)={expected['n']}")
    for key in ("medianMs", "p95Ms", "p99Ms", "minMs", "maxMs"):
        want = expected[key]
        got = section.get(key)
        if want is None:
            if got is not None:
                errors.append(f"{name}.{key} must be null when {name}.n=0")
        elif got is None or not _finite_nonneg(got) or not _close(got, want):
            errors.append(f"{name}.{key} must match the {name} samples ({want!r}), got {got!r}")


def _benchmark_errors(data):
    errors = []
    if not isinstance(data, dict):
        return ["benchmarkResult must be an object"]
    if data.get("schemaVersion") != SCHEMA_VERSION:
        errors.append(f"schemaVersion must be {SCHEMA_VERSION!r}")
    if not str(data.get("engine") or "").strip():
        errors.append("engine is required")
    if data.get("policy") not in KNOWN_POLICIES:
        errors.append(f"policy must be one of {KNOWN_POLICIES}, got {data.get('policy')!r}")
    if not str(data.get("workload") or "").strip():
        errors.append("workload is required")
    # timing / validation exclusion
    timing = data.get("timing") or {}
    scope = timing.get("scope")
    if scope not in TIMING_SCOPES:
        errors.append(f"timing.scope must be one of {TIMING_SCOPES}, got {scope!r}")
    if scope == "inference-only" and timing.get("validationExcluded") is not True:
        errors.append("timing.scope=inference-only requires validationExcluded=true")
    overhead = timing.get("validationOverheadMs")
    if overhead is not None and not _finite_nonneg(overhead):
        errors.append("timing.validationOverheadMs must be null or finite and >= 0")
    # order
    order = data.get("order") or {}
    if order.get("controlled") not in (True, False):
        errors.append("order.controlled must be an explicit boolean")
    if order.get("scheme") not in ORDER_SCHEMES:
        errors.append(f"order.scheme must be one of {ORDER_SCHEMES}, got {order.get('scheme')!r}")
    # cold / warm, independent
    _section_errors("cold", data.get("cold"), errors)
    _section_errors("warm", data.get("warm"), errors)
    cold = data.get("cold") or {}
    warm = data.get("warm") or {}
    if (cold.get("n") or 0) + (warm.get("n") or 0) == 0:
        errors.append("cold+warm must contain at least one sample")
    if data.get("nCold") != cold.get("n") or data.get("nWarm") != warm.get("n"):
        errors.append("nCold/nWarm must match the cold/warm sections")
    # peak memory + telemetry availability consistency
    telemetry = data.get("telemetry") or {}
    for name in ("energy", "thermal", "peakMemory", "cpuActivity",
                 "gpuActivity", "aneActivity"):
        if name in telemetry:
            _availability_errors(name, telemetry[name], errors)
        else:
            errors.append(f"telemetry.{name} is required (report unavailable, do not omit)")
    peak = data.get("peakMemoryBytes")
    if peak is not None and not (isinstance(peak, int) and not isinstance(peak, bool) and peak >= 0):
        errors.append("peakMemoryBytes must be null or a non-negative int")
    peak_avail = (telemetry.get("peakMemory") or {}).get("available")
    if peak is not None and peak_avail is not True:
        errors.append("peakMemoryBytes present requires telemetry.peakMemory.available=true")
    if peak_avail is True and peak is None:
        errors.append("telemetry.peakMemory.available=true requires peakMemoryBytes")
    # activity
    activity = data.get("activity") or {}
    for device in ACTIVITY_DEVICES:
        status = (activity.get(device) or {}).get("status")
        if status not in ACTIVITY_STATUSES:
            errors.append(f"activity.{device}.status must be one of {ACTIVITY_STATUSES}, got {status!r}")
            continue
        flag = (telemetry.get(f"{device}Activity") or {}).get("available")
        if status in ("observed", "not-observed") and flag is not True:
            errors.append(f"activity.{device}={status} requires telemetry.{device}Activity.available=true")
        if status in ("unavailable", "not-measured") and flag is True:
            errors.append(f"activity.{device}={status} conflicts with telemetry.{device}Activity.available=true")
    # qualified gates
    if data.get("qualified") is True:
        if order.get("controlled") is not True:
            errors.append("qualified requires order.controlled=true")
        if timing.get("validationExcluded") is not True:
            errors.append("qualified requires validationExcluded=true")
        if not (cold.get("n") or 0):
            errors.append("qualified requires at least one cold sample (cold/warm independent)")
        if not (warm.get("n") or 0):
            errors.append("qualified requires at least one warm sample")
    if not str(data.get("quality") or "").strip():
        errors.append("quality is required")
    first_ready = data.get("firstReadyMs")
    if first_ready is not None and not _finite_nonneg(first_ready):
        errors.append("firstReadyMs must be null or finite and >= 0")
    # embedded hardware evidence + derived level consistency
    evidence = data.get("hardwareEvidence")
    level = data.get("evidenceLevel")
    if evidence is not None:
        errors.extend(f"hardwareEvidence: {e}" for e in _hardware_errors(evidence))
        if isinstance(evidence, dict) and level is not None and level != evidence.get("level"):
            errors.append("evidenceLevel must match hardwareEvidence.level")
    elif level == "verified":
        errors.append("evidenceLevel=verified requires hardwareEvidence with a traceRef")
    elif level == "beneficial":
        errors.append("evidenceLevel=beneficial requires hardwareEvidence with a traceRef")
    elif level is not None and level not in HARDWARE_LEVELS:
        errors.append(f"evidenceLevel must be one of {HARDWARE_LEVELS}, got {level!r}")
    return errors


def validate_benchmark_dict(data):
    """Return a list of validation errors ([] means valid)."""
    return _benchmark_errors(data)


class BenchmarkResult:
    __slots__ = ("engine", "policy", "component", "workload", "cold", "warm",
                 "timing", "order", "peak_memory_bytes", "activity",
                 "telemetry", "hardware_evidence", "qualified", "quality",
                 "plan", "first_ready_ms", "output_items", "recorded_at_utc")

    def __init__(self, engine, policy, workload, *, cold_samples_ms=None,
                 warm_samples_ms=None, component=None, timing=None,
                 order=None, peak_memory_bytes=None, activity=None,
                 telemetry=None, hardware_evidence=None, qualified=False,
                 quality="provisional", plan=None, first_ready_ms=None,
                 output_items=1, recorded_at_utc=None, cold=None, warm=None):
        self.engine = engine
        self.policy = policy
        self.component = component
        self.workload = workload
        # Explicit cold=/warm= sections (from_dict path) are preserved and
        # validated; otherwise summaries are computed from the samples.
        self.cold = copy.deepcopy(cold) if cold is not None else summarize_samples(cold_samples_ms)
        self.warm = copy.deepcopy(warm) if warm is not None else summarize_samples(warm_samples_ms)
        self.timing = copy.deepcopy(timing) if timing is not None else {
            "scope": "inference-only", "validationExcluded": True,
            "validationOverheadMs": None,
            "boundaries": "predict-call only; validation outside the timer"}
        self.order = copy.deepcopy(order) if order is not None else {
            "controlled": False, "scheme": "unknown", "detail": None}
        self.peak_memory_bytes = peak_memory_bytes
        default_reason = "not measured in this run"
        self.activity = copy.deepcopy(activity) if activity is not None else {
            device: {"status": "unavailable", "reason": default_reason}
            for device in ACTIVITY_DEVICES}
        self.telemetry = copy.deepcopy(telemetry) if telemetry is not None \
            else unavailable_telemetry(default_reason)
        self.hardware_evidence = hardware_evidence
        self.qualified = qualified
        self.quality = quality
        self.plan = plan
        self.first_ready_ms = first_ready_ms
        self.output_items = output_items
        self.recorded_at_utc = recorded_at_utc
        errors = _benchmark_errors(self.to_dict())
        if errors:
            raise ValueError("invalid BenchmarkResult: " + "; ".join(errors))

    @property
    def evidence_level(self):
        if isinstance(self.hardware_evidence, HardwareEvidence):
            return self.hardware_evidence.level
        if isinstance(self.hardware_evidence, dict):
            return self.hardware_evidence.get("level")
        return "unverified"

    def to_dict(self):
        evidence = self.hardware_evidence
        if isinstance(evidence, HardwareEvidence):
            evidence = evidence.to_dict()
        return {"schemaVersion": SCHEMA_VERSION, "engine": self.engine,
                "policy": self.policy, "component": self.component,
                "workload": self.workload,
                "cold": copy.deepcopy(self.cold), "warm": copy.deepcopy(self.warm),
                "nCold": self.cold.get("n"), "nWarm": self.warm.get("n"),
                "timing": copy.deepcopy(self.timing),
                "order": copy.deepcopy(self.order),
                "peakMemoryBytes": self.peak_memory_bytes,
                "activity": copy.deepcopy(self.activity),
                "telemetry": copy.deepcopy(self.telemetry),
                "hardwareEvidence": copy.deepcopy(evidence),
                "evidenceLevel": self.evidence_level,
                "qualified": self.qualified, "quality": self.quality,
                "plan": self.plan, "firstReadyMs": self.first_ready_ms,
                "outputItems": self.output_items,
                "recordedAtUtc": self.recorded_at_utc}

    @classmethod
    def from_dict(cls, data):
        errors = _benchmark_errors(data)
        if errors:
            raise ValueError("invalid BenchmarkResult: " + "; ".join(errors))
        evidence = data.get("hardwareEvidence")
        return cls(data.get("engine"), data.get("policy"), data.get("workload"),
                   cold=copy.deepcopy(data.get("cold")),
                   warm=copy.deepcopy(data.get("warm")),
                   component=data.get("component"),
                   timing=data.get("timing"), order=data.get("order"),
                   peak_memory_bytes=data.get("peakMemoryBytes"),
                   activity=data.get("activity"), telemetry=data.get("telemetry"),
                   hardware_evidence=HardwareEvidence.from_dict(evidence) if evidence else None,
                   qualified=bool(data.get("qualified")),
                   quality=data.get("quality"), plan=data.get("plan"),
                   first_ready_ms=data.get("firstReadyMs"),
                   output_items=data.get("outputItems", 1),
                   recorded_at_utc=data.get("recordedAtUtc"))


# ---- trace correlation helper ----------------------------------------------

def rows_overlapping_prediction(trace_start_utc, prediction_start_utc,
                                prediction_end_utc, rows):
    """Count trace rows overlapping a prediction interval.

    ``rows`` is an iterable of ``(start_offset_s, duration_s)`` relative to
    the trace start (the form the ane-hw-intervals export emits).
    Returns ``(overlap_count, total_count)``.  Overlap arithmetic is the
    mechanical part of correlation; attribution still requires a row that
    names the process/model and overlaps -- a device-wide counter-example
    outside the interval proves nothing about the prediction.
    """
    trace_start = _parse_utc(trace_start_utc)
    pred_start = _parse_utc(prediction_start_utc)
    pred_end = _parse_utc(prediction_end_utc)
    if trace_start is None or pred_start is None or pred_end is None:
        raise ValueError("trace/prediction timestamps must be ISO-8601 parseable")
    lo = (pred_start - trace_start).total_seconds()
    hi = (pred_end - trace_start).total_seconds()
    overlaps = 0
    total = 0
    for start_offset, duration in rows:
        total += 1
        if float(start_offset) < hi and float(start_offset) + float(duration) > lo:
            overlaps += 1
    return overlaps, total
