"""Generalized Core ML conversion planning, registry, and outcome schema.

Agent 03 slice (see docs/agents/AGENT-03.md for the pipeline audit and the
lead-coordinated ``pipeline.py`` patch spec, including fix X1).  This module
is deliberately stdlib-only and importable without torch/coremltools: it
plans and classifies conversions, it does not itself run a converter.  Real
adapter callables are bound by the pipeline owner (patch spec in the status
doc); tests bind fake strategies.

Contracts implemented (docs/INTERFACES.md v0.1, ConversionPlan/Result):

- ``ConversionPlan``: {manifestRef, strategyId, captureMethod, precision,
  shapeSpecialization, componentTargets, retryBudget} plus the additive
  ``schemaVersion``, ``exporterFormat``, ``graphFingerprint`` and ``kind``.
- ``ConversionResult``: {strategyId, outcome: full|partial|failed,
  mlpackageRefs, failure?, reportRef} plus additive ``validationStatus``,
  ``validated``, ``fallback``, ``manifestStatus``, component accounting and
  per-attempt records.

Non-negotiable independence rules enforced here:

- Conversion *outcome* (coverage), *validation* verdict, and *fallback*
  execution are three separate fields and are never merged.  A generated
  ``.mlpackage`` alone is not completion: ``full`` coverage with no
  successful validation publishes ``manifestStatus="blocked"``, never
  ``"full"`` (this is the X1 hazard, at the result level).
- Fallback success is reported under ``fallback`` with
  ``manifestStatus="alternative"`` and never upgrades the Core ML outcome.
- Partial is not full: converted components are intersected with the
  eligible (not pre-blocked) component set, so a strategy claiming a
  component that contains an unsupported op is downgraded, and the
  unsupported op (name, node, component, reason) is preserved in
  ``failures`` instead of being silently dropped.
- No identical retry: a plan *signature* (strategy, capture method,
  precision, shape specialization, component targets, graph fingerprint,
  manifest revision -- deliberately excluding ``retryBudget``) may execute
  at most once per sequence.  A precision change (the pipeline FP32 retry)
  is a different signature and is allowed; repeating the same signature
  raises :class:`IdenticalRetryError`.

Hermes rulings R1-R3 (docs/INTERFACES.md) are honoured for ingestion dicts
(Agent 01 ``bridge.ingest``): an inspection ``status=None`` is in-memory
only and is never copied into a plan/result manifest status; the published
``format`` is the *exporter* mode (``mlprogram``, ``<family>-direct``,
``source-only``...) while the recognized weight format travels separately
as ``weightFormat``; a ``sha256-`` revision from inspection is labelled
``revisionKind="sha256-unspecified"`` unless the caller states its basis,
so a metadata digest is never presented as the publisher's content hash
(R3).  ``wf1``/``wf2`` are untouched here; graphs are consumed by their
``cgf1:`` fingerprint (Agent 02, schema 0.1).
"""
import copy
import hashlib
import json

from .graph import CaptureError, fingerprint_graph, validate_graph

SCHEMA_VERSION = "0.1"

FAILURE_CLASSES = ("capture", "unsupported-op", "shape", "precision",
                   "resource", "tool-version", "validation", "unknown")
OUTCOMES = ("full", "partial", "failed")
VALIDATION_STATUSES = ("validated", "validation-failed", "not-validated")
# Existing Swift ModelManifest enum; this module never emits "legacy".
MANIFEST_STATUSES = ("full", "legacy", "hybrid", "alternative", "blocked")
PRECISIONS = ("auto", "float16", "float32", None)
# Values Agent 01 uses for the *weight* format (R2); never a published format.
WEIGHT_FORMATS = ("safetensors", "safetensors-sharded", "gguf", "mlx",
                  "pytorch", "unknown")


# ---- errors ---------------------------------------------------------------

class ConversionError(Exception):
    """Base for structured conversion failures carrying a failure class."""

    failure_class = "unknown"

    def __init__(self, reason, *, details=None):
        self.reason = str(reason)
        self.details = dict(details or {})
        super().__init__(self.reason)


class UnsupportedOpError(ConversionError):
    failure_class = "unsupported-op"

    def __init__(self, op, reason="unsupported op", *, node_id=None,
                 component=None, details=None):
        if not op:
            raise ValueError("UnsupportedOpError needs the op name")
        self.op = str(op)
        self.node_id = node_id
        self.component = component
        merged = dict(details or {})
        super().__init__(f"unsupported op {self.op}: {reason}", details=merged)


class ShapeConversionError(ConversionError):
    failure_class = "shape"


class PrecisionConversionError(ConversionError):
    failure_class = "precision"


class ResourceConversionError(ConversionError):
    failure_class = "resource"


class ToolVersionError(ConversionError):
    failure_class = "tool-version"


class ValidationConversionError(ConversionError):
    failure_class = "validation"


class IdenticalRetryError(ValueError):
    """A retry whose plan signature is identical to an attempted plan."""


class IngestBlockedError(ConversionError):
    """Planner refusal: Agent 01 diagnostics contain error-severity items."""

    failure_class = "validation"

    def __init__(self, failures, manifest_ref=None):
        self.failures = list(failures)
        self.manifest_ref = manifest_ref
        super().__init__(
            "ingestion blocked: " + "; ".join(
                f"{f.details.get('diagnosticCode', f.failure_class)}: {f.reason}"
                for f in self.failures))


# ---- failure taxonomy -------------------------------------------------------

class FailureInfo:
    """One classified failure.  ``unsupported-op`` must carry the op name."""

    __slots__ = ("failure_class", "reason", "op", "node_id", "component",
                 "cause_type", "cause_message", "details")

    def __init__(self, failure_class, reason, *, op=None, node_id=None,
                 component=None, cause_type=None, cause_message=None,
                 details=None):
        if failure_class not in FAILURE_CLASSES:
            raise ValueError(
                f"unknown failure class {failure_class!r}; expected one of {FAILURE_CLASSES}")
        if failure_class == "unsupported-op" and not op:
            raise ValueError("unsupported-op failures must name the op")
        self.failure_class = failure_class
        self.reason = str(reason)
        self.op = op
        self.node_id = node_id
        self.component = component
        self.cause_type = cause_type
        self.cause_message = (str(cause_message)[:1000]
                              if cause_message is not None else None)
        self.details = copy.deepcopy(details) if details else {}

    def to_dict(self):
        return {"failureClass": self.failure_class, "reason": self.reason,
                "op": self.op, "nodeId": self.node_id,
                "component": self.component, "causeType": self.cause_type,
                "causeMessage": self.cause_message,
                "details": copy.deepcopy(self.details)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("failure must be an object")
        return cls(data.get("failureClass"), data.get("reason", ""), op=data.get("op"),
                   node_id=data.get("nodeId"), component=data.get("component"),
                   cause_type=data.get("causeType"),
                   cause_message=data.get("causeMessage"),
                   details=data.get("details"))

    def __repr__(self):
        return (f"FailureInfo({self.failure_class!r}, op={self.op!r}, "
                f"reason={self.reason!r})")


def _classify_message(message):
    text = (message or "").lower()
    if "unsupported" in text and "op" in text:
        return "unsupported-op"
    if any(word in text for word in ("shape", "dimension", "rank", "broadcast")):
        return "shape"
    if any(word in text for word in ("precision", "float16", "float32", "dtype")):
        return "precision"
    if any(word in text for word in ("validation", "tolerance", "differs",
                                     "allclose", "not finite", "nan")):
        return "validation"
    if any(word in text for word in ("no space", "out of memory", "memoryerror",
                                     "cannot allocate", "resource")):
        return "resource"
    if any(word in text for word in ("version", "no module", "importerror",
                                     "modulenotfound", "not installed")):
        return "tool-version"
    return "unknown"


def classify_capture_error(exc):
    """Agent 02 CaptureError -> capture FailureInfo (phase preserved).

    The class stays ``capture`` even for ``phase="dependency"`` so a planner
    can retry another capture method; the missing-tool fact is preserved in
    ``details`` (``phase``/``causeType``) rather than relabelled.
    """
    return FailureInfo(
        "capture", exc.reason, cause_type=exc.cause_type,
        cause_message=exc.cause_message,
        details={"captureMethod": exc.method, "phase": exc.phase,
                 "moduleType": exc.module_type,
                 "unsupportedOps": copy.deepcopy(exc.unsupported_ops),
                 "attempts": copy.deepcopy(exc.attempts)})


def classify_exception(exc, *, op=None, node_id=None, component=None):
    """Map any exception to a FailureInfo.  Structured errors win; message
    heuristics are a documented fallback for legacy adapter ValueErrors."""
    if isinstance(exc, CaptureError):
        info = classify_capture_error(exc)
        if op and not info.op:
            info.op = op
        return info
    if isinstance(exc, UnsupportedOpError):
        return FailureInfo("unsupported-op", exc.reason, op=exc.op,
                           node_id=exc.node_id or node_id,
                           component=exc.component or component,
                           cause_type=type(exc).__name__,
                           cause_message=str(exc), details=exc.details)
    if isinstance(exc, ConversionError):
        return FailureInfo(exc.failure_class, exc.reason, op=op,
                           node_id=node_id, component=component,
                           cause_type=type(exc).__name__,
                           cause_message=str(exc), details=exc.details)
    if isinstance(exc, MemoryError):
        failure_class = "resource"
    elif isinstance(exc, (ImportError, ModuleNotFoundError)):
        failure_class = "tool-version"
    elif isinstance(exc, OSError) and getattr(exc, "errno", None) in (28, 12, 24, 23):
        failure_class = "resource"  # ENOSPC / ENOMEM / EMFILE / ENFILE
    else:
        failure_class = _classify_message(str(exc))
    if failure_class == "unsupported-op" and not op:
        # Never fabricate an op name; keep the class honest as unknown with
        # the original reason, so nothing is silently dropped or invented.
        failure_class = "unknown"
    return FailureInfo(failure_class, str(exc) or type(exc).__name__, op=op,
                       node_id=node_id, component=component,
                       cause_type=type(exc).__name__, cause_message=str(exc))


# ---- graph / ingest consumption ---------------------------------------------

def _graph_components(graph):
    components = [entry.get("id") for entry in (graph.get("components") or [])
                  if entry.get("id")]
    if components:
        return components
    seen = []
    for node in graph.get("nodes") or []:
        component = node.get("component")
        if component and component not in seen:
            seen.append(component)
    return seen


def _node_component(graph):
    return {node.get("id"): node.get("component")
            for node in (graph.get("nodes") or []) if isinstance(node, dict)}


def shape_specialization_from_graph(graph):
    """Input shapes copied verbatim: fixed/dynamic/unknown stay distinct and
    a concrete example size is never baked in as a dynamic dim (Agent 02)."""
    if not graph:
        return {}
    return {entry.get("name"): copy.deepcopy(entry.get("shape"))
            for entry in (graph.get("inputs") or [])
            if entry.get("name") is not None}


def failures_from_graph(graph, spec=None):
    """Preflight failures from a ComputationalGraph (schema 0.1).

    Unsupported ops are reported with op/node/component unless ``spec``
    declares it handles the op (``supported_ops``).  Unknown *input* dims
    are a shape failure only when the strategy requires fixed shapes;
    otherwise the specialization (with the unknown dim) is preserved on the
    plan for the executor/validator to see.  A fingerprint mismatch is a
    validation failure and blocks execution.
    """
    if not graph:
        return []
    handled = set(getattr(spec, "supported_ops", None) or ())
    failures = []
    errors = validate_graph(graph)
    if errors:
        failures.append(FailureInfo(
            "validation", "ComputationalGraph failed schema validation: "
            + "; ".join(errors), details={"graphErrors": errors}))
    fingerprint = graph.get("fingerprint")
    if fingerprint is not None and fingerprint != fingerprint_graph(graph):
        failures.append(FailureInfo(
            "validation", "ComputationalGraph fingerprint mismatch (cgf1)",
            details={"graphFingerprint": fingerprint,
                     "recomputedFingerprint": fingerprint_graph(graph)}))
    by_id = _node_component(graph)
    for entry in graph.get("unsupportedOps") or []:
        op = entry.get("op")
        if not op or op in handled:
            continue
        node_id = entry.get("nodeId")
        failures.append(FailureInfo(
            "unsupported-op", entry.get("reason") or "unsupported op recorded in graph",
            op=op, node_id=node_id, component=by_id.get(node_id),
            details={"source": "graph.unsupportedOps"}))
    if getattr(spec, "requires_fixed_shapes", False):
        for entry in graph.get("inputs") or []:
            for dim in entry.get("shape") or []:
                if isinstance(dim, dict) and dim.get("unknown") is True:
                    # Input specialization is graph-wide: an unknown entry
                    # dim blocks the whole conversion, not one component.
                    failures.append(FailureInfo(
                        "shape", "graph input has an unknown dimension and "
                                 "this strategy requires fixed shapes",
                        node_id=entry.get("nodeId"),
                        details={"input": entry.get("name"), "source": "graph.inputs"}))
                    break
    return failures


def failures_from_ingest_diagnostics(manifest):
    """Agent 01 error-severity diagnostics -> FailureInfos (R1-R4 safe).

    Only ``severity="error"`` diagnostics block; warnings are observable
    but not failures.  The original diagnostic dict is preserved in
    ``details`` so no information is lost in translation.  Unsupported
    weight-format / custom-code / adapter blockers map to
    ``unsupported-op`` with the diagnostic *code* in ``op`` (documented:
    for ingest-sourced failures ``op`` carries the code, not a graph op);
    all other blockers map to ``validation`` of the input manifest.
    """
    failures = []
    for diag in (manifest or {}).get("diagnostics") or []:
        if not isinstance(diag, dict) or diag.get("severity") != "error":
            continue
        code = diag.get("code") or "ingest_error"
        if any(token in code for token in
               ("unsupported_format", "custom_code", "quantized", "adapter")):
            failures.append(FailureInfo(
                "unsupported-op", diag.get("message") or code, op=code,
                details={"diagnosticCode": code, "severity": "error",
                         "action": diag.get("action"),
                         "source": "ingest.diagnostics"}))
        else:
            failures.append(FailureInfo(
                "validation", diag.get("message") or code,
                details={"diagnosticCode": code, "severity": "error",
                         "action": diag.get("action"),
                         "source": "ingest.diagnostics"}))
    return failures


def manifest_ref_from(manifest, revision_kind=None):
    """Normalize an inspection/source manifest dict into a plan manifestRef.

    R1: ``status`` (possibly None) is *not* copied -- a plan is pre-publish
    state, and no persisted status may be derived from inspection.
    R2: weight format is read from ``weightFormat``, or from ``format`` only
        when the dict is an Agent 01 inspection dict (``ingestionStatus``
        present and ``format`` is a known weight format).
    R3: ``sha256-`` revisions stay ``sha256-unspecified`` unless the caller
        passes ``revision_kind`` explicitly.
    """
    manifest = manifest or {}
    weight_format = manifest.get("weightFormat")
    if weight_format is None and "ingestionStatus" in manifest \
            and manifest.get("format") in WEIGHT_FORMATS:
        weight_format = manifest.get("format")
    revision = manifest.get("revision")
    if revision_kind is None:
        if isinstance(revision, str) and len(revision) == 40 \
                and all(c in "0123456789abcdef" for c in revision.lower()):
            revision_kind = "hub-sha"
        elif isinstance(revision, str) and revision.startswith("sha256-"):
            revision_kind = "sha256-unspecified"
        elif revision == "local":
            revision_kind = "local"
        else:
            revision_kind = "unknown"
    return {"repository": manifest.get("repository"),
            "revision": revision, "revisionKind": revision_kind,
            "family": manifest.get("family") or manifest.get("model_type"),
            "task": manifest.get("task"), "weightFormat": weight_format,
            "weightBytes": manifest.get("weightBytes")}


# ---- strategy registry --------------------------------------------------------

class StrategySpec:
    """Declarative strategy description; ``run`` is bound in the registry."""

    __slots__ = ("id", "exporter_format", "precision", "capture_method",
                 "component_targets", "supported_ops",
                 "requires_fixed_shapes", "kind")

    def __init__(self, strategy_id, exporter_format, *, precision="auto",
                 capture_method=None, component_targets=None,
                 supported_ops=None, requires_fixed_shapes=False,
                 kind="conversion"):
        if not isinstance(strategy_id, str) or not strategy_id:
            raise ValueError("strategy id must be a non-empty string")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        if kind not in ("conversion", "fallback"):
            raise ValueError(f"kind must be conversion|fallback, got {kind!r}")
        self.id = strategy_id
        self.exporter_format = exporter_format
        self.precision = precision
        self.capture_method = capture_method
        self.component_targets = (tuple(component_targets)
                                  if component_targets is not None else None)
        self.supported_ops = (tuple(supported_ops)
                              if supported_ops is not None else None)
        self.requires_fixed_shapes = bool(requires_fixed_shapes)
        self.kind = kind

    def to_dict(self):
        return {"id": self.id, "exporterFormat": self.exporter_format,
                "precision": self.precision, "captureMethod": self.capture_method,
                "componentTargets": (list(self.component_targets)
                                     if self.component_targets is not None else None),
                "supportedOps": (list(self.supported_ops)
                                 if self.supported_ops is not None else None),
                "requiresFixedShapes": self.requires_fixed_shapes,
                "kind": self.kind}

    def resolve_exporter_format(self, family):
        return self.exporter_format.replace("{family}", family or "model")


class StrategyRegistry:
    def __init__(self):
        self._specs = {}
        self._runs = {}

    def register(self, spec, run=None, *, replace=False):
        if spec.id in self._specs and not replace:
            raise ValueError(f"strategy {spec.id!r} already registered")
        self._specs[spec.id] = spec
        self._runs[spec.id] = run
        return spec

    def get(self, strategy_id):
        try:
            return self._specs[strategy_id]
        except KeyError:
            raise ValueError(f"unknown conversion strategy {strategy_id!r}; "
                             f"registered: {sorted(self._specs)}") from None

    def callable_for(self, strategy_id):
        self.get(strategy_id)
        return self._runs.get(strategy_id)

    def ids(self):
        return list(self._specs)

    def specs(self):
        return list(self._specs.values())


def builtin_strategy_specs():
    """Specs mirroring the audited ``pipeline.convert`` branches.

    Spec-only here: ``default_registry`` binds no callables (generic
    consumers/tests bind their own). The live text path binds the real
    adapters per conversion in ``pipeline._bound_text_registry``.
    """
    return [
        StrategySpec("mlprogram-auto", "mlprogram", precision="auto"),
        StrategySpec("mlprogram-float32", "mlprogram", precision="float32"),
        StrategySpec("bert-direct", "{family}-direct", precision="float32"),
        StrategySpec("decoder-direct", "{family}-direct", precision="float32"),
        StrategySpec("source-fallback", "source-only", precision=None,
                     kind="fallback"),
    ]


def default_registry():
    registry = StrategyRegistry()
    for spec in builtin_strategy_specs():
        registry.register(spec)
    return registry


# ---- ConversionPlan -----------------------------------------------------------

class ConversionPlan:
    __slots__ = ("manifest_ref", "strategy_id", "capture_method", "precision",
                 "exporter_format", "shape_specialization",
                 "component_targets", "retry_budget", "graph_fingerprint",
                 "kind")

    def __init__(self, manifest_ref, strategy_id, *, capture_method=None,
                 precision="auto", exporter_format="mlprogram",
                 shape_specialization=None, component_targets=None,
                 retry_budget=1, graph_fingerprint=None, kind="conversion"):
        if not strategy_id:
            raise ValueError("plan needs a strategyId")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        if type(retry_budget) is not int or retry_budget < 0:
            raise ValueError("retryBudget must be a non-negative int")
        self.manifest_ref = copy.deepcopy(manifest_ref or {})
        self.strategy_id = strategy_id
        self.capture_method = capture_method
        self.precision = precision
        self.exporter_format = exporter_format
        self.shape_specialization = copy.deepcopy(shape_specialization or {})
        self.component_targets = list(component_targets or [])
        self.retry_budget = retry_budget
        self.graph_fingerprint = graph_fingerprint
        self.kind = kind

    def signature(self):
        """Identity for the no-identical-retry guard.  Excludes retryBudget
        (raising the budget does not make a retry different) and excludes
        any volatile metadata."""
        payload = {"manifestRef": self.manifest_ref,
                   "strategyId": self.strategy_id,
                   "captureMethod": self.capture_method,
                   "precision": self.precision,
                   "exporterFormat": self.exporter_format,
                   "shapeSpecialization": self.shape_specialization,
                   "componentTargets": self.component_targets,
                   "graphFingerprint": self.graph_fingerprint,
                   "kind": self.kind}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, default=str)
        return "cps1:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION,
                "manifestRef": copy.deepcopy(self.manifest_ref),
                "strategyId": self.strategy_id,
                "captureMethod": self.capture_method,
                "precision": self.precision,
                "exporterFormat": self.exporter_format,
                "shapeSpecialization": copy.deepcopy(self.shape_specialization),
                "componentTargets": list(self.component_targets),
                "retryBudget": self.retry_budget,
                "graphFingerprint": self.graph_fingerprint,
                "kind": self.kind}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected ConversionPlan schemaVersion {SCHEMA_VERSION!r}")
        return cls(data.get("manifestRef") or {}, data.get("strategyId"),
                   capture_method=data.get("captureMethod"),
                   precision=data.get("precision", "auto"),
                   exporter_format=data.get("exporterFormat", "mlprogram"),
                   shape_specialization=data.get("shapeSpecialization"),
                   component_targets=data.get("componentTargets"),
                   retry_budget=data.get("retryBudget", 1),
                   graph_fingerprint=data.get("graphFingerprint"),
                   kind=data.get("kind", "conversion"))


def validate_plan_dict(data):
    errors = []
    try:
        ConversionPlan.from_dict(data)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return errors


def plan_candidates(registry, manifest, graph=None, *, strategy_ids=None,
                    precision=None, capture_method=None, retry_budget=1,
                    revision_kind=None):
    """Ordered candidate plans from a registry, consuming graph + ingest.

    Raises :class:`IngestBlockedError` (diagnostics preserved) when Agent 01
    reports error-severity diagnostics or ``ingestionStatus="blocked"``;
    a ready inspection dict with ``status=None`` (R1) plans normally.
    Candidates are deduplicated by plan signature.
    """
    manifest = manifest or {}
    ingest_failures = failures_from_ingest_diagnostics(manifest)
    if ingest_failures or manifest.get("ingestionStatus") == "blocked":
        if not ingest_failures:
            ingest_failures = [FailureInfo(
                "validation", "ingestion status is blocked",
                details={"source": "ingest.ingestionStatus"})]
        raise IngestBlockedError(ingest_failures,
                                 manifest_ref_from(manifest, revision_kind))
    specs = ([registry.get(sid) for sid in strategy_ids]
             if strategy_ids is not None else registry.specs())
    ref = manifest_ref_from(manifest, revision_kind)
    specialization = shape_specialization_from_graph(graph)
    graph_components = _graph_components(graph) if graph else []
    plans, seen = [], set()
    for spec in specs:
        if capture_method is not None and spec.capture_method is not None \
                and spec.capture_method != capture_method:
            continue
        plan_precision = precision if precision is not None else spec.precision
        if precision is not None and spec.precision not in (None, "auto", precision):
            continue
        targets = (list(spec.component_targets) if spec.component_targets
                   else list(graph_components))
        plan = ConversionPlan(
            ref, spec.id, capture_method=capture_method or spec.capture_method,
            precision=plan_precision,
            exporter_format=spec.resolve_exporter_format(ref.get("family")),
            shape_specialization=specialization, component_targets=targets,
            retry_budget=retry_budget,
            graph_fingerprint=(graph or {}).get("fingerprint"),
            kind=spec.kind)
        if plan.signature() in seen:
            continue
        seen.add(plan.signature())
        plans.append(plan)
    return plans


def plan_conversion(registry, manifest, graph=None, **kwargs):
    candidates = plan_candidates(registry, manifest, graph, **kwargs)
    if not candidates:
        raise ValueError("no registered conversion strategy matches the request")
    return candidates[0]


# ---- ConversionResult ---------------------------------------------------------

def manifest_status_for(outcome, validated, fallback_succeeded):
    """Explicit publisher status (never None, never legacy-by-default).

    full+validated -> full; partial+validated -> hybrid (validated Core ML
    components, remainder declared in failures); runnable fallback without
    validated full coverage -> alternative; everything else -> blocked.
    """
    if validated and outcome == "full":
        return "full"
    if validated and outcome == "partial":
        return "hybrid"
    if fallback_succeeded:
        return "alternative"
    return "blocked"


class ConversionResult:
    __slots__ = ("strategy_id", "outcome", "validation_status", "validated",
                 "mlpackage_refs", "components_converted", "components_total",
                 "components_failed", "failure", "failures", "fallback",
                 "manifest_status", "exporter_format", "weight_format",
                 "graph_fingerprint", "report_ref", "diagnostic", "attempts")

    def __init__(self, strategy_id, outcome, *, validation_status="not-validated",
                 mlpackage_refs=None, components_converted=None,
                 components_total=None, failures=None, fallback=None,
                 manifest_status=None, exporter_format=None, weight_format=None,
                 graph_fingerprint=None, report_ref=None, diagnostic=None,
                 attempts=None):
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
        if validation_status not in VALIDATION_STATUSES:
            raise ValueError(f"validationStatus must be one of {VALIDATION_STATUSES}")
        self.strategy_id = strategy_id
        self.outcome = outcome
        self.validation_status = validation_status
        self.validated = validation_status == "validated"
        self.mlpackage_refs = list(mlpackage_refs or [])
        self.components_converted = list(components_converted or [])
        self.components_total = list(components_total or [])
        self.components_failed = [c for c in self.components_total
                                  if c not in self.components_converted]
        self.failures = list(failures or [])
        self.failure = self.failures[0] if self.failures else None
        self.fallback = copy.deepcopy(fallback) if fallback else None
        self.manifest_status = manifest_status or manifest_status_for(
            outcome, self.validated, bool(self.fallback
                                          and self.fallback.get("status") != "failed"))
        self.exporter_format = exporter_format
        self.weight_format = weight_format
        self.graph_fingerprint = graph_fingerprint
        self.report_ref = report_ref
        self.diagnostic = diagnostic
        self.attempts = copy.deepcopy(attempts) if attempts else []

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION, "strategyId": self.strategy_id,
                "outcome": self.outcome,
                "validationStatus": self.validation_status,
                "validated": self.validated,
                "mlpackageRefs": list(self.mlpackage_refs),
                "componentsConverted": list(self.components_converted),
                "componentsTotal": list(self.components_total),
                "componentsFailed": list(self.components_failed),
                "failure": self.failure.to_dict() if self.failure else None,
                "failures": [f.to_dict() for f in self.failures],
                "fallback": copy.deepcopy(self.fallback),
                "manifestStatus": self.manifest_status,
                "exporterFormat": self.exporter_format,
                "weightFormat": self.weight_format,
                "graphFingerprint": self.graph_fingerprint,
                "reportRef": self.report_ref,
                "diagnostic": self.diagnostic,
                "attempts": copy.deepcopy(self.attempts)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected ConversionResult schemaVersion {SCHEMA_VERSION!r}")
        result = cls(data.get("strategyId"), data.get("outcome"),
                     validation_status=data.get("validationStatus", "not-validated"),
                     mlpackage_refs=data.get("mlpackageRefs"),
                     components_converted=data.get("componentsConverted"),
                     components_total=data.get("componentsTotal"),
                     failures=[FailureInfo.from_dict(f) for f in data.get("failures") or []],
                     fallback=data.get("fallback"),
                     manifest_status=data.get("manifestStatus"),
                     exporter_format=data.get("exporterFormat"),
                     weight_format=data.get("weightFormat"),
                     graph_fingerprint=data.get("graphFingerprint"),
                     report_ref=data.get("reportRef"),
                     diagnostic=data.get("diagnostic"),
                     attempts=data.get("attempts"))
        errors = validate_result_dict(result.to_dict())
        if errors:
            raise ValueError("invalid ConversionResult: " + "; ".join(errors))
        return result


def validate_result_dict(data):
    errors = []
    if not isinstance(data, dict):
        return ["result must be an object"]
    if data.get("schemaVersion") != SCHEMA_VERSION:
        errors.append(f"schemaVersion must be {SCHEMA_VERSION!r}")
    outcome = data.get("outcome")
    if outcome not in OUTCOMES:
        errors.append(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
    if data.get("validationStatus") not in VALIDATION_STATUSES:
        errors.append("validationStatus invalid")
    status = data.get("manifestStatus")
    if status not in MANIFEST_STATUSES:
        errors.append(f"manifestStatus must be an explicit one of {MANIFEST_STATUSES}, got {status!r}")
    if status == "full" and not (outcome == "full" and data.get("validated") is True):
        errors.append("manifestStatus=full requires outcome=full and validated=true")
    if data.get("validated") is True and data.get("validationStatus") != "validated":
        errors.append("validated=true requires validationStatus=validated")
    fallback = data.get("fallback") or {}
    if fallback.get("status") not in (None, "alternative", "failed"):
        errors.append("fallback.status must be alternative|failed")
    for failure in data.get("failures") or []:
        try:
            FailureInfo.from_dict(failure)
        except ValueError as exc:
            errors.append(f"failures: {exc}")
    return errors


def assert_publishable(manifest):
    """R1/X1 guard for a dict about to be written as ``bridge.json``."""
    errors = []
    status = (manifest or {}).get("status")
    if status not in MANIFEST_STATUSES:
        errors.append(
            f"published manifest needs an explicit status in {MANIFEST_STATUSES}, got {status!r}")
    if manifest.get("validated") is True and status not in ("full", "hybrid"):
        errors.append("validated=true must publish as full/hybrid, never blocked/alternative")
    if errors:
        raise ValueError("unpublishable manifest: " + "; ".join(errors))
    return True


def published_status_fields(result):
    """Fields a publisher writes from a ConversionResult.  Components are
    the runnable packages only for full/hybrid; a generated but unvalidated
    package on disk is *not* listed as a runnable component (X1)."""
    runnable = result.manifest_status in ("full", "hybrid")
    return {"status": result.manifest_status,
            "format": result.exporter_format,
            "weightFormat": result.weight_format,
            "validated": result.validated,
            "components": list(result.mlpackage_refs) if runnable else [],
            "diagnostic": result.diagnostic}


# ---- runner -------------------------------------------------------------------

def _interpret_validation(value, diagnostic_hint=None):
    """Normalize validator returns: bool, (bool, diag) [pipeline style], or
    dict with explicit status.  (False, '...unavailable...') maps to
    not-validated; an explicit False/raised mismatch maps to
    validation-failed (the runner forces that class on exceptions)."""
    if isinstance(value, dict):
        status = value.get("validationStatus") or value.get("status")
        if status in VALIDATION_STATUSES:
            return status, value.get("diagnostic") or diagnostic_hint
        if value.get("validated") is True:
            return "validated", value.get("diagnostic")
        if "validated" in value:
            return "validation-failed", value.get("diagnostic")
        return "not-validated", value.get("diagnostic")
    if isinstance(value, tuple) and len(value) == 2:
        ok, diagnostic = value
        if ok:
            return "validated", diagnostic
        text = str(diagnostic or "").lower()
        return ("not-validated" if "unavailable" in text else "validation-failed"), diagnostic
    if value is True:
        return "validated", diagnostic_hint
    if value is False:
        return "validation-failed", diagnostic_hint
    return "not-validated", diagnostic_hint


def _run_fallback(fallback_fn, context, primary_failures):
    if fallback_fn is None:
        return None, list(primary_failures)
    try:
        raw = fallback_fn(context) or {}
        ref = raw.get("ref") or raw.get("reportRef") or raw.get("path")
        return {"kind": raw.get("kind", "source"), "status": "alternative",
                "ref": ref, "diagnostic": raw.get("diagnostic")}, list(primary_failures)
    except Exception as exc:  # fallback failure never masks the primary failure
        info = classify_exception(exc)
        return {"kind": "source", "status": "failed",
                "ref": None, "diagnostic": str(exc)}, list(primary_failures) + [info]


def run_conversion(plan, *, registry=None, strategy_fn=None, graph=None,
                   validate=None, fallback=None, manifest=None, context=None):
    """Execute one plan with a (fake or bound) strategy callable.

    ``strategy_fn(context) -> {mlpackageRefs, componentsConverted,
    validated|validationStatus, diagnostic, reportRef}`` or raises a
    structured/classifiable exception.  ``validate`` (optional) is the
    independent Agent 10/pipeline validator.  ``fallback`` (optional) runs
    only when Core ML coverage is incomplete or unvalidated, and its
    success never changes ``outcome``.
    """
    spec = None
    if registry is not None:
        try:
            spec = registry.get(plan.strategy_id)
        except ValueError:
            spec = None
    if strategy_fn is None and registry is not None:
        strategy_fn = registry.callable_for(plan.strategy_id)

    failures = []
    if manifest is not None:
        failures.extend(failures_from_ingest_diagnostics(manifest))
    graph_failures = failures_from_graph(graph, spec) if graph else []
    failures.extend(graph_failures)

    total = list(plan.component_targets) or (_graph_components(graph) if graph else [])
    blocked_all = any(f.component is None and f.failure_class in
                      ("unsupported-op", "shape", "validation")
                      for f in graph_failures)
    blocked_components = {f.component for f in graph_failures if f.component}
    if blocked_all:
        eligible = []
    elif total:
        eligible = [c for c in total if c not in blocked_components]
    else:
        eligible = []
    ctx = {"plan": plan.to_dict(), "graph": graph,
           "manifestRef": copy.deepcopy(plan.manifest_ref),
           "manifest": manifest,
           "eligibleComponents": list(eligible),
           "context": context or {}}

    outcome_raw, refs, claimed = {}, [], []
    diagnostic = None
    report_ref = None
    ingest_blocked = bool(failures and manifest is not None
                          and failures_from_ingest_diagnostics(manifest))
    if plan.kind == "fallback":
        # A fallback plan never performs Core ML conversion: run the bound
        # callable as the fallback itself and keep outcome=failed.
        if strategy_fn is None:
            failures.append(FailureInfo(
                "tool-version", f"strategy {plan.strategy_id!r} has no bound callable"))
        else:
            try:
                outcome_raw = strategy_fn(ctx) or {}
            except Exception as exc:
                failures.append(classify_exception(exc))
        fb, failures = _run_fallback(
            (lambda c: {"kind": "source",
                        "ref": outcome_raw.get("ref") or outcome_raw.get("path"),
                        "diagnostic": outcome_raw.get("diagnostic")})
            if outcome_raw else None, ctx, failures)
        result = ConversionResult(
            plan.strategy_id, "failed", validation_status="not-validated",
            mlpackage_refs=[], components_converted=[], components_total=total,
            failures=failures, fallback=fb,
            exporter_format=plan.exporter_format,
            weight_format=plan.manifest_ref.get("weightFormat"),
            graph_fingerprint=plan.graph_fingerprint,
            report_ref=outcome_raw.get("reportRef"),
            diagnostic=outcome_raw.get("diagnostic"))
        result.attempts = [_attempt_record(plan, result)]
        return result

    if ingest_blocked:
        pass  # strategy not called; fallback not attempted on blocked input
        fb = None
    elif not eligible and (graph_failures or total):
        fb, failures = _run_fallback(fallback, ctx, failures)
    elif strategy_fn is None:
        failures.append(FailureInfo(
            "tool-version", f"strategy {plan.strategy_id!r} has no bound callable "
                            "in this slice (pipeline binding pending; see patch spec)"))
        fb, failures = _run_fallback(fallback, ctx, failures)
    else:
        try:
            outcome_raw = strategy_fn(ctx) or {}
            refs = list(outcome_raw.get("mlpackageRefs")
                        or ([outcome_raw.get("mlpackageRef")]
                            if outcome_raw.get("mlpackageRef") else [])
                        or ([outcome_raw.get("path")] if outcome_raw.get("path") else []))
            claimed = list(outcome_raw.get("componentsConverted") or [])
            diagnostic = outcome_raw.get("diagnostic")
            report_ref = outcome_raw.get("reportRef") or outcome_raw.get("report_ref")
        except Exception as exc:
            failures.append(classify_exception(exc))
            outcome_raw, refs, claimed = {}, [], []
        fb = None

    # Coverage classification: intersect claims with eligible components.
    if refs:
        converted = [c for c in claimed if c in eligible] if claimed else list(eligible)
        if not total and not claimed:
            converted = ["Model.mlpackage"]
            total = ["Model.mlpackage"]
    else:
        converted = []
    if total and converted and set(total) <= set(converted):
        outcome = "full"
        converted = list(total)
    elif converted:
        outcome = "partial"
    else:
        outcome = "failed"
        refs = []

    validation_status = "not-validated"
    if outcome != "failed":
        if validate is not None:
            try:
                vraw = validate({"plan": plan.to_dict(), "refs": list(refs),
                                 "componentsConverted": list(converted),
                                 "graph": graph})
                validation_status, vdiag = _interpret_validation(vraw, diagnostic)
                diagnostic = vdiag or diagnostic
            except Exception as exc:
                validation_status = "validation-failed"
                info = classify_exception(exc)
                failures.append(FailureInfo(
                    "validation", info.reason, cause_type=info.cause_type,
                    cause_message=info.cause_message,
                    details={"validatorCauseClass": info.failure_class,
                             **info.details}))
        elif "validated" in outcome_raw or "validationStatus" in outcome_raw:
            validation_status, vdiag = _interpret_validation(outcome_raw, diagnostic)
            diagnostic = vdiag or diagnostic
    if outcome == "full" and validation_status != "validated":
        failures.append(FailureInfo(
            "validation", f"full Core ML coverage is {validation_status}; "
                          "a generated package alone is not completion"))
    if outcome == "failed" and not failures:
        failures.append(FailureInfo(
            "unknown", "strategy produced no Core ML package refs",
            details={"strategyId": plan.strategy_id}))

    if fb is None and not ingest_blocked:
        if outcome == "failed" or validation_status != "validated":
            fb, failures = _run_fallback(fallback, ctx, failures)

    result = ConversionResult(
        plan.strategy_id, outcome, validation_status=validation_status,
        mlpackage_refs=refs, components_converted=converted,
        components_total=total, failures=failures, fallback=fb,
        exporter_format=plan.exporter_format,
        weight_format=plan.manifest_ref.get("weightFormat"),
        graph_fingerprint=plan.graph_fingerprint, report_ref=report_ref,
        diagnostic=diagnostic)
    result.attempts = [_attempt_record(plan, result)]
    return result


def _attempt_record(plan, result):
    return {"strategyId": plan.strategy_id, "signature": plan.signature(),
            "precision": plan.precision, "captureMethod": plan.capture_method,
            "outcome": result.outcome, "validationStatus": result.validation_status,
            "manifestStatus": result.manifest_status,
            "failureClass": result.failure.failure_class if result.failure else None}


def run_with_retries(plans, *, registry=None, strategy_fns=None, graph=None,
                     validate=None, fallback=None, manifest=None, context=None):
    """Execute plans in order under the retry budget + identical-retry guard.

    At most ``1 + retryBudget`` plans run.  A plan whose signature repeats an
    already-attempted signature raises :class:`IdenticalRetryError` *before*
    any callable runs again.  Stops early on validated full coverage.

    The returned (last) result retains *every* attempt's ``FailureInfo``
    in attempt order (R-A2), so a recovered or sidecar record never drops
    an earlier attempt's failure; per-attempt records in ``attempts``
    keep each attempt's own first-failure class unchanged.
    """
    plans = list(plans)
    if not plans:
        raise ValueError("run_with_retries needs at least one plan")
    budget = plans[0].retry_budget
    allowed = plans[:1 + budget]
    seen, attempts, failures, last = set(), [], [], None
    for plan in allowed:
        signature = plan.signature()
        if signature in seen:
            raise IdenticalRetryError(
                f"identical retry prevented for strategy {plan.strategy_id!r} "
                f"(precision={plan.precision!r}, capture={plan.capture_method!r}); "
                "change precision, capture method, shapes or targets first")
        seen.add(signature)
        fn = (strategy_fns or {}).get(plan.strategy_id)
        last = run_conversion(plan, registry=registry, strategy_fn=fn, graph=graph,
                              validate=validate, fallback=fallback,
                              manifest=manifest, context=context)
        attempts.extend(last.attempts)
        failures.extend(last.failures)
        if last.outcome == "full" and last.validated:
            break
    last.attempts = attempts
    last.failures = failures
    last.failure = failures[0] if failures else None
    return last
