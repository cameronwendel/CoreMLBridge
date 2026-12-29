"""Canonical quantization schemas and task quality gates.

Agent 07 slice (see docs/agents/AGENT-07.md).  Agent 07 owns the canonical
``PrecisionProfile`` and ``OptimizationCandidate`` schemas under Hermes
rulings R2.5/R3.5 (docs/INTERFACES.md): Agent 04 consumes them and adds
only additive ANE-transform metadata (the ``metadata`` bag on a candidate,
never a competing candidate schema).

This module is deliberately stdlib-only (mirroring ``bridge/convert.py``):
it defines schemas, split/threshold validation, quality-gate metrics, and
the accept/reject-rollback decision.  It does not run coremltools, does not
quantize weights, and does not touch original artifacts.  The legacy
executor stays ``bridge.optimization.optimize`` until Hermes wires a
serialized run; ``legacy_optimization_profile`` only maps its labels onto
the canonical schema.

Non-negotiable semantics enforced here:

- Correctness precedes optimization.  A gate verdict comes only from
  pre-registered thresholds applied to the *eval* split.  ``benchmarkRef``
  is an opaque reference carried on the candidate; decision logic never
  reads it (``benchmarkConsidered`` is always ``False`` on a decision), so
  smaller is never assumed faster.
- Calibration/eval split is enforced in the API: calibration and eval
  example ids must both be non-empty, duplicate-free, and disjoint.
- Originals are immutable: a candidate artifact must be a separate
  artifact from the base (different ref, and different digest when both
  digests are present), and ``originalImmutable`` is always ``True``.
- Reject-on-failure with rollback: a failed gate marks the candidate
  ``rejected`` and selects the last validated candidate (or, failing
  that, the base artifact) instead of the failed candidate.

Prior probe evidence (documented in VALIDATION.md / PERFORMANCE.md, prior
session, NOT re-verified by this slice): small BERT int8 + mixed passed
8 synthetic + 8 fixed-text checks; int4 was rejected after a held-out
label flip; accepted copies were NOT shown faster.
"""
import copy
import hashlib
import json
import math

SCHEMA_VERSION = "0.1"

PRECISION_DTYPES = ("float32", "float16", "bfloat16", "int8", "int4", "mixed")
QUANTIZED_WEIGHT_DTYPES = ("int8", "int4", "mixed")
WEIGHT_QUANTIZATION_MODES = ("linear_symmetric", "linear_asymmetric")
WEIGHT_QUANTIZATION_GRANULARITIES = ("per_channel", "per_tensor")
# Resolved compute precisions the legacy encoder path can name.
COMPUTE_PRECISIONS = ("float32", "float16")

VALIDATION_VERDICTS = ("validated", "rejected", "not-validated")
TASKS = ("classification", "embedding", "generation", "asr", "vision")
DECISIONS = ("accept", "reject-rollback")

# Canonical OptimizationCandidate keys.  Agent 04 additive metadata must
# live under "metadata" and may not reuse any of these names.
RESERVED_METADATA_KEYS = frozenset({
    "schemaVersion", "candidateId", "baseArtifactDigest", "baseArtifactRef",
    "transformId", "precisionProfile", "precisionProfileId",
    "candidateArtifactRef", "candidateArtifactDigest", "validationVerdict",
    "qualityReportRef", "benchmarkRef", "originalImmutable", "metadata",
})


class SplitOverlapError(ValueError):
    """Calibration and eval splits overlap, or a split repeats an id."""


# ---- shared validation helpers ----------------------------------------------

def _require_str(value, label):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _optional_ref(value, label):
    if value is None:
        return None
    return _require_str(value, label)


def _validate_digest(value, label):
    """Accept ``sha256-<64 hex>``, ``sha256:<64 hex>``, or bare 64-hex."""
    _require_str(value, label)
    text = value
    for prefix in ("sha256-", "sha256:"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if len(text) != 64 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ValueError(
            f"{label} must be a sha256 digest (64 hex chars, "
            f"optionally sha256-/sha256: prefixed), got {value!r}")
    return value


def _digest_body(value):
    text = value
    for prefix in ("sha256-", "sha256:"):
        if text.startswith(prefix):
            return text[len(prefix):].lower()
    return text.lower()


def _validate_metadata(metadata):
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    for key in metadata:
        _require_str(key, "metadata key")
        if key in RESERVED_METADATA_KEYS:
            raise ValueError(
                f"metadata key {key!r} collides with a canonical "
                "OptimizationCandidate field; Agent 04 additive metadata "
                "must use its own namespaced keys (e.g. 'ane.*')")
    copied = copy.deepcopy(metadata)
    try:
        json.dumps(copied)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata must be JSON-serializable: {exc}") from None
    return copied


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str)


# ---- PrecisionProfile ---------------------------------------------------------

_PROFILE_KEYS = frozenset({
    "schemaVersion", "profileId", "weightsPrecision", "activationsPrecision",
    "statePrecision", "sensitiveLayerOverrides", "weightQuantizationMode",
    "weightQuantizationGranularity",
})


class PrecisionProfile:
    """Canonical precision description (Agent 07 owns; R2.5/R3.5).

    Weights, activations, and state (KV-cache / recurrent state) precisions
    are separate fields -- the legacy single ``precision`` string (see
    ``bridge.optimization`` / ``bridge.encoders`` audit in AGENT-07.md)
    could not express them.  ``sensitiveLayerOverrides`` maps a layer/op
    name (stored verbatim; matching is the transform's job) to the
    precision that layer's *weights* must keep, overriding
    ``weightsPrecision`` for that layer.

    ``weightQuantizationMode``/``weightQuantizationGranularity`` default
    to ``linear_symmetric``/``per_channel`` (the legacy probe config)
    when weights are quantized, and must be ``None`` for float weights.
    """

    __slots__ = ("weights_precision", "activations_precision", "state_precision",
                 "sensitive_layer_overrides", "weight_quantization_mode",
                 "weight_quantization_granularity")

    def __init__(self, weights_precision="float32", activations_precision="float32",
                 state_precision="float32", sensitive_layer_overrides=None,
                 weight_quantization_mode=None, weight_quantization_granularity=None):
        for label, value in (("weightsPrecision", weights_precision),
                             ("activationsPrecision", activations_precision),
                             ("statePrecision", state_precision)):
            if value not in PRECISION_DTYPES:
                raise ValueError(f"{label} must be one of {PRECISION_DTYPES}, got {value!r}")
        overrides = dict(sensitive_layer_overrides or {})
        for name, precision in overrides.items():
            _require_str(name, "sensitiveLayerOverrides key")
            if precision not in PRECISION_DTYPES:
                raise ValueError(
                    f"sensitiveLayerOverrides[{name!r}] must be one of "
                    f"{PRECISION_DTYPES}, got {precision!r}")
        quantized = weights_precision in QUANTIZED_WEIGHT_DTYPES
        if quantized:
            if weight_quantization_mode is None:
                weight_quantization_mode = "linear_symmetric"
            if weight_quantization_granularity is None:
                weight_quantization_granularity = "per_channel"
        elif weight_quantization_mode is not None or weight_quantization_granularity is not None:
            raise ValueError(
                "weightQuantizationMode/Granularity apply only when "
                "weightsPrecision is int8/int4/mixed")
        if weight_quantization_mode is not None \
                and weight_quantization_mode not in WEIGHT_QUANTIZATION_MODES:
            raise ValueError(
                f"weightQuantizationMode must be one of {WEIGHT_QUANTIZATION_MODES}, "
                f"got {weight_quantization_mode!r}")
        if weight_quantization_granularity is not None \
                and weight_quantization_granularity not in WEIGHT_QUANTIZATION_GRANULARITIES:
            raise ValueError(
                f"weightQuantizationGranularity must be one of "
                f"{WEIGHT_QUANTIZATION_GRANULARITIES}, got {weight_quantization_granularity!r}")
        self.weights_precision = weights_precision
        self.activations_precision = activations_precision
        self.state_precision = state_precision
        self.sensitive_layer_overrides = overrides
        self.weight_quantization_mode = weight_quantization_mode
        self.weight_quantization_granularity = weight_quantization_granularity

    def _payload(self):
        return {"schemaVersion": SCHEMA_VERSION,
                "weightsPrecision": self.weights_precision,
                "activationsPrecision": self.activations_precision,
                "statePrecision": self.state_precision,
                "sensitiveLayerOverrides": dict(sorted(self.sensitive_layer_overrides.items())),
                "weightQuantizationMode": self.weight_quantization_mode,
                "weightQuantizationGranularity": self.weight_quantization_granularity}

    def signature(self):
        """``qp1:`` identity over the full profile (Hermes-ratifiable id)."""
        return "qp1:" + hashlib.sha256(_canonical_json(self._payload()).encode("utf-8")).hexdigest()

    def to_dict(self):
        payload = self._payload()
        return {"schemaVersion": payload["schemaVersion"], "profileId": self.signature(),
                **{k: copy.deepcopy(v) for k, v in payload.items() if k != "schemaVersion"}}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("precisionProfile must be an object")
        unknown = set(data) - _PROFILE_KEYS
        if unknown:
            raise ValueError(f"unknown PrecisionProfile fields {sorted(unknown)}; "
                             "additive fields require a schema decision by Hermes")
        if data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected PrecisionProfile schemaVersion {SCHEMA_VERSION!r}")
        profile = cls(data.get("weightsPrecision", "float32"),
                      data.get("activationsPrecision", "float32"),
                      data.get("statePrecision", "float32"),
                      sensitive_layer_overrides=data.get("sensitiveLayerOverrides"),
                      weight_quantization_mode=data.get("weightQuantizationMode"),
                      weight_quantization_granularity=data.get("weightQuantizationGranularity"))
        if data.get("profileId") is not None and data["profileId"] != profile.signature():
            raise ValueError("precisionProfile profileId does not match its contents")
        return profile

    def __eq__(self, other):
        return isinstance(other, PrecisionProfile) and self.to_dict() == other.to_dict()

    def __repr__(self):
        return (f"PrecisionProfile(weights={self.weights_precision!r}, "
                f"activations={self.activations_precision!r}, state={self.state_precision!r}, "
                f"overrides={self.sensitive_layer_overrides!r})")


def encoder_precision_profile(precision="auto", model_type=None):
    """Resolved PrecisionProfile for the legacy encoder compute precision.

    Mirrors ``bridge.encoders.convert`` exactly: ``auto`` resolves to
    float32 for BERT/RoBERTa (their attention-bias constant breaks in
    fp16) and float16 otherwise; explicit values pass through.  Weights,
    activations, and state all take the resolved compute precision --
    that conflation is precisely what separate fields now make visible.
    """
    if precision == "auto":
        resolved = "float32" if model_type in ("bert", "roberta") else "float16"
    elif precision in COMPUTE_PRECISIONS:
        resolved = precision
    else:
        raise ValueError(f"Unsupported conversion precision {precision!r}; "
                         f"expected auto|float16|float32")
    return PrecisionProfile(weights_precision=resolved,
                            activations_precision=resolved,
                            state_precision=resolved)


def legacy_optimization_profile(precision, base_compute_precision="float16"):
    """Canonical profile for a legacy ``bridge.optimization`` label.

    ``int8``/``int4``/``mixed`` become the weights precision;
    activations/state take ``base_compute_precision`` (the base package's
    compute precision, which the legacy path never recorded per-field --
    callers that know it should pass it).  The legacy ``mixed`` path
    excluded the first/last eligible constants positionally, not by
    name, so no named ``sensitiveLayerOverrides`` can be claimed here.
    """
    if precision not in ("int8", "int4", "mixed"):
        raise ValueError("Choose int8, int4 or mixed precision.")
    if base_compute_precision not in COMPUTE_PRECISIONS:
        raise ValueError(f"baseComputePrecision must be one of {COMPUTE_PRECISIONS}, "
                         f"got {base_compute_precision!r}")
    return PrecisionProfile(weights_precision=precision,
                            activations_precision=base_compute_precision,
                            state_precision=base_compute_precision)


# ---- OptimizationCandidate ----------------------------------------------------

_CANDIDATE_KEYS = frozenset({
    "schemaVersion", "candidateId", "baseArtifactDigest", "baseArtifactRef",
    "transformId", "precisionProfile", "precisionProfileId",
    "candidateArtifactRef", "candidateArtifactDigest", "validationVerdict",
    "qualityReportRef", "benchmarkRef", "originalImmutable", "metadata",
})


class OptimizationCandidate:
    """One optimization candidate derived from an immutable base artifact.

    Exact canonical fields are published in docs/agents/AGENT-07.md.
    ``metadata`` is the sole extension point: Agent 04 adds additive ANE
    metadata there (namespaced keys); it may not redefine canonical
    fields.  ``benchmarkRef`` is opaque provenance only -- no code path
    here treats its presence, or a smaller artifact, as evidence of
    speed or correctness.
    """

    __slots__ = ("base_artifact_digest", "base_artifact_ref", "transform_id",
                 "precision_profile", "candidate_artifact_ref",
                 "candidate_artifact_digest", "validation_verdict",
                 "quality_report_ref", "benchmark_ref", "metadata")

    def __init__(self, base_artifact_digest, transform_id, candidate_artifact_ref,
                 *, precision_profile=None, base_artifact_ref=None,
                 candidate_artifact_digest=None, validation_verdict="not-validated",
                 quality_report_ref=None, benchmark_ref=None, metadata=None):
        self.base_artifact_digest = _validate_digest(base_artifact_digest, "baseArtifactDigest")
        self.base_artifact_ref = _optional_ref(base_artifact_ref, "baseArtifactRef")
        self.transform_id = _require_str(transform_id, "transformId")
        if precision_profile is None:
            profile = PrecisionProfile()
        elif isinstance(precision_profile, PrecisionProfile):
            profile = precision_profile
        elif isinstance(precision_profile, dict):
            profile = PrecisionProfile.from_dict(precision_profile)
        else:
            raise ValueError("precisionProfile must be a PrecisionProfile or dict")
        self.precision_profile = profile
        self.candidate_artifact_ref = _require_str(candidate_artifact_ref, "candidateArtifactRef")
        if self.base_artifact_ref is not None \
                and candidate_artifact_ref == self.base_artifact_ref:
            raise ValueError("candidateArtifactRef must differ from baseArtifactRef: "
                             "the original artifact is immutable and candidates are separate")
        self.candidate_artifact_digest = (
            _validate_digest(candidate_artifact_digest, "candidateArtifactDigest")
            if candidate_artifact_digest is not None else None)
        if self.candidate_artifact_digest is not None \
                and _digest_body(self.candidate_artifact_digest) == _digest_body(self.base_artifact_digest):
            raise ValueError("candidateArtifactDigest must differ from baseArtifactDigest: "
                             "a candidate identical to the base is not a separate artifact")
        if validation_verdict not in VALIDATION_VERDICTS:
            raise ValueError(f"validationVerdict must be one of {VALIDATION_VERDICTS}, "
                             f"got {validation_verdict!r}")
        self.validation_verdict = validation_verdict
        self.quality_report_ref = _optional_ref(quality_report_ref, "qualityReportRef")
        self.benchmark_ref = _optional_ref(benchmark_ref, "benchmarkRef")
        self.metadata = _validate_metadata(metadata)

    def candidate_id(self):
        """``oc1:`` identity over the immutable derivation (base + transform
        + profile + candidate artifact).  Verdict/refs/metadata are not
        part of identity, so re-verdicting a candidate keeps its id."""
        payload = {"baseArtifactDigest": self.base_artifact_digest,
                   "baseArtifactRef": self.base_artifact_ref,
                   "transformId": self.transform_id,
                   "precisionProfileId": self.precision_profile.signature(),
                   "candidateArtifactRef": self.candidate_artifact_ref,
                   "candidateArtifactDigest": self.candidate_artifact_digest}
        return "oc1:" + hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION,
                "candidateId": self.candidate_id(),
                "baseArtifactDigest": self.base_artifact_digest,
                "baseArtifactRef": self.base_artifact_ref,
                "transformId": self.transform_id,
                "precisionProfile": self.precision_profile.to_dict(),
                "precisionProfileId": self.precision_profile.signature(),
                "candidateArtifactRef": self.candidate_artifact_ref,
                "candidateArtifactDigest": self.candidate_artifact_digest,
                "validationVerdict": self.validation_verdict,
                "qualityReportRef": self.quality_report_ref,
                "benchmarkRef": self.benchmark_ref,
                "originalImmutable": True,
                "metadata": copy.deepcopy(self.metadata)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("candidate must be an object")
        unknown = set(data) - _CANDIDATE_KEYS
        if unknown:
            raise ValueError(f"unknown OptimizationCandidate fields {sorted(unknown)}; "
                             "Agent 04 additive metadata belongs under 'metadata'")
        if data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected OptimizationCandidate schemaVersion {SCHEMA_VERSION!r}")
        if data.get("originalImmutable", True) is not True:
            raise ValueError("originalImmutable must be true; original artifacts are immutable")
        candidate = cls(data.get("baseArtifactDigest"), data.get("transformId"),
                        data.get("candidateArtifactRef"),
                        precision_profile=data.get("precisionProfile"),
                        base_artifact_ref=data.get("baseArtifactRef"),
                        candidate_artifact_digest=data.get("candidateArtifactDigest"),
                        validation_verdict=data.get("validationVerdict", "not-validated"),
                        quality_report_ref=data.get("qualityReportRef"),
                        benchmark_ref=data.get("benchmarkRef"),
                        metadata=data.get("metadata"))
        if data.get("candidateId") is not None and data["candidateId"] != candidate.candidate_id():
            raise ValueError("candidateId does not match the candidate's immutable derivation")
        if data.get("precisionProfileId") is not None \
                and data["precisionProfileId"] != candidate.precision_profile.signature():
            raise ValueError("precisionProfileId does not match precisionProfile")
        return candidate

    def _replace(self, **changes):
        fields = {"precision_profile": self.precision_profile,
                  "base_artifact_ref": self.base_artifact_ref,
                  "candidate_artifact_digest": self.candidate_artifact_digest,
                  "validation_verdict": self.validation_verdict,
                  "quality_report_ref": self.quality_report_ref,
                  "benchmark_ref": self.benchmark_ref,
                  "metadata": copy.deepcopy(self.metadata)}
        fields.update(changes)
        return OptimizationCandidate(self.base_artifact_digest, self.transform_id,
                                     self.candidate_artifact_ref, **fields)

    def with_validation(self, verdict, *, quality_report_ref=None, benchmark_ref=None):
        """New candidate with a gate verdict; this candidate is unchanged.

        ``benchmark_ref`` is copied provenance only: passing one never
        influences the verdict, and omitting one never blocks acceptance.
        """
        if verdict not in VALIDATION_VERDICTS:
            raise ValueError(f"validationVerdict must be one of {VALIDATION_VERDICTS}, got {verdict!r}")
        return self._replace(
            validation_verdict=verdict,
            quality_report_ref=self.quality_report_ref if quality_report_ref is None else quality_report_ref,
            benchmark_ref=self.benchmark_ref if benchmark_ref is None else benchmark_ref)

    def with_metadata(self, additive):
        """New candidate with additive metadata merged (Agent 04's hook).

        Reserved canonical names are rejected by ``_validate_metadata``;
        merging into an existing key replaces that metadata key only.
        """
        merged = {**copy.deepcopy(self.metadata), **copy.deepcopy(dict(additive or {}))}
        return self._replace(metadata=_validate_metadata(merged))

    def __repr__(self):
        return (f"OptimizationCandidate(candidate_id={self.candidate_id()!r}, "
                f"transform={self.transform_id!r}, verdict={self.validation_verdict!r})")


def validate_candidate_dict(data):
    errors = []
    try:
        OptimizationCandidate.from_dict(data)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return errors


# ---- splits and pre-registered thresholds -------------------------------------

def validate_splits(calibration_ids, eval_ids):
    """Enforce the calibration/eval split in the API (fail closed).

    Both id lists must be non-empty sequences of hashable ids with no
    duplicates, and the two sets must be disjoint -- a calibration
    example can never double as a held-out eval example (the probe's
    int4 lesson: held-out checks are what caught the label flip).
    Returns ``{"calibrationExampleCount", "evalExampleCount"}``.
    """
    checked = {}
    for label, ids in (("calibrationIds", calibration_ids), ("evalIds", eval_ids)):
        if isinstance(ids, (str, bytes)) or not isinstance(ids, (list, tuple)):
            raise SplitOverlapError(f"{label} must be a list of example ids")
        if not ids:
            raise SplitOverlapError(f"{label} must be non-empty")
        seen = set()
        for example_id in ids:
            if isinstance(example_id, bool) or not isinstance(example_id, (str, int)):
                raise SplitOverlapError(f"{label} entries must be str/int ids, got {example_id!r}")
            if example_id in seen:
                raise SplitOverlapError(f"{label} repeats example id {example_id!r}")
            seen.add(example_id)
        checked[label] = seen
    overlap = sorted(checked["calibrationIds"] & checked["evalIds"], key=repr)
    if overlap:
        raise SplitOverlapError(
            f"calibration/eval split overlap on {overlap}: calibration examples "
            "must never be reused as held-out eval examples")
    return {"calibrationExampleCount": len(calibration_ids),
            "evalExampleCount": len(eval_ids)}


_THRESHOLD_RANGES = {
    "minLabelAgreement": (0.0, 1.0),
    "maxMeanProbabilityDivergence": (0.0, None),
    "minMeanEmbeddingCosineSimilarity": (-1.0, 1.0),
    "minEmbeddingCosineSimilarity": (-1.0, 1.0),
    "maxMeanLogitDivergence": (0.0, None),
    "maxPerplexityIncreaseRatio": (0.0, None),
    "maxWer": (0.0, None),
}
_THRESHOLD_KEYS = frozenset(_THRESHOLD_RANGES) | {"schemaVersion"}


class QualityThresholds:
    """Pre-registered gate thresholds: built before evaluation, frozen
    into the gate report verbatim, and never tuned from candidate output
    inside this API.  At least one threshold must be set, and a task
    with no applicable threshold fails closed at evaluation time."""

    __slots__ = ("min_label_agreement", "max_mean_probability_divergence",
                 "min_mean_embedding_cosine_similarity", "min_embedding_cosine_similarity",
                 "max_mean_logit_divergence", "max_perplexity_increase_ratio", "max_wer")

    def __init__(self, *, min_label_agreement=None, max_mean_probability_divergence=None,
                 min_mean_embedding_cosine_similarity=None, min_embedding_cosine_similarity=None,
                 max_mean_logit_divergence=None, max_perplexity_increase_ratio=None,
                 max_wer=None):
        values = {"minLabelAgreement": min_label_agreement,
                  "maxMeanProbabilityDivergence": max_mean_probability_divergence,
                  "minMeanEmbeddingCosineSimilarity": min_mean_embedding_cosine_similarity,
                  "minEmbeddingCosineSimilarity": min_embedding_cosine_similarity,
                  "maxMeanLogitDivergence": max_mean_logit_divergence,
                  "maxPerplexityIncreaseRatio": max_perplexity_increase_ratio,
                  "maxWer": max_wer}
        for name, (low, high) in _THRESHOLD_RANGES.items():
            value = values[name]
            if value is None:
                continue
            number = _finite_number(value, name)
            if number < low or (high is not None and number > high):
                raise ValueError(f"{name} must be in [{low}, {high}], got {number}")
            values[name] = number
        if all(v is None for v in values.values()):
            raise ValueError("at least one quality threshold must be pre-registered")
        for name, value in values.items():
            setattr(self, _snake(name), value)

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION,
                **{name: getattr(self, _snake(name)) for name in _THRESHOLD_RANGES}}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("thresholds must be an object")
        unknown = set(data) - _THRESHOLD_KEYS
        if unknown:
            raise ValueError(f"unknown threshold fields {sorted(unknown)}")
        if data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected thresholds schemaVersion {SCHEMA_VERSION!r}")
        return cls(**{_snake(name): data.get(name) for name in _THRESHOLD_RANGES})

    def __repr__(self):
        return f"QualityThresholds({self.to_dict()!r})"


def _snake(camel):
    out = []
    for char in camel:
        if char.isupper():
            out.append("_")
            out.append(char.lower())
        else:
            out.append(char)
    return "".join(out)


# ---- metric extraction ----------------------------------------------------------

def _aligned(baseline_outputs, candidate_outputs, eval_count):
    for label, outputs in (("baselineOutputs", baseline_outputs), ("candidateOutputs", candidate_outputs)):
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, (list, tuple)):
            raise ValueError(f"{label} must be a list aligned with evalIds")
        if len(outputs) != eval_count:
            raise ValueError(f"{label} has {len(outputs)} entries but evalIds has "
                             f"{eval_count}; outputs must align with the eval split only")
    return list(baseline_outputs), list(candidate_outputs)


def _argmax(row):
    best = 0
    for i in range(1, len(row)):
        if row[i] > row[best]:
            best = i
    return best


def _softmax(row):
    peak = max(row)
    exps = [math.exp(v - peak) for v in row]
    total = sum(exps)
    return [v / total for v in exps]


def _probabilities(example, label):
    """Return (label_or_None, normalized probabilities) for one example.

    Accepts a probability row, ``{"probabilities": row}``, or
    ``{"logits": row}`` (softmaxed); an explicit ``label`` wins over argmax.
    """
    explicit = None
    is_logits = False
    if isinstance(example, dict):
        explicit = example.get("label")
        if "probabilities" in example:
            row = example["probabilities"]
        elif "logits" in example:
            row, is_logits = example["logits"], True
        else:
            raise ValueError(f"{label} object needs 'probabilities' or 'logits'")
    else:
        row = example
    if not isinstance(row, (list, tuple)) or not row:
        raise ValueError(f"{label} probabilities/logits must be a non-empty row")
    values = [_finite_number(v, label) for v in row]
    if is_logits:
        values = _softmax(values)
    else:
        if any(v < 0 for v in values):
            raise ValueError(f"{label} probabilities must be non-negative")
        total = sum(values)
        if total <= 0:
            raise ValueError(f"{label} probabilities must sum to a positive value")
        values = [v / total for v in values]
    return explicit, values


def _embedding(example, label):
    if isinstance(example, dict):
        if "embedding" not in example:
            raise ValueError(f"{label} object needs an 'embedding' row")
        example = example["embedding"]
    if not isinstance(example, (list, tuple)) or not example:
        raise ValueError(f"{label} embedding must be a non-empty row")
    return [_finite_number(v, label) for v in example]


def _cosine(a, b, label):
    if len(a) != len(b):
        raise ValueError(f"{label} baseline/candidate dimensions differ ({len(a)} vs {len(b)})")
    denom = math.sqrt(sum(v * v for v in a)) * math.sqrt(sum(v * v for v in b))
    if denom <= 0:
        raise ValueError(f"{label} embedding has zero norm; cosine similarity is undefined")
    return sum(x * y for x, y in zip(a, b)) / denom


def _logit_rows(example, label):
    token_ids = None
    if isinstance(example, dict):
        if "logits" not in example:
            raise ValueError(f"{label} object needs 'logits' rows")
        rows = example["logits"]
        token_ids = example.get("tokenIds", example.get("targetTokenIds"))
    else:
        rows = example
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(f"{label} logits must be a non-empty list of rows")
    checked = []
    width = None
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"{label} logit rows must be non-empty")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{label} logit rows have inconsistent widths")
        checked.append([_finite_number(v, label) for v in row])
    if token_ids is not None:
        if not isinstance(token_ids, (list, tuple)) or len(token_ids) != len(checked):
            raise ValueError(f"{label} tokenIds must align with logit rows")
        for token in token_ids:
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < width:
                raise ValueError(f"{label} tokenIds must be ints in [0, {width}), got {token!r}")
        token_ids = list(token_ids)
    return checked, token_ids


def _perplexity(rows, token_ids):
    total = 0.0
    for row, token in zip(rows, token_ids):
        probs = _softmax(row)
        total += -math.log(max(probs[token], 1e-300))
    return math.exp(total / len(rows))


def _word_edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref_word != hyp_word)))
        previous = current
    return previous[-1]


def _vision_label(example, label):
    if isinstance(example, dict):
        for key in ("label", "predictedLabel", "predicted_label"):
            if key in example:
                return example[key]
        # {"probabilities": [...]} objects: label is the argmax.
        _, probs = _probabilities(example, label)
        return _argmax(probs)
    if isinstance(example, (str, int)) and not isinstance(example, bool):
        return example
    raise ValueError(f"{label} vision output must be a label (str/int) or an object with one")


# ---- quality gate ---------------------------------------------------------------

class QualityGateResult:
    """Outcome of ``evaluate_quality_gate``: verdict, metrics, thresholds,
    split accounting, and per-check failures (never merged into a bare bool
    without the reasons)."""

    __slots__ = ("task", "verdict", "passed", "metrics", "thresholds", "failures",
                 "calibration_split_id", "eval_split_id",
                 "calibration_example_count", "eval_example_count", "candidate_id")

    def __init__(self, task, passed, metrics, thresholds, failures, *,
                 calibration_split_id=None, eval_split_id=None,
                 calibration_example_count=0, eval_example_count=0, candidate_id=None):
        self.task = task
        self.passed = bool(passed)
        self.verdict = "validated" if self.passed else "rejected"
        self.metrics = copy.deepcopy(metrics)
        self.thresholds = thresholds.to_dict() if isinstance(thresholds, QualityThresholds) \
            else copy.deepcopy(thresholds)
        self.failures = list(failures)
        self.calibration_split_id = calibration_split_id
        self.eval_split_id = eval_split_id
        self.calibration_example_count = calibration_example_count
        self.eval_example_count = eval_example_count
        self.candidate_id = candidate_id

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION,
                "task": self.task,
                "verdict": self.verdict,
                "passed": self.passed,
                "metrics": copy.deepcopy(self.metrics),
                "thresholds": copy.deepcopy(self.thresholds),
                "failures": list(self.failures),
                "calibrationSplitId": self.calibration_split_id,
                "evalSplitId": self.eval_split_id,
                "calibrationExampleCount": self.calibration_example_count,
                "evalExampleCount": self.eval_example_count,
                "candidateId": self.candidate_id}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("schemaVersion") != SCHEMA_VERSION:
            raise ValueError(f"expected QualityGateResult schemaVersion {SCHEMA_VERSION!r}")
        result = cls(data.get("task"), data.get("passed"), data.get("metrics") or {},
                     data.get("thresholds") or {}, data.get("failures") or [],
                     calibration_split_id=data.get("calibrationSplitId"),
                     eval_split_id=data.get("evalSplitId"),
                     calibration_example_count=data.get("calibrationExampleCount", 0),
                     eval_example_count=data.get("evalExampleCount", 0),
                     candidate_id=data.get("candidateId"))
        if data.get("verdict") not in (None, result.verdict):
            raise ValueError("verdict does not match passed")
        return result


def evaluate_quality_gate(task, baseline_outputs, candidate_outputs, *,
                          calibration_ids, eval_ids, thresholds,
                          calibration_split_id=None, eval_split_id=None,
                          candidate_id=None, reference_transcripts=None):
    """Evaluate a candidate against pre-registered thresholds on eval only.

    ``baseline_outputs``/``candidate_outputs`` must align element-for-element
    with ``eval_ids``.  Calibration ids are accepted (and split-checked)
    so callers declare the split and cannot silently evaluate on
    calibration data; calibration outputs themselves are not scored here.

    Task metric interfaces (all plain Python data, stdlib only):

    - classification: probability rows or ``{"probabilities"|"logits",
      "label"?}`` -> ``labelAgreement``, ``meanAbsoluteProbabilityDivergence``,
      ``maxAbsoluteProbabilityDivergence``.
    - embedding: vector rows or ``{"embedding": row}`` ->
      ``meanCosineSimilarity``, ``minCosineSimilarity``.
    - generation: logit-row lists or ``{"logits": rows, "tokenIds"?}`` ->
      ``meanAbsoluteLogitDivergence``, and when tokenIds are present
      ``baselinePerplexity``/``candidatePerplexity``/
      ``perplexityIncreaseRatio`` (candidate / baseline).
    - asr: transcript strings -> ``wer`` (candidate vs baseline-as-reference,
      a proxy reference not ground truth, or vs ``reference_transcripts``
      when supplied; micro-averaged word edits / reference words,
      casefolded whitespace split).
    - vision: labels (str/int) or ``{"label"|"probabilities"}`` ->
      ``labelAgreement``.

    A task with no applicable pre-registered threshold fails closed
    (verdict ``rejected`` with the reason recorded), never passes.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    counts = validate_splits(calibration_ids, eval_ids)
    if isinstance(thresholds, dict):
        thresholds = QualityThresholds.from_dict(thresholds)
    if not isinstance(thresholds, QualityThresholds):
        raise ValueError("thresholds must be a QualityThresholds (pre-registered before evaluation)")
    baseline, candidate = _aligned(baseline_outputs, candidate_outputs, counts["evalExampleCount"])
    failures = []
    metrics = {}

    def check(condition, message):
        if not condition:
            failures.append(message)

    if task in ("classification", "vision"):
        if task == "classification":
            base_pairs = [_probabilities(v, "baseline") for v in baseline]
            cand_pairs = [_probabilities(v, "candidate") for v in candidate]
            for (bl, bp), (cl, cp) in zip(base_pairs, cand_pairs):
                if len(bp) != len(cp):
                    raise ValueError("baseline/candidate probability widths differ")
            base_labels = [l if l is not None else _argmax(p) for l, p in base_pairs]
            cand_labels = [l if l is not None else _argmax(p) for l, p in cand_pairs]
            divergences = [sum(abs(a - b) for a, b in zip(bp, cp))
                           for (_, bp), (_, cp) in zip(base_pairs, cand_pairs)]
        else:
            base_labels = [_vision_label(v, "baseline") for v in baseline]
            cand_labels = [_vision_label(v, "candidate") for v in candidate]
            divergences = None
        agreement = sum(a == b for a, b in zip(base_labels, cand_labels)) / len(base_labels)
        metrics["labelAgreement"] = agreement
        if divergences is not None:
            metrics["meanAbsoluteProbabilityDivergence"] = sum(divergences) / len(divergences)
            metrics["maxAbsoluteProbabilityDivergence"] = max(divergences)
        checked_any = False
        if thresholds.min_label_agreement is not None:
            checked_any = True
            check(agreement >= thresholds.min_label_agreement,
                  f"labelAgreement {agreement:.6g} < pre-registered minimum "
                  f"{thresholds.min_label_agreement:.6g}")
        if divergences is not None and thresholds.max_mean_probability_divergence is not None:
            checked_any = True
            check(metrics["meanAbsoluteProbabilityDivergence"]
                  <= thresholds.max_mean_probability_divergence,
                  f"meanAbsoluteProbabilityDivergence "
                  f"{metrics['meanAbsoluteProbabilityDivergence']:.6g} > pre-registered "
                  f"maximum {thresholds.max_mean_probability_divergence:.6g}")
        if not checked_any:
            failures.append(f"no {task} threshold was pre-registered; failing closed")

    elif task == "embedding":
        sims = [_cosine(_embedding(b, "baseline"), _embedding(c, "candidate"), "embedding")
                for b, c in zip(baseline, candidate)]
        metrics["meanCosineSimilarity"] = sum(sims) / len(sims)
        metrics["minCosineSimilarity"] = min(sims)
        checked_any = False
        if thresholds.min_mean_embedding_cosine_similarity is not None:
            checked_any = True
            check(metrics["meanCosineSimilarity"] >= thresholds.min_mean_embedding_cosine_similarity,
                  f"meanCosineSimilarity {metrics['meanCosineSimilarity']:.6g} < "
                  f"pre-registered minimum {thresholds.min_mean_embedding_cosine_similarity:.6g}")
        if thresholds.min_embedding_cosine_similarity is not None:
            checked_any = True
            check(metrics["minCosineSimilarity"] >= thresholds.min_embedding_cosine_similarity,
                  f"minCosineSimilarity {metrics['minCosineSimilarity']:.6g} < "
                  f"pre-registered minimum {thresholds.min_embedding_cosine_similarity:.6g}")
        if not checked_any:
            failures.append("no embedding threshold was pre-registered; failing closed")

    elif task == "generation":
        divergences, base_ppls, cand_ppls = [], [], []
        for b, c in zip(baseline, candidate):
            base_rows, base_tokens = _logit_rows(b, "baseline")
            cand_rows, cand_tokens = _logit_rows(c, "candidate")
            if len(base_rows) != len(cand_rows) or len(base_rows[0]) != len(cand_rows[0]):
                raise ValueError("baseline/candidate generation shapes differ")
            diffs = [abs(x - y) for br, cr in zip(base_rows, cand_rows) for x, y in zip(br, cr)]
            divergences.extend(diffs)
            if base_tokens is not None and cand_tokens is not None:
                base_ppls.append(_perplexity(base_rows, base_tokens))
                cand_ppls.append(_perplexity(cand_rows, cand_tokens))
        metrics["meanAbsoluteLogitDivergence"] = sum(divergences) / len(divergences)
        metrics["maxAbsoluteLogitDivergence"] = max(divergences)
        if base_ppls:
            metrics["baselinePerplexity"] = sum(base_ppls) / len(base_ppls)
            metrics["candidatePerplexity"] = sum(cand_ppls) / len(cand_ppls)
            metrics["perplexityIncreaseRatio"] = \
                metrics["candidatePerplexity"] / metrics["baselinePerplexity"] \
                if metrics["baselinePerplexity"] > 0 else None
        checked_any = False
        if thresholds.max_mean_logit_divergence is not None:
            checked_any = True
            check(metrics["meanAbsoluteLogitDivergence"] <= thresholds.max_mean_logit_divergence,
                  f"meanAbsoluteLogitDivergence {metrics['meanAbsoluteLogitDivergence']:.6g} > "
                  f"pre-registered maximum {thresholds.max_mean_logit_divergence:.6g}")
        if thresholds.max_perplexity_increase_ratio is not None:
            checked_any = True
            ratio = metrics.get("perplexityIncreaseRatio")
            check(ratio is not None and ratio <= thresholds.max_perplexity_increase_ratio,
                  f"perplexityIncreaseRatio {ratio!r} exceeds pre-registered maximum "
                  f"{thresholds.max_perplexity_increase_ratio:.6g} (tokenIds required)")
        if not checked_any:
            failures.append("no generation threshold was pre-registered; failing closed")

    elif task == "asr":
        references = baseline
        if reference_transcripts is not None:
            if not isinstance(reference_transcripts, (list, tuple)) \
                    or len(reference_transcripts) != len(candidate):
                raise ValueError("referenceTranscripts must align with evalIds")
            references = list(reference_transcripts)
        edits = words = 0
        for ref, hyp in zip(references, candidate):
            if not isinstance(ref, str) or not isinstance(hyp, str):
                raise ValueError("ASR transcripts must be strings")
            ref_words, hyp_words = ref.casefold().split(), hyp.casefold().split()
            edits += _word_edits(ref_words, hyp_words)
            words += len(ref_words)
        if words == 0:
            wer = 0.0 if all(not c.casefold().split() for c in candidate) else 1.0
        else:
            wer = edits / words
        metrics["wer"] = wer
        metrics["wordErrorRate"] = wer
        if thresholds.max_wer is not None:
            check(wer <= thresholds.max_wer,
                  f"wer {wer:.6g} > pre-registered maximum {thresholds.max_wer:.6g}")
        else:
            failures.append("no ASR threshold was pre-registered; failing closed")

    return QualityGateResult(
        task, not failures, metrics, thresholds, failures,
        calibration_split_id=_optional_ref(calibration_split_id, "calibrationSplitId"),
        eval_split_id=_optional_ref(eval_split_id, "evalSplitId"),
        calibration_example_count=counts["calibrationExampleCount"],
        eval_example_count=counts["evalExampleCount"],
        candidate_id=candidate_id)


# ---- reject-on-failure / rollback decision ---------------------------------------

class CandidateDecision:
    """Gate-driven selection: accept the candidate, or reject it and roll
    back to the last validated candidate (or the base artifact)."""

    __slots__ = ("decision", "candidate", "selected_artifact_ref",
                 "selected_artifact_digest", "rollback_to_candidate_id", "reasons")

    def __init__(self, decision, candidate, selected_artifact_ref,
                 selected_artifact_digest, rollback_to_candidate_id, reasons):
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
        self.decision = decision
        self.candidate = candidate
        self.selected_artifact_ref = selected_artifact_ref
        self.selected_artifact_digest = selected_artifact_digest
        self.rollback_to_candidate_id = rollback_to_candidate_id
        self.reasons = list(reasons)

    def to_dict(self):
        return {"schemaVersion": SCHEMA_VERSION,
                "decision": self.decision,
                "candidate": self.candidate.to_dict(),
                "selectedArtifactRef": self.selected_artifact_ref,
                "selectedArtifactDigest": self.selected_artifact_digest,
                "rollbackToCandidateId": self.rollback_to_candidate_id,
                "reasons": list(self.reasons),
                # Selection never consults benchmarkRef or artifact size:
                # smaller is never assumed faster, and a benchmark ref is
                # not correctness evidence.
                "benchmarkConsidered": False}


def decide_candidate_on_gate(candidate, gate_result, last_validated_candidate=None):
    """Apply a gate verdict to a candidate (reject-on-failure + rollback).

    A gate report naming a different candidate cannot promote this one.
    On rejection the selected artifact is the last validated candidate's
    artifact, or the immutable base artifact when there is none.  The
    candidate's ``benchmarkRef`` is never consulted.
    """
    if not isinstance(candidate, OptimizationCandidate):
        raise ValueError("candidate must be an OptimizationCandidate")
    if not isinstance(gate_result, QualityGateResult):
        raise ValueError("gate_result must be a QualityGateResult")
    if gate_result.candidate_id is not None \
            and gate_result.candidate_id != candidate.candidate_id():
        raise ValueError("quality gate report belongs to a different candidate; "
                         "it cannot promote or reject this candidate")
    if last_validated_candidate is not None:
        if not isinstance(last_validated_candidate, OptimizationCandidate):
            raise ValueError("last_validated_candidate must be an OptimizationCandidate")
        if last_validated_candidate.validation_verdict != "validated":
            raise ValueError("rollback target must itself be validated")
    if gate_result.passed:
        updated = candidate.with_validation("validated")
        return CandidateDecision(
            "accept", updated, candidate.candidate_artifact_ref,
            candidate.candidate_artifact_digest, None,
            ["quality gate passed on the eval split against pre-registered thresholds"])
    updated = candidate.with_validation("rejected")
    if last_validated_candidate is not None:
        selected_ref = last_validated_candidate.candidate_artifact_ref
        selected_digest = last_validated_candidate.candidate_artifact_digest
        rollback_to = last_validated_candidate.candidate_id()
    else:
        selected_ref = candidate.base_artifact_ref
        selected_digest = candidate.base_artifact_digest
        rollback_to = None
    reasons = list(gate_result.failures) or ["quality gate rejected the candidate"]
    reasons.append("rolled back to last validated candidate" if rollback_to
                   else "no last validated candidate; rolled back to the base artifact")
    return CandidateDecision("reject-rollback", updated, selected_ref,
                             selected_digest, rollback_to, reasons)


def evaluate_and_decide(candidate, task, baseline_outputs, candidate_outputs, *,
                        calibration_ids, eval_ids, thresholds,
                        calibration_split_id=None, eval_split_id=None,
                        last_validated_candidate=None, reference_transcripts=None):
    """Run the quality gate for ``candidate`` and decide accept/rollback.

    Returns ``(gate_result, decision)``.  This is the one-call API that
    enforces the split, binds the report to the candidate, and applies
    reject-on-failure with rollback.
    """
    gate = evaluate_quality_gate(
        task, baseline_outputs, candidate_outputs,
        calibration_ids=calibration_ids, eval_ids=eval_ids, thresholds=thresholds,
        calibration_split_id=calibration_split_id, eval_split_id=eval_split_id,
        candidate_id=candidate.candidate_id(), reference_transcripts=reference_transcripts)
    return gate, decide_candidate_on_gate(candidate, gate, last_validated_candidate)
