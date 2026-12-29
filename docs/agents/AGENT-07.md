# Agent 07 — Quantization and Numerical Optimization
## Status
READY FOR REVIEW
## Assigned objective
Quantization and Numerical Optimization (P1). Primary contract(s): OptimizationCandidate, PrecisionProfile. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1.

Agent 07 owns the canonical `PrecisionProfile` and `OptimizationCandidate` schemas under Hermes rulings R2.5/R3.5 (`docs/INTERFACES.md`): Agent 04 consumes them and adds only additive ANE metadata; Agent 04 must not define a competing candidate schema. Worked only in `${COREML_WORKSPACE}/worktrees/agent-07-quant` on `feature/07-quantization`; verified HEAD `26497334bd19342067f2e3b9ddbf91a05822fc82` and clean status before starting.

Prior probe evidence (documented in `VALIDATION.md`/`docs/PERFORMANCE.md` from a prior session, **NOT re-verified this session** — cited as such, never as a result of this slice): small BERT int8 + mixed passed 8 synthetic + 8 fixed-text checks; int4 was rejected after a held-out label flip; accepted copies were NOT shown faster. Correctness precedes optimization; smaller is never assumed faster.
## Architecture decisions
- Hermes-owned shared contracts in `docs/INTERFACES.md`; Agent 07 owns the two schemas below and publishes their exact field names here for Hermes ratification. Schemas are versioned (`schemaVersion: "0.1"`) and additive-only within a major: unknown top-level fields are rejected on read; extension happens through the candidate `metadata` bag (Agent 04) or a Hermes schema decision.
- Work only in assigned worktree/branch from integration tip. Reuse existing code before inventing abstractions.
- New stdlib-only module `Python/bridge/quantization.py` (mirroring `bridge/convert.py`): schemas, split/threshold validation, quality-gate metrics, and accept/reject-rollback decisions. It binds no coremltools/torch, runs no quantization, and touches no artifact. The legacy executor `bridge.optimization.optimize` is unchanged except one additive schema bridge (`precision_profile_for`); wiring a real run is a serialized Hermes window.
- **Originals immutable, enforced in the API:** a candidate must be a separate artifact from its base (different `candidateArtifactRef`, and different digest when both digests are present — compared on the digest body, prefix-insensitively); `originalImmutable` is always `true` and a payload carrying `false` is rejected.
- **Calibration/eval split enforced in the API:** `validate_splits` requires both id lists non-empty, duplicate-free, and disjoint (`SplitOverlapError`); baseline/candidate outputs must align with `evalIds` only. Calibration examples can never double as held-out eval examples — the probe's int4 lesson.
- **Pre-registered thresholds, fail closed:** `QualityThresholds` must be constructed before evaluation (at least one threshold, all finite/in-range) and is frozen verbatim into the gate report. A task with no applicable threshold is `rejected` with the reason recorded, never silently passed.
- **Reject-on-failure + rollback:** `decide_candidate_on_gate` marks a failed candidate `rejected` and selects the last validated candidate's artifact (or the base artifact when there is none). A gate report naming a different candidate cannot decide this one. Rollback targets must themselves be `validated`.
- **`benchmarkRef` is never evidence:** decision logic never reads `benchmarkRef` or artifact size; every `CandidateDecision` carries `benchmarkConsidered: false`. A passing gate with no benchmark ref is accepted (with no speed claim); a failing gate with a benchmark ref is still rejected.
- Identity: `PrecisionProfile` derives `qp1:<sha256>` over its canonical payload; `OptimizationCandidate` derives `oc1:<sha256>` over only its immutable derivation (base digest/ref, transform id, profile id, candidate ref/digest), so re-verdicting a candidate (`with_validation`) keeps its id. Digest fields accept `sha256-<64hex>`, `sha256:<64hex>`, or bare 64-hex.
## Implemented functionality
- **Audit** of `optimization.py`, `quantization-probe.py`, and encoder precision handling against the contracts (table under Public interfaces): the legacy path conflates weights/activations/state into one string, hard-codes tolerances and checks inline, records no base-digest/candidate provenance, has no calibration/eval split or rollback, and its `mixed` exclusions are positional (first/last eligible constants), not named sensitive-layer overrides.
- **Canonical `PrecisionProfile`** (exact fields below): `weightsPrecision`, `activationsPrecision`, `statePrecision` separately, plus named `sensitiveLayerOverrides` (layer/op name → weights precision, overriding `weightsPrecision` for that layer) and `weightQuantizationMode`/`weightQuantizationGranularity` (default `linear_symmetric`/`per_channel` for quantized weights, mirroring the legacy probe config; forbidden for float weights). Helpers `encoder_precision_profile` (mirrors the legacy `auto` → float32-for-BERT/RoBERTa rule) and `legacy_optimization_profile` map existing labels onto the schema.
- **Canonical `OptimizationCandidate`** (exact fields below): base artifact digest (+ optional ref), transform id, embedded precision profile + its id, separate candidate artifact (+ optional digest), validation verdict, quality-report and benchmark refs, `originalImmutable`, and an additive `metadata` bag. `with_validation`/`with_metadata` return new candidates; the receiver is unchanged.
- **Task quality-gate evaluator** with pre-registered thresholds and the split enforced above: classification (label agreement + probability divergence), embedding (mean/min cosine similarity), generation (logit divergence + perplexity interface from `tokenIds`), ASR (WER vs baseline-as-proxy-reference or true `reference_transcripts`), vision (label agreement). Failures are recorded per check in the report, never merged into an unexplained boolean.
- **Reject-on-failure + rollback-to-last-validated decision logic** (`decide_candidate_on_gate`, `evaluate_and_decide`), including rollback to the base artifact when no validated candidate exists.
- Demonstrated with synthetic rows only (28 tests, below). No quantization was run, no benchmark was run, no checkpoint was converted, no `.mlpackage` was produced by this slice.
## Files modified
- `Python/bridge/quantization.py` (new) — canonical `PrecisionProfile`/`OptimizationCandidate`, `QualityThresholds`, split validation, five task gates, reject/rollback decisions, legacy/encoder profile mapping.
- `Python/bridge/optimization.py` (additive only) — imports `legacy_optimization_profile` and adds `precision_profile_for()`; `optimize()` execution is untouched (existing `test_optimization` still passes).
- `Python/tests/test_quantization.py` (new) — 28 synthetic positive/negative tests, including the int4-style held-out label-flip rejection with rollback.
- `docs/agents/AGENT-07.md` (this file).
- No edits to shared docs, Swift sources, `pipeline.py`, `scripts/quantization-probe.py`, or any other agent's files.
## Public interfaces
Per `docs/INTERFACES.md` v0.1 + R2.5/R3.5, implemented in `bridge.quantization` as:

### `PrecisionProfile` — exact fields (`to_dict()`)

| Field | Type | Meaning |
|---|---|---|
| `schemaVersion` | `"0.1"` | Schema version (additive evolution only within it) |
| `profileId` | `qp1:<sha256>` | Derived from all fields below; verified on read |
| `weightsPrecision` | `float32\|float16\|bfloat16\|int8\|int4\|mixed` | Weight storage/compute precision |
| `activationsPrecision` | same enum | Activation precision, independent of weights |
| `statePrecision` | same enum | KV-cache / recurrent state precision, independent |
| `sensitiveLayerOverrides` | `{layerName: precision}` | Named sensitive layers keep this *weights* precision, overriding `weightsPrecision`; names stored verbatim |
| `weightQuantizationMode` | `linear_symmetric\|linear_asymmetric\|null` | Quantizer mode; defaults for quantized weights, `null` for float weights |
| `weightQuantizationGranularity` | `per_channel\|per_tensor\|null` | Quantizer granularity; same rule |

`PrecisionProfile(weights_precision, activations_precision, state_precision, sensitive_layer_overrides, weight_quantization_mode, weight_quantization_granularity)`, `.to_dict()/.from_dict()/.signature()`. Helpers: `encoder_precision_profile(precision="auto", model_type=None)`, `legacy_optimization_profile(precision, base_compute_precision="float16")` (also re-exported as `bridge.optimization.precision_profile_for`).

### `OptimizationCandidate` — exact fields (`to_dict()`)

| Field | Type | Meaning |
|---|---|---|
| `schemaVersion` | `"0.1"` | Schema version |
| `candidateId` | `oc1:<sha256>` | Derived from base+transform+profile+candidate artifact only; verified on read |
| `baseArtifactDigest` | sha256 digest | Immutable base artifact identity (required) |
| `baseArtifactRef` | string \| null | Ref/path of the base artifact (read-only) |
| `transformId` | string | Transform/precision identity, e.g. `linear-quantize:int8:per_channel` |
| `precisionProfile` | `PrecisionProfile` object | Embedded canonical profile |
| `precisionProfileId` | `qp1:...` | Convenience copy of the profile's `profileId`; verified on read |
| `candidateArtifactRef` | string | Separate candidate artifact; must differ from `baseArtifactRef` |
| `candidateArtifactDigest` | sha256 \| null | Must differ from base digest when present |
| `validationVerdict` | `validated\|rejected\|not-validated` | Gate verdict only; never inferred from size/benchmark |
| `qualityReportRef` | string \| null | Ref to the `QualityGateResult` evidence |
| `benchmarkRef` | string \| null | Opaque provenance ref; **never consulted by decisions** |
| `originalImmutable` | `true` (always) | A payload with `false` is rejected |
| `metadata` | object | **Agent 04's sole extension point** (additive ANE metadata, namespaced keys such as `ane.*`); keys colliding with any canonical field above are rejected |

`OptimizationCandidate(base_artifact_digest, transform_id, candidate_artifact_ref, *, precision_profile, base_artifact_ref, candidate_artifact_digest, validation_verdict="not-validated", quality_report_ref, benchmark_ref, metadata)`, `.to_dict()/.from_dict()/.candidate_id()`, `.with_validation(verdict, *, quality_report_ref, benchmark_ref)`, `.with_metadata(additive)`, `validate_candidate_dict(data)`.

### Quality gate — exact fields and signatures

- `QualityThresholds` fields (`to_dict()`): `schemaVersion`, `minLabelAgreement` (0..1), `maxMeanProbabilityDivergence` (≥0), `minMeanEmbeddingCosineSimilarity` (−1..1), `minEmbeddingCosineSimilarity` (−1..1, per-example floor), `maxMeanLogitDivergence` (≥0), `maxPerplexityIncreaseRatio` (≥0), `maxWer` (≥0). Unset thresholds are `null`; at least one must be set.
- `validate_splits(calibration_ids, eval_ids)` → `{calibrationExampleCount, evalExampleCount}`; raises `SplitOverlapError` on overlap/duplicates/empty.
- `evaluate_quality_gate(task, baseline_outputs, candidate_outputs, *, calibration_ids, eval_ids, thresholds, calibration_split_id=None, eval_split_id=None, candidate_id=None, reference_transcripts=None)` → `QualityGateResult`. Tasks: `classification` (metrics `labelAgreement`, `meanAbsoluteProbabilityDivergence`, `maxAbsoluteProbabilityDivergence`; inputs probability rows or `{"probabilities"\|"logits", "label"?}`), `embedding` (`meanCosineSimilarity`, `minCosineSimilarity`; vector rows or `{"embedding"}`), `generation` (`meanAbsoluteLogitDivergence`, `maxAbsoluteLogitDivergence`, and with `tokenIds`: `baselinePerplexity`, `candidatePerplexity`, `perplexityIncreaseRatio`; inputs logit rows or `{"logits", "tokenIds"?}`), `asr` (`wer`, `wordErrorRate`; transcript strings, micro-averaged over the split), `vision` (`labelAgreement`; label strings/ints or `{"label"\|"probabilities"}`).
- `QualityGateResult.to_dict()` exact fields: `schemaVersion`, `task`, `verdict` (`validated\|rejected`), `passed`, `metrics`, `thresholds` (verbatim pre-registered values), `failures[]`, `calibrationSplitId`, `evalSplitId`, `calibrationExampleCount`, `evalExampleCount`, `candidateId`.
- `decide_candidate_on_gate(candidate, gate_result, last_validated_candidate=None)` → `CandidateDecision`; `evaluate_and_decide(candidate, task, baseline, candidate_outputs, *, calibration_ids, eval_ids, thresholds, ..., last_validated_candidate=None)` → `(gate_result, decision)`. `CandidateDecision.to_dict()` exact fields: `schemaVersion`, `decision` (`accept\|reject-rollback`), `candidate`, `selectedArtifactRef`, `selectedArtifactDigest`, `rollbackToCandidateId`, `reasons[]`, `benchmarkConsidered` (always `false`).

Consumers: Hermes (ratifies/versions these schemas); Agent 04 (consumes `OptimizationCandidate`, adds ANE metadata only under `metadata` via `with_metadata`, never a competing schema — conflicts escalate to Hermes per R3.5); Agent 03's planner (a candidate's `precisionProfileId` can be referenced by a conversion plan; verdict/outcome stay independent); Agent 10 (gate reports as compatibility evidence; rejected candidates stay in denominators); Agent 08 (a `rejected` verdict can never be promoted by prediction).

### Audit: legacy precision/quantization handling (at base `2649733`, line refs to that tree)

| Location | Behaviour | Gap vs the contracts above |
|---|---|---|
| `Python/bridge/optimization.py:14-16` | One `precision` string: `int8\|int4\|mixed` | No separate weights/activations/state; `mixed` cannot name which layers keep higher precision |
| `optimization.py:50,56-58` | Global `OpLinearQuantizerConfig(linear_symmetric, per_channel)`; int4 base rebuilt at float32/float16 by manifest flag | Quantizer config is code, not a versioned profile record; no `PrecisionProfile` to reference |
| `optimization.py:60-74` | `mixed` excludes first + last eligible `const` ops (>=2048 elems) positionally | Sensitive-layer handling exists but is unnamed/positional — not expressible as `sensitiveLayerOverrides`, and silently shape-dependent |
| `optimization.py:96-133` | Inline checks: 8 synthetic arrays, then 8 hard-coded fixed texts; `atol=rtol=0.05` hard-coded; classification label match / embedding top-retrieval match inline | No pre-registered thresholds, no calibration/eval split (the same fixed texts are both "held-out" and the only gate), no generation/ASR/vision gates, no probability/cosine/logit metrics |
| `optimization.py:84-151` | Writes `experiment-{precision}-{uuid}` copy; on failure raises `ValueError` (no record kept); on success returns `{path, quality}` prose and publishes `format=precision, validated=True` | No base/candidate digest linkage, no structured candidate/verdict/benchmark refs, no rollback-to-last-validated record — a rejection leaves no evidence, an acceptance leaves no provenance |
| `scripts/quantization-probe.py:33-40` | Prints `ACCEPTED`/`REJECTED` per precision on a synthetic small BERT | Probe-only; no schema, thresholds, or split API to reuse (now superseded as a *contract*, still the documented prior evidence) |
| `Python/bridge/encoders.py:142-156,167` | `auto` → float32 (BERT/RoBERTa) else float16; single `compute_precision` for the whole graph; outputs float32; returns `{"labels", "precision"}` | One knob for weights+activations+state; `encoder_precision_profile` now mirrors the resolved value field-by-field so the conflation is at least explicit |
| `Python/bridge/convert.py:66` (`PRECISIONS`) | Plan-level `auto\|float16\|float32\|null` | Conversion compute precision only — correctly separate from this profile; no conflict, and `cps1:` signatures remain Agent 03's |

## Dependencies on other agents
- 04 (ANE): consumes this contract per R2.5/R3.5 and adds only `metadata["ane.*"]`-style additive entries via `with_metadata`; this slice reserves canonical names against collision so a competing schema cannot be smuggled into the bag. Any field-level conflict goes to Hermes before implementation.
- 03 (compiler): `PrecisionProfile`/`OptimizationCandidate` do not alter `ConversionPlan`/`ConversionResult` semantics; a candidate verdict is independent of conversion outcome, exactly as coverage/validation/fallback are independent there.
- 10 (validation): `QualityGateResult` is evidence input only — Agent 10's harness/verdicts remain authoritative for compatibility reporting; this gate does not mark anything validated in the library sense beyond its own report.
- 08 (adaptive): predictions must never promote a `rejected` candidate (INTERFACES.md PerformancePrediction rule); the decision API makes rejection explicit and rollback-selected.
- Hermes/lead: ratifies the schema versions/ids (`qp1:`/`oc1:`), decides any future additive canonical fields, and owns serialized quantization/benchmark windows.
## Tests executed
- `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-07-quant/Python:${COREML_WORKSPACE}/worktrees/agent-07-quant/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_quantization` — **28 tests, OK, exit 0** (0.003s). First run: 26 OK + 2 failures (exact-equality float assertions on cosine/WER) — fixed to approximate comparisons in-slice and re-run clean.
- `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-07-quant/Python:${COREML_WORKSPACE}/worktrees/agent-07-quant/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_optimization` — **2 tests, OK, exit 0** (legacy path regression after the additive bridge).
- No swift build, no `scripts/test.sh`, no benchmarks, no downloads, no quantization runs, no real checkpoints (per brief resource locks and slice BLOCKED list).
## Measured results
- Separate observed / predicted / target. Hardware: Available<Compatible<Requested<Planned<Verified<Beneficial. Fallback != Core ML conversion.

Observed (this slice, synthetic rows only — no real model, converter, or benchmark executed):

| Scenario (synthetic) | Gate verdict | Decision |
|---|---|---|
| classification, candidate = baseline rows | validated (`labelAgreement` 1.0) | accept |
| classification, int4-style: 1 of 4 held-out eval labels flipped | rejected (`labelAgreement` 0.75) | reject-rollback to last validated int8 candidate |
| classification, labels match but probabilities shifted | rejected (mean divergence > threshold) | reject-rollback |
| classification, gate fails with `benchmarkRef` set | rejected | reject-rollback; `benchmarkConsidered: false` |
| embedding identical / flipped rows | validated / rejected (mean cosine) | — |
| generation identical / swapped-logit rows | validated (`perplexityIncreaseRatio` 1.0) / rejected (> threshold) | — |
| ASR identical / unrelated transcripts | validated (`wer` 0.0) / rejected (`wer` 4/3) | — |
| vision identical / half labels changed | validated / rejected (`labelAgreement` 0.5) | — |
| calibration/eval overlap, duplicate ids, empty split | `SplitOverlapError` (no verdict issued) | — |

Prior probe (documented prior session, **NOT re-verified this session**): small BERT int8 + mixed passed 8 synthetic + 8 fixed-text checks; int4 rejected on a held-out label flip; accepted copies NOT shown faster. The synthetic label-flip test above reproduces that *lesson* in the new API; it is not new evidence about any real checkpoint.

Predicted: none. Target: none in this slice (benchmark targets belong to Agents 08/09 under Hermes windows). No hardware Available/Compatible/Requested/Planned/Verified/Beneficial claim is made; no size reduction is claimed as a speed benefit anywhere.
## Acceptance criteria
1. [x] Audit `optimization.py` + `quantization-probe.py` + encoder precision handling; gaps recorded above with line refs.
2. [x] Canonical `PrecisionProfile` implemented: weights/activations/state separately + named sensitive-layer overrides (+ quantizer mode/granularity), round-trippable and validated.
3. [x] Canonical `OptimizationCandidate` implemented: base artifact digest, transform/precision id (+ embedded profile), separate candidate artifact, validation verdict, benchmark ref; original immutable enforced in the API.
4. [x] Exact field names for both schemas published in this file (tables above) for Hermes ratification and Agent 04 consumption.
5. [x] Quality-gate evaluator with pre-registered thresholds: classification label + probability divergence, embedding cosine, generation logit divergence/perplexity interface, ASR WER, vision label agreement.
6. [x] Calibration/eval split enforced in the API (disjoint, non-empty, duplicate-free; outputs aligned to eval only); no applicable threshold fails closed.
7. [x] Reject-on-failure + rollback-to-last-validated decision logic (base artifact when none exists); foreign-candidate gate reports cannot decide.
8. [x] Synthetic positive + negative tests, including an int4-style held-out label-flip rejection reproduced in the new API.
9. [x] Correctness before optimization demonstrated: `benchmarkRef`/size never consulted (`benchmarkConsidered: false`); acceptance requires no benchmark ref and makes no speed claim.
10. [x] Narrow tests only with the exact shared-venv command, counts and exit codes recorded; no downloads, swift, `scripts/test.sh`, benchmarks, or quantization runs.
11. [x] Owned paths only (`quantization.py`, additive `optimization.py` bridge, `test_quantization.py`, this doc); mandated format; READY FOR REVIEW at most.
- [ ] Real quantization runs (int8/int4/mixed through coremltools) gated by this API — **BLOCKED this slice**: pending a serialized Hermes window; no downloads/conversions were attempted.
- [ ] Cross-modality real-checkpoint quality results (generation/ASR/vision on pretrained checkpoints) — **BLOCKED this slice**: pending owner-approved corpus / Hermes windows; all gate results above are synthetic.
- [ ] Benchmark comparisons (candidate vs base latency/size on hardware) — **BLOCKED this slice**: pending serialized Hermes benchmark window; `benchmarkRef` handling is schema-only here and smaller is never assumed faster.
## Known limitations
- The gate consumes plain-Python baseline/candidate outputs; extracting logits/probabilities/transcripts from real Core ML packages (Agent 10/pipeline wiring) is not in this slice, so the legacy `optimization.optimize` path does not yet emit `OptimizationCandidate` records — `precision_profile_for` is a schema bridge only, and its legacy `mixed` positional exclusions are deliberately *not* represented as named overrides.
- ASR WER against the baseline transcript is a proxy reference, not ground truth; use `reference_transcripts` for a true reference. WER normalization is casefold + whitespace split only (no punctuation/number normalization).
- Generation perplexity requires caller-supplied `tokenIds` aligned to logit rows (target-at-position convention documented in the docstring); without them only logit divergence is scored, and a perplexity threshold then fails closed.
- Classification probabilities are normalized per row; caller-supplied logits must use the `{"logits": ...}` object form to be softmaxed — a bare row is always treated as probabilities.
- `profileId`/`candidateId` formats (`qp1:`/`oc1:`) and the `metadata` extension rule are proposals for Hermes ratification under R2.5/R3.5; a ratified rename would be a breaking schema change requiring a version bump.
## Blockers
- Real quantization runs, cross-modality real-checkpoint quality results, and benchmark comparisons are BLOCKED this slice (pending serialized Hermes windows / owner-approved corpus) — stated explicitly per brief; nothing above fakes them.
- Wiring `optimization.optimize` (or the pipeline) to emit canonical candidates and consume gate verdicts is lead/Hermes-coordinated (`pipeline.py` is not an owned path here); the legacy path remains the only executor until then.
- Schema ratification (`qp1:`/`oc1:` prefixes, digest spellings, reserved-metadata rule) is Hermes' decision; Agent 04 should consume as published here and escalate conflicts rather than fork fields.
## Remaining work
- Hermes: ratify `PrecisionProfile`/`OptimizationCandidate` v0.1 field names and id formats (or rule changes), then confirm Agent 04's additive ANE metadata keys under `metadata`.
- Hermes/lead (serialized window): run real int8/int4/mixed quantization on an owner-approved checkpoint, score candidates through `evaluate_and_decide` with pre-registered thresholds and a disjoint calibration/eval split, and record provenance as `OptimizationCandidate` records.
- Agent 10: bind gate reports into compatibility evidence (rejections stay in denominators) and supply real reference transcripts / generation targets.
- Agent 04: express ANE transforms as candidates referencing this schema + additive `metadata`, with equivalence evidence; no competing candidate type.
- Agents 08/09: only after a *validated* candidate exists, measure whether it is actually faster (observed/predicted/target kept separate); this slice claims no benefit.
## Reproduction instructions
From a clean worktree checkout of `feature/07-quantization` (no installs, no downloads, no swift build, no quantization run):
```
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-07-quant/Python:${COREML_WORKSPACE}/worktrees/agent-07-quant/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_quantization
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-07-quant/Python:${COREML_WORKSPACE}/worktrees/agent-07-quant/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_optimization
```
Expected: `test_quantization` 28 tests OK exit 0; `test_optimization` 2 tests OK exit 0 (stdlib only; no torch/coremltools needed for the new module).
## Commit hashes
- Base: `26497334bd19342067f2e3b9ddbf91a05822fc82` (docs: R-03 rulings and Wave 5 briefs for Agents 04/07; verified HEAD + clean status before starting)
- Tip: this commit on `feature/07-quantization` (see `git log -1 --oneline`; the hash cannot be embedded in itself)
