# CoreMLBridge — Shared Interfaces (v0.1, frozen for Phase 1 dispatch)

Hermes-owned. Agents consume these contracts; changes go through Hermes.
Rules: additive/optional evolution only within a major version; bump the
schema version for breaking changes; existing schema-1 and schema-2
`bridge.json` library records MUST remain readable (see
`Sources/BridgeKit/Model.swift`); conversion, validation, and execution
outcomes are independent fields and are never merged into one boolean.

## Contract registry

| Contract | Owner | Existing seed (reuse first) | v0.1 shape |
|---|---|---|---|
| ModelManifest | 01 | `bridge.json` schema 1/2 + Swift `ModelDetails` (`Model.swift`); Python `source.inspect()` metadata dict | JSON object in model folder; fields: schema, repository, pinned revision (Hub sha or `sha256-` digest for local), family/model_type, task, length, vocabSize, padID, format, weightBytes, files[], tools{versions}, components[], status, diagnostic, validated, hasSource. Status enum: full/legacy/hybrid/alternative/blocked. |
| ComputationalGraph | 02 | none (new) | Versioned JSON: schemaVersion, nodes[{id, op, inputs[], attrs, dtype, shape spec}], edges, state[], component boundaries, capture method, unsupportedOps[]. Shape dim = {fixed:int} \| {dynamic:name} \| {unknown:true} — distinct states. |
| WorkloadFingerprint | 02+08 | Swift `WorkloadFingerprint` (`wf1:` key, bucketed normalized features, content-free) | Keep `wf1` format; graph-derived features are additive `wf2` proposal by 02/08, reviewed by Hermes before replacing. |
| ConversionPlan | 03 | Python `pipeline.convert()` ad-hoc branching | {manifest ref, strategy id, capture method, precision, shape specialization, component targets, retry budget}. |
| ConversionResult | 03 | pipeline return `{path}` + manifest status | {strategy, outcome: full\|partial\|failed, mlpackage refs, failure class?, report ref}. Partial != full. |
| OptimizationCandidate | 04+07 | `scripts/quantization-probe.py`, Python `bridge/optimization.py` | {base artifact digest, transform/precision id, candidate artifact, validation verdict, benchmark ref}. Original artifact immutable. |
| ExecutionPlan | 05 | Swift `ComputePolicy` enum + `EngineChoice{engine,policy}` (`BenchmarkProfile.swift`) | Engine + policy + manual-lock flag. Manual lock is authoritative and survives failures. |
| RuntimeCapabilities | 05 | ad-hoc checks in Swift/Python | {engine id, available, version, devices, persistent session?, crash-isolated?}. Unavailable engine must never crash the app. |
| ModelState | 06 | none formal (Whisper/CLIP ad-hoc) | {kvCache?, recurrentState?, shape/dtype, reset semantics, owner component}. Reset correctness is testable. |
| PrecisionProfile | 07 | format strings (`mlprogram`, `*-direct`), `precision` field | {weights, activations, state precisions separately; sensitive-layer overrides}. |
| PerformancePrediction | 08 | `AdaptivePredictor.estimate()` → (ms, confidence 0..1, samples) | Confidence is NOT a probability. Predictions never promote a config that failed validation. |
| BenchmarkResult | 09 | Swift `BenchmarkResult`/`BenchmarkReport` (Codable): coldMs, warmMs[], medianMs, plan, quality, qualified, firstReadyMs | Additive evolution only. Cold/warm independent; validation overhead excluded from inference-only numbers; order controlled. |
| HardwareEvidence | 09 | `scripts/ane-probe.py` JSON records; ANE-VERIFICATION.md outcome taxonomy | {level: available\|compatible\|requested\|planned\|verified\|beneficial\|unverified\|blocked, component, policy, trace ref, digests, reason}. A compute plan is at most `planned`. |
| ValidationResult | 10 | Python `validate_text()` + VALIDATION.md checks | {source revision, inputs incl. shapes, tolerance (pre-registered), max error, task metric, verdict, evidence refs}. |
| CompatibilityReport | 10 | VALIDATION.md tables (manual) | Auto-generated from corpus runs; outcome enum: full-coreml \| partial-coreml \| hybrid-validated \| alternative-only \| converted-validation-failed \| unsupported-arch \| missing-dependency \| insufficient-resources \| execution-failure \| untested-blocked. Failed/blocked stay in denominators. |
| ModelLibraryRecord | 11 | Swift `LocalModel` (folder, details, labels, eosIDs, status, validated, hasSource, components) | Unsupported/blocked models remain listed with diagnostics. Full/hybrid/fallback visually distinct. |
| ReleaseManifest | 12 | none | {version (semver), commit, build type: unsigned\|adhoc\|notarized, checksums, provenance, min macOS}. |

## Non-negotiable semantics

1. `trust_remote_code=False` everywhere; `auto_map` configs are rejected
   by ingestion, proven by existing tests. No implicit execution of
   downloaded repository code, ever.
2. Downloads beyond an explicitly approved revision+file list are
   forbidden (existing `pipeline.convert` approval check is the model).
3. Original checkpoints are immutable; candidates are separate artifacts.
4. Fallback success is reported as alternative execution, never as
   conversion coverage.
5. Hardware levels (Available→Beneficial) are reported per component and
   configuration, never extrapolated from a sibling component.

## Hermes rulings R-01 (2026-12-28, after Agents 01/02/10 slices + Agent 10 review)

- **R1 — status (P1 approved narrowly).** Agent 01's inspection dict may use
  `status=None` + `ingestionStatus="ready"` ONLY as a pre-conversion,
  in-memory inspection result. It must never be persisted as `bridge.json`:
  Swift `LocalModel` defaults a missing status to `"legacy"` (schema 1) or
  `"full"` (schema 2), and the ingest dict also lacks Swift-required
  `labels`/`eosIDs`. A publisher must always write an explicit `status`.
  Agent 10 conditional-accept guardrails adopted. See defect X1 below.
- **R2 — format split (P2).** Published `bridge.json` `format` keeps its
  existing exporter-mode meaning (§ registry / `pipeline.py`:
  `mlprogram`, `*-direct`, `needs-tools`, `source-only`). Recognized weight
  format (`safetensors`, `gguf`, `mlx`, `pytorch`, …) belongs in a distinct
  `weightFormat` field. Agent 01's inspection dict currently uses `format`
  for weight format; rename/alias to `weightFormat` before any pipeline
  wiring. Do not reinterpret the published field.
- **R3 — revision digests (P3).** Agent 01's name+size metadata digest is an
  inspection-time fingerprint only and must never be presented as equivalent
  to `pipeline.register()`'s content SHA-256, nor substituted for pinned
  revision identity in a persisted manifest. Hub-cache 40-hex pinning mirrors
  `source.Source` and is fine.
- **R4 — blocked visibility (P4).** Blocked/unsupported records with null or
  missing metadata must remain visible with diagnostics in the library.
  Swift `LocalModel.library()` currently `compactMap`-drops undecodable
  records, so this needs an additive Agent 11 decode change + test; Python
  diagnostics alone do not satisfy the criterion.
- **R5 — graph namespaces.** Agent 02's ComputationalGraph schema 0.1 and
  `cgf1:` fingerprint are accepted as the Phase 1 consumer interface for
  Agents 03/04/07/08. `wf2` remains a proposal only; Swift `wf1:` is
  untouched pending Agent 08 audit. Neither namespace may be silently renamed.
- **X1 (Major, confirmed by Hermes in code).** Unvalidated text packages
  publish with no `status` (`pipeline.py:132-135`), so Swift defaults them
  to legacy-runnable. Any publisher/conversion work (Agent 03 patch spec)
  must fix this with an explicit status + regression test. Logged in
  KNOWN-LIMITATIONS.md.

## Hermes rulings R-02 (2026-12-28, after Agent 03/05 Wave 3 slices)

- **R2.1 — Conversion contract locked for Phase 1.** Agent 03's
  `ConversionPlan`/`ConversionResult`, closed failure taxonomy, publisher
  guards, and `cps1:` plan signature (which excludes retry budget) are the
  consumer interface for later agents. Coverage, validation, and fallback
  outcomes remain independent; a generated package or fallback success
  never promotes a result. The registry is merged but not yet bound into
  `pipeline.py`.
- **R2.2 — Runtime contract locked for Phase 1.** Agent 05's
  `RuntimeCapabilities`, `ExecutionPlan`, persistent-session semantics,
  manual-lock precedence, and classified/redacted results are the consumer
  interface for later agents. Fallback results must keep
  `claimsCoreMLConversion=false`. `handoffOverheadMs=null` with status
  `blocked` remains the honest value until a serialized Hermes benchmark
  window measures it. Fake-engine tests do not demonstrate real runtimes.
- **R2.3 — P-03a approved as a paired publisher fix, not yet landed.**
  Publishing explicit `status="blocked"` with `components=[]` for an
  unvalidated schema-1 text package is compatible with current Swift
  decoding when the surrounding `bridge.json` details decode: `LocalModel`
  returns at `Model.swift:100` for `blocked`, before the tokenizer check at
  `:108` and components check at `:113`. Landing still requires the Python
  publish regression test and a Swift decode/visibility regression test in
  the serialized baseline; X1 remains open in shipped `pipeline.py` until
  Hermes lands it. This does not solve R4 for Agent 01 inspection records
  with null/invalid `family`/`task`, which can still be dropped by
  `library()` before status handling.
- **R2.4 — Isolated subprocess crash simulation.** Agent 05's subprocess
  use is limited to a fixed list-form `[sys.executable, "-I", "-c",
  _CHILD_CODE, _python_dir()]` invocation with JSON stdin, captured output,
  and timeout handling. No shell interpolation or caller-controlled code is
  approved. Real worker integration remains a lead-owned patch spec.
- **R2.5 — OptimizationCandidate ownership split.** Agent 07 owns the
  canonical candidate and `PrecisionProfile` schemas; Agent 04 consumes
  them and adds only additive ANE-transform metadata. Schema conflicts go
  to Hermes before implementation.
- **D-NR1 (non-retry defect).** For BERT/RoBERTa, the existing FP32
  validation retry can repeat the already-resolved FP32 precision. Agent
  03's signature guard is the intended prevention when P-03b is wired;
  shipped `pipeline.py` remains unfixed until then.

## Hermes rulings R-03 (2026-12-28, after Wave 4 merge — integration 00b887d)

- **R3.1 — Agent 11 accepted as a slice; domain remains IN PROGRESS.**
  Blocked-record visibility landed (`2b7e88f`): strict decode unchanged,
  `scanLibrary` surfaces undecodable records as named diagnostics (R4
  visibility closed for library listing), blocked records are refused at
  Workspace predict/benchmark/export/convert-measure/schedule, and routing
  basis is typed (measured/predicted/manualLock/unavailable). BridgeKit-
  internal guards (`TextPipeline`/`BenchmarkRunner`, R-11-D) remain open.
- **R3.2 — X1 closed on `integration` for the text publish path.** P-03a
  landed (`35cf2e4`): schema-1 text packages always publish explicit
  `status` (`full`/`blocked`) and explicit `components`. Paired regressions:
  Python `test_pipeline.py` (unvalidated→blocked, validated→full) and Swift
  `ModelLibraryTests.testExplicitBlockedSchema1DecodesListsAndIsNonRunnable`.
  Older bundles with missing status still hit the Swift default hazard.
  X2/X3 (validation strength) and D-NR1 remain open; P-03b/P-03c/P-05 pending.
- **R3.3 — Agent 12 accepted as definitions only; domain IN PROGRESS.**
  CI workflows/templates/license inventory/ReleaseManifest merged
  (`00b887d`, hardening `d14683d`: workflow inputs via `env:`, no shell
  interpolation). Workflows have **never run on GitHub** — CI is
  UNVERIFIED until a real push/PR run; branch protection, clean-machine
  install, signing/notarization, and license-metadata verification remain
  owner/Hermes windows. Action refs are mutable major tags (`@v4`/`@v5`);
  pin to SHAs before relying on CI as a release gate.
- **R3.4 — Baseline at `00b887d`:** serialized `./scripts/test.sh` exit 0 —
  Python 177 OK; Swift 45 executed, 0 failures, 2 environment-gated skips.
- **R3.5 — Wave 5 ownership (restated).** Agent 07 owns canonical
  `PrecisionProfile`/`OptimizationCandidate` schemas. Agent 04 consumes
  them and adds only additive ANE-transform metadata; Agent 04 must not
  define a competing candidate schema. Schema conflicts escalate to Hermes.

## Hermes rulings R-04 (2026-12-28, after Wave 5/6 merge — integration 477ff36)

- **R4.1 — Agent 07 schemas ratified canonical.** `PrecisionProfile`
  (`weightsPrecision`/`activationsPrecision`/`statePrecision` separately,
  `sensitiveLayerOverrides`, quantization mode/granularity, `qp1:` id) and
  `OptimizationCandidate` (`baseArtifactDigest`, `transformId`, embedded
  profile+id, separate candidate artifact, validation verdict,
  benchmark ref, `originalImmutable=true`, reserved additive `metadata`)
  are the Phase-1 contract (`oc1:` candidates). Pre-registered task gates
  (classification/embedding/generation/ASR/vision), calibration/eval split
  enforcement, and reject+rollback are accepted as a slice. Legacy
  `optimize()` is additive-bridged only and does not yet emit candidates.
- **R4.2 — Agent 04 transforms accepted as slice; two gaps recorded.**
  Three pure, repo-name-free graph transforms (transpose-pair elimination,
  linear→channels-first conv1x1, reshape-chain simplification) with
  positive+negative tests are accepted. `ane-transform-metadata-proposal/0.1`
  must land under Agent 07's reserved `metadata` key (`aneTransformMetadata`);
  no competing candidate schema is permitted (reconciliation is follow-up
  work, not automatic). GAPS: (a) FX/export capture (Agent 02) lacks
  `perm`/shape attrs, so transforms demonstrably cannot yet fire on most
  real captured graphs — applicability on a real ViT is OPEN; (b) numeric
  proofs are exact-integer only — FP32/FP16 tolerance equivalence remains
  OPEN (D-FP16). Hardware criteria (matched benchmarks, Verified ANE,
  pretrained benefit) remain BLOCKED pending serialized windows.
- **R4.3 — Agent 06 `ModelState` ratified as synthetic slice.** Session/
  fence-bound KV+recurrent `ModelState` v0.1 with reset-correctness tests
  accepted; wiring into decoders/Whisper/publisher is patch-spec-only
  (P-06-B…D). Loader gaps stand: installed transformers 4.57.3 has no
  `qwen3_5`/`granite_hybrid` loader (`missing-dependency`, nothing invented;
  upgrade is an owner decision). Both Core ML decoder paths still use
  `use_cache=False` (full recompute). Fallback never counts as conversion.
- **R4.4 — Agent 08 audit defects Hermes-confirmed in Swift source.**
  (a) `RoutingMemory.learn()` records only `qualified` rows
  (`RoutingMemory.swift:35`) — unqualified failures never enter history;
  (b) `Exploration.score` returns `-inf` for invalid estimates
  (`Exploration.swift:28`) and min-score selection prefers it — invalid
  estimates are favored, not excluded; (c) `wf1:` batch is blind
  (`WorkloadFingerprint.swift:58`, `0, 0` always). Synthetic held-out
  actuals (labeled synthetic): ungated predictor −60% workload, median
  regret 0.0%, p95 42.7% (**misses** the 25% TARGET), 0 promotions of
  failed configs; as-shipped 0.65-gated arm coverage 0/60 → 0% reduction
  (no challenger selected in this synthetic set). `wf2` proposal only.
  Fixes are a future Agent 08 Swift slice; side effects of the `-inf`
  preference on manual locks / interactive priority must be re-audited.
- **R4.5 — Agent 09 schemas ratified; M1 ViT verdict stands.**
  `BenchmarkResult`/`HardwareEvidence` v0.1 (cold/warm independent,
  validation-excluded, median/p95/p99 recomputed, unavailable≠invented;
  `verified` requires traceRef+CPU-control+interval/PID) accepted.
  Read-only trace result: `ane-hw-intervals` cpu 1 row / cpu-ane 2 rows,
  all compile/load ending 3.0–4.6s **before** prediction intervals (0
  overlap), device-wide (no PID), `CoreAIProfile` 0 rows both traces.
  Verdicts: cpu policy **Unverified**, cpu-ane **Planned-unverified** —
  no Verified/Beneficial claim. The cpu control trace itself carries an
  unrelated-model ANE row, so the documented ~12.7% b16 figure is
  unreliable as an ANE attribution. Scratch XML stays outside git.
- **R4.6 — Baseline at `477ff36`:** serialized `./scripts/test.sh` exit 0 —
  Python 307 OK; Swift 45 executed, 0 failures, 2 environment-gated skips.
  All 12 domains now have reviewed slices merged; **none is ACCEPTED**.
  Every domain remains IN PROGRESS until wired, real-checkpoint, and
  hardware-gate evidence exists.


## Post-R-04 adaptive routing follow-up

The R4.4 findings describe the baseline. Explicit output mismatch and
repeatability failures now reduce confidence without contributing latency.
Missing or unvalidated references stay provisional. Score-based exploration
ranks malformed estimates last and prioritizes genuinely unmeasured choices.
Rotation remains independent. Manual locks and scheduling rules are unchanged.

The existing wf1 batch fields now encode known batch one for text calls
and unknown for media. Paired embeddings are two calls. Old unknown-batch
keys remain distinct. The wf2 graph proposal and dynamic batching remain open.
