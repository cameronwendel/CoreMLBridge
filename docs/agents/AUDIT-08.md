# Agent 08 audit — AdaptivePredictor / Exploration / BenchmarkProfile / RoutingMemory / WorkloadFingerprint / ModelPerformance

HEAD verified at start: `07a3bbbb5ce3d7eb5d4d00dfe1362e39cd791011` on
`feature/08-adaptive-engine`, clean tree. No Swift files edited; no Swift
builds, benchmarks, or downloads run (Hermes serializes those; exact
commands are in AGENT-08.md). The Python harness
(`Python/bridge/adaptive_eval.py`) mirrors the Swift semantics below so the
behavior can be re-run offline; mirror divergences, where any, are called
out. Line references are to the files at the verified HEAD.

## 1. AdaptivePredictor (`Sources/BridgeKit/AdaptivePredictor.swift`)

- Features: caller-supplied `[Double]`, each finite and in `0...1`, count
  `1...64` (`valid`, :68-71). Order/normalization consistency across records
  is the caller's responsibility (:3-4); features are anonymous numbers —
  no names, units, or categorical types in the type itself.
- Recording (:22-28): invalid features are silently ignored; a successful
  timing must be finite and `> 0` or it is ignored; failures are stored with
  `milliseconds = 0`, so failure elapsed time never enters a timing estimate
  but failure *weight* depresses confidence. One global FIFO buffer,
  `capacity = 256` shared across **all** choices/features (not per-choice);
  decode keeps the newest 256 and re-filters (:75-81).
- Estimate (:33-66): same `EngineChoice` and same feature dimension only.
  Distance is `mean(squared diffs) + max(squared diffs)` (:41-44), so one
  categorical one-hot change stays significant in high dimensions. Weight is
  `0.98^(global age) * exp(-4 * distance)` (:45-46) — recency is over the
  global sample index, not per-choice age. The estimate is the
  kernel-weighted mean (overflow-scaled, :56-58).
- Confidence (:61-65): `support * reliability / (1 + relativeDeviation)`,
  clamped to `[0,1]`, where support saturates with total kernel weight and
  reliability is `successWeight / (successWeight + failureWeight)`. The
  source states it plainly (:31-32): **confidence is not a probability** —
  it is a heuristic score mixing proximity, recency, support, variability,
  and nearby failures. Consumers must not present it as a probability of
  correctness or of being fastest; `RoutingMemory.route`'s UI string
  ("confidence %.0f%%") is the one place this is easy to misread.
- Gaps: (a) no internal invalidation by model revision, software version,
  or environment — that lives entirely in callers (see §4–6); (b) the shared
  256-cap FIFO plus global recency means a burst of samples for one choice
  can evict/starve another choice's support; (c) dimension mismatch returns
  `nil`, so vectors of different widths (wf1 45 dims vs a future wf1+wf2
  57 dims) can never be mixed in one predictor — by design, but it makes
  feature-set changes a cold start; (d) failures only soften confidence —
  a choice with nearby failures can still produce the winning estimate if
  it clears callers' confidence gates.

## 2. Exploration (`Sources/BridgeKit/Exploration.swift`)

- `shortlist` returns the incumbent plus **exactly one** challenger (:37),
  from the deduplicated eligible list in caller order. Incumbent absent from
  eligible → `[]` (:13); no challengers → `[incumbent]` (:15).
- Every 4th rotation (`rotation % 4 == 0`, :20-24) round-robins the next
  challenger regardless of score (negative rotations handled); other passes
  pick the minimum optimistic score
  `ms * (1 - min(0.9, uncertainty * 0.5))` with
  `uncertainty = max(1 - confidence, 1/sqrt(samples))` (:25-35), giving
  under-sampled choices a bounded bonus.
- Characterized quirk: a missing/invalid estimate scores `-inf` (:28), and
  because the branch takes the **minimum**, an invalid estimate is
  *preferred* over valid ones. The shipped Swift test pins this
  (`ExplorationTests.testCoverageAndInvalidInputs`, rotation `-1` selects
  the NaN-estimate choice). The Python mirror reproduces it deliberately so
  any future fix is a visible behavior change.
- Caller contract (:3-4): estimates must describe the same model, workload,
  and measurement conditions as the comparison. `Workspace.benchmark`
  honors this for the background path only (prior winner qualified with
  ≥5 warm repeats, `eligible.count > 2`, `rotation % 5 != 0`, prior
  estimates from the fixture predictor), and merges the result with
  `refreshing(_:)` so untested alternatives survive but tested failures
  evict old rows (`Benchmark.swift:183-196`).

## 3. BenchmarkProfile / PerformanceSelection (`Sources/BridgeKit/BenchmarkProfile.swift`)

- Manual lock is checked first and wins even with no measurements (:57);
  failure of the locked choice never silently unlocks it. This matches
  INTERFACES.md ("Manual lock is authoritative and survives failures").
- Otherwise only observations with the exact workload string, `succeeded`,
  `qualified`, finite positive completion, and `outputItems > 0` count
  (:58-61); per-choice completion/start/rate are medians (:75-80).
- Goals: `fastestCompletion` ignores start times; `fastestStart` requires
  actual visible timings (choices without them cannot win, :86-87);
  `balanced` prefers the fastest completion among choices whose median
  first-visible time is within `firstVisibleLimitMilliseconds` (default
  1000 ms), else earliest start; with no start timings at all, `balanced`
  returns `nil` rather than guessing (:88-93).
- Scoping risk: the doc comment (:41-42) requires the caller to scope a
  profile to one model revision/task/configuration/software/cold-warm
  combination, but the type does not encode that scope — correctness depends
  on callers keying by workload string (the app uses `wf1:` keys, §5) and
  on environment resets (§6).

## 4. RoutingMemory (`Sources/CoreMLBridge/RoutingMemory.swift`)

- Two predictors kept apart: `fixture` (benchmark-report rows) and `live`
  (interactive observations), explicitly because synthetic fixture latencies
  and live latencies have different scales (:14-19). Persisted under
  `adaptive.routing.v1`; `load` discards everything on environment-string
  mismatch (:23-28) — that string (OS version, physical memory, python
  path, bundle version, and mtimes of python/script/lib paths,
  `Workspace.loadProfile` :235-241) is the only software-version
  invalidation for transferred evidence. `save` fails silently (`try?`).
- `learn(_:features:)` (:34-43) records **qualified** result rows as
  successes and `failures[]` entries as failures into `fixture`.
  **Gap (found, pinned by mirror test): a `qualified == false` result row —
  e.g. a fast but correctness-mismatched or non-repeatable config that still
  produced a `BenchmarkResult` — is recorded as neither success nor failure.**
  It does not depress fixture confidence. Mitigation in shipped paths:
  every selection consumer filters to qualified rows (§3, §6,
  `BenchmarkRunner.recommended` :146-147), and `initialChallenger` only
  *selects what to benchmark*, with both candidates still required to pass
  the model's quality checks (:45-46 comment). Recommended Hermes decision
  (not implemented here): record unqualified results as failure samples or a
  separate counter so repeated wrong-but-fast configs lose confidence.
- `initialChallenger` (:47-57): **every** coreml policy must have an
  estimate with heuristic confidence ≥ 0.65, else `nil`; the challenger is
  the lowest-estimate non-cpuOnly policy. One missing/low-confidence policy
  blocks the whole reduction. Sensitivity (synthetic probes, §8): on
  spread-out synthetic features the gate never fired (max confidence
  0.354); on the shipped clustered table it still never fired (max 0.583
  across policies) — the gate as calibrated needs several near-duplicate,
  recent samples per policy, as in its unit test (12 identical repeats).
- `route` (:61-93): manual lock first (basis `.manualLock`); the base choice
  must come from `ModelPerformance.choice` and be in the qualified eligible
  set, else `.unavailable`. Measured-history override requires ≥3 valid
  observations for ≥2 choices. Predicted transfer then requires all of:
  `!generation || goal == .fastestCompletion`; live estimates at confidence
  ≥ 0.6 for base and candidate; candidate's last history observation not a
  failure; a qualified report row for the candidate within 1.1× the base's
  report median; and a predicted gain of at least 10% (`< 0.9 × current`).
  Basis is typed (`manualLock|measured|predicted|unavailable`) so the UI
  never conflates prediction with measurement. Iteration over the eligible
  `Set` is order-nondeterministic in principle, but strictly-improving
  replacement makes the result order-insensitive except for exact ties.

## 5. WorkloadFingerprint / `wf1:` (`Sources/CoreMLBridge/WorkloadFingerprint.swift`)

- Exactly **45 dimensions**: 1 (schema marker) + 8 task one-hot (7 tasks +
  unknown bucket) + 11 architecture one-hot (10 known families + unknown) +
  9 precision one-hot (8 + unknown) + 16 scalars (:49-62). All values are
  bucketed to `0...1` (powers-of-two/log buckets for sizes), and the key is
  `wf1:` + base-36 of `round(value * 10000)` per dimension (:64) —
  deterministic, content-free (no names, paths, repository identifiers, or
  prompts; pinned by `WorkloadFingerprintTests`).
- Unknown handling: unseen task/architecture/precision fall into the
  unknown bucket, so distinct unseen categories **collide** with each other.
- **Batch size is structurally unknown**: the two batch dimensions are
  hard-coded `0, 0` (:58, "zero means unknown, not one") because
  `LocalModel` does not expose batch. Consequence: workloads differing only
  in batch size produce identical fingerprints and silently transfer
  evidence across batch sizes. The known-flag dimension would distinguish
  them if batch were ever wired through, but today it is always 0.
- Environment is baked into both vector and key (CPU count, physical
  memory, power source known/AC, low-power mode, thermal state at
  fingerprint time, :59-62): the same workload on battery vs AC, or
  nominal vs serious thermal, is a different fingerprint. That fragments
  samples across conditions (safer, but slower to reach confidence gates),
  and thermal state makes a workload's key time-varying.
- Precision dimension comes from the caller's string (`selectedPrecision ??
  "original"` for live fingerprints in Workspace; model `format` for
  variants), so fingerprint consistency depends on callers passing the same
  vocabulary (`original/mixed/fp32/fp16/float32/float16/int8/int4`).

## 6. ModelPerformance (`Sources/CoreMLBridge/ModelPerformance.swift`)

- `performanceKey` (:28-43): SHA-256 over folder path, repository, pinned
  revision, task, format, length, plus per-file **size and modification
  time** for `bridge.json`, `tokenizer.json`, components, and `source/`.
  Invalidation gaps: a content change preserving size and mtime (coarse
  mtime granularity, restored timestamps, archive extraction) reuses the old
  profile; conversely moving the folder invalidates everything (safe but
  lossy). Software/tool versions are not in this key — they are handled by
  `Workspace.loadProfile` clearing timings (but not the manual lock) when
  the environment string changes (:243-246), and `clearTimings` itself
  preserves `manualLock` (:142-149), consistent with lock authority.
- `choice(workload:generation:report:)` (:59-83): lock first; generation
  uses the user's goal, everything else `fastestCompletion`; eligible =
  qualified report choices only. Real per-model history is trusted only
  when ≥3 observations exist for ≥2 eligible choices; otherwise it falls
  back to fixture observations synthesized from qualified report rows under
  the separate workload string `"fixture"` (live and background timings are
  never mixed), then to `report.recommended`. A single fast measurement of
  one engine cannot displace all challengers — by design (:67).
- Caps interacting with thresholds: `Workspace.observe` keeps only the newest
  96 observations per model profile (`Workspace.swift:489`), so the ≥3×2
  "measured" thresholds are over a bounded recent window.
- `hasSlowdown` (:151-156): ≥6 succeeded+qualified samples, last 3 all
  > 1.25× the median of the prior 5 (upper-median for even counts) → the
  last full-benchmark timestamp is dropped, forcing re-benchmarking.
- `selectPrecision` (:160-175): no-op under a manual lock; requires the
  variant's recommended row qualified, strictly faster, >5% gain over the
  base, ≥5 warm repeats, and non-overlapping central ranges
  (`times[count-2] < original[1]`); like-for-like workload equality is
  required. Only invoked automatically (`Workspace.comparePrecisions`
  guarded by `automatic`).
- `RoutingMemory.learn` gap (§4) also applies here indirectly: fixture
  fallback observations are built only from qualified rows, so an
  unqualified fast row neither wins nor pollutes — correct for selection,
  silent for learning.

## 7. Scheduling: interactive > background

- `OptimizationEligibility.reason` (`OptimizationEligibility.swift:28-39`)
  blocks in order: paused → sleeping → **busy ("An active request has
  priority")** → memory pressure → thermal → low-power → power → idle →
  schedule. Unknown power source fails closed (`pluggedIn` is true only for
  exact AC, `OptimizationScheduler.swift:42-43`). "Optimize now" bypasses
  idle/schedule only, never the safeguards.
- `Workspace.perform` (interactive work) cancels any background job and
  awaits its cancellation before starting (:615-631); background benchmarks
  run at utility priority, at most daily unless forced (`lastFull`,
  :528), and are stopped whenever eligibility reports a reason (:521-525).
- `BenchmarkRunner` asymmetry: foreground = 3 repeats, 10 s budget checks,
  source-engine comparison deferred once a qualified Core ML row exists,
  `initialChallenger` reduction allowed; background = 5 repeats, no
  deadline, shortlist/rotation exploration. Qualification in both cases
  requires all repeats, repeatability, match against the validated
  reference, and a validated reference (`Benchmark.swift:128`) — background
  exploration can never manufacture a qualified winner, and
  `refreshing(_:)` evicts a previous winner when its retry fails (:183-196).

## 8. Synthetic held-out harness and sensitivity probes

`Python/bridge/adaptive_eval.py` mirrors §§1–4 and §7 and evaluates, on a
disjoint held-out split (120 train / 60 test synthetic workloads, seed
20261228, 5 configs per workload: coreml ×4 policies + source/cpuOnly;
cpuOnly always qualified; other configs correctness-fail (fast trap,
0.45× latency) with p=0.12 or crash with p=0.05):

- Predictor-selected arm (brief's comparison; modeled interactive set
  {cpuOnly, lowest-estimate challenger}, selection = fastest qualified
  measured row): workload 2.0 vs 5.0 configs (**−60%**), median regret
  **0.0%**, p95 regret proxy **42.7%**, promotions of failed configs **0**
  (22 of 60 test workloads contain a fastest-is-failed trap; all 22
  selections are qualified). Only 6/60 workloads have any regret; the p95
  miss is 4 workloads where the measured challenger failed or missed and
  the fallback cpuOnly is far from best eligible (max regret ≈ 99.8%).
- As-shipped gated arm (`initialChallenger`, confidence ≥ 0.65 for all
  policies): coverage **0/60**, workload reduction 0% (exhaustive
  fallback), regret 0 by construction, promotions 0.
- Sensitivity probes (same mirror, different synthetic feature spreads):
  uniform-random 5-D features → confidence median 0.150, max 0.354 over
  60 test workloads × 4 policies, gated coverage 0/60; the shipped
  4-archetype clustered table → min/median/max 0.199/0.424/0.583, gated
  coverage 0/60. The 0.65 gate is calibrated for near-duplicate recent
  fixture samples, not for spread transfer.

These are synthetic actuals on a favorable clustered table, labeled as such
in every harness output (`table_kind: "synthetic"`). They are not hardware
measurements and not `BenchmarkResult` data: Agent 09's BenchmarkResult
schema had not merged when this was written, so field alignment with that
schema is still required (the synthetic table carries only the fields the
Swift selectors consume — choice, median ms, qualified — plus a
synthetic-only `kind`).

## 9. `wf2` proposal (additive; Swift `wf1:` untouched)

Agent 02 already ships a `wf2` proposal in `Python/bridge/graph.py`
(`workload_fingerprint_v2`, :423-474): 12 bucketed, content-free graph
features (node/state counts, parameter and input bytes with known-flags,
dynamic/unknown dim counts, max rank, component/unsupported/op-diversity
logs), keyed `wf2:` in sorted-feature-name order. Agent 08's wrapper
`wf2_from_graph` (in `adaptive_eval.py`) consumes the graph's `cgf1:`
fingerprint, fixes the vector order to that same sorted order so key and
vector cannot drift, and returns `{key, status: "proposal",
supersedes_wf1: false, graph_fingerprint, features, vector}`.

Proposal for Hermes (not implemented in Swift): keep the `wf1:` key/vector
exactly as-is; where a captured graph exists, append the 12-dim wf2 vector
after the 45-dim wf1 vector (**57 dims ≤ the predictor's 64-dim cap**) for a
new predictor population, or train a wf2-only (12-dim) predictor for
graph-rich workloads. Never mix widths in one predictor — the Swift
predictor returns `nil` on dimension mismatch, which makes a silent mix
fail closed but also cold-start. Known-flags keep "unknown" distinct from
"zero" in the vector (param/input bytes). Limitations: no graph → no wf2
(fallback to wf1); capture-method differences (fx vs onnx) change node
counts and therefore wf2 (the `cgf1:` fingerprint is already
method-sensitive); adoption and any key-format freeze are Hermes decisions.

## 10. Summary of gaps worth a Hermes decision

1. `RoutingMemory.learn` ignores `qualified == false` result rows — repeated
   wrong-but-fast configs never lose fixture confidence (§4).
2. The 0.65 `initialChallenger` gate rarely fires on spread or even
   clustered-synthetic features; workload reduction in the shipped path is
   coverage-bound (§4, §8). Options: per-archetype fixture accumulation,
   gate recalibration, or accepting exhaustive initial benchmarks.
3. Batch size is fingerprint-blind (`0,0` always), so evidence transfers
   across batch sizes silently (§5).
4. `performanceKey` invalidation is size+mtime based; same-size/same-mtime
   content swaps reuse stale profiles (§6).
5. `Exploration` prefers invalid estimates (`-inf` minimum) — pinned by
   shipped tests; a fix would change characterized behavior (§2).
6. Confidence-as-percent UI strings risk users reading a heuristic score as
   a probability (§1).
