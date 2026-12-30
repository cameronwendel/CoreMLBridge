# Wave 6A — Hermes integration freeze (lead-owned)

Baseline: `integration` @ `a49540ab07a9f089c726eadc7df7105614df82c4` (verified live).
Public `main` @ `2e74a43` untouched. Publishing `integration` is owner-gated.

## Owner map (one writer per path)

| Path | Writer |
|---|---|
| `Python/bridge/pipeline.py`, `convert.py`, `graph*.py`, `graph_capture.py`, `ane_opt.py`, `state.py`, `quantization.py` + their tests | Agent A |
| `Python/bridge/runtime.py`, `text_source.py`, `bench_schema.py`, `adaptive_eval.py`; `Sources/BridgeKit/{Inference,Benchmark,BenchmarkProfile,AdaptivePredictor,Exploration,OperationDeadline}.swift`; `Sources/CoreMLBridge/{RoutingMemory,WorkloadFingerprint,OptimizationScheduler,ModelPerformance}.swift` + their tests | Agent B |
| `Sources/CoreMLBridge/{App,ConversionView,InferenceView,PerformanceView,OptimizationSettingsView}.swift`; `Tests/AppTests/`; `docs/COMPATIBILITY.md` proposal work; `.github/` audit | Agent C |
| Hermes-owned shared: `Python/worker.py`, `Sources/BridgeKit/{Worker,Model,TextPipeline,DeveloperExport,ExperimentStorage,WordLevel,WordPiece}.swift`, `Sources/CoreMLBridge/Workspace.swift`, `docs/MASTER-STATUS.md`, `docs/wave6/*`, `docs/INTERFACES.md`, `scripts/test.sh` | Hermes only — workers return patch specs, never edit |

Forbidden for all workers: editing another agent's owned paths, `docs/MASTER-STATUS.md`,
`docs/wave6/` reports, pushing, downloading weights, installing/upgrading dependencies,
editing `.github/workflows` action refs (audit only in 6A), Swift full builds/tests,
benchmarks, Instruments, conversions of real checkpoints.

## Frozen contracts (existing, do not reinvent)

- `ConversionPlan`/`ConversionResult`/`StrategyRegistry`/`plan_candidates`/`run_with_retries`
  in `Python/bridge/convert.py`; `cps1:` signature is the no-identical-retry identity.
- Outcomes stay distinct: `full`/`partial`/`failed` + `manifestStatus`
  `full`/`hybrid`/`alternative`/`blocked`; fallback never counts as conversion (R2.1, X1).
- `ComputationalGraph` 0.1 via `dumps_graph`/`loads_graph` (`Python/bridge/graph.py:387`).
- `RuntimeCapabilities`/`ExecutionPlan`/`PersistentEngineSession` (`runtime.py:573`);
  manual lock authoritative; `handoffOverheadMs=null`/`blocked` until measured serialized.
- ANE evidence stays `Planned`/`Unverified` (54/56 ops preferred, 0 overlapping trace events).
- Corpus `docs/agents/CORPUS-10.csv`: 40 rows, all `approval=no`. No downloads.

## Resource locks (M1 Air, 16 GB, 53 GiB free)

Workers: edit + narrow owned Python tests only (max 2 concurrent). No `swift build`,
no `scripts/test.sh`, no benchmarks/conversions. Hermes serializes full suites,
Swift bundles, conversions, and any hardware window.

## Wave 6A exit gate

An app-imported model passes through the generalized registry, records a conversion
outcome + recipe, and executes through an applicable runtime; failure yields a
diagnostic, no identical retry, and preserves validated alternative execution.

## Wave 6A Stage-1 adjudication (2026-12-28, Hermes)

Tips parented on frozen base `06bd8f8`, all clean/disjoint after merges (verify blobs at merge):
- `wave6/compiler` @ `2e750ef` — Stage-1 REQUEST_CHANGES (0 Critical, 2 Important). Lead rerun: `test_convert`+`test_pipeline` 50 OK.
- `wave6/runtime` @ `e0009a6` — Stage-1 **PASS** (0 Critical/Important; 3 non-blocking Minors). Lead rerun: `test_runtime` 53 OK. Next: Stage-2 quality only; do not send back for polish (any edit invalidates approval).
- `wave6/application` @ `88b252b` — Stage-1 REQUEST_CHANGES (I-1 executed-engine criterion OPEN; I-2 false PS-7 premise, report-only). Swift UNRUN/UNVERIFIED.

### Binding rulings
- **R-A1 (advance on validation failure):** the native/next-different phase must advance when the prior phase ends non-validated (`outcome=="failed"` OR `validation_status != "validated"`), not only on `outcome=="failed"` (`pipeline.py:262` gate is the defect; validation-failed attempts report `outcome=="full"`). Subject to existing `exporter=="auto"` + `supports_config` gates. Required tests: BERT validation-fail → `bert-direct` before fallback; decoder auto→FP32 validation-fail → `decoder-direct` before fallback.
- **R-A2 (sidecar failures):** `conversion-record.json` must retain every attempt's `FailureInfo` in order across attempts/phases (currently last-attempt-only, `pipeline.py:246-247`). Additive `convert.py`/`pipeline.py` change permitted; assert non-empty incl. first validation failure in the decoder recovery test. If an existing `test_convert` expectation asserts last-attempt-only failures, stop and report the conflict — do not silently rewrite it.
- **R-A3 (FP32 gate, zero-drift):** restore the legacy `exporter=="auto"` gate on the FP32 enqueue. Pinned-`mlprogram` validation failures fall back as legacy did. D-NR1 prevention = enqueue-exclusion by effective precision; `cps1:` (includes `strategyId`) is the identical-plan backstop — do not redesign it.
- **R-A4 (truthfulness):** set `metadata["format"]="<family>-direct"` only when the native strategy actually produced a validated package; restore strict `info["labels"]` access. A missing package from a failed attempt must not short-circuit before next-strategy/fallback. Dead `source-fallback` registration and untouched modality path: record as-is.
- **R-C1 (executed engine):** do NOT reword the criterion to "next-run selection." Inside owned views only: relabel the pre-run line as next-run selection (fix nil-recommendation wording), and surface last-executed engine/policy from real state (`report.policy` at `InferenceView.swift:189`, `lastTiming` set in `Workspace.swift:467-494`, shown in `PerformanceView.swift:66`). Extend the full-but-unvalidated warning to `legacy && !validated`. If executed-engine data proves unavailable in views, return an exact Hermes-owned `Workspace.swift` patch spec and leave the criterion OPEN.
- **PS ledger (Hermes-owned open items, none applied in 6A worker slices):** PS-1 cap/coalesce `Workspace.messages` (per-token progress growth); PS-2 `Workspace.setPrecision(nil)` silently locking a policy; PS-3 toggling automatic off silently locking `defaultChoice` (collapses to `.cpuOnly`); PS-4 allow model browsing during long operations (`Workspace.select`/`App` sidebar gating); PS-5 `Worker` pipe-EOF/cancellation lifetime (reader blocks on EOF, cancel terminates direct child only); PS-6 Swift `BenchmarkResult` lacks `hardwareEvidence` field vs Python `bench_schema` (6B schema item). Verify each against enclosing control flow before touching. **PS-7 WITHDRAWN:** `exec` is in child `scripts/dev-swift:8`; parent `scripts/test.sh` keeps its EXIT trap — no patch premised on it.
- **P-03c stays PARTIAL/OPEN:** conditional `graph.json` persistence only; no live `graph_capture` call on the pipeline/adapters yet. Live capture is Wave 6B.
- **6A exit gate stays OPEN** until Hermes lands `worker.py`/`Worker.swift` persistent-session wiring (B's adapter is not yet reachable from the app) and a serialized Swift build/AppTests run clears C's tip. Merging A+B+C alone does not close 6A.

## Wave 6A delta adjudication (2026-12-28, Hermes)

- `wave6/compiler` correction `be4e427` (parent `2e750ef`): delta Stage-1 **PASS**, 0 Critical/Important. R-A2 mechanism deviation ACCEPTED as additive widening (Minor): `run_with_retries` flattens `last.failures` and sets `last.failure = failures[0]`; per-attempt `_attempt_record` is computed before the overwrite and published diagnostics are frozen from the last attempt, so `bridge.json` cannot go stale. Frozen-contract note recorded — Stage-2 must confirm no out-of-bridge consumer assumes last-attempt `failure`. A Minor parked: write-only dead `state["missing_package"]` — do not fix (would void approval). Lead rerun on `be4e427`: 57 tests OK exit 0, provenance proven.
- `wave6/application` correction `6bc4aea` (parent `88b252b`): delta Stage-1 **PASS** code-level, 0 Critical/Important. Criterion met via `lastTiming`/`report.policy` in owned views; optional Hermes-owned `RunReport.engine` hardening parked (not required). Lead evidence after the review: serialized `dev-swift build --build-tests` rc 0; AppTests `--filter AppTests` 25 executed, 0 failures, 2 environment-gated skips (`testConversionAndInferenceThroughApp` needs torch fixtures; one `AdaptiveTests` skip); `AppSurface6ATests` 9/9. BridgeKitTests bundle itself not yet executed lead-side.
- `wave6/runtime` `e0009a6`: Stage-1 PASS + Stage-2 APPROVED (recorded above). Three Minors parked (aliased mutable handle / standalone thread-safety implicit / test-strength gaps) — no polish edits.
- PS texts for PS-1..PS-6 were reconstructible only from worker reports (not committed in-tree); the ledger summaries above are the durable record. PS-7 WITHDRAWN.
- Next: cumulative Stage-2 quality for A (`06bd8f8..be4e427`) and C (`06bd8f8..6bc4aea`); serialized full-Python baseline at `61d2c5a` before any merge. No domain ACCEPTED; all 12 remain IN PROGRESS.

## Wave 6A Stage-2 adjudication + merge record (2026-12-28, Hermes)

- `wave6/compiler` `be4e427`: cumulative Stage-2 **APPROVED**, 0 Critical/Important, no Stage-1 reopen. Parked Minors (do not fix on approved tip): write-only `state["missing_package"]`/`state["errors"]` + dead `source-fallback` registration; **latent sticky `state["graph"]`** (set-only across attempts; `_persist_graph` swallows `dumps_graph` errors — must fix before Wave 6B live capture); untruncated/unredacted sidecar exception text vs 1000-char `bridge.json` cap (fix before public release); validation-attempt failure duplication; brittle `_effective_auto_precision` duplication; duplicated BERT test helper; `text_fallback` lacks `assert_publishable` (safe by construction). Frozen-contract note: `run_with_retries` widens `ConversionResult.failures`/`failure` to phase-accumulated/phase-first — accepted, no broken consumer found (grep of worker/scripts/Sources clean); per-attempt `_attempt_record` and published diagnostics unchanged.
- `wave6/application` `6bc4aea`: cumulative Stage-2 **APPROVED**, 0 Critical/Important, no Stage-1 reopen. Parked Minors: stale "UNRUN" comments in `AppSurface6ATests` (superseded by lead 9/9 run — comment-only); helper-level test strength (no end-to-end predict→observe→ResultView test); duplicated next-run label surfaces (`InferenceView` vs `PerformanceView`). Still unverified at Stage-2 time: BridgeKitTests execution, combined unfiltered runner (stall OPEN), live UI rendering, fixture-backed conversion+inference.
- `wave6/runtime` `e0009a6`: Stage-2 APPROVED recorded above. Parked Minors: aliased mutable handle + external-close race facet; standalone `TextSourceEngine` thread-safety implicit (session RLock is the contract); test gaps (`transformers` alias untested, `classification`/`generation` never instantiated, `source/`-precedence case untested).
- Pre-merge baseline bound to integration `05e733a` (docs-only descendant of `61d2c5a`; code identical): serialized full Python discovery **307 tests OK, exit 0**, 0 skips in log grep (`py-baseline-05e733a.log`). Net-new test methods vs `06bd8f8` recomputed from branch blobs: A `test_convert` 33→34 (+1), `test_pipeline` 11→23 (+12); B `test_runtime` 35→53 (+18). Expected integrated Python total = 307 + 31 = **338**.
- Merge set is path-disjoint (A: pipeline/convert + 2 tests; B: runtime + test_runtime; C: 5 views + AppTests + 2 docs under `docs/agents/`), integration since `06bd8f8` touched only `docs/wave6/INTEGRATION.md`. Plain `--no-ff` merges of exact SHAs, blob-identity verification per changed file (no scoped merge-semantics review needed).
- 6A exit gate remains OPEN after merges: B's `TextSourceEngine` is not yet reachable from the app (`worker.py`/`Worker.swift` persistent-session wiring is Hermes-owned remaining work, collides with PS-5 pipe-EOF lifetime), P-03c live capture OPEN, combined-runner stall OPEN, corpus `approval=no`.

## Persistent text worker at 86c9fb0

This update supersedes the earlier pending worker wiring note for eligible text
requests. The four-file branch started at `dab3f3f` and advanced through
`6ecc098`, `351157a`, `93a1304` and `7e7f0a899dc013eea89030abcc7a0177b0f6354a`.
Stage 1 passed on the revised tip. Stage 2 approved the cumulative diff.
Merge `86c9fb0f4c0090530fb77142a39c2eb0977f0d04` matched the reviewed tree
and all four individual blobs.

### Runtime contract

- Swift reuses a daemon per interpreter and worker script for unblocked
  source requests without media for embedding, classification and generation.
  Other requests retain their one-shot path. Python checks the execution
  plan before using the PyTorch CPU session.
- The daemon accepts line-delimited JSON with a nonempty string or integer
  request ID (booleans excluded). Use a distinct ID for each outstanding run.
  Run and unload operations execute in queue order. Serialization failures
  return a correlated error so the caller can finish waiting.
- Each daemon keeps at most two sessions, keyed by resolved model folder,
  task and context length. It evicts the least recently used session.
  This limit counts sessions, with no guarantee about peak memory.
- Swift retries through the one-shot worker only when delivery demonstrably
  never occurred. A failed or partial write has uncertain delivery and is a
  transport error. Crashes after delivery, bad replies and runtime failures
  also end the request without replay. A later request can start a new process.

### Lifecycle and evidence limits

Cancellation is cooperative. Shutdown signals registered runs. Queued runs
can still execute before the shutdown reply, despite an earlier comment in
the Python shutdown path suggesting they always receive an error. Swift
cancels its pending waiters at shutdown. It allows two seconds before SIGTERM
and one more second before SIGKILL. Persistent requests now time out after ten minutes. A timeout retires the daemon and does not trigger one-shot replay.
Cleanup depends on explicit registry shutdown or stdin EOF. Progress reports
a synthesized start event only.

Repeated PIDs establish process reuse. Load counts come from stubs. A local
smoke test with a generated BERT checkpoint returned matching logits for two
queued runs, unloaded one session and exited cleanly. Pretrained model
residency, latency improvements, the 100-request soak and ANE use remain
unverified. Benchmark.swift still describes per-call source loading in places.
Treat those labels as unreliable for this path.

### Integrated verification at 86c9fb0

- Two single-process Python discovery attempts hit OpenMP shared-memory
  error 179 in the local BERT export and daemon subprocess tests. Under the
  offline environment from `scripts/test.sh`, run unittest discovery twice
  in separate interpreters with `-s Python/tests -v` and patterns
  `-p 'test_00_worker.py'` and `-p 'test_[!0]*.py'` for this revision.
  All 10 + 337 passed. The test IDs and multiplicities matched the original
  347 exactly. Single-process discovery remains unresolved in this sandbox.
- BridgeKitTests ran 36 with one optional MiniLM skip. Direct AppTests
  ran 25 with fresh local fixtures and one optional offline package skip.
  Zero Swift failures across the two separate runs.
- Both passing Python groups, BridgeKit, fixture generation and AppTests
  exited with no remaining members in their tracked process groups.
  The sandbox blocked a host-wide process listing. These checks cover only
  the launched groups.
