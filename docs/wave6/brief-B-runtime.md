# Agent B brief — Wave 6A runtime slice (P-05 wiring)

Baseline: see `docs/wave6/INTEGRATION.md` frozen tip (commit containing this brief).
Worktree: `../worktrees/wave6-runtime`, branch `wave6/runtime`.

## Owned paths (only writer)
- `Python/bridge/runtime.py`, `text_source.py`, `bench_schema.py`, `adaptive_eval.py`
- `Sources/BridgeKit/{Inference,Benchmark,BenchmarkProfile,AdaptivePredictor,Exploration,OperationDeadline}.swift`
- `Sources/CoreMLBridge/{RoutingMemory,WorkloadFingerprint,OptimizationScheduler,ModelPerformance}.swift` (B-owned per handoff; do not touch other CoreMLBridge files)
- Corresponding tests: `Python/tests/test_runtime.py`, `test_bench_schema.py`, `test_adaptive_eval.py`; `Tests/BridgeKitTests/{RuntimeManagementTests,InferenceTests,BenchmarkProfileTests,AdaptivePredictorTests,ExplorationTests}.swift`; `Tests/AppTests/{AdaptiveTests,RoutingMemoryTests,WorkloadFingerprintTests}.swift`

## Forbidden
Hermes-owned shared files (`Python/worker.py`, `Sources/BridgeKit/{Worker,Model,TextPipeline,...}.swift`, `Sources/CoreMLBridge/Workspace.swift`, docs trackers/reports), compiler-owned Python files, pushing, downloads, installs, Swift builds/tests, full suites, benchmarks on hardware, Instruments. Return patch specs for Hermes-owned wiring (e.g. `worker.py` session lifecycle) instead of editing.

## Task (TDD, bounded slice)
1. Wire `PersistentEngineSession` (`runtime.py:573`, fake-tested today) to a REAL
   text engine: an adapter over `text_source` whose `load` calls `text_source.load`
   once per (model, policy), `predict` calls `text_source.infer` with the resident
   model, `close` releases it. Prove load-once reuse across repeated requests.
2. Lifecycle evidence: create/reuse/destroy, unload releases, worker/engine failure
   contained as classified `RuntimeResult` (session survives ordinary failures;
   MemoryError evicts), cooperative cancellation + timeout honored (no indefinite
   block), manual lock authoritative via existing `plan_execution`, failed execution
   can transition to validated alternative without silent engine switching.
3. Soak: 100 sequential requests through the persistent session asserting load
   count == 1 for the same model and no unbounded growth of session state
   (handles/results retained). Use the instrumented real adapter if cheap with
   existing tiny fixtures; otherwise instrumented engine + one real-model reuse test.
   State exactly which was run.
4. Do NOT measure/claim handoff overhead or hardware ANE (stays `blocked`/null,
   R2.2; M1 ViT stays PLANNED/UNVERIFIED). Do NOT tune adaptive thresholds to
   manufacture coverage; wf2/calibration is Wave 6C. If you touch Swift, source-only
   + unit test files, no builds — Hermes runs bundles serialized.
5. Tests first for each behavior above; negative cases (unknown engine, cancelled,
   timeout, load failure) required.

## Verify (narrow only)
Use main-checkout interpreter by absolute path with YOUR worktree first on
`PYTHONPATH`; print `bridge.__file__`. Narrow: `tests.test_runtime` (and
`test_bench_schema` only if you touch it). No Swift builds. No full suite.

## Commit / report
Explicit-path staging only, no amend. Report exact tip, changed files, test
commands/counts/exit codes, IMPLEMENTED vs INTEGRATED vs VALIDATED honestly,
plus precise Hermes patch spec for `worker.py`/`Worker.swift` session wiring
(exact op names/keys, lifecycle ownership, cancellation semantics).
Stop-and-report on missing inputs; invent no schemas.
