# Agent 05 brief — Hybrid Execution / Fallback Runtimes (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-05-runtime`
Branch: `feature/05-runtime` at `e83e60c54754c9b76636f0c47c96ecfa58607ca8`
Work only there. Read `docs/INTERFACES.md` (ExecutionPlan /
RuntimeCapabilities yours), `Python/worker.py`, `Python/bridge/text_source.py`,
`Python/bridge/modalities.py`, Swift `InferenceEngine`/`BenchmarkRunner` (audit).

Owned: new `Python/bridge/runtime*.py`, new `Python/tests/test_runtime*.py`,
`docs/agents/AGENT-05.md`. `Python/worker.py` and Swift files are
lead-coordinated: patch specs in the status doc only, no edits.
Forbidden: shared docs, other agents' files, downloads, swift builds.

Slice:
1. Audit the one-shot worker (model reload per request, SIGTERM handling,
   redacted errors) and the Swift compiled-model cache.
2. Implement RuntimeCapabilities + a unified engine protocol with fake
   engines (coreml/mlx/torch-cpu/mps/llamacpp as capability flags; an
   unavailable runtime must never crash the app), persistent load-once
   session semantics, and cancellation/timeout/memory-error containment
   tested via injected fakes and a subprocess crash simulation.
3. Manual-lock precedence and failed-conversion -> alternative routing
   returning an ExecutionPlan; handoff-overhead field in the result schema
   (measured value BLOCKED until a Hermes benchmark window).
Track all 11 handoff criteria; the 100-request soak stays BLOCKED this slice.

Tests (narrow only): shared venv
`${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python`,
`PYTHONPATH=<worktree>/Python:<worktree>/Python/tests`.
Report in `docs/agents/AGENT-05.md` mandated format, READY FOR REVIEW at
most. Commit owned paths only. Return tip hash, files, tests, blockers.

## Wave 3 addendum (Hermes, after Agents 01/02/10 merged at 8d75846)
- Consume Agent 01's recognized-but-unsupported diagnostics (GGUF/MLX/
  PyTorch-bin/quantized/custom-code) with R1–R4 semantics from
  `docs/INTERFACES.md`: blocked records stay visible with diagnostics;
  alternative execution is reported as fallback, never as Core ML conversion.
- Manual locks remain authoritative across failures and retries. X1 applies
  to any execution routing that reads published `status`: a missing status
  must not be treated as runnable/`full` (see `Model.swift:91`).
- Agent 02 graph fingerprint `cgf1:` is a workload descriptor only; it does
  not prove ANE execution or justify promotion past validation gates.
