# Agent 08 brief — Adaptive Intelligence and Scheduling (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-08-adaptive`
Branch: `feature/08-adaptive-engine` (Hermes fast-forwards to integration tip carrying this brief; verify HEAD + clean first).
Read first: `docs/MASTER-STATUS.md`, `docs/INTERFACES.md` (PerformancePrediction yours), `docs/PERFORMANCE.md`, `Sources/BridgeKit/AdaptivePredictor.swift`, `Exploration.swift`, `BenchmarkProfile.swift`, `Sources/CoreMLBridge/RoutingMemory.swift`, `WorkloadFingerprint.swift`, `ModelPerformance.swift`, related Tests.

Owned: `docs/agents/AGENT-08.md`, `docs/agents/AUDIT-08.md`, new Python eval harness (e.g. `Python/bridge/adaptive_eval*.py` or scripts), `Python/tests/test_adaptive_eval*.py`, new `scripts/agent08_eval.py`.
Swift edits: only provably-safe additive; prefer none. Do NOT run swift build (Hermes serializes; list exact commands in report).
Forbidden: replacing existing components without audit, shared docs, other agents' files, downloads, benchmarks.

Slice:
1. Audit component-by-component: features, confidence semantics (heuristic score, NOT probability), caps (256 etc), manual-lock precedence, invalidation gaps, unknown batch size handling.
2. Synthetic held-out evaluation: exhaustive-best vs predictor-selected on generated latency table. Report workload reduction vs exhaustive, median latency regret vs best eligible, p95 overhead proxy, and promotions of failed configs (prove 0 with failed rows). Targets (-50% workload, median within 10%, p95 within 25%) labeled TARGETS; actual synthetic results separate.
3. Additive `wf2` graph-feature proposal consuming Agent 02 `cgf1:` without breaking Swift `wf1:`. Real BenchmarkResult schema alignment awaits Agent 09 merge — note that.
Track all 11 criteria honestly. Manual selection always authoritative; interactive > background in any modeled path.

Tests narrow python only via shared venv + PYTHONPATH=<worktree>/Python:<worktree>/Python/tests; record command/counts/exit. Swift tests NOT run — list commands for Hermes.
Report `docs/agents/AGENT-08.md` mandated format, READY FOR REVIEW max. Commit owned explicit paths. Return tip, files, tests, blockers.
