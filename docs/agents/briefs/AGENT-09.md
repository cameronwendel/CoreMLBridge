# Agent 09 brief — Hardware Telemetry and Benchmarking (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-09-telemetry`
Branch: `feature/09-telemetry` (Hermes fast-forwards to integration tip carrying this brief; verify HEAD + clean first).
Read first: `ANE-VERIFICATION.md`, `docs/PERFORMANCE.md`, `docs/INTERFACES.md` (BenchmarkResult/HardwareEvidence yours), `Sources/BridgeKit/Benchmark*.swift`, `scripts/ane-probe.py`, `scripts/vit-policy-check.py`.
Local evidence (read-only, gitignored, NEVER commit/copy into git): `${COREML_WORKSPACE}/CoreMLBridge/.build/ane-trace.9mERKH/` (cpu/cpu-ane traces+json, vit-check-*; TOCs name ane-hw-intervals + CoreAIProfile).

Owned: `docs/agents/AGENT-09.md`, `docs/agents/TRACE-FINDINGS-09.md`, new `Python/bridge/bench_schema*.py`, new `Python/tests/test_bench_schema*.py`, new `scripts/ane-trace-export.sh` (do not run privileged exports).
Forbidden: committing traces/weights, running benchmarks/Instruments/xctrace recording, downloads, swift builds, editing Benchmark.swift (patch spec only), shared docs.

Slice:
1. Read-only TOC/XML inspection attempt of existing traces if tools permit without recording/privilege/load; record exactly what was/wasn't extractable, event counts or BLOCKED reason (permission/missing features). Correlate cpu vs cpu-ane JSON prediction intervals/PIDs from ANE-VERIFICATION table. Verdict per component using taxonomy Verified / Planned-unverified / No-activity / Unverified / Blocked — expected Planned/Unverified unless attributable events correlating ANE HW events with prediction intervals are actually found.
2. Common BenchmarkResult/HardwareEvidence JSON schema: cold/warm independent, validation overhead excluded, order controlled, n, median/p95/p99, peak memory, CPU/GPU/ANE activity, energy+thermal availability flags, evidence level. Validator tests pos+neg (schema must reject Verified without trace ref; missing telemetry reported unavailable, not invented).
Track all 12 criteria honestly; app must remain functional without elevated tracing permissions.

Tests narrow python only via shared venv + PYTHONPATH=<worktree>/Python:<worktree>/Python/tests; record command/counts/exit.
Report `docs/agents/AGENT-09.md` mandated format, READY FOR REVIEW max. Commit owned explicit paths, no trace files. Return tip, files, tests, blockers.
