# Agent 08 — Adaptive Intelligence and Scheduling
> Historical slice report. The reviewed slice has merged. See
> [the follow-up](../INTERFACES.md#post-r-04-adaptive-routing-follow-up)
> for subsequent changes. Domain status remains IN PROGRESS.

## Status at submission
READY FOR REVIEW
## Assigned objective
Adaptive Intelligence and Scheduling (P1). Primary contract(s): PerformancePrediction, WorkloadFingerprint. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1, docs/PERFORMANCE.md targets, and docs/agents/briefs/AGENT-08.md. Slice: component audit of the shipped Swift adaptive components; offline synthetic held-out evaluation (exhaustive-best vs predictor-selected) with promotions-of-failed proof; additive `wf2` proposal consuming `cgf1:` without touching Swift `wf1:`.
## Architecture decisions
- Hermes-owned shared contracts in docs/INTERFACES.md; propose changes, do not edit. No Swift edits at all in this slice (the brief's "provably-safe additive only" bar was not needed: the Python mirror carries the evaluation, and two audit findings — the `learn()` unqualified-row gap and the 0.65-gate coverage — are Hermes decisions, documented in AUDIT-08.md rather than patched unilaterally).
- Confidence is a heuristic score in [0,1] (kernel support × nearby-failure reliability / (1 + relative deviation)), **not a probability**; the harness labels it `CONFIDENCE_SEMANTICS` everywhere and never gates on a probabilistic reading.
- Manual selection/lock is authoritative in every modeled path (predictor-selection mirrors check the lock before any estimate, exactly as `PerformanceSelection.recommend`, `RoutingMemory.route`, and `ModelPerformance.choice` do in Swift); interactive work outranks background (busy blocks background eligibility before idle/schedule checks; the modeled measurement set is the interactive {cpuOnly, challenger} set).
- The held-out harness reports two labeled arms: `predictor_selected` (the brief's exhaustive-vs-predictor comparison, ungated ranking) and `swift_gated_initial` (the as-shipped 0.65-confidence `initialChallenger` path with honest exhaustive fallback). TARGETS and actual synthetic results are separate keys in every output.
- Synthetic table only: no downloads, no benchmarks, no Swift builds. Agent 09's BenchmarkResult schema has not merged, so the table carries the minimal selector-consumed fields (choice, median ms, qualified) plus a synthetic-only `kind`, labeled `table_kind: "synthetic"` with schema alignment explicitly pending.
## Implemented functionality
- Component-by-component audit of `AdaptivePredictor`, `Exploration`, `BenchmarkProfile`/`PerformanceSelection`, `RoutingMemory`, `WorkloadFingerprint` (`wf1:`), and `ModelPerformance` (plus the scheduling/qualification paths they interact with): features, confidence semantics, caps (256-sample FIFO, 64-dim predictor cap, 96-observation profile cap), manual-lock precedence, invalidation routes, unknown-batch handling. See `docs/agents/AUDIT-08.md`.
- Offline synthetic held-out harness `Python/bridge/adaptive_eval.py`: line-faithful Python mirrors of the predictor (capacity/distance/weight/confidence formulas), `Exploration.shortlist` (including its characterized `-inf` invalid-estimate quirk), `PerformanceSelection.recommend`, `RoutingMemory.route` gates, `initialChallenger`, and `OptimizationEligibility` ordering; deterministic synthetic generator (120 train / 60 held-out test workloads, 5 configs each, correctness-failed fast traps and crashes); two-arm evaluation vs exhaustive-best with promotions counting.
- CLI `scripts/agent08_eval.py`: prints TARGETS and actual synthetic results as JSON, exits non-zero iff any failed config was promoted.
- Additive `wf2` proposal wrapper `wf2_from_graph` consuming Agent 02's `cgf1:` fingerprint and its 12-feature `workload_fingerprint_v2`, with a proposed 45+12=57-dim `wf1|wf2` concatenation inside the predictor's 64-dim cap. Swift `wf1:` untouched; no Swift file changed.
## Files modified
- `docs/agents/AGENT-08.md` (this file, mandated format)
- `docs/agents/AUDIT-08.md` (new: component audit + harness method + sensitivity probes + wf2 proposal + gap decisions for Hermes)
- `Python/bridge/adaptive_eval.py` (new: Swift-semantics mirrors, synthetic generator, held-out evaluator, wf2 wrapper)
- `Python/tests/test_adaptive_eval.py` (new: 28 tests)
- `scripts/agent08_eval.py` (new: offline CLI)
- No Swift sources, no shared docs (MASTER-STATUS/INTERFACES/PERFORMANCE untouched), no other agents' files.
## Public interfaces
- `bridge.adaptive_eval.AdaptivePredictorMirror` — mirror of Swift `AdaptivePredictor` (record/estimate; confidence is a heuristic score, NOT a probability).
- `bridge.adaptive_eval.exploration_shortlist`, `recommend`, `route_choice`, `initial_challenger`, `background_block_reason` — mirrors of the named Swift components/gates.
- `bridge.adaptive_eval.generate_table(seed=20261228, n_train=120, n_test=60)`, `evaluate(table=None, predictor=None) -> {table_kind: "synthetic", benchmark_result_schema_status, confidence_semantics, targets, actual_synthetic{predictor_selected, swift_gated_initial, promotions_of_failed_configs}, rows, rows_swift_gated_initial}`.
- `bridge.adaptive_eval.wf2_from_graph(graph) -> {key: "wf2:...", status: "proposal", supersedes_wf1: false, graph_fingerprint: "cgf1:...", features, vector[12]}` and `wf12_vector(wf1[45], wf2[12]) -> [57]` (proposal only).
- PerformancePrediction / WorkloadFingerprint contracts per docs/INTERFACES.md v0.1 unchanged; `wf2` adoption and any `wf1:` change remain Hermes decisions.
## Dependencies on other agents
- Agent 02 (consumed, read-only): ComputationalGraph schema 0.1, `cgf1:` fingerprint, and the existing `workload_fingerprint_v2` proposal in `Python/bridge/graph.py` — wrapped, not modified.
- Agent 09 (pending): BenchmarkResult schema evolution has not merged at this HEAD; the synthetic table must be re-aligned to Agent 09's schema when it lands (noted in every harness output). No hardware evidence is claimed.
- Hermes: serialized Swift builds/tests and any hardware benchmark window; decisions on the AUDIT-08.md gap list (learn() unqualified rows, 0.65-gate calibration/coverage, batch-blind fingerprint, performanceKey mtime invalidation).
## Tests executed
- `PYTHONPATH="$PWD/Python:$PWD/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_adaptive_eval -v` → **28 tests OK, exit 0** (predictor mirror incl. 256 cap/invalid inputs/recency; exploration incl. `-inf` quirk characterization; selection lock/unqualified/goal semantics; routing gates incl. generation gate, measured-history override, last-failure block, initialChallenger all-policies rule; background eligibility incl. busy-blocks and optimize-now limits; held-out determinism/split disjointness/train-only fitting; learn() unqualified-row gap; hand-built failed-trap selection; pinned synthetic actuals; wf2 shape/`cgf1:`/dynamic-vs-unknown distinction/content-freedom; wf1+wf2 = 57 ≤ 64).
- `PYTHONPATH="$PWD/Python:$PWD/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_graph` → **7 tests OK, exit 0** (adjacent Agent 02 suite sanity for the consumed graph/wf2 surface).
- `PYTHONPATH="$PWD/Python:$PWD/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" scripts/agent08_eval.py` → exit 0, JSON actuals below (exit is non-zero only on a failed-config promotion; none occurred).
- Sensitivity probes (offline, recorded in AUDIT-08.md §8): uniform-random-feature table → heuristic confidence median 0.150 / max 0.354 over 60×4 estimates, gated coverage 0/60; shipped clustered table → min/median/max 0.199/0.424/0.583, gated coverage 0/60.
- Swift tests were **NOT run** (serialized by Hermes). Exact commands for Hermes:
  - `swift test --filter AdaptivePredictorTests`
  - `swift test --filter ExplorationTests`
  - `swift test --filter BenchmarkProfileTests`
  - `swift test --filter RoutingMemoryTests`
  - `swift test --filter WorkloadFingerprintTests`
  - `swift test --filter AdaptiveTests`
  - `./scripts/test.sh` (full serialized baseline, when Hermes schedules it)
## Measured results
Observed (hardware): **none new in this slice** — no benchmarks run, no Swift built. Prior observed numbers remain where PERFORMANCE.md/Master Status put them; nothing here promotes a compute plan past Planned.
Predicted/actual synthetic (seed 20261228, 60 held-out workloads, 5 configs each; synthetic table, not BenchmarkResult):
- `predictor_selected` arm: mean measured configs 2.0 vs 5.0 exhaustive → **workload reduction 60%**; median latency regret vs best eligible **0.0%**; p95 regret proxy **42.7%**; **0 promotions of failed configs** (22/60 workloads contain a fastest-is-failed trap; every selection there is qualified; hand-built trap test also 0). Only 6/60 workloads have any regret (max ≈99.8%).
- `swift_gated_initial` arm (as-shipped 0.65 gate): challenger coverage **0/60**, workload reduction **0%** (exhaustive fallback), regret 0% by construction, promotions 0.
Targets (docs/PERFORMANCE.md, proposals — not results): ≥50% less initial benchmarking than exhaustive; median selected latency within 10% of best eligible; p95 selection overhead within 25% of best; zero automatic promotions of correctness-failed configs. Against these, on synthetic data only: reduction and median targets are met by the predictor-selected arm, the p95 target is **missed** (42.7% > 25%), zero-promotion holds in both arms, and the as-shipped gated path meets none of the workload target on this table (coverage-bound, AUDIT-08.md §8).
## Acceptance criteria
- [x] 1. Component-by-component audit (features, confidence semantics, caps, manual-lock precedence, invalidation, unknown batch) for AdaptivePredictor/Exploration/BenchmarkProfile/RoutingMemory/WorkloadFingerprint/ModelPerformance — AUDIT-08.md §§1–7.
- [x] 2. Confidence treated and labeled everywhere as a heuristic score, NOT a probability (harness constant, tests, audit §1).
- [x] 3. Manual lock authoritative in every modeled path and verified by mirror tests (recommend/route/lock-first cases); shipped Swift paths audited, not re-run.
- [x] 4. Interactive > background in every modeled path (eligibility mirror tests: busy blocks, optimize-now cannot bypass safeguards; measurement set is the interactive set).
- [ ] 5. Held-out workload reduction ≥50% vs exhaustive (TARGET) — predictor-selected arm meets it on synthetic data (60%, 2.0 vs 5.0 configs), but the as-shipped Swift-gated arm does not (0% coverage → 0% reduction); left unchecked because the shipped path is the claim that matters.
- [x] 6. Median latency regret within 10% of best eligible (TARGET) — synthetic actual 0.0% in both arms (gated arm by exhaustive fallback construction).
- [ ] 7. p95 overhead within 25% of best (TARGET) — synthetic actual 42.7% in the predictor-selected arm; **missed** on this table (4/60 workloads drive the tail).
- [x] 8. Zero promotions of failed configs, proven with failed rows present — 0 promotions in both arms across 22 trap workloads plus a hand-built fastest-is-failed trap test; selection filters to qualified rows only.
- [x] 9. Additive `wf2` proposal consuming `cgf1:` without breaking Swift `wf1:` — wrapper + 57-dim concatenation proposal tested; Swift `wf1:` untouched (no Swift edits).
- [ ] 10. BenchmarkResult schema alignment — BLOCKED: Agent 09 schema not yet merged at this HEAD; synthetic table is clearly labeled and alignment is noted as required remaining work.
- [x] 11. Compliance: no Swift builds/edits, no downloads, no benchmarks; narrow Python tests run via the shared venv with recorded commands/counts/exit codes; exact Swift commands listed above for Hermes.
## Known limitations
- The harness is a Python mirror, not the Swift code: it characterizes shipped semantics (including the Exploration `-inf` quirk and the `learn()` gap) but cannot prove Swift runtime behavior; Hermes' serialized Swift run is the arbiter.
- Synthetic generator is favorable to the predictor (four well-separated archetype clusters, smooth latency factors, cpuOnly always qualified). Spread-feature probes show the shipped confidence gate never fires there; real-workload coverage is unknown until Agent 09/Hermes measure it.
- p95 regret is a proxy definition (95th percentile of per-workload regret vs best eligible), not a hardware latency percentile.
- `wf2` remains a proposal: capture-method sensitivity, graph availability, and Hermes freeze are unresolved; wf1 remains the only shipped fingerprint.
## Blockers
- Agent 09 BenchmarkResult schema not merged — synthetic-table alignment pending (criterion 10).
- Swift verification (build + the six filtered test classes + full baseline) serialized by Hermes; not run here per brief.
- Owner/Hermes decisions needed for AUDIT-08.md §10 items (learn() gap fix, gate calibration, batch exposure in `wf1:`, performanceKey content hashing, Exploration `-inf` fix, confidence UI wording). No downloads/release/signing/paid items were touched.
## Remaining work
- Hermes: run the listed Swift commands and the full serialized baseline; decide AUDIT-08.md §10 items.
- Agent 09 merge → re-point `adaptive_eval` synthetic rows at the real BenchmarkResult schema fields and re-run; then a serialized Hermes hardware window can replace synthetic actuals with measured ones (keeping observed/predicted/target separate).
- If Hermes approves: Swift-side `wf1|wf2` (57-dim) recording population and a `learn()` fix for unqualified rows, each with paired Swift tests in the serialized baseline.
## Reproduction instructions
- From clean worktree at the contract HEAD (`07a3bbb` base, then this commit), offline only:
  - `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-08-adaptive/Python:${COREML_WORKSPACE}/worktrees/agent-08-adaptive/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_adaptive_eval -v` → 28 tests OK, exit 0.
  - `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-08-adaptive/Python:${COREML_WORKSPACE}/worktrees/agent-08-adaptive/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" "${COREML_WORKSPACE}/worktrees/agent-08-adaptive/scripts/agent08_eval.py"` → JSON with TARGETS separate from actual synthetic results, exit 0 (add `--rows` for per-workload rows).
- Hermes-only (serialized, not run by Agent 08): `swift test --filter AdaptivePredictorTests`, `--filter ExplorationTests`, `--filter BenchmarkProfileTests`, `--filter RoutingMemoryTests`, `--filter WorkloadFingerprintTests`, `--filter AdaptiveTests`, then `./scripts/test.sh`.
## Commit hashes
- Base: `07a3bbbb5ce3d7eb5d4d00dfe1362e39cd791011` (docs: Wave 6 briefs for Agents 06/08/09; verified HEAD + clean status before starting)
- Tip: this commit on `feature/08-adaptive-engine` (see `git log -1 --oneline`; the hash cannot be embedded in itself)
