# Agent 11 — Application Experience and Model Management
## Status
READY FOR REVIEW — agent claim only; Hermes retains final ACCEPTED. Swift tests were **written but not run** this session ("not run — Hermes serialized window requested"); no swift build/test, `scripts/test.sh`, benchmark, or download was executed by Agent 11.

Worktree verified before start: `${COREML_WORKSPACE}/worktrees/agent-11-app`, branch `feature/11-macos-app` @ `ba09952d4b6604fcad6c42687cb288ed437138a8`, clean status (`git rev-parse HEAD`, `git status --porcelain` empty).
## Assigned objective
Application Experience and Model Management (P1). Primary contract(s): ModelLibraryRecord. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1. Brief slice (`docs/agents/briefs/AGENT-11.md`): (1) audit `LocalModel` decode + `library()` vs R4/R2.3 — which shapes throw, are dropped, or can run; (2) smallest integrated Swift change — decodable blocked/unvalidated records visible with diagnostics and refused by execution paths, full/hybrid/alternative/blocked visually distinct, measured performance never conflated with predictions; pairing tests (a) explicit blocked schema-1 decodes/lists/is non-runnable (P-03a pairing), (b) R4 null-metadata lists with diagnostics or is explicitly BLOCKED naming the schema constraint; (3) fresh-user workflow audit (paste URL → approve → run) spec'ing the rest as named remaining work. Hermes correction applied: `Model.swift:100` early-returns for explicit blocked *before* tokenizer (`:108`) and components (`:113`) checks, so decodable blocked records already stay listed; the R4 gap is undecodable/null-metadata records dropped by `library()`'s `compactMap`. P-03a remains lead-owned and **not landed**; this slice's Swift test is its pairing test.
## Architecture decisions
- **Strict decode stays strict.** `LocalModel.init(folder:)` is unchanged: it still throws for undecodable `Manifest`/`ModelDetails`, unsupported schema, unrecognized status, missing tokenizer/components/source. No placeholder `ModelDetails` (invented `family`/`task`/`length`) is fabricated for a record that does not satisfy the schema — the UI must never present a guessed task as fact.
- **Visibility via scan + diagnostics (additive, `Model.swift` only in BridgeKit).** New `LocalModel.scanLibrary(in:) -> LibraryScan` returns strictly decodable models plus `LibraryDiagnostic`s for folders containing `bridge.json` that fail strict decode. The diagnostic message names the violated schema constraint(s) from a lenient raw-JSON read (null `family`/`task`, missing `labels`/`eosIDs`, bad `schema`, unrecognized `status`, …) and falls back to the strict error for post-decode failures (missing tokenizer/components). `library(in:)` is retained as a compatibility wrapper over the scan; the app now consumes the scan. Non-record folders/files are ignored (no sidebar clutter).
- **Blocked is the sole execution-refused status.** Strict `init` already enforces runnable invariants for every non-blocked status, so `LocalModel.isRunnable` (`!isBlocked`) is the canonical gate. Refusal is enforced at every `Workspace` execution entry point (predict, quick benchmark, background benchmark, export, convert-then-measure), in addition to disabled view controls. `alternative` remains runnable via retained source only and is labeled "not a Core ML conversion" — running it never counts as Core ML conversion. Unvalidated-but-not-blocked legacy/full records (pre-P-03a X1 shapes) keep their existing semantics; refusing all `validated == false` records would break legitimate `alternative` records, which are never validated.
- **Measured/predicted separation is typed, not string-matched.** `RoutingMemory.route` additionally returns `RoutingBasis` (`.manualLock`/`.measured`/`.predicted`/`.unavailable`); existing callers/tests using `.choice` are unaffected. The view labels the recommendation by basis. Manual-lock precedence inside `route` is untouched and remains authoritative.
- **No Python, contract, or other-agent edits.** `Python/**`, `docs/INTERFACES.md`, `docs/MASTER-STATUS.md` untouched (read-only); P-03a speculated only as remaining work.
## Implemented functionality
### 1. Decode/drop/run audit (brief §1) — at base `ba09952`, `Sources/BridgeKit/Model.swift`

| Record shape | Strict `init` | Old `library()` | Can run via app? |
|---|---|---|---|
| Explicit `status="blocked"`, decodable fields (incl. `components=[]`, no tokenizer/package) | Succeeds — early return at `:100` before tokenizer (`:108`) / components (`:113`) checks | **Listed** | No — Run disabled (`InferenceView`), scheduler skipped blocked (`Workspace schedule`); but defs in `Workspace.predict/quickBenchmark/export` and `TextPipeline`/`BenchmarkRunner` direct calls lacked a hard gate (fixed here at Workspace level) |
| Blocked with null `family`/`task`, missing `labels`/`eosIDs`, bad `schema`, unrecognized `status`, or non-JSON `bridge.json` | **Throws** — `Manifest` (`labels`/`eosIDs` non-optional, `:71-72`) or `ModelDetails` (`family: String`, `task: ModelTask`, `:39-40`) decode fails *before* `:100` | **Silently dropped** (`compactMap`, old `:134`) — the R4 gap | n/a (invisible) |
| `full`/`legacy`/`hybrid` decodable + tokenizer + present `*.mlpackage` components (+ length/vocab/pad/eos/labels checks, `:102-107`) | Succeeds | Listed | Yes (Core ML; hybrid via worker per `TextPipeline`) |
| `full`/`legacy`/`hybrid` missing tokenizer, components missing/unsafe, empty components | Throws (`:108/:113/:119`) | Silently dropped | n/a (invisible) → now diagnosed |
| `alternative` + `hasSource=true`, `components=[]` | Succeeds (tokenizer/components checks skipped for alternative) | Listed | Yes — source runtime only; never a Core ML conversion |
| `alternative` without source | Throws (`:112`) | Silently dropped | n/a → now diagnosed |
| Missing `status` (X1 shape): schema 1 → `legacy`, schema 2 → `full` (`:91`) | Succeeds if runnable invariants pass | Listed | Yes — known X1 exposure until lead-owned P-03a lands; unchanged here |
| Folder without `bridge.json` / plain files | Throws (file read) | Dropped | Ignored by design (not a model record) — scan preserves this |

### 2. Swift slice (brief §2)
- **`Sources/BridgeKit/Model.swift` (additive):** `LibraryDiagnostic`, `LibraryScan`, `LocalModel.scanLibrary(in:)` + lenient constraint-naming message builder, `library(in:)` delegating to the scan, and `LocalModel.isBlocked` / `isRunnable` / `statusLabel` (distinct label per status: Full Core ML / Legacy Core ML / Hybrid · partial Core ML / Alternative only · not a Core ML conversion / Blocked · not runnable).
- **`Sources/CoreMLBridge/Workspace.swift`:** stores `libraryDiagnostics` from the scan (cleared on scan failure with the error surfaced as before); `refusalMessage(for:)` gate in `predict()`, `quickBenchmark()`, `export(to:)`, and the private `benchmark(_:full:)` (covers initial measurement, idle scheduling, precision experiments); scheduler gate switched to `isRunnable`; `convert()` records a blocked result with its diagnostic instead of auto-benchmarking it; `recommendationBasis` exposes the routing basis. Manual locks untouched.
- **`Sources/CoreMLBridge/RoutingMemory.swift`:** `route` also returns typed `RoutingBasis`; reason strings and precedence unchanged.
- **`Sources/CoreMLBridge/App.swift`:** sidebar rows carry per-status label + icon + tint (full/hybrid/alternative/blocked visually distinct); new non-selectable "Blocked / unreadable records" sidebar section listing each undecodable folder with its constraint message and a Show-in-Finder action; export toolbar button also disabled for blocked.
- **`Sources/CoreMLBridge/InferenceView.swift`:** status label in the detail header; blocked records show their diagnostic as a not-runnable notice; alternative records state that source execution is not a Core ML conversion; Run gated on `isRunnable`; performance section disabled for blocked via `isBlocked`.
- **`Sources/CoreMLBridge/PerformanceView.swift`:** recommendation labeled "Locked ·" / "Measured recommendation ·" / "Predicted recommendation ·" by basis (previously undifferentiated "Recommended ·"); benchmark section headed "Measured benchmark" with an explicit measured/predicted/target separation caption; "Last measured request" wording. (The estimated-ms routing reason and the "target" stepper were already labeled as such; the recommendation prefix was the conflation point.)

### 3. Fresh-user audit (brief §3)
Full table in `docs/agents/UX-AUDIT-11.md` (13 workflow steps with file/line anchors). Implemented here: rows 7–9 plus hardening of 5/6/11. Spec'd as named remaining work (not implemented): R-11-A install-without-Terminal (blocked; Agent 12/owner), R-11-B retry action on diagnostic rows, R-11-C lead-owned P-03a publisher fix, R-11-D BridgeKit-internal guards in `TextPipeline`/`BenchmarkRunner` (outside this slice's owned files). No Terminal-required step was introduced.
## Files modified
- `Sources/BridgeKit/Model.swift` — additive scan/diagnostics + status helpers (only BridgeKit file touched).
- `Sources/CoreMLBridge/Workspace.swift` — diagnostics storage, blocked refusals, `recommendationBasis`.
- `Sources/CoreMLBridge/RoutingMemory.swift` — typed `RoutingBasis` return.
- `Sources/CoreMLBridge/App.swift` — sidebar status presentation + blocked/unreadable section.
- `Sources/CoreMLBridge/InferenceView.swift` — status banner, blocked/alternative wording, `isRunnable` Run gate.
- `Sources/CoreMLBridge/PerformanceView.swift` — measured/predicted/locked recommendation labels.
- `Tests/BridgeKitTests/ModelLibraryTests.swift` (new) — decode/visibility/status tests incl. P-03a pairing test.
- `Tests/AppTests/BlockedModelWorkspaceTests.swift` (new) — Workspace refusal/diagnostics/routing-basis tests.
- `docs/agents/AGENT-11.md` (this file), `docs/agents/UX-AUDIT-11.md` (new).
- No `Python/**`, `docs/INTERFACES.md`, `docs/MASTER-STATUS.md`, or other agents' files touched. Static check (Hermes to re-run): `git diff --stat ba09952d4b6604fcad6c42687cb288ed437138a8..HEAD` must list exactly the files above.
## Public interfaces
- `LocalModel.scanLibrary(in:) throws -> LibraryScan` where `LibraryScan { models: [LocalModel], diagnostics: [LibraryDiagnostic] }` and `LibraryDiagnostic { folder: URL, message: String, id: URL }` (new, additive; `Sources/BridgeKit/Model.swift`).
- `LocalModel.isBlocked`, `LocalModel.isRunnable`, `LocalModel.statusLabel` (new, additive computed properties).
- `LocalModel.library(in:)` — unchanged signature/behavior (models only), now implemented via the scan.
- `RoutingMemory.route` — additive third tuple element `basis: RoutingBasis`; `.choice`/`.reason` unchanged.
- `Workspace.libraryDiagnostics`, `Workspace.recommendationBasis` (app-internal).
- ModelLibraryRecord contract per INTERFACES.md v0.1: blocked/unsupported records now remain visible with diagnostics (decodable blocked as models, undecodable as named diagnostics); full/hybrid/alternative/blocked visually distinct. Schema-1/2 `bridge.json` readability unchanged.
## Dependencies on other agents
- Hermes (lead): run the serialized Swift commands below; land P-03a (its Swift pairing test is `testExplicitBlockedSchema1DecodesListsAndIsNonRunnable`); decide whether `TextPipeline`/`BenchmarkRunner` should also hard-refuse blocked internally (R-11-D).
- Agent 03 / Hermes: P-03a publisher fix in `pipeline.py` (explicit `status="blocked"`, `components=[]`) — X1 stays open in shipped Python until landed.
- Agent 12 / owner: R-11-A Terminal-free install, signing/notarization.
- Agents 05/09: runtime capabilities and measured handoff overhead remain their serialized-window work; nothing here claims them.
## Tests executed
**Not run — Hermes serialized window requested.** No `swift build`, `swift test`, `scripts/test.sh`, benchmark, or download was run by Agent 11, per brief. Tests written (static-checked only):

- `Tests/BridgeKitTests/ModelLibraryTests.swift` (5 tests): P-03a pairing (explicit blocked schema-1 decodes with no tokenizer/package, lists via scan + `library()`, keeps diagnostic, `isRunnable == false`); R4 null-metadata (strict decode throws; scan returns one diagnostic naming `family`/`task`/`labels`/`eosIDs`, model not fabricated); missing-tokenizer full record diagnosed naming `tokenizer.json`; five-status distinct labels + runnable flags; scan ignores non-record folders/files.
- `Tests/AppTests/BlockedModelWorkspaceTests.swift` (3 tests): blocked model listed/selected and refused synchronously by `predict()`/`quickBenchmark()`/`export(to:)` with diagnostic in the error, no benchmark produced, destination not created, manual lock preserved and authoritative (`recommendation`/`recommendationBasis`); undecodable record visible as `Workspace.libraryDiagnostics` naming constraints; `RoutingBasis` separates measured (validated benchmark) / predicted (similar-workload override) / manualLock.

Exact commands for Hermes (serialized window, from worktree root):
```
cd "${COREML_WORKSPACE}/worktrees/agent-11-app"
./scripts/dev-swift test --filter ModelLibraryTests
./scripts/dev-swift test --filter BlockedModelWorkspaceTests
./scripts/dev-swift test --filter RoutingMemoryTests
./scripts/dev-swift test --filter WorkspaceTests
./scripts/test.sh
```
The first two are this slice's tests; `RoutingMemoryTests`/`WorkspaceTests` are regression checks for touched surfaces; `./scripts/test.sh` is the full serialized baseline. No Python files were changed, so no Python-side checks were added (`PYTHONPATH=Python … -m unittest` not applicable; Hermes' full `test.sh` covers Python unchanged).
## Measured results
- Observed (this session): base verified `ba09952` on `feature/11-macos-app`, clean tree at start; final diff restricted to owned paths (list above; verify with the `git diff --stat` command in Files modified). No tests executed, so no pass/fail counts are claimed.
- Predicted: none. No latency, ANE, or conversion prediction is made by this slice. Routing estimates remain labeled predicted wherever shown.
- Target: brief §2/§3 criteria (visibility, refusal, distinct status, measured-vs-predicted separation, pairing tests written) — implemented in code as above; runtime verification pending Hermes below.
- Hardware evidence: none attempted. No Core ML conversion or execution was run; Available/Compatible/Requested/Planned/Verified/Beneficial are all **not claimed**. Alternative-runtime execution, where available, is never counted as a Core ML conversion.
## Acceptance criteria
- [x] Audit of `LocalModel` decode + `library()` vs R4/R2.3 recorded: exact throw/drop/run shapes (Implemented functionality §1 table), incl. the `:100` early-return correction.
- [x] Decodable blocked records remain listed with diagnostics and carry a distinct status label (code; runtime listing pending Hermes run below).
- [x] Execution refusal for blocked records at every `Workspace` entry point (predict/benchmark/export/convert-measure/schedule) plus disabled controls; manual-lock semantics untouched.
- [x] Full/legacy/hybrid/alternative/blocked visually distinct in sidebar + detail (label, icon, tint; alternative labeled not-a-conversion, blocked labeled not-runnable).
- [x] Measured vs predicted vs target separated where views conflated them (recommendation basis label; measured-benchmark heading/caption).
- [x] Pairing test (a) written: explicit blocked schema-1 (`components=[]`) decodes, lists, non-runnable — `testExplicitBlockedSchema1DecodesListsAndIsNonRunnable`.
- [x] Case (b) written and implemented as diagnostics: R4 null-metadata record is returned by the scan/`Workspace` as a named diagnostic (schema constraints listed), not silently dropped and not fabricated into a runnable model.
- [x] Fresh-user workflow audited (`docs/agents/UX-AUDIT-11.md`, 13 steps with anchors); remainder spec'd as R-11-A…D; no Terminal-required step introduced.
- [ ] New Swift tests pass — BLOCKED pending Hermes serialized window (commands in Tests executed; not run by Agent 11 per brief).
- [ ] Existing Swift suites unaffected (`RoutingMemoryTests`, `WorkspaceTests`, full `./scripts/test.sh`) — BLOCKED pending the same Hermes run.
- [ ] P-03a landed — BLOCKED, lead-owned (Hermes); this slice supplies only its Swift pairing test. X1 remains open in shipped `pipeline.py`.
- [ ] Hermes ACCEPTED — retained by Hermes; this slice claims READY FOR REVIEW at most.
## Known limitations
- Undecodable records are listed as diagnostics, not as selectable models: they satisfy no `ModelDetails` (task/family may be unknowable), so there is no detail pane or retry action for them yet (R-11-B). They are visible in the sidebar with the failed constraint named and a Show-in-Finder action.
- Blocked refusal is enforced in the app (`Workspace` + views). Direct non-app callers of `BridgeKit.TextPipeline.run` / `BenchmarkRunner.run` are outside this slice's owned files and would still attempt execution (R-11-D).
- Already-published X1 records (missing `status`, `validated=false`) still decode as legacy/full-runnable until P-03a lands and publishers write explicit blocked status; this slice does not retroactively reclassify them (doing so by `validated` alone would break legitimate alternative/legacy records).
- Sidebar diagnostic text wraps at sidebar width; full message is available via tooltip (`help`) and text selection is not enabled on sidebar rows.
- Tests were not executed (serialized-window rule); a compile error in the new code cannot be excluded by this slice and is the first Hermes check.
## Blockers
- **Serialized Hermes window requested** to run the commands in Tests executed (new tests first, then routing/workspace regressions, then full `./scripts/test.sh`).
- **P-03a (lead-owned):** explicit blocked publisher status in `pipeline.py` + its Python regression test; Swift pairing test provided here.
- **R-11-A:** Terminal-free install/signing/notarization needs Agent 12 + owner approval (spend); fresh-user criterion 1 remains blocked.
- Hermes decision: whether blocked refusal should also be added inside `BridgeKit.TextPipeline`/`BenchmarkRunner` (R-11-D, files outside Agent 11 ownership).
## Remaining work
- After Hermes' green run: land P-03a paired with `testExplicitBlockedSchema1DecodesListsAndIsNonRunnable`; re-run full baseline.
- R-11-B: re-inspect/retry action on diagnostic sidebar rows.
- R-11-D: BridgeKit-internal blocked guards in `TextPipeline.run`/`BenchmarkRunner.run` if Hermes wants defense below the Workspace layer.
- R-11-A: Terminal-free install path (Agent 12/owner).
- Optional: select-and-inspect pane for diagnostics showing raw `bridge.json` fields leniently parsed.
## Reproduction instructions
From a clean worktree at the branch tip (Hermes serialized window only — Agent 11 did not run these):
```
cd "${COREML_WORKSPACE}/worktrees/agent-11-app"
./scripts/dev-swift test --filter ModelLibraryTests
./scripts/dev-swift test --filter BlockedModelWorkspaceTests
./scripts/test.sh
```
Expected: `ModelLibraryTests` 5 tests and `BlockedModelWorkspaceTests` 3 tests pass with no failures; full suite green at the pre-existing baseline counts plus these 8. Static scope check: `git diff --stat ba09952d4b6604fcad6c42687cb288ed437138a8..HEAD` lists only the Files-modified paths above.
## Commit hashes
- Base: `ba09952d4b6604fcad6c42687cb288ed437138a8` (verified HEAD + clean status before starting).
- Agent-11 tip: the commit on `feature/11-macos-app` containing this file — full hash is returned in the agent handoff summary and verifiable with `git rev-parse HEAD` in the worktree (self-reference avoided).
