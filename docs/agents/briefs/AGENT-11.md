# Agent 11 brief — Application Experience and Model Management (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-11-app`
Branch: `feature/11-macos-app` (fast-forwarded by Hermes to the integration
tip carrying this brief; verify `git rev-parse HEAD` + clean status first).
Read first (in worktree): `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`
(R-01/R-02, ModelManifest + ModelLibraryRecord specs), `docs/ARCHITECTURE.md`,
`docs/KNOWN-LIMITATIONS.md` (X1, V3), `README.md` (app workflow),
`Sources/BridgeKit/Model.swift`, `Sources/CoreMLBridge/Workspace.swift` and
the views it drives.

Owned: `Sources/CoreMLBridge/*`, additive changes to
`Sources/BridgeKit/Model.swift`, new tests under `Tests/AppTests/` and/or
`Tests/BridgeKitTests/`, `docs/agents/AGENT-11.md` (+ optional
`docs/agents/UX-AUDIT-11.md`).
Forbidden: `Python/**` (patch specs only), `docs/INTERFACES.md`,
`docs/MASTER-STATUS.md`, other agents' files, `.venv*`, `Models/`, `dist/`,
`.build/`. No swift build/test, no `scripts/test.sh`, no benchmarks, no
downloads — Hermes runs Swift serially; list exact commands for Hermes.

Context (verified by Hermes in code, do not re-derive as unknowns):
- X1: unvalidated schema-1 text packages currently publish with **no**
  `status` (`pipeline.py:132-135`); Swift defaults missing status to
  `legacy`/`full` (`Model.swift:91`). P-03a (Agent 03 spec, Hermes ruling
  R2.3) would publish explicit `status="blocked"`, `components=[]`.
- Correction to earlier reference warnings: `LocalModel` returns at
  `Model.swift:100` for `blocked` **before** the tokenizer check (`:108`)
  and components check (`:113`), so a decodable blocked record stays listed
  and non-runnable. The remaining R4 gap is records whose `ModelDetails` /
  `Manifest` fail **decode** (e.g. null `family`/`task`, missing
  `labels`/`eosIDs` — both non-optional in `Manifest`, `Model.swift:70-71`),
  which `library()` silently drops via `compactMap` (`:134`).

Slice:
1. Audit `LocalModel` decode + `library()` vs R4/R2.3. Record exactly which
   record shapes throw, which are dropped, and which can run.
2. Smallest integrated Swift change: decodable blocked/unvalidated records
   remain visible with diagnostics and are refused by execution paths;
   full / hybrid / alternative / blocked are visually distinct in the library
   surface you touch; actual measured performance is never presented as a
   prediction (and vice versa) where the existing views conflate them.
   Add/adjust Swift tests proving: (a) explicit blocked schema-1 record
   decodes, lists, and is non-runnable (the P-03a pairing test), (b) the
   R4 null-metadata case either lists with diagnostics or is explicitly
   recorded BLOCKED with the schema constraint named — do not silently drop.
   Manual locks, if touched, must remain authoritative.
3. Fresh-user workflow audit (paste HF URL → approve download → run) against
   the 13 handoff criteria; implement only the slice in (2), spec the rest
   as named remaining work with file/line anchors. No Terminal-required step
   may be introduced.

Tests: write them, do not run Swift. In AGENT-11.md give exact commands for
Hermes, e.g. `scripts/dev-swift test --filter <target>` forms, plus any
Python-side checks if you add none. Static-check your diff for owned paths
only (`git diff --stat` against your base) and report it.

Report in `docs/agents/AGENT-11.md` mandated format (READY FOR REVIEW at
most, never ACCEPTED; observed/predicted/target separated; fallback never
counts as Core ML conversion). Commit only owned explicit paths (never
`-A`). Return tip hash, files changed, tests written (with "not run —
Hermes serialized window requested"), blockers.
