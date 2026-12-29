# Agent C brief — Wave 6A application/validation/distribution slice

Baseline: see `docs/wave6/INTEGRATION.md` frozen tip (commit containing this brief).
Worktree: `../worktrees/wave6-application`, branch `wave6/application`.

## Owned paths (only writer)
- `Sources/CoreMLBridge/{App,ConversionView,InferenceView,PerformanceView,OptimizationSettingsView}.swift`
- `Tests/AppTests/` (all)
- New: `docs/agents/CORPUS-PROPOSAL-6A.md` (download proposal; corpus CSV itself is data — do not edit `CORPUS-10.csv` approvals)
- `.github/` audit deliverable: `docs/agents/CI-AUDIT-6A.md` (audit only in 6A — do not edit workflow YAML)

## Forbidden
Hermes-owned shared files (`Sources/BridgeKit/Worker.swift`, `Model.swift`, `TextPipeline.swift`, `Sources/CoreMLBridge/Workspace.swift`, RoutingMemory/WorkloadFingerprint/OptimizationScheduler/ModelPerformance.swift = B-owned, all Python, `docs/MASTER-STATUS.md`, `docs/wave6/*`), pushing, downloads (corpus stays `approval=no`), installs, Swift builds/tests (Hermes serializes those), pinning actions to invented SHAs. Return patch specs for shared wiring.

## Task
1. Source audit of the app surface vs Wave 6A gate: conversion progress reflects
   real stages; full/hybrid(partial)/alternative(fallback)/blocked presented
   distinctly (reuse `LocalModel.statusLabel`, do not invent parallel enums);
   active engine visible; Planned vs Verified ANE never conflated; measured vs
   predicted performance distinguished; manual selection persists; failed
   conversion offers recovery; background work pause/resume/schedule. Fix what
   is fixable INSIDE owned view files with AppTests coverage added (tests not
   run by you — Hermes runs the AppTests bundle serialized). List every gap
   needing Hermes-owned `Workspace.swift`/`Worker.swift` changes as exact patch specs.
2. Combined Swift runner stall: read-only characterization from `scripts/test.sh`,
   `scripts/dev-swift`, package/test sources — identify plausible mechanism
   (ordering, shared state, subprocess lifetime, fixture env) with file/line
   evidence. NO runs; write findings into your report. Hermes reproduces serialized.
3. Corpus proposal (`docs/agents/CORPUS-PROPOSAL-6A.md`): from the 40-row
   `CORPUS-10.csv` (all `approval=no`), prioritized table: repo, intended task,
   architectural significance, expected benefit, risk, size/memory estimates
   ONLY where already in CSV or derivable offline (label estimates as estimates;
   no network, no invented revisions — `TO_PIN_AT_APPROVAL` stays). Keep
   dev vs held-out (`held_out`) splits; unsupported/failed models remain in
   denominator. Recommend a first batch of ≤5 smallest-risk checkpoints for
   owner approval. No downloads.
4. CI audit (`docs/agents/CI-AUDIT-6A.md`): `.github/workflows/*.yml` use mutable
   tags (`@v4`/`@v5`). List each action, current ref, what pinning requires,
   and flag anything needing network/owner decision. Do not invent SHAs.
   Note workflow inputs already route via `env:` (verified d14683d) — confirm
   no shell interpolation remains.

## Verify
No builds. If you add Swift tests, syntax-review them against existing test style;
state clearly they are UNRUN pending Hermes serialized bundle run. Python: none.

## Commit / report
Explicit-path staging only, no amend. Report exact tip, changed files, audit
findings with file/line evidence, patch-spec list for Hermes, and honest
IMPLEMENTED vs UNVERIFIED status. Stop-and-report on missing inputs.
