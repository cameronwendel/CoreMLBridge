# Agent 12 brief — Open-Source Distribution and Infrastructure (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-12-distribution`
Branch: `feature/12-distribution` (fast-forwarded by Hermes to the integration
tip carrying this brief; verify `git rev-parse HEAD` + clean status first).
Read first (in worktree): `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`
(ReleaseManifest spec, R-01/R-02), `docs/RELEASE-READINESS.md`,
`README.md` (build/run), `CONTRIBUTING.md`, `scripts/setup.sh`,
`scripts/build-app.sh`, `scripts/test.sh`, `scripts/dev-swift`,
`pyproject.toml`, `Package.swift`, `.gitignore`, `LICENSE`. Note: there is
currently **no** `.github/` directory.

Owned: new `.github/workflows/*`, `.github/ISSUE_TEMPLATE/*`,
`.github/pull_request_template.md` (or equivalent), new
`docs/agents/AGENT-12.md`, `docs/RELEASE-READINESS.md` (your worktree copy),
new license-inventory doc (e.g. `docs/THIRD-PARTY-LICENSES.md`), a
ReleaseManifest schema/example under `docs/agents/` if useful, and any new
`scripts/ci/*` helpers you justify.
Forbidden: signing/notarization, publishing releases, paid services,
secrets/credentials, editing `scripts/test.sh`/`setup.sh` semantics without
a Hermes patch spec, `docs/INTERFACES.md`/`MASTER-STATUS.md` edits, other
agents' files, committing weights/traces/`Models/`/`dist/`/`.build/`.
No swift build, no `scripts/test.sh`, no downloads (CI definitions only).

Slice:
1. Audit the documented build/test path (`setup.sh` modes, `build-app.sh`
   ad-hoc signing, `test.sh` Python+fixtures+Swift composition) and record
   what is portable vs Apple-Silicon/hardware-dependent.
2. Add GitHub Actions workflows on pull_request/push that mirror the
   documented commands: portable checks (offline Python tests, Swift
   build/test on a macOS arm64 runner if available) required for merge;
   hardware-only checks (ANE trace/Instruments, real-checkpoint runs) in a
   separate manually-dispatched workflow that never blocks PRs and is
   labeled as such. No workflow may download model weights or require
   secrets. Validate YAML locally with an available parser if present;
   otherwise record that as BLOCKED (actual CI run pending push/PR by
   Hermes/owner).
3. Issue/PR templates aligned with CONTRIBUTING.md reporting requirements
   (chip/OS/commit, exact revision, policy vs verified hardware, no weights/
   private data); a third-party license inventory seeded from `LICENSE` +
   direct dependencies in `pyproject.toml`/`uv.lock` + SwiftPM deps, with
   unverified entries labeled; ReleaseManifest v0.1 schema + one example
   clearly marking the current build type as **ad hoc** (not Developer ID,
   not notarized).
Track the 13 handoff criteria honestly; clean-machine install and a real
reproducible release candidate stay BLOCKED (need owner/Hermes windows).

Report in `docs/agents/AGENT-12.md` mandated format (READY FOR REVIEW at
most, never ACCEPTED; observed/predicted/target separated). Commit only
owned explicit paths (never `-A`). Return tip hash, files changed, exact
local validation commands + results, blockers.
