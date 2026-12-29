# CI audit — Wave 6A (Agent C, offline; audit only, no YAML edits)

Status: **AUDIT ONLY.** No workflow YAML was edited in Wave 6A, no action
was pinned, and no SHA is invented or asserted below. Exercising CI
(push/dispatch on a published branch) is owner-gated integration — noted
here, not performed.

## Action inventory: mutable tags everywhere

| Action | Current ref | Used at |
|---|---|---|
| `actions/checkout` | `@v4` (mutable major tag) | `.github/workflows/ci.yml:40`, `ci.yml:61`, `ci.yml:87`, `.github/workflows/hardware.yml:90` |
| `actions/setup-python` | `@v5` (mutable major tag) | `.github/workflows/ci.yml:42` |
| `actions/upload-artifact` | `@v4` (mutable major tag) | `.github/workflows/hardware.yml:145` |

Six `uses:` lines, three distinct actions, zero full-length commit-SHA
pins. A mutable `@v4`/`@v5` ref can move without any commit in this
repository changing, so today's CI runs whatever the tag points to at run
time. There is no `.github/dependabot.yml` in this checkout (`.github/`
contains only `ISSUE_TEMPLATE/`, `pull_request_template.md`, and
`workflows/`), so nothing currently proposes tag/SHA updates either.

### What pinning to reviewed SHAs requires (all of it needs network or an owner decision)

1. **Resolve each tag to a commit SHA** for the exact release intended
   (`actions/checkout@v4`, `actions/setup-python@v5`,
   `actions/upload-artifact@v4`) — via the GitHub API/UI or a local mirror.
   This cannot be done offline and no SHA is guessed here.
2. **Review that SHA**: the action's `action.yml`/inputs and its own
   transitive dependencies at that commit (e.g. what `checkout` does with
   credentials — pinning review should explicitly decide on
   `persist-credentials: false`, since `checkout` otherwise persists the
   workflow token in git config by default; deciding that is a YAML change
   for the integration slice, not this audit).
3. **Rewrite each `uses:`** to `actions/<name>@<full-40-char-sha> # vX.Y.Z`
   (SHA plus a human-readable version comment), in both workflow files.
4. **Re-validate** with the existing portable check
   (`scripts/ci/validate-distribution.py`, run by the `portable-static`
   job at `ci.yml:48`) and a real CI run — which requires publishing the
   branch (owner-gated; see below).
5. **Decide the update cadence** (manual SHA bumps vs. Dependabot
   `github-actions` ecosystem) — an owner/Hermes decision, since adding
   `dependabot.yml` is itself a repo change outside this audit.

## Workflow-input routing: `env:` confirmed, no shell interpolation (d14683d holds)

Re-verified from source in this slice:

- The only workflow with inputs is `hardware.yml`. Every input reaches a
  shell **only** through `env:` — the acknowledgement at
  `hardware.yml:82-83` and the five ane-probe inputs at
  `hardware.yml:112-117` — and is then consumed as a quoted shell variable
  (`"$ACKNOWLEDGE_RUNNER_NOT_OWNER_HARDWARE"` at `hardware.yml:85`,
  `"$MLPACKAGE_PATH"` etc. at `hardware.yml:119-141`).
- **No `run:` block in either workflow contains a `${{ ... }}`
  interpolation.** `ci.yml` has no inputs at all.
- Non-shell expression contexts exist and are flagged for completeness —
  they are not shell-injection sinks: the `if:` conditions on
  `inputs.mode` (`hardware.yml:99,102,105,111,144`; `mode` is a
  `choice`-typed input constrained to `report-only`/`ane-probe` at
  `hardware.yml:28-35`), and the concurrency group
  `ci-${{ github.workflow }}-${{ github.ref }}` (`ci.yml:26`), which is a
  GitHub-controlled context value outside any shell.

No exception to the `env:` rule was found in shell contexts.

## Other observations (no changes made)

- Both workflows already declare least-privilege `permissions:
  contents: read` (`ci.yml:22-23`, `hardware.yml:67-68`) and force Hub
  offline (`HF_HUB_OFFLINE=1`, `ci.yml:29-32`, `hardware.yml:70-73`).
- `hardware.yml` is manual-dispatch only by design (`hardware.yml:25-26`,
  header lines 1–21) and its upload step is gated to ane-probe mode
  (`hardware.yml:143-149`); dispatching it is a human action.
- The portable CI job mirrors the local path (`ci.yml:5-7`) and therefore
  inherits the combined Swift runner behaviour characterized in the
  Agent C Wave 6A report — pinning actions does not change test-runner
  behaviour, and this audit makes no claim that it does.

## Owner-gated remainder

Publishing `integration`, configuring branch protection to require the CI
checks (`ci.yml:1-3` header already anticipates it), dispatching the
hardware workflow, and resolving/reviewing/pinning the three action SHAs
above all require owner/network action. None was performed in 6A.
