# Agent 12 — Open-Source Distribution and Infrastructure
## Status
READY FOR REVIEW — agent claim only; Hermes (lead/integration) owns the final verdict. CI definitions are unexecuted until Hermes/owner pushes; no release, signing, or notarization is claimed.
## Assigned objective
Open-Source Distribution and Infrastructure (P1). Primary contract(s): ReleaseManifest v0.1 per `docs/INTERFACES.md` (Hermes-owned; schema proposed below, file not edited). Slice per `docs/agents/briefs/AGENT-12.md`: (1) audit the documented build/test path and record portable vs Apple-Silicon/hardware-dependent parts; (2) GitHub Actions workflows mirroring documented commands — portable checks required for merge on pull_request/push, hardware-only checks in a separate manually-dispatched workflow that never blocks PRs, no weight downloads, no credentials, YAML validated locally if a parser is available; (3) issue/PR templates aligned with `CONTRIBUTING.md`, a third-party license inventory with unverified entries labeled, and a ReleaseManifest v0.1 schema + ad-hoc example. Forbidden actions (signing/notarization/publishing/secrets/downloads/`swift build`/`scripts/test.sh`/editing setup/test semantics/`INTERFACES.md`/`MASTER-STATUS.md`/other agents' files) were all avoided.

Worktree verified before start: `${COREML_WORKSPACE}/worktrees/agent-12-distribution`, branch `feature/12-distribution`, HEAD `ba09952d4b6604fcad6c42687cb288ed437138a8`, clean status (matches brief).
## Architecture decisions
- **Reuse first:** portable CI mirrors the documented commands verbatim (`./scripts/setup.sh`, `./scripts/test.sh`, `./scripts/build-app.sh`) instead of inventing new build/test semantics. `scripts/test.sh`/`setup.sh` were not edited (forbidden without a Hermes patch spec).
- **Full setup, not `--direct`, in the required macOS job:** `setup.sh --direct` omits the `converter` group, but several Python tests import torch unconditionally (e.g. `Python/tests/test_graph_capture.py:4`), so `--direct` cannot run the documented suite. `--check` installs nothing and still requires a prebuilt `.venv`, so it is a probe, not a CI setup. Full mode is Darwin+arm64-gated and `uv.lock`/`pyproject.toml` only resolve for darwin/arm64, which is why the required Python+Swift job targets a macOS arm64 runner (`macos-14`) and no Linux full-suite job is claimed.
- **Static checks on Linux** (`portable-static`) cover only what is genuinely portable: workflow/template/manifest validation via the new stdlib helper, Python AST syntax parsing, and `bash -n` (checked, never executed) on the documented scripts.
- **Bundle smoke ≠ release:** `bundle-smoke` runs the documented ad-hoc app build and verifies it, then the runner copy is discarded. `ci.yml` deliberately contains no artifact upload and no publishing step; publishing needs owner authorization.
- **Hardware workflow is manual-only by construction:** `hardware.yml` triggers solely on `workflow_dispatch`, requires an explicit acknowledgement that a hosted runner is not the owner's Mac, and labels every result runner-local. `ane-probe` mode consumes only runner-local fixture paths (never downloads a package) and reports BLOCKED with exit 1 when they are absent; `report-only` mode prints the environment and states ANE verification is BLOCKED. Physical ANE attribution remains an owner-Mac Instruments procedure (`ANE-VERIFICATION.md`, Agent 09 owns correlation).
- **Least privilege:** both workflows set `permissions: contents: read`, set `HF_HUB_OFFLINE=1`, and use no credentials. The only downloads a workflow performs are toolchain/package-index items (`uv`/PyPI via documented setup, PyYAML pin in the static job, GitHub actions) — never model artifacts.
- **ReleaseManifest proposals (for Hermes ratification):** P1 field names `buildType`/`minimumMacOS`/`schemaVersion="0.1"` camelCase against INTERFACES' prose list {version, commit, build type, checksums, provenance, min macOS}; P2 `checksums[]` entries `{path, sha256, bytes}` with repository-relative paths and a documented ban on weight paths (enforced locally by the validator; JSON Schema alone cannot express the negative pattern); P3 a `signing{developerID, notarized, identity}` object whose booleans must both be false unless `buildType=notarized`; P4 additive `extensions` object (the example uses `extensions.example=true` with all-zero placeholder checksums so no illustrative document can be mistaken for a real candidate). `additionalProperties:false` is proposed with `extensions` as the sanctioned additive space.
- **License inventory honesty:** only the project MIT license is VERIFIED-IN-REPO (read from `LICENSE`). Direct-dependency SPDX licenses are CANDIDATE-UNVERIFIED and all 24 transitive `uv.lock` entries are UNVERIFIED, because this slice forbade downloads/metadata fetches. SwiftPM has no external dependencies (verified in `Package.swift`).
## Implemented functionality
Audit of the documented path at `ba09952` (full table in `docs/RELEASE-READINESS.md`):

| Step | Portable? | Evidence |
|---|---|---|
| `scripts/setup.sh` full | macOS arm64 only | Darwin+arm64 gate (`setup.sh:25-28`), `uv sync --python 3.11 --locked` + converter group; `pyproject.toml:28` environments marker restricts resolution to darwin/arm64 |
| `scripts/setup.sh --direct` | macOS arm64 only | `--no-group converter`; misses torch/transformers/coremltools the suite imports |
| `scripts/setup.sh --check` | Precondition only | No install, but requires existing `.venv/bin/python` with worker imports (`setup.sh:39-45`) |
| `scripts/test.sh` | macOS arm64 runner | `HF_HUB_OFFLINE=1`; unittest discovery → synthetic fixtures (only if torch+transformers import) → `scripts/dev-swift test`; 2 Swift tests skip without `BRIDGE_TEST_SNAPSHOT`/`BRIDGE_OFFLINE_MODEL` (MASTER-STATUS baseline records exactly those 2 skips) |
| `scripts/build-app.sh` | macOS arm64 smoke only | Release build + `codesign --force --sign -` ad hoc + strict verify (`build-app.sh:22-23`); no Developer ID, no notarization |
| `scripts/ane-probe.py` / `vit-policy-check.py` / Instruments | Owner Mac only | Require a validated local `.mlpackage` + NPZ inputs/expected and an interactive Instruments attach; script itself records `ane_evidence='unverified'` (`ane-probe.py:63`) |

New functionality (definitions + local validation demonstrated; GitHub execution pending):
- `.github/workflows/ci.yml` — `pull_request` + push to `main`/`integration`; jobs `portable-static` (Linux), `portable-python-swift` (macOS arm64: documented setup + documented offline test composition), `bundle-smoke` (macOS arm64 ad-hoc build, verified, discarded). Offline Hub env in every job; no uploads, no publishing, no credentials.
- `.github/workflows/hardware.yml` — manual dispatch only, acknowledgement-gated; `report-only` (default) and runner-local-fixture `ane-probe` modes; uploads only the JSON evidence record, never packages/inputs.
- `.github/ISSUE_TEMPLATE/bug_report.md`, `model_compatibility.md`, `feature_request.md` and `.github/pull_request_template.md` — aligned with `CONTRIBUTING.md`: chip/memory, macOS, exact app commit, Python/Core ML Tools versions, model ID + exact revision, input shapes, requested policy vs verified hardware (separate fields), observed/predicted/target labeling, and an explicit ban on attaching weights/private data/raw traces/secrets.
- `docs/THIRD-PARTY-LICENSES.md` — MIT verified in-repo; 10 direct deps with locked versions and CANDIDATE-UNVERIFIED licenses; 24 transitive `uv.lock` packages UNVERIFIED; SwiftPM: none; weights keep their own licenses; packaging note that `build-app.sh` bundles project Python source + `LICENSE` only, not `.venv` packages.
- `docs/agents/release-manifest.schema.json` + `release-manifest.example.json` — v0.1 schema per INTERFACES fields; example commit `ba09952…`, `buildType:"adhoc"`, `developerID:false`, `notarized:false`, `minimumMacOS:"14.0"`, placeholder all-zero checksum explicitly marked illustrative.
- `scripts/ci/validate-distribution.py` (justified new helper) — stdlib-only local checker: YAML syntax via PyYAML if present else Ruby YAML else BLOCKED; trigger separation (hardware workflow has no pull-request trigger); forbidden-pattern scan (credentials, weight-download calls, publishing/notarization terms); template completeness; ReleaseManifest subset validation (full `jsonschema` only if that optional package imports cleanly); license-inventory seed; Python AST syntax; `bash -n` on documented scripts without executing them.
- `docs/RELEASE-READINESS.md` (worktree copy) — gate table updated with CI definitions, portable-vs-hardware audit, ReleaseManifest/license pointers, and BLOCKED gates stated plainly.
## Files modified
- `.github/workflows/ci.yml` (new) — portable CI (static Linux + macOS Python/Swift + bundle smoke).
- `.github/workflows/hardware.yml` (new) — manual-only hardware workflow (never blocks PRs, downloads nothing).
- `.github/ISSUE_TEMPLATE/bug_report.md` (new), `.github/ISSUE_TEMPLATE/model_compatibility.md` (new), `.github/ISSUE_TEMPLATE/feature_request.md` (new), `.github/pull_request_template.md` (new).
- `docs/THIRD-PARTY-LICENSES.md` (new) — license inventory (unverified entries labeled).
- `docs/agents/release-manifest.schema.json` (new), `docs/agents/release-manifest.example.json` (new) — ReleaseManifest v0.1 schema + ad-hoc example.
- `scripts/ci/validate-distribution.py` (new) — justified local validation helper (stdlib only, executes nothing it checks).
- `docs/RELEASE-READINESS.md` (modified, worktree copy only) — CI/audit/blocked-gate sections.
- `docs/agents/AGENT-12.md` (this file).
- Not modified: `docs/INTERFACES.md`, `docs/MASTER-STATUS.md`, `scripts/setup.sh`, `scripts/test.sh`, `scripts/build-app.sh`, all other agents' files. No `.venv*`, `Models/`, `dist/`, `.build/` touched; no weights/traces committed.
## Public interfaces
- Workflows: `CI (portable)` on pull_request/push(main,integration) with jobs `portable-static`, `portable-python-swift`, `bundle-smoke`; `Hardware (manual only, does not block PRs)` on `workflow_dispatch` with inputs `mode`, `mlpackage_path`, `inputs_path`, `expected_path`, `revision`, `component`, `acknowledge_runner_not_owner_hardware`.
- `ReleaseManifest` v0.1 (proposal P1–P4 above): required `{schemaVersion:"0.1", version(semver), commit(40-hex), buildType(unsigned|adhoc|notarized), checksums[{path,sha256,bytes}], provenance{repository,...}, minimumMacOS}`; optional `signing{developerID,notarized,identity?}`, `extensions{}`.
- Local validator: `python3 scripts/ci/validate-distribution.py`, exit 0 pass / 1 fail / 2 YAML-parser BLOCKED.
- Templates under `.github/ISSUE_TEMPLATE/` + `.github/pull_request_template.md`; inventory at `docs/THIRD-PARTY-LICENSES.md`.
## Dependencies on other agents
- Hermes: ratify ReleaseManifest proposals P1–P4 in `docs/INTERFACES.md`; push/PR to trigger the first real CI run; enable branch protection requiring the portable jobs; own any `SECURITY.md` private-reporting path (not in this slice's owned paths — templates deliberately do not invent one); run the serialized Swift baseline if workflow changes ever touch test semantics.
- Agent 09 (telemetry/ANE): owns trace correlation behind any future Verified hardware claim; this slice's hardware workflow can at most produce runner-local Planned/unverified records.
- Agent 11 (app/library): owns the in-app surfaces (blocked visibility, statuses) that model-compatibility reports will reference; no schema changes made here.
- Owner: signing/notarization decision and spend, clean-machine window, license-metadata verification window, any real-checkpoint fixtures. All are escalations, none attempted.
## Tests executed
No `swift build`, no `scripts/test.sh`, no `scripts/setup.sh`, no downloads (brief constraints). Exact local commands from the worktree root:

```
cd "${COREML_WORKSPACE}/worktrees/agent-12-distribution"
python3 scripts/ci/validate-distribution.py
python3 -m json.tool docs/agents/release-manifest.schema.json > /dev/null
python3 -m json.tool docs/agents/release-manifest.example.json > /dev/null
bash -n scripts/setup.sh; bash -n scripts/build-app.sh; bash -n scripts/test.sh; bash -n scripts/dev-swift
python3 -m pip list 2>/dev/null | grep -i yaml
```

Observed: validator **exit 0, 98 PASS checks, 0 FAIL, 0 BLOCKED** — including YAML syntax valid for both workflows via locally available PyYAML 6.0.4 (`python3 -m pip list` shows PyYAML 6.0.4), trigger separation, forbidden-pattern absence, template completeness, ReleaseManifest subset checks, license-seed presence, Python AST parse of 40 files, and `bash -n` on all four documented scripts. Both JSON files parse (`SCHEMA_JSON_OK`/`EXAMPLE_JSON_OK` equivalents, exit 0); `bash -n` batch exit 0. One deliberate SKIP line: full JSON-Schema validation via the optional `jsonschema` package — that package is installed in this environment but fails to import (broken native `rpds` dependency), so the validator reports SKIP and relies on its documented subset checks; Hermes' serialized window can re-run with a working `jsonschema` or validate in CI's locked `.venv` step (same SKIP logic applies there if absent). The validator was run twice (before and after the RELEASE-READINESS edit) with identical results.
Actual GitHub Actions execution: **not run** — definitions only, pending push/PR by Hermes/owner (recorded BLOCKED below, not claimed).
## Measured results
- Observed (local, this slice): `validate-distribution.py` exit 0 with 98 PASS / 0 FAIL; JSON parse OK; `bash -n` OK; PyYAML 6.0.4 present locally. Code-reading observations only for `setup.sh`/`test.sh`/`build-app.sh` gates cited above (no execution).
- Predicted: none. No latency, ANE, conversion, or CI-duration prediction is made; runner labels (`macos-14`) and action major tags (`actions/checkout@v4`, `actions/setup-python@v5`, `actions/upload-artifact@v4`) are definitions Hermes should confirm at first run.
- Target: portable checks required for merge + manual hardware workflow + templates + license inventory + ReleaseManifest schema/example (brief slice 1–3) — definitions delivered and locally validated; GitHub-run, clean-machine, and real-candidate targets remain BLOCKED (below).
- Hardware evidence: none attempted and none claimed. No Core ML conversion, execution, fallback runtime, ANE probe, or Instruments trace was run. Levels Available…Beneficial: not applicable / not claimed; any future hosted-runner output is at most runner-local and unverified for owner hardware.
## Acceptance criteria
The brief references "the 13 handoff criteria"; their full text is not present in this worktree, so the 13 below are enumerated from the brief's slice 1–3 plus `docs/RELEASE-READINESS.md` gates — Hermes to confirm numbering against the handoff. Checked only where individually demonstrated in this slice:
- [x] 1. Worktree/branch/HEAD verified (`feature/12-distribution` @ `ba09952d4b6604fcad6c42687cb288ed437138a8`), clean before start, work only there.
- [x] 2. Documented build/test path audited (`setup.sh` modes, `build-app.sh` ad-hoc signing, `test.sh` Python+fixtures+Swift composition); portable vs hardware-dependent recorded in `docs/RELEASE-READINESS.md` and above.
- [x] 3. Portable CI definitions on pull_request/push mirror documented commands (offline Python + Swift test on macOS arm64 runner; Linux static checks), no credentials, no artifact publishing. (GitHub execution itself is BLOCKED — see criterion 11 note.)
- [x] 4. No workflow downloads model weights (`HF_HUB_OFFLINE=1` everywhere; checkpoint-gated Swift tests stay skipped; weight-download patterns absent per validator).
- [x] 5. Hardware checks isolated in a separate manually-dispatched workflow that never blocks PRs, labeled runner-local/not-owner-hardware, downloads nothing, reports BLOCKED without runner-local fixtures.
- [x] 6. Issue templates (bug + model compatibility) capture chip/OS/exact commit, exact model revision, policy vs verified hardware as separate fields, and ban weights/private data/raw traces.
- [x] 7. PR template captures exact test commands + counts, observed/predicted/target separation, conversion/validation/execution/hardware independence, and dependency/license impact.
- [x] 8. Third-party license inventory seeded from `LICENSE` + direct `pyproject.toml` deps + `uv.lock` transitives + SwiftPM (none), with every unverified entry labeled.
- [x] 9. ReleaseManifest v0.1 schema + one example under `docs/agents/`, example clearly `adhoc` (not Developer ID, not notarized), placeholder checksums marked illustrative.
- [x] 10. YAML validated locally with an available parser (PyYAML 6.0.4): both workflows parse, validator exit 0, exact commands/results recorded above.
- [ ] 11. First real GitHub CI run passes on a push/PR — BLOCKED pending push/PR by Hermes/owner; definitions are locally validated only, and branch protection requiring them is a Hermes/owner settings change outside owned paths.
- [ ] 12. Clean-machine install demonstrated (fresh Mac without this checkout's `.venv`/`Models/`/caches) — BLOCKED, needs owner/Hermes window on a separate Mac; not attempted (no downloads/builds permitted this slice).
- [ ] 13. Real reproducible release candidate produced (real ReleaseManifest with recomputed checksums, signed/notarized per owner decision) — BLOCKED: only an ad-hoc example manifest exists; Developer ID/notarization is an owner escalation (paid/account action) and was not attempted.
## Known limitations
- `macos-14` runner label and action major-version tags are mainstream GitHub definitions but were not list-verified against the live runner fleet in this offline slice; Hermes should confirm at first run (a label retirement would need a one-line Hermes patch).
- No CI caching is configured (deliberate v0.1 simplicity/auditability); first runs will be slow (full `uv sync` incl. torch, debug+release Swift builds). Add caching only with a Hermes spec.
- `portable-static` installs PyYAML from PyPI (version pinned to `uv.lock`); that is a package-index download, consistent with documented setup, but it means the static job is not fully offline — it is weight-free. The validator's YAML check degrades to Ruby, then BLOCKED/exit 2, if no parser exists.
- Full JSON-Schema validation of the example was skipped locally (broken optional `jsonschema` install; see Tests executed). Subset checks cover required fields, enum, patterns, and path rules, but not every JSON-Schema keyword.
- License candidates (direct deps) and all transitive entries remain unverified until package metadata is checked in an approved window; native libraries bundled inside wheels (e.g. soundfile) need explicit confirmation.
- The hardware workflow cannot produce Verified ANE evidence on a hosted runner under any input; even `ane-probe` mode records `ane_evidence='unverified'` by the script's own design without a local Instruments attach.
- Templates cannot enforce redaction; they instruct it. A private security-reporting path (`SECURITY.md`) is Roadmap P3 work outside this slice's owned paths and is not claimed.
## Blockers
- GitHub execution + branch protection: BLOCKED pending Hermes/owner push/PR and repository-settings change.
- Clean-machine install: BLOCKED pending owner/Hermes window on a separate Mac.
- Real release candidate, Developer ID signing, notarization, publishing: BLOCKED pending owner authorization (paid/account escalation); only the ad-hoc local build type exists today.
- License verification pass: BLOCKED pending an owner/Hermes-approved metadata-check window (downloads were forbidden this slice).
- ReleaseManifest P1–P4 ratification: pending Hermes (`docs/INTERFACES.md` not edited by Agent 12).
## Remaining work
- Hermes: push/PR, confirm `macos-14` label + action tags at first run, enable required checks, ratify P1–P4, decide caching and any `SECURITY.md` path.
- Owner/Hermes window: verify every CANDIDATE-UNVERIFIED/UNVERIFIED license in `docs/THIRD-PARTY-LICENSES.md` from package metadata; run clean-machine install + documented smoke; recompute a real ReleaseManifest (real version, checksums, provenance) for a candidate; decide signing/notarization.
- Agent 09/Hermes: if Verified ANE evidence is ever wanted from automation, spec a self-hosted owner-Mac runner (separate Hermes patch; not assumed here) — hosted manual dispatch must keep reporting BLOCKED for that claim.
- Future distribution slices (Roadmap P3): migration/update procedure, minimum-hardware matrix beyond macOS 14, Gatekeeper guidance for ad-hoc builds, signed/notarized pipeline — each needs its own Hermes spec and owner approvals where applicable.
## Reproduction instructions
From a clean worktree at the branch tip (no network, no downloads, no Swift build):

```
cd "${COREML_WORKSPACE}/worktrees/agent-12-distribution"
python3 scripts/ci/validate-distribution.py
python3 -m json.tool docs/agents/release-manifest.schema.json > /dev/null && echo SCHEMA_JSON_OK
python3 -m json.tool docs/agents/release-manifest.example.json > /dev/null && echo EXAMPLE_JSON_OK
bash -n scripts/setup.sh; bash -n scripts/build-app.sh; bash -n scripts/test.sh; bash -n scripts/dev-swift; echo $?
git status --short
```

Expected: validator exit 0 (98 PASS, one SKIP line for optional full JSON-Schema validation if `jsonschema` is absent/broken), JSON OK, `bash -n` exit 0, status listing only the owned paths in Files modified. Requires any Python 3.11+ with PyYAML (or system Ruby) for the YAML step; without either, the validator exits 2 BLOCKED by design. Does **not** reproduce a GitHub run, a clean-machine install, or a release candidate — all three remain BLOCKED above.
## Commit hashes
- Base: `ba09952d4b6604fcad6c42687cb288ed437138a8` (integration tip at dispatch).
- Agent-12 tip: the commit on `feature/12-distribution` containing this file — full hash is returned in the agent handoff summary and verifiable with `git rev-parse HEAD` in the worktree (self-reference avoided).
