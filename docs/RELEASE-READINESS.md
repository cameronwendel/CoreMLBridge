# CoreMLBridge — Release Readiness

Agent 12 owns; Hermes gates. No official release, signing, or
notarization without owner authorization (paid/developer-account actions
are escalations).

| Gate | Required | Status |
|---|---|---|
| v0.1 Alpha | Reproducible build, baseline tests, documented limitations | Build documented (setup.sh/build-app.sh, ad hoc); Hermes recorded a serialized `./scripts/test.sh` pass at `d4e758b` (Python 175 OK; Swift 37 executed, 0 failures, 2 environment-gated skips) in MASTER-STATUS — Agent 12 did not re-run it; limitations in KNOWN-LIMITATIONS.md |
| v0.2 Alpha | Generalized ingestion/graph/strategies/fallback | Phase 1 |
| v0.3 Alpha | ANE optimization + verified execution + compression safeguards | Phase 2 |
| v0.4 Alpha | Stateful inference, persistent runtimes | Phase 2/3 |
| v0.5 Beta | Evaluated adaptive execution + compatibility corpus | Phase 3 |
| v0.9 RC | Clean-machine install, packaging, stability, docs | Phase 4 — **BLOCKED**: no clean-machine install has been demonstrated (needs a separate Mac / owner-Hermes window) |
| v1.0 | Independently verified claims | Do not claim universal compatibility unless evidence supports it |

Build types must be labeled distinctly: unsigned / ad hoc signed /
notarized. Current dist build: ad hoc only.

## CI definitions (Agent 12 slice, `ba09952` base)

[Run 52625473280](https://github.com/cameronwendel/CoreMLBridge/actions/runs/52625473280) passed Linux static checks and the hosted macOS test suite. The Swift 6.3.3 release optimizer crashed in compute-plan traversal. The follow-up separates the traversal from asynchronous loading. The separate bundle job in [run 52658803585](https://github.com/cameronwendel/CoreMLBridge/actions/runs/52658803585) was cancelled after 15 minutes waiting for a runner. Bundle checks and tests now run on one macOS host. The [subsequent retry](https://github.com/cameronwendel/CoreMLBridge/actions/runs/52661501712/attempts/2) linked the release executable under Swift 6.3.3, then failed during the arm64 check because this version of `lipo` expects the binary before `-verify_arch`. Both packaging scripts now use that argument order. Check the latest run before releasing.

For a local distribution check, run `python3.11 scripts/ci/package-local.py` from a clean checkout. It builds a versioned ZIP, extracts it, compares the files, verifies its ad hoc signature and arm64 slice, and records a SHA-256 manifest in `dist/`. It publishes nothing.

| Workflow | Trigger | What it runs | Blocking policy |
|---|---|---|---|
| `.github/workflows/ci.yml` — `portable-static` | pull request / push to `main`, `integration` | Linux: `scripts/ci/validate-distribution.py` with PyYAML pinned from `uv.lock`, plus `bash -n` on documented scripts (syntax only, never executed) | Required for merge once Hermes/owner enables branch protection |
| `.github/workflows/ci.yml` — `portable-python-swift` | same | One macOS arm64 runner (`macos-26`) builds the ad hoc bundle, verifies the signature and plist, checks for included weights, exercises the installer with an empty support directory, then runs `./scripts/setup.sh` and `./scripts/test.sh` with Hub access disabled | Required for merge once branch protection is enabled |
| `.github/workflows/hardware.yml` | **manual dispatch only** (`workflow_dispatch`) | Runner environment report, or `scripts/ane-probe.py` against runner-local fixtures only | **Never blocks pull requests**; results are runner-local evidence, not owner-hardware proof |

No workflow downloads model weights, uses credentials, signs with a
Developer ID, notarizes, or publishes a release. The documented setup
downloads PyPI packages only (`uv sync --locked`); `HF_HUB_OFFLINE=1`
is set in every job, and the Swift tests requiring local checkpoints
(`BRIDGE_TEST_SNAPSHOT`, `BRIDGE_OFFLINE_MODEL`, `BRIDGE_TEST_GPT_DIR` and `BRIDGE_TEST_DECODERS`) stay
skipped-by-design in CI.

## Portable vs hardware-dependent path (audit at `ba09952`)

| Step | Portable in CI? | Notes |
|---|---|---|
| `scripts/setup.sh` (full) | macOS arm64 runner only | Hard-gates Darwin+arm64 and `uv`; `uv sync --python 3.11 --locked` with the `converter` group (torch, transformers, coremltools). `pyproject.toml`/`uv.lock` only resolve for darwin/arm64, so a Linux full-suite job is not honest today. |
| `scripts/setup.sh --direct` | macOS arm64 runner only | Same gates, `--no-group converter`: NumPy/tokenizer path only. Several Python tests import torch directly, so `--direct` is **not** the full documented test path. |
| `scripts/setup.sh --check` | No (precondition only) | Installs nothing, but still requires an existing `.venv/bin/python` with the worker imports present. Useful as an environment probe, not a CI setup. |
| `scripts/test.sh` | macOS arm64 runner | Offline by construction (`HF_HUB_OFFLINE=1`): Python unittest discovery, synthetic tiny-model fixtures only when torch+transformers import, then `scripts/dev-swift test`. The 2 checkpoint-gated Swift tests skip unless the env vars above point at local files. |
| `scripts/build-app.sh` | macOS arm64 runner (smoke only) | Release Swift build, bundle staging, `codesign --force --sign -` (ad hoc), strict verify. Produces a local `dist/` build; CI must discard it, never publish it. |
| `scripts/ane-probe.py`, `scripts/vit-policy-check.py`, Instruments traces | **No — owner Mac only** | Need a validated local `.mlpackage` + NPZ inputs/expected and an interactive Instruments attach (ANE-VERIFICATION.md). A hosted runner cannot verify owner ANE execution; at most it reports Planned/unverified. |

## ReleaseManifest (v0.1 proposal)

- Schema: `docs/agents/release-manifest.schema.json`
- Example: `docs/agents/release-manifest.example.json` — explicitly
  marked `extensions.example=true` with placeholder (all-zero) checksum
  values that must be recomputed for any real candidate.
- The example's `buildType` is **`adhoc`** (`codesign --sign -`, the
  current `scripts/build-app.sh` behavior): not Developer ID, not
  notarized. `signing.developerID=false`, `signing.notarized=false`.
- Fields follow `docs/INTERFACES.md`: version (semver), commit (40-hex),
  build type, checksums, provenance, minimum macOS (14.0, matching
  `Package.swift`). Schema changes need Hermes ratification.

## Licenses

See `docs/THIRD-PARTY-LICENSES.md`. Project code is MIT
(VERIFIED-IN-REPO from `LICENSE`); SwiftPM has no external dependencies;
every Python license entry is CANDIDATE-UNVERIFIED or UNVERIFIED pending
a metadata check in an owner/Hermes window. Model weights keep their
own licenses and are never redistributed here.

## Blocked gates (honest status)

- **Clean-machine install: BLOCKED.** No separate-Mac install/run has
  been demonstrated; needs an owner/Hermes window on a machine without
  this checkout's `.venv`, `Models/`, or caches.
- **Real reproducible release candidate: BLOCKED.** Needs the
  clean-machine pass, a real (non-placeholder) ReleaseManifest with
  recomputed checksums, and an owner decision on signing. Developer ID
  signing/notarization is an owner escalation (paid/account action) and
  was not attempted.
- **First GitHub CI run: BLOCKED pending push/PR** by Hermes/owner.
- **Branch protection requiring the portable checks: BLOCKED pending
  Hermes/owner repository settings** (this slice defines checks; it
  cannot change settings).
