# CoreMLBridge — Master Status

Acceptance requires demonstrated functionality, independently reproducible results and integration into the app. The historical plans below describe previous work assignments. See [current domain checks](wave6/DOMAIN-CHECKS.md) and [deployment checks](wave6/DEPLOYMENT.md) for current coverage.

## Current integration status

The December 30 M1 run passed 521 tests without skips. A separate app test then verified the same formatted Qwen2.5 Instruct question on the source, original Core ML, cache and layout paths. The [practical checks](wave6/PRACTICAL.md) distinguish output agreement from task accuracy.

The December 29 M1 run at `58fea8b` passed 410 Python, 49 BridgeKit and 36 app tests together, with no skips. The app imported and ran 14 generated text families, including a vocabulary-only DistilBERT snapshot and a single-group Falcon H1. The earlier live UI check used `4be27ca`. The signed bundle installed its managed Python environment from Settings. A local 128-token MiniLM import produced a 384-dimensional embedding. Its CPU + Neural Engine policy planned 167 CPU operations and zero Neural Engine operations. It does not demonstrate physical acceleration.

Granite 4.0 H-350M and MiniIndo 1B passed short-context CPU inference through the application with their source and Core ML paths locked separately. These results cover specific checkpoints and inputs. They do not establish universal compatibility.

The [pretrained coverage matrix](wave6/PRETRAINED.csv) records a successful Core ML comparison for each of 41 attempted checkpoints after fixes and retries. These include 17 of the 40 proposed checkpoints and 24 additional models. See the [December 30 retrieval and generation checks](wave6/PRACTICAL.md) for per-task evidence. The other 23 proposed checkpoints remain untested. Falcon H1 initially ran through the source alternative. The packaged worker at `a46def3` subsequently converted the same revision and matched all 12 generated tokens. See the [method and limits](wave6/VALIDATION.md).

All 12 feature branches have reviewed work merged on `integration`.
**12 IN PROGRESS, 0 ACCEPTED.** The R-04 baseline is `477ff36` and
its trace reconciliation is `ea745b0`. The Agent 08 follow-up addresses
failure feedback, exploration ordering and known text batch sizes.
Release, live hardware attribution and real-checkpoint gates remain open.

The [December 29 integration checks](wave6/VALIDATION.md) exercised the
Wave 6A success and fallback paths. The app tests passed together. Live
trace capture now covers text ML Programs and the shared component
exporter. PS-1 through PS-6 have implementation and regression coverage.
The remaining worker lifetime limits are recorded with the test results.

## Historical post-R-04 verification

At code revision `b97b5e4`, the adaptive Python suite passed 28 tests.
The synthetic evaluation reproduced the results in PERFORMANCE.md. The
combined Swift runner stalled and was interrupted. BridgeKit completed
33 tests with one skip. Running AppTests directly with the local nine-family
fixtures completed 16 tests with one skip. Across both bundles, 47 passed,
two optional MiniLM checks skipped and zero failed. That run did not resolve the stall. The 307-test Python baseline belongs to `477ff36`.

## Historical intake baseline

- Repository: `CoreMLBridge`
- Remote: `https://github.com/cameronwendel/CoreMLBridge.git`
- Branch at inspection: `main`, clean working tree
- HEAD verified by `git rev-parse HEAD`:
  `2e74a43130a1f3ef8798c0db231c8f43bf16db45` — matches handoff `2e74a43`
- License: MIT (`LICENSE` present)
- Host: Apple M1, 16 GiB, macOS 27.4 (26D5036l), Xcode 27.3, Swift 6.4.4
- Free disk at inspection: ~53 GiB of 460 GiB (88% used) — conserve space;
  no large downloads without owner approval.
- Existing docs read: README.md, ROADMAP.md, COMPATIBILITY-PLAN.md,
  VALIDATION.md, ANE-VERIFICATION.md, CONTRIBUTING.md
- Existing local evidence: `.build/ane-trace.9mERKH/` (gitignored, local
  only: cpu/cpu-ane traces + JSON, vit-check-* results). Never commit.
- Local model present (gitignored): `Models/all-MiniLM-L6-v2-embedding-128-35cdf798/`
- Prebuilt app present (gitignored): `dist/CoreMLBridge.app`

## Baseline test status

Documented in VALIDATION.md (2026-12-28): offline Python suite 39 tests
passed; Swift run 24 tests passed, optional MiniLM source test skipped.
Hermes re-verification this session: serialized `./scripts/test.sh` at
`d4e758b` passed exit 0 — Python **175 tests OK**; Swift **37 tests
executed** (BridgeKitTests 26 + AppTests 11), **0 failures, 2 skipped**
(`testRealMiniLM` needs `BRIDGE_TEST_SNAPSHOT`; `testExistingOfflinePackage`
needs the optional offline model). VALIDATION.md's "24 passed + 1 skipped"
is therefore stale (V3 reconciled as a documentation count error, not
missing tests). Do not cite 39/24 as current totals.

Independently re-run by Hermes this session (narrow suites only):
Agent 01 `test_ingest` 30 OK exit 0 (`6506b51`); Agent 02 `test_graph`
7 OK + `test_graph_capture` 12 OK exit 0 (`6878f59`); Agent 10
`test_validation_harness` 19 OK exit 0 (`fea3239`); Agent 03
`test_convert` 33 OK exit 0 (`c5b9d28`); Agent 05 `test_runtime` 35 OK
exit 0 (`0be9eaa`). Agents 01/02/10 merged at `8d75846`; Agents 03/05
merged at `276ab04`. Hermes then re-ran integrated Python offline
discovery at `276ab04`: **175 tests OK** (33.945s). Agent 10's independent
verdict on Agent 01: RECOMMEND ACCEPT (conditional, guardrails adopted as
R1–R4 above). Slice merges are not domain ACCEPTED verdicts: all domains
remain IN PROGRESS until wired, real-checkpoint, and full-suite gates
pass. The full serialized `./scripts/test.sh` baseline has now been
re-run (see above); V3 is reconciled as stale documentation.

Lead-owned patches: P-03a LANDED (`35cf2e4`, X1 explicit blocked status +
paired Python/Swift regressions); P-03b (registry binding into
`pipeline.py`), P-03c (optional graph persistence), and P-05-A…D
(worker/Swift runtime integration specs) remain pending — do not describe
them as shipped until Hermes lands and re-verifies them. Agents 11
(`2b7e88f`) and 12 (`00b887d`, CI definitions UNVERIFIED on GitHub) are
merged as slices; domains remain IN PROGRESS. Full serialized baseline at
`477ff36` (after Agents 07/09/04/06/08 merged): Python 307 OK; Swift 45
executed, 0 failures, 2 skipped. All 12 domains have reviewed slices
merged; none is ACCEPTED (see R-04 in INTERFACES.md).

## Evidence discipline (applies to every agent)

Hardware classifications stay separate and never conflate:
Available / Compatible / Requested / Planned / Verified / Beneficial.
Current ANE status for the M1 ViT experiment: Planned (54/56 ops preferred
ANE in authorized compute plan), runtime attribution UNVERIFIED.
Fallback execution (PyTorch/MLX/etc.) never counts as Core ML conversion.
Successful .mlpackage export != validated conversion. Observed
measurements are reported separately from estimates/predictions/targets.

## Phases

| Phase | Scope | Gate |
|---|---|---|
| 0 | Baseline, audit, freeze contracts, worktrees | This document + INTERFACES.md v0.1 committed on `integration` |
| 1 | Agents 01,02,03,05,10 — generalized foundation | Validated conversion+execution on text/vision/audio/multimodal fixtures, fallback for unsupported |
| 2 | Agents 04,06,07,09 — hardware/architecture optimization | 1 verified physical ANE execution; validated optimization benefit |
| 3 | Agents 08,09,10 — adaptive intelligence | Held-out eval: less benchmarking, competitive selection, 0 promotions of failed configs |
| 4 | Agents 11,12,10 — public release readiness | Ordinary user installs, imports, runs without Terminal |

Agents 11 and 12 start in Phase 0/1, not Phase 4.

## Agent assignments

See `docs/agents/AGENT-*.md` (one per agent, mandated format) and
INTERFACES.md for contract ownership. Work happens only in the agent's
own worktree/branch. Shared contracts and this file are Hermes-owned.

| Agent | Domain | Pri | Branch |
|---|---|---|---|
| 01 | Universal model ingestion | P0 | feature/01-model-ingestion |
| 02 | Computational graph / IR | P0 | feature/02-graph-ir |
| 03 | Generalized Core ML compiler | P0 | feature/03-coreml-compiler |
| 04 | Neural Engine optimization | P0 | feature/04-ane-optimization |
| 05 | Hybrid execution / fallback runtimes | P0 | feature/05-runtime |
| 06 | Modern model architectures | P1 | feature/06-architectures |
| 07 | Quantization / numerical optimization | P1 | feature/07-quantization |
| 08 | Adaptive intelligence / scheduling | P1 | feature/08-adaptive-engine |
| 09 | Hardware telemetry / benchmarking | P1 | feature/09-telemetry |
| 10 | Independent validation / compatibility | P0 | feature/10-validation |
| 11 | Application experience / model management | P1 | feature/11-macos-app |
| 12 | Open-source distribution / infrastructure | P1 | feature/12-distribution |

Status per agent lives in its own status file. "READY FOR REVIEW" is an
agent claim; ACCEPTED is Hermes' verdict after independent re-run
(serialized builds/benchmarks on this M1 Air).

## Resource locks (M1 Air, fanless)

Concurrent: source edits + docs/research (12). Serialized by Hermes:
Swift builds (1), large conversions (1), hardware benchmarks (1),
Instruments recordings (1), large downloads (1, owner-approved only).
Lightweight unit tests max 3 concurrent. Agents must NOT run
`swift build`, `scripts/test.sh`, or benchmarks unprompted — request a
window from Hermes or run only the narrow Python test named in the brief.

## Escalations requiring owner approval

Paid services, new model downloads, destructive changes to user data,
license changes, external transmission of user information, hardware
purchases, Developer ID / notarization spend, official releases.

## Open decisions and verification

- The initial four-checkpoint run was extended with DistilGPT2 and Mamba-130M.
  See [the follow-up results](wave6/DEPLOYMENT.md).
- Physical ANE verification needs a fresh recording with a clean CPU control.
- Direct exporter graph capture remains open. Selected ML Programs now support
  executable projection rewrites. Selected decoders support explicit KV tensors.
- Decide on new loader dependencies and ONNX installation separately.
- Actions are pinned. Hosted CI and clean-machine distribution still need
  independent verification before release.
