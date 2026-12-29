# Agent 10 — Independent Validation and Compatibility Engineering
## Status
READY FOR REVIEW — agent claim only; Hermes retains final ACCEPTED. Baseline 39-Python / 24-Swift suites are UNVERIFIED this session (see Blockers; a serialized Hermes window is requested).
## Assigned objective
Independent Validation and Compatibility Engineering (P0). Primary contract(s): ValidationResult, CompatibilityReport. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1. Brief slice: (1) claim-by-claim audit of README.md / ROADMAP.md / VALIDATION.md vs code with discrepancy severity; (2) draft >=40-row metadata-only corpus manifest (text generation 10, embeddings/classification 8, vision 6, audio 5, multimodal 5, hybrid/MoE/state-space 6; held-out marked; unknown sizes labeled estimates; `approval=no` every row; stress cases MiniLM, Granite 4.0 H Tiny, Google ViT, Whisper Tiny, Qwen3.5-0.8B); (3) validation harness skeleton requiring pre-registered tolerance, exact pinned revision, independently generated source outputs, failure-injection plan, synthetic positive + negative tests. Additional assignment: independently review Agent 01 candidate commit `6506b51e05424f8672e3c7c4f300f7a76def3ba6` (read-only worktree, re-run its narrow test, diff scope, proposals P1–P4 vs INTERFACES.md/Swift `Model.swift`, mock-vs-real gaps, recommend-accept/reject verdict recorded here).

Worktree verified before start: `${COREML_WORKSPACE}/worktrees/agent-10-validation`, branch `feature/10-validation` @ `e83e60c54754c9b76636f0c47c96ecfa58607ca8`, clean status. No product code changed, no downloads, no swift build, no `scripts/test.sh`.
## Architecture decisions
- Severity scale used in the audit: **Critical** = false coverage or unsafe claim already reachable by users; **Major** = materially overstates validation/coverage or unsafe if integrated as-is; **Moderate** = evidence-scope/count mismatch that changes what a reader may conclude; **Minor** = proxy metric, terminology, or label imprecision; **OK** = code corroborates the claim as written.
- Denominator rule (INTERFACES.md CompatibilityReport): failed, blocked, and untested rows stay in every denominator; synthetic-fixture results and real-checkpoint results are aggregated in separate sections and never merged.
- Corpus is metadata-only by construction: no Hub calls were made to draft it. Every row is `approval=no`, revision `TO_PIN_AT_APPROVAL`, license `verify_before_approval`; sizes carry `size_status=estimate*` plus a stated basis. Repo existence, exact params, config details, and licenses must be verified at pinning time before owner approval — the manifest does not assert them as checked facts.
- Harness skeleton lives in the owned test file only (no product module invented). It encodes pass/fail/blocked semantics as pure functions over synthetic fixtures; a real runner may be wired later only behind owner-approved pinned rows.
- Agent 01 review was read-only: tests re-run with `PYTHONDONTWRITEBYTECODE=1` in its worktree; `git status` verified clean after the run.
## Implemented functionality
### 1. Claim-by-claim audit (README / ROADMAP / VALIDATION vs code)

#### README.md
| # | Claim (paraphrased, section) | Code evidence | Verdict |
|---|---|---|---|
| R1 | Early-stage/experimental; no universal conversion or hardware guarantee | Corroborated by hard limits in code: safetensors-only `Source.weights()` (`Python/bridge/source.py:80`), full-attention-only decoder validation (`decoders.py:50`), rejection of custom code/quantized/adapters | OK |
| R2 | Build needs macOS 14+, Swift 5.10+, uv; ad hoc signed, no notarization | `Package.swift` swift-tools 5.10 + macOS 14; build not re-run this session | OK (code-consistent; build runtime unverified) |
| R3 | Full setup vs `--direct` lightweight setup; `--check` installs/downloads nothing | `pyproject.toml` converter group (coremltools 9.0, torch 2.5.1, transformers 4.57.3); `scripts/setup.sh` `--direct` adds `--no-group converter`, `--check` skips sync | OK |
| R4 | Hub imports resolve branch/tag to a commit; approve pinned revision + file list before fetching weights; no repo code execution | `source.py:56` requires 40-hex sha; `pipeline.py:60` blocks conversion without approval matching revision+files; auto_map rejected `source.py:109`. Note: Hub `model_info` metadata request happens inside `inspect()` before approval — weights download is gated, metadata is not | OK (with Minor note) |
| R5 | "What works": BERT/DistilBERT/RoBERTa embeddings/classification; GPT-2/Llama/Qwen2/Qwen3/dense Granite/Mistral greedy completion | `bert_native._FAMILIES` (3 encoders); `decoder_native.supports_config` (gpt2 + llama/qwen2/qwen3/granite/mistral, silu/default-or-linear rope); `decoders.validate_config:51` rejects any non-full-attention layer, so "dense Granite" is exactly right and hybrid Granite is excluded | OK |
| R6 | Full converter can also try other registered Transformers families; experimental, can still fail | `registry.implementation()` resolves installed mappings and raises when absent; `source.inspect:154` source-only workaround only for 4 listed generation limitations | OK as hedged (Minor: "try" often ends at the registry raise) |
| R7 | Text requires unquantized safetensors + fast `tokenizer.json`; rejects adapters/custom/GGUF/MLX/quantized | `source.py:103,109,111,168` + weights() safetensors-only. GGUF/MLX-named files fall through to the generic "No model.safetensors…" error rather than a named rejection (Agent 01 gap, now diagnosed by `ingest.py`) | OK (Minor for GGUF naming) |
| R8 | ML Program: BERT/RoBERTa FP32, others FP16 attempt; Neural-Network FP32 below 2 GiB, standard GELU encoders, GPT-2 attention or default/linear rotary | `encoders.py:145` precision auto; native supports checks match. The 2 GiB bound is a *proxy* (`size < 2**31` in `source.py:185`; lower-bound estimates in `bert_native.py:58`, `decoder_native.py:45`), not a measured serialized-graph size | OK (Minor: proxy, not measurement) |
| R9 | Media table: image classification needs one pixel array; audio 1 s native rate, attention-mask models need another path; Whisper greedy English one window; CLIP towers with source fallback; other VL source-only | `modalities.py:30,131` (raises on `attention_mask` in inputs, 1-second `sample_count=rate`); `whisper_bridge.py` single feature window greedy; `clip_bridge.prepare` hybrid state | OK |
| R10 | Contexts offered 8–512 tokens | UI offers `[8,16,32,64,128,256,512]` (`ConversionView.swift:62`); backend APIs accept 2–512 (`source.py:114`, `Model.swift:102`) | OK for UI claim (Minor: API range is wider than docs state) |
| R11 | Embeddings = masked mean pooling + L2 normalization | `encoders.py:87` wrapper; `bert_native.py:157` direct graph | OK |
| R12 | Full-context pass per generated token; no chat templates/sampling/KV cache | Next-token fixed-context design (`decoders.py`, `decoder_native.py`); app greedy loop | OK (spot-checked) |
| R13 | Swift WordLevel for simple tokenizers; other encode/decode calls have a 30 s deadline | `WordLevel.swift` exists; `Worker.swift:65,74` 30-second `OperationDeadline` | OK |
| R14 | Initial comparison normally 4 policies; shortcut needs all-four confidence ≥ 0.65; ranking needs consistent output + 3 repeats; 10 s deadline after first success discards late results; idle test 5 repeats incl. PyTorch CPU | `Benchmark.swift:93,127` (background ? 5 : 3 repeats, `.seconds(10)`); `RoutingMemory.swift:43` ≥ 0.65 | OK |
| R15 | Balanced 1 s target; similar-workload override needs within-10% benchmark + >10% predicted gain + both confidences ≥ 0.60; confidence is heuristic, not probability | `RoutingMemory.swift:66,72,75`; `AdaptivePredictor.swift` heuristic formula; `ModelPerformance.swift:168` 5% median-improvement gate for experiments | OK |
| R16 | Require-ANE-plan checks preferred NE op, disables CPU retry; Python media path rejects strict choice | `Inference.swift` compute-plan preferred-op check + `permitsCPURetry` excludes `.requireANEPlan`; `modalities.py:101`, `clip_bridge.py:138`, `whisper_bridge.py:129` reject it | OK |
| R17 | Background: every fifth cycle broad comparison; Optimize Now bypasses idle/schedule but safeguards remain | `Workspace.swift:352` `rotation % 5 != 0` restricts challenger path (broad on the fifth); scheduler safeguards spot-checked, not line-audited | OK (spot-checked) |
| R18 | Compression: 8 synthetic + 8 fixed text inputs; Int4 needs macOS 15; auto-selection needs 5 repeats, >5% median improvement, separated middle ranges | `optimization.py:96,110,42` (8 seeds, 8 hardcoded texts, macOS 15 gate); `ModelPerformance.swift:164` | OK as gate description. Minor: code calls the 8 texts "held-out" (`optimization.py:126`) although they are fixed in-source regression examples |
| R19 | Export Core ML copies validated components + manifest + standalone Swift verifier; partial CLIP identifies missing tower | `DeveloperExport.swift` guard `model.validated`, `missingComponents`, embedded `verify.swift`. Minor: verifier needs a user-supplied fixture; it does not ship expected outputs | OK (Minor) |
| R20 | Tests run offline; tiny models for all nine direct families; ML Program tests need coremltools; optional MiniLM test; Hub mocked | `fixtures.py:16` lists exactly the 9 families; `scripts/test.sh` sets `HF_HUB_OFFLINE=1`; Swift `testRealMiniLM` skips without env snapshot | OK (counts: see V2/V3) |

#### ROADMAP.md
| # | Claim | Code evidence | Verdict |
|---|---|---|---|
| G1 | P0–P3 work items are open proposals (all unchecked) | `grep -c "\[x\]" ROADMAP.md` = 0 | OK — no completion claimed |
| G2 | Exit criteria: frozen corpus + unseen checkpoints, independent source parity, verified physical ANE | None met in code or evidence; Agent 10 corpus is a draft manifest only | OK as target, explicitly not results |
| G3 | Current baseline: synthetic fixtures insufficient for pretrained coverage; ANE trace indexes still need event-level attribution | `KNOWN-LIMITATIONS.md`, `ANE-VERIFICATION.md` TOC exports exist but rows unexported/uncorrelated | OK |
| G4 | "CPU-favored small batches and ANE-enabled batch 16" crossover | Numbers match `ANE-VERIFICATION.md` M1 table (batch 16 CPU+NE median 0.943 vs CPU 1.080 ms, 8/8 rounds). **Terminology**: "ANE-enabled" labels a requested compute policy; physical ANE execution is unverified by the same document | Minor (wording invites over-reading) |

#### VALIDATION.md
| # | Claim | Code evidence | Verdict |
|---|---|---|---|
| V1 | Environment: Core ML Tools 9.0, PyTorch 2.5.1, Transformers 4.57.3 | `pyproject.toml` pins match exactly; host/OS/Xcode are record-only | OK (pins) |
| V2 | "Offline Python suite passed 39 tests" | Static count at `e83e60c`: **39** `def test_` methods across `Python/tests/` — count reconciles. Runtime this session: **UNVERIFIED** (full suite not run, per brief) | Moderate: count corroborated, pass status must not be cited as re-verified |
| V3 | "Swift run passed 24 tests and skipped the optional MiniLM test" | Static count: **37** Swift test functions (26 BridgeKitTests incl. `testRealMiniLM` + 11 AppTests). 24+1 does not reconcile with either target alone (BridgeKit-only would be 25 passed + 1 skip) or the full target (36 + 1) | **Moderate discrepancy** — needs serialized re-run to establish which targets/filters produced 24 |
| V4 | All nine text fixtures completed in the final app integration run | `fixtures.py` generates 9; `WorkspaceTests.testConversionAndInferenceThroughApp` consumes `BRIDGE_TEST_FIXTURES` | Code-consistent; runtime unverified this session |
| V5 | MiniLM package reopened offline; original weights + retrieval eval still needed; legacy package has no independent source-parity record | `PipelineTests.testRealMiniLM`, `AppTests.testExistingOfflinePackage` exist; disclosure in VALIDATION itself is accurate | OK |
| V6 | Vision: small ViT round trip; "another local ViT passed five predictions under each compute policy" | Suite test `test_media_roundtrip.test_vit` compares **cpuOnly only**. The five-per-policy evidence is a probe record (`scripts/vit-policy-check.py` uses 5 warmups, 25 timed/round), not a suite test; VALIDATION does not distinguish suite vs probe for this clause | Moderate (evidence-scope conflation) |
| V7 | Audio: Wav2Vec2 1-second comparison; Whisper encoder/decoder six prefix checks + generated clip, with processor-loader and token-decoding substitution disclosed | `test_wav2vec` real; `test_small_whisper_stages` patches `modalities.load` and stubs `tokenizer.decode=lambda ids: str(ids)` (`test_media_roundtrip.py:74`). Production `whisper_bridge.prepare` really does 2 inputs × 3 prefixes = 6 | Accurate as disclosed, but Moderate: the "passed" headline rests on a substituted processor/tokenizer — not evidence for Whisper Tiny |
| V8 | Multimodal: two CLIP towers, nine cosine comparisons; separate test image-package-only + text source | `clip_bridge.prepare` 3×3 combinations; `test_clip_bridge.test_converted_towers_and_hybrid` subsets `components[:1]` | OK (synthetic scope disclosed in VALIDATION suite paragraph) |
| V9 | Export: "standalone Swift process loaded an exported numeric fixture and matched the original CPU result" | `testExportPredictsSameAsOriginalOffline`: fixture expected outputs are generated by running the **same package** through `InferenceEngine` before export (copy-integrity, not source parity); runner is `xcrun swift` interpreter, not the separate Swift app required by COMPATIBILITY-PLAN's developer-export check (clean dir, no library/source/Python, handoff + state-reset checks) | Moderate overstatement by compression |
| V10 | Compression trial: int8/mixed accepted (8/8 labels, stated max errors), int4 rejected on a changed label in a separate macOS 15 graph; accepted copies not shown faster | `optimization.py` + `scripts/quantization-probe.py` consistent; VALIDATION correctly calls the 8 texts a fixed regression gate, "too few to estimate real task accuracy" | OK |
| V11 | Stall history; quick-benchmark deadline; late results cannot rank; second final decode avoided; WordLevel in Swift; bounded Python tokenizer calls | `Benchmark.swift` deadline + `testExpiredComparisonNeverRanksLateOutput`; Worker 30 s bounds. Stall anecdotes themselves are record-only | OK (code parts) |
| V12 | MiniLM timings table; ANE policies "unavailable, plan construction failed code −7"; timings provisional, no parity record | Self-disclaimed in text. Minor: table word "unavailable" describes a plan-construction failure for that package, not device capability | Minor |
| V13 | ViT probe max abs logit error 0.000542 across four policies; ANE execution unverified | `ANE-VERIFICATION.md` M1 tables report *different* runs (0.000224 CPU loop; 0.006233 CPU+NE loop, atol/rtol 0.05). The 0.000542 record and raw results live in gitignored `.build/` trace dirs, not reproducible from a clean checkout | Moderate (reproducibility, not asserted false) |
| V14 | Remaining-work bullets (loaders, persistent engines, hardware traces, resumable queue, download approval) | Match code limits: one-shot worker reloads per request (`worker.py`), no MPS/MLX/llama.cpp engines, no persistent queue | OK |

#### Cross-cutting code findings (severity for Hermes triage)
- **X1 — Major.** `pipeline.convert` text path: when `validate_text` returns `(False, …)` (its exception path, `pipeline.py:220`), the published `bridge.json` has **no `status` field** (status is set only when validated, `pipeline.py:134`). Swift then defaults schema-1 null status to `"legacy"` and missing components to `["Model.mlpackage"]` (`Model.swift:91,99`), so an unvalidated package is listed as a runnable legacy model (with `validated=false` present but status semantics merged). This contradicts INTERFACES.md "conversion, validation, and execution outcomes are independent fields and are never merged into one boolean." Fix belongs to the pipeline owner (Agent 03/Hermes), not this validation slice.
- **X2 — Moderate.** `validate_text` (`pipeline.py:201`) compares on a single masked synthetic input, CPU-only, hardcoded `atol=rtol=0.05`, with expected outputs generated in-process from the same snapshot via the ML-Program adapter trace (even for direct-exported packages). No per-model pre-registered tolerance, no independently generated golden outputs. "Compared with source" claims should be read with that scope.
- **X3 — Moderate.** Image/audio conversion validation is `component.export` at `atol=rtol=0.02` **plus argmax-label equality** on 2 synthetic inputs (`modalities.py:48,157`); Whisper publishes `status="full"`, `validated=true` after 6 synthetic prefixes while its own diagnostic says transcript accuracy is unverified (`pipeline.py:185`). "Full" here means package-parity on synthetic inputs, not task-level validation.
- **X4 — Minor.** `text_fallback` writes schema 2 for a text task (`pipeline.py:239`); `optimization.py:145` also rewrites text manifests to schema 2. Swift tolerates it, but it breaks the documented 1=text / 2=media publisher convention.
- **X5 — Minor.** Media inspection always reports `format="mlprogram"` (`source.py:151`) regardless of whether coremltools is installed; the field records intent, not capability (relevant to Agent 01 proposal P2).
- **X6 — Moderate.** `LocalModel.library()` silently drops models that fail to decode (`Model.swift:134` `try?`). Blocked records whose `family`/`task` are null or invalid therefore vanish from the library instead of listing with diagnostics — end-to-end "blocked stays listed" is not currently guaranteed (see Agent 01 P4).

**Top discrepancies for Hermes:** X1 (Major, unvalidated text package defaults to legacy-runnable), V3 (Swift 24+1 vs 37 static functions), V9 (export check is copy-integrity, not source parity in a separate app), V6/V13 (probe records blended with suite evidence; numbers not reproducible from checkout), X2/X3 (validation strength behind "validated/full" labels).

### 2. Draft corpus manifest (`docs/agents/CORPUS-10.csv`, `docs/COMPATIBILITY.md`)
40 rows exactly at brief minimums: text_generation 10, embeddings_classification 8, vision 6, audio 5, multimodal 5, hybrid_moe_statespace 6. All 40 rows: `approval=no`, `revision=TO_PIN_AT_APPROVAL`, `license_status=verify_before_approval`, size labeled `estimate` (Granite 4.0 H Tiny: `estimate-unknown`). Held-out (`held_out=yes`): GEN-06 SmolLM2-1.7B, GEN-07 phi-2, EMB-08 ModernBERT-base, VIS-05 Swin-Tiny, AUD-05 MMS-300M, MULTI-05 SmolVLM-500M, HYB-03 Mamba-370M — at least one per category, reserved against tuning. Stress cases present as EMB-01 MiniLM, HYB-01 Granite 4.0 H Tiny, VIS-01 Google ViT, AUD-01 Whisper Tiny, MULTI-01 Qwen3.5-0.8B, each with its required evidence named in `notes` (retrieval eval, recurrent+attention state, labeled images, WER incl. silence, paired-image different answers). No downloads were made; repo/params/license facts are draft metadata to verify at pinning (HYB-06 Falcon-H1 and MULTI-01 explicitly flagged for existence/config verification).

### 3. Validation harness skeleton (`Python/tests/test_validation_harness.py`)
Test-side pure functions implementing the ValidationResult shape from INTERFACES.md: `evaluate_case()` returns `{verdict: pass|fail|blocked, reasons[], max_abs_error, tolerance, source_revision, task_metric, evidence{synthetic, source_independent}}`. Rules enforced and tested: exact revision (40-hex or `sha256-`+64hex; `main` → blocked `unpinned_revision`); tolerance must exist, carry a rationale, and be registered before the run (`tolerance_missing` / `tolerance_not_preregistered` → blocked); source outputs must be `independent_source_process` (candidate-generated → blocked `source_not_independent`); golden digest mismatch → blocked `corrupt_reference`. Numeric exceedance, non-finite candidate, shape mismatch, and sub-threshold task metric → `fail` with codes. `aggregate_report()` keeps failed/blocked in denominators and reports synthetic and real sections separately.

Failure-injection plan (synthetic simulations implemented now; real injections require owner-approved pinned checkpoints):
| Injection | Skeleton behavior today | Real-checkpoint form (post-approval) |
|---|---|---|
| Corrupt checkpoint (truncated/flipped safetensors) | `source_load_error` → blocked `corrupt_checkpoint` (tested) | Corrupt a copy of the pinned checkpoint; loader must fail closed, row stays in denominator as blocked, never pass |
| Corrupt golden/reference | digest mismatch → blocked (tested) | Flip golden array bytes; digest check must block before comparison |
| Corrupt package (missing `Manifest.json`) | not simulated in skeleton (Swift-side) | Delete package manifest from a copy; Swift `LocalModel` must reject/drop with diagnostic, not list as full |
| Cancellation | `cancelled` flag → blocked, never pass (tested) | Cancel worker mid-conversion/mid-inference; assert no partial publish (existing mock test `test_error_cancellation_and_incomplete_export_leave_no_partial_models` covers the mock path) and late results never rank (Swift deadline test exists) |
| Offline | `offline_required + network_attempted` → blocked `offline_violation` (tested) | Run with network disabled / `HF_HUB_OFFLINE=1` (already set by `scripts/test.sh`); any Hub attempt fails the case as blocked, not as a hang or a pass |
| Tolerance probing | candidate perturbed beyond tolerance → fail with `max_abs_error` (tested) | Sweep candidate perturbations around the pre-registered tolerance to confirm the gate is neither vacuous nor tighter than registered |

### 4. Independent review of Agent 01 candidate `6506b51`
Scope verified read-only: `git show --stat 6506b51` and `git diff e83e60c..6506b51 --name-only` touch exactly `Python/bridge/ingest.py`, `Python/tests/test_ingest.py`, `docs/agents/AGENT-01.md` (970 insertions). Worktree `feature/01-model-ingestion` clean before and after my re-run (`PYTHONDONTWRITEBYTECODE=1`). Narrow test re-run by me: **30 tests, OK, exit 0** (0.096 s), matching AGENT-01.md's claim.

**Verdict: RECOMMEND ACCEPT** — as a metadata-only inspection slice at READY FOR REVIEW ceiling (Hermes retains ACCEPTED), **conditional** on the P1/P2/P3 guardrails below being ratified before any wiring into persistence. No Critical finding exists in the slice as-is because `ingest.py` has no write path (verified: no file-writing calls), never calls `trust_remote_code` (only mention is the docstring), caps config/index reads at 16 MiB via pre-read stat sizes, and rejects traversal shard names. If Hermes instead wires the dict directly to `bridge.json`, this verdict flips to REJECT for that wiring (Major P1/P4 below).

Proposal-by-proposal against INTERFACES.md + Swift `Model.swift`:
- **P1 (status=None for ready) — Major integration hazard; safe ONLY as a pre-conversion inspection dict.** `Model.swift:91`: `state = manifest.status ?? (legacy ? "legacy" : "full")` — a schema-2 record (ingest assigns schema 2 to media tasks) with null status decodes as **"full"**, and `:99` defaults components to `["Model.mlpackage"]`. If a stale package exists, the model lists as full with `validated=false`; if not, package checks (`:115`) throw and `library()` silently drops it (`:134`). Additionally the ingest dict lacks `labels`/`eosIDs`, which Swift's private `Manifest` requires non-optional (`:71`), so a verbatim write fails decode even earlier and vanishes. Both failure modes are silent. Agent 01 correctly states the publisher remains the authority that sets final status/components — that overwrite is load-bearing and must be unconditional at wiring time, ideally with a regression test that a schema-2 null-status dict can never reach Swift as "full". Preferable Hermes ratification: omit `status` from the inspection dict entirely (keep only `ingestionStatus`), so persistence cannot inherit null.
- **P2 (format = weight format) — Moderate collision.** Existing meaning of `format` is exporter mode: `source.inspect` emits `mlprogram` / `{family}-direct` / `needs-tools` / `source-only` (`source.py:151,192`), and `pipeline.convert` branches on `format.endswith("-direct")` (`pipeline.py:68`); `DeveloperExport` also treats `format == "int4"` specially. Substituting ingest's `safetensors/gguf/mlx/...` values without renaming would silently disable direct dispatch and mislabel published manifests. Safe only if Hermes renames (e.g. `weightFormat`) or the publisher overwrites `format` — Agent 01 documented the collision honestly; ratification must pick one.
- **P3 (revision = name+size metadata digest) — Moderate.** INTERFACES.md requires `sha256-` for local but does not fix the basis; COMPATIBILITY-PLAN step 1 says "fingerprint of local contents." `pipeline.register()` (`pipeline.py:38`) hashes name+size+**contents** over the staged retained files only, while ingest hashes name+size over **all** top-level files — different bases, and a same-size content swap keeps the ingest revision (documented). Acceptable as a provisional inspection-time id only if the publish-time content digest stays authoritative, the basis is labeled in the manifest, and the two digests are never compared as if equal. HF-cache 40-hex pinning mirrors `source.py:39` correctly.
- **P4 (files [String] + additive fields) — Minor as inspection dict; Major if persisted verbatim.** `files` matches Swift `ModelDetails.files` (`Model.swift:46`), and unknown keys (`fileDetails`, `diagnostics`, `tools`, …) are ignored by Swift `Decodable` — additive evolution is safe. But blocked inspections can carry `family=None` / `task=None` (missing/invalid config), which fail `ModelDetails` decoding (`family: String`, `task: ModelTask` at `:39`) **before** the blocked early-return at `:100`, so those blocked models would be dropped by `library()` instead of listed with diagnostics (finding X6). Blocked-listability must be solved at wiring time (e.g. publisher synthesizes placeholder family/task, or Swift decodes blocked records leniently).

Other review notes: task-detection fidelity verified line-by-line against `source.inspect` (CLIP/vision+text-config precedence, media suffixes, generation tuple identical to `decoders.SUPPORTED_MODELS`); shard regex identical; single-beats-sharded mirrors `Source.weights():81`; `weightBytes` correctly excludes the index (existing `source.py` includes it — a real improvement, noted in AGENT-01.md). Mock-vs-real gaps (all Minor, mostly self-disclosed): fixtures use garbage weight bytes and `"{}"` tokenizer, so a corrupt/truncated safetensors header or tokenizer.json would still report "ready" (presence-only by design — "ready" must never be read as "loadable"); the oversized-config test patches `_MAX_METADATA_BYTES=4` instead of creating a real >16 MiB file (exercises the branch, not the real cap); symlink/subdirectory behavior is claimed in limitations but has no fixture; symlinked config/index targets outside the folder are followed (size cap still applies). The custom-code marker test is effective (execution would both create the marker and raise). No network-attempt test exists, mitigated by stdlib-only imports verified by inspection.
## Files modified
- `docs/agents/AGENT-10.md` (this file) — audit, corpus summary, harness plan, Agent 01 review.
- `docs/agents/CORPUS-10.csv` (new) — 40-row draft metadata manifest, all rows `approval=no`.
- `docs/COMPATIBILITY.md` — replaced stub with corpus shape, stress cases, outcome vocabulary, current-evidence summary.
- `Python/tests/test_validation_harness.py` (new) — harness skeleton + corpus invariant tests (19 tests).
- No product code, no other agents' status docs, no INTERFACES.md/MASTER-STATUS.md edits.
## Public interfaces
- ValidationResult (skeleton): `{source_revision, tolerance{atol, rtol, registered_seq, rationale}, max_abs_error, task_metric, verdict: pass|fail|blocked, reasons[], evidence{synthetic, source_independent}}` per INTERFACES.md v0.1.
- CompatibilityReport (skeleton): `{total, by_category{denominator, per-outcome counts}, synthetic{...}, real{...}}` — failed/blocked remain in denominators; synthetic/real never merged.
- Corpus columns: `corpus_id, category, repo_id, architecture_family, task, modality, params_estimate, size_estimate_gib, size_status, size_estimate_basis, expected_risk, today_route, held_out, stress_case, revision, approval, license_status, notes`.
## Dependencies on other agents
- Hermes: serialized baseline re-run window (Blockers); ratify Agent 01 P1–P4 guardrails before wiring; adjudicate X1 publisher-status fix with Agent 03.
- Agent 01: ingest wiring must go through the publisher (status/components/format overwrite) per P1/P2 conditions above.
- Agent 03 (compiler/publisher): X1 fix — always write explicit status (never absent) for unvalidated text packages.
- Agents 02/05/06: graph/state/runtime support determines which corpus rows can move off `unsupported_probe`/`blocked_expected`.
- Agent 09: ANE trace correlation remains the only path to Verified hardware evidence; harness treats policy labels as Planned at most.
- Owner: approval of pinned revisions+files+licenses before any corpus download or real-checkpoint run.
## Tests executed
Narrow tests only (shared venv, `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests`), per brief. No swift build, no `scripts/test.sh`, no benchmarks, no downloads.

Agent 10 harness + corpus invariants:
```
cd "${COREML_WORKSPACE}/worktrees/agent-10-validation"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-10-validation/Python:${COREML_WORKSPACE}/worktrees/agent-10-validation/Python/tests" \
"${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_validation_harness -v
```
Observed: `Ran 19 tests ... OK`, exit 0. (First run exposed a real corpus bug — GEN-06/GEN-07 held-out notes without `held_out=yes`; fixed in the CSV, re-run green. The harness caught its own manifest defect, as intended.)

Agent 01 re-run (read-only worktree):
```
cd "${COREML_WORKSPACE}/worktrees/agent-01-ingestion"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python:${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python/tests" \
"${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_ingest
```
Observed: `Ran 30 tests in 0.096s — OK`, exit 0; worktree clean afterwards.

Baseline suites: **NOT RUN this session.** Documented 39 Python / 24 Swift remain UNVERIFIED. Static counts at `e83e60c`: 39 Python test methods (matches), 37 Swift test functions (26 BridgeKitTests + 11 AppTests; does not reconcile with 24+1 — finding V3). **Request: a serialized Hermes window to run `./scripts/test.sh` from a clean checkout and report per-target counts**, so the baseline can be marked verified or corrected.
## Measured results
- Observed (this session): harness 19/19 OK exit 0; Agent 01 re-run 30/30 OK exit 0; corpus invariants green after the GEN-06/07 fix; static test counts Python 39 / Swift 37; diff scope for `6506b51` exactly 3 files.
- Predicted: none. No latency, ANE, or conversion prediction is made by this slice.
- Target: brief criteria (audit table, 40-row draft manifest, harness skeleton with synthetic pos+neg, Agent 01 verdict) — met as below; real-checkpoint and baseline re-run targets explicitly not claimed.
- Hardware evidence: none attempted. No Core ML conversion or execution was run; Available/Compatible/Requested/Planned/Verified/Beneficial are all **not claimed** by this slice. Fallback ≠ conversion; synthetic passes ≠ real-checkpoint coverage.
## Acceptance criteria
- [x] Claim-by-claim audit of README.md / ROADMAP.md / VALIDATION.md vs code, with discrepancy severity (tables R1–R20, G1–G4, V1–V14, X1–X6).
- [x] Draft >=40-row metadata corpus: 40 rows at exact category minimums (10/8/6/5/5/6), metadata-only, no downloads.
- [x] Stress cases included: MiniLM, Granite 4.0 H Tiny, Google ViT, Whisper Tiny, Qwen3.5-0.8B.
- [x] Held-out set marked (7 rows, ≥1 per category); unknown sizes labeled estimates (`size_status=estimate*`, Granite H Tiny `estimate-unknown`); every row `approval=no`, revision unpinned.
- [x] Validation harness skeleton: pre-registered tolerance, exact pinned revision, independent source outputs required; post-hoc tolerance / branch revision / candidate-generated goldens blocked (tested).
- [x] Failure-injection plan (corrupt checkpoint/golden/package, cancellation, offline, tolerance probing) documented; synthetic simulations implemented and tested.
- [x] Synthetic positive + negative tests (19 harness/corpus tests, exit 0).
- [x] Failed/blocked stay in denominators; synthetic and real reported separately (aggregation tested).
- [x] No product-code fixes, no downloads, no swift build / full `scripts/test.sh` this session.
- [x] Agent 01 `6506b51` independently reviewed: own re-run 30/30 OK exit 0, diff scope exactly 3 owned files, P1–P4 checked vs INTERFACES.md + `Model.swift`, mock-vs-real gaps recorded, verdict **recommend-accept conditional** (see §4; Hermes ACCEPTED retained).
- [ ] Documented baseline (39 Python / 24 Swift) re-verified — BLOCKED pending serialized Hermes window (requested above); static Swift count (37) does not reconcile with 24+1 (V3).
- [ ] Real-checkpoint corpus execution — BLOCKED by design: requires owner approval of pinned revisions/files/licenses per row; draft manifest is not approval.
- [ ] Hermes ACCEPTED — retained by Hermes; this slice claims READY FOR REVIEW at most.
## Known limitations
- Audit is code-reading plus narrow test execution; most runtime claims in VALIDATION.md (timings, probe errors, signing, stall history) are record-only and not reproducible from a clean checkout (V11–V13) — labeled as such, not asserted false.
- Corpus metadata (repo existence, params, licenses, Falcon-H1/Qwen3.5 configs) is drafted from public knowledge at `e83e60c` and must be verified against the Hub at pinning time; sizes are rough fp16/fp32 estimates by stated basis.
- Harness is a test-file skeleton over synthetic literals: digest is over `repr(outputs)` (fixture-grade, not a golden-file store), fault flags simulate corruption/cancellation/offline rather than injecting them into a real worker, and no real mlpackage comparison exists yet.
- Several README operational details (scheduler safeguards, greedy-loop internals) were spot-checked rather than line-audited; marked as such in the tables.
## Blockers
- **Serialized Hermes window requested** to run `./scripts/test.sh` (full Python + Swift) and reconcile the 39/24 documented baseline against static counts (39 Python / 37 Swift) — finding V3. Not run by Agent 10 per brief.
- Owner approval required for any corpus download: per-row pinned revision + file list + size + license. Qwen3.5-0.8B additionally blocked on a missing Transformers loader (expected `missing-dependency` denominator outcome).
- Hermes decisions needed: Agent 01 P1–P4 ratification (null-status persistence prohibition, `format` rename-or-overwrite, revision-basis labeling, blocked-record decodability) before ingest wiring; X1 publisher-status fix ownership (Agent 03).
## Remaining work
- After owner approval: pin revisions/files/licenses, generate independent golden outputs per row with the harness rules, run real-checkpoint conversions, and publish the CompatibilityReport with denominators intact (synthetic vs real separate).
- Real failure injection against the worker: corrupt pinned checkpoint copies, delete package manifests, cancel mid-conversion, run fully offline; assert blocked/fail semantics end-to-end in the app library (including X6 blocked-listability).
- Wire `bridge.ingest` through the publisher under the P1/P2 guardrails with regression tests (schema-2 null status never surfaces as Swift "full"; format ownership singular).
- Replace §3 skeleton digests with a golden-output store keyed by exact revision + input digest; add per-model pre-registered tolerances (task metrics: retrieval ranking, label/score parity, WER incl. silence, paired-image answers, prefix probabilities + stopping/reset) recorded before runs.
- Agent 09 trace correlation for ANE Verified evidence remains separate; harness hardware level stays Planned until then.
## Reproduction instructions
From a clean worktree at the branch tip:
```
cd "${COREML_WORKSPACE}/worktrees/agent-10-validation"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-10-validation/Python:${COREML_WORKSPACE}/worktrees/agent-10-validation/Python/tests" \
"${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_validation_harness -v
```
Expected: `Ran 19 tests … OK`, exit code 0. Requires only the shared venv; no network, downloads, or Swift build. Agent 01 re-run command is in Tests executed above. Full baseline (`./scripts/test.sh`) must only be run inside a serialized Hermes window.
## Commit hashes
- Base: `e83e60c54754c9b76636f0c47c96ecfa58607ca8` (integration tip at dispatch).
- Reviewed candidate (Agent 01, read-only): `6506b51e05424f8672e3c7c4f300f7a76def3ba6` on `feature/01-model-ingestion` — verdict: recommend-accept conditional (Hermes ACCEPTED retained).
- Agent-10 tip: the commit on `feature/10-validation` containing this file — full hash is returned in the agent handoff summary and verifiable with `git rev-parse HEAD` in the worktree (self-reference avoided).
