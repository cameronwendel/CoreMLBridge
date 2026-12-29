# Agent 03 — Generalized Core ML Compiler
## Status
READY FOR REVIEW
## Assigned objective
Generalized Core ML Compiler (P0). Primary contract(s): ConversionPlan, ConversionResult. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1.

Wave 3 addendum consumed: Agent 02 `Python/bridge/graph.py` ComputationalGraph schema 0.1 + `cgf1:` fingerprint + `Python/bridge/graph_capture.py` `CaptureError`; Agent 01 `Python/bridge/ingest.py` diagnostics under Hermes rulings R1–R5 (`docs/INTERFACES.md`). `pipeline.py` is lead-coordinated and was **not** edited; the exact patch spec (including X1) is under Public interfaces.
## Architecture decisions
- Hermes-owned shared contracts in docs/INTERFACES.md; propose changes, do not edit.
- Work only in assigned worktree/branch from integration tip. Reuse existing code before inventing abstractions.
- New stdlib-only module `Python/bridge/convert.py` (no torch/coremltools import, mirroring `bridge/graph.py`): it plans, registers, executes *bound* strategy callables, and classifies outcomes. Real adapter binding stays in `pipeline.py` via the patch spec below — this slice binds no real converter and claims no real conversion.
- Three independent axes on every result, never merged (INTERFACES.md non-negotiables): Core ML **outcome** (`full|partial|failed` = component coverage), **validationStatus** (`validated|validation-failed|not-validated`), and **fallback** (source execution record). `manifestStatus` is derived deterministically: full+validated → `full`; partial+validated → `hybrid`; runnable fallback without validated full coverage → `alternative`; otherwise explicit `blocked`. `legacy` is never emitted by this module (it exists only as the dangerous Swift default in X1).
- A generated `.mlpackage` alone is not completion: full coverage that is not validated publishes `blocked` with `components=[]` in `published_status_fields()` (the package may remain on disk for inspection but is not a runnable component). Fallback success is reported as `alternative` execution, never as conversion coverage (`outcome` stays `failed`).
- Failure taxonomy is closed: `capture`, `unsupported-op` (op name mandatory), `shape`, `precision`, `resource`, `tool-version`, `validation`, plus `unknown` as the honest fallback (unknown errors are preserved, never force-fit). Agent 02 `CaptureError`s classify as `capture` with method/phase/attempts preserved in details (a `phase="dependency"` stays `capture` so a planner can try the next capture method; the missing-tool fact remains visible in details).
- No-identical-retry guard: plan identity is a `cps1:` sha256 over {manifestRef, strategyId, captureMethod, precision, exporterFormat, shapeSpecialization, componentTargets, graphFingerprint, kind} — deliberately excluding `retryBudget`. `run_with_retries()` raises `IdenticalRetryError` before re-executing an identical signature; the pipeline FP32 retry is a different signature (precision change) and is allowed.
- Graph consumption (Agent 02, schema 0.1): shape specialization is copied verbatim from `graph["inputs"]` so `{fixed}`/`{dynamic:name}`/`{unknown}` stay distinct and an example size is never baked in as dynamic; `cgf1:` mismatch is a `validation` preflight failure that blocks execution; `unsupportedOps[]` cap coverage per affected component (component attribution via node lookup) unless the strategy spec declares `supported_ops`; unknown *input* dims are a `shape` failure only for strategies declaring `requires_fixed_shapes` (input specialization is graph-wide, so that failure blocks all components).
- Ingest consumption (Agent 01, R1–R3): `manifest_ref_from()` never copies inspection `status` (R1: `status=None` + `ingestionStatus="ready"` is in-memory only); weight format is read from `weightFormat`, or from `format` only for Agent-01-shaped dicts (`ingestionStatus` present + known weight format), while the plan's published `exporterFormat` is always the exporter mode (R2); a `sha256-` revision stays `revisionKind="sha256-unspecified"` unless the caller states its basis, so the metadata digest is never presented as the publisher content hash (R3). Error-severity diagnostics block planning with codes preserved (`IngestBlockedError`); warnings do not block. R4 (blocked-record visibility in Swift library) is Agent 11's decode change — this slice only guarantees blocked results carry an explicit `blocked` status + diagnostic. R5: `wf1:`/`wf2:` untouched; the only graph identity used is `cgf1:`.
- Registry specs are declarative (`StrategySpec`); `builtin_strategy_specs()` mirror the audited pipeline branches (mlprogram auto, mlprogram float32, `{family}-direct`, source fallback) with no callable bound. Binding a callable to an existing adapter is the lead's patch below, not assumed here.
## Implemented functionality
- **Pipeline audit** (documented under Public interfaces): the ad-hoc branching in `pipeline.convert` (approval gate, modality dispatch, ML Program vs `*-direct` selection by `metadata["format"]`, native-direct recovery retry, FP32 validation retry, source fallback, schema-1 publish) is mapped branch-by-branch with line references, including two findings: (a) X1 — unvalidated text packages publish with *no* `status`; (b) for BERT/RoBERTa the FP32 validation retry is an identical-precision repeat (`encoders.convert(precision="auto")` already resolves to float32 for those families), which the new guard would prevent.
- **ConversionPlan / ConversionResult schemas** (v0.1, JSON round-trippable, validated on construction): plan = {schemaVersion, manifestRef{repository, revision, revisionKind, family, task, weightFormat, weightBytes}, strategyId, captureMethod, precision, exporterFormat, shapeSpecialization, componentTargets, retryBudget, graphFingerprint, kind}; result = {schemaVersion, strategyId, outcome, validationStatus, validated, mlpackageRefs, componentsConverted/Total/Failed, failure?, failures[], fallback?, manifestStatus, exporterFormat, weightFormat, graphFingerprint, reportRef, diagnostic, attempts[]}. `validate_result_dict()` rejects e.g. `manifestStatus="full"` without full+validated.
- **Strategy registry + planner**: `StrategyRegistry` (register/get/callable_for, duplicate-id rejection), `plan_candidates()` (registry order, precision/capture filters, signature dedupe, graph-derived targets + specialization + fingerprint, ingest-blocked refusal), `plan_conversion()`.
- **Runner + classification**: `run_conversion()` intersect-claims coverage with eligible (non-pre-blocked) components so partial is never promoted to full and unsupported ops are never silently dropped; independent validator hook (bool / pipeline `(bool, diagnostic)` tuple / explicit-status dict; validator exceptions force `validation-failed` while preserving the cause class; `(False, "...unavailable...")` maps to `not-validated`, matching `validate_text`'s two failure modes); fallback hook that records source execution without upgrading outcome; `run_with_retries()` enforcing retry budget + the identical-retry guard with per-attempt records.
- **Failure taxonomy**: `FailureInfo` (unsupported-op requires an op name), structured exceptions (`UnsupportedOpError` with op/node/component, shape/precision/resource/tool-version/validation conversion errors), `classify_exception()` / `classify_capture_error()` (identical `CaptureError` class via both `bridge.graph` and `bridge.graph_capture` import paths), `failures_from_graph()`, `failures_from_ingest_diagnostics()`.
- **Publisher guards**: `manifest_status_for()`, `published_status_fields()` (runnable `components` only for full/hybrid), `assert_publishable()` (rejects missing/`None` status — the X1 shape — and `validated=true` under blocked/alternative).
- Demonstrated with fake strategies only (33 tests, below). No real converter was bound or run; no pretrained checkpoint was converted; no `.mlpackage` was generated by this slice.
## Files modified
- `Python/bridge/convert.py` (new) — registry, ConversionPlan/Result, failure taxonomy, planner, runner, retry guard, graph/ingest consumption, publisher guards.
- `Python/tests/test_convert.py` (new) — 33 fake-strategy tests (positive + negative).
- `docs/agents/AGENT-03.md` (this file).
- No edits to `pipeline.py`, shared docs, Swift sources, or any other agent's files (patch spec below is for the lead).
## Public interfaces
Per docs/INTERFACES.md v0.1, implemented as:

- `bridge.convert.StrategySpec(id, exporter_format, precision, capture_method, component_targets, supported_ops, requires_fixed_shapes, kind)` / `StrategyRegistry.register(spec, run=None)`, `.get()`, `.callable_for()`, `.ids()`, `.specs()`; `default_registry()` / `builtin_strategy_specs()` (spec-only: `mlprogram-auto`, `mlprogram-float32`, `bert-direct`, `decoder-direct`, `source-fallback`).
- `bridge.convert.ConversionPlan(...).to_dict()/from_dict()/.signature()` (`cps1:`), `plan_candidates(registry, manifest, graph=None, *, strategy_ids, precision, capture_method, retry_budget, revision_kind)`, `plan_conversion(...)` — raises `IngestBlockedError` (failures attached) on blocked ingestion.
- `bridge.convert.ConversionResult(...).to_dict()/from_dict()`, `validate_result_dict()`, `validate_plan_dict()`.
- `bridge.convert.run_conversion(plan, *, registry, strategy_fn, graph, validate, fallback, manifest, context)`, `run_with_retries(plans, ...)` (raises `IdenticalRetryError`).
- `bridge.convert.FailureInfo.failure_class` in `FAILURE_CLASSES`; `classify_exception()`, `classify_capture_error()`, `failures_from_graph()`, `failures_from_ingest_diagnostics()`, `shape_specialization_from_graph()`, `manifest_ref_from()`.
- `bridge.convert.manifest_status_for(outcome, validated, fallback_succeeded)`, `published_status_fields(result)`, `assert_publishable(manifest)`.
- Strategy callable contract (context dict, result dict): `fn({"plan", "graph", "manifestRef", "manifest", "eligibleComponents", "context"}) -> {"mlpackageRefs", "componentsConverted", "validated"|"validationStatus", "diagnostic", "reportRef"}` or raises a structured/classifiable exception. Validator contract: `validate({"plan", "refs", "componentsConverted", "graph"}) -> bool | (bool, diagnostic) | {"validationStatus", "diagnostic"}`.

Consumers: lead/pipeline (binding + X1 fix below); Agent 10 (result fields as compatibility evidence: outcome/validation kept separate, failures preserved in denominators); Agent 11 (explicit manifestStatus/components for library display — blocked stays visible); Agents 04/07 (plan precision/componentTargets are inputs, not evidence of ANE/quantization benefit).

### Audit: current `pipeline.convert` branching (at base `12961c0`, line refs to that tree)

| Step | Location | Behaviour |
|---|---|---|
| Approval gate | `pipeline.py:59-63` | Non-local sources require `approvedFiles` exactly matching the resolved file list and `request["revision"] == metadata["revision"]`; otherwise `ValueError` before any download/staging. |
| Modality dispatch | `pipeline.py:64-65` → `convert_modality:143-198` | Tasks in `modalities.TASKS` take the schema-2 path, which always initialises an explicit `status="blocked"` (`:156`) — X1 does **not** affect this path. |
| Adapter/exporter choice (text) | `pipeline.py:66-69`; exporter mode decided in `source.py:189-198` | `decoders` for generation else `encoders`; `format` ending `-direct` switches to `decoder_native`/`bert_native`. Mode is `source-only` (generation attention limitations), else `mlprogram` (full tools importable), else `{family}-direct` (single safetensors + native `supports_config` + size < 2³¹), else `needs-tools`. |
| Staging + registration | `pipeline.py:74-87` | Snapshot staged to temp dir, source files retained, `register()` writes content SHA-256 revision + tool versions into metadata (`:83`), tokenizer IDs range-checked. |
| First conversion + native recovery | `pipeline.py:88-107` | On adapter exception: only when `exporter=="auto"`, current adapter is not the native one, and `native.supports_config(raw, task)` — partial package deleted, native retry; success rewrites `metadata["format"] = "{family}-direct"`. If still failing → `text_fallback()`; if fallback also raises, the *first* error re-raises and nothing publishes. |
| Package existence check | `pipeline.py:108-109` | Missing `Model.mlpackage/Manifest.json` → `ValueError`, temp dir discarded, no publish (rename happens only at the end). |
| Validation | `pipeline.py:110-111`, `validate_text:201-224` | `(True, diag)` on tolerance pass; `(False, "comparison unavailable…")` on *any* exception; raises `ValueError` on tolerance mismatch. The two failure modes have different meanings and must not be merged (see `_interpret_validation`). |
| FP32 retry | `pipeline.py:112-129` | Only on validation *mismatch* (raised `ValueError`), only for `encoders`/`decoders` adapters (never native-direct, which has no precision parameter) and only in `auto` mode: delete package, reconvert at `float32`, revalidate; "recovered" only if validated. **Finding:** for BERT/RoBERTa, `encoders.convert(precision="auto")` already resolves to float32 (`encoders.py:145`), so this retry repeats an identical precision — wasted work the new signature guard rejects. For decoders (float16 default) and non-BERT encoders it is a genuine change. |
| Publish (text, schema 1) | `pipeline.py:130-140` | `status="full"` set **only when validated** (`:134-135`); otherwise the key is absent → **X1**. Bundle written then atomically renamed; existing models never overwritten. |
| Source fallback | `text_fallback:227-244` | Loads + actually infers with the local source model before publishing schema-2 `status="alternative"`, `validated=False`, `components=[]`. Correctly separate from Core ML coverage already; keep. |

### Lead-coordinated patch spec for `pipeline.py` (NOT applied in this slice)

**P-03a (required, minimal) — X1 explicit-status fix.** Replace `pipeline.py:132-135`:

```python
        manifest = dict(metadata, schema=1, labels=info["labels"], eosIDs=info.get("eos_token_ids", []),
                        validated=validated, diagnostic=diagnostic, hasSource=True)
        if validated:
            manifest["status"] = "full"
```

with:

```python
        manifest = dict(metadata, schema=1, labels=info["labels"], eosIDs=info.get("eos_token_ids", []),
                        validated=validated, diagnostic=diagnostic, hasSource=True,
                        components=["Model.mlpackage"] if validated else [])
        # X1: always publish an explicit status. Swift LocalModel defaults a
        # missing schema-1 status to "legacy" (runnable) — an unvalidated
        # package must be explicit "blocked" (visible, non-runnable) instead.
        # Within the frozen status enum there is no "unvalidated" value;
        # "blocked" is the only non-runnable explicit choice (Agent 11 may
        # later add a distinct UI label/enum via Hermes).
        manifest["status"] = "full" if validated else "blocked"
```

Rationale: Swift `LocalModel` (`Sources/BridgeKit/Model.swift:91`) computes `manifest.status ?? (legacy ? "legacy" : "full")` and defaults components at `:99`; with explicit `blocked` the record stays listed with its diagnostic (`validated=false`) but is not runnable, and explicit `components=[]` removes reliance on either default. The `.mlpackage` remains on disk inside the published folder for inspection/re-validation; it is simply not advertised as a runnable component. No Swift change is required for the fix itself.

**P-03b — bind the registry (when the lead wires `convert.py` in).** Construct plans from the already-decided `metadata["format"]` (do not re-decide exporter selection in the planner): `mlprogram` → spec `mlprogram-auto` bound to the current `adapter.convert` (precision `"auto"`); `<family>-direct` → bound to the native adapter; `needs-tools`/`source-only` → no Core ML plan, go straight to the existing recovery/fallback sequence. Sequence the existing branches as registry attempts in order [primary adapter, native-direct recovery (only if `supports_config` and signature differs), FP32 retry (only if resolved precision ≠ float32 — fixing the BERT/RoBERTa identical repeat), source fallback], executing via `run_with_retries()` with the validator wrapped as: `validate_text` `(True, diag)` → `validated`; `(False, "...unavailable...")` → `not-validated`; raised `ValueError` → `validation-failed`. Publish via `published_status_fields(result)` merged into the schema-1 manifest (`status`, `format`=exporter mode, `weightFormat` from the source/ingest dict — never copied into `format`, R2 — `components`, `validated`) and call `assert_publishable(manifest)` immediately before `write_text`. `text_fallback` publishing is unchanged except `assert_publishable` before write. `convert_modality` already publishes explicit status; optionally add the same assert + `weightFormat` for uniformity (no behaviour change expected).

**P-03c (future, optional) — graph persistence.** Adapters currently hide their traced modules (`encoders._trace`/`decoders._trace`), so `graph_capture.capture_any()` cannot be inserted without adapter changes. When adapters expose the wrapper, capture before conversion, write `dumps_graph(graph)` beside `bridge.json` as conversion evidence, and record `graphFingerprint` on the result. Live ONNX capture stays excluded until the `onnx` dependency is approved (Agent 02 blocker); fake-proto normalization is not live capture.

**Regression test spec for X1 (add to `Python/tests/test_pipeline.py` with P-03a; not applied here because that file is outside this slice's owned paths).** Reuse the existing harness (`run_conversion(export)` at `test_pipeline.py:176-184` patches `find_spec` + `pipeline.decoders.convert`; `make_tokenizer()` + a gpt2 config as in `test_success_publishes_one_complete_bundle...`):

```python
    def test_unvalidated_text_package_publishes_explicit_blocked_status(self):
        # X1 regression: validate_text's (False, "comparison unavailable")
        # path must publish an explicit non-runnable status, never an
        # absent one (Swift would default schema-1 missing -> "legacy").
        self.make_tokenizer()
        self.config(model_type="gpt2")

        def export(snapshot, output, task, length, progress):
            (output / "Model.mlpackage").mkdir()
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": [4]}

        with patch.object(pipeline, "validate_text",
                          return_value=(False, "Saved package comparison unavailable: boom")):
            dest = Path(self.run_conversion(export)["path"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "blocked")   # explicit, not absent/"legacy"
        self.assertIs(manifest["validated"], False)
        self.assertEqual(manifest["components"], [])
        self.assertTrue((dest / "Model.mlpackage").is_dir())  # retained, not advertised

    def test_validated_text_package_still_publishes_full(self):
        # Companion: the validated path is unchanged by the fix.
        ... same harness, validate_text -> (True, "ok") ...
        self.assertEqual(manifest["status"], "full")
        self.assertEqual(manifest["components"], ["Model.mlpackage"])
```

(Plus a Swift-side companion owned by Agent 11/Hermes when convenient: a schema-1 fixture with explicit `blocked` decodes as `status="blocked"`, and — until/unless the Swift default itself is hardened — a missing-status fixture is documented as the hazard, not asserted as desired behaviour.) This slice's own `test_assert_publishable_x1_repro` + `test_package_alone_is_not_completion` already pin the Python-side contract.
## Dependencies on other agents
- 02 (graph IR): consumed as merged — `graph.validate_graph/fingerprint_graph`, `CaptureError` (same class via `bridge.graph` and `bridge.graph_capture`). Live ONNX capture remains blocked (no `onnx` in shared venv); nothing here claims it.
- 01 (ingestion): consumed as merged under R1–R3 — diagnostics semantics and the `format`/`status=None` hazards are handled at the planner/publisher boundary; Agent 01 files were not edited (the `format`→`weightFormat` rename/alias at the source remains Hermes/Agent 01 business; `manifest_ref_from` aliases defensively).
- 10 (validation): validator verdicts enter only through the explicit `validate` hook / `validationStatus`; Agent 03 does not promote on prediction or package presence. Compatibility denominators keep `blocked`/`failed` results visible.
- 11 (library UI): explicit `blocked`/`hybrid`/`alternative` statuses + preserved diagnostics are the inputs for distinct display; Swift default hardening (`Model.swift:91`) is a recommended follow-up, not required once publishers always write status.
- Hermes/lead: applies P-03a/P-03b patch spec to `pipeline.py`, decides any new status enum value, and re-runs suites under resource locks.
## Tests executed
- `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-03-compiler/Python:${COREML_WORKSPACE}/worktrees/agent-03-compiler/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_convert` — **33 tests, OK, exit 0** (0.008s). First run: 31 OK + 2 failures (shape-blocking scope, identical-retry test reaching the guard); both fixed and re-run clean (see Known limitations were none — fixes were in-slice).
- No swift build, no `scripts/test.sh`, no benchmarks, no downloads, no installs, no large conversions (per brief resource locks). Sanity re-run alongside: `test_graph` 7 tests OK as part of a combined 40-test run, exit 0 (this slice only reads `bridge.graph`); `test_pipeline` was not re-run — it is untouched by this slice and will be exercised when the lead lands P-03a/P-03b.
## Measured results
Observed (shared venv, fake strategies only — no real converter executed):

| Scenario (fake) | outcome | validationStatus | manifestStatus |
|---|---|---|---|
| full fake + validated | full | validated | full |
| partial fake (vision only) + validated | partial | validated | hybrid |
| graph unsupported `aten::nonzero` in head, strategy claims both | partial (head downgraded) | validated (vision) | hybrid, failure op preserved |
| unsupported ops in all components | failed (strategy not called) | not-validated | blocked |
| full fake + validator `validation-failed` | full | validation-failed | blocked, components=[] |
| full fake + no validator verdict | full | not-validated | blocked |
| unsupported-op exception + source fallback succeeds | failed | not-validated | alternative |
| float16 precision failure → float32 retry plan | failed → full | validated | full (2 attempts recorded) |
| identical retry (budget-only change) | — | — | `IdenticalRetryError` before 2nd call |

Predicted: none. Target: none. Hardware: no Available/Compatible/Requested/Planned/Verified/Beneficial claim; fallback success is reported as alternative execution, never conversion coverage; no real pretrained results are claimed.
## Acceptance criteria
- [x] Audit `pipeline.convert` branching (ML Program, `*-direct`, FP32 retry, source fallback) and document it (table under Public interfaces, with line refs and the BERT/RoBERTa identical-precision FP32-retry finding).
- [x] Strategy registry + ConversionPlan/ConversionResult schemas implemented per INTERFACES.md v0.1 (additive fields documented).
- [x] Failure taxonomy implemented: capture, unsupported-op with op name (mandatory), shape, precision, resource, tool-version, validation (+ documented `unknown` fallback); Agent 02 `CaptureError` and graph `unsupportedOps`/`cgf1:` consumed.
- [x] No-identical-retry guard implemented and tested (signature excludes retryBudget; precision change allowed); retry budget enforced.
- [x] Full-vs-partial classification kept independent of validation and fallback; partial ≠ full; validation-failed NOT promoted (`blocked`); package-alone ≠ completion.
- [x] Fake-strategy unit tests, positive + negative: full, partial, unsupported-op classified (not silently dropped), validation-failed not promoted, capture/shape/precision/resource/tool-version classification, fingerprint mismatch, ingest R1–R3 handling, fallback independence.
- [x] Pipeline patch spec in this doc **explicitly including the X1 fix** (explicit status for unvalidated text packages at `pipeline.py:132-135`, Swift `Model.swift:91` hazard) plus regression test spec; `pipeline.py` itself not edited.
- [x] Agent 01 diagnostics consumed only under R1–R5 (status=None never persisted; exporter `format` vs `weightFormat`; metadata digest never the content hash; blocked stays explicit/visible; `wf1:` untouched, `cgf1:` used as-is).
- [x] Narrow tests only with the shared venv + exact PYTHONPATH command, counts and exit code recorded; no swift build / test.sh / downloads / benchmarks / large conversions.
- [x] Owned paths only (`convert*.py`, `test_convert*.py`, this doc); mandated format; READY FOR REVIEW at most.
- [ ] Real converter binding in `pipeline.py` executed end-to-end (validated conversion of a real checkpoint through the registry) — BLOCKED on lead applying P-03b: `pipeline.py` is lead-coordinated and this brief forbids editing it; no real conversion was run in this slice.
- [ ] Live ONNX capture consumed by a plan — BLOCKED: `onnx` package absent from the shared venv, installs/downloads forbidden (Agent 02 blocker inherited).
## Known limitations
- Classification of *legacy adapter* exceptions (plain `ValueError` from `encoders`/`decoders`/native modules) relies on documented message heuristics in `classify_exception()`; structured exceptions (Agent 02 `CaptureError`, this module's conversion errors) are exact. Pipeline binding (P-03b) should prefer structured raises where adapters are touched.
- Component-level partial coverage assumes components are independently convertible/reportable. For strictly sequential component graphs a partial result still requires a fallback for the remainder before the model is runnable as a whole — `hybrid` records validated converted components + declared failures; Agent 11/Hermes should confirm hybrid display semantics.
- `validate_text`'s `(False, diagnostic)` tuple is ambiguous by itself; `_interpret_validation` maps the `"unavailable"` wording to `not-validated` and other False returns to `validation-failed`. P-03b's explicit wrapper removes reliance on wording.
- Shape preflight only blocks on unknown *input* dims for `requires_fixed_shapes` strategies; other strategies carry the unknown dim visibly in the plan specialization for the executor/validator.
- Builtin registry entries are spec-only (no callable bound): running one yields a `tool-version` failure by design until P-03b binds adapters.
## Blockers
- `pipeline.py` integration (P-03a X1 fix + P-03b binding) is lead-coordinated: this slice delivers the exact patch spec + regression spec but cannot apply or verify it end-to-end. X1 remains open in the shipped pipeline until the lead lands P-03a.
- Live ONNX capture: missing `onnx`/`onnxscript` in the shared venv (needs owner/Hermes approval to add a dependency).
- Any distinct `"unvalidated"` manifest status would require a Hermes schema decision + Swift enum change (Agent 11); this slice uses the frozen enum's `blocked`.
## Remaining work
- Hermes/lead: apply P-03a (X1) + its `test_pipeline.py` regression test; re-run narrow suites, then schedule the serialized full baseline.
- Hermes/lead: apply P-03b binding (adapter callables, validator wrapper, publish via `published_status_fields` + `assert_publishable`), fixing the BERT/RoBERTa identical FP32 retry via the guard.
- Agent 11: consider hardening `Model.swift:91` (missing status should not default to runnable `legacy`/`full`) as defence-in-depth, with a Swift regression test.
- Agent 10: consume ConversionResult fields in compatibility reporting (failures stay in denominators; package-alone never counts as validated).
- When adapters expose traced wrappers: P-03c graph persistence (`cgf1:` + graph JSON as evidence).
## Reproduction instructions
From a clean worktree checkout of `feature/03-coreml-compiler` (no installs, no downloads, no swift build):
```
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-03-compiler/Python:${COREML_WORKSPACE}/worktrees/agent-03-compiler/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_convert
```
Expected: 33 tests OK, exit 0 (stdlib + `bridge.graph` only; no torch/coremltools needed).
## Commit hashes
- Base: `12961c04eeaefc4d31161be5dc5ed9f92f0a5dd7` (docs: Wave 3 addenda for Agents 03/05; verified HEAD + clean status before starting)
- Tip: this commit on `feature/03-coreml-compiler` (see `git log -1 --oneline`; the hash cannot be embedded in itself)
