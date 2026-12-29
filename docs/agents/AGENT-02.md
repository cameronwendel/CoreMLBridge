# Agent 02 — Computational Graph and Intermediate Representation
## Status
READY FOR REVIEW
## Assigned objective
Computational Graph and Intermediate Representation (P0). Primary contract(s): ComputationalGraph, WorkloadFingerprint. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1.
## Architecture decisions
- Hermes-owned shared contracts in docs/INTERFACES.md; propose changes, do not edit.
- Work only in assigned worktree/branch from integration tip. Reuse existing code before inventing abstractions.
- Split the slice into a stdlib-only schema core (`Python/bridge/graph.py`, importable by every consumer without torch) and a lazy-import capture layer (`Python/bridge/graph_capture.py`), mirroring the existing lazy-torch style of `component.py`/`encoders.py`.
- One normalized schema for all five capture backends; backend vocabularies stay in `op`/`attrs.target` (namespaced by `capture.method`) instead of forcing a lossy common op set in v0.1.
- Fingerprint = sha256 of canonical JSON excluding the fingerprint field; no timestamps, paths, memory addresses (`repr` of callables is never stored) or weight values enter a graph, so same-module-twice reproducibility is structural, not hoped for.
- `wf2` graph features are an additive proposal only; the Swift `wf1` key is untouched (INTERFACES.md requires Hermes review before any replacement).
## Implemented functionality
- Versioned JSON ComputationalGraph schema 0.1: `schemaVersion`, `capture.method`, `nodes[{id, op, inputs[], attrs, dtype, shape, component}]`, derived `edges[]`, top-level `inputs[]`/`outputs[]`, `state[]` (parameter/buffer), `components[]` + derived `boundaries[]`, `unsupportedOps[{op, nodeId, reason}]`, `fingerprint` (`cgf1:<sha256>`). Shape dims are exactly `{fixed:int}` | `{dynamic:name}` | `{unknown:true}` and stay distinct through JSON round trips (validated).
- Capture backends normalized into that schema: FX (`symbolic_trace` + `ShapeProp`; optional second example marks changing dims `dynamic`), torch.export (symbolic `SymInt` dims recovered exactly, param placeholders mapped to `state_dict` names), TorchScript trace (inputs/outputs shaped, interior `shape:null` — the traced graph carries none), ONNX (proto normalization implemented and tested on a fake proto; live capture blocked on a missing package, see Blockers), Core ML MIL (in-memory `ct.convert(..., convert_to="mlprogram", skip_model_load=True)` spec parsed to nodes; nothing saved to disk).
- Structured `CaptureError` (`method`, `phase` in trace/shape_propagation/convert/normalize/validate/dependency, `reason`, `causeType`, `causeMessage`, `moduleType`, `attempts[]`) raised by every backend instead of leaking backend exceptions; `capture_any()` tries methods in order and returns per-method attempts for planner fallback logic.
- `validate_graph` / `loads_graph` / `dumps_graph` guards and `workload_fingerprint_v2()` (`wf2:` proposal: bucketed, content-free graph features).
- Demonstrated only on tiny synthetic fixtures (attention-like, vision conv, audio conv, two-branch multimodal, one unseen gated-depthwise block, one data-dependent module). No repository/checkpoint architectures were ingested and no code branches on any model or architecture name (grep-guarded by test).
## Files modified
- `Python/bridge/graph.py` (new) — schema 0.1 core, dims, canonical fingerprint, validation, CaptureError, wf2 proposal.
- `Python/bridge/graph_capture.py` (new) — FX / torch.export / TorchScript / ONNX / Core ML MIL capture + normalization, `capture()` / `capture_any()`.
- `Python/tests/test_graph.py` (new) — 7 tests: schema/dim distinctness, fingerprint reproducibility+sensitivity, validation, wf2, CaptureError shape, fake-ONNX-proto normalization.
- `Python/tests/test_graph_capture.py` (new) — 12 tests: 4-fixture × FX/export/TorchScript matrix, dynamic dims (FX two-example + export symbolic), MIL ops + stability, ONNX structured dependency failure, unseen architecture, structured data-dependent failures, `capture_any` fallback attempts.
- `docs/agents/AGENT-02.md` (this file).
- No edits to `encoders.py`/`decoders.py`/`pipeline.py` or any shared doc (see patch spec under Public interfaces).
## Public interfaces
Per docs/INTERFACES.md v0.1, implemented as:

- `bridge.graph.build_graph(*, nodes, capture_method, inputs, outputs, state, components, boundaries, unsupported_ops) -> dict` (derives edges/components/boundaries, fingerprints, validates)
- `bridge.graph.validate_graph(graph) -> list[str]`, `dumps_graph`, `loads_graph` (rejects non-0.1 schema), `fingerprint_graph`, `canonical_json`
- `bridge.graph.fixed_dim/dynamic_dim/unknown_dim/normalize_shape`, `bridge.graph.CaptureError.to_dict()`
- `bridge.graph.workload_fingerprint_v2(graph) -> {key: "wf2:...", features, status: "proposal"}` — additive to Swift `wf1`, **not** a replacement; needs Hermes + Agent 08 review
- `bridge.graph_capture.capture(module, args, method=...)`, `capture_any(module, args, methods=(...), method_kwargs={...}) -> (graph, attempts)`
- `capture_fx / capture_export / capture_torchscript / capture_onnx / capture_coreml_mil`, `graph_from_onnx_proto(proto)` (duck-typed)

Consumers: **03** — `capture.method`, `unsupportedOps[]`, `inputs[].shape` specialization, `state[]`, `capture_any` attempts for ConversionPlan retry logic. **04** — MIL nodes/attrs + component boundaries for per-component targeting (spec-level only; proves nothing about ANE execution). **07** — per-node/state `dtype` for PrecisionProfile. **08** — `wf2` features proposal alongside `wf1`. **10** — fingerprint + input shapes as validation evidence inputs.

Integration patch spec for Agent 03 (not applied here, per brief): in `pipeline.convert`, before the existing `ct.convert` calls, run `graph_capture.capture_any(wrapper, example_args, methods=("torch.export", "fx", "torchscript", "coreml-mil"))`, persist `graph.dumps_graph(...)` next to the manifest, and branch on `CaptureError.phase` instead of string-matching backend exceptions.
## Dependencies on other agents
- 01 (manifest): none required — capture operates on an `nn.Module` + example tensors; manifest linkage is 03's job.
- 03 (planner): consumes `capture_any` + `unsupportedOps`; owns the pipeline patch above.
- 04/07: consume MIL/dtype fields; must not treat MIL capture success as ANE or precision evidence.
- 08: reviews `wf2` proposal; Swift `wf1` unchanged by this slice.
- Hermes: schema 0.1 freeze / wf2 verdict; changes go through Hermes per INTERFACES.md.
## Tests executed
- `PYTHONPATH="<worktree>/Python:<worktree>/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_graph` — **7 tests, OK, exit 0** (0.002s).
- `PYTHONPATH="<worktree>/Python:<worktree>/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_graph_capture` — **12 tests, OK, exit 0** (3.4s, includes 2 in-memory MIL conversions).
- Environment: shared venv, Python 3.11.14, torch 2.5.1, coremltools 9.0; `onnx`/`onnxscript` absent. No swift build, no `test.sh`, no benchmarks, no downloads, no installs (per brief resource locks).
## Measured results
Observed (shared venv, implemented API, tiny synthetic fixtures, node counts after normalization):

| Fixture | FX | torch.export | TorchScript | ONNX | Core ML MIL |
|---|---|---|---|---|---|
| attention-like | ok (14 nodes, 2 unsupported: `getattr`/`getitem` from `x.shape[-1]`) | ok (19) | ok (24) | failed: dependency/ModuleNotFoundError | ok (23) |
| vision-conv | ok (7) | ok (11) | ok (22) | failed: dependency | ok (21) |
| audio-conv | ok (7) | ok (11) | ok (18) | failed: dependency | ok (22) |
| two-branch multimodal | ok (15, components vision/audio/head) | ok (25) | ok (12) | failed: dependency | ok (49) |
| data-dependent (`x.sum().item()` branch) | failed: trace/TraceError | failed: trace/UserError | ok (4, branch baked) | failed: dependency | ok (3, branch baked) |

- Predicted: none. Target: none. Hardware: no Available/Compatible/Requested/Planned/Verified/Beneficial claim is made by this slice — MIL capture success is a spec-level observation only, never ANE evidence. Fallback (e.g. TorchScript succeeding where export fails) is reported as capture-method fallback, never as conversion coverage.
## Acceptance criteria
- [x] Compare FX / torch.export / TorchScript / ONNX / Core ML MIL capture on tiny synthetic modules (linear/attention-like, vision conv, audio conv, two-branch multimodal) using the shared venv; no new installs. (ONNX compared as far as the environment allows: attempted, structured dependency failure — see unchecked criterion below.)
- [x] Versioned JSON ComputationalGraph normalization: nodes, edges, attrs, dtype, shape with each dim distinctly `fixed | dynamic(name) | unknown`, state[], component boundaries, capture method, unsupportedOps[], reproducible fingerprint.
- [x] Structured capture-failure error (no bare backend exceptions escape the capture layer).
- [x] Fingerprint reproducibility: same model captured twice = same hash (tested for FX, torch.export, Core ML MIL, and the unseen architecture).
- [x] One unseen tiny architecture analyzed with no repository-name-specific code (gated depthwise block defined only in tests; source grep-guarded).
- [x] Narrow tests only, with shared venv + exact `PYTHONPATH` command, counts and exit codes recorded above.
- [x] Owned paths only; report in mandated format; READY FOR REVIEW at most.
- [ ] Live ONNX capture normalized end-to-end — BLOCKED: `onnx` (legacy exporter) and `onnxscript` (dynamo exporter) are not installed in the shared venv and installs/downloads are forbidden in this slice. `graph_from_onnx_proto` normalization is implemented and unit-tested on a fake proto; unblocked by an approved dependency addition.
## Known limitations
- TorchScript graphs carry no intermediate shapes (`shape:null` interior nodes) and bake data-dependent branches; a TorchScript "success" can silently specialize.
- FX dynamic dims are only as good as the evidence: caller-supplied `dynamic_input_dims` or a second example (`alt_args`); single-example FX shapes are `fixed` for that example.
- torch.export does not preserve `Dim("batch")` names (symbols arrive as `s0`…); renaming is caller-supplied via `dynamic_dim_names`.
- MIL: a `RangeDim` input arrives in the spec as an `unknown` dimension kind (bounds lost), so dynamic MIL inputs rely on `dynamic_input_dims`; multiple block specializations are flattened with a `block` attr; nested op blocks are recorded in `unsupportedOps`, not normalized; MIL `state[]` comes from the source module, while MIL-level weights appear as `const` nodes.
- Component attribution is metadata-derived (FX/export module stack, ONNX node-name prefix); TorchScript and MIL graphs are single-component (`root`).
- `unsupportedOps` registries are small v0.1 heuristics (python shape access, data-dependent scalar/shape ops, control flow, nested MIL blocks), not a Core ML portability oracle — Agent 03/04 own the authoritative supported-op sets.
- No recurrent/KV-cache state kinds yet (`state.kind` is parameter/buffer/initializer); Agent 06 extends this.
## Blockers
- ONNX live capture: missing `onnx`/`onnxscript` packages in the shared venv; installing or downloading needs owner/Hermes approval (see unchecked criterion). Does not block the other four backends or the schema.
- `wf2` adoption and any schema freeze changes are Hermes decisions (Agent 08 co-review); this slice documents the proposal only.
## Remaining work
- Hermes review of schema 0.1 + `wf2` proposal; Agent 08 decides encoding into `wf2:` keys alongside Swift `wf1`.
- Agent 03: apply the pipeline patch spec above; persist graph JSON + fingerprint in conversion evidence.
- When a dependency window is approved: install `onnx` (or `onnxscript`), flip `test_onnx_structured_when_package_missing` to the success path, and record live ONNX node counts.
- Agent 06: add recurrent/KV state kinds + reset semantics to `state[]` additively.
- Consider a TorchScript shape-propagation pass (interpreter-based) if 03 needs interior TS shapes; out of scope here.
## Reproduction instructions
From a clean worktree checkout of `feature/02-graph-ir` (no installs, no downloads, no swift build):
```
PYTHONPATH="<worktree>/Python:<worktree>/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_graph
PYTHONPATH="<worktree>/Python:<worktree>/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_graph_capture
```
Expected: 7 tests OK, then 12 tests OK (test_graph_capture needs torch + coremltools from the shared venv; the ONNX test asserts the structured dependency failure while `onnx` is absent).
## Commit hashes
- Base: `e83e60c54754c9b76636f0c47c96ecfa58607ca8` (docs: seed 12 agent status files)
- Tip: this commit on `feature/02-graph-ir` (see `git log -1 --oneline`; the hash cannot be embedded in itself)
