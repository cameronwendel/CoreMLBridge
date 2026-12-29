# Agent 06 — Modern Model Architectures
## Status
READY FOR REVIEW — agent claim only; Hermes (lead/integration) owns the final verdict. No real-checkpoint conversion or execution is claimed by this slice; fallback execution never counts as full Core ML conversion.
## Assigned objective
Modern Model Architectures (P1). Primary contract(s): ModelState (`docs/INTERFACES.md` v0.1, Hermes-owned; proposed additive graph kinds in patch spec P-06-A, file not edited). Slice per `docs/agents/briefs/AGENT-06.md`: (1) evidence matrix per target citing exact code/config — dense Qwen/Llama/Mistral, Granite 4.0 H Hybrid (separate from dense Granite), MoE, Mamba SSM, ViT, Whisper, Qwen3.5/VLM, CLIP, small latent diffusion — each with current handling, missing mechanism (KV cache/GQA/SWA/RoPE/MoE routing/recurrent state/multimodal fusion/preproc/chat template/sampling), and a specific diagnostic; check installed Transformers in the shared venv and record the Qwen3.5 loader gap without inventing support; (2) implement `ModelState` + tiny synthetic KV/recurrent cache in a new module with reset-correctness tests positive + negative (session A never leaks to B; reset between sessions); (3) prefill/decode measurement plan only (no benchmark run). Most real-checkpoint criteria stay BLOCKED pending owner-approved checkpoints.

Worktree verified before start: `${COREML_WORKSPACE}/worktrees/agent-06-arch`, branch `feature/06-architectures`, HEAD `07a3bbbb5ce3d7eb5d4d00dfe1362e39cd791011` (read from the worktree gitdir ref; re-verified with `git rev-parse HEAD` before commit), clean status (`git status --porcelain` showed only this slice's new files once written).
## Architecture decisions
- Evidence matrix lives in `docs/agents/ARCH-MATRIX-06.md` (owned) and is code-backed only: every current-handling claim cites a file:line in `decoders.py`, `decoder_native.py`, `encoders.py`, `modalities.py`, `whisper_bridge.py`, `clip_bridge.py`, `pipeline.py`, `text_source.py`, `registry.py`, README/KNOWN-LIMITATIONS/COMPATIBILITY/CORPUS rows, or the installed Transformers tree. Loader presence in Transformers 4.57.3 is treated as necessary-not-sufficient (local validators + fixtures decide).
- Installed Transformers verified on disk in the shared venv's site-packages (`transformers/__init__.py:21` → `__version__ = "4.57.3"`; `pyvenv.cfg` shows `include-system-site-packages = true` over conda `MLX_LM`; `pyproject.toml:19` pins `==4.57.3`). **Qwen3.5 gap recorded, not invented:** zero `qwen3_5` hits under installed `transformers/models/` and its auto mappings; likewise zero `granite_hybrid`. Matrix verdict for Qwen3.5 is BLOCKED/`missing-dependency` (MULTI-01), never "supported via generic path".
- New module `Python/bridge/state.py` (stdlib only, no torch/numpy dependency so the narrow suite runs in the shared venv as-is). Design encodes INTERFACES v0.1 verbatim: `{kvCache?, recurrentState?, shape/dtype, reset semantics, owner component}` via `ModelState.to_dict()`, plus `to_graph_state_entries()` proposing additive `kv_cache`/`recurrent_state` kinds for Agent 02's `ComputationalGraph.state[]` (P-06-A; Hermes ratifies, `graph.py` not edited).
- Reset-correctness model: a `ModelState` is bound to one owner component + one session. Every read/mutate op requires the bound session id and optionally the current `(session, epoch)` fence; mismatch raises `SessionMismatchError` *before* any tensor changes. `reset()` clears KV + recurrent and bumps the epoch (stale fences die); `begin_session(new)` clears and rebinds (old session id dies); `clone_for_session()` is empty and storage-independent; snapshots are immutable tuples detached from later appends; `content_digest()` hashes config+tensors only, so "reset ⇒ fresh digest" is assertable. KV appends must be position-contiguous per layer and capacity-checked; recurrent updates are `decay*state + delta` with `0 <= decay <= 1`. `prefill`/`decode_step`/`append_step` are documented synthetic fixture arithmetic, explicitly not inference.
- Forbidden surfaces untouched: `decoders.py`/`encoders.py`/`pipeline.py`/Swift/shared docs are read-only this slice; integration points are written as patch specs P-06-A…D in the matrix (graph state kinds, state-carried decoder trace, Whisper decoder KV inputs, publisher state record). No downloads, no Swift build, no `scripts/test.sh`, no benchmarks.
## Implemented functionality
- `bridge.state.ModelState` + `bridge.state` exceptions (`StateError`, `SessionMismatchError`, `PositionError`, `CapacityError`): construction validation (positive-int dims with bool rejection, dtype allow-list, non-empty owner/session), per-layer KV append/snapshot, per-layer recurrent apply/snapshot, synthetic `append_step`/`prefill`/`decode_step` with contiguous positions and capacity gate, `reset`/`begin_session`/`clone_for_session` lifecycle, `is_empty`, `content_digest`, `to_dict` (INTERFACES v0.1 ModelState), `to_graph_state_entries` (additive proposal).
- `Python/tests/test_state.py`: 19 stdlib-only tests — construction/validation, deterministic synthetic step values, contiguous prefill→decode positions, capacity/position/vector negatives, reset-restores-fresh-digest, session-A-vs-B instance isolation, cross-session op rejection with state-unchanged digests, rebind rejection of old session + stale fence, stale fence after reset, clone independence, snapshot immutability/detachment, contract-view and graph-entry shapes.
- `docs/agents/ARCH-MATRIX-06.md`: per-target evidence (dense Qwen/Llama/Mistral, dense Granite vs Granite 4.0 H Hybrid, MoE, Mamba, ViT, Whisper, Qwen3.5/VLM, CLIP, latent diffusion) with current handling / missing mechanism / specific diagnostic; cross-cutting mechanism table; ModelState owner mapping per target; prefill/decode measurement plan (gate-0 correctness → prefill/decode ladders → state-byte accounting → controls; no run); patch specs P-06-A…D.
- Not implemented (by design/blocked): no state-carried trace in `decoders.py`, no real KV/recurrent wiring into any exporter or runner, no loader for Qwen3.5/Granite Hybrid, no diffusion anything. `bridge/state.py` is a contract + synthetic fixture, not integrated execution.
## Files modified
- `Python/bridge/state.py` (new) — `ModelState`, synthetic KV/recurrent cache, session/fence reset semantics, contract views.
- `Python/tests/test_state.py` (new) — 19 narrow tests (positive + negative reset/session cases).
- `docs/agents/ARCH-MATRIX-06.md` (new) — evidence matrix, measurement plan, patch specs.
- `docs/agents/AGENT-06.md` (this file).
- Not modified: `decoders.py`, `encoders.py`, `pipeline.py`, all Swift, `docs/INTERFACES.md`, `docs/MASTER-STATUS.md`, `docs/KNOWN-LIMITATIONS.md`, other agents' files; no `.venv*`, `Models/`, `dist/`, `.build/` touched. No downloads, no swift builds, no `scripts/test.sh`, no benchmarks.
## Public interfaces
- `bridge.state.ModelState(owner_component, *, num_layers=2, num_kv_heads=2, head_dim=4, recurrent_dim=None, max_positions=128, dtype="float32", session_id="session-0")` with read-only config properties (`owner_component`, `session_id`, `epoch`, `fence`, `dtype`, dims, `kv_width`, `length`, `layer_length`, `is_empty`).
- KV: `append_kv(session_id, layer, position, key, value, *, fence=None)`, `kv_snapshot(session_id, layer, *, fence=None) -> tuple[(position, key, value)]`.
- Recurrent: `apply_recurrent(session_id, layer, delta, *, decay=1.0, fence=None)`, `recurrent_snapshot(session_id, *, fence=None)`.
- Synthetic steps: `append_step(session_id, token_value, *, fence=None) -> position`, `prefill(session_id, token_values, *, fence=None) -> positions`, `decode_step(session_id, token_value, *, fence=None)`.
- Lifecycle: `reset(session_id=None) -> fence`, `begin_session(new_session_id) -> fence`, `clone_for_session(new_session_id) -> ModelState`.
- Views: `snapshot(session_id, *, fence=None)`, `content_digest()`, `to_dict()` (INTERFACES v0.1: `ownerComponent/sessionId/epoch/dtype/kvCache{numLayers,numKvHeads,headDim,length,layerLengths,maxPositions,shape}/recurrentState{numLayers,recurrentDim,shape}/resetSemantics/isEmpty/contentDigest`), `to_graph_state_entries()` (proposed additive kinds `kv_cache`/`recurrent_state` with `graph.py`-compatible `{fixed}|{dynamic}|{unknown}` shape dims).
- Constants/exceptions: `ALLOWED_DTYPES`, `RESET_SEMANTICS`, `StateError`/`SessionMismatchError`/`PositionError`/`CapacityError` (all `ValueError` subclasses via `StateError`).
- Proposed for Hermes ratification (additive only): P-06-A graph state kinds; P-06-B state-carried decoder trace inputs; P-06-C Whisper decoder KV inputs; P-06-D publisher state record in `bridge.json`.
## Dependencies on other agents
- Hermes: ratify P-06-A…D; own the serialized benchmark/conversion windows and the owner-approval path for pinned checkpoints (CORPUS-10 rows are all `approval=no`); decide any Transformers upgrade for the Qwen3.5/Granite-Hybrid loader gap. This slice claims READY FOR REVIEW at most.
- Agent 02: `ComputationalGraph.state[]` currently carries parameter/buffer kinds (`graph.py:20,305-309`); Agent 06 extends additively via P-06-A (`to_graph_state_entries`) after Hermes ratification.
- Agent 03: publisher must record state ownership/reset semantics per component (P-06-D) and keep explicit-status/X1 discipline; Agent 03 owns `bridge.json` fields.
- Agent 05: component-level hybrid routing with state handoff consumes this contract (its slice routes whole-model alternative only); manual-lock/session interaction with `ModelState` fences needs a joint spec when wiring.
- Agent 09: owns the benchmark window for the prefill/decode plan in the matrix; Agent 10: validation harness outcomes (incl. expected `missing-dependency` Qwen3.5 row) and corpus pinning/license verification.
- Agents 01/03/11 (consumed read-only): ingestion family/task detection, conversion registry/publisher semantics, and library visibility of blocked/stateful records.
## Tests executed
Exact narrow command (per brief; no swift build, no `scripts/test.sh`, no benchmarks, no downloads):

```
cd "${COREML_WORKSPACE}/worktrees/agent-06-arch"
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-06-arch/Python:${COREML_WORKSPACE}/worktrees/agent-06-arch/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_state -v
```

Observed: `Ran 19 tests in 0.001s — OK`, exit code 0. Coverage: fresh-state emptiness; construction rejects (zero/negative/bool dims, bad dtype, empty/non-string owner/session, `recurrent_dim` default); deterministic synthetic step values per layer; prefill→decode contiguous positions [0,1,2]; `append_kv`/`apply_recurrent` primitives; out-of-order + duplicate position rejection; capacity overflow rejection without mutation (digest unchanged); invalid vectors/decay/non-finite rejection; reset restores fresh digest and restarts positions; session-A instance never leaks into session B; every cross-session op (append/step/recurrent/read/snapshot/reset-via-other-session) rejected with digest unchanged; `begin_session` rejects old session and old fence; stale fence after `reset()` rejected; clone starts empty and writes don't touch source; snapshots immutable and detached; `to_dict` INTERFACES shape; graph-entry kinds/names; digest equality iff content equality. No other suites were run (brief constraint).
Installed-library check: Transformers version read from the installed package file in the shared venv site-packages (`transformers/__init__.py:21` = `4.57.3`); `qwen3_5`/`granite_hybrid` absence established by content search over the installed `transformers/models/` tree (0 hits), corroborated by `pyproject.toml:19`, `uv.lock` 4.57.3 pin, `KNOWN-LIMITATIONS.md:18`, `COMPATIBILITY.md:50-51`, CORPUS MULTI-01.
## Measured results
- Observed: 19/19 `test_state` tests pass, exit 0 (0.001 s). Synthetic `append_step` values are fixture arithmetic asserted exactly (e.g. layer-0 recurrent `(2.5, 4.0)` after tokens 1.0→2.0); they measure nothing about model inference.
- Predicted: none. No latency, memory, or ANE prediction is made by this slice.
- Target: prefill/decode timings and state-byte measurements per the plan in `ARCH-MATRIX-06.md` — BLOCKED this slice (no Hermes benchmark window, no approved checkpoint; brief forbids benchmarks).
- Hardware evidence: none attempted. No Core ML conversion or execution was run; Available…Beneficial levels are not claimed for any target. Fallback ≠ Core ML conversion throughout; Qwen3.5 is recorded `missing-dependency`, not supported.
## Acceptance criteria
No numbered 10-criterion list exists in the brief or repo for Agent 06 (searched); the ten below operationalize brief items 1–3 plus the standing evidence rules, and are tracked honestly against that operationalization.
- [x] 1. Evidence matrix covers every named target (dense Qwen/Llama/Mistral, dense Granite separate from Granite 4.0 H Hybrid, MoE, Mamba SSM, ViT, Whisper, Qwen3.5/VLM, CLIP, small latent diffusion) with exact code/config citations (`ARCH-MATRIX-06.md`).
- [x] 2. Installed Transformers version checked in the shared venv (4.57.3, file-verified) and the Qwen3.5 loader gap recorded without inventing support; Granite Hybrid loader absence likewise recorded.
- [x] 3. `ModelState` implements the INTERFACES v0.1 contract `{kvCache?, recurrentState?, shape/dtype, reset semantics, owner component}` (`bridge/state.py`, `to_dict()`).
- [x] 4. Tiny synthetic KV cache: contiguous per-layer append, prefill + decode steps, capacity and position-order guards, immutable snapshots.
- [x] 5. Tiny synthetic recurrent state: per-layer `decay*state + delta` updates with validation, snapshot isolation.
- [x] 6. Positive reset correctness: `reset()` clears KV + recurrent, restores the fresh-state digest, restarts positions, same session keeps working (tested).
- [x] 7. Negative reset/session correctness: session A state never leaks to session B — cross-session ops, wrong-session reset, old session after `begin_session`, stale fences, and clone aliasing all rejected/contained with digests unchanged (tested).
- [x] 8. Prefill/decode measurement plan documented with correctness gate before timing, ladders, state-byte accounting, and controls; no benchmark run attempted.
- [x] 9. No forbidden edits: decoders/encoders/pipeline and all Swift/shared docs untouched; integration points exist only as patch specs P-06-A…D.
- [ ] 10. Real-checkpoint architecture support (conversion + validated execution per target) — BLOCKED: every CORPUS-10 row is `approval=no`/`TO_PIN_AT_APPROVAL` pending owner approval and Hermes windows; Qwen3.5 and Granite 4.0 H additionally blocked on loaders absent from Transformers 4.57.3. No fallback result counts toward this criterion.
## Known limitations
- `bridge/state.py` is a synthetic state container, not wired into any exporter, runner, or Swift path: no real checkpoint's KV/recurrent tensors flow through it yet, and `append_step` arithmetic is fixture-only. Integration requires P-06-B…D landed by Hermes/owners.
- `ModelState.length` reads layer 0; `append_step` refuses to run when layer lengths diverge (mixed raw `append_kv` usage must be leveled first), which is intentional but means partially-filled layers cannot be stepped.
- State is in-memory only: no serialization/persistence of tensors, no cross-process handoff, no threading guarantees claimed. `content_digest()` is a test/diagnostic fingerprint, not a security hash for tensor provenance (floats enter via JSON canonicalization).
- The matrix's loader-presence claims are pinned to installed Transformers 4.57.3 only; an upgrade could change loader availability (notably Qwen3.5, Granite Hybrid) without changing any local validator behavior.
- Diffusion coverage is a zero-state spec: there is no code path, fixture, or diagnostic runnable today; the matrix records the component/state questions rather than pretending a route exists.
## Blockers
- **Owner approval + Hermes windows (criterion 10):** all real-checkpoint conversion/execution/benchmark evidence needs pinned, approved checkpoints (CORPUS-10) and serialized Hermes windows; brief forbids downloads/benchmarks this slice.
- **Loader dependency:** Qwen3.5 (`qwen3_5`) and Granite 4.0 H Hybrid (`granite_hybrid`) have no implementation in installed Transformers 4.57.3; upgrading is an owner/Hermes dependency decision outside this slice. Recorded as `missing-dependency`/`untested-blocked`, never as support.
- **Lead-coordinated wiring:** P-06-B (state-carried decoder trace), P-06-C (Whisper KV inputs), P-06-D (publisher state record) touch Hermes-owned/flow files; until landed and re-verified, no integrated app behavior changes.
- No paid services, downloads, signing, or releases are needed for this slice itself.
## Remaining work
- Hermes review of `bridge/state.py` contract + P-06-A graph kinds; Hermes re-run of `test_state` in the serialized baseline.
- Land P-06-A…D in sequence: graph `kv_cache`/`recurrent_state` kinds → state-carried decoder trace behind the matrix's parity gate → Whisper decoder KV → publisher/Swift reset wiring, each with paired regression tests.
- Synthetic diagnostics next (no downloads): tiny Mamba fixture generic-trace parity; tiny MoE fixture router/trace probe — both in Hermes-approved windows per resource locks.
- On owner approval of pinned checkpoints: dense-family real rows (GEN-01…10) first, then Granite 4.0 H / MoE / Mamba / Qwen3.5 (post-loader-decision) / diffusion component inventory, each keeping blocked/failed outcomes in denominators.
- Execute the prefill/decode measurement plan with Agent 09 in a Hermes benchmark window; fill observed columns separately from predictions/targets.
## Reproduction instructions
From a clean worktree at the branch tip:

```
cd "${COREML_WORKSPACE}/worktrees/agent-06-arch"
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-06-arch/Python:${COREML_WORKSPACE}/worktrees/agent-06-arch/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_state -v
```

Expected: `Ran 19 tests … OK`, exit code 0. Requires only the shared venv's Python (stdlib only); no network, downloads, Swift build, or benchmarks. Installed-Transformers spot-check: read `__version__` at line 21 of the site-packages `transformers/__init__.py` reachable from that interpreter and search installed `transformers/models/` for `qwen3_5` (0 hits expected).
## Commit hashes
- Base: `07a3bbbb5ce3d7eb5d4d00dfe1362e39cd791011` (integration tip carrying the brief; HEAD verified before start and before commit).
- Agent-06 tip: the commit on `feature/06-architectures` containing this file — full hash is returned in the agent handoff summary and verifiable with `git rev-parse HEAD` in the worktree (self-reference avoided).
