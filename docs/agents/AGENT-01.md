# Agent 01 — Universal Model Ingestion
## Status
READY FOR REVIEW — agent claim only; Hermes (lead/integration) owns the final verdict. No conversion is claimed by this slice.
## Assigned objective
Universal Model Ingestion (P0). Primary contract(s): ModelManifest v0.1 (docs/INTERFACES.md, Hermes-owned; proposed changes below, file not edited). Slice: audit `Python/bridge/source.py` `inspect()` vs ModelManifest v0.1; deliver metadata-only local inspection producing a ModelManifest dict (single safetensors; sharded via `model.safetensors.index.json` inventoried without loading weights; missing-tokenizer vision case as actionable diagnostic, not a crash; GGUF/MLX/quantized/custom-code `auto_map` recognized-but-unsupported diagnostics); positive + negative fixture tests (>=10 local metadata fixtures, path to 30 listed); no downloads; never `trust_remote_code`; never execute repository code.

Worktree verified before start: `${COREML_WORKSPACE}/worktrees/agent-01-ingestion`, branch `feature/01-model-ingestion`, HEAD `e83e60c54754c9b76636f0c47c96ecfa58607ca8`, clean status.
## Architecture decisions
- Additive new module `Python/bridge/ingest.py` (stdlib only: `hashlib`, `json`, `platform`, `re`, `importlib.metadata`, `pathlib`). No change to `Python/bridge/source.py`: existing pipeline/worker callers and tests depend on `inspect()` raising `ValueError` with its 9-key metadata, so a breaking change there was not needed for this slice; wiring `ingest` into the pipeline is remaining work for Hermes/Agent 03. Justification recorded here per brief.
- Content problems return a `blocked` manifest with structured `diagnostics[]` (`{code, severity: error|warning, message, action}`) instead of raising. Only caller errors raise `ValueError`: path missing or not a directory. This keeps unsupported models listable with a diagnostic (ModelLibraryRecord rule) rather than crashing inspection.
- **Proposal P1 (status semantics):** v0.1 enum is `full/legacy/hybrid/alternative/blocked`. Blocked inspections use `"blocked"`. Ready-but-not-converted inspections use `status=None` plus additive `ingestionStatus="ready"`, `validated=False`, `components=[]`. `"full"` would falsely claim a validated Core ML conversion and `"alternative"` would falsely claim runnable fallback; the publisher (`bridge/pipeline.py`) remains the authority that sets final `status`/`components` in `bridge.json`. Hermes to ratify (add an inspected/ready enum value, or accept null pre-conversion).
- **Proposal P2 (format semantics):** in this manifest `format` names the *weight* format (`safetensors`, `safetensors-sharded`, `gguf`, `mlx`, `pytorch`, `unknown`). `bridge.source.inspect()` uses `format` for exporter mode (`mlprogram`, `*-direct`, `needs-tools`, `source-only`); the publisher still owns the published meaning. Hermes to ratify or rename.
- **Proposal P3 (revision digest):** plain local folders get `revision="sha256-"+digest` over sorted `name+size` inventory (metadata digest, no weight bytes read). `bridge.pipeline.register()` later recomputes a content digest over the retained staged file set at publish time; its result remains authoritative for a retained bundle. HF-cache layouts (`models--org--name/snapshots/<40-hex>`) pin the 40-hex commit, mirroring `bridge.source.Source`. Hermes to ratify the inspection-time basis.
- **Proposal P4 (files shape):** `files[]` is sorted top-level filenames (`[String]`, matching Swift `ModelDetails.files`), plus additive `fileDetails[]` `{name, bytes, role}` used to prove sharded inventory. `diagnostics[]`, `ingestionStatus`, `weightFiles`, `sharded`, `quantized`, `customCode`, and `model_type` (alias of `family`) are additive proposals.
- `schema` follows the existing publisher convention (1 = text tasks, 2 = media tasks), matching `bridge.json` schema 1/2 readability in Swift `LocalModel`.
- MLX/GGUF recognition is heuristic and documented as such: GGUF = any `*.gguf`; MLX = mlx-named weight files / `weights.safetensors` / `weights.npz`, or mlx-lm-style config `quantization{group_size,bits}`. An unquantized MLX safetensors named `model.safetensors` is indistinguishable from a Transformers checkpoint by metadata alone (known limitation).
- Task auto-detection mirrors `bridge.source.inspect()` logic (including the generation family tuple from `bridge.decoders.SUPPORTED_MODELS`, duplicated to stay dependency-free) but deliberately does **not** run adapter `validate_config()`: exporter acceptance is a later stage, not ingestion. `ingestionStatus="ready"` means metadata is complete, never that conversion will succeed.
## Implemented functionality
Audit of `bridge.source.inspect()` vs ModelManifest v0.1 (observed in code at e83e60c):

| v0.1 field | `source.inspect()` today | Gap | `bridge/ingest.py` |
|---|---|---|---|
| schema | absent (pipeline publish sets 1 text / 2 media) | inspection dict is not a full manifest | sets 1/2 by task (P4) |
| repository | yes (local dir name / Hub id) | — | local name or HF-cache `org/name` |
| revision | `"local"` for plain folders; 40-hex for Hub/cache | contract wants `sha256-` for local at manifest level; `pipeline.register()` fixes it only later, over retained contents | `sha256-` metadata digest; 40-hex for cache (P3) |
| family/model_type | `family` only | alias ambiguity | both keys, same value |
| task | auto-detect, coupled to adapter validation | exporter limits conflated with ingestion (source-only workaround) | same auto heuristics, metadata-only; explicit override supported |
| length | validated 2..512 by raising | caller gets no manifest | diagnostic `invalid_length` / `context_exceeds_config` (text) |
| vocabSize | required-valid for text (raise); 0 for media | no diagnostic object | 0 sentinel (mirrors media), error diagnostic for text |
| padID | defaults (roberta=1 else 0), validated by raising | — | diagnostic `invalid_pad_id` |
| format | exporter mode | weight format unrecognized | weight format (P2) |
| weightBytes | sums staged weights **including index JSON size** (`weights()` returns index first) | inflated for sharded | unique shards only, index excluded |
| files | returned as 3rd tuple element, not in metadata; Swift `ModelDetails.files` never set by inspect | no inventory in dict | `files[]` + `fileDetails[]` |
| tools | absent; `register()` adds at publish | — | added at inspection via `importlib.metadata` (no package imports) |
| components | absent; publish sets | — | always `[]` (nothing converted yet) |
| status | absent; publish sets full/alternative/blocked… | pre-conversion state undescribed | `"blocked"` or `None`+`ingestionStatus` (P1) |
| diagnostic | `ValueError` strings only; publish sets a string | blocked models cannot be listed from inspection | `diagnostics[]` + singular headline `diagnostic` |
| validated | absent; publish sets | — | always `False` |
| hasSource | absent; publish sets `True` (retained copy) | meaning differs | `True` iff weight-ish files present locally (flagged difference) |

Behavioral gaps found: (1) all content failures raise — custom code, quantized, adapter, missing tokenizer/vocab, bad shard index — so no blocked manifest exists at inspection stage; (2) GGUF/MLX/PyTorch-bin are not named: they fall through `Source.weights()` to a generic “No model.safetensors…” error (quantization is caught only via config keys); (3) media tasks silently accept a missing tokenizer and any subset of processor files (see `test_modalities.py::test_inspection_does_not_require_tokenizer_for_vision_or_audio`) with no actionable diagnostic; (4) `source.py` imports the converter adapters at module load and its Hub path performs network calls in `Source.__init__` — ingestion is coupled to converter deps and is not local-only by construction; (5) shard-name validation in `Source.weights()` (existing top-level `*.safetensors`) is sound and is mirrored, split into `invalid_shard_index` vs `shard_missing` codes.

New functionality (demonstrated by tests): `ingest.inspect_local(path, *, task="auto", length=128)` (alias `inspect_model`) inventories a local folder (top-level files only), reads only `config.json` / shard index capped at 16 MiB, never reads weight bytes, never imports model code, and returns a JSON-serializable ModelManifest dict. Covered: single safetensors; sharded index inventory (unique shards, duplicate `weight_map` entries collapsed, index bytes excluded from `weightBytes`); HF-cache pinning; deterministic metadata revision; auto/explicit task detection; vision-without-tokenizer as `tokenizer_not_present` warning (ready) vs missing-processor error (blocked), text-without-tokenizer as blocked `missing_tokenizer`, imageText-without-tokenizer as warning; GGUF (with or without config), MLX (config-quant and mlx-named), quantized (`quantization_config`), PyTorch-bin, custom-code `auto_map` (with a `.py` fixture that would create a marker file if executed — asserted not executed), ignored `.py` warning, adapter, traversal/missing-shard index errors, invalid/missing/oversized config, missing weights, invalid vocab/pad/length/task, context-vs-config limit, both-single-and-sharded warning.
## Files modified
- `Python/bridge/ingest.py` (new) — metadata-only ModelManifest inspection.
- `Python/tests/test_ingest.py` (new) — 30 test methods of local metadata fixtures.
- `docs/agents/AGENT-01.md` (this file).
- Not modified (by design): `Python/bridge/source.py`, `docs/INTERFACES.md`, `docs/MASTER-STATUS.md`, all other agents' files. No `.venv*`, `Models/`, `dist/`, `.build/` touched.
## Public interfaces
- `bridge.ingest.inspect_local(path, *, task="auto", length=128) -> dict` (alias `inspect_model`). Raises `ValueError` only for missing/non-directory path.
- Returned ModelManifest keys: `schema, repository, revision, family, model_type, task, length, vocabSize, padID, format, weightBytes, weightFiles, sharded, quantized, customCode, files, fileDetails, tools, components, status, ingestionStatus, diagnostic, diagnostics, validated, hasSource` (semantics/proposals P1–P4 above).
- Diagnostic codes: `adapter_unsupported, missing_config, config_too_large, invalid_config, missing_model_type, invalid_architectures, custom_code_unsupported, invalid_task, invalid_length, context_exceeds_config, invalid_vocab_size, invalid_pad_id, missing_tokenizer, tokenizer_not_present, missing_processor, code_files_ignored, unsupported_format_gguf, unsupported_format_mlx, both_single_and_sharded, shard_index_too_large, invalid_shard_index, shard_missing, unsupported_format_pytorch, missing_weights, quantized_unsupported`.
## Dependencies on other agents
- Hermes: ratify proposals P1–P4 (status-ready semantics, `format` meaning, revision basis, additive fields) in INTERFACES.md; decide pipeline wiring.
- Agent 03 (compiler/publisher): consume `ready` manifests and own final `bridge.json` status/components/format; `source.inspect()` remains the live path until wired.
- Agent 10 (validation/corpus): owner-approved pinned real-checkpoint fixtures (see Remaining work) — downloads blocked without approval.
- Agent 02 (graph IR): downstream consumer of `ready` inspections. Agent 05 (runtime): future alternative-engine handling for GGUF/MLX diagnostics; fallback never counts as conversion here.
## Tests executed
Exact narrow command (per brief; no swift build, no `scripts/test.sh`, no benchmarks, no downloads):

```
cd "${COREML_WORKSPACE}/worktrees/agent-01-ingestion"
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python:${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_ingest
```

Observed: `Ran 30 tests in 0.096s — OK`, exit code 0 (shared venv Python 3.11.14). 30 test methods cover 28 distinct local fixture directories plus parameterized variants (invalid vocab/pad/length/task): single, sharded, HF-cache, revision-stability, generation, explicit-task, both-single-and-sharded, vision×2, text-no-tokenizer, imageText-no-tokenizer, GGUF×2, MLX×2, quantized, pytorch-bin, custom-code execution-safety, python-ignored, adapter, traversal-index, missing-shard, invalid-JSON config, missing-config, missing-weights, context-exceeds, oversized-config. No other test suites were run (brief constraint; `source.py` untouched).
## Measured results
- Observed: 30/30 `test_ingest` tests pass, exit 0, 0.096s wall for the suite run quoted above. Weight files in fixtures are garbage bytes, proving inspection uses only names/sizes/index JSON.
- Predicted: none. No latency/ANE/conversion prediction is made by this slice.
- Target: >=10 local metadata fixtures — observed 28 fixture directories / 30 test methods (synthetic metadata fixtures; zero real checkpoints, zero downloads).
- Hardware evidence: none attempted. No Core ML conversion, execution, or fallback runtime was run; `validated=False` and `components=[]` always, so nothing here counts as conversion coverage. Levels Available…Beneficial: not applicable / not claimed.
## Acceptance criteria
- [x] Worktree/branch/HEAD verified (`feature/01-model-ingestion` @ `e83e60c54754c9b76636f0c47c96ecfa58607ca8`), clean before start, work only there.
- [x] `source.py` `inspect()` audited vs ModelManifest v0.1; gaps recorded in Implemented functionality table above.
- [x] Metadata-only ModelManifest dict for local single-safetensors folder (full-manifest shape test).
- [x] Sharded safetensors via `model.safetensors.index.json` inventoried without loading weights (garbage-byte shards pass; index bytes excluded from `weightBytes`).
- [x] Missing-tokenizer (vision) case returns actionable diagnostic, not a crash (warning + processor guidance); missing processor for vision is a blocked diagnostic; text missing-tokenizer is blocked with remediation.
- [x] GGUF recognized-but-unsupported diagnostic (with and without config).
- [x] MLX recognized-but-unsupported diagnostic (mlx-lm config quantization and mlx-named files; heuristic limits documented).
- [x] Quantized (`quantization_config`) recognized-but-unsupported diagnostic.
- [x] Custom-code (`auto_map`) recognized-but-unsupported; repository `.py` never executed (marker-file test); no `trust_remote_code` anywhere in the new module (stdlib local-only by construction).
- [x] Positive + negative fixture tests, >=10 local metadata fixtures (30 test methods / 28 fixture dirs).
- [x] No downloads, no `swift build`, no `scripts/test.sh`, no benchmarks; narrow unittest only, exact command + counts + exit 0 recorded.
- [x] `source.py` unchanged with justification (additive module; wiring left to Hermes/Agent 03).
- [x] Status doc in mandated format, READY FOR REVIEW at most; observed/predicted/target separated; commit restricted to owned explicit paths (see Commit hashes).
- [ ] 30 **real pretrained** checkpoint fixtures — BLOCKED: needs owner-approved pinned corpus (Agent 10 list); no downloads permitted in this slice. Path to 30 listed under Remaining work.
- [ ] Hermes ratification of proposals P1–P4 (ready-status semantics, `format` meaning, revision basis, additive fields) — unchecked pending Hermes; `docs/INTERFACES.md` not edited by this agent.
- [ ] Pipeline/worker wiring of `ingest.inspect_local` (replace/augment `source.inspect()` diagnostics) — outside this slice; unchecked.
## Known limitations
- Top-level files only (mirrors `Source.sizes` `iterdir()`); weights in subdirectories are not inventoried. Symlinked snapshot files are followed for size.
- Tokenizer/processor contents are not parsed or validated (presence only); vocab-ID agreement is still checked later by `pipeline.convert()`.
- Inspection-time `sha256-` revision is a name+size metadata digest, not `pipeline.register()`'s content hash (P3); same-size content swaps do not change it.
- MLX detection is heuristic (see Architecture decisions); GGUF/MLX/quantized/custom-code manifests are blocked diagnostics only — no conversion or fallback execution is attempted or implied.
- `vocabSize` surfaces top-level `vocab_size` only; nested `text_config` vocab (e.g. CLIP) yields the 0 media sentinel, mirroring `source.inspect()`.
- Generation family tuple is duplicated from `bridge.decoders.SUPPORTED_MODELS` to keep ingestion dependency-free; keep in sync until wired through a shared constant.
- Invalid non-int `length` values surface as `length=0` in a blocked manifest (diagnostic present); blocked records are terminal for Swift `LocalModel` parsing, but publishers must not promote them.
## Blockers
- Owner approval required for any real-checkpoint downloads / pinned 30-fixture corpus (Agent 10) — blocks the “30 real fixtures” criterion only.
- Hermes decisions on proposals P1–P4 block freezing the manifest semantics, not this review.
## Remaining work
Path to 30 real pretrained fixtures (all pending owner-approved pinned revisions + file lists, Agent 10-owned; counts sum to 30): 8 ready text checkpoints (BERT, DistilBERT, RoBERTa, GPT-2, Llama, Qwen2, Qwen3, Mistral/Granite-class), 4 sharded variants (2-shard and multi-shard encoders/decoders, HF-cache layout), 4 media checkpoints (ViT image classification, Wav2Vec2 audio classification, Whisper speech, CLIP image-text) including no-tokenizer variants, 4 recognized-unsupported (GGUF, MLX, GPTQ/AWQ-quantized, custom-code `auto_map`), 4 malformed (adapter-only, PyTorch-bin, missing shard, invalid index/config), 3 tokenizer/processor-absence variants, 3 Hub-cache/symlink layout variants. Synthetic metadata fixtures for every one of these shapes already exist in `test_ingest.py` and can be swapped for pinned real snapshots without API change.
Next engineering steps (for Hermes sequencing): ratify P1–P4; wire a diagnostics-preserving path from `ingest` into `pipeline.convert()`/worker `inspect` without breaking schema-1/2 `bridge.json` readability; decide GGUF/MLX hand-off to Agent 05 alternative runtimes (reported as alternative execution, never conversion).
## Reproduction instructions
From a clean worktree at the branch tip:

```
cd "${COREML_WORKSPACE}/worktrees/agent-01-ingestion"
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python:${COREML_WORKSPACE}/worktrees/agent-01-ingestion/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_ingest
```

Expected: `Ran 30 tests … OK`, exit code 0. Requires only the shared venv; no network, no downloads, no Swift build.
## Commit hashes
- Base: `e83e60c54754c9b76636f0c47c96ecfa58607ca8` (integration tip at dispatch).
- Agent-01 tip: the commit on `feature/01-model-ingestion` containing this file — full hash is returned in the agent handoff summary and verifiable with `git rev-parse HEAD` in the worktree (self-reference avoided).
