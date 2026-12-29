# Agent 01 brief — Universal Model Ingestion (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-01-ingestion`
Branch: `feature/01-model-ingestion` at `e83e60c54754c9b76636f0c47c96ecfa58607ca8`
Work only there; verify `git rev-parse HEAD` and clean status first.
Read first (in worktree): `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`
(ModelManifest is yours; Hermes-owned — propose changes, never edit),
`docs/ARCHITECTURE.md`, `docs/KNOWN-LIMITATIONS.md`, `README.md`, `VALIDATION.md`.

Owned: new `Python/bridge/ingest*.py`, new `Python/tests/test_ingest*.py`,
`docs/agents/AGENT-01.md`. `Python/bridge/source.py` only if a change is
needed and justified in the status doc.
Forbidden: `main`/`integration`, `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`,
other agents' files, `.venv*`, `Models/`, `dist/`, `.build/`.

Slice:
1. Audit `Python/bridge/source.py` `inspect()` vs ModelManifest v0.1; record gaps.
2. Metadata-only inspection producing a ModelManifest dict for local fixture
   dirs: single safetensors; sharded via `model.safetensors.index.json`
   inventoried without loading weights; missing-tokenizer case (vision) as an
   actionable diagnostic, not a crash; GGUF / MLX / quantized / custom-code
   (`auto_map`) recognized-but-unsupported diagnostics.
3. Positive + negative fixture tests, >=10 local metadata fixtures; list the
   path to 30. No downloads. Never `trust_remote_code`; never execute
   repository code.
Track every handoff acceptance criterion in AGENT-01.md, checked only where
demonstrated; BLOCKED items stay unchecked with reasons.

Tests (narrow only): `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest <your test module>`
No swift build, no `scripts/test.sh`, no benchmarks, no downloads.

Report: fill `docs/agents/AGENT-01.md` in the mandated format (status
READY FOR REVIEW at most, never ACCEPTED; observed/predicted/target kept
separate; fallback never counts as Core ML conversion). Commit only owned
paths with explicit `git add <paths>` (never `-A`).
Return: branch tip hash, files changed, exact test command + counts + exit
code, blockers. Honest BLOCKED beats fabricated progress.
