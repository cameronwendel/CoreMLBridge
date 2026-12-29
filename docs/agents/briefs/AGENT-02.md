# Agent 02 brief — Computational Graph / IR (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-02-graph-ir`
Branch: `feature/02-graph-ir` at `e83e60c54754c9b76636f0c47c96ecfa58607ca8`
Work only there. Read `docs/INTERFACES.md` (ComputationalGraph +
WorkloadFingerprint yours), `docs/MASTER-STATUS.md`, `docs/ARCHITECTURE.md`.

Owned: new `Python/bridge/graph*.py`, new `Python/tests/test_graph*.py`,
`docs/agents/AGENT-02.md`. No edits to `encoders.py`/`decoders.py`/
`pipeline.py` (exact patch specs in status doc only).
Forbidden: shared docs, other agents' files, `.venv*`, `Models/`, `dist/`, `.build/`.

Slice:
1. Compare FX / torch.export / TorchScript / ONNX / Core ML MIL capture on
   tiny synthetic torch modules (linear/attention-like, vision conv, audio
   conv, two-branch multimodal) using the shared venv. No new installs.
2. Implement versioned JSON ComputationalGraph normalization: nodes, edges,
   attrs, dtype, shape where each dim is distinctly `fixed | dynamic(name) |
   unknown`, state[], component boundaries, capture method, unsupportedOps[],
   and a reproducible fingerprint.
3. Structured capture-failure error; fingerprint reproducibility test (same
   model twice = same hash); one unseen tiny architecture analyzed with no
   repository-name-specific code.
Track all handoff acceptance criteria honestly; document the interfaces
Agents 03/04/07/08 consume.

Tests (narrow only): `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest <your test module>`
No swift build, no downloads, no benchmarks.

Report in `docs/agents/AGENT-02.md` mandated format, READY FOR REVIEW at
most, never ACCEPTED. Commit owned paths only (explicit add, never `-A`).
Return tip hash, files, exact tests, blockers.
