# Agent 10 brief — Independent Validation / Compatibility (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-10-validation`
Branch: `feature/10-validation` at `e83e60c54754c9b76636f0c47c96ecfa58607ca8`
Work only there. You are the independent quality authority: challenge other
agents and recommend rejection; Hermes retains final ACCEPTED.
Read `VALIDATION.md`, `COMPATIBILITY-PLAN.md`, `docs/COMPATIBILITY.md`,
`docs/KNOWN-LIMITATIONS.md`, `docs/INTERFACES.md`.

Owned: `docs/agents/AGENT-10.md`, `docs/agents/CORPUS-10.csv` (draft only),
worktree `docs/COMPATIBILITY.md`, new `Python/tests/test_validation_harness*.py`.
Forbidden: fixing product code to make tests pass, downloads, editing other
agents' status docs, swift builds / full `scripts/test.sh` (request a
serialized Hermes window in the report; the documented prior 39-Python /
24-Swift claims are UNREVERIFIED this session until rerun).

Slice:
1. Claim-by-claim audit of README.md / ROADMAP.md / VALIDATION.md vs code,
   with discrepancy severity.
2. Draft >=40-row metadata corpus manifest: text generation 10,
   embeddings/classification 8, vision 6, audio 5, multimodal 5,
   hybrid/MoE/state-space 6. Held-out set marked; unknown sizes labeled as
   estimates; every row `approval=no` (owner approval required before any
   download). Include stress cases: MiniLM, Granite 4.0 H Tiny, Google ViT,
   Whisper Tiny, Qwen3.5-0.8B.
3. Validation harness skeleton: source-vs-converted comparison requiring
   pre-registered tolerance, exact pinned revision, independently generated
   source outputs, plus failure-injection / corrupt-checkpoint /
   cancellation / offline test plan; synthetic positive + negative tests.
Failed and blocked models stay in every denominator; real-checkpoint and
synthetic results reported separately.

Tests (narrow only): shared venv
`${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python`,
`PYTHONPATH=<worktree>/Python:<worktree>/Python/tests`.
Report in `docs/agents/AGENT-10.md` mandated format, READY FOR REVIEW at
most. Commit owned paths only. Return tip hash, files, tests, blockers,
and top discrepancies.
