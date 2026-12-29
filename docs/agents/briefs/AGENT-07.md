# Agent 07 brief — Quantization and Numerical Optimization (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-07-quant`
Branch: `feature/07-quantization` (Hermes fast-forwards it to the integration
tip carrying this brief; verify HEAD + clean status first).
Read first (in worktree): `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`
(R2.5, R3.5 ownership), `docs/PERFORMANCE.md`, `docs/KNOWN-LIMITATIONS.md`,
`Python/bridge/optimization.py`, `scripts/quantization-probe.py`,
`Python/bridge/convert.py` (Agent 03 plan/result + publisher guards).

Owned: `Python/bridge/optimization.py` (audit-first; additive edits ok),
new `Python/bridge/quant*.py`, new `Python/tests/test_quant*.py` (additive
`test_optimization.py` tests if appropriate), `docs/agents/AGENT-07.md`.
Forbidden: mutating original artifacts/checkpoints, downloads, swift builds,
`scripts/test.sh`, benchmarks, shared docs, other agents' files.

Ownership (R2.5/R3.5): YOU own the canonical `PrecisionProfile` and
`OptimizationCandidate` schemas. Agent 04 consumes them and adds only
additive ANE metadata. Keep schemas additive/versioned; Hermes ratifies.

Prior probe evidence (documented in VALIDATION.md, NOT re-verified this
session — cite as such): small BERT int8 + mixed passed 8 synthetic + 8 fixed
text checks; int4 rejected after a held-out label flip; accepted copies were
NOT shown faster. Correctness precedes optimization; smaller is never
assumed faster.

Slice:
1. Audit `optimization.py` + `quantization-probe.py` + encoder precision
   handling; record gaps vs the contracts above.
2. Implement canonical `PrecisionProfile` (weights/activations/state
   precisions separately + sensitive-layer overrides) and
   `OptimizationCandidate` (base artifact digest, transform/precision id,
   candidate artifact, validation verdict, benchmark ref; original immutable).
3. Task quality-gate evaluator with pre-registered thresholds and
   calibration/eval split enforced in the API: classification label +
   probability divergence, embedding cosine similarity, generation logit
   divergence / perplexity interface, ASR WER, vision label agreement.
   Reject-on-failure + rollback-to-last-validated decision logic.
4. Synthetic positive + negative tests, including an int4-style label-flip
   rejection reproducing the probe lesson.

BLOCKED this slice (state explicitly): real quantization runs, cross-modality
real-checkpoint quality results, benchmark comparisons — pending serialized
Hermes windows / owner-approved corpus. Track all 11 handoff criteria honestly.

Tests (narrow only): `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest <your test module>`;
record exact command, counts, exit code.
Report in `docs/agents/AGENT-07.md` mandated format (READY FOR REVIEW at
most, never ACCEPTED; observed/predicted/target separated). Commit only
owned explicit paths (never `-A`). Return tip hash, files changed, tests, blockers.
