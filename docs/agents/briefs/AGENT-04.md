# Agent 04 brief — Apple Neural Engine Optimization (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-04-ane`
Branch: `feature/04-ane-optimization` (Hermes fast-forwards it to the
integration tip carrying this brief; verify HEAD + clean status first).
Read first (in worktree): `docs/MASTER-STATUS.md`, `docs/INTERFACES.md`
(R2.5, R3.5 ownership), `ANE-VERIFICATION.md`, `docs/PERFORMANCE.md`,
`docs/KNOWN-LIMITATIONS.md`, `Python/bridge/graph.py` (Agent 02 schema 0.1,
`cgf1:`), `Python/bridge/graph_capture.py`.

Owned: new `Python/bridge/ane_opt*.py`, new `Python/tests/test_ane_opt*.py`,
`docs/agents/AGENT-04.md`, optional `docs/agents/ANE-RESEARCH-04.md`.
Forbidden: `pipeline.py`, shared docs (`INTERFACES.md`, `MASTER-STATUS.md`),
other agents' files, Instruments, benchmarks, downloads, swift builds,
`scripts/test.sh`, private APIs, weakened security settings.

Ownership (R2.5/R3.5): Agent 07 owns the canonical `OptimizationCandidate`
and `PrecisionProfile` schemas. You CONSUME that contract and add only
additive ANE-transform metadata. Do NOT define a competing candidate
schema; escalate conflicts to Hermes in your status doc.

Prior evidence (documented, not re-verified this session): M1 ViT probe
b1 CPU 0.124 vs CPU+ANE 0.232 ms; b4 0.374/0.396; b16 1.080/0.943
(~12.7% at b16, no variance published). Authorized compute plan preferred
ANE for 54/56 ops = **Planned only**; runtime attribution UNVERIFIED.
Never claim Verified or Beneficial without attributable trace evidence.
Hardware levels: Available<Compatible<Requested<Planned<Verified<Beneficial.

Slice:
1. Research memo mapping Apple's "Deploying Transformers on the Apple
   Neural Engine" + Core ML Tools/WWDC guidance onto this repo's ViT graph
   (9 reshapes / 9 transposes per ANE-VERIFICATION.md): which patterns apply,
   which do not, and why.
2. Implement ≥1 (target 3) repository-name-free, pattern-based graph/tensor
   transforms as pure functions (e.g. redundant transpose elimination,
   linear→channels-first conv equivalence), original candidate untouched.
3. Mathematical + numerical equivalence tests per transform, positive AND
   negative (a non-equivalent pattern must be left unchanged). Consume
   Agent 02 graph 0.1 / `cgf1:`; express results as additive metadata on
   the Agent 07 candidate contract (if 07's schema is not yet merged,
   define your metadata as a clearly-marked additive proposal, not a
   competing schema definition).

BLOCKED this slice (state explicitly, do not fake): matched original-vs-
transformed benchmarks, regression-rejection on hardware, physical ANE
verification, ≥1 pretrained reproducible benefit — all pending a serialized
Hermes window. Track all 10 handoff criteria honestly.

Tests (narrow only): `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest <your test module>`;
record exact command, counts, exit code.
Report in `docs/agents/AGENT-04.md` mandated format (READY FOR REVIEW at
most, never ACCEPTED; observed/predicted/target separated; fallback never
counts as Core ML conversion). Commit only owned explicit paths (never `-A`).
Return tip hash, files changed, exact tests, blockers.
