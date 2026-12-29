# Agent 03 brief — Generalized Core ML Compiler (P0)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-03-compiler`
Branch: `feature/03-coreml-compiler` at `e83e60c54754c9b76636f0c47c96ecfa58607ca8`
Work only there. Read `docs/INTERFACES.md` (ConversionPlan/ConversionResult
yours), `docs/MASTER-STATUS.md`, `Python/bridge/pipeline.py`.

Owned: new `Python/bridge/convert*.py` (registry/planner/failure classes),
new `Python/tests/test_convert*.py`, `docs/agents/AGENT-03.md`.
`pipeline.py` is lead-coordinated: do NOT edit it — put an exact patch spec
in the status doc. Forbidden: shared docs, other agents' files.

Slice:
1. Audit `pipeline.convert` branching (ML Program, `*-direct`, FP32 retry,
   source fallback) and document it.
2. Implement strategy registry + ConversionPlan/ConversionResult schemas +
   failure taxonomy (capture, unsupported-op with op name, shape, precision,
   resource, tool-version, validation), a no-identical-retry guard, and
   full-vs-partial classification kept independent.
3. Fake-strategy unit tests, positive + negative: full, partial,
   unsupported-op classified (not silently dropped), validation-failed NOT
   promoted. A generated `.mlpackage` alone is not completion; fallback
   success is not conversion coverage. Do not claim real pretrained results.

Tests (narrow only): shared venv at
`${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python` with
`PYTHONPATH=<worktree>/Python:<worktree>/Python/tests`.
No swift build, no `scripts/test.sh`, no downloads, no large conversions.

Report in `docs/agents/AGENT-03.md` mandated format, READY FOR REVIEW at
most. Commit owned explicit paths only. Return tip hash, files, tests, blockers.

## Wave 3 addendum (Hermes, after Agents 01/02/10 merged at 8d75846)
- Consume Agent 02's `Python/bridge/graph.py` ComputationalGraph schema 0.1,
  `cgf1:` fingerprint, and `Python/bridge/graph_capture.py` `CaptureError`.
  Live ONNX capture remains BLOCKED (onnx absent); fake-proto support is not
  live capture. `wf2` is proposal-only; `wf1:` is untouched.
- Consume Agent 01's `Python/bridge/ingest.py` diagnostics only under R1–R4
  in `docs/INTERFACES.md`: inspection `status=None` is never persisted;
  published `format` = exporter mode, weight format goes in `weightFormat`;
  metadata digest is never the publisher content hash.
- **X1 (Major):** your `pipeline.py` patch spec must include the explicit-
  status fix for unvalidated text packages (`pipeline.py:132-135` +
  Swift `Model.swift:91` default) with a regression test spec. Still do not
  edit `pipeline.py` yourself.
