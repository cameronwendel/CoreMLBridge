# Agent A brief — Wave 6A compiler slice (P-03b/P-03c)

Baseline: see `docs/wave6/INTEGRATION.md` frozen tip (commit containing this brief).
Worktree: `../worktrees/wave6-compiler`, branch `wave6/compiler`.

## Owned paths (only writer)
- `Python/bridge/pipeline.py`, `convert.py`, `graph.py`, `graph_capture.py`, `ane_opt.py`
- `Python/tests/test_convert.py`, `test_pipeline.py`, `test_graph.py`, `test_graph_capture.py`, `test_ane_opt.py` (new test files under `Python/tests/` also A-owned)

## Forbidden
Hermes-owned shared files (`Python/worker.py`, all `Sources/**`, `docs/MASTER-STATUS.md`,
`docs/wave6/*` except this brief), runtime-owned files, pushing, downloads, installs,
Swift builds/tests, full Python suite, benchmarks, real-checkpoint conversions.
Return patch specs for anything Hermes-owned you need.

## Task (TDD, bounded slice)
1. Bind the existing `StrategyRegistry` (`convert.py:447`, spec-only today) into the
   live text conversion path in `pipeline.py:convert`: bound callables wrap the
   existing adapters (`encoders`/`decoders` MLProgram, `bert_native`/`decoder_native`
   direct) so app-initiated conversion executes plans from `plan_candidates` +
   `run_with_retries`. Preserve current supported-model behavior and the modality path.
2. No identical retry: `cps1:` signature guard must prevent the D-NR1 repeat
   (FP32-auto followed by FP32 retry for BERT/RoBERTa). Failed strategy → actionable
   `FailureInfo` diagnostic → next *different* viable strategy → validated source
   fallback (`text_fallback`) preserved, reported as `alternative`, never conversion.
3. Record outcomes: publish via existing guards (`assert_publishable`,
   `published_status_fields`, X1 explicit status). Write sidecar
   `conversion-record.json` in the output folder: plan signature, strategy id,
   precision, attempts (per `_attempt_record`), outcome, validation status, failures,
   fallback. Sidecar is additive; `bridge.json` schema 1/2 unchanged in shape except
   existing explicit-status behavior. Swift must still decode (Hermes verifies).
4. P-03c persistence: when a graph is captured on the path, persist it with
   `dumps_graph` to sidecar `graph.json` and prove `loads_graph` round-trip +
   fingerprint (`cgf1:`) equality in tests. If no capture point exists on the live
   path, say so with evidence and persist only what actually ran — do not fabricate.
5. Tests first: failing tests for (a) registry bound + strategy recorded,
   (b) identical-retry prevention, (c) failed→alternative distinction,
   (d) unvalidated package still blocked (X1 regression preserved),
   (e) graph persistence round-trip if captured. Use existing fake/tiny fixtures only.

## Verify (narrow only, from worktree root)
```
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Python:$PWD/Python/tests" \
  .venv/bin/python -m unittest tests.test_convert tests.test_pipeline -v
```
Wait — `.venv` may not exist in the worktree. Diagnose first: if missing, use the
main checkout interpreter by absolute path `<checkout>/.venv/bin/python`
with `PYTHONPATH` pointing at YOUR worktree's `Python/` first, and print
`bridge.__file__` to prove you exercised your tree. Never copy `.venv` (disk: 53 GiB free).

## Commit / report
Explicit-path staging only (`git add <owned paths>`), descriptive message, no amend.
Report: exact tip SHA, changed files, test commands + counts + exit codes,
what is IMPLEMENTED vs INTEGRATED vs VALIDATED (do not claim ACCEPTED),
open gaps, and any Hermes-owned patch specs needed. Stop and report if a required
input is missing — do not invent schemas.
