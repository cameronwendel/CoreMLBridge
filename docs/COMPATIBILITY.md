# CoreMLBridge — Compatibility Corpus (DRAFT — owner approval required)

See the [measured results](wave6/VALIDATION.md) and [per-checkpoint outcomes](wave6/PRETRAINED.csv) for the separate local run. This document is a planning template. Nothing below is downloaded without explicit
owner approval of repo ID + pinned revision + file list + size. The
machine-readable draft manifest is `docs/agents/CORPUS-10.csv`
(40 rows, every row `approval=no`, every revision
`TO_PIN_AT_APPROVAL`). Sizes in the manifest are labeled estimates
with a stated basis — they are not measured checkpoint sizes, and
the Granite 4.0 H Tiny row is `estimate-unknown` until its pinned
config is read at approval time. `license_status` is
`verify_before_approval` on every row.

Synthetic/fixture results are reported separately from
real-checkpoint results, and failed/blocked/untested entries remain
in every denominator (see the aggregation rule in
`Python/tests/test_validation_harness.py`).

## Corpus shape (draft)

| Category | Rows | Held-out rows |
| --- | ---: | ---: |
| Text generation | 10 | 2 |
| Embeddings / classification | 8 | 1 |
| Vision | 6 | 1 |
| Audio | 5 | 1 |
| Multimodal | 5 | 1 |
| Hybrid / MoE / state-space | 6 | 1 |
| **Total** | **40** | **7** |

Held-out rows are reserved checkpoints development agents must not
tune against; they are run only under the validation harness after
the development set is frozen.

## First-milestone stress cases (must stay in results even when blocked)

- MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) — from the original
  checkpoint with retrieval evaluation. The legacy local package
  (revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, VALIDATION.md)
  has no independent source-parity record and does not satisfy this row.
- Granite 4.0 H Tiny (`ibm-granite/granite-4.0-h-tiny`) — recurrent +
  attention state. Todays tested Granite fixture is dense; hybrid
  state must be exercised explicitly and must not inherit dense results.
- Google ViT (`google/vit-base-patch16-224`) — without a text tokenizer,
  on labeled images, per compute policy.
- Whisper Tiny (`openai/whisper-tiny`) — both stages, word error rate
  on labeled speech including silence, with real processor assets.
  Synthetic prefix checks do not count toward this row.
- Qwen3.5-0.8B (`Qwen/Qwen3.5-0.8B`) — same question, two images
  requiring different answers; text-only generation scored separately.
  Installed Transformers 4.57.3 lacks a Qwen3.5 implementation, so
  `missing-dependency` is an expected denominator outcome today.

## Outcome vocabulary

full-coreml | partial-coreml | hybrid-validated | alternative-only |
converted-validation-failed | unsupported-arch | missing-dependency |
insufficient-resources | execution-failure | untested-blocked

Fallback/alternative execution never counts as Core ML conversion.
Successful `.mlpackage` export alone never counts as validation.

## Current published evidence (audit summary, see AGENT-10.md)

VALIDATION.md conversion evidence is synthetic fixtures only, plus a
MiniLM package reopened offline without source parity. No pretrained
full-task conversion is yet validated in all four modalities — that
gap is the Phase 1 exit gate. Baseline suites documented as
39 Python / 24 Swift are **UNVERIFIED** in the Agent 10 session:
static counts in the tree are 39 Python test methods and 37 Swift
test functions (26 BridgeKitTests + 11 AppTests), which does not
reconcile with "24 passed + 1 skipped" without a serialized Hermes
re-run of `scripts/test.sh`. Do not cite either number as re-verified
until that window runs.
