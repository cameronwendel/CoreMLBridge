# Agent 04 — Apple Neural Engine Optimization
## Status
READY FOR REVIEW
## Assigned objective
Apple Neural Engine Optimization (P0). Primary contract(s): OptimizationCandidate. See docs/MASTER-STATUS.md and docs/INTERFACES.md v0.1.
Brief: `docs/agents/briefs/AGENT-04.md` (Wave 5). Worktree
`${COREML_WORKSPACE}/worktrees/agent-04-ane`, branch
`feature/04-ane-optimization`. Verified before work: HEAD
`26497334bd19342067f2e3b9ddbf91a05822fc82`, branch correct, tree clean.
## Architecture decisions
- Hermes-owned shared contracts in docs/INTERFACES.md; propose changes, do not edit.
- Work only in assigned worktree/branch from integration tip. Reuse existing code before inventing abstractions.
- Ownership R2.5/R3.5 honored: Agent 07 owns canonical `OptimizationCandidate`
  and `PrecisionProfile`. At base HEAD no Agent 07 schema exists in-tree
  (grep: only legacy `Python/bridge/optimization.py`; `docs/agents/AGENT-07.md`
  still NOT STARTED). Agent 04 therefore defines **no** candidate/precision
  schema. It emits clearly-marked additive metadata
  (`ane-transform-metadata-proposal/0.1`, keyed by transform id) for a future
  Agent 07 candidate to carry under the single additive key
  `aneTransformMetadata`. Schema/name conflicts, if Agent 07's landed schema
  differs, are escalated to Hermes (see Blockers) — not resolved by inventing
  a parallel schema here.
- Transforms are pure functions over Agent 02 ComputationalGraph schema 0.1
  (`cgf1:` fingerprints recomputed by `bridge.graph.build_graph`): input
  graph is validated, deep-copied, never mutated; no-op returns an equal but
  distinct copy with the original fingerprint. Patterns match only op/target
  tokens, attrs and shapes — no model/repository/module/component names.
- Conservative equivalence only: a pattern fires only when the rewrite is an
  exact algebraic identity under the recorded shapes/attrs. Unknown
  permutations, unknown reshape targets, fan-out intermediates, graph-output
  intermediates, `unsupportedOps`-marked nodes and shape mismatches are all
  left unchanged with structured skip reasons in metadata.
- Suggested lowering integration (not applied; `pipeline.py` is forbidden):
  Hermes/Agent 03 capture a graph, run `apply_ane_transforms`, convert the
  returned graph, and store the metadata beside the conversion evidence.
## Implemented functionality
- Research memo `docs/agents/ANE-RESEARCH-04.md`: maps Apple's four ANE
  Transformer principles (channels-first `(B,C,1,S)` Conv2d projections,
  chunking, minimizing reshape/transpose copies, bandwidth-boundness) onto
  this repo's ViT graph (9 reshapes / 9 transposes per ANE-VERIFICATION.md),
  stating which apply, which do not, and why. No WWDC transcript was fetched;
  WWDC claims are limited to what the Apple research page references.
- Three pattern-based graph transforms in `Python/bridge/ane_opt.py`
  (target was 3; each is an exact identity, original untouched):
  1. `ane.redundant_transpose_pair_elimination` — inverse
     transpose/permute pairs (incl. swap form when rank is known) compose
     to identity and are removed; consumers rewired to the source.
  2. `ane.linear_projection_to_conv1x1_channels_first` —
     `permute(linear(x,W[,b]),(0,2,1))` on rank-3 `x` with fixed
     `Cin/Cout` rewritten as channels-first kernel-1 conv. Records both
     `[Cout,Cin,1]` conv1d and Apple `[Cout,Cin,1,1]` `(B,C,1,S)` layouts
     in attrs; actual 4D lowering is Agent 03/compiler work (see Known
     limitations). Matmul/Gemm projections deliberately not matched.
  3. `ane.reshape_chain_simplification` — sole-consumer reshape chains
     fused to the final shape; provable identity reshapes (incl. resolved
     `-1`) eliminated. Numel mismatches and unknown targets skipped.
- Additive metadata: `build_ane_metadata(...)` returns
  `{schema, status:"proposal", contractOwner, baseFingerprint,
  candidateFingerprint, transforms{<transformId>:{applied[],skipped[]}}}`;
  `with_ane_metadata(candidate, metadata)` returns a copy of an Agent 07
  candidate dict with only the `aneTransformMetadata` key added (input
  candidate untouched). `apply_ane_transforms(graph, transform_ids=None)`
  applies in canonical order with subset validation.
- Demonstrated only on hand-built synthetic graphs carrying MIL/ONNX-style
  perm/shape attrs. **Not** demonstrated on the real ViT fixture graph:
  FX/torch.export capture does not record perm/shape literals (see Known
  limitations), so applicability counts on the real graph are unknown.
## Files modified
- `Python/bridge/ane_opt.py` (new) — three transforms, metadata builder,
  `with_ane_metadata`, shared graph rebuild/validation helpers.
- `Python/tests/test_ane_opt.py` (new) — 24 tests: per-transform positive +
  negative cases, exact-integer numeric equivalence, original-graph
  immutability, metadata keying/proposal status, candidate preservation.
- `docs/agents/ANE-RESEARCH-04.md` (new) — Apple-guidance mapping memo.
- `docs/agents/AGENT-04.md` (this file).
- No edits to `pipeline.py`, shared docs, `graph.py`/`graph_capture.py`,
  Swift, `scripts/test.sh`, or any other agent's files. No benchmarks,
  Instruments, downloads or installs were performed.
## Public interfaces
- `bridge.ane_opt.eliminate_redundant_transposes(graph) -> (graph, record)`
- `bridge.ane_opt.linear_projection_to_conv1x1(graph) -> (graph, record)`
- `bridge.ane_opt.simplify_reshape_chains(graph) -> (graph, record)`
- `bridge.ane_opt.apply_ane_transforms(graph, transform_ids=None) -> (graph, metadata)`
- `bridge.ane_opt.build_ane_metadata(base_graph, candidate_graph, records) -> dict`
- `bridge.ane_opt.with_ane_metadata(candidate: dict, metadata) -> dict` (adds only `aneTransformMetadata`)
- Constants: `ANE_TRANSFORM_IDS`, `TRANSFORM_REDUNDANT_TRANSPOSE_PAIR`,
  `TRANSFORM_LINEAR_TO_CONV1X1`, `TRANSFORM_RESHAPE_SIMPLIFICATION`,
  `METADATA_SCHEMA="ane-transform-metadata-proposal/0.1"`, `METADATA_KEY`.
- Per-transform record: `{transformId, applied[{removedNodeIds, ...,
  reason}], skipped[{nodeIds, reason}]}` with reasons incl.
  `non_inverse_permutation`, `intermediate_fanout`,
  `intermediate_is_graph_output`, `permutation_unknown`,
  `permutation_rank_mismatch`, `shape_mismatch_input_weight`,
  `bias_shape_mismatch`, `not_channels_first_permutation`,
  `reshape_target_unknown`, `reshape_numel_mismatch`,
  `non_identity_reshape`, `unsupported_op_marked`.
- OptimizationCandidate/PrecisionProfile remain Agent 07 canonical per
  docs/INTERFACES.md v0.1 (R2.5/R3.5); the metadata above is additive-only
  and defines no candidate fields.
## Dependencies on other agents
- Agent 02: consumes ComputationalGraph 0.1 + `cgf1:` as-is. Escalation:
  FX/torch.export graphs lack perm/shape literal attrs, so transforms
  mostly cannot fire on those captures; enriching capture attrs is Agent
  02/Hermes schema work, not done here.
- Agent 07: canonical candidate/precision schemas not yet merged; metadata
  key/transform ids are a proposal for Hermes + Agent 07 to ratify or rename.
- Agent 03: owns any compiler lowering (incl. Apple `(B,C,1,S)` Conv2d form
  and weight expansion) and any `pipeline.py` wiring (P-03b).
- Agent 09: owns Instruments trace attribution needed to move beyond Planned.
- Agent 10: validation of any future original-vs-transformed comparison.
## Tests executed
- `PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-04-ane/Python:${COREML_WORKSPACE}/worktrees/agent-04-ane/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_ane_opt`
  — **24 tests, OK, exit 0** (0.011s). Stdlib-only tests (exact integer
  index arithmetic; no torch/numpy needed).
- Coverage: transpose pair positive (dims-form, swap-form, numeric
  identity) + negatives (non-inverse, fan-out, unknown-rank swap);
  linear→conv1x1 positive with/without bias (numeric equality by
  independent loops) + negatives (weight Cin mismatch, non-(0,2,1)
  permute, matmul not matched); reshape chain positive (fusion +
  numeric, identity, `-1`-resolved identity) + negatives (same-numel
  different shape, fan-out, numel mismatch, unknown target,
  intermediate graph output); metadata keyed by transform id, proposal
  status, candidate preservation, subset/unknown-id handling, invalid
  graph rejection, no-match equality. Original-graph snapshot equality
  asserted in positive and negative cases.
- No swift build, no `scripts/test.sh`, no benchmarks/Instruments (per brief).
## Measured results
Observed (this slice, synthetic graphs only): 24/24 tests pass (above);
on the hand-built positive fixtures each transform removes/fuses exactly
the patterned nodes (e.g. transpose pair 4→2 nodes, reshape chain 4→3
nodes) with exact integer numeric equality. Node-count reduction is NOT a
speed measurement and is not reported as one.
Observed (prior documented evidence, NOT re-verified this session):
M1 synthetic ViT probe medians CPU vs CPU+ANE — b1 0.124 vs 0.232 ms,
b4 0.374/0.396 ms, b16 1.080/0.943 ms (~12.7% at b16, no variance
published); authorized compute plan preferred ANE for 54/56 ops.
Hardware level for that probe remains **Planned** (Available <
Compatible < Requested < Planned < Verified < Beneficial): runtime
attribution is UNVERIFIED (trace export `Missing features`; TOCs exist
but no event-level attribution vs CPU control). These numbers are cited
as Planned only — never Verified/Beneficial — and do not generalize
beyond fixed batch shapes on that fixture. Fallback execution never
counts as Core ML conversion (no fallback was used or claimed here).
Predicted: none. No latency/benefit prediction is made for any transform;
applicability counts on the real ViT graph are unknown (see Known
limitations). Target: none claimed this slice.
## Acceptance criteria
- [x] Research memo maps Apple ANE Transformer guidance (Principles 1–4)
  onto this repo's ViT graph (9 reshapes/9 transposes), stating which
  patterns apply/do not apply and why (`ANE-RESEARCH-04.md`).
- [x] ≥1 (target 3) repository-name-free pattern-based graph transforms as
  pure functions; original candidate/graph untouched (asserted by tests).
- [x] Mathematical + numerical equivalence tests per transform, positive
  AND negative (non-equivalent patterns left unchanged), 24 tests OK.
- [x] Consumes Agent 02 graph 0.1 / `cgf1:`; results expressed as additive
  metadata keyed by transform id on the future Agent 07 candidate contract
  (marked proposal; no competing candidate/precision schema defined).
- [x] M1 ViT prior numbers kept Planned only; no Verified/Beneficial claim
  without trace evidence anywhere in code, memo or this doc.
- [x] Narrow tests only with exact command/counts/exit recorded above; no
  pipeline/shared-doc/Swift/test.sh/benchmark/download/install actions.
- [x] Owned explicit paths only; mandated format; READY FOR REVIEW at most.
- [ ] Matched original-vs-transformed benchmarks (repeats, variance,
  CPU control) — BLOCKED: pending serialized Hermes window; forbidden in
  this slice. No speed claim made.
- [ ] Regression-rejection on hardware (transformed candidate rejected if
  it regresses/fails validation) — BLOCKED: no hardware run performed;
  rejection logic exists only as conservative skip/unchanged behavior
  unit-tested on synthetic graphs.
- [ ] Physical ANE verification (attributable `ane-hw-intervals`/
  `CoreAIProfile` activity vs CPU control) — BLOCKED: Instruments window
  pending (Agent 09/Hermes); level stays Planned.
- [ ] ≥1 pretrained reproducible benefit — BLOCKED: no pretrained
  checkpoint conversion/benchmark run in this slice; synthetic fixture
  results would not satisfy this criterion regardless.
## Known limitations
- FX/torch.export/TorchScript captured graphs generally lack perm/shape
  literal attrs (and interior shapes), so transforms conservatively skip
  most patterns there; MIL/ONNX-style attrs are needed to fire. Real ViT
  applicability (how many of the 9+9 nodes match) is unknown.
- Linear→conv emits rank-3 conv1d node + layout attrs; Apple's 4D
  `(B,C,1,S)` Conv2d lowering and weight expansion to `[Cout,Cin,1,1]`
  are not implemented (Agent 03). The graph keeps the original weight
  node/state entry; materializing the expanded weight is lowering work.
- Matmul/Gemm projections, einsum-attention layout avoidance, and
  head chunking (Apple Principles 2, parts of 3) are not implemented —
  they need structure semantics beyond op/shape patterns.
- Float numerics: rewrites are algebraic identities, but kernel-1 conv vs
  linear may sum in different order in a real backend; tolerance-based
  validation (Agent 10) is still required before any promotion. Tests use
  exact integers, which prove the algebra, not backend tolerance.
- Transforms operate on graph dicts only: no Core ML package is produced,
  converted, loaded or executed by this slice.
## Blockers
- All hardware criteria (matched benchmarks, regression-rejection on
  hardware, physical ANE verification, pretrained reproducible benefit)
  are BLOCKED pending a serialized Hermes window (benchmarks/Instruments
  are serialized resources; brief forbids them this slice).
- Agent 07 canonical `OptimizationCandidate`/`PrecisionProfile` schema is
  not merged at base HEAD. Escalation to Hermes: ratify/rename the
  additive key `aneTransformMetadata`, metadata schema string, and
  transform ids when Agent 07 lands; Agent 04 will adapt to the canonical
  schema rather than defend this proposal shape.
- Capture-attr enrichment (FX/export perm/shape literals) needs Agent
  02/Hermes schema decision; without it, transforms cannot fire on most
  captured graphs.
## Remaining work
- Hermes window: capture local ViT fixture with attr-carrying method,
  record applied/skipped counts, convert original vs transformed via
  Agent 03, validate, run matched repeated benchmarks + Instruments
  attribution (Agent 09), publish variance. Only then consider Verified
  (trace) and separately Beneficial (attributable repeated gain) claims.
- Agent 03: implement `(B,C,1,S)` Conv2d lowering for the conv1x1 rewrite
  incl. weight expansion; decide pipeline wiring with Hermes (P-03b).
- Agent 02/Hermes: record perm/shape literal attrs in FX/export capture
  additively if transforms are to fire on those graphs.
- Agent 07/Hermes: ratify additive metadata placement on the canonical
  candidate schema; Agent 04 adapts `with_ane_metadata` if renamed.
- Possible later transforms (needs Hermes prioritization): attention
  einsum layout pattern, head-chunk splitting — both need structure
  semantics and hardware validation before any claim.
## Reproduction instructions
From a clean worktree checkout of `feature/04-ane-optimization` (no
installs, no downloads, no swift build):
```
PYTHONPATH="${COREML_WORKSPACE}/worktrees/agent-04-ane/Python:${COREML_WORKSPACE}/worktrees/agent-04-ane/Python/tests" "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest test_ane_opt
```
Expected: 24 tests OK, exit 0.
## Commit hashes
- Base: `26497334bd19342067f2e3b9ddbf91a05822fc82` (verified HEAD, clean tree)
- Tip: this commit on `feature/04-ane-optimization` (see `git log -1 --oneline`; the hash cannot be embedded in itself)
