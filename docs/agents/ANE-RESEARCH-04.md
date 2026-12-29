# Agent 04 research memo — Apple ANE Transformer guidance mapped to this repo

Status: research only. Nothing here is a measurement of this repo's models.
Hardware evidence for the local M1 ViT probe remains **Planned** (see
`ANE-VERIFICATION.md`); no statement below promotes any result to Verified
or Beneficial.

Sources used this slice:

- Apple Machine Learning Research, "Deploying Transformers on the Apple
  Neural Engine" (2022-06-06): Principles 1–4 and the DistilBERT case
  study. https://machinelearning.apple.com/research/neural-engine-transformers
- `ANE-VERIFICATION.md` (local synthetic 2-block ViT probe, 65 tokens,
  56 non-constant ops, 9 reshapes + 9 transposes in the fixture graph).
- `docs/PERFORMANCE.md` and `docs/KNOWN-LIMITATIONS.md` (same probe
  numbers, evidence discipline).
- `Python/bridge/graph_capture.py` (what attrs a captured graph actually
  carries — determines what any pattern transform can see).

No WWDC session transcript was fetched in this slice; WWDC-specific claims
are therefore limited to what the Apple research page itself references
(the WWDC 2022 open-source `ane_transformers` reference implementation and
the Xcode Core ML Performance Report workflow used to profile it).

## The four Apple principles, mapped

### Principle 1 — channels-first 4D data format, Conv2d projections

Apple represents activations as `(B, C, 1, S)` (batch, channels, singleton,
sequence) because ANE buffers are 4D channels-first, and swaps
`nn.Linear` for `nn.Conv2d` with weights unsqueezed twice
(`[Cout, Cin] -> [Cout, Cin, 1, 1]`). The sequence axis must be the **last**
axis: ANE buffer last axes are unpacked and 64-byte aligned, so a singleton
last axis would be padded (32× memory at fp16) and defeat cache residency.

Mapping to this repo's ViT graph: **applies in part.** The ViT blocks'
projections are exactly `linear(x[B,T,Cin])` followed (where the next op
needs channels-first layout) by a `(0,2,1)` permute. Transform
`ane.linear_projection_to_conv1x1_channels_first` in
`Python/bridge/ane_opt.py` proves and rewrites that algebraic core as a
kernel-1 channels-first convolution. Two honest gaps:

1. Apple's deployment form is 4D `(B,C,1,S)` Conv2d, not rank-3 conv1d.
   Lowering the rewrite to that form (unsqueeze input axis, expand weight
   to `[Cout,Cin,1,1]`) is compiler work for Agent 03; the transform
   records both layouts in node attrs but does not claim the lowering.
2. The rewrite fires only when `Cin`/`Cout` are fixed dims in the captured
   graph (batch/sequence may stay dynamic). Unknown weight shapes are
   left unchanged by design.

### Principle 2 — chunking large intermediate tensors

Apple splits multi-head attention into explicit single-head chunks so
intermediates fit L2 and compilation parallelizes. **Not implemented
here.** Splitting heads needs attention-structure knowledge (head count,
per-head slicing) that a repository-name-free pattern over graph 0.1 nodes
does not have, and silently slicing a merged-head tensor would be wrong.
This remains a possible future transform keyed on detected head-split
patterns; it is not a claim about the local ViT graph.

### Principle 3 — minimizing memory copies (reshape/transpose)

Apple notes reshape/transpose on ANE buffers "are likely to trigger memory
copies unless specifically handled," avoids reshapes entirely in their
reference, keeps one transpose (on K before QK^T), and uses a
`bchq,bkhc->bkhq` einsum for attention instead of transpose+reshape pairs.

Mapping: **partially applies, implemented where provable.**

- `ane.redundant_transpose_pair_elimination` removes transpose/permute
  pairs that compose to the identity. Most transposes in a ViT graph are
  *real* layout changes (head split/merge, QK^T), so the local fixture's
  "9 transposes" must not be read as "9 eliminable transposes" — only
  inverse pairs with a sole-consumer intermediate fire.
- `ane.reshape_chain_simplification` fuses sole-consumer reshape chains
  and eliminates provable identity reshapes (the fixture's 9 reshapes are
  mostly real shape changes; only chains/identities fire).
- The einsum-attention avoidance is **not** implemented: it needs
  attention semantics (which matmul is QK^T / AV) beyond op/shape
  patterns, and guessing would risk changing numerics.

### Principle 4 — bandwidth-boundness at short sequence

Apple shows latency flat vs sequence length 32–128 at batch 1 because
parameter fetch dominates; escapes are larger batches or smaller
parameters (quantization/pruning — Agent 07's domain here).

Mapping: **consistent with, not proven by, local numbers.** The M1 ViT
probe (documented, not re-verified this slice) was slower on CPU+ANE at
batch 1/4 and ~12.7% faster at batch 16, which is *consistent with* fixed
per-call overhead / bandwidth effects, but the probe cannot isolate
copies, dispatch, precision conversion or hardware time
(`ANE-VERIFICATION.md`). None of Agent 04's graph transforms reduces
parameter bytes, so none of them addresses Principle 4; quantization
levers stay with Agent 07 and must not be conflated with layout rewrites.

## Capture-attr reality check (applicability limit)

A pattern transform can only fire on information the captured graph
carries. In `graph_capture.py` at the base commit:

- FX and torch.export normalization store `attrs.target` but **not**
  literal permute/reshape arguments (those live in FX call args, which
  the 0.1 normalization does not record as attrs). Swap-form and
  dims-form permutations are therefore usually *unknown* on those graphs
  and the transforms conservatively skip them (`permutation_unknown`).
- TorchScript interior nodes carry no shapes at all.
- ONNX normalization does record attribute ints, and Core ML MIL records
  immediate attr values, so MIL/ONNX-captured graphs are where the
  transforms can actually fire today.

Enriching FX/export attrs is Agent 02's schema territory; Agent 04 does
not edit it. Escalated in `docs/agents/AGENT-04.md`: until capture records
perm/shape literals, transform *applicability counts on the real ViT
graph are unknown* (predicted: none made). The transforms are unit-tested
on hand-built graphs carrying the attrs that MIL/ONNX-style capture
provides.

## What a serialized Hermes window would need to prove benefit

1. Capture the existing local ViT fixture graph (fixed batch shapes
   1/4/16) via a method that carries perm/shape attrs; record
   `apply_ane_transforms` applied/skipped counts per transform id.
2. Convert original vs transformed graphs through the Agent 03 path with
   identical weights/inputs; validate outputs against the source
   reference outside the timer.
3. Matched, repeated, unprofiled timing per policy (CPU control included),
   with variance — the prior probe published medians only.
4. Instruments `ane-hw-intervals`/`CoreAIProfile` export correlated
   against the CPU control for the same prediction interval (Agent 09
   owns trace attribution). Only then may a component move above Planned.
   A speed difference alone does not prove the ANE caused it.

Until then: **Planned only. No Verified, no Beneficial, no speed claim
for any transform in this slice.**
