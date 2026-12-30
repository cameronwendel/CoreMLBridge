# Running and checking alternate Core ML packages

Use the full setup in the [README](../../README.md). Select **Automatic** for
export and leave **Build and test compatible KV cache and optimized layout
packages** enabled. Reimport older models to build alternatives. The application
keeps the original package and compares the validated alternatives by compute
policy. Use Performance to inspect results or lock a configuration. In automatic
mode a failed alternative can return to the original before text appears.
A manual run or benchmark must surface a failure without crediting a fallback.

## Package contracts

- GPT-2, Llama, Mistral and Qwen2 can add `StatefulDecoder.mlpackage`.
  With each new generation, zero the FP32 cache described by
  `stateful_decoder.cache_shape`. Feed one Int32 token of shape [1,1] and
  a contiguous Int32 position of shape [1] starting at zero. Pass `cache_out`
  back as `cache`. Stop at the configured context limit. The exporter limits
  the cache to 512 MiB. An FP16 parity failure triggers an FP32 check.
- Whisper can add `DecoderCache.mlpackage`. Its encoder memory is reused
  and decoder self-attention is cached. Cross-attention projections are
  recomputed. Both decoder paths use explicit tensors. Native MLState failed
  to load on the test host with execution-plan error -14.
- `Layout.mlpackage` converts eligible rank-three projections to 1×1
  convolutions. Its input and output contract matches the original package.
  The manifest lists optional packages under `validatedVariants`. Developer
  export includes the available validated packages.
- Mamba, Jamba, Qwen2-MoE and Granite hybrid use fixed-context generation.
  Small expert graphs evaluate all experts and apply router weights, up to
  eight experts and 32 experts times layers. Larger Qwen2-MoE graphs can
  gather selected gate, up and down matrices. This path limits the model to
  64 experts, four active experts, 32 layers, one billion routed parameters
  and 32 million gathered values per layer. Context length counts toward
  this budget. The ML Program uses FP32 math and packs expert constants
  into FP16 only when every value survives a round trip. The exporter
  skips a duplicate layout for Qwen2-MoE imports over one billion bytes.
  A source alternative remains possible outside the limits.
- Granite hybrid supports one state group, no routed experts and up to
  256 positions. The implementation expresses zero-state Mamba2 recurrence
  using causal matrix products and retains the attention blocks.
  Falcon H1 shares this fixed-context recurrence, with its own input and
  channel scales and gated normalization. Its exporter accepts a single
  state group and at most 256 positions. Other configurations route to
  the source runtime when supported. A generated two-layer model matched
  independent unmodified source predictions at prefix lengths one, three
  and four with gated RMS normalization disabled and with both gate orders
  enabled. The first pretrained Falcon H1 import used the source fallback
  before this change. See [pretrained results](VALIDATION.md).
  Jamba testing used generated fixtures. Qwen3.5 and the larger Granite
  expert models remain unverified.

## M1 checks

Three additional pretrained decoders ran at context eight, CPU only. The
saved packages matched the source on prefix probes and on four generated
tokens for each of three prompts. The ranges below are the medians of five
warm four-token runs per prompt, excluding tokenization and model loading.
These are smoke tests, not long-context or task-quality measurements.

| Model | Revision | Median range |
| --- | --- | --- |
| ibm-granite/granite-4.0-h-350m | `3b17b717b8f2f5d305b0a92c1491e239aeda19c8` | 236–263 ms |
| tiiuae/Falcon-H1-0.5B-Base | `59fb76e8c5d3fc7441b062be638e1ba0afd5c687` | 441–451 ms |
| artorialabs/MiniIndo-1B-A100M-MoE | `097cc47593a530f94812031348b4f965fdc90324` | 1,165–1,314 ms |

MiniIndo routed two of 38 experts per position across 24 layers. Before the
gather implementation it ran only through the source alternative. An
eight-token export fits its gather budget. A 128-token export exceeds it.

DistilGPT2 at revision `2290a62682d06624634c1f46a6ad5be0f47f38aa` used a
16-token direct baseline and the FP32 cache after FP16 failed. All four greedy
tokens matched the source for each of three prompts. Five warm CPU-only runs
per prompt gave medians of 95.6–96.6 ms for the baseline and 43.5–53.2 ms for
the cache. These timings include prompt processing and exclude model loading
and tokenization.

Mamba-130M at revision `1e76775f628fbf1350fbe4dbb3d971ba64af25a1`
failed a pinned FP16 comparison. Automatic export retried FP32 and produced a
validated eight-token baseline and a layout with 97 rewrites. Both matched
the same three four-token rollouts against PyTorch. The original was faster
on CPU for all three prompts. This small-context check establishes no
long-context performance or memory bound.

MiniLM at context 32 had 36 projection rewrites. In 100 alternating warm
CPU-only predictions the original median was 4.26 ms and p95 was 7.20 ms.
The layout median was 4.91 ms and p95 was 7.68 ms. The original won.
Choosing a CPU+NE policy does not prove physical Neural Engine execution.
No clean hardware trace establishes placement here.

Whisper tiny and ViT matched their source and original package on silence and
a two-color image respectively. These probes check parity only. Whisper
produced “you” on silence in all three paths.

## MiniLM compression check

The 32-token MiniLM import started at 89,643,700 bytes for the original
ML Program package. The converter checked eight synthetic numerical
inputs and the top retrieval match on eight text cases against the source.

| Weights | Package bytes | Max absolute error | Outcome |
| --- | ---: | ---: | --- |
| INT8 | 22,807,256 | 0.015756 | All eight retrieval matches preserved |
| Mixed | 57,852,323 | 0.0137943 | All eight retrieval matches preserved |
| INT4 | No published package | Above tolerance | Rejected before retrieval checks |

Package sizes exclude the source snapshot and tokenizer. This check did
not measure speed, energy use or quality on an external retrieval dataset.

## Reproduce with local checkpoints

Use the app-managed generation folder containing `bridge.json` and `source/`.
The media checks take original local snapshots. Run from the repository root
after building the app. No model download is part of these checks.

```sh
worker=dist/CoreMLBridge.app/Contents/Resources/Python/worker.py
.venv/bin/python scripts/check-generation.py "$GPT_IMPORT" --require-cache
.venv/bin/python scripts/check-generation.py "$MAMBA_IMPORT"
.venv/bin/python scripts/check-media.py "$WHISPER_SNAPSHOT" --worker "$worker" --require coreml-kv
.venv/bin/python scripts/check-media.py "$VIT_SNAPSHOT" --worker "$worker" --require coreml-layout
```
