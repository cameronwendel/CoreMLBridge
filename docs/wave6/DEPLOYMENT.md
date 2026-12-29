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
- Mamba, Jamba and Qwen2-MoE use fixed-context generation. Expert models
  preserve routing weights while evaluating all experts. Export is capped at
  eight experts and an expert count times layer count of 32. Larger supported
  models may use local source execution. Jamba and Qwen2-MoE evidence is from
  small generated checkpoints. Production-size expert models, Qwen3.5 and
  Granite Hybrid remain unverified.

## M1 checks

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
