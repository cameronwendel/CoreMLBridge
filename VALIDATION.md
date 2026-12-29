# CoreMLBridge implementation record

December 28, 2026 · Apple Silicon Mac · macOS 27.4 · Core ML Tools 9.0 · PyTorch 2.5.1 · Transformers 4.57.3

## Current integration checks

The [December 29 report](docs/wave6/VALIDATION.md) covers the packaged app, registry fallback, pretrained checkpoints and hardware limitations.

## December 28 checks

The offline Python suite passed 39 tests. The final Swift run against the packaged worker passed 24 tests and skipped the optional MiniLM source-checkpoint test. All nine text fixtures completed in the final app integration run. These suites were verified separately after the earlier stalls. The local ARM64 app passed strict ad hoc code-signature verification and its bundled worker files matched the checkout.

## What the tests establish

The suite uses local, generated Transformers checkpoints with real model layers and small random weights. They exercise graph capture, conversion, saving, loading and numerical agreement. Their outputs cannot establish task accuracy or the conversion rate of pretrained Hub checkpoints. No external model weights were downloaded.

| Task | Evidence | Coverage still needed |
| --- | --- | --- |
| Text | The app imported and ran nine small classifiers and causal models. The original output comparisons use a CPU lock. The installed MiniLM package reopened offline. | Original MiniLM weights and retrieval evaluation. Granite 4.0 H Tiny recurrent and attention state. The tested Granite fixture is dense. |
| Vision | A small ViT round trip compared logits and labels on a separate image. Another local ViT passed five predictions under each compute policy. | Pretrained Google ViT on labeled images and a trace showing actual hardware activity. |
| Audio | A small Wav2Vec2 classifier passed a one-second waveform comparison. A small Whisper encoder and decoder passed six prefix checks and a separate generated clip. The speech test substituted the processor loader and token-to-string decoding. | Pretrained Whisper Tiny, real processor assets, labeled speech, silence and word error rate. |
| Multimodal | Two CLIP towers passed nine image-text cosine comparisons. A separate test used only the image package and executed the text tower with the local source. | Qwen3.5-0.8B, image-dependent generation, cache state and the paired-image test. The pinned loader lacks this architecture. |
| Export | A standalone Swift process loaded an exported numeric fixture and matched the original CPU result. | Independent application-level verification of preprocessing and multi-component generation. |

## Reproducing the checks

From the project directory, run the following after installing dependencies. `BRIDGE_OFFLINE_MODEL` selects a saved embedding model. Set `BRIDGE_TEST_SNAPSHOT` separately if the original MiniLM source is available.

```sh
./scripts/build-app.sh
BRIDGE_TEST_APP="$PWD/dist/CoreMLBridge.app" \
BRIDGE_OFFLINE_MODEL="$PWD/Models/all-MiniLM-L6-v2-embedding-128-35cdf798" \
./scripts/test.sh
```

During integration, some full runs stopped progressing while trying optional compute configurations. One recorded stall occurred during the GPT-2 all-devices comparison. The quick benchmark now enforces a deadline after the first successful prediction. A regression test checks that late results cannot enter the ranking. Core ML may continue a non-interruptible call after cancellation. Another run stopped progressing on the last Granite generation step. The app now avoids a second final decode, handles simple WordLevel tokenizers in Swift and bounds Python tokenizer calls. The first prediction, non-interruptible native calls and full background tests can still take longer.

## Performance and hardware

The existing MiniLM package used a 128-token context and revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. The first offline comparison timed one initial call and five repeats on the same short input. Times include preparation inside the pipeline. This legacy package has no independent source-parity record, so its timings are provisional.

| Compute policy | Initial call | Repeat median | Repeat range | Compute plan |
| --- | ---: | ---: | ---: | --- |
| CPU only | 415.2 ms | 15.86 ms | 15.32–16.05 ms | 148 CPU operations |
| CPU + GPU | 373.1 ms | 17.44 ms | 15.75–23.80 ms | 148 CPU operations |
| CPU + Neural Engine | unavailable | — | — | Plan construction failed, code −7 |
| All devices | unavailable | — | — | Plan construction failed, code −7 |

A later run had medians of 16.05 ms and 16.23 ms respectively, with a CPU outlier of 56.93 ms. These results do not establish a reliable speed advantage or GPU activity.

The separate ViT probe matched the source with a maximum absolute logit error of 0.000542 on CPU, CPU + GPU, CPU + Neural Engine and all devices. The Instruments tracing service was unavailable. **ANE execution remains unverified.** Follow [the trace procedure](ANE-VERIFICATION.md) for attribution. A compute policy alone is insufficient.

## Compression trial

Run `.venv/bin/python scripts/quantization-probe.py` to generate a small BERT classifier and evaluate independent copies. A copy must pass eight synthetic inputs and eight text examples. The fixed examples are a regression gate. They are too few to estimate real task accuracy.

| Candidate | Observed result |
| --- | --- |
| Int8 weights | All eight labels matched. Maximum synthetic error 0.000372. |
| Mixed precision | All eight labels matched. Maximum synthetic error 0.00000901. |
| Int4 weights | Rejected after a held-out label changed. This experiment built a separate macOS 15 graph. |

The accepted copies were not shown to be faster. None of these findings justify using lower precision for an unrelated model.

## Remaining engineering work

- Extend conversion beyond the installed Transformers loaders, bounded tensor interfaces and approved source formats. Some failures occur before the app can register a runnable model. There is no whole-Hub success guarantee.
- Add persistent alternative engines including MPS and suitable MLX or llama.cpp paths. The current reference worker reloads the model for every request. Performance depends on that startup cost.
- Add hardware trace ingestion, peak memory measurements, sustained performance tests, workload-specific generation lengths, stateful decoding and stronger validation for switching engines.
- Background work currently optimizes one selected model at a time. It saves completed comparisons and candidate outcomes. It cannot resume inside compilation or recover every failed conversion automatically.
- A fresh import requires confirmation for remote weights and uses a new library entry. A persistent queue for relinking missing shards, automatically revisiting blocked architectures and recording declined transfers is still open. The experimental budget is per model and excludes original checkpoints.
