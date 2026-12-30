# CoreMLBridge

CoreMLBridge imports Hugging Face checkpoints into a local Mac library, converts compatible model components to Core ML, and compares execution options on the current machine. SwiftUI hosts the interface. The Python worker captures and validates graphs, handles media processors and can run a retained source checkpoint with PyTorch on CPU.

**Development status: early-stage / experimental.** The long-term goal is broadly
compatible Hugging Face conversion, verified Core ML execution and intelligent
use of Apple Silicon, including the Neural Engine. Today, coverage is limited
to validated paths and experimental fallbacks. There is no universal conversion
or hardware acceleration guarantee yet. See the [roadmap](ROADMAP.md),
[validation record](VALIDATION.md) and [contributor guide](CONTRIBUTING.md).

## Install a built application

Open CoreMLBridge and choose **Settings → Converter → Install full converter**.
Review the download prompt. The installer sets up Python and locked dependencies
without Terminal. [Installation and recovery](docs/INSTALL.md) covers interpreter
selection, disk space and the limits of an ad hoc build.

## Build and run

Use an Apple Silicon Mac with macOS 14 or later, Xcode with Swift 5.10 or later, and arm64 [uv](https://docs.astral.sh/uv/) 0.9.16 for the packaged installer. Run these commands from the repository root.

```sh
./scripts/setup.sh
./scripts/build-app.sh
open dist/CoreMLBridge.app
```

The build creates an ad hoc signed local application. No App Store account is required. It includes the Python worker source. The Python environment and model weights stay outside the application. This build has no Developer ID signature or notarization.

- **Full setup** uses `uv sync` with Python 3.11, PyTorch, Transformers and coremltools. The repository includes `uv.lock` for Apple Silicon.
- **Lightweight setup** uses `./scripts/setup.sh --direct`. This installs the NumPy converter and tokenizer dependencies, omitting the full converter group. Use a separate environment if you want to keep both setups.
- **Check the environment** with `./scripts/setup.sh --check`. It does not install packages or download weights.
- **Develop** with `swift run CoreMLBridge`, or open `Package.swift` in Xcode. Rebuild the app after changing the bundled worker.

SwiftPM runs use the checkout. Packaged builds use `~/Library/Application Support/CoreMLBridge/` by default. To keep using an existing checkout, select its `.venv/bin/python` and `Models/` folder in **Settings**. Changing the models folder leaves existing files in place.

## Try an embedding model

1. Click **New conversion** and enter `sentence-transformers/all-MiniLM-L6-v2`. Alternatively, use **Local folder** and select a complete snapshot containing `config.json`, `tokenizer.json` and the weights.
2. Leave the task on **Auto-detect** and select **128 tokens**. Click **Check model** to review the family, revision, weight size and export format.
3. Click **Convert to Core ML**. For Hub imports, review and approve the pinned revision and file list. The app opens the saved model and starts a short comparison.
4. Click **Try an example**, then **Run inference**. The result shows the cosine similarity of the two texts and the first text's embedding. **Copy output** copies the vector. Use the folder button to reveal the package in Finder.

For remote models, the app resolves a branch or tag to a commit before fetching weights. It requests public files without credentials by default. For gated repositories, sign in with the Hugging Face CLI and enable **Use saved Hugging Face login**. Local snapshots can be converted offline. Model repositories cannot supply Python code to the converter.

## Compatibility goal

CoreMLBridge aims to accept Hugging Face models by inspecting their actual inputs, operations and outputs. A successful package export, a numerically correct prediction and verified Neural Engine execution are separate milestones. Only the last establishes hardware acceleration. Coverage is task-specific. See [the implementation record](VALIDATION.md) for the checks performed and the open cases.

## What works

| Architecture | Tasks | Requirements |
| --- | --- | --- |
| BERT, DistilBERT, RoBERTa | Embeddings or single-label classification | Encoder weights. Classification also requires a trained sequence classification head with at least two labels. |
| GPT-2, Llama, Qwen2, Qwen3, dense Granite, Mistral | Greedy text completion | Causal language model head and full causal attention. |

The text families above have direct fixed-length adapters.

**Qwen3-Embedding** uses the full ML Program converter. The importer recognizes Qwen3 checkpoints named `Qwen3-Embedding-*` and pools the final unmasked token. If you renamed the folder, select **Text embeddings**. Ordinary Qwen3 causal models still default to text completion. See [practical retrieval and generation checks](docs/wave6/PRACTICAL.md).

The full ML Program converter also handles selected Mamba, Jamba, Granite 4 Hybrid and Qwen2-MoE checkpoints. Falcon H1 support is experimental for single-group models up to 256 positions. Small expert graphs evaluate all experts and apply router weights. Larger compatible Qwen2-MoE graphs gather only routed weights within a fixed memory budget. [Measured coverage](docs/wave6/DEPLOYMENT.md) describes the limits. Larger supported checkpoints can run from source when local resources permit. The full converter can also try other text architectures registered in the installed Transformers version. It selects the corresponding model class, checks the weights and tests a traced forward pass before Core ML export. Additional families are experimental. Models with different input conventions, unsupported operations or incompatible attention masks can still fail. Text conversions require unquantized Transformers safetensors. Supply a fast `tokenizer.json` or, for standard BERT and DistilBERT encoders, `vocab.txt` plus `tokenizer_config.json` with an explicit `do_lower_case` setting. The app creates the WordPiece tokenizer in its managed copy. Custom tokens and nonstandard tokenizer settings require a compatible `tokenizer.json`. It rejects unsupported families, standalone adapters, custom-code checkpoints, GGUF, MLX and quantized weights. A model's family alone does not guarantee a successful export.

| Export format | Behavior |
| --- | --- |
| Automatic | Uses the full converter if installed, otherwise selects a compatible direct exporter. |
| ML Program | Uses the installed Transformers implementation and Core ML Tools. BERT and RoBERTa encoders use FP32 to avoid overflowing their attention mask. Other adapters can try FP16. Indexed safetensors shards are supported. |
| Neural network · FP32 | Reads a single safetensors file and writes a neural network directly. The serialized graph must fit below 2 GiB. Supports standard GELU encoders and small decoders with standard GPT-2 attention or default/linear rotary scaling. |

Source weight size is not a memory estimate. Conversion may need several times that size in RAM. Start small. The full exporter can still encounter operations unsupported by coremltools. For a small compatible model, try the direct format if tracing fails.

### Media tasks

| Task | Converted route | Limits |
| --- | --- | --- |
| Image classification | Pixel tensor to logits via a traced classifier | Processor must provide one pixel array. |
| Audio classification | Waveform or features to logits | One second, native sample rate. Short clips are padded. Models requiring an attention mask need another path. |
| Speech recognition | Experimental Whisper encoder and decoder packages | Greedy English only. One feature window and a bounded decoder context. No timestamp or long-form workflow. |
| Image and text | CLIP image and text towers with cosine comparison | Enter a caption to score. If one tower fails, PyTorch can run that tower after joint parity checks. |
| Other image and text checkpoints | Local source where the installed processor and generation class work | Generic vision-language conversion and model-specific chat templates remain open. |

Text embedding, classification and generation requests using the source engine can reuse two resident sessions per worker. The media worker still needs local processor files. Media runs reload a Python process each time. For large models this can dominate latency.

## Inference and hardware

Each new import uses a separate directory. Keep `bridge.json`, any packages, the tokenizer and the retained `source/` together. This duplicates some disk use but keeps local fallback independent of Hub cache eviction. Local directories receive a content digest. Remote checkpoints retain the Hub commit. Existing schema-1 packages remain usable without source files. A retained source is a recovery option, never proof of Core ML coverage.

- Inputs are right-padded Int32 arrays named `input_ids` and `attention_mask` with shape `[1, context]`. The app offers contexts from 8 to 512 tokens, subject to the model's position limit. Long inputs trigger an error.
- Embeddings use masked mean pooling and L2 normalization. Check the source model's pooling recipe before comparing vectors. A Sentence Transformers pipeline may include additional layers or normalization.
- Classification applies softmax to logits. Greedy completion stops at an end token, the requested token count or the context boundary. Prompts are plain text. Chat templates and sampling remain unsupported.
- New imports can build and compare an explicit KV cache for GPT-2, Llama, Mistral, Qwen2 and Whisper, plus alternate projection layouts on compatible ML Programs. Keep the original for comparison and fallback. See [validated variants and limits](docs/wave6/DEPLOYMENT.md).
- Standard uncased BERT and simple whitespace WordLevel tokenization can run in Swift. Other encode and decode calls have a 30-second deadline. Other tokenizers use the saved tokenizer through Python. The direct Core ML path uses Swift for forward passes.

### Choosing an engine

The initial test normally compares CPU, CPU + GPU, CPU + Neural Engine and all devices. On a validated model with no report, automatic mode can check just CPU and the predicted accelerator policy when the CPU estimate and at least one challenger each reach 0.65 confidence. Use **Quick benchmark** again for a broader comparison. A candidate needs consistent outputs and three repeats to enter the initial ranking. After the first successful call the runner sets a ten-second deadline for optional comparisons. It discards late results and requests cancellation. Initial preparation can take longer and a native call can finish in the background. The first full idle test tries the retained PyTorch source immediately after the Core ML CPU reference and uses five repeats per candidate. Source-only imports can run immediately.

For native Core ML text models, **All** runs each prediction in a separate process from the app. This includes KV-cache decoding. If that process fails, automatic mode can recover on CPU. A recovered request does not count as a win for either route. The failed route stays out of automatic selection for that workload until a new measurement qualifies it. You can still select it manually. See [the M1 results and limits](docs/PERFORMANCE.md).

**Balanced** targets an initial text update within one second. Change the target or select Fastest Start, Fastest Completion or Maximum Throughput. A benchmark measures a decoded prefix, while live requests measure delivery to UI state. Neither measures physical screen presentation. Single-result tasks use completion time. Three eligible observations each for at least two competing configurations in the current workload category take priority over predictions. Otherwise, the short fixture supplies the default. For single-result tasks and Fastest Completion, similar workloads can break a close race between qualified choices. The alternative must be within 10% of the benchmark winner and have a predicted latency improvement above 10%, with both confidence scores at least 0.60. These are initial heuristics, not calibrated probabilities. No prompts or generated content are saved in performance profiles. A new workload or sustained slowdown requests a fresh background comparison.

The app keeps two local histories of up to 256 samples each, one for synthetic comparisons and one for live calls. Similarity uses model metadata, input size buckets, precision, device, power and thermal conditions. Text requests use batch one, including each separate embedding comparison call. Media batch size remains unknown. The predictor weights nearby, recent observations more heavily and lowers confidence for unstable timing or failures. The app shows the routing reason under Performance. **Forget shared learning** clears both histories. **Reset measurements** clears the selected model’s timings independently.

Turn off **Choose engine automatically** to lock an engine and compute policy. The precision picker can independently pin the original or a validated copy. Select Automatic to resume precision selection. A failed lock remains selected. Automatic mode can retry on CPU or fall back to the retained source before the first streamed prefix. Failures and retries do not qualify for the timing history. Resetting measurements preserves the manual lock.

**Require ANE plan** checks for a preferred Neural Engine operation on the Swift path and disables automatic retry. The Python media path rejects that strict choice. Apple's compute plans alone cannot confirm which device executed a prediction. See [ANE verification](ANE-VERIFICATION.md) for the separate profiling procedure.

### Background work and exports

While the app is open, optimization works on the selected model. After an initial full comparison, routine idle checks can retest the incumbent and a challenger selected by predicted latency, uncertainty and rotation. CPU remains the reference. Untested rows stay visible until refreshed, and failed retries evict prior results. Every fifth scheduled cycle and **Optimize now** request a broad comparison. Precision experiments run separately. Settings control external power, idle delay, days, hours and a per-model experimental storage budget. Optimize Now bypasses idle and schedule limits. Low power, sleep, thermal and memory safeguards remain active. Starting an interactive job cancels background work and waits for it to stop. Noninterruptible operations can delay a foreground request.

For eligible ML Program text encoders, compression trials start from the original checkpoint. Int4 requires macOS 15. Eight synthetic inputs check numerical agreement. Eight distinct tokenized texts must also preserve every classification label or every unambiguous nearest neighbor, with at least 0.99 cosine agreement for embeddings. Auto-selection requires five timing repeats, a median improvement over 5% and separated middle timing ranges. The sample set is small. Review a candidate against your own data before deploying it. Cleanup targets app-marked experiments and protects registered variants. It does not manage the Hub cache or original weights.

**Export Core ML** copies validated components to a new folder with processor assets where available, a manifest and a standalone Swift component verifier. Partial CLIP exports identify the missing tower. The host application supplies preprocessing, tokenization, decoding and state management. Review the source model's license before shipping weights.

## Tests

See the [checkpoint matrix](docs/wave6/PRETRAINED.csv) for pinned revisions and the [practical tests](docs/wave6/PRACTICAL.md) for retrieval, instruction following, image classification and speech transcription.

```sh
./scripts/test.sh
BRIDGE_TEST_SNAPSHOT="/path/to/all-MiniLM-L6-v2/snapshot" ./scripts/test.sh
BRIDGE_OFFLINE_MODEL="/path/to/a/saved/embedding" ./scripts/test.sh
```

The suite runs offline. With PyTorch installed it generates tiny models for nine direct families and four additional ML Program families, compares direct Core ML predictions against PyTorch, and exercises the app from inspection through classification or completion. The ML Program tests require coremltools. The optional MiniLM test checks a real checkpoint, native tokenization, similarity and CPU fallback. Hub requests are mocked.

## License

[MIT](LICENSE) covers the app source. Model weights and tokenizers have their own licenses.
