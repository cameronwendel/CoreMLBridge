# CoreMLBridge

A macOS app for converting Hugging Face text models to Core ML and testing them on your Mac. The interface and inference loop are native Swift. A Python worker reads model files, builds the Core ML package and handles tokenizers outside the native WordPiece subset.

## Build and run

Use an Apple Silicon Mac with macOS 14 or later, Xcode with Swift 5.10 or later, and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
./scripts/setup.sh
./scripts/build-app.sh
open dist/CoreMLBridge.app
```

The build creates an ad hoc signed local application. No App Store account is required. It includes the Python worker source. The Python environment and model weights stay outside the application. This build has no Developer ID signature or notarization.

- **Full setup** uses `uv sync` with Python 3.11, PyTorch, Transformers and coremltools. The first successful sync creates `uv.lock`. Subsequent setup runs use the existing lock.
- **Lightweight setup** uses `./scripts/setup.sh --direct`. This installs the NumPy converter and tokenizer dependencies, omitting the full converter group. Use a separate environment if you want to keep both setups.
- **Check the environment** with `./scripts/setup.sh --check`. It does not install packages or download weights.
- **Develop** with `swift run CoreMLBridge`, or open `Package.swift` in Xcode. Rebuild the app after changing the bundled worker.

The app looks for `.venv/bin/python` and `Models/` in the checkout. After moving the app elsewhere, choose the interpreter and models folder in **Settings**. Outside the checkout the default base directory is `~/Library/Application Support/CoreMLBridge/`. Changing the models folder leaves existing files in place.

## Try an embedding model

1. Click **New conversion** and enter `sentence-transformers/all-MiniLM-L6-v2`. Alternatively, use **Local folder** and select a complete snapshot containing `config.json`, `tokenizer.json` and the weights.
2. Leave the task on **Auto-detect** and select **128 tokens**. Click **Check model** to review the family, revision, weight size and export format.
3. Click **Convert to Core ML**. The app selects the saved model when conversion finishes.
4. Click **Try an example**, then **Run inference**. The result shows the cosine similarity of the two texts and the first text's embedding. **Copy output** copies the vector. Use the folder button to reveal the package in Finder.

For remote models, the app resolves a branch or tag to a commit before fetching weights. It requests public files without credentials by default. For gated repositories, sign in with the Hugging Face CLI and enable **Use saved Hugging Face login**. Local snapshots can be converted offline. Model repositories cannot supply Python code to the converter.

## Compatibility goal

CoreMLBridge aims to accept Hugging Face models by inspecting their actual inputs, operations and outputs. A successful package export, a numerically correct prediction and verified Neural Engine execution are separate milestones. Only the last establishes hardware acceleration. This version handles text tasks. It does not yet cover arbitrary image, audio, multimodal, diffusion or custom pipelines.

## What works

| Architecture | Tasks | Requirements |
| --- | --- | --- |
| BERT, DistilBERT, RoBERTa | Embeddings or single-label classification | Encoder weights. Classification also requires a trained sequence classification head with at least two labels. |
| GPT-2, Llama, Qwen2, Qwen3, dense Granite, Mistral | Greedy text completion | Causal language model head and full causal attention. |

These families have direct fixed-length adapters. The full converter can also try other text architectures registered in the installed Transformers version. It selects the corresponding model class, checks the weights and tests a traced forward pass before Core ML export. Additional families are experimental. Models with different input conventions, unsupported operations or incompatible attention masks can still fail. The app accepts unquantized Transformers safetensors and a fast `tokenizer.json`. It rejects unsupported families, standalone adapters, custom-code checkpoints, GGUF, MLX and quantized weights. A model's family alone does not guarantee a successful export.

| Export format | Behavior |
| --- | --- |
| Automatic | Uses the full converter if installed, otherwise selects a compatible direct exporter. |
| ML Program · FP16 | Traces the installed Transformers implementation and converts it with coremltools. Supports indexed safetensors shards. |
| Neural network · FP32 | Reads a single safetensors file and writes a neural network directly. The serialized graph must fit below 2 GiB. Supports standard GELU encoders and small decoders with standard GPT-2 attention or default/linear rotary scaling. |

Source weight size is not a memory estimate. Conversion may need several times that size in RAM. Start small. The full exporter can still encounter operations unsupported by coremltools. For a small compatible model, try the direct format if tracing fails.

## Inference and hardware

Each saved directory contains `Model.mlpackage`, `bridge.json` and `tokenizer.json`. Keep the three together. The library lists complete exports, newest first. Every conversion uses a fresh directory. Existing models are preserved.

- Inputs are right-padded Int32 arrays named `input_ids` and `attention_mask` with shape `[1, context]`. The app offers contexts from 8 to 512 tokens, subject to the model's position limit. Long inputs trigger an error.
- Embeddings use masked mean pooling and L2 normalization. Check the source model's pooling recipe before comparing vectors. A Sentence Transformers pipeline may include additional layers or normalization.
- Classification applies softmax to logits. Text completion performs a full context pass per generated token, stopping at an end token, the requested token count or the context boundary. Prompts are plain text. Chat templates, sampling and KV caching are outside this version.
- Standard uncased BERT tokenization can run in Swift. Other tokenizers use the saved tokenizer through Python. All forward passes run through Core ML.

The default **Require ANE plan** policy blocks inference when Core ML cannot produce a plan or assigns zero operations to the Neural Engine. Mixed CPU and Neural Engine plans are accepted. This is a preflight check, not runtime profiling. Use **CPU only** to test numerical results separately.

The optional [CPU + Neural Engine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine) option excludes the GPU. You can also allow all devices, choose CPU + GPU or request CPU only. On macOS 14.4 and later the app reports preferred operation counts from [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan). These counts describe the plan. Use Instruments to measure actual hardware activity.

In a non-strict accelerated mode, if the requested configuration fails to load or predict, the app retries once on CPU and displays the failure. Prediction timing excludes conversion, tokenization, compilation, loading and compute-plan inspection.

## Tests

```sh
./scripts/test.sh
BRIDGE_TEST_SNAPSHOT="/path/to/all-MiniLM-L6-v2/snapshot" ./scripts/test.sh
```

The suite runs offline. With PyTorch installed it generates tiny models for all nine direct families, compares direct Core ML predictions against PyTorch, and exercises the app from inspection through classification or completion. The ML Program tests require coremltools. The optional MiniLM test checks a real checkpoint, native tokenization, similarity and CPU fallback. Hub requests are mocked.

## License

[MIT](LICENSE) covers the app source. Model weights and tokenizers have their own licenses.
