# CoreMLBridge model compatibility and Neural Engine support

**Approved for implementation.** The first implementation and its measured limits are recorded in [VALIDATION.md](VALIDATION.md). The original scope and stress cases remain the acceptance criteria. Historical observations below describe the starting point.


**The goal is verified Core ML conversion for essentially any model on Hugging Face.** Users should be able to import a model into one open-source Mac app, run it locally, see which configuration works best on their Mac and export the Core ML packages for use elsewhere.

**Build the generalized converter first.** Test text, vision, audio and multimodal models from the outset. Measure three outcomes independently for every task. Did the entire task convert correctly? Did the Neural Engine actually run any of it? Which configuration gave the best measured performance?

A model that runs through another engine stays useful while conversion work continues. It earns no credit toward full Core ML coverage. Some repositories lack complete weights, a trusted implementation or operations the installed tools can represent. The app must identify those limits and retain failed attempts in its coverage results.

## Agreed scope

### Conversion and local use

- Accept Hugging Face repositories and local model folders. Build one workflow that can handle new architectures without requiring a fixed list of model names.
- Keep model management, conversion, optimization and execution in CoreMLBridge. Provide developer exports. A separate converter product and SDK are outside scope.
- Pursue complete conversion even if another engine is faster. Try alternative conversion strategies automatically. If blocked in automatic mode, offer a validated local alternative immediately after its quick benchmark and resume conversion when a viable strategy becomes available.
- Use hybrid execution where testing justifies it. Validate the combined result and measure all handoff costs.
- Check every model for Apple Neural Engine (ANE) execution. Verify actual activity wherever compatible, document limitations and show hardware evidence separately from speed.
- Keep the app open source, distribute it outside the App Store and manage the Python environment with uv.

### Performance and user control

- Benchmark each model independently. Start with a quick comparison before first use, then refine the choice using local measurements from real requests and idle background tests. Leave model training out of the learning process.
- Default to **Balanced** for chat. Minimize completion time while limiting the initial wait. Also offer Fastest Start, Fastest Completion and Maximum Throughput. Show comparable measurements and a short reason for the recommendation.
- Let users lock an engine, supported compute configuration and precision per model. Continue learning while locked. If the lock fails, preserve it and let the user decide whether to retry, change settings or return to automatic selection.
- Test quantized and mixed-precision copies. Preserve the original weights. Automatic selection requires task-specific quality checks and a measured advantage for the active goal.

### Storage, downloads and scheduling

- Manage a configurable storage budget. Protect original weights, validated Core ML exports, active configurations, pins and benchmark history. Reclaim redundant experimental copies.
- Ask before each download beyond the initial model. Show size, purpose and expected benefit. Declining leaves unrelated work and existing inference available.
- Run heavy background work by default when the app is open, the Mac is idle and plugged in, and thermal and memory conditions permit. Allow lightweight monitoring on battery. Save progress on quit.
- Offer custom days, hours, power conditions and resource limits, plus **Pause Optimization** and **Optimize Now**. User requests take priority.

## First milestone and evidence

The following test choices and timing defaults are engineering proposals for the M1 MacBook Air. They can be adjusted using measurements. No performance or conversion result is assumed.

| Test | Evidence to collect |
| --- | --- |
| Text | Reopen the existing MiniLM export offline as a regression check. Convert from the original checkpoint separately and check retrieval results. Exercise mixed recurrent and attention layers with [Granite 4.0 H Tiny](https://huggingface.co/ibm-granite/granite-4.0-h-tiny/blob/main/config.json). |
| Vision | Convert [Google ViT](https://huggingface.co/google/vit-base-patch16-224) without a text tokenizer. Compare labels and scores on labeled images. |
| Audio | Convert both stages of [Whisper Tiny](https://huggingface.co/openai/whisper-tiny). Compare transcripts and word error rates on varied clips, including silence. |
| Multimodal | Test [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) with the same question and two images requiring different answers. Check each answer against its label. Score text-only generation separately. |

**Conversion target.** Demonstrate at least one complete conversion in each of the four modalities. Compile and reopen the saved result offline and compare the task output with the original source. A previously saved package alone cannot establish source parity. Keep the named stress cases in the results even when blocked.

**Generalization.** Before tuning, freeze exact revisions, processors, task inputs, minimum sample counts, quality tolerances and target contexts. Reserve a second, unseen checkpoint per task. Test it without repository-specific fixes. Record every outcome before claiming generalization. A successful test set establishes coverage for those cases only.

**Required ANE result.** Verify actual ANE activity during a correct prediction on at least one newly converted model. Check every other test case and record limitations. A performance win on every workload is unnecessary.

**Developer export check.** Close CoreMLBridge, copy a validated export to a clean directory, then compile and run its packages offline in a separate Swift test app without the CoreMLBridge library, source weights or Python environment. Verify expected tensor outputs, component handoffs and state resets. For partial exports, test the advertised component boundaries.

## Constraints recorded before implementation

- The [current app](README.md) handles selected text tasks. The [source reader](Python/bridge/source.py) assumes a tokenizer and vocabulary. The [decoder](Python/bridge/decoders.py) rejects mixed layer types before export. The [pipeline](Python/bridge/pipeline.py) currently chooses a single exporter.
- The [library](Sources/BridgeKit/Model.swift) requires a Core ML package before listing a model. The [workspace](Sources/CoreMLBridge/Workspace.swift) saves a global compute policy and blocks other actions during work. The [text pipeline](Sources/BridgeKit/TextPipeline.swift) can retry a failed prediction on CPU and shows a response only when generation ends.
- The [encoder](Python/bridge/encoders.py) and decoder check PyTorch traces before FP16 export. The [encoder tests](Python/tests/test_encoders.py) and [decoder tests](Python/tests/test_decoders.py) include optional CPU checks on small exported fixtures. These checks leave actual deployment configurations unverified.
- The [current ANE check](Sources/BridgeKit/Inference.swift) looks for a preferred operation in a compute plan. MiniLM previously ran on CPU, but the requested ANE plan failed. No verified ANE run is on record for the milestone.
- The inspected project environment lacks coremltools. [Transformers 4.57.3 is pinned](pyproject.toml) and the installed version lacks a built-in Qwen3.5 implementation. Verify a clean uv setup and compatible loaders. Record the Mac's OS, RAM, free disk, peak conversion memory and target OS for each package. Separate resource and dependency failures from unsupported model operations.

## Proposed shared conversion workflow

1. **Register the exact source.** Save the Hub commit or a fingerprint of local contents before conversion. Track each task, export, validation result, runtime and hardware observation separately. Preserve existing schema-1 imports and retain failed records with a clear reason.
2. **Identify the model's requirements.** Use trusted local loaders to discover processors, input types, shapes, state and component connections. Apply text checks only to stages that need them. Never execute arbitrary repository code automatically. Identify missing base models, weights or loaders explicitly.
3. **Capture and convert.** Share graph capture, operation translation and validation across tasks. Keep task-specific input preparation and decoding in adapters. Try alternative capture methods, tested rewrites using [built-in Core ML operations](https://apple.github.io/coremltools/docs-guides/source/composite-operators.html), bounded shapes or separate component exports. Save successful rules for other compatible models. Record any input limits.
4. **Validate the saved result.** Stage candidate packages, reload them on the intended runtime and compare with the source. Exercise multiple input lengths, initial prompt processing, successive generation steps and reset. Record whether state uses explicit tensors or built-in model state. Publish the versioned manifest and components together only after validation.
5. **Run the task.** The Swift runner reads the manifest, prepares input and executes stages in order. For [Qwen3.5](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5), preserve the vision encoder, image positions and decoder state. For a hybrid split, give each stateful component one owner and test the handoff.
6. **Recover without looping.** Record the failed stage, operation, strategy, resource constraint and tool versions. Try other viable approaches. Once exhausted, wait for a relevant change before repeating work. If nothing runs, keep a repairable entry. A later successful conversion must preserve the working engine and any manual lock.

| Task status | Meaning |
| --- | --- |
| Full Core ML | All model computation for that task runs in standard Core ML packages. Host preprocessing, decoding and orchestration are documented. |
| Hybrid | A required model operation runs outside standard Core ML. Identify the components and dependencies. |
| Alternative runtime only | A validated local engine runs the task while conversion remains open. |
| Blocked or untested | Identify the cause or pending work. Keep these cases in coverage totals. |

Report full conversions over the fixed set of revisions, tasks and input ranges. Break down results by architecture, modality and source format. Show new Hub samples separately so changes in the test set cannot hide regressions.

## Verification and performance

### Neural Engine evidence

Profile a repeatable prediction on the target Mac with [Apple’s Core ML and Neural Engine instruments](https://developer.apple.com/videos/play/wwdc2022/10027/). Match hardware activity to the named model, component and prediction. Repeat with CPU only as a control. Keep the trace reference, revision, compute settings, workload, device and OS. Measure latency separately without profiling.

| Result | Evidence |
| --- | --- |
| Verified | Attributable ANE activity during a correct prediction. |
| Planned, unverified | Core ML prefers ANE operations but no confirming trace is available. |
| No activity observed | A complete trace shows no ANE work during this prediction. |
| Unverified or blocked | Evidence is missing or ambiguous, or the configuration could not run. Include the reason. |

Do not turn planned operation counts into utilization percentages. If only the image encoder has confirmed ANE activity, report it for that component alone. An app-side CPU retry cannot qualify as ANE evidence.

### Fair comparisons and automatic selection

**Quick benchmark.** Check a short built-in example, recording preparation and cold startup separately. Time three warm runs per ready candidate and show the median and spread. For generation, include prompt processing and multiple fixed decoding steps. Allow up to **10 additional seconds** for optional comparisons once the first candidate qualifies. Defer slower preparation and missing downloads. This is a comparison budget. Initial model preparation and noninterruptible calls may take longer.

If Core ML conversion is already blocked and an alternative passes, make it available immediately. Continue optional comparisons in the background.

**Provisional choice.** Label a sole success “Only engine tested successfully.” Keep incomplete, retried, interrupted or inaccurate samples out of the ranking. Do not extrapolate a short run to long contexts. If no candidate qualifies, display the failure instead of assigning a winner.

**Comparisons.** Match checkpoint, preprocessing, workload, precision, output length and cache state. Compare CPU alone with CPU + ANE, and CPU + GPU with all devices enabled. Compare whole-task performance with the local source implementation on CPU or MPS and with compatible alternative runtimes such as MLX-LM or llama.cpp. Show missing comparisons. Profile hybrid splits against the best single engine, including synchronization, data movement, startup, state transfer and combined peak memory.

**Balanced.** Start with a configurable **one-second target** for the first visible chat text. Among qualified engines expected to meet it, minimize predicted completion time using recent workload lengths, output limits, load state and switching costs. If all miss, favor the quickest start and disclose the miss. For single-result tasks compare completion time and throughput at equal batch size.

**Example.** If one engine starts at 0.25 seconds and finishes in 10 seconds while another starts at 1.25 seconds and finishes in 6 seconds, Balanced picks the first under the proposed target. Fastest Completion picks the second. These are illustrative values.

**Measurements.** Time from submission through final output. Stream text and record the first visible response. Distinguish background time to displayable text from UI latency. Show cold and warm timings, generation rate, total time, peak memory, precision, sample count, variation, test date and the reason for the recommendation. Report the actual runtime and any fallback on each request.

**Learning.** Keep local summaries of lengths, timings, load state, memory and failures. Exclude prompts, responses and token IDs. Separate results by checkpoint, task, input range, runtime version, precision, device and OS. Retest after updates, workload changes or sustained slowdowns. Alternate test order and require a repeatable gain beyond timing variation before switching. Finish each response on its starting configuration. Never override a lock or silently retry outside its compute policy.

### Adaptive quantization

Generate supported 8-bit, 4-bit and mixed-precision candidates independently from the reference. Test higher precision for sensitive layers. Track weights, activations and state separately. Evaluate saved candidates on held-out inputs against the original pinned checkpoint. The quick benchmark alone cannot qualify a newly quantized copy.

Check retrieval rankings and vector similarity for embeddings, labels and scores for classifiers, and fixed-prefix probabilities, task answers, stopping and reset behavior for generation. Use the speech and image-pair checks above. Require task-specific quality limits set before testing. Show measured differences, confidence limits where available and sample counts. Missing or inconclusive evidence keeps a variant out of automatic selection. Retain the last validated configuration for rollback.

## Application operations

**Developer export.** Add **Export Core ML** beside **Show in Finder** in the [model library](Sources/CoreMLBridge/App.swift). Let users export a validated variant even when another runtime wins. Provide a standard `.mlpackage` or a folder of packages. Include a versioned manifest for multiple components and offer processor assets, labels, tensor and state interfaces, order, decoding, minimum OS, source revision and license information. Mark hybrid exports partial and identify the missing stages. Explain when no component can be exported. Exclude credentials, absolute paths, usage history and user data.

**Downloads.** An explicit initial import covers the selected model revision and required files. Show the file set and known sizes. Background workers check verified local paths and cache entries first, without implicit Hub requests. For extra transfers, offer **Download once**, **Link local files** and **Skip**. Bind approval to the displayed revision and file list. Replacing an evicted file requires fresh approval. Check that declining a missing shard survives restart without repeated prompts or transfers.

**Local recovery example.** The existing MiniLM export can run offline. The exact source revision was missing from the inspected cache. Offer to relink a local source or approve about 91 MB of original weights plus any missing configuration files for the source comparison.

**Storage.** Reserve peak space for staging, compilation and outputs. Maintain ownership and references for every component. Never delete user files, shared cache targets, independent exports, in-use files, pinned dependencies or the last working offline copy. Remove abandoned staging first, then rebuildable, unpinned experiments. Retain recipes and measurements. If protected files fill the budget, pause optional work. Revalidate rebuilt copies.

**Background work.** Process one heavy job at a time in isolation from foreground inference. Pause during Low Power Mode, thermal or memory pressure, sleep or user activity. Support overnight windows. Save progress at safe boundaries, discard interrupted timings and recheck eligibility after wake or relaunch. The app can work while minimized and quits when the last window closes. Measure worst-case foreground delay during compilation or prediction. Keep first-use tests and user-initiated work available on battery.

## Delivery and review

After approval, delegate conversion, runtime and benchmark work to GPT-6.1 Terra subagents at high reasoning effort. Coordinate shared interfaces and independently verify integrated behavior. Begin with the common import, conversion and validation workflow across all four modalities. Use the resulting evidence to guide performance tuning, background scheduling and developer export tests. Report measured outcomes, blocked cases and remaining coverage gaps.
