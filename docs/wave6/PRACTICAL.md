# Practical model checks on Apple M1

The December 30, 2026 run tested retrieval and generation separately from the
[architecture checks](VALIDATION.md). These small hand-written cases can
catch a wrong import task, pooling error or changed answer. They cannot
establish general task accuracy.

The local suite passed 435 Python, 49 BridgeKit and 37 app tests with no
skips. A subsequent Swift run passed both the retrieval test and the new
Qwen2.5 instruction test. The latter returned Paris with source, original
Core ML, explicit KV and optimized layout individually locked to CPU.
The test required no fallback on each request. Temporary test imports and
the two downloaded checkpoints were removed after verification.

## Retrieval

The diagnostic ranks 12 documents for eight queries. For each input it
compares the unpadded source vector against a padded source call. Core ML
uses a fixed 128-token input. The app test separately compares a relevant
passage about tides and an unrelated one about bread. It locks each engine
to CPU, requires the relevant passage to rank first and checks both
similarity scores against the source within 0.005.

| Checkpoint | Source top-1 | Core ML top-1 | Mean vector cosine to source | App comparison |
| --- | ---: | ---: | ---: | --- |
| sentence-transformers/all-MiniLM-L6-v2 | 8/8 | 8/8 | >0.999999 | Passed |
| Qwen/Qwen3-Embedding-0.6B | 8/8 | 8/8 | >0.999999 | Passed |

Both original packages used FP32. Qwen3-Embedding declares a causal
language model head. Automatic detection uses the Qwen3 family plus the
Qwen3-Embedding- name prefix. For a renamed local directory, select
**Text embeddings**. The converter takes the last unmasked hidden state
and normalizes it. The retrieval run supplied the query instruction below.
The app comparison sent plain text.

Run these commands from the repository with the converter environment active.
Use a validated import directory containing bridge.json and its retained source.

```bash
python scripts/check-retrieval.py "$MODEL" --repeat 3 --require-parity
python scripts/check-retrieval.py "$QWEN_EMBED" --policies --require-parity \
  --query-prefix $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: '
BRIDGE_TEST_RETRIEVAL="$MODEL" scripts/dev-swift test --filter WorkspaceTests.testPretrainedRetrievalThroughApp
```

The parity flag requires the same winners and cosine of at least 0.995 for
every query and document. The reference itself can give wrong answers.
Use the reported ranks and reciprocal rank to assess retrieval quality.

### Qwen3 precision comparison

An additional FP16 package passed a masked CPU comparison. It retained
all eight winners for every requested policy, with worst vector cosine
above 0.999998. This separate experiment used the same weights and
tokenizer. The app still defaults to FP32 for Qwen3 embedding imports.

| Execution request | Median milliseconds per text |
| --- | ---: |
| PyTorch CPU, unpadded, two threads | 146.5 |
| FP16 Core ML CPU only | 572.5 |
| FP16 Core ML CPU and GPU | 568.4 |
| FP16 Core ML CPU and Neural Engine | 589.0 |
| FP16 Core ML all | 582.7 |

One call per text, 20 texts per policy, including the first prediction.
Timing excludes loading and tokenization. A separate original-package
run with two calls per text gave 147.3 ms for source and 376.9 ms for
FP32 Core ML CPU. The unpadded source computes fewer positions. Local
tests overlapped parts of these runs. Use the numbers as diagnostics
only. macOS emitted sandbox extension warnings during the policy sweep.
No device placement or power measurement was established.

## Greedy generation

The instruction diagnostic compares raw greedy token IDs, including end
tokens, against an uncached CPU source forward pass. It scores the decoded
answer separately. This isolates conversion from sampling and from generation
settings such as repetition penalties. It does not simulate interactive chat.

| Checkpoint and format | Context / output cap | Exact token sequences vs source | Tasks correct |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct, single-turn ChatML | 128 / 32 | 3/3 for each of original, explicit KV cache and optimized layout | 2/3 on all four backends |
| Granite 4.0 H-350M, plain completion | 64 / 20 | 3/3 for original | 0/3 on both backends |

Qwen returned Paris and correctly reversed the three words. It extracted
both JSON values correctly but wrapped the object in a Markdown code block,
which failed the JSON-only requirement. Its source produced 27 tokens
across the three cases. All three packages reproduced all 27. The FP16
cache failed its conversion check, so the importer retried and published
the FP32 cache. The optimized layout used 168 linear-to-convolution rewrites.

Granite generated empty answers on the first two prompts and continued
the list of colors on the third. That result describes these prompts in
plain completion mode. It says little about other uses of this checkpoint.

### Qwen2.5 CPU timings

| Backend | JSON extraction | Short question | Reverse words |
| --- | ---: | ---: | ---: |
| Source | 3.81 s | 0.29 s | 0.59 s |
| Core ML original | 8.34 s | 0.54 s | 1.11 s |
| Core ML explicit KV | 8.66 s | 3.58 s | 4.14 s |
| Core ML optimized layout | 6.76 s | 0.56 s | 1.18 s |

These are individual calls, in the order shown, including first prediction
overhead and excluding package loading. Other local tests were running.
The explicit cache processes the 57, 43 and 45 prompt tokens one at a time.
It spent 6.95 s reaching the first JSON token, then 1.71 s on the other 20
tokens. The original took 2.52 s to first token and 5.82 s for the rest.
This is why the app needs to measure total completion time and time to first
token separately. No result establishes a winner for longer answers.

### Reproduction

Use the pinned revisions in [PRETRAINED.csv](PRETRAINED.csv), with a
128-token managed Qwen2.5 import and optional variants enabled. The
diagnostic formats its own single-turn Qwen2.5 Instruct prompts. The app
test supplies a formatted prompt directly. Neither adds a chat UI.

```bash
python scripts/check-instruct.py "$QWEN_INSTRUCT" --require-cache --require-parity
BRIDGE_TEST_QWEN_INSTRUCT="$QWEN_INSTRUCT" scripts/dev-swift test --filter WorkspaceTests.testQwenInstructThroughApp
python scripts/check-instruct.py "$GRANITE" --prompt-format plain --max-new-tokens 20 --require-parity
```

The parity flag fails on any changed token. A low task score never becomes
a conversion failure by itself. Review the per-case task scores before
choosing a model. For a checkpoint that needs its own chat template,
supply a matching local snapshot via `--tokenizer-dir`.

## Images and speech

The December 30 M1 follow-up used the existing public checkpoints in
[PRETRAINED.csv](PRETRAINED.csv). We scored 42 calls through the offline
Python worker, split evenly between PyTorch CPU and Core ML CPU. Each model
was imported from its local snapshot with automatic task detection, context
32 and optional variants off. All three imports reported full conversion.

| Task | Pinned checkpoint | Results |
| --- | --- | --- |
| Image and caption retrieval | laion/CLIP-ViT-B-32-laion2B-s34B-b79K | Each engine matched 4/4 captions to images and 4/4 images to captions. Maximum absolute cosine difference across the 16 pairs was 0.00047. |
| Image classification | google/vit-base-patch16-224 | Both engines classified the cat and coffee photos as Egyptian cat and espresso. Maximum absolute logit differences were 0.06519 and 0.01767 respectively. |
| English transcription | openai/whisper-tiny | Both engines transcribed three synthesized sentences with zero normalized word errors. The previous hallucination on silence remains a limitation. |

These are small functional checks. The speech samples use one synthetic
voice in quiet conditions. No human-recorded speech, accents or noise
conditions were evaluated. CLIP compares two projections and does not
generate captions. Two worker invocations aborted during OpenMP shared
memory initialization in the first collection. We reran the missing calls
before scoring the completed set.

### Reproduce the media checks

Copy [media-cases.json](media-cases.json) into a scratch directory. Put
the four named scikit-image sample photos alongside it. The case file
lists the captions, acceptable ImageNet labels and English transcripts.
For the measured speech fixtures we used eSpeak NG and macOS afconvert.
For each sentence, substitute the matching output filename and text.

```bash
espeak-ng -s 145 -v en-us -w raw.wav 'The quick brown fox jumps over the lazy dog.'
afconvert -f WAVE -d LEI16@16000 -c 1 raw.wav utterance-0.wav
```

Run from the repository in the managed runtime. Set each model variable
to a managed folder with its retained source and validated packages.

```bash
python scripts/check-media-tasks.py --cases "$CASES" \
  --clip "$CLIP" --vit "$VIT" --whisper "$WHISPER"
```

The diagnostic checks the reported routes, strict top-1 retrieval in both
directions, cosine difference up to 0.01, classification label agreement and
elementwise logit tolerance of 0.1 plus 5% of the absolute source value.
For each utterance, normalized word error rate must be at most 30% against
the reference and 10% between engines. Empty or potentially truncated
transcripts fail. Images, audio and model weights stay outside the repository.
