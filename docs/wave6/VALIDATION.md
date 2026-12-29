# Local integration results, December 29, 2026

See [follow-up deployment checks](DEPLOYMENT.md) for additional families, explicit caches and projection rewrites.

The app imported and ran the nine generated text families through the registry.
A separate test forced a direct export failure. The conversion record preserved
the failed attempt and published a working source alternative. The app then
matched the fixture's independently calculated classification. Repeated
strategy signatures are checked in the registry tests and app fixtures.

The packaged build passed strict ad hoc signature verification. Its Python
files matched the checkout byte for byte. The offline suite passed 372 Python
tests in two discovery processes. The combined Swift run passed 75 tests and
skipped the optional MiniLM snapshot test. That test subsequently passed
separately with the pinned snapshot below. The previously reported combined
runner stall did not recur in the final run.

## Pretrained smoke checks on Apple M1

Only public safetensors and supporting data files were used. No repository
code was loaded. The four snapshots totaled 1,202,140,141 bytes. Weight
hashes matched the pinned repository LFS metadata. No weights are included
in this repository. These inputs test conversion and agreement. Assessing
task accuracy requires a larger independent dataset.

| Checkpoint | Revision | Result |
| --- | --- | --- |
| sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | FP32 ML Program, 128-token context. The Swift test checked native tokenization, a normalized 384-element embedding and reference cosine within 0.005. Both requested compute configurations preferred CPU for all 167 operations. Strict ANE mode correctly rejected the plan. |
| google/vit-base-patch16-224 | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | Image classifier converted. CPU Core ML and source agreed on the top label for a generated image. |
| openai/whisper-tiny | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | Encoder and decoder converted. Both returned “you” on a second of silence. This is a false transcript in both paths. |
| laion/CLIP-ViT-B-32-laion2B-s34B-b79K | `1a25a446712ba5ee05982a381eed697ef9b435cf` | Both towers converted. Image-text cosine was 0.41611 from source and 0.41594 from Core ML on a generated image and prompt. |

The LAION checkpoint is an additional test. The OpenAI CLIP corpus entry
lacked safetensors at the inspected revision. The one-time local download
approval does not authorize downloads on other machines. The public corpus
template retains its opt-in defaults.

## Reproduction with local snapshots

Run from the checkout with the full converter environment. Set each shell
variable to the corresponding local directory. The media checks use
temporary libraries. They compare source and Core ML under CPU-only policy.

```sh
./scripts/build-app.sh
worker="$PWD/dist/CoreMLBridge.app/Contents/Resources/Python/worker.py"
BRIDGE_TEST_SNAPSHOT="$MINILM" BRIDGE_TEST_APP="$PWD/dist/CoreMLBridge.app" ./scripts/test.sh
.venv/bin/python scripts/worker-soak.py --embedding "$MINILM"
for snapshot in "$VIT" "$WHISPER" "$CLIP"; do
  .venv/bin/python scripts/check-media.py "$snapshot" --worker "$worker" || exit 1
done
.venv/bin/python scripts/agent08_eval.py
```

## Boundaries

- Trace-based conversion records the graph used by compatible exporters.
  Direct native formats lack a TorchScript trace. A captured graph describes
  the traced input shapes. Rewrites are candidates until lowered and tested.
- Cache parity checks for causal decoding and Whisper are opt-in source
  diagnostics. Native MLState execution remains open.
- Worker cancellation covers the direct child. A descendant can survive.
  After child exit the reader bounds draining to 0.5 seconds. A very large
  unread reply may be lost. There is no general persistent reply deadline.
- A fresh Core AI trace failed to start when Instruments could not connect
  to DTServiceHub. No new trace was collected. Compute policies and elapsed
  time cannot establish physical ANE use.
