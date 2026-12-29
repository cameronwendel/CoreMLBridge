---
name: Bug report
about: Something in CoreMLBridge behaved incorrectly. Follow CONTRIBUTING.md.
title: "[Bug] "
labels: bug
---

## Environment

- Mac chip and memory:
- macOS version:
- App commit or release (exact revision):
- Xcode / Swift version:
- Python version:
- Core ML Tools / Transformers / PyTorch versions (if relevant):

## Model (if the bug involves one)

- Model ID:
- Exact revision (Hub commit SHA, or local `sha256-` digest):
- Task and input shapes:
- Weight format (safetensors, GGUF, MLX, PyTorch, quantized, ...):
- Custom-code / `auto_map` present? (disclose; such repositories must never be executed implicitly):

## What happened

<!-- Steps to reproduce with synthetic or redistributable inputs only. -->

## Expected vs actual

## Outcome classification

Check every outcome that applies; a fallback success is **not** a Core ML conversion:

- [ ] Full Core ML conversion attempted
- [ ] Partial conversion
- [ ] Alternative/fallback execution (name the engine)
- [ ] Blocked / failed (include the diagnostic)

## Requested policy vs verified hardware

- Requested compute policy:
- Compute plan observed (preferred device), if any:
- ANE/physical hardware execution: verified / planned only / unverified (say which; a plan is not proof)

## Performance evidence (only if claiming a timing result)

- Warmup count, sample count, median and tail latency:
- Comparison policy:
- Power/thermal conditions, if available:

## Logs

<!-- Paste redacted text only: remove credentials, signed download URLs, personal paths, private model identifiers and private inputs. Do not attach model weights, private inputs, or raw traces. -->

## Exact test commands run

```
# e.g. ./scripts/test.sh, or the narrow command you used
```
