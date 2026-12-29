---
name: Model compatibility report
about: Report whether a specific checkpoint converted, validated, and ran. Follow CONTRIBUTING.md.
title: "[Model] "
labels: model-compatibility
---

## Environment

- Mac chip and memory:
- macOS version:
- App commit or release (exact revision):
- Python version:
- Core ML Tools / Transformers / PyTorch versions:

## Checkpoint (exact revision required)

- Model ID or local snapshot identifier:
- Exact revision (Hub commit SHA, or local `sha256-` digest):
- Architecture family / `model_type`:
- Task:
- Input shapes and context length:
- Weight format (safetensors single/sharded, GGUF, MLX, PyTorch, quantized, ...):
- Custom-code / `auto_map` present? (disclose; must never be executed implicitly)
- Checkpoint license (the checkpoint's own license, not this project's MIT license):

## Outcome (report each stage independently)

- Inspection: ready / blocked (diagnostic code or message):
- Conversion: full / partial / hybrid / alternative-only / blocked (reason):
- Validation against source: tolerance used, max error or task metric, verdict:
- Execution engine actually used (Core ML policy name or fallback engine):

Fallback or PyTorch success must be reported as alternative execution, never as conversion coverage.

## Hardware evidence (separate from the outcome above)

- Requested compute policy:
- Compute plan preferred device(s), if observed:
- Physical execution level claimed: Available / Compatible / Requested / Planned / Verified / Beneficial (per component; do not extrapolate from a sibling component)
- Trace or probe record reference (redacted identifiers only; do not attach raw traces):

## Reproduction

<!-- Synthetic or redistributable inputs only. Do not attach weights, private inputs, signed URLs, credentials, or personal paths. -->

## Exact commands run

```
```
