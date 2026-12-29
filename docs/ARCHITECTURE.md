# CoreMLBridge — Architecture (current state, observed)

SwiftUI macOS app (`Sources/CoreMLBridge/`) + `BridgeKit` library
(`Sources/BridgeKit/`) + Python worker (`Python/worker.py`, one JSON
request on stdin, progress + one result on stdout).

Intended pipeline (see MASTER-STATUS.md phases):
HF/local model → inspection/manifest (Agent 01, `Python/bridge/source.py`)
→ computational graph capture (Agent 02, new; today: direct
`torch` tracing inside `encoders.py`/`decoders.py`/`bert_native.py`/
`decoder_native.py`/`modalities.py`) → conversion planner (Agent 03,
today: branching in `pipeline.py` with one fallback retry to the direct
exporter, then source fallback) → candidates: standard Core ML /
ANE-optimized (04) / quantized (07) / hybrid (05) → independent
validation (10; today `validate_text()` CPU comparison, atol/rtol 0.05)
→ adaptive selection (08; existing `AdaptivePredictor.swift`,
`WorkloadFingerprint.swift`, `RoutingMemory.swift`, `Exploration.swift`
— audit before extending) → execution (Swift `InferenceEngine` for
Core ML with persistent compiled-model cache; Python source worker
reloads per request today) → telemetry/benchmarks (09; Swift
`BenchmarkRunner`, `scripts/ane-probe.py`, `scripts/vit-policy-check.py`)
→ local learning (history capped at 256 samples ×2, no prompts stored).

Observed limitations that shape Phase 1 (from code + VALIDATION.md):
text-only ingestion assumes `tokenizer.json` + vocab; GGUF/MLX/quantized
and custom-code checkpoints are rejected at inspection; media tasks are
partial (Whisper greedy English only, CLIP towers, generic VLM open);
no KV cache (full-context recompute per token); source runtime reloads
per request; ANE execution unverified (compute plan = Planned only);
no CI (.github absent); no `docs/` tree before this scaffolding.
