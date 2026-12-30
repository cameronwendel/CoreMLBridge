# CoreMLBridge — Known Limitations

Seeded by Hermes from docs-vs-code audit at 2e74a43. Agents append;
Hermes curates. A limitation is removed only with reproduced evidence.

- ANE physical execution: UNVERIFIED. Authorized compute plan preferred
  ANE for 54/56 ViT ops (Planned). Trace tables `ane-hw-intervals` +
  `CoreAIProfile` exist in `.build/ane-trace.9mERKH/` but event-level
  review found no attributable events during prediction (Agent 09).
- Sandboxed compute-plan runs report CPU for all ops + sandbox extension
  failures; exclude from routing decisions (ANE-VERIFICATION.md).
- M1 ViT probe: CPU+ANE slower at batch 1/4, faster at batch 16
  (0.943 vs 1.080 ms median). No variance published with handoff numbers;
  batch-16 gain ~=12.7% latency — do not generalize.
- Ingestion: single `model.safetensors` or sharded via index only;
  GGUF/MLX/quantized rejected; adapters rejected; `auto_map` rejected;
  text path requires fast tokenizer + vocab_size; loaders limited to
  installed Transformers 4.57.3 (no Qwen3.5 implementation).
- The text strategy registry filters duplicate attempts. ML Program traces
  and direct native export still depend on model and operator support.
  Direct native exports have no TorchScript graph.
- Full-context generation is the baseline. Selected decoders can reuse explicit KV tensors. Source cache parity checks
  are opt-in. Whisper supports greedy English and one feature window.
- Eligible text source runs reuse up to two PyTorch CPU sessions per
  daemon. Media remains one-shot. Cancellation is cooperative. A persistent request that does not reply within ten minutes fails with an unknown outcome. The app retires that worker without replay. See the
  [worker contract](wave6/INTEGRATION.md#persistent-text-worker-at-86c9fb0).
- Adaptive: coarse metadata fingerprint (batch one for text, unknown for media); confidence is a heuristic score, not calibrated probability.
- Release builds are ad hoc signed. The managed installer has been exercised on the development Mac. Independent distribution and notarization remain open.
- Docs discrepancy: README "What works" is accurate for direct adapters;
  VALIDATION.md synthetic results must not be read as pretrained
  coverage. ROADMAP/COMPATIBILITY-PLAN targets are proposals, not results.
- **X1 (Major, Hermes-confirmed).** Unvalidated text packages publish with
  no `status` (`Python/bridge/pipeline.py:132-135` sets `status="full"`
  only when validated); Swift `LocalModel` defaults missing status to
  `"legacy"` (schema 1) / `"full"` (schema 2) (`Sources/BridgeKit/Model.swift:91`),
  so an unvalidated artifact can surface as runnable. Repro: convert a text
  model whose saved-package comparison fails validation yet still publishes.
  Fixed on `integration` in `35cf2e4` (P-03a): text path now always publishes
  explicit `status` (`full`/`blocked`) and explicit `components`; paired
  Python regressions (`test_pipeline.py`) and the Swift pairing test
  (`ModelLibraryTests`) pass in the `00b887d` baseline. Older bundles with
  missing status keep the Swift-default hazard. Do not wire Agent 01
  inspection dicts into publishing without R1 guardrails.
- **V3 (Moderate, reconciled 2026-12-28).** VALIDATION.md reported 24 Swift
  tests + 1 skipped; Hermes serialized `./scripts/test.sh` at `d4e758b`
  executed 37 Swift tests (26 BridgeKitTests + 11 AppTests), 0 failures,
  2 skipped (`testRealMiniLM`, `testExistingOfflinePackage` — both
  environment-gated). The old count is stale documentation, not missing
  coverage; update VALIDATION.md counts opportunistically, never as pass
  evidence by itself.
- **Runtime validation.** The MiniLM source worker passed 100 requests
  with one load. This covers one model and one repeated prompt. There is
  no long-duration memory bound or process-tree termination guarantee.
- **Adaptive routing.** The updated gate reduced synthetic work by 42%
  on the default table. Across 20 additional tables the median reduction
  was 39%. The 50% target remains open. See [performance](PERFORMANCE.md).
- **ANE transforms.** The captured TorchScript permutation scanner and
  FP32/FP16 tensor equivalence tests cover selected rewrites. The [projection rewrite](wave6/DEPLOYMENT.md) runs on selected ML Programs.
  Physical attribution and broad performance gains remain unverified. A
  contaminated CPU trace invalidates hardware attribution of the earlier
  batch-16 ViT difference.
