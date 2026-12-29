# Roadmap

CoreMLBridge is an early-stage, open-source, local-first Mac application.
Its ambition is to make essentially any Hugging Face model usable on Apple
Silicon, with the largest correctly executable portion converted to Core ML
and with measured Neural Engine acceleration wherever supported.

Universal import, complete Core ML conversion, successful inference, actual
ANE execution, and performance improvement are distinct outcomes. A validated
fallback is valuable but does not count as a full conversion. Some models
cannot run on a specific Mac because of memory, missing weights, licensing,
unsupported operations, or unavailable implementations. We will report these
limits explicitly.

## P0 — Generalized conversion and dependable execution

- [ ] Build a model inventory and architecture-independent intermediate
  representation covering graph topology, tensor types, dynamic dimensions,
  state, operators, preprocessing and postprocessing.
- [ ] Expand beyond the pinned Transformers loaders: newer architectures,
  sharded and alternative weight formats, multimodal processors and
  non-Transformers Hub repositories. Treat untrusted custom code as a separate
  opt-in, isolated execution problem; never execute repository code implicitly.
- [ ] Implement bounded, repeatable conversion strategies: alternative capture
  paths, operator decompositions, shape specialization, partition into Core ML
  subgraphs, and validated runtime bridges. Preserve original weights.
- [ ] Implement persistent, supervised runtimes and available-device fallbacks
  (PyTorch CPU/MPS; MLX and llama.cpp where appropriate). Handle crashes,
  cancellation, timeouts and memory exhaustion without taking down the app.
- [ ] Support stateful generation, KV caches, grouped-query attention, MoE,
  recurrent/state-space and hybrid networks, variable-length audio, diffusion,
  and image-dependent multimodal generation. Make preprocessing and decoding
  part of end-to-end validation.
- [ ] Persist conversion attempts and a resumable import/optimization queue.
  Require explicit approval for new downloads; retry viable strategies during
  idle time and preserve the last working artifact.

**Exit criteria:** frozen, public compatibility corpus across text, vision,
audio and multimodal tasks, plus unseen checkpoints. Publish full/partial/
fallback/blocked outcomes and reasons, including unsuccessful cases.
Every supported task has independent source parity. A blocked conversion
does not prevent safe fallback when a compatible runtime exists.

## P1 — ANE-aware compilation and evidence

- [ ] Complete runtime trace attribution for the recorded ViT test using the
  CPU-only control. Track planned versus physically observed device usage.
  Build an optional trace ingestion and diagnostic workflow with clear
  permission requirements.
- [ ] Develop semantics-preserving graph rewrites: channels-first layouts,
  equivalent 1×1 convolutions for projections where valid, attention
  restructuring, avoiding redundant movement, shape alignment, and fused or
  decomposed operator alternatives.
- [ ] Make mixed precision, weight compression and adaptive quantization
  task-aware across modalities. Evaluate numerical and task-level error,
  memory use, latency, energy and target OS compatibility before promotion.
- [ ] Extend hybrid partitioning to arbitrary supported subgraphs and measure
  the cost of inter-device conversion, synchronization and state handoff.
- [ ] Benchmark realistic pretrained models, multiple Apple Silicon
  generations and RAM configurations, using authorized hardware measurements
  with reproducible conditions. Compare CPU, GPU, ANE-enabled Core ML,
  automatic Core ML, and applicable alternative runtimes.

**Exit criteria:** verified physical ANE execution for compatible models,
reproducible performance comparisons, and a documented rejection path for
a rewrite or precision that compromises quality or performance. Do not
promise ANE-only execution or a speedup for every graph.

## P2 — Adaptive scheduling at scale

- [ ] Expand the current local predictor's coarse workload features with
  real graph and shape metrics, actual batch/sequence lengths, precision,
  sustained load and resource availability. Add measured peak memory,
  throughput, tail latency and energy data where available.
- [ ] Calibrate uncertainty and hold out models, workload shapes and hardware
  families when evaluating routing. Compare regret and benchmarking cost
  against automatic Core ML and exhaustive offline measurements on a
  representative sample.
- [ ] Add adaptive batching and scheduling with per-request delay limits.
  Keep foreground routing deterministic and validated; bound exploration by
  elapsed time, storage, power conditions and expected benefit.
- [ ] Improve persistent per-model/variant measurement provenance and
  invalidation when weights, processors, runtime, operating system or
  hardware change. Support user-defined schedules and locks, rollback,
  revalidation and global storage budgets.
- [ ] Provide optional, explicit-consent sharing of anonymized performance
  records only if privacy and schema are established. Local-only remains the
  default; never transmit prompts, media, credentials or model weights.

**Exit criteria:** a published evaluation showing lower tuning overhead and
competitive end-to-end selection on previously unseen workloads, with
quality gates and safe fallback intact. An estimate never establishes
correctness or ANE execution.

## P3 — Open-source distribution and community

- [ ] Create CI for Swift, Python and application bundling; include offline
  fixtures and optional Apple Silicon hardware integration tests.
- [ ] Provide a predictable installation and dependency setup for ordinary
  Mac users, migration/update procedures and a documented minimum macOS
  and hardware matrix. Ship signed/notarized releases when signing is
  available; explain Gatekeeper and build-from-source options honestly.
- [ ] Document architecture, extension points, model formats, compatibility
  status, troubleshooting, hardware diagnostics and developer export.
  Verify multi-component exports in a separate Swift app without the
  converter environment.
- [ ] Provide issue and PR templates, a private security reporting path,
  contributor instructions, dependency/license review and reproducible
  releases. Do not redistribute third-party model weights without permission.
- [ ] Improve UX for downloads, resumable jobs, fallback status, error
  recovery, storage pressure, benchmarking and accessible controls.

**First public release gate:** a clean installation on a separate Mac,
repeatable tests, transparent known limitations, reliable recovery from
failed imports, and verified execution evidence for representative pretrained
models. The repository can be public during development; this gate governs
release readiness.

## Current baseline

See [VALIDATION.md](VALIDATION.md), [ANE-VERIFICATION.md](ANE-VERIFICATION.md)
and [COMPATIBILITY-PLAN.md](COMPATIBILITY-PLAN.md). Synthetic fixtures exercise
the existing paths but are insufficient to claim broad pretrained coverage.
The current adaptive predictor and background comparisons are initial
implementations requiring calibration on actual workloads. The M1 ViT test
showed a crossover between CPU-favored small batches and ANE-enabled batch
16; the exported trace indexes still require event-level attribution.
