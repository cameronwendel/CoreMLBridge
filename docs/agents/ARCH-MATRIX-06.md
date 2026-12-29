# Agent 06 — Architecture Evidence Matrix

Scope: modern-architecture handling in CoreMLBridge today, per target:
current handling, missing mechanism, and the specific diagnostic that
would prove or refute support. Evidence is code/config citations at
integration tip `07a3bbbb5ce3d7eb5d4d00dfe1362e39cd791011` plus the
installed-library check below. No checkpoint was downloaded, converted,
or executed for this matrix; synthetic-fixture evidence is labelled as
such and never read as pretrained coverage (MASTER-STATUS evidence
discipline). **Fallback/alternative execution never counts as full
Core ML conversion**, and a successful `.mlpackage` export alone never
counts as validation.

## Installed-library evidence (checked this slice)

- Shared venv interpreter:
  `"${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python"`
  (`include-system-site-packages = true`, base conda env `MLX_LM`).
- Installed Transformers is **4.57.3**: `transformers/__init__.py:21`
  reads `__version__ = "4.57.3"` in the interpreter's site-packages;
  `pyproject.toml:19` pins `transformers==4.57.3` and `uv.lock:396-397`
  locks version `4.57.3`. This matches `docs/KNOWN-LIMITATIONS.md:18`
  and `VALIDATION.md:3`.
- **Qwen3.5 loader gap (recorded, not invented):** no `qwen3_5` /
  `Qwen3_5` entry exists anywhere under the installed
  `transformers/models/` (content search, 0 hits), and none in
  `transformers/models/auto/` mappings. Corroborated in-repo:
  `docs/COMPATIBILITY.md:50-51`, `docs/KNOWN-LIMITATIONS.md:18`,
  `docs/agents/CORPUS-10.csv` MULTI-01 row (expected
  `missing-dependency`). `AutoConfig`/`AutoModelForImageTextToText`
  cannot load a `qwen3_5` checkpoint with this install; support would
  require a Transformers upgrade decision (owner/Hermes), which is out
  of scope here.
- **Granite Hybrid loader gap:** no `granite_hybrid` / `GraniteHybrid`
  entry in the installed `transformers/models/` (0 hits). The installed
  causal-LM mapping does contain dense `granite`
  (`modeling_auto.py:687 GraniteForCausalLM`) — dense Granite support
  must not be read as Granite 4.0 H Hybrid support.
- Loaders that *do* exist in 4.57.3 causal-LM mapping include
  `mamba` (`MambaForCausalLM`, modeling_auto.py:487/701), `olmoe`
  (:722), `gpt_oss` (:685), `falcon_h1` (:664), `phi` (:728),
  `starcoder2` (:752). Image-text-to-text mapping includes
  `qwen2_vl` (:995), `gemma3` (:1024), `idefics3` (:980). Loader
  presence is necessary, not sufficient: local validators below reject
  or leave untested most of these families.

## Summary

| Target | Today (code-backed) | Missing mechanism | Verdict |
|---|---|---|---|
| Dense Qwen2/Qwen3, Llama, Mistral (+GPT-2) | Direct fixed-length ML Program + direct neuralNetwork exporters; greedy full-context recompute | KV cache, chat template, sampling, SWA layers, some RoPE variants | Synthetic-fixture validated path; real-checkpoint BLOCKED (no approved checkpoint) |
| Granite (dense) | Same decoder path as above, incl. Granite multipliers in direct exporter | Same as dense | As above; keep separate from Hybrid |
| Granite 4.0 H Hybrid | No loader in installed Transformers; no recurrent state anywhere | Loader, recurrent state, hybrid layer pattern | BLOCKED — must not inherit dense Granite results (CORPUS HYB-01) |
| MoE (OLMoE, GPT-OSS, …) | No MoE handling; dense MLP assumed by direct exporter; generic trace untested | Router/top-k/expert dispatch, grouped ops; GPT-OSS checkpoint is native MXFP4 (quantized → rejected) | BLOCKED pending approved checkpoint + diagnostic below |
| Mamba SSM | Loader exists; generic full-trace path theoretically reachable, untested; no recurrent state | Recurrent/conv state carrying, scan ops, mask semantics | BLOCKED pending synthetic diagnostic |
| ViT (image classification) | Media route: processor → pixel tensor → traced classifier → logits, argmax parity | Dynamic sizes/batch, DeIТ/Swin/ConvNeXt processor variance, ANE attribution | Fixture path exists; real labeled-image evidence BLOCKED |
| Whisper | Separate encoder/decoder Core ML packages, greedy English, synthetic prefix parity | KV/cross cache, long-form/timestamps, real-speech WER | Synthetic only; transcript accuracy unverified (pipeline.py:189) |
| Qwen3.5 / generic VLM | No loader (above); generic imageText source generation only | Loader, vision fusion, image positions/MRoPE, KV, chat template | BLOCKED (`missing-dependency` expected, MULTI-01) |
| CLIP | Both towers independently exported/verified; hybrid per-tower fallback disclosed | Only `clip` special-cased; other dual encoders generic-source | Fixture validated; real paired evidence BLOCKED |
| Small latent diffusion | Nothing: no task, family, component, or scheduler code | Entire component/state model | BLOCKED — spec only (below) |

## Per-target evidence

### 1. Dense causal decoders — Qwen2, Qwen3, Llama, Mistral (and GPT-2)

Current handling:
- Family/head registry is exactly six entries:
  `Python/bridge/decoders.py:10-18` (`gpt2`, `llama`, `qwen2`, `qwen3`,
  `granite`, `mistral`). Other families fall through to
  `registry.implementation()` (`Python/bridge/registry.py:3-16`), i.e.
  only whatever the *installed* Transformers mapping contains.
- Full-trace exporter: fixed-length `[1, length]` inputs, a baked
  4-D causal mask bias and position buffer (`decoders.py:80-84`),
  `use_cache=False` on every internal call (`decoders.py:89-98`),
  last-real-token logit selection (:100-103), trace-vs-source parity
  check before export (:131-140), ML Program conversion at fixed shape
  (:154-168).
- Direct exporter (`Python/bridge/decoder_native.py`): data-only
  neuralNetwork graph; supports only silu MLPs with
  `partial_rotary_factor == 1` and RoPE `default`/`linear`
  (`decoder_native.py:15-26` — note `llama3` RoPE is *not* direct-
  supported); GQA grouping handled by repeating KV heads
  (:66-70, :143-144, :172-174); precomputed rotary tables (:130-148);
  Granite multipliers (:113-119); <2 GiB FP32 lower-bound gate
  (:29-45).
- Generation loop lives outside the package: "Text completion performs
  a full context pass per generated token… Chat templates, sampling
  and KV caching are outside this version" (`README.md:79`);
  `docs/KNOWN-LIMITATIONS.md:23-24` ("no KV cache, no chat templates,
  no sampling; full-context recompute per token"). The retained-source
  fallback (`Python/bridge/text_source.py:40-42`) delegates to
  Transformers `generate(do_sample=False)` — greedy, and fallback
  execution is not Core ML conversion.
- Validation gates before load: encoder-decoder/cross-attention and
  quantized configs rejected (`decoders.py:30-35`); context length
  bounds (:37-46).

Missing mechanisms:
- **KV cache**: absent from both Core ML paths (`use_cache=False`);
  every token recomputes the full right-padded context. Position
  contiguity/reset semantics therefore have no owner today — this
  slice's `bridge/state.py` is the proposed owner contract (§ State).
- **GQA**: handled in the direct graph (KV-head repeat) and implicitly
  by the HF trace in the full exporter; no mismatch diagnostic binds
  `num_key_value_heads` dividing `num_attention_heads` on the full
  path beyond loader errors.
- **SWA**: sliding-window layers are rejected unless every layer is
  `full_attention` (`decoders.py:50-53`), and Mistral requires
  `sliding_window >= length` (:47-49). A genuine SWA checkpoint (mixed
  layer types) cannot convert today.
- **RoPE**: full exporter accepts `rope_type` in
  {`default`, `linear`, `llama3`} and rejects e.g. `dynamic`
  (`decoders.py:54-59`, covered by `test_decoders.py:36`); direct
  exporter accepts only `default`/`linear` and full rotary
  (`partial_rotary_factor == 1`).
- **Chat template / sampling**: plain-text prompts only
  (`text_source.py:27` encodes raw text; `pipeline.encode` adds special
  tokens only, `pipeline.py:25-29`); greedy argmax everywhere
  (Swift loop per README:79; `do_sample=False` in source fallback).

Specific diagnostic: per family, an owner-approved pinned checkpoint
run through (a) config preflight table (layer types, RoPE, SWA, GQA
ratios read from the pinned `config.json`, as the corpus requires),
(b) prefix-parity probes at lengths 1/3/7/8 like
`test_decoders.py:70-80`, (c) saved-package comparison
(`pipeline.validate_text`, `pipeline.py:204-227`). Synthetic tiny-model
parity already exists for all six direct families
(`test_decoders.py:88-147`); real-checkpoint rows GEN-01…10 in
`CORPUS-10.csv` remain `approval=no`.

### 2. Granite 4.0 H Hybrid — separate from dense Granite

Current handling:
- Dense `granite` is a direct family (above). The Hybrid checkpoint
  (`ibm-granite/granite-4.0-h-tiny`, CORPUS HYB-01) is a different
  architecture: recurrent (Mamba-style) layers interleaved with
  attention layers carrying KV state. `docs/COMPATIBILITY.md:40-42`:
  "Todays tested Granite fixture is dense; hybrid state must be
  exercised explicitly and must not inherit dense results."
- Installed Transformers 4.57.3 has **no** `granite_hybrid` loader
  (evidence above), so `registry.implementation()` would raise
  "no built-in generation implementation" (`registry.py:14-15`);
  `decoders._HEADS` has no hybrid entry; `decoder_native` assumes
  attention+MLP in *every* layer (`decoder_native.py:150-195`) and its
  `supports_config` family tuple excludes any hybrid type (:22).

Missing mechanisms: loader (dependency decision), **recurrent state**
per recurrent layer + **KV cache** per attention layer under one owner
per component, hybrid layer-pattern validation (today's
all-`full_attention` gate, `decoders.py:50-53`, would reject the real
config even if a loader appeared), and a decode step that advances
both state kinds.

Specific diagnostic: at pinning, read the real `config.json` (layer
pattern, recurrent dims, state shapes — corpus row is deliberately
`estimate-unknown` until then); then a two-session recurrent+KV reset
test against `bridge/state.py` (session A hybrid state must not appear
in session B), then prefix parity state-carried vs full recompute.
**Blocked** until owner approves the checkpoint and a loader exists.

### 3. MoE (OLMoE, GPT-OSS, Mixtral-class)

Current handling: none specific. The direct exporter builds exactly
one dense gate/up/down MLP per layer (`decoder_native.py:188-194`)
and `supports_config` excludes non-listed families (:22). The generic
full-trace path (`decoders.py:77-91`, full-model branch) could in
principle trace an MoE forward, but no fixture, probe, or corpus run
exercises it; CORPUS HYB-02 (OLMoE) is `unsupported_probe` and HYB-04
(GPT-OSS) is `quantized_reject_expected`.

Missing mechanisms: **MoE routing** (router logits, top-k, expert
dispatch/combine, shared-expert handling), capacity/load-balance
semantics, and grouped expert matmuls in coremltools. GPT-OSS adds a
hard ingestion stop: its native MXFP4 checkpoint is quantized, and
quantized configs/weights are rejected (`decoders.py:32-33`;
`KNOWN-LIMITATIONS.md:15-18`) — recognized-but-unsupported is the
honest outcome today.

Specific diagnostic: tiny synthetic MoE config (2 layers, 4 experts,
top-1) through the generic trace path only, recording router indices
and checking missing/mismatched expert keys (the loader already
rejects incomplete checkpoints, `decoders.py:118-119`); export attempt
only inside a Hermes window. No real-checkpoint claim is possible
without owner approval.

### 4. Mamba SSM

Current handling: loader exists in 4.57.3 (`MambaForCausalLM`;
modeling_auto.py:487/701) and CORPUS HYB-03 (held-out) expects
`unsupported_probe`. Locally, `decoders.validate_config`'s layer-type
gate (`decoders.py:50-53`) is vacuous for a config without
`layer_types`, so a Mamba config could reach the generic full-model
trace branch (`decoders.py:88-91`) — but that branch passes a 4-D
causal *attention* mask as `attention_mask` and `use_cache=False`,
semantics an SSM forward may reject or ignore differently, and there
is no local fixture proving either way. Direct exporter:
`supports_config` excludes `mamba` (`decoder_native.py:22`).

Missing mechanisms: **recurrent state** (conv + SSM state per layer)
carried between decode steps — today nothing carries any state;
scan/conv1d exportability in coremltools; correct mask semantics.

Specific diagnostic: tiny `MambaConfig` fixture generated locally
(no download): compare generic-trace next-token logits vs HF
prefix logits at 1/3/7 tokens (the `test_decoders.py:70-80` probe
shape), then state-carried step equivalence (recurrent state from
`bridge/state.py` vs full recompute) must match before any timing.
Held-out discipline: HYB-03 must not be tuned against.

### 5. ViT (vision classification)

Current handling: media route — `modalities.convert_image`
(`Python/bridge/modalities.py:30-50`) loads
`AutoModelForImageClassification`, requires the processor to yield one
`pixel_values` array, traces pixel→logits, and verifies the saved
package by argmax agreement on synthetic samples. Runtime accepts
only image/audio classification on the Core ML path
(`modalities.py:96-98`). `README.md:65`: "Processor must provide one
pixel array." Hardware status is *Planned*, not verified:
compute-plan preference for 54/56 ops, runtime attribution UNVERIFIED
(`MASTER-STATUS.md:65-66`).

Missing mechanisms: variable image sizes / patch-embed interpolation,
batch > 1 in the converted route, DeiT/Swin/ConvNeXt processor and
architecture variance (CORPUS VIS-03…06 are probes, VIS-05 held out),
logit-level parity (argmax-only checks can pass a badly wrong
classifier), and any ANE evidence. ViT is stateless per request, so
ModelState does not apply; the owner-component question is conversion
coverage per policy.

Specific diagnostic: CORPUS VIS-01 protocol — labeled images, real
Google ViT processor assets, per-policy logits with pre-registered
tolerance, silence/edge inputs; batch 1/4/16 timing reported
separately with variance (`KNOWN-LIMITATIONS.md:12-14` warns the
existing batch-16 number must not be generalized).

### 6. Whisper

Current handling: two packages — encoder and decoder
(`Python/bridge/whisper_bridge.py:9-32`), exported and prefix-checked
on synthetic audio (`whisper_bridge.py:76-109`), then published as
`status="full"` with the explicit diagnostic "Greedy English only…
Transcript accuracy unverified" (`pipeline.py:184-191`). Decoding is
greedy English (`_options`, `whisper_bridge.py:44-57`; suppress-token
handling :60-68), one feature window (:81-82, :123-124), decoder
recomputes the full prefix every step with `use_cache=False`
(:27-30, :143-150).

Missing mechanisms: decoder self-attention **KV cache** and
cross-attention memory reuse (encoder memory is recomputed per run
call path and held only as a local activation, :141); long-form
chunking, timestamps, language/task variety beyond the constructed
English-transcribe prompt; beam/sampling. State ownership if caching
lands: decoder KV owned by the Decoder package, reset per request.

Specific diagnostic: CORPUS AUD-01 — real Whisper Tiny processor
assets, labeled speech + silence, word-error-rate (synthetic prefix
checks explicitly do not count), then state-carried vs recompute
prefix parity.

### 7. Qwen3.5 / generic VLM

Current handling: **blocked at the loader** (evidence above; no
support is invented). If a loader existed, today's generic path is
source-only: `modalities.TASKS`/`load` map `imageText` to
`AutoModelForImageTextToText` + `AutoProcessor`
(`modalities.py:12-20`), source generation via `model.generate`
(:120-123), and `pipeline.convert_modality` publishes the honest
diagnostic "Core ML conversion for this task is not implemented; the
local source model loaded" (`pipeline.py:192-193`). `README.md:69`:
"Generic vision-language conversion and model-specific chat templates
remain open."

Missing mechanisms: loader (Transforms upgrade decision), **vision
encoder + multimodal fusion** (image tokens spliced into the decoder
stream), image position handling (MRoPE-class), image preprocessing
as part of the contract, decoder **KV cache including image tokens**,
chat template, sampling. The same gaps apply to Qwen2.5-VL / Gemma3 /
SmolVLM rows (loaders exist in 4.57.3; nothing converts them);
MULTI-01's expected denominator outcome today is
`missing-dependency`.

Specific diagnostic: gate 0 is a loader-presence probe
(`model_type == qwen3_5` in the installed mapping) recorded without
download; gate 1 (post-approval only) is MULTI-01's paired-image
protocol — same question, two images, different correct answers,
text-only scored separately (`COMPATIBILITY.md:48-51`).

### 8. CLIP

Current handling: the one genuinely hybrid-aware media path.
`clip_bridge.py` exports image and text towers as separate packages
(`_wrappers`, :47-67), verifies each by cosine ≥ 0.999 against source
(:77-78) plus a joint 3×3 cosine-matrix parity check (:107-114), and
publishes `full` only when both components survive; one tower ⇒
`alternative`/`hybrid` with the failed tower disclosed (:115-117).
Runtime routes per tower and labels each route (`clip_bridge.py:143-156`).
Preprocessing is checkpoint-specific and enforced locally: tokenizer
must carry the EOS template and fit `text_config` length (:27-44).
Dispatch is special-cased by family/task (`pipeline.py:160-163`,
`modalities.py:63-65`); stateless per request — no ModelState needed.

Missing mechanisms: any non-CLIP dual encoder (SigLIP etc.) falls to
generic source-only; tower parity beyond three solid-color synthetic
prompts is unproven (CORPUS MULTI-02 requires a real paired matrix).

Specific diagnostic: real paired image–text cosine matrix with
per-tower parity reported separately; a hybrid result must keep the
fallback tower labelled — one Core ML tower never upgrades the whole
model to full conversion.

### 9. Small latent diffusion

Current handling: **none**. A content search of `Python/bridge/` for
diffusion/UNet/latent/scheduler finds no task, family, component, or
loop code; `modalities.TASKS` (`modalities.py:7`) has no diffusion
task and ingest has no diffusion family detection.

Missing mechanisms: the whole component/state model — text encoder,
UNet/DiT denoiser, VAE decoder as separately owned conversion
candidates; scheduler-owned latent state across denoise steps
(timestep + latent tensor are step state, analogous to recurrent
state with an owner); seed/reproducibility contract; per-component
parity on a fixed latent.

Specific diagnostic: none runnable today. First milestone (spec
only, owner-approved tiny checkpoint + Hermes window): inventory
pinned config components, convert each separately, fixed-seed latent
parity per component, then end-to-end sample parity. Until then this
row stays `untested-blocked` in every denominator it appears in.

## Cross-cutting mechanisms (today, code-backed)

| Mechanism | Dense decoders | Hybrid/MoE/Mamba | Whisper | VLM | CLIP/ViT |
|---|---|---|---|---|---|
| KV cache | Absent (`use_cache=False`, decoders.py:89-98) | Absent | Absent (`use_cache=False`, whisper_bridge.py:29) | Absent | n/a stateless |
| Recurrent state | n/a | Absent everywhere | n/a | Absent (hybrid VLM) | n/a |
| GQA | Direct: KV repeat (decoder_native.py:172-174); full: HF trace | Untested | n/a (MHA) | Untested | n/a |
| SWA | Rejected unless full_attention everywhere (decoders.py:50-53) | Rejected by same gate | n/a | n/a | Windowed ViT untested |
| RoPE | default/linear/llama3 full; default/linear direct; dynamic rejected | Loader-dependent, untested | Learned positions | Image positions absent | n/a |
| MoE routing | n/a (dense MLP assumed) | Absent | n/a | Absent | n/a |
| Multimodal fusion | n/a | n/a | Cross-attn memory per run (whisper_bridge.py:28) | Absent | Towers + host-side cosine (clip_bridge.py) |
| Preprocessing | Plain text encode (text_source.py:27) | Same | Processor feature window, 1 window | Processor outside package | Processor-owned, enforced (clip_bridge.py:27-44) |
| Chat template | Absent (README.md:79) | Absent | n/a (prompt tokens hand-built, whisper_bridge.py:44-57) | Absent (README.md:69) | n/a |
| Sampling | Greedy only | Greedy only | Greedy argmax (:61-68) | Greedy source only | n/a |

## ModelState mapping (this slice: `Python/bridge/state.py`)

Contract (INTERFACES v0.1): `{kvCache?, recurrentState?, shape/dtype,
reset semantics, owner component}`. `ModelState.to_dict()` emits
exactly that shape; `to_graph_state_entries()` proposes additive
`kv_cache`/`recurrent_state` kinds for Agent 02's graph `state[]`
(patch spec P-06-A — proposal only, Hermes ratifies).

| Target | Owner component(s) | State kind | Reset boundary |
|---|---|---|---|
| Dense decoder decode loop | Decoder package | KV per layer | New session / explicit reset; fence invalidates stale holders |
| Granite 4.0 H / Mamba / Falcon-H1 | Recurrent layers + attention layers (separate owners per component) | Recurrent + KV | Same; session B must never observe session A tensors |
| Whisper decoder | Decoder package | Self-KV (+ cross memory is a per-request activation, not carried state) | Per transcription request |
| VLM decoder | Decoder (incl. image tokens) | KV | Per conversation session |
| ViT / CLIP / diffusion text/VAE encoders | — | Stateless | n/a |
| Diffusion denoiser loop | Scheduler-held loop component | Latent + timestep (future `recurrent_state`-like entry) | Per generation, fixed seed |

Session semantics implemented and tested: every op requires the bound
session id (and optional fence); `reset()` clears KV+recurrent and
bumps the epoch; `begin_session()` rebinds and rejects the old id;
`clone_for_session()` starts empty and independent; snapshots are
immutable tuples detached from later appends. Content digests exclude
session/epoch so "reset ⇒ fresh-state digest" is directly assertable.

## Prefill/decode measurement plan (plan only — no benchmark run)

No timing is claimed by this slice. When Hermes opens a serialized
benchmark window with owner-approved checkpoints, the protocol is:

1. **Correctness gate first.** State-carried decode (KV/recurrent via
   ModelState semantics) vs full-recompute logits must agree within a
   pre-registered tolerance on prefix probes (1/3/7/last positions)
   before any timing counts; a faster wrong decode is a failure, not
   a result. Reset test (session A → reset → session B) precedes
   timed runs so no timed decode can silently reuse another
   session's prefix.
2. **Prefill**: prompt lengths ladder (e.g. 8/32/128/512 tokens,
   bounded by the pinned config), report prefill ms and ms/token,
   cold (first call incl. load/compile, reported separately) vs warm.
3. **Decode**: fixed generated-token counts (e.g. 16/64) at each
   prompt length; report ms/token median + IQR over ≥5 warm repeats,
   tokens/s derived, peak memory, and state bytes computed as
   `layers × seq_len × kv_heads × head_dim × 2 (K+V) × dtype_bytes`
   (recurrent state analogously per recurrent layer) — computed
   sizes labelled as such, never as measured memory.
4. **States compared**: full-recompute (today) vs state-carried
   (proposed), same checkpoint/precision/policy; fallback (source)
   timings labelled alternative execution, never conversion coverage.
5. **Controls**: one serialized run at a time on the M1 Air; record
   power/thermal state, package/version digests, and per-run variance;
   discard-and-report policy for failed policies mirrors
   `BenchmarkRunner` discipline. Predictions/offline estimates stay
   in separate columns from observed numbers.

## Patch specifications (specs only — not applied; decoders/encoders/pipeline untouched)

- **P-06-A (Agent 02 graph, Hermes ratifies):** accept additive
  `state[]` kinds `kv_cache` and `recurrent_state` and emit them from
  `ModelState.to_graph_state_entries()` so capture/fingerprint code
  can name stateful components; distinct from parameter/buffer kinds.
- **P-06-B (`decoders.py`, lead-coordinated):** add an opt-in
  state-carried trace variant beside today's `use_cache=False` full
  recompute: inputs gain explicit KV/recurrent tensors owned per
  `ModelState.to_dict()`, positions become the carried length, and
  `validate_config` records SWA/GQA/RoPE capability per layer instead
  of only rejecting non-full-attention configs. Today's fixed-shape
  package remains the fallback; parity gate of the measurement plan
  must pass before any state-carried package publishes as `full`.
- **P-06-C (`whisper_bridge.py`):** decoder package accepts carried
  self-KV + per-request cross memory as separate inputs, reset per
  request; encoder output stays an activation, never session state.
- **P-06-D (`pipeline.py` publisher):** when a state-carried component
  publishes, record its state entry (owner component, shape/dtype,
  reset semantics from `ModelState.to_dict()`) in `bridge.json`
  components metadata so the Swift runner can reset between requests;
  a missing status/state record must publish `blocked`, following the
  landed X1 rule, never a runnable default.

## Bottom line

Every architecture row above is synthetic-fixture evidence at best
today; each real-checkpoint row is BLOCKED on owner-approved pinned
checkpoints (CORPUS-10: all `approval=no`, `TO_PIN_AT_APPROVAL`) and,
for Qwen3.5/Granite-Hybrid, on a loader that the installed
Transformers 4.57.3 does not contain. Fallback execution, where it
exists, is labelled alternative throughout and counts as no Core ML
conversion.
