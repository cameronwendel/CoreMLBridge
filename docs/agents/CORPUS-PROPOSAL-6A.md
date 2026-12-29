# Corpus download proposal — Wave 6A (Agent C, offline; no downloads)

Status: **PROPOSAL ONLY.** Nothing in this document approves, starts, or
performs any download. All 40 rows of `docs/agents/CORPUS-10.csv` remain
`approval=no` with `revision=TO_PIN_AT_APPROVAL` and
`license_status=verify_before_approval`; this proposal does not edit that
CSV. Owner approval (with Hermes recording it) is required per checkpoint
before any fetch, and the exact Hub SHA must be pinned at approval — no
revision is invented here.

## Ground rules (frozen semantics)

- **Denominator stays 40.** Unsupported, probe, blocked-expected, and failed
  rows remain counted. Conversion coverage counts only a `full` outcome;
  `hybrid` is partial, `alternative` is alternative execution and never
  conversion coverage, `blocked`/failed stay in the denominator.
- **Held-out rows are untouched by selection.** The 7 `held_out=yes` rows
  (GEN-06, GEN-07, EMB-08, VIS-05, AUD-05, MULTI-05, HYB-03 — all
  `expected_risk=medium`) are reserved: do not tune, select, or rank design
  choices against them while they are held out. The recommended first batch
  contains none of them.
- **Sizes are CSV estimates, labelled as estimates.** `size_estimate_gib`
  with `size_status=estimate` (39 rows) or `estimate-unknown` (HYB-01 only).
  The CSV has **no memory/RAM column** — `params_estimate` is the only scale
  column — so no RAM figure is derived here; converting params to a runtime
  footprint would invent dtype/runtime assumptions. The per-row
  `size_estimate_basis` (abbreviated below: FP16+OH =
  `params_x_fp16_plus_overhead_est`, FP32 = `params_x_fp32_est`) is the CSV's
  own basis and describes source-weight size only, excluding tokenizer /
  processor assets, download cache, and any converted package.

## Corpus shape (all values counted from the CSV)

| Axis | Distribution |
|---|---|
| Rows | 40 (GEN 10, EMB 8, VIS 6, AUD 5, MULTI 5, HYB 6) |
| `expected_risk` | low 12, medium 21, high 7 |
| `held_out=yes` | 7 (listed above; all medium risk) |
| `approval` | `no` × 40 |
| `revision` | `TO_PIN_AT_APPROVAL` × 40 |
| `license_status` | `verify_before_approval` × 40 |

## Priority tiers

- **Tier 1 — recommended first batch (5):** `expected_risk=low`,
  `held_out=no`, known route (`direct_text_family` or `media_route`, never a
  probe/blocked route), and distinct architecture/task coverage per GiB.
- **Tier 2 — remaining low-risk dev rows (7):** approve after Tier 1 behaves.
- **Tier 3 — medium-risk dev rows (14):** generalization/media probes;
  approve individually once Tier 1–2 evidence exists.
- **Tier 4 — held-out (7):** no approval until the dev set is frozen.
- **Tier 5 — high-risk / unknown-size probes (7):** approve only as explicit
  resource-risk or expected-failure probes; outcomes stay in the denominator
  either way. HYB-01 must not be approved on its size estimate (unknown).

## Recommended first batch for owner approval (≤5)

| ID | Repo | Task | Why this checkpoint | Size est. (CSV) |
|---|---|---|---|---|
| EMB-01 | `sentence-transformers/all-MiniLM-L6-v2` | embedding | Stress MiniLM from the original checkpoint; the app's default source and UI example; pinning must resolve source-parity (CSV notes the legacy local package revision is **not** an approved parity revision) | 0.1 GiB, FP32-about-91MB basis |
| VIS-02 | `google/vit-small-patch16-224` | imageClassification | Small end of the ViT size ladder (against VIS-01 later); only low-risk media checkpoint, covers the media route from day one | 0.1 GiB, FP32 |
| GEN-01 | `openai-community/gpt2` | generation | Baseline direct decoder family; canonical generation-route reference | 0.3 GiB, FP16+OH |
| EMB-04 | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | classification | Only low-risk classification row; requires label-score parity, not an argmax smoke test | 0.3 GiB, FP32 |
| GEN-03 | `Qwen/Qwen2.5-0.5B` | generation | Modern dense direct decoder, distinct family from GEN-01's GPT-2 | 1.0 GiB, FP16+OH |

**First-batch source-weight total: ≈1.8 GiB (sum of CSV estimates; estimate,
excluding tokenizer/processor/cache/converted artifacts).** Alternate if the
owner prefers pure size order over coverage: swap GEN-03 for EMB-06
(`prajjwal1/bert-tiny`, 0.02 GiB est.), accepting bert/embedding duplication
with EMB-01 and the least architecture exercised.

## Full prioritized table (40 rows)

Significance/benefit paraphrase only the CSV `notes`, `architecture_family`,
and `today_route` columns. Risk and size are the CSV values verbatim.

### Tier 2 — remaining low-risk dev rows (7)

| ID | Repo | Task | Architectural significance | Expected benefit | Risk / route | Size est. |
|---|---|---|---|---|---|---|
| EMB-06 | `prajjwal1/bert-tiny` | embedding | Tiny 2-layer BERT edge case | Shape/pooling checks at minimum size | low / direct | 0.02 GiB FP32 |
| VIS-04 | `microsoft/resnet-18` | imageClassification | CNN probe beyond the ViT trace path | Non-attention vision coverage | low / media_probe | 0.05 GiB FP32 |
| EMB-02 | `BAAI/bge-small-en-v1.5` | embedding | BERT-family retrieval encoder | Retrieval ranking eval, not cosine self-check only | low / direct | 0.1 GiB FP32 |
| EMB-03 | `intfloat/e5-small-v2` | embedding | BERT encoder needing query/passage prefixes | Preprocessing-parity evidence at source level | low / direct | 0.1 GiB FP32 |
| EMB-05 | `FacebookAI/roberta-base` | embedding | RoBERTa pad/position-offset semantics | Masked-input offset parity | low / direct | 0.5 GiB FP32 |
| GEN-04 | `Qwen/Qwen3-0.6B` | generation | Direct Qwen3 family | Second modern decoder family | low / direct | 1.2 GiB FP16+OH |
| GEN-05 | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | generation | Small Llama-architecture representative, ungated repo | Llama-family direct-route evidence | low / direct | 2.2 GiB FP16+OH |

### Tier 3 — medium-risk dev rows (14)

| ID | Repo | Task | Architectural significance | Expected benefit | Risk / route | Size est. |
|---|---|---|---|---|---|---|
| GEN-02 | `EleutherAI/gpt-neo-125m` | generation | Beyond the nine direct families | Generalization probe at tiny size | medium / unsupported_probe | 0.3 GiB FP16+OH |
| GEN-09 | `EleutherAI/pythia-1.4b` | generation | GPT-NeoX beyond direct families | Generalization probe | medium / unsupported_probe | 2.8 GiB FP16+OH |
| GEN-08 | `ibm-granite/granite-3.1-2b-instruct` | generation | Dense Granite only; verify every layer is full_attention in pinned config | Dense-only boundary evidence | medium / direct_dense_only | 4.0 GiB FP16+OH |
| EMB-07 | `microsoft/deberta-v3-small` | embedding | Disentangled attention beyond direct encoders | ML Program probe only if loaders allow | medium / unsupported_probe | 0.6 GiB FP32 |
| VIS-01 | `google/vit-base-patch16-224` | imageClassification | Stress Google ViT without a text tokenizer | Labeled images + per-policy logits | medium / media_route | 0.4 GiB FP32 |
| VIS-03 | `facebook/deit-base-patch16-224` | imageClassification | ViT-family distillation variant | Processor assets must be inventoried at pinning | medium / media_route | 0.4 GiB FP32 |
| VIS-06 | `facebook/convnext-tiny-224` | imageClassification | Modern CNN probe | Label set + processor pinned at approval | medium / media_probe | 0.1 GiB FP32 |
| AUD-01 | `openai/whisper-tiny` | speechRecognition | Stress Whisper, both stages | WER on labeled speech + silence; synthetic prefixes do not count | medium / media_route_experimental | 0.2 GiB FP32 |
| AUD-02 | `openai/whisper-base` | speechRecognition | Whisper size ladder | Real processor assets, unlike the substituted test loader | medium / media_route_experimental | 0.3 GiB FP32 |
| AUD-03 | `facebook/wav2vec2-base-960h` | audioClassification | Fixed one-second limit today | Varied clips + silence beyond the 1s comparison | medium / media_route | 0.4 GiB FP32 |
| MULTI-02 | `openai/clip-vit-base-patch32` | imageText | CLIP both-tower route | Paired image–text cosine matrix beyond 3 synthetic prompts | medium / media_route | 0.6 GiB FP32 |
| MULTI-04 | `google/gemma-3-1b-it` | imageText_generation | Gemma3 multimodal probe | Verify pinned config + processor at approval | medium / source_only_probe | 2.0 GiB FP16+OH (incl. vision) |
| HYB-05 | `bigcode/starcoder2-3b` | generation | Sliding-window layers are rejected by today's decoder validation | Hybrid-attention stress / expected window-reject evidence | medium / window_reject_probe | 6.0 GiB FP16+OH |
| HYB-06 | `tiiuae/Falcon-H1-0.5B-Base` | generation | Hybrid Transformer–Mamba probe | Verify repo existence + architecture config before any approval | medium / unsupported_probe | 1.0 GiB FP16+OH |

### Tier 4 — held-out (7; no approval while held out)

| ID | Repo | Task | Architectural significance | Expected benefit (when released) | Risk / route | Size est. |
|---|---|---|---|---|---|---|
| GEN-07 | `microsoft/phi-2` | generation | Phi beyond direct families | Unseen-architecture generation check | medium / unsupported_probe | 5.4 GiB FP16+OH |
| GEN-06 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | generation | Confirm `model_type` at pinning | Unseen-family generation check | medium / unknown | 3.4 GiB FP16+OH |
| EMB-08 | `answerdotai/ModernBERT-base` | embedding | ModernBERT not in direct families | Unseen-encoder check | medium / unsupported_probe | 0.3 GiB FP16+OH |
| VIS-05 | `microsoft/swin-tiny-patch4-window7-224` | imageClassification | Windowed attention unseen by ViT fixtures | Unseen-vision-architecture check | medium / media_probe | 0.1 GiB FP32 |
| AUD-05 | `facebook/mms-300m` | speechRecognition | MMS checkpoint unseen by Whisper fixtures | Unseen-speech check | medium / unknown | 1.2 GiB FP32 |
| MULTI-05 | `HuggingFaceTB/SmolVLM-500M-Instruct` | imageText_generation | Small VLM unseen by CLIP/Qwen paths | Unseen-VLM check | medium / source_only_probe | 1.0 GiB FP16+OH |
| HYB-03 | `state-spaces/mamba-370m` | generation | Pure state-space, no attention block to borrow | Unseen-sequence-model check | medium / unsupported_probe | 0.7 GiB FP16+OH |

### Tier 5 — high-risk / unknown-size probes (7)

| ID | Repo | Task | Architectural significance | Expected benefit | Risk / route | Size est. |
|---|---|---|---|---|---|---|
| GEN-10 | `mistralai/Mistral-7B-Instruct-v0.2` | generation | Intentional resource-risk row | Window/RAM outcome stays in denominator if attempted | high / direct | 14.4 GiB FP16+OH |
| AUD-04 | `microsoft/wavlm-base` | audioClassification | Attention-mask processor is a known blocked path | Blocked outcome kept in denominator | high / media_route_mask_blocked | 0.4 GiB FP32 |
| MULTI-01 | `Qwen/Qwen3.5-0.8B` | imageText_generation | Stress paired-image different answers; CSV notes the installed Transformers lacks Qwen3.5, so missing-dependency is an acceptable denominator outcome | Paired-image generation evidence or a recorded missing-dependency outcome | high / missing_dependency_expected | 1.6 GiB FP16+OH |
| MULTI-03 | `Qwen/Qwen2.5-VL-3B-Instruct` | imageText_generation | Generic vision–language generation remains open today | Image-dependent generation + cache-state evidence | high / source_only_probe | 7.5 GiB FP16+OH |
| HYB-01 | `ibm-granite/granite-4.0-h-tiny` | generation | Recurrent+attention state; today's tested Granite fixture is dense and must not lend it results | Blocked-expected stress evidence | high / blocked_expected | **unknown** (`estimate-unknown`; config must be read at pinning — do not approve by estimate) |
| HYB-02 | `allenai/OLMoE-1B-7B-0924` | generation | MoE routing probe (7B total / 1.3B active) | Resource outcome stays in denominator | high / unsupported_probe | 14.0 GiB FP16 (CSV basis `total_params_x_fp16_est`) |
| HYB-04 | `openai/gpt-oss-20b` | generation | Native quantized (MXFP4) checkpoint, not Transformers safetensors | Recognized-but-unsupported ingestion outcome is the expected result today | high / quantized_reject_expected | 12.0 GiB (CSV native-format estimate) |

## Owner approval checklist (per checkpoint, before any download)

1. Pin the exact Hub SHA; record it in `CORPUS-10.csv` (`revision`,
   `approval=yes`) — replacing `TO_PIN_AT_APPROVAL`, never before.
2. Verify license (`license_status` is `verify_before_approval` on all 40).
3. Confirm config/processor/tokenizer assets named in the row notes
   (e.g. GEN-08 full-attention layers, VIS-03/VIS-06/MULTI-04 processors,
   HYB-06 repo existence, EMB-01 parity revision).
4. Confirm destination + disk budget against the CSV size estimate
   (source weights only; converted packages and caches are additional).
5. Keep Tier 4 held-out rows unapproved and unused for tuning until the
   dev tiers are frozen; keep every failed/unsupported outcome in the
   40-row denominator with its `manifestStatus` distinction intact.

No network access, downloads, or installs were performed to produce this
proposal.
