"""Metadata-only local model ingestion producing a ModelManifest dict.

This module is the Agent 01 slice for ModelManifest v0.1 (see
docs/INTERFACES.md, Hermes-owned). It inventories a *local* model folder by
reading model configuration, shard index and optional WordPiece metadata (each
capped at 16 MiB, mirroring ``bridge.source.Source.read``) and by stating
top-level files. It never loads weights, never imports model code, never
uses ``trust_remote_code``, and performs no network access or downloads.

Content problems (unsupported format, custom code, missing tokenizer, bad
shard index, ...) are returned as structured diagnostics in a ``blocked``
manifest instead of raising, so callers can list the model with an
actionable reason. The only raising case is a caller error: the path does
not exist or is not a directory.

Deliberate semantics, proposed for Hermes ratification (INTERFACES.md is
not edited here):

- ``status`` uses the v0.1 enum. A blocked inspection is ``"blocked"``.
  An inspectable-but-not-yet-converted model has ``status=None`` and
  ``ingestionStatus="ready"``: ``"full"`` would falsely claim a validated
  Core ML conversion and ``"alternative"`` would falsely claim a runnable
  fallback. The conversion publisher remains the authority that sets the
  final ``status``/``components`` in ``bridge.json``.
- ``validated`` is always ``False`` and ``components`` always ``[]`` at
  inspection time. Inspection never counts as conversion.
- ``format`` here names the *weight* format (``"safetensors"``,
  ``"safetensors-sharded"``, ``"gguf"``, ``"mlx"``, ``"pytorch"``,
  ``"unknown"``). This differs from ``bridge.source.inspect()`` where
  ``format`` is the exporter mode; the publisher still owns that field.
- ``schema`` follows the existing publisher convention (1 = text,
  2 = media) so this dict can be enriched into a schema-1/2 record.
- ``revision`` for a plain local folder is ``"sha256-"`` over the sorted
  ``name + size`` inventory (metadata digest). Unlike
  ``bridge.pipeline.register()``, which hashes retained *contents* at
  publish time, inspection does not read weight bytes; the publisher's
  digest remains authoritative for a retained bundle. An HF cache
  snapshot (``models--org--name/snapshots/<40-hex>``) pins the 40-hex
  commit, mirroring ``bridge.source.Source``.
- ``weightBytes`` sums unique shard files only, excluding the index JSON
  (``bridge.source`` currently includes the index size; see the audit in
  docs/agents/AGENT-01.md).
"""

import hashlib
import json
import platform
import re
import importlib.metadata
from pathlib import Path
from .registry import is_qwen_embedding

_MAX_METADATA_BYTES = 16 * 1024 * 1024
_WEIGHTS = "model.safetensors"
_INDEX = "model.safetensors.index.json"
# Mirrors bridge.source._SHARD: existing top-level .safetensors names only.
_SHARD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*\.safetensors\Z")
# Mirrors bridge.decoders.SUPPORTED_MODELS without importing converter code.
_GENERATION_FAMILIES = ("gpt2", "llama", "qwen2", "qwen3", "granite", "mistral", "mamba", "jamba", "qwen2_moe", "granitemoehybrid", "falcon_h1")
_TASKS = ("embedding", "classification", "generation", "imageClassification",
          "audioClassification", "speechRecognition", "imageText")
_MEDIA_TASKS = ("imageClassification", "audioClassification", "speechRecognition", "imageText")
_TEXT_TASKS = ("embedding", "classification", "generation")
_TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "vocab.txt",
                    "merges.txt", "tokenizer.model", "special_tokens_map.json",
                    "added_tokens.json", "normalizer.json"}
_PROCESSOR_FILES = {"preprocessor_config.json", "processor_config.json"}


def _diagnostic(code, severity, message, action):
    return {"code": code, "severity": severity, "message": message, "action": action}


def _tools():
    tools = {"python": platform.python_version()}
    for name in ("torch", "coremltools", "transformers", "tokenizers"):
        try:
            tools[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return tools


def _role(name):
    low = name.lower()
    if name == "config.json":
        return "config"
    if name == _INDEX:
        return "shard_index"
    if name == "adapter_config.json":
        return "adapter"
    if low.endswith(".safetensors") or low.endswith(".gguf") or low.endswith(".bin") or low.endswith(".npz"):
        return "weights"
    if name in _PROCESSOR_FILES:
        return "processor"
    if name in _TOKENIZER_FILES:
        return "tokenizer"
    if name == "generation_config.json":
        return "generation"
    if low.endswith(".py"):
        return "code"
    return "other"


def _detect_task(raw, family, repository=None):
    """Auto task detection mirroring bridge.source.inspect(), metadata only."""
    architectures = raw.get("architectures") or []
    if not isinstance(architectures, list):
        architectures = []

    def ends(*suffixes):
        return any(str(a).endswith(suffixes) for a in architectures)

    if family == "clip" or (isinstance(raw.get("vision_config"), dict)
                             and isinstance(raw.get("text_config"), dict)):
        return "imageText"
    if ends("ForImageClassification"):
        return "imageClassification"
    if ends("ForAudioClassification") or (family in ("wav2vec2", "hubert", "wavlm", "data2vec-audio")
                                           and ends("ForSequenceClassification")):
        return "audioClassification"
    if ends("ForConditionalGeneration", "ForSpeechSeq2Seq") and family == "whisper":
        return "speechRecognition"
    if ends("ForImageTextToText", "ForVision2Seq"):
        return "imageText"
    if ends("ForSequenceClassification"):
        return "classification"
    if is_qwen_embedding(family, repository):
        return "embedding"
    if family in _GENERATION_FAMILIES or ends("ForCausalLM", "LMHeadModel"):
        return "generation"
    return "embedding"


def _read_metadata_json(directory, name, sizes, code_large, code_invalid, label, diagnostics):
    """Read a small metadata JSON file; append a diagnostic and return None on failure."""
    if sizes[name] > _MAX_METADATA_BYTES:
        diagnostics.append(_diagnostic(code_large, "error",
                                       f"{label} is unexpectedly large ({sizes[name]} bytes).",
                                       f"Replace {name} with the original metadata file."))
        return None
    try:
        data = json.loads((directory / name).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        diagnostics.append(_diagnostic(code_invalid, "error",
                                       f"Could not read {name}: {exc.__class__.__name__}.",
                                       f"Check that {name} is valid JSON from the original checkpoint."))
        return None
    if not isinstance(data, dict):
        diagnostics.append(_diagnostic(code_invalid, "error",
                                       f"Expected a JSON object in {name}.",
                                       f"Check that {name} is valid JSON from the original checkpoint."))
        return None
    return data


def inspect_local(path, *, task="auto", length=128):
    """Inspect a local model folder and return a ModelManifest dict (JSON-serializable).

    Raises ValueError only if ``path`` does not exist or is not a directory.
    All checkpoint-content problems are reported via ``diagnostics`` with
    ``ingestionStatus="blocked"`` and ``status="blocked"``.
    """
    directory = Path(path).expanduser()
    try:
        directory = directory.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("Choose a local model folder that exists.") from exc
    if not directory.is_dir():
        raise ValueError("Choose the folder containing config.json.")

    diagnostics = []
    entries = sorted((p for p in directory.iterdir() if p.is_file()), key=lambda p: p.name)
    names = [p.name for p in entries]
    sizes = {p.name: p.stat().st_size for p in entries}
    name_set = set(names)

    # --- repository / pinned revision -------------------------------------
    repository = directory.name
    revision = None
    if directory.parent.name == "snapshots" and re.fullmatch("[a-f0-9]{40}", directory.name):
        grandparent = directory.parent.parent.name
        if grandparent.startswith("models--"):
            repository = grandparent[8:].replace("--", "/")
            revision = directory.name
    if revision is None:
        digest = hashlib.sha256()
        for name in names:
            digest.update(name.encode() + b"\0" + sizes[name].to_bytes(8, "big"))
        revision = "sha256-" + digest.hexdigest()

    # --- filename format cues (recognized before any config is trusted) ---
    gguf_files = sorted(n for n in names if n.lower().endswith(".gguf"))
    pytorch_bins = sorted(n for n in names
                          if n == "pytorch_model.bin"
                          or re.fullmatch(r"pytorch_model-\d+-of-\d+\.bin", n))
    mlx_named = sorted(n for n in names
                       if "mlx" in n.lower() or n in ("weights.safetensors", "weights.npz"))
    other_safetensors = sorted(n for n in names
                                 if n.lower().endswith(".safetensors") and n not in (_WEIGHTS, _INDEX))

    if "adapter_config.json" in name_set:
        diagnostics.append(_diagnostic(
            "adapter_unsupported", "error",
            "This folder is a standalone adapter, not a complete model checkpoint.",
            "Choose a complete model with merged weights."))

    # --- config -------------------------------------------------------------
    raw = None
    if "config.json" not in name_set:
        diagnostics.append(_diagnostic(
            "missing_config", "error",
            "No config.json in the model folder.",
            "Choose the folder containing config.json from a complete checkpoint."))
    else:
        raw = _read_metadata_json(directory, "config.json", sizes,
                                  "config_too_large", "invalid_config", "config.json", diagnostics)

    family = None
    custom_code = False
    quantized = False
    mlx_config_quant = False
    if raw is not None:
        model_type = raw.get("model_type")
        if isinstance(model_type, str) and model_type:
            family = model_type
        else:
            diagnostics.append(_diagnostic(
                "missing_model_type", "error",
                "The model has no model_type in config.json.",
                "Choose a checkpoint with a standard Transformers config.json."))
        architectures = raw.get("architectures")
        if architectures is not None and not isinstance(architectures, list):
            diagnostics.append(_diagnostic(
                "invalid_architectures", "error",
                "Expected a list of architectures in config.json.",
                "Check that config.json is from the original checkpoint."))
        if raw.get("auto_map"):
            custom_code = True
            diagnostics.append(_diagnostic(
                "custom_code_unsupported", "error",
                "This model declares custom code (auto_map) in config.json.",
                "Choose a standard Transformers model. Repository code is never executed."))
        quantization = raw.get("quantization")
        if raw.get("quantization_config") is not None or quantization is not None:
            quantized = True
        # mlx-lm writes {"quantization": {"group_size": ..., "bits": ...}}.
        mlx_config_quant = (isinstance(quantization, dict)
                            and {"group_size", "bits"} <= set(quantization))

    # --- task / length --------------------------------------------------------
    detected_task = None
    if task is not None and task != "auto" and task not in _TASKS:
        diagnostics.append(_diagnostic(
            "invalid_task", "error",
            f"Unknown task {task!r}.",
            "Choose auto or one of: " + ", ".join(_TASKS) + "."))
    elif task != "auto":
        detected_task = task
    elif raw is not None:
        detected_task = _detect_task(raw, family, repository)

    if type(length) is not int or not 2 <= length <= 512:
        diagnostics.append(_diagnostic(
            "invalid_length", "error",
            "Choose a context length from 2 to 512 tokens.",
            "Pass an integer length between 2 and 512."))
        length_value = length if type(length) is int else 0
    else:
        length_value = length
        if raw is not None and detected_task in _TEXT_TASKS:
            limits = [raw[k] for k in ("max_position_embeddings", "n_positions")
                      if type(raw.get(k)) is int and raw.get(k) >= 2]
            if limits and length > min(limits):
                diagnostics.append(_diagnostic(
                    "context_exceeds_config", "error",
                    f"Requested length {length} exceeds the config limit of {min(limits)} tokens.",
                    f"Choose a length from 2 to {min(limits)} tokens."))

    # --- vocab / padding --------------------------------------------------------
    vocab_size = 0
    pad_id = 0
    if raw is not None:
        vocab_raw = raw.get("vocab_size")
        vocab_valid = type(vocab_raw) is int and 2 <= vocab_raw < 2**31
        if vocab_valid:
            vocab_size = vocab_raw
        elif detected_task in _TEXT_TASKS:
            diagnostics.append(_diagnostic(
                "invalid_vocab_size", "error",
                "Expected a positive vocab_size in config.json.",
                "Choose a text checkpoint with a valid vocab_size."))
        pad_raw = raw.get("pad_token_id", 1 if family == "roberta" else 0)
        if pad_raw is None:
            pad_raw = 0
        if type(pad_raw) is not int or pad_raw < 0 or (vocab_valid and pad_raw >= vocab_raw
                                                       and detected_task in _TEXT_TASKS):
            diagnostics.append(_diagnostic(
                "invalid_pad_id", "error",
                "Invalid padding ID in config.json.",
                "Check pad_token_id in config.json, or choose a standard checkpoint."))
        elif type(pad_raw) is int:
            pad_id = pad_raw

    # --- tokenizer / processor ---------------------------------------------------
    has_tokenizer_json = "tokenizer.json" in name_set
    has_tokenizer_any = bool(name_set & _TOKENIZER_FILES)
    has_processor = bool(name_set & _PROCESSOR_FILES)
    if detected_task in _TEXT_TASKS:
        if not has_tokenizer_json:
            from . import wordpiece
            try:
                wordpiece.required_files(sizes, family, detected_task)
                wordpiece.from_folder(directory, family, vocab_size, pad_id, validate_only=True)
            except (ValueError, OSError, TypeError) as exc:
                diagnostics.append(_diagnostic(
                    "missing_tokenizer", "error", str(exc),
                    "Add tokenizer.json or a supported standard BERT WordPiece tokenizer."))
    elif detected_task == "imageText":
        if not has_tokenizer_any:
            diagnostics.append(_diagnostic(
                "missing_tokenizer", "warning",
                "No tokenizer files in the model folder; the text tower cannot be used as-is.",
                "Add tokenizer.json (or vocab/merges files) from the checkpoint for text use."))
        if not has_processor:
            diagnostics.append(_diagnostic(
                "missing_processor", "warning",
                "No processor_config.json or preprocessor_config.json in the model folder.",
                "Add the processor files from the checkpoint before media conversion."))
    elif detected_task in _MEDIA_TASKS:
        if not has_tokenizer_json:
            diagnostics.append(_diagnostic(
                "tokenizer_not_present", "warning",
                f"No tokenizer.json in the model folder; it is not required for {detected_task} inspection.",
                "Ensure preprocessor_config.json or processor_config.json from the checkpoint is present."))
        if not has_processor:
            severity = "error" if detected_task == "imageClassification" else "warning"
            diagnostics.append(_diagnostic(
                "missing_processor", severity,
                "No preprocessor_config.json or processor_config.json in the model folder.",
                "Add the processor files from the checkpoint; media loading needs them."))

    code_files = sorted(n for n in names if n.lower().endswith(".py"))
    if code_files and not custom_code:
        diagnostics.append(_diagnostic(
            "code_files_ignored", "warning",
            "Python files are present in the folder and will never be imported or executed.",
            "No action needed; only data files (config, weights, tokenizer) are read."))

    # --- weight format --------------------------------------------------------------
    weight_files = []
    weight_bytes = None
    sharded = False
    if gguf_files:
        weight_format = "gguf"
        weight_files = gguf_files
        weight_bytes = sum(sizes[n] for n in weight_files)
        diagnostics.append(_diagnostic(
            "unsupported_format_gguf", "error",
            "GGUF weights are recognized but unsupported by ingestion.",
            "Choose an unquantized Transformers safetensors checkpoint."))
    elif mlx_named or mlx_config_quant:
        weight_format = "mlx"
        if mlx_named:
            weight_files = mlx_named
        elif _WEIGHTS in name_set:
            weight_files = [_WEIGHTS]
        if weight_files:
            weight_bytes = sum(sizes[n] for n in weight_files)
        diagnostics.append(_diagnostic(
            "unsupported_format_mlx", "error",
            "MLX weights are recognized but unsupported by ingestion.",
            "Choose an unquantized Transformers safetensors checkpoint."))
    elif _WEIGHTS in name_set:
        weight_format = "safetensors"
        weight_files = [_WEIGHTS]
        weight_bytes = sizes[_WEIGHTS]
        if _INDEX in name_set:
            diagnostics.append(_diagnostic(
                "both_single_and_sharded", "warning",
                "Both model.safetensors and a shard index are present; model.safetensors takes precedence.",
                "No action needed unless the index was intended; remove the unused file to avoid confusion."))
    elif _INDEX in name_set:
        weight_format = "safetensors-sharded"
        sharded = True
        index = _read_metadata_json(directory, _INDEX, sizes,
                                    "shard_index_too_large", "invalid_shard_index",
                                    _INDEX, diagnostics)
        if index is not None:
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                diagnostics.append(_diagnostic(
                    "invalid_shard_index", "error",
                    "Invalid safetensors shard index: missing or empty weight_map.",
                    "Choose a complete sharded checkpoint with model.safetensors.index.json."))
            else:
                values = list(weight_map.values())
                invalid = [v for v in values if not isinstance(v, str) or not _SHARD.fullmatch(v)]
                missing = sorted({v for v in values if isinstance(v, str)
                                  and _SHARD.fullmatch(v) and v not in name_set})
                if invalid:
                    diagnostics.append(_diagnostic(
                        "invalid_shard_index", "error",
                        "Shard index entries must be existing top-level .safetensors file names.",
                        "Choose a complete sharded checkpoint whose index lists top-level shard files."))
                if missing:
                    diagnostics.append(_diagnostic(
                        "shard_missing", "error",
                        f"Shard index references {len(missing)} file(s) not present in the folder.",
                        "Copy every shard listed in model.safetensors.index.json into the folder."))
                if not invalid and not missing:
                    weight_files = sorted(set(values))
                    weight_bytes = sum(sizes[n] for n in weight_files)
    elif pytorch_bins:
        weight_format = "pytorch"
        weight_files = pytorch_bins
        weight_bytes = sum(sizes[n] for n in weight_files)
        diagnostics.append(_diagnostic(
            "unsupported_format_pytorch", "error",
            "PyTorch binary weights are recognized but unsupported by ingestion.",
            "Choose an unquantized Transformers safetensors checkpoint."))
    elif other_safetensors:
        weight_format = "unknown"
        weight_files = other_safetensors
        weight_bytes = sum(sizes[n] for n in weight_files)
        diagnostics.append(_diagnostic(
            "missing_weights", "error",
            "Found .safetensors files but no model.safetensors or shard index.",
            "Choose a folder with model.safetensors or model.safetensors.index.json plus its shards."))
    else:
        weight_format = "unknown"
        diagnostics.append(_diagnostic(
            "missing_weights", "error",
            "No model.safetensors or shard index found.",
            "Choose a complete Transformers safetensors checkpoint folder."))

    if quantized and weight_format in ("safetensors", "safetensors-sharded"):
        diagnostics.append(_diagnostic(
            "quantized_unsupported", "error",
            "Quantized weights (quantization_config in config.json) are recognized but unsupported.",
            "Choose unquantized Transformers safetensors weights."))

    blocked = any(d["severity"] == "error" for d in diagnostics)
    first_error = next((d for d in diagnostics if d["severity"] == "error"), None)
    first_warning = next((d for d in diagnostics if d["severity"] == "warning"), None)
    headline = first_error or first_warning

    return {
        "schema": 2 if detected_task in _MEDIA_TASKS else 1,
        "repository": repository,
        "revision": revision,
        "family": family,
        "model_type": family,
        "task": detected_task,
        "length": length_value,
        "vocabSize": vocab_size,
        "padID": pad_id,
        "format": weight_format,
        "weightBytes": weight_bytes,
        "weightFiles": weight_files,
        "sharded": sharded,
        "quantized": quantized,
        "customCode": custom_code,
        "files": names,
        "fileDetails": [{"name": n, "bytes": sizes[n], "role": _role(n)} for n in names],
        "tools": _tools(),
        "components": [],
        "status": "blocked" if blocked else None,
        "ingestionStatus": "blocked" if blocked else "ready",
        "diagnostic": headline["message"] if headline else None,
        "diagnostics": diagnostics,
        "validated": False,
        "hasSource": bool(weight_files),
    }


# Alias: shorter name for callers that already know the path is local.
inspect_model = inspect_local
