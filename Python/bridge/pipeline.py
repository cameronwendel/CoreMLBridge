"""One conversion transaction, and offline tokenizer operations."""

import json
import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from . import bert_native, decoder_native, decoders, encoders, modalities
from .source import inspect


def tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(folder, text):
    ids = tokenizer(folder / "tokenizer.json").encode(text, add_special_tokens=True).ids
    if not ids:
        raise ValueError("Enter a prompt with at least one token.")
    return {"ids": ids}


def decode(folder, ids):
    return {"text": tokenizer(folder / "tokenizer.json").decode(ids, skip_special_tokens=True)}


def register(metadata, folder, files):
    """Hash the app's private copy, not a mutable local path or Hub cache link."""
    if metadata["revision"] == "local":
        digest = hashlib.sha256()
        for name in sorted(files):
            file = folder / name
            digest.update(name.encode() + b"\0" + file.stat().st_size.to_bytes(8, "big"))
            with file.open("rb") as stream:
                while block := stream.read(2**20):
                    digest.update(block)
        metadata["revision"] = "sha256-" + digest.hexdigest()
    tools = {"python": platform.python_version()}
    for name in ["torch", "coremltools", "transformers", "tokenizers"]:
        try:
            tools[name] = version(name)
        except PackageNotFoundError:
            pass
    metadata["tools"] = tools


def convert(request, progress):
    progress("Checking model configuration")
    metadata, source, files = inspect(request)
    approved = request.get("approvedFiles")
    if not source.local and (approved is None or request.get("revision") != metadata["revision"]):
        raise ValueError("Approve the resolved revision and file list before downloading weights.")
    if approved is not None and (not isinstance(approved, list) or sorted(approved) != sorted(files)):
        raise ValueError("The conversion requires files not included in the approved file list.")
    if metadata["task"] in modalities.TASKS:
        return convert_modality(request, metadata, source, files, progress)
    task = metadata["task"]
    adapter = decoders if task == "generation" else encoders
    if metadata["format"].endswith("-direct"):
        adapter = decoder_native if task == "generation" else bert_native
    library = Path(request["library"]).expanduser().resolve()
    library.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "-", metadata["repository"].split("/")[-1])[:80].strip(".-") or "model"
    dest = library / f"{name}-{task}-{metadata['length']}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=library) as tmp:
        snapshot, output = Path(tmp) / "input", Path(tmp) / "result"
        output.mkdir()
        source.stage(snapshot, files, progress)
        retained = output / "source"
        retained.mkdir()
        for name in files:
            shutil.copyfile(snapshot / name, retained / name)
        snapshot = retained
        register(metadata, snapshot, files)
        tok = tokenizer(snapshot / "tokenizer.json")
        if any(not 0 <= tid < metadata["vocabSize"] for tid in tok.get_vocab().values()):
            raise ValueError("This tokenizer contains IDs outside the model vocabulary.")
        shutil.copyfile(snapshot / "tokenizer.json", output / "tokenizer.json")
        try:
            info = adapter.convert(snapshot, output, task, metadata["length"], progress)
        except Exception as first_error:
            native = decoder_native if task == "generation" else bert_native
            raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
            recovered = False
            if request.get("exporter", "auto") == "auto" and adapter != native and native.supports_config(raw, task):
                progress("Trying the direct exporter after the first conversion failed")
                shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
                try:
                    info = native.convert(snapshot, output, task, metadata["length"], progress)
                    metadata["format"] = f"{metadata['family']}-direct"
                    recovered = True
                except Exception:
                    pass
            if not recovered:
                try:
                    return text_fallback(snapshot, output, dest, metadata, files, first_error, progress)
                except Exception:
                    raise first_error
        if not (output / "Model.mlpackage" / "Manifest.json").is_file():
            raise ValueError("The exporter did not create a Core ML package.")
        try:
            validated, diagnostic = validate_text(snapshot, output, metadata, progress)
        except ValueError as validation_error:
            recovered = False
            if adapter in (encoders, decoders) and request.get("exporter", "auto") == "auto":
                try:
                    progress("Retrying text conversion at full precision")
                    shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
                    info = adapter.convert(snapshot, output, task, metadata["length"], progress, precision="float32")
                    validated, diagnostic = validate_text(snapshot, output, metadata, progress)
                    if validated:
                        metadata["precision"] = "float32"
                        recovered = True
                except Exception:
                    pass
            if not recovered:
                try:
                    return text_fallback(snapshot, output, dest, metadata, files, validation_error, progress)
                except Exception:
                    raise validation_error
        if info.get("precision"):
            metadata["precision"] = info["precision"]
        manifest = dict(metadata, schema=1, labels=info["labels"], eosIDs=info.get("eos_token_ids", []),
                        validated=validated, diagnostic=diagnostic, hasSource=True)
        if validated:
            manifest["status"] = "full"
        (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Rename the complete trio together. Existing models are never overwritten.
        progress("Saving the package, tokenizer and model details")
        output.rename(dest)
    return {"path": str(dest)}


def convert_modality(request, metadata, source, files, progress):
    library = Path(request["library"]).expanduser().resolve()
    library.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "-", metadata["repository"].split("/")[-1])[:80].strip(".-") or "model"
    dest = library / f"{name}-{metadata['task']}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=library) as tmp:
        output = Path(tmp) / "result"
        output.mkdir()
        source_dir = output / "source"
        source_dir.mkdir()
        for name in files:
            shutil.copyfile(source.get(name), source_dir / name)
        register(metadata, source_dir, files)
        status, diagnostic, labels, components, validated, has_source = "blocked", "", [], [], False, False
        clip = metadata["family"] == "clip" and metadata["task"] == "imageText"
        if clip:
            from .clip_bridge import prepare
            status, diagnostic, labels, components, validated, has_source = prepare(source_dir, output, progress)
        else:
            try:
                progress("Checking the local source model and processor")
                modalities.load(source_dir, metadata["task"])
                has_source = True
                status = "alternative"
                diagnostic = "Source model loaded. An inference result has not yet been validated."
            except Exception as exc:
                diagnostic = f"Source model could not load: {type(exc).__name__}: {exc}"
        audio_spec = None
        if not clip and has_source and metadata["task"] in ("imageClassification", "audioClassification"):
            try:
                if metadata["task"] == "imageClassification":
                    labels = modalities.convert_image(source_dir, output, progress)
                else:
                    labels, audio_spec = modalities.convert_audio(source_dir, output, progress)
                status, diagnostic, components, validated = "full", "Validated against source on a synthetic input using CPU.", ["Model.mlpackage"], True
            except Exception as exc:
                shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
                diagnostic = f"Core ML conversion failed: {type(exc).__name__}: {exc}"
        elif has_source and metadata["task"] == "speechRecognition" and metadata["family"] == "whisper":
            from .whisper_bridge import prepare
            try:
                metadata["whisper"] = prepare(source_dir, output, metadata["length"], progress)
                status, components, validated = "full", ["Model.mlpackage", "Decoder.mlpackage"], True
                diagnostic = "Greedy English only. Six decoder prefixes checked on synthetic audio. Transcript accuracy unverified."
            except Exception as exc:
                diagnostic = f"Whisper conversion failed: {exc}"
        elif not clip and has_source:
            diagnostic = "Core ML conversion for this task is not implemented; the local source model loaded."
        manifest = dict(metadata, schema=2, labels=labels, eosIDs=[], status=status,
                        diagnostic=diagnostic[:1000], components=components,
                        validated=validated, hasSource=has_source)
        if audio_spec is not None:
            manifest["audioInput"] = audio_spec
        (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(dest)
    return {"path": str(dest)}


def validate_text(snapshot, output, metadata, progress):
    """Compare the saved package to the independently checked source trace when available."""
    try:
        import torch
        import numpy as np
        import coremltools as ct
        adapter = decoders if metadata["task"] == "generation" else encoders
        progress("Checking the saved text package against source")
        traced, _ = adapter._trace(snapshot, metadata["task"], metadata["length"], progress)
        model = ct.models.MLModel(str(output / "Model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        length, vocab = metadata["length"], metadata["vocabSize"]
        ids = np.arange(length, dtype=np.int32).reshape(1, length) % vocab
        mask = np.ones((1, length), dtype=np.int32)
        mask[0, -1] = 0
        ids[0, -1] = metadata["padID"]
        with torch.no_grad():
            expected = traced(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
        key = "embedding" if metadata["task"] == "embedding" else "logits"
        actual = model.predict({"input_ids": ids, "attention_mask": mask})[key]
    except Exception as exc:
        return False, f"Saved package comparison unavailable: {type(exc).__name__}: {exc}"[:1000]
    if not np.isfinite(actual).all() or not np.allclose(expected, actual, atol=0.05, rtol=0.05):
        raise ValueError("Saved Core ML text output differs from the source beyond tolerance.")
    return True, "Saved package compared with source on a masked synthetic input using CPU."


def text_fallback(snapshot, output, dest, metadata, files, conversion_error, progress):
    from . import text_source
    progress("Checking the local text source as a fallback")
    model = text_source.load(snapshot, metadata["task"])
    # Check an actual local prediction before advertising the source engine.
    text_source.infer(snapshot, metadata["task"], "test", 1, metadata["length"], model)
    shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
    labels = []
    if metadata["task"] == "classification":
        labels = [str(model.config.id2label.get(i, i)) for i in range(model.config.num_labels)]
        if len(labels) < 2:
            raise ValueError("Classification requires at least two labels.")
    manifest = dict(metadata, schema=2, labels=labels, eosIDs=[], status="alternative",
                    diagnostic=f"Core ML conversion failed: {type(conversion_error).__name__}: {conversion_error}"[:1000],
                    components=[], validated=False, hasSource=True)
    (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output.rename(dest)
    return {"path": str(dest)}
