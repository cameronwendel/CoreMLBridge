"""One conversion transaction, and offline tokenizer operations."""

import inspect as _inspect
import json
import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from . import architectures, bert_native, decoder_native, decoders, encoders, modalities
from .convert import (StrategyRegistry, StrategySpec, assert_publishable,
                      plan_candidates, published_status_fields, run_with_retries)
from .graph import dumps_graph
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


def _effective_auto_precision(task, family):
    """Precision the adapters resolve ``auto`` to with no explicit argument:
    encoders maps BERT/RoBERTa/Qwen3 to float32 (else float16) and decoders
    defaults to float16. Plans carry this effective precision so the
    float32 retry is never enqueued when it would repeat the auto attempt
    (D-NR1): for BERT/RoBERTa, FP32-auto followed by an FP32 retry are the
    same effective plan (identical cps1 identity once resolved)."""
    if task == "generation":
        return "float32" if family in ("granitemoehybrid", "qwen2_moe", "falcon_h1") else "float16"
    from .quantization import encoder_precision_profile
    return encoder_precision_profile(model_type=family).activations_precision


def _accepts_precision(fn):
    # Unwrap unittest.mock side_effect callables: a MagicMock's own
    # signature is (*args, **kwargs) and would misleadingly accept
    # precision= even when the underlying fake does not.
    target = getattr(fn, "side_effect", None)
    if not callable(target):
        target = fn
    try:
        params = _inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return "precision" in params or any(
        param.kind == _inspect.Parameter.VAR_KEYWORD for param in params.values())


def _adapter(family, task):
    if task != "generation":
        return encoders
    return architectures if family in architectures.SUPPORTED_MODELS else decoders


def _bound_text_registry(*, snapshot, output, task, length, progress, family, state):
    """Bind StrategyRegistry callables to the existing live adapters.

    ``mlprogram-auto`` calls the adapter with no precision argument (its
    legacy default, resolved by _effective_auto_precision for plan
    identity); ``mlprogram-float32`` passes precision="float32" when the
    adapter accepts it; the direct strategies wrap bert_native /
    decoder_native unchanged. MLProgram adapters can return a graph
    normalized from the actual TorchScript module passed to Core ML.
    """
    registry = StrategyRegistry()
    mlprogram = _adapter(family, task)
    native = decoder_native if task == "generation" else bert_native
    native_id = "decoder-direct" if task == "generation" else "bert-direct"
    effective = _effective_auto_precision(task, family)

    def make(module, strategy_id, precision_kwarg):
        def run(ctx):
            state["last_info"] = None
            state["graph"] = None
            state["missing_package"] = False
            shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
            try:
                if precision_kwarg is not None and _accepts_precision(module.convert):
                    info = module.convert(snapshot, output, task, length, progress,
                                          precision=precision_kwarg)
                else:
                    info = module.convert(snapshot, output, task, length, progress)
            except Exception as exc:
                state["errors"].setdefault(strategy_id, exc)
                if state["first_error"] is None:
                    state["first_error"] = exc
                raise
            state["last_info"] = info or {}
            state["infos"][strategy_id] = state["last_info"]
            if isinstance(state["last_info"].get("graph"), dict):
                state["graph"] = state["last_info"]["graph"]
            refs = ["Model.mlpackage"] if (output / "Model.mlpackage" / "Manifest.json").is_file() else []
            if not refs:
                state["missing_package"] = True
            return {"mlpackageRefs": refs, "diagnostic": None}
        return run

    def source_check(ctx):
        from . import text_source
        model = text_source.load(snapshot, task)
        text_source.infer(snapshot, task, "test", 1, length, model)
        return {"ref": "source", "diagnostic": "source ok"}

    registry.register(StrategySpec("mlprogram-auto", "mlprogram", precision=effective),
                      make(mlprogram, "mlprogram-auto", None))
    registry.register(StrategySpec("mlprogram-float32", "mlprogram", precision="float32"),
                      make(mlprogram, "mlprogram-float32", "float32"))
    registry.register(StrategySpec(native_id, "{family}-direct", precision="float32"),
                      make(native, native_id, None))
    registry.register(StrategySpec("source-fallback", "source-only", precision=None,
                                   kind="fallback"), source_check)
    return registry


def _persist_graph(output, state):
    """Write graph.json via dumps_graph only for a graph an adapter
    actually captured/returned on this path; returns its cgf1 fingerprint."""
    graph = state.get("graph")
    if not isinstance(graph, dict):
        return None
    try:
        text = dumps_graph(graph)
    except Exception:
        return None
    (output / "graph.json").write_text(text, encoding="utf-8")
    return graph.get("fingerprint")


def _write_conversion_record(output, *, plan, result, attempts, failures, fallback,
                             manifest_status, graph_fingerprint):
    """Additive sidecar; bridge.json schema 1/2 shape is unchanged."""
    record = {
        "planSignature": plan.signature() if plan is not None else None,
        "strategyId": result.strategy_id if result else "source-fallback",
        "precision": plan.precision if plan is not None else None,
        "attempts": attempts,
        "outcome": result.outcome if result else "source-only",
        "validationStatus": result.validation_status if result else "not-validated",
        "failures": [failure.to_dict() for failure in failures],
        "fallback": fallback,
        "manifestStatus": manifest_status,
        "graphFingerprint": graph_fingerprint,
    }
    (output / "conversion-record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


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
    native = decoder_native if task == "generation" else bert_native
    native_id = "decoder-direct" if task == "generation" else "bert-direct"
    primary_direct = metadata["format"].endswith("-direct")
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
        if not (snapshot / "tokenizer.json").exists():
            from . import wordpiece
            built = wordpiece.from_folder(snapshot, metadata["family"], metadata["vocabSize"], metadata["padID"])
            built.save(str(snapshot / "tokenizer.json"))
        tok = tokenizer(snapshot / "tokenizer.json")
        if any(not 0 <= tid < metadata["vocabSize"] for tid in tok.get_vocab().values()):
            raise ValueError("This tokenizer contains IDs outside the model vocabulary.")
        shutil.copyfile(snapshot / "tokenizer.json", output / "tokenizer.json")
        # Registry-bound conversion (P-03b): plans come from
        # plan_candidates and execute via run_with_retries over bound
        # adapter callables. Phase order mirrors the legacy branches:
        # convert failure -> direct native (auto only); validation
        # failure -> a *different* float32 plan when viable; a phase
        # ending non-validated -> direct native (R-A1, auto only);
        # exhausted strategies -> validated source fallback as
        # alternative. Failures accumulate across attempts/phases (R-A2).
        effective_auto = _effective_auto_precision(task, metadata["family"])
        state = {"infos": {}, "errors": {}, "first_error": None,
                 "first_validation_error": None, "last_info": None,
                 "missing_package": False, "graph": None}
        registry = _bound_text_registry(
            snapshot=snapshot, output=output, task=task,
            length=metadata["length"], progress=progress,
            family=metadata["family"], state=state)
        attempts, failures, plans_seen = [], [], {}

        def validate(req):
            try:
                validation_error = (state["last_info"] or {}).get("validation_error")
                if validation_error is not None:
                    raise ValueError(validation_error)
                if (metadata["family"] in architectures.SUPPORTED_MODELS
                        and "validation_error" in (state["last_info"] or {})):
                    # This adapter already compared the saved package to the unmodified
                    # checkpoint, including the masked probe. Avoid reloading and tracing it.
                    return True, "Saved package scores and greedy tokens matched source at multiple prefix lengths on CPU."
                return validate_text(snapshot, output, metadata, progress)
            except ValueError as exc:
                if state["first_validation_error"] is None:
                    state["first_validation_error"] = exc
                raise

        def run_phase(strategy_ids):
            plans = plan_candidates(
                registry, dict(metadata), strategy_ids=strategy_ids,
                retry_budget=max(0, len(strategy_ids) - 1))
            for planned in plans:
                plans_seen[planned.strategy_id] = planned
            phased = run_with_retries(plans, registry=registry, validate=validate)
            attempts.extend(phased.attempts)
            failures.extend(phased.failures)
            return phased, plans_seen[phased.strategy_id]

        if metadata["format"] == "source-only":
            reason = ValueError("This checkpoint exceeds the supported Core ML export limits.")
            _write_conversion_record(output, plan=None, result=None, attempts=[], failures=[],
                                     fallback={"kind": "source", "status": "alternative", "ref": "source",
                                               "diagnostic": str(reason)},
                                     manifest_status="alternative", graph_fingerprint=None)
            return text_fallback(snapshot, output, dest, metadata, files, reason, progress)
        if primary_direct:
            result, plan = run_phase([native_id])
        else:
            first_ids = ["mlprogram-auto"]
            if (effective_auto != "float32"
                    and request.get("exporter", "auto") == "auto"):
                # A different viable strategy (D-NR1 guard): for
                # BERT/RoBERTa the auto attempt already ran at float32,
                # so an FP32 retry would be identical and is not enqueued.
                # R-A3 zero-drift: the legacy FP32 retry was also gated on
                # exporter=="auto"; a pinned-mlprogram request falls back
                # on validation failure instead of enqueueing FP32. (The
                # cps1 signature, which includes strategyId, remains the
                # identical-plan backstop in run_with_retries.)
                first_ids.append("mlprogram-float32")
            result, plan = run_phase(first_ids)
        # R-A4: a missing package must not short-circuit here. Such an
        # attempt reports outcome="failed" (no refs), so it flows to the
        # native phase below and then to the source fallback.
        if ((result.outcome == "failed" or result.validation_status != "validated")
                and not primary_direct
                and request.get("exporter", "auto") == "auto"):
            raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
            if native.supports_config(raw, task):
                progress("Trying the direct exporter after the first conversion did not validate")
                result, plan = run_phase([native_id])
                # R-A4: claim the direct format only when the native
                # strategy actually produced a validated package.
                if result.validated:
                    metadata["format"] = f"{metadata['family']}-direct"
        if result.outcome == "failed" or result.validation_status == "validation-failed":
            if result.validation_status == "validation-failed" and state["first_validation_error"] is not None:
                primary_error = state["first_validation_error"]
            elif state["first_error"] is not None:
                primary_error = state["first_error"]
            else:
                primary_error = ValueError(result.failure.reason if result.failure else "conversion failed")
            _write_conversion_record(
                output, plan=plan, result=result, attempts=attempts, failures=failures,
                fallback={"kind": "source", "status": "alternative", "ref": "source",
                          "diagnostic": str(primary_error)},
                manifest_status="alternative",
                graph_fingerprint=_persist_graph(output, state))
            try:
                return text_fallback(snapshot, output, dest, metadata, files, primary_error, progress)
            except Exception:
                raise primary_error
        info = state["infos"].get(result.strategy_id) or {}
        if info.get("precision"):
            metadata["precision"] = info["precision"]
        elif result.strategy_id == "mlprogram-float32" and result.validated:
            metadata["precision"] = "float32"
        fields = published_status_fields(result)
        manifest = dict(metadata, schema=1, labels=info["labels"],
                        eosIDs=info.get("eos_token_ids", []),
                        validated=fields["validated"], diagnostic=fields["diagnostic"],
                        hasSource=True, components=fields["components"])
        # X1: always publish an explicit status. Swift LocalModel defaults a
        # missing schema-1 status to "legacy" (runnable) — an unvalidated
        # package must be explicit "blocked" (visible, non-runnable) instead.
        manifest["status"] = fields["status"]
        assert_publishable(manifest)
        if fields["validated"] and request.get("buildVariants") is True:
            _build_variants(snapshot, output, manifest, progress)
        _write_conversion_record(
            output, plan=plan, result=result, attempts=attempts, failures=failures,
            fallback=None, manifest_status=result.manifest_status,
            graph_fingerprint=_persist_graph(output, state))
        (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Rename the complete trio together. Existing models are never overwritten.
        progress("Saving the package, tokenizer and model details")
        output.rename(dest)
    return {"path": str(dest)}


def _build_variants(snapshot, output, manifest, progress):
    """Publish only separately saved and source-checked alternatives."""
    task = manifest["task"]
    family = manifest["family"]
    length = manifest["length"]
    variants = {}
    if task == "generation" and family in ("gpt2", "llama", "mistral", "qwen2"):
        target = output / "StatefulDecoder.mlpackage"
        try:
            from .stateful_decoder import convert as export_cache, ParityError
            details = None
            try:
                details = export_cache(snapshot, target, length, progress)
            except ParityError:
                progress("FP16 cache failed validation. Checking FP32 with the same reference.")
            if details is None:
                details = export_cache(snapshot, target, length, progress, precision="float32")
            if (target / "Manifest.json").is_file():
                manifest["stateful_decoder"] = details["stateful_decoder"]
                variants["coreml-kv"] = target.name
        except Exception as exc:
            shutil.rmtree(target, ignore_errors=True)
            progress(f"KV cache unavailable ({type(exc).__name__}). Keeping full-context decoding.")
    if (manifest["format"] == "mlprogram" and family == "qwen2_moe"
            and (manifest.get("weightBytes") or 0) > 1_000_000_000):
        progress("Keeping the validated sparse decoder. A second layout would duplicate over 1 GB of weights.")
        return
    if manifest["format"] == "mlprogram":
        target = output / "Layout.mlpackage"
        try:
            from .ane_lowering import export_text_candidate
            traced, _ = _adapter(family, task)._trace(snapshot, task, length, progress)
            info = export_text_candidate(traced, snapshot, target, manifest, progress)
            if info and (target / "Manifest.json").is_file():
                manifest["layout"] = info
                variants["coreml-layout"] = target.name
            else:
                shutil.rmtree(target, ignore_errors=True)
                progress("No layout rewrite passed validation. Keeping the original package.")
        except Exception as exc:
            shutil.rmtree(target, ignore_errors=True)
            progress(f"Layout optimization unavailable ({type(exc).__name__}). Keeping the original package.")
    if variants:
        manifest["validatedVariants"] = variants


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
                options = {"ane_candidate": True} if request.get("buildVariants") is True else {}
                if metadata["task"] == "imageClassification":
                    labels = modalities.convert_image(source_dir, output, progress, **options)
                else:
                    labels, audio_spec = modalities.convert_audio(source_dir, output, progress, **options)
                status, diagnostic, components, validated = "full", "Validated against source on a synthetic input using CPU.", ["Model.mlpackage"], True
            except Exception as exc:
                shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
                diagnostic = f"Core ML conversion failed: {type(exc).__name__}: {exc}"
        elif has_source and metadata["task"] == "speechRecognition" and metadata["family"] == "whisper":
            from .whisper_bridge import prepare
            try:
                options = {"enable_cache": True} if request.get("buildVariants") is True else {}
                metadata["whisper"] = prepare(source_dir, output, metadata["length"], progress, **options)
                status, components, validated = "full", ["Model.mlpackage", "Decoder.mlpackage"], True
                diagnostic = "Greedy English only. Six decoder prefixes checked on synthetic audio. Transcript accuracy unverified."
            except Exception as exc:
                diagnostic = f"Whisper conversion failed: {exc}"
        elif not clip and has_source:
            diagnostic = "Core ML conversion for this task is not implemented; the local source model loaded."
        # Component-level captures survive only while their corresponding
        # package survives the enclosing multimodal validation.
        for graph_path in output.glob("*.graph.json"):
            package_name = graph_path.name[:-len(".graph.json")] + ".mlpackage"
            if package_name not in components:
                graph_path.unlink()
        manifest = dict(metadata, schema=2, labels=labels, eosIDs=[], status=status,
                        diagnostic=diagnostic[:1000], components=components,
                        validated=validated, hasSource=has_source)
        cache = output / "DecoderCache.mlpackage"
        if (validated and metadata["task"] == "speechRecognition"
                and metadata.get("whisper", {}).get("cache", {}).get("package") == cache.name
                and (cache / "Manifest.json").is_file()):
            manifest["validatedVariants"] = {"coreml-kv": cache.name}
        else:
            shutil.rmtree(cache, ignore_errors=True)
        layout = output / "Model.ane.mlpackage"
        if (validated and metadata["task"] in ("imageClassification", "audioClassification")
                and (layout / "Manifest.json").is_file()):
            layout.rename(output / "Layout.mlpackage")
            manifest["validatedVariants"] = {"coreml-layout": "Layout.mlpackage"}
        else:
            shutil.rmtree(layout, ignore_errors=True)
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
        adapter = _adapter(metadata["family"], metadata["task"])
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
    # allclose broadcasts. A scalar or a missing batch axis is never the
    # promised output, even if all values happen to be within tolerance.
    if expected.shape != actual.shape or not expected.size:
        raise ValueError("Saved Core ML text output shape differs from the source.")
    if (not np.isfinite(expected).all() or not np.isfinite(actual).all()
            or not np.allclose(expected, actual, atol=0.05, rtol=0.05)):
        raise ValueError("Saved Core ML text output differs from the source beyond tolerance.")
    return True, "Saved package compared with source on a masked synthetic input using CPU."


def _fallback_prompt(tok, task, length):
    """Choose a round-trippable token even for closed vocabularies without UNK."""
    limit = length - int(task == "generation")

    def usable(text):
        try:
            return bool(text.strip()) and 0 < len(tok.encode(text, add_special_tokens=True).ids) <= limit
        except Exception:
            # Some tokenizers reject any out-of-vocabulary input outright.
            return False

    if usable("test"):
        return "test"
    for index in range(min(tok.get_vocab_size(), 256)):
        text = tok.decode([index], skip_special_tokens=True)
        if usable(text):
            return text
    raise ValueError("No usable source validation prompt within the selected context.")


def text_fallback(snapshot, output, dest, metadata, files, conversion_error, progress):
    from . import text_source
    progress("Checking the local text source as a fallback")
    model = text_source.load(snapshot, metadata["task"])
    # Check an actual local prediction before advertising the source engine.
    prompt = _fallback_prompt(tokenizer(snapshot / "tokenizer.json"), metadata["task"], metadata["length"])
    text_source.infer(snapshot, metadata["task"], prompt, 1, metadata["length"], model)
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
