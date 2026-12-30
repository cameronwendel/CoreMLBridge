"""Create local experimental text encoder weight-compressed copies.

Validation includes synthetic and held-out checks against the source.
Passing these checks does not establish quality on other workloads.
"""
import json
import shutil
import tempfile
import uuid
from pathlib import Path

from .quantization import QualityThresholds, evaluate_quality_gate, legacy_optimization_profile


def _text_task_check(task, expected_rows, actual_rows):
    """Compare task behavior on a small fixed text set, not ground truth."""
    import numpy as np

    expected = np.asarray(expected_rows)
    actual = np.asarray(actual_rows)
    if (expected.ndim != 2 or expected.shape != actual.shape or len(expected) != 8
            or expected.shape[1] < (2 if task == "classification" else 1)
            or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
        raise ValueError("Invalid held-out task output shape or values.")
    thresholds = (QualityThresholds(min_label_agreement=1.0) if task == "classification"
                  else QualityThresholds(min_embedding_cosine_similarity=0.99))
    baseline = ([{"logits": row.tolist()} for row in expected] if task == "classification"
                else expected.tolist())
    candidate = ([{"logits": row.tolist()} for row in actual] if task == "classification"
                 else actual.tolist())
    # Weight-only quantization has no data calibration here. The required
    # calibration split slot represents the separate synthetic numerical
    # probe; it is not a claim that calibration data was used.
    gate = evaluate_quality_gate(task, baseline, candidate, calibration_ids=["synthetic"],
                                 eval_ids=[f"text-{i}" for i in range(8)], thresholds=thresholds)
    if not gate.passed:
        raise ValueError("Candidate failed the held-out task check: " + "; ".join(gate.failures))
    if task == "classification":
        return "8 distinct text cases: all labels matched source"

    def top_neighbors(rows):
        norms = np.linalg.norm(rows.astype(np.float64), axis=1)
        if np.any(norms <= 0) or not np.isfinite(norms).all():
            raise ValueError("Held-out retrieval contains an invalid embedding norm.")
        normalized = rows / norms[:, None]
        similarities = normalized @ normalized.T
        np.fill_diagonal(similarities, -np.inf)
        ordered = np.sort(similarities, axis=1)
        if np.any(np.isclose(ordered[:, -1], ordered[:, -2], rtol=1e-7, atol=1e-8)):
            raise ValueError("Held-out retrieval has an ambiguous top result.")
        return np.argmax(similarities, axis=1)

    if not np.array_equal(top_neighbors(expected), top_neighbors(actual)):
        raise ValueError("Candidate changed a top retrieval result on the held-out text checks.")
    return "8 distinct text cases: all top retrieval results matched source"


def precision_profile_for(precision, base_compute_precision="float16"):
    """Canonical ``PrecisionProfile`` for a legacy precision label.

    Additive Agent 07 bridge (see ``bridge.quantization``): this maps the
    ``int8``/``int4``/``mixed`` labels ``optimize`` accepts onto the
    canonical schema so candidate records can reference it.  It does not
    change ``optimize`` execution below; in particular the legacy
    ``mixed`` path's positional first/last-constant exclusions are not
    named sensitive-layer overrides and are not claimed as such here.
    """
    return legacy_optimization_profile(precision, base_compute_precision=base_compute_precision)


def optimize(request, progress):
    precision = request.get("precision")
    if precision not in ("int8", "int4", "mixed"):
        raise ValueError("Choose int8, int4 or mixed precision.")
    folder = Path(request["folder"]).expanduser().resolve()
    library = Path(request["library"]).expanduser().resolve()
    manifest = json.loads((folder / "bridge.json").read_text(encoding="utf-8"))
    task = manifest.get("task")
    if task not in ("classification", "embedding"):
        raise ValueError("Weight compression currently supports text encoders only.")
    source = folder / "source"
    if not (source / "config.json").is_file() or not any(source.glob("*.safetensors")):
        raise ValueError("Original local safetensors and configuration are required for quality checks; no download was attempted.")
    package = folder / "Model.mlpackage"
    if not (package / "Manifest.json").is_file():
        raise ValueError("The original Core ML package is missing.")
    if not (folder / "tokenizer.json").is_file():
        raise ValueError("The original tokenizer is missing.")

    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import numpy as np
    import torch
    from .encoders import _trace

    progress("Loading the original local encoder and Core ML package")
    traced, _ = _trace(source, task, int(manifest["length"]), progress)
    if precision == "int4":
        import platform
        if int(platform.mac_ver()[0].split(".")[0] or 0) < 15:
            raise ValueError("4-bit weight compression requires macOS 15 or newer.")
        # Build a separate higher-target candidate. Never raise the minimum
        # deployment target of the original package or its other variants.
        size = int(manifest["length"])
        key = "logits" if task == "classification" else "embedding"
        original = ct.convert(traced, source="pytorch", convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15, skip_model_load=True,
            compute_precision=(ct.precision.FLOAT32 if manifest.get("precision") == "float32" else ct.precision.FLOAT16),
            inputs=[ct.TensorType(name=n, shape=(1, size), dtype=np.int32)
                    for n in ("input_ids", "attention_mask")],
            outputs=[ct.TensorType(name=key, dtype=np.float32)])
    else:
        original = ct.models.MLModel(str(package), skip_model_load=True)
    dtype = "int4" if precision == "int4" else "int8"
    config = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype=dtype, granularity="per_channel"))
    excluded = []
    if precision == "mixed":
        original_ops = [op for function in original.get_spec().mlProgram.functions.values()
                        for block in function.block_specializations.values() for op in block.operations]
        def eligible(op):
            if op.type != "const" or not op.outputs:
                return False
            shape = op.outputs[0].type.tensorType.dimensions
            sizes = [dim.constant.size for dim in shape if dim.HasField("constant")]
            return len(sizes) >= 2 and np.prod(sizes) >= 2048
        constants = [op.outputs[0].name for op in original_ops if eligible(op)]
        if len(constants) < 2:
            raise ValueError("Cannot select distinct layers for mixed precision in this model.")
        excluded = [constants[0], constants[-1]]
        for name in excluded:
            config.set_op_name(name, None)
    progress(f"Compressing eligible weights to {precision}")
    compressed = cto.linear_quantize_weights(original, config=config)
    # Avoid presenting an unchanged graph as a compressed variant.
    spec = compressed.get_spec()
    ops = [op.type for function in spec.mlProgram.functions.values()
           for block in function.block_specializations.values() for op in block.operations]
    if not any(name.startswith("constexpr_") and ("dequantize" in name or "shift_scale" in name) for name in ops):
        raise ValueError("No eligible weights were compressed for this package.")

    library.mkdir(parents=True, exist_ok=True)
    destination = library / f"experiment-{precision}-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix=".optimization-", dir=library) as temporary:
        output = Path(temporary) / "result"
        output.mkdir()
        compressed.save(str(output / "Model.mlpackage"))
        # Reload and execute the saved artifact; verify against the original source.
        progress("Checking the saved candidate against the local source on synthetic inputs")
        saved = ct.models.MLModel(str(output / "Model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        length, vocab = int(manifest["length"]), int(manifest["vocabSize"])
        output_name = "logits" if task == "classification" else "embedding"
        max_error = 0.0
        synthetic_sequences = set()
        for seed in range(8):
            ids = (np.arange(length, dtype=np.int32) * (seed + 2) + seed + 3) % vocab
            ids = ids.reshape(1, length)
            synthetic_sequences.add(tuple(ids[0].tolist()))
            mask = np.ones_like(ids)
            with torch.no_grad():
                expected = traced(torch.from_numpy(ids), torch.from_numpy(mask)).detach().cpu().numpy()
            actual = np.asarray(saved.predict({"input_ids": ids, "attention_mask": mask})[output_name])
            if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError("Compressed candidate failed its source output shape or finite-value check.")
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            if not np.allclose(actual, expected, atol=0.05, rtol=0.05):
                raise ValueError("Compressed candidate exceeded the synthetic numerical tolerance against the source.")
        from .pipeline import tokenizer
        tok = tokenizer(folder / "tokenizer.json")
        examples = ["A child reads a book.", "A person is reading indoors.",
                    "The dog runs through a park.", "An animal plays outside.",
                    "A cook prepares a meal.", "Food is being made in a kitchen.",
                    "The service was excellent and fast.", "The service was slow and disappointing."]
        expected_rows, actual_rows, token_sequences = [], [], set()
        for text in examples:
            encoded = tok.encode(text, add_special_tokens=True).ids[:length]
            if not encoded:
                raise ValueError("Tokenizer returned an empty quality-test input.")
            token_sequences.add(tuple(encoded))
            ids = np.array([encoded + [int(manifest["padID"])] * (length - len(encoded))], dtype=np.int32)
            mask = np.array([[1] * len(encoded) + [0] * (length - len(encoded))], dtype=np.int32)
            with torch.no_grad():
                expected = traced(torch.from_numpy(ids), torch.from_numpy(mask)).detach().cpu().numpy()
            actual = np.asarray(saved.predict({"input_ids": ids, "attention_mask": mask})[output_name])
            if (actual.shape != expected.shape or expected.ndim != 2 or expected.shape[0] != 1
                    or not expected.size or not np.isfinite(expected).all()
                    or not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=0.05, rtol=0.05)):
                raise ValueError("Candidate failed the held-out text output tolerance.")
            expected_rows.append(expected[0])
            actual_rows.append(actual[0])
        if len(token_sequences) != len(examples):
            raise ValueError("Quality-test inputs are not all distinguishable by this tokenizer; candidate remains unvalidated.")
        if token_sequences & synthetic_sequences:
            raise ValueError("A held-out text input overlaps a synthetic input; candidate remains unvalidated.")
        task_check = _text_task_check(task, expected_rows, actual_rows)
        shutil.copyfile(folder / "tokenizer.json", output / "tokenizer.json")
        for field in ("validatedVariants", "layout", "stateful_decoder"):
            manifest.pop(field, None)
        manifest.update(schema=2, format=precision, status="full", components=["Model.mlpackage"],
                        validated=True, hasSource=False,
                        diagnostic=f"Limited source comparison passed: {task_check}; broader quality is unverified.")
        (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (output / ".coremlbridge-experiment").write_text("experimental\n", encoding="utf-8")
        output.rename(destination)
    return {"path": str(destination), "quality": f"Limited source check: {task_check}; 8 synthetic inputs passed (max error {max_error:.6g}). Broader quality is unverified."}
