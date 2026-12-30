"""Fixed-length text encoders. Inspection works without loading PyTorch."""

import json
from collections.abc import Callable
from pathlib import Path

from .registry import implementation
from .quantization import encoder_precision_profile


_CLASSIFIERS = {
    "bert": "BertForSequenceClassification",
    "distilbert": "DistilBertForSequenceClassification",
    "roberta": "RobertaForSequenceClassification",
}


def validate_config(raw: dict, task: str, length: int) -> None:
    """Reject incompatible jobs before the Hub downloads the model weights."""
    if task not in ("classification", "embedding"):
        raise ValueError("Choose classification or embedding for an encoder.")
    if not isinstance(raw, dict):
        raise ValueError("Expected a model configuration in config.json.")
    family = raw.get("model_type")
    if not isinstance(family, str) or "vocab_size" not in raw and family not in _CLASSIFIERS:
        raise ValueError("Expected a text encoder configuration with a vocabulary.")
    heads = (_CLASSIFIERS[family],) if family in _CLASSIFIERS else implementation(family, task)
    if (raw.get("is_decoder") and not (family == "qwen3" and task == "embedding")) or raw.get("is_encoder_decoder"):
        raise ValueError("Decoder checkpoints cannot be exported as text encoders.")
    if raw.get("quantization_config") is not None or raw.get("quantization") is not None:
        raise ValueError("Choose unquantized Transformers weights in safetensors format.")
    if raw.get("transformers_weights") is not None:
        raise ValueError("Custom weight file overrides are unsupported.")

    limit = raw.get("max_position_embeddings", 512)
    if type(limit) is not int:
        raise ValueError("Invalid max_position_embeddings in config.json.")
    if family == "roberta":
        # RoBERTa starts assigning positions one past the padding index.
        pad = raw.get("pad_token_id", 1)
        if type(pad) is not int or pad < 0:
            raise ValueError("Invalid RoBERTa pad_token_id in config.json.")
        limit -= pad + 1
    if type(length) is not int or not 2 <= length <= limit:
        raise ValueError(f"Choose a sequence length from 2 to {limit} for this model.")

    if task == "classification":
        architectures = raw.get("architectures")
        if architectures and (
            not isinstance(architectures, list) or not set(heads).intersection(architectures)
        ):
            raise ValueError("Choose a sequence classification model or switch to embedding.")
        labels = raw.get("id2label")
        count = len(labels) if isinstance(labels, dict) else raw.get("num_labels", 2)
        if (
            raw.get("problem_type") not in (None, "single_label_classification")
            or type(count) is not int
            or count < 2
        ):
            raise ValueError("Classification requires two or more mutually exclusive labels.")
        if labels is not None and (
            not isinstance(labels, dict)
            or any(not isinstance(labels.get(str(i)), str) for i in range(count))
        ):
            raise ValueError("id2label must map consecutive IDs starting at zero to label names.")


def _trace(snapshot: Path, task: str, length: int, progress: Callable[[str], None]):
    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    validate_config(raw, task, length)
    if (snapshot / "adapter_config.json").exists():
        raise ValueError("Use a full model instead of an adapter checkpoint.")

    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

    class Encoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            kwargs = {"use_cache": False} if raw.get("model_type") == "qwen3" else {}
            output = self.model(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=False, **kwargs
            )[0]
            if task == "classification":
                return output
            if raw.get("model_type") == "qwen3":
                # The embedding checkpoint represents each sequence by its
                # last non-padding token, independent of padding side.
                positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
                index = (attention_mask.to(torch.int64) * positions).argmax(dim=1)
                pooled = output.gather(1, index[:, None, None].expand(-1, 1, output.shape[-1])).squeeze(1)
            else:
                weights = attention_mask.unsqueeze(-1).to(output.dtype)
                pooled = (output * weights).sum(1) / weights.sum(1).clamp(min=1.0)
            return torch.nn.functional.normalize(pooled, dim=1, eps=1e-6)

    progress("Loading local safetensors")
    # Use the installed model implementation selected by the validated family.
    config = AutoConfig.for_model(**raw)
    classifier = task == "classification"
    factory = AutoModelForSequenceClassification if classifier else AutoModel
    kwargs = {}
    if not classifier and config.model_type in ("bert", "roberta"):
        # Mean pooling uses the token features, never the separate CLS pooler.
        kwargs["add_pooling_layer"] = False
    model, info = factory.from_pretrained(
        str(snapshot),
        config=config,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        output_loading_info=True,
        **kwargs,
    )
    # from_pretrained normally fills missing tensors with random values.
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Checkpoint lacks required {task} weights. Choose a complete model.")
    labels = [config.id2label[i] for i in range(config.num_labels)] if classifier else []
    wrapper = Encoder(model.float()).eval()
    pad = config.pad_token_id or 0
    ids = torch.full((1, length), int(pad == 0), dtype=torch.int32)
    mask = torch.ones_like(ids)
    ids[0, -1], mask[0, -1] = pad, 0
    progress(f"Tracing a {length}-token {task} model")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (ids, mask))
        # Check a different token sequence and padding pattern to detect frozen traces.
        probe = torch.arange(length, dtype=torch.int32).remainder(config.vocab_size)[None]
        full = torch.ones_like(probe)
        expected = wrapper(probe, full)
        actual = traced(probe, full)
        if (actual.ndim != 2 or actual.shape[0] != 1 or not torch.isfinite(actual).all()
                or not torch.allclose(actual, expected, atol=1e-4, rtol=1e-3)):
            raise ValueError("Encoder trace failed its shape or numerical check.")
    return traced, labels


def convert(
    snapshot: Path, dest: Path, task: str, length: int, progress: Callable[[str], None],
    precision: str = "auto",
) -> dict:
    """Export a verified local Hub snapshot to the app's staging directory."""
    import coremltools as ct
    import numpy as np

    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if precision == "auto":
        # Transformers builds BERT/RoBERTa attention bias with float32's minimum.
        # Casting that constant to fp16 produces -inf and 0 * -inf becomes NaN.
        precision = encoder_precision_profile(model_type=raw.get("model_type")).activations_precision
    if precision not in ("float16", "float32"):
        raise ValueError("Unsupported conversion precision.")
    traced, labels = _trace(snapshot, task, length, progress)
    output = "logits" if task == "classification" else "embedding"
    progress(f"Converting the graph to a Core ML program with {precision.upper()} precision")
    model = ct.convert(
        traced,
        source="pytorch",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT32 if precision == "float32" else ct.precision.FLOAT16,
        inputs=[
            ct.TensorType(name=name, shape=(1, length), dtype=np.int32)
            for name in ("input_ids", "attention_mask")
        ],
        outputs=[ct.TensorType(name=output, dtype=np.float32)],
        # The app compiles the saved package on the chosen device at inference.
        skip_model_load=True,
    )
    dest.mkdir(parents=True, exist_ok=True)
    model.save(str(dest / "Model.mlpackage"))
    # Capture the exact trace passed to ct.convert. Graph capture is
    # observational: unsupported graphs must not prevent conversion.
    graph = None
    try:
        import torch
        from .graph_capture import graph_from_torchscript
        ids = torch.zeros((1, length), dtype=torch.int32)
        mask = torch.ones_like(ids)
        graph = graph_from_torchscript(traced, (ids, mask))
    except Exception:
        pass
    return {"graph": graph, "labels": labels, "precision": precision}
