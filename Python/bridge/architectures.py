"""Fixed-context export for selected Transformers state-space and sparse models.

Sparse routing is lowered to a dense weighted sum for export. This deliberately
trades compute for a static graph; the bounded expert count avoids runaway work.
"""
import json
from pathlib import Path

SUPPORTED_MODELS = ("mamba", "jamba", "qwen2_moe")
_MAX_EXPERTS = 8
_MAX_TOTAL_EXPERTS = 32
_HEADS = {"mamba": "MambaForCausalLM", "jamba": "JambaForCausalLM",
          "qwen2_moe": "Qwen2MoeForCausalLM"}


def validate_config(raw, task, length):
    family = raw.get("model_type")
    if task != "generation" or family not in SUPPORTED_MODELS:
        raise ValueError("This architecture adapter requires a supported causal language model.")
    heads = raw.get("architectures")
    if heads and (not isinstance(heads, list) or _HEADS[family] not in heads):
        raise ValueError(f"Choose a checkpoint trained with the {_HEADS[family]} head.")
    if raw.get("is_encoder_decoder") or raw.get("add_cross_attention"):
        raise ValueError("Encoder-decoder and cross-attention models are unsupported.")
    if raw.get("transformers_weights") is not None:
        raise ValueError("Custom weight file overrides are unsupported.")
    limit = raw.get("max_position_embeddings", 32768)
    if type(limit) is not int or type(length) is not int or not 2 <= length <= limit:
        raise ValueError("The selected context length exceeds this model's limit.")
    if family != "mamba":
        experts = raw.get("num_experts", 16 if family == "jamba" else 60)
        layers = raw.get("num_hidden_layers", 32 if family == "jamba" else 24)
        if (type(experts) is not int or type(layers) is not int or experts < 1 or layers < 1
                or experts > _MAX_EXPERTS or experts * layers > _MAX_TOTAL_EXPERTS):
            raise ValueError("Dense expert export exceeds its supported size limit (8 experts per layer, 32 total).")
        window = raw.get("sliding_window")
        if window is not None and (type(window) is not int or window < length):
            raise ValueError("The selected context exceeds the model's attention window.")


def _lower_experts(model):
    import torch

    class DenseExperts(torch.nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block

        def forward(self, hidden):
            shape = hidden.shape
            x = hidden.reshape(-1, shape[-1])
            b = self.block
            router = b.router if hasattr(b, "router") else b.gate
            logits = router(x)
            weights, indices = torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float), b.top_k, dim=-1)
            if getattr(b, "norm_topk_prob", False):
                weights = weights / weights.sum(dim=-1, keepdim=True)
            result = torch.zeros_like(x)
            for index, expert in enumerate(b.experts):
                weight = (weights * (indices == index).to(weights.dtype)).sum(dim=-1, keepdim=True)
                result = result + expert(x) * weight.to(x.dtype)
            if hasattr(b, "shared_expert"):
                result = result + torch.sigmoid(b.shared_expert_gate(x)) * b.shared_expert(x)
            return result.reshape(shape), logits

    for layer in model.model.layers:
        for name in ("feed_forward", "mlp"):
            block = getattr(layer, name, None)
            if block is not None and hasattr(block, "experts"):
                setattr(layer, name, DenseExperts(block))


def _trace(snapshot: Path, task, length, progress):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    validate_config(raw, task, length)
    config = AutoConfig.for_model(**raw)
    progress("Loading local architecture safetensors")
    model, info = AutoModelForCausalLM.from_pretrained(
        str(snapshot), config=config, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True, dtype=torch.float32,
        attn_implementation="eager")
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("The checkpoint lacks required decoder weights. Choose a complete model.")
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in eos):
        raise ValueError("An end-of-sequence token is outside this model's vocabulary.")

    class NextToken(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.register_buffer("zero", torch.zeros((1, 1), dtype=torch.int32))

        def forward(self, ids, mask):
            logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=False)[0]
            select = mask - torch.cat((mask[:, 1:], self.zero), dim=1)
            return (logits * select.unsqueeze(-1).to(logits.dtype)).sum(dim=1)

    ids = torch.arange(length, dtype=torch.int32).remainder(config.vocab_size).unsqueeze(0)
    examples = []
    with torch.no_grad():
        for n in sorted({1, min(3, length), length}):
            example_ids = (ids + n).remainder(config.vocab_size)
            mask = torch.zeros_like(ids)
            mask[:, :n] = 1
            expected = model(input_ids=example_ids[:, :n], attention_mask=mask[:, :n],
                             use_cache=False, return_dict=True).logits[:, -1]
            examples.append((example_ids, mask, expected))
        if raw["model_type"] != "mamba":
            _lower_experts(model)
        wrapper = NextToken(model).eval()
        progress(f"Tracing a {length}-token decoder and checking source scores")
        traced = torch.jit.trace(wrapper, (ids, torch.ones_like(ids)), check_trace=False)
        for example_ids, mask, expected in examples:
            actual = traced(example_ids, mask)
            if (not torch.isfinite(actual).all() or not torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)
                    or not torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1))):
                raise ValueError("Traced architecture scores differ from the source model. Export stopped.")
    return traced, eos


def _validate_saved(snapshot, package, task, length, progress):
    """Compare the saved package with independent, unlowered source execution."""
    import coremltools as ct
    import numpy as np
    import torch
    from . import text_source

    try:
        progress("Checking saved Core ML scores and greedy tokens against the source")
        source = text_source.load(snapshot, task)
        saved = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)
        vocab = source.config.vocab_size
        for n in sorted({1, min(3, length), length}):
            ids = (np.arange(length, dtype=np.int32).reshape(1, length) + n) % vocab
            mask = np.zeros((1, length), dtype=np.int32)
            mask[:, :n] = 1
            with torch.no_grad():
                expected = source(input_ids=torch.from_numpy(ids[:, :n].copy()).long(),
                                  use_cache=False, return_dict=True).logits[:, -1].numpy()
            actual = saved.predict({"input_ids": ids, "attention_mask": mask})["logits"]
            if (actual.shape != expected.shape or not np.isfinite(expected).all()
                    or not np.isfinite(actual).all()
                    or not np.allclose(actual, expected, rtol=0.05, atol=0.05)
                    or not np.array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))):
                return f"Saved Core ML scores or greedy token differ from source at prefix length {n}."
    except Exception as exc:
        return f"Saved Core ML validation unavailable: {type(exc).__name__}: {exc}"[:1000]
    return None


def convert(snapshot, dest, task, length, progress, precision="float16"):
    import coremltools as ct
    import numpy as np
    traced, eos = _trace(snapshot, task, length, progress)
    progress("Converting the decoder to a Core ML program")
    model = ct.convert(traced, source="pytorch", convert_to="mlprogram",
                       minimum_deployment_target=ct.target.macOS14,
                       compute_precision=ct.precision.FLOAT32 if precision == "float32" else ct.precision.FLOAT16,
                       inputs=[ct.TensorType(name=n, shape=(1, length), dtype=np.int32)
                               for n in ("input_ids", "attention_mask")],
                       outputs=[ct.TensorType(name="logits", dtype=np.float32)], skip_model_load=True)
    dest.mkdir(parents=True, exist_ok=True)
    model.save(str(dest / "Model.mlpackage"))
    validation_error = _validate_saved(snapshot, dest / "Model.mlpackage", task, length, progress)
    graph = None
    try:
        import torch
        from .graph_capture import graph_from_torchscript
        ids = torch.zeros((1, length), dtype=torch.int32)
        graph = graph_from_torchscript(traced, (ids, torch.ones_like(ids)))
    except Exception:
        pass
    return {"graph": graph, "labels": [], "eos_token_ids": eos,
            "validation_error": validation_error}
