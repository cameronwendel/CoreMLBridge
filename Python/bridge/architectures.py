"""Fixed-context export for selected Transformers state-space and sparse models.

Sparse routing is lowered to a dense weighted sum for export. This deliberately
trades compute for a static graph; the bounded expert count avoids runaway work.
"""
import json
from pathlib import Path

SUPPORTED_MODELS = ("mamba", "jamba", "qwen2_moe", "granitemoehybrid", "falcon_h1")
_MAX_EXPERTS = 8
_MAX_TOTAL_EXPERTS = 32
_HEADS = {"mamba": "MambaForCausalLM", "jamba": "JambaForCausalLM",
          "qwen2_moe": "Qwen2MoeForCausalLM", "granitemoehybrid": "GraniteMoeHybridForCausalLM",
          "falcon_h1": "FalconH1ForCausalLM"}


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
    if family == "granitemoehybrid":
        if raw.get("num_local_experts", 0) != 0 or raw.get("mamba_n_groups", 1) != 1 or length > 256:
            raise ValueError("Granite hybrid export requires a single state group, no routed experts and at most 256 tokens.")
    elif family == "falcon_h1":
        if raw.get("mamba_n_groups", 1) != 1 or length > 256:
            raise ValueError("Falcon H1 hybrid export requires a single state group and at most 256 tokens.")
    elif family != "mamba":
        experts = raw.get("num_experts", 16 if family == "jamba" else 60)
        layers = raw.get("num_hidden_layers", 32 if family == "jamba" else 24)
        if not _packed_experts(raw, length) and (type(experts) is not int or type(layers) is not int or experts < 1 or layers < 1
                or experts > _MAX_EXPERTS or experts * layers > _MAX_TOTAL_EXPERTS):
            raise ValueError("Dense expert export exceeds its supported size limit (8 experts per layer, 32 total).")
        window = raw.get("sliding_window")
        if raw.get("use_sliding_window", True) and window is not None and (type(window) is not int or window < length):
            raise ValueError("The selected context exceeds the model's attention window.")


def _packed_experts(raw, length):
    """Bound routed weight storage and per-step gathers independently."""
    if raw.get("model_type") != "qwen2_moe" or raw.get("hidden_act", "silu") != "silu":
        return False
    dims = [raw.get(k) for k in ("num_experts", "num_hidden_layers", "hidden_size",
                                  "moe_intermediate_size", "num_experts_per_tok")]
    if any(type(n) is not int or n < 1 for n in dims):
        return False
    count, layers, width, inner, top = dims
    return (count > _MAX_EXPERTS or count * layers > _MAX_TOTAL_EXPERTS) and (
        count <= 64 and top <= min(4, count) and layers <= 32 and
        3 * count * layers * width * inner <= 1_000_000_000 and
        3 * length * top * width * inner <= 32_000_000)


def _lower_routed(model):
    """Gather only top-k expert matrices and apply them by batched matmul."""
    import torch

    class Routed(torch.nn.Module):
        def __init__(self, block):
            super().__init__()
            self.router = block.gate
            self.shared = block.shared_expert
            self.shared_gate = block.shared_expert_gate
            self.k = block.top_k
            self.normalize = block.norm_topk_prob
            for name in ("gate_proj", "up_proj", "down_proj"):
                matrix = torch.stack([getattr(e, name).weight.detach() for e in block.experts])
                # Only pack as half if every original value is exactly representable.
                half = matrix.half()
                self.register_buffer(name, half if torch.equal(half.float(), matrix) else matrix)

        def forward(self, hidden):
            x = hidden.reshape(-1, hidden.shape[-1])
            logits = self.router(x)
            weights, routes = torch.topk(logits.softmax(dim=-1), self.k, dim=-1)
            if self.normalize:
                weights = weights / weights.sum(dim=-1, keepdim=True)
            indices = routes.reshape(-1)

            def project(matrix, values):
                selected = torch.index_select(matrix, 0, indices).float()
                return torch.bmm(selected, values.unsqueeze(-1)).squeeze(-1)

            rows = x.unsqueeze(1).expand(-1, self.k, -1).reshape(-1, x.shape[-1])
            gate = torch.nn.functional.silu(project(self.gate_proj, rows))
            routed = project(self.down_proj, gate * project(self.up_proj, rows))
            reduced = (routed.reshape(-1, self.k, x.shape[-1]) * weights.unsqueeze(-1)).sum(dim=1)
            result = reduced + self.shared_gate(x).sigmoid() * self.shared(x)
            return result.reshape_as(hidden), logits

    for layer in model.model.layers:
        if hasattr(layer.mlp, "experts"):
            layer.mlp = Routed(layer.mlp)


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


def _lower_mamba2(model, length, *, falcon):
    """Evaluate the zero-state Mamba2 recurrence as a causal matrix product.

    For output i, input j contributes C_i B_j times exp(sum(A dt) over
    j+1..i). Future positions must be masked before exp to avoid overflow.
    Right padding cannot affect any valid prefix. No state crosses calls.
    """
    import torch

    class FixedMixer(torch.nn.Module):
        def __init__(self, mixer):
            super().__init__()
            self.mixer = mixer
            self.register_buffer("causal", torch.ones(length, length).tril())

        def forward(self, hidden_states, **kwargs):
            m = self.mixer
            # Falcon scales both the input and each projected SSM channel.
            # Its decoder layer handles the output multiplier after this call.
            projected = (m.in_proj(hidden_states * m.ssm_in_multiplier) * m.mup_vector
                         if falcon else m.in_proj(hidden_states))
            gate, conv, dt = projected.split(
                [m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            mixed = m.act(m.conv1d(conv.transpose(1, 2))[:, :, :length].transpose(1, 2))
            x, b, c = mixed.split([m.intermediate_size, m.ssm_state_size, m.ssm_state_size], dim=-1)
            x = x.reshape(1, length, m.num_heads, m.head_dim).transpose(1, 2)
            dt = torch.nn.functional.softplus(dt + m.dt_bias)
            dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            prefix = self.causal @ (-m.A_log.exp() * dt)
            prefix = prefix.transpose(1, 2)
            diff = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
            decay = (diff.clamp(max=0)).exp() * self.causal
            coupling = (c @ b.transpose(1, 2)).unsqueeze(1)
            y = (decay * coupling) @ (x * dt.transpose(1, 2).unsqueeze(-1))
            y = y + x * m.D.reshape(1, -1, 1, 1)
            y = y.transpose(1, 2).reshape(1, length, m.intermediate_size)
            gated = (y * torch.nn.functional.silu(gate)
                     if falcon and not m.mamba_rms_norm else m.norm(y, gate))
            return m.out_proj(gated)

    for layer in model.model.layers:
        if layer.mamba is not None:
            layer.mamba = FixedMixer(layer.mamba)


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
        if raw["model_type"] in ("granitemoehybrid", "falcon_h1"):
            _lower_mamba2(model, length, falcon=raw["model_type"] == "falcon_h1")
        elif _packed_experts(raw, length):
            _lower_routed(model)
        elif raw["model_type"] != "mamba":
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
        for n, offset in [(n, n) for n in sorted({1, min(3, length), length})] + [(length - 1, 0)]:
            ids = (np.arange(length, dtype=np.int32).reshape(1, length) + offset) % vocab
            if not offset:
                ids[0, -1] = getattr(source.config, "pad_token_id", None) or 0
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


def convert(snapshot, dest, task, length, progress, precision=None):
    if precision is None:
        family = json.loads((snapshot / "config.json").read_text())["model_type"]
        precision = "float32" if family in ("granitemoehybrid", "qwen2_moe", "falcon_h1") else "float16"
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
    del model
    graph = None
    try:
        import torch
        from .graph_capture import graph_from_torchscript
        ids = torch.zeros((1, length), dtype=torch.int32)
        graph = graph_from_torchscript(traced, (ids, torch.ones_like(ids)))
    except Exception:
        pass
    del traced
    import gc
    gc.collect()
    validation_error = _validate_saved(snapshot, dest / "Model.mlpackage", task, length, progress)
    return {"graph": graph, "precision": precision, "labels": [], "eos_token_ids": eos,
            "validation_error": validation_error}
