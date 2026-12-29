"""Fixed-context, right-padded causal decoders for greedy generation."""

import json
from collections.abc import Callable
from pathlib import Path

from .registry import implementation


_HEADS = {
    "gpt2": "GPT2LMHeadModel",
    "llama": "LlamaForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "granite": "GraniteForCausalLM",
    "mistral": "MistralForCausalLM",
}
SUPPORTED_MODELS = tuple(_HEADS)


def validate_config(raw: dict, task: str, length: int) -> None:
    """Check the model before downloading its weights or importing PyTorch."""
    family = raw.get("model_type")
    if task != "generation" or not isinstance(family, str):
        raise ValueError("Generation requires a causal language model.")
    heads = (_HEADS[family],) if family in _HEADS else implementation(family, task)
    architectures = raw.get("architectures")
    if architectures and (not isinstance(architectures, list) or not set(heads).intersection(architectures)):
        raise ValueError(f"Choose a checkpoint trained with the {heads[0]} head.")
    if raw.get("is_encoder_decoder") or raw.get("add_cross_attention"):
        raise ValueError("Encoder-decoder and cross-attention models are unsupported.")
    if raw.get("quantization_config") is not None or raw.get("quantization") is not None:
        raise ValueError("Choose unquantized Transformers weights in safetensors format.")
    if raw.get("transformers_weights") is not None:
        raise ValueError("Custom weight file overrides are unsupported.")

    limit = raw.get("max_position_embeddings", 2048 if family == "llama" else 32768)
    if family == "gpt2":
        limit = raw.get("n_positions", raw.get("max_position_embeddings", 1024))
        if (raw.get("scale_attn_weights") is False or raw.get("scale_attn_by_inverse_layer_idx")
                or raw.get("reorder_and_upcast_attn")):
            raise ValueError("This GPT-2 variant requires nonstandard attention scaling.")
    if type(limit) is not int or limit < 2:
        raise ValueError("Invalid model context length in config.json.")
    if type(length) is not int or not 2 <= length <= limit:
        raise ValueError(f"Choose a sequence length from 2 to {limit} for this model.")
    window = raw.get("sliding_window")
    if family == "mistral" and window is not None and (type(window) is not int or window < length):
        raise ValueError("Choose a context no longer than this Mistral model's attention window.")
    layers = raw.get("layer_types") or []
    if (raw.get("use_sliding_window") or not isinstance(layers, list)
            or any(kind != "full_attention" for kind in layers)):
        raise ValueError("Choose a decoder with full causal attention in every layer.")
    rope = raw.get("rope_scaling")
    if rope is not None and (
        not isinstance(rope, dict)
        or rope.get("rope_type", rope.get("type")) not in ("default", "linear", "llama3")
    ):
        raise ValueError("This decoder uses unsupported rotary position scaling.")


def _trace(snapshot: Path, task: str, length: int, progress: Callable[[str], None]):
    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    validate_config(raw, task, length)
    if (snapshot / "adapter_config.json").exists():
        raise ValueError("Use a full model instead of an adapter checkpoint.")

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    class NextToken(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            if raw["model_type"] in _HEADS and raw["model_type"] != "granite":
                self.base = model.base_model
                self.head = model.get_output_embeddings()
            else:
                # Keep model-specific output transformations such as logit scaling.
                self.full_model = model
            # A fixed 4-D bias bypasses Transformers' dynamic mask construction.
            # Right padding only affects future positions, which are already masked.
            self.register_buffer("causal", torch.full((1, 1, length, length), -10000.0).triu(1))
            self.register_buffer("positions", torch.arange(length, dtype=torch.int32))
            self.register_buffer("zero", torch.zeros((1, 1), dtype=torch.int32))

        def forward(self, input_ids, attention_mask):
            select = attention_mask - torch.cat((attention_mask[:, 1:], self.zero), dim=1)
            if hasattr(self, "full_model"):
                logits = self.full_model(input_ids=input_ids, attention_mask=self.causal,
                                         use_cache=False, return_dict=False)[0]
                return (logits * select.unsqueeze(-1).to(logits.dtype)).sum(dim=1)
            hidden = self.base(
                input_ids=input_ids,
                attention_mask=self.causal,
                cache_position=self.positions,
                position_ids=self.positions.unsqueeze(0),
                use_cache=False,
                return_dict=False,
            )[0]
            # The 1 -> 0 edge marks the last real token, even with no padding.
            # Projecting only that vector avoids materializing [1, length, vocab].
            last = (hidden * select.unsqueeze(-1).to(hidden.dtype)).sum(dim=1)
            return self.head(last)

    progress("Loading local decoder safetensors")
    config = AutoConfig.for_model(**raw)
    # GPT-2 eager attention traces a scalar extraction that breaks some converters.
    model, info = AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        config=config,
        attn_implementation="sdpa" if config.model_type == "gpt2" else "eager",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        output_loading_info=True,
        dtype=torch.float32,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("The checkpoint lacks required decoder weights. Choose a complete model.")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = config.eos_token_id
    if not isinstance(eos, list):
        eos = [] if eos is None else [eos]
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in eos):
        raise ValueError("An end-of-sequence token is outside this model's vocabulary.")

    wrapper = NextToken(model.eval()).eval()
    ids = torch.arange(length, dtype=torch.int32).remainder(config.vocab_size).unsqueeze(0)
    progress(f"Tracing a {length}-token decoder and checking next-token scores")
    with torch.no_grad():
        # Compare on a different prefix to catch a trace frozen at the final index.
        traced = torch.jit.trace(wrapper, (ids, torch.ones_like(ids)), check_trace=False)
        n = min(8, length - 1)
        mask = torch.zeros_like(ids)
        mask[:, :n] = 1
        expected = model(ids[:, :n], use_cache=False, return_dict=True).logits[:, -1]
        actual = traced(ids, mask)
        if not torch.isfinite(actual).all() or not torch.allclose(actual, expected, rtol=1e-3, atol=1e-3):
            raise ValueError("Traced decoder scores differ from the source model. Export stopped.")
    return traced, eos


def convert(
    snapshot: Path, dest: Path, task: str, length: int, progress: Callable[[str], None],
    precision: str = "float16",
) -> dict:
    """Export one next-token prediction step. The native app owns the greedy loop."""
    import coremltools as ct
    import numpy as np

    traced, eos = _trace(snapshot, task, length, progress)
    progress(f"Converting the decoder to a Core ML program with {precision.upper()} precision")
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
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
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
    return {"graph": graph, "labels": [], "eos_token_ids": eos}
