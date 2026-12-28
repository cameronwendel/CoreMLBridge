"""Data-only neuralNetwork export for small causal decoders.

Inputs are right padded. A fixed causal mask blocks the padded suffix for every
valid prefix. The projection sees only the state at the last active position.
"""

import json
import math
from pathlib import Path

from . import decoders
from .network import Graph, _dims, _field, _package, _weights, read_tensor


def supports_config(raw, task):
    if task != "generation" or raw.get("pruned_heads") or _too_large(raw):
        return False
    if raw.get("model_type") == "gpt2":
        return raw.get("activation_function", "gelu_new") in ("gelu", "gelu_new", "gelu_pytorch_tanh")
    rope = raw.get("rope_scaling") or {}
    return (
        raw.get("model_type") in ("llama", "qwen2", "qwen3", "granite", "mistral")
        and raw.get("hidden_act", "silu") == "silu"
        and raw.get("partial_rotary_factor", 1) == 1
        and rope.get("rope_type", rope.get("type", "default")) in ("default", "linear")
    )


def _too_large(raw):
    """Check a lower bound on FP32 storage before fetching or expanding weights."""
    gpt = raw.get("model_type") == "gpt2"
    hidden = raw.get("n_embd" if gpt else "hidden_size")
    depth = raw.get("n_layer" if gpt else "num_hidden_layers")
    heads = raw.get("n_head" if gpt else "num_attention_heads")
    vocab = raw.get("vocab_size")
    if not all(type(n) is int and n > 0 for n in (hidden, depth, heads, vocab)):
        return False  # The graph builder reports malformed dimensions.
    kv = heads if gpt else raw.get("num_key_value_heads", heads)
    dim = hidden // heads if gpt else raw.get("head_dim", hidden // heads)
    inner = (raw.get("n_inner") or 4 * hidden) if gpt else raw.get("intermediate_size")
    if not all(type(n) is int and n > 0 for n in (kv, dim, inner)):
        return False
    tables = 1 if raw.get("tie_word_embeddings", gpt) else 2
    matrices = 2 * dim * (heads + kv) + (2 if gpt else 3) * inner
    return 4 * hidden * (tables * vocab + depth * matrices) >= 2**31


def _positive(value, key):
    if type(value) not in (float, int) or not 0 < value < math.inf:
        raise ValueError(f"Invalid decoder setting: {key}")
    return float(value)


def _network(raw, source, length, progress):
    import numpy as np

    family = raw["model_type"]
    gpt = family == "gpt2"
    hidden = raw.get("n_embd" if gpt else "hidden_size")
    heads = raw.get("n_head" if gpt else "num_attention_heads")
    depth = raw.get("n_layer" if gpt else "num_hidden_layers")
    vocab = raw.get("vocab_size")
    if not all(type(n) is int and n > 0 for n in (hidden, heads, depth, vocab)) or hidden % heads:
        raise ValueError("Invalid decoder dimensions or attention head count.")
    inner = (raw.get("n_inner") or 4 * hidden) if gpt else raw.get("intermediate_size")
    kv_heads = heads if gpt else raw.get("num_key_value_heads", heads)
    dim = hidden // heads if gpt else raw.get("head_dim", hidden // heads)
    if (not all(type(n) is int and n > 0 for n in (inner, kv_heads, dim))
            or heads % kv_heads or (not gpt and dim % 2)):
        raise ValueError("Invalid intermediate size, head width or number of key/value heads.")
    eps = (_positive(raw.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon") if gpt
           else _positive(raw.get("rms_norm_eps", 1e-6), "rms_norm_eps"))
    keys = set(source.keys())
    prefix = "transformer." if gpt else "model."
    embedding = "wte.weight" if gpt else "embed_tokens.weight"
    if prefix + embedding not in keys:
        prefix = ""

    def get(path, *shape):
        key = prefix + path
        if key not in keys:
            raise ValueError(f"Missing decoder weight: {key}")
        return read_tensor(source, key, shape, family)

    graph = Graph()
    emit, constant = graph.emit, graph.constant

    def norm(x, path, width=hidden, axis=2):
        weight = get(path + ".weight", width)
        if gpt:
            params = _dims(hidden) + _field(2, eps) + _weights(3, weight)
            params += _weights(4, get(path + ".bias", hidden))
            return emit("layer_norm", x, params=params)
        squares = emit("multiply", x, x)
        mean = emit("mean", squares, params=_dims(axis) + _field(2, 1))
        denominator = emit("unary", emit("add", mean, constant([eps])), params=_field(5, 1.0))
        return emit("multiply", emit("divide", x, denominator), constant(weight))

    def project(x, path, width, out, bias):
        # Hugging Face GPT-2 Conv1D stores [in, out], unlike nn.Linear.
        weight = get(path + ".weight", width, out).T if gpt else get(path + ".weight", out, width)
        return graph.linear(x, weight, get(path + ".bias", out) if bias else None)

    def split(x, n):
        grouped = emit("reshape", x, params=_dims(1, length, n, dim))
        return emit("transpose", grouped, params=_dims(0, 2, 1, 3))

    progress("Building decoder embeddings and attention mask")
    table = constant(get(embedding, vocab, hidden))
    x = emit("gather", table, "input_ids")
    attention_scale = 1 / math.sqrt(dim)
    residual_scale = logit_divisor = 1.0
    if family == "granite":
        def scale(key):
            return _positive(raw.get(key, 1.0), key)
        x = graph.affine(x, scale("embedding_multiplier"))
        attention_scale = scale("attention_multiplier")
        residual_scale = scale("residual_multiplier")
        logit_divisor = scale("logits_scaling")

    def residual_add(state, update):
        if residual_scale != 1:
            update = graph.affine(update, residual_scale)
        return emit("add", state, update)

    causal = constant(np.triu(np.full((length, length), -10000, dtype=np.float32), k=1))
    if gpt:
        positions = get("wpe.weight", raw.get("n_positions", 1024), hidden)
        x = emit("add", x, constant(positions[:length]))
    else:
        # Precompute rotary angles once for the fixed context. Fold the minus
        # sign of rotate_half's first half into the sine table.
        theta = _positive(raw.get("rope_theta", 10000), "rope_theta")
        rope = raw.get("rope_scaling") or {}
        factor = 1.0
        if rope.get("rope_type", rope.get("type")) == "linear":
            factor = _positive(rope.get("factor"), "rope_scaling.factor")
        frequencies = theta ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
        angles = np.outer(np.arange(length, dtype=np.float32), frequencies / factor)
        cos = constant(np.tile(np.cos(angles), 2))
        sin = constant(np.concatenate((-np.sin(angles), np.sin(angles)), axis=1))
        halves = constant(np.roll(np.arange(dim), dim // 2))
        if kv_heads != heads:
            group = constant(np.repeat(np.arange(kv_heads), heads // kv_heads))

        def rotate(value):
            other = emit("gather", value, halves, params=_field(1, 3))
            return emit("add", emit("multiply", value, cos), emit("multiply", other, sin))

    for i in range(depth):
        progress(f"Building decoder layer {i + 1} of {depth}")
        if gpt:
            base = f"h.{i}."
            h = norm(x, base + "ln_1")
            weights = get(base + "attn.c_attn.weight", hidden, 3 * hidden).T
            biases = get(base + "attn.c_attn.bias", 3 * hidden)
            q, k, v = (split(graph.linear(h, w, b), heads)
                       for w, b in zip(np.split(weights, 3), np.split(biases, 3)))
            out = base + "attn.c_proj"
        else:
            base = f"layers.{i}."
            h = norm(x, base + "input_layernorm")
            attn = base + "self_attn."
            bias = family == "qwen2" or raw.get("attention_bias", False)
            q = split(project(h, attn + "q_proj", hidden, heads * dim, bias), heads)
            k = split(project(h, attn + "k_proj", hidden, kv_heads * dim, bias), kv_heads)
            if family == "qwen3":
                q = norm(q, attn + "q_norm", dim, 3)
                k = norm(k, attn + "k_norm", dim, 3)
            q, k = rotate(q), rotate(k)
            v = split(project(h, attn + "v_proj", hidden, kv_heads * dim, bias), kv_heads)
            if kv_heads != heads:
                k = emit("gather", k, group, params=_field(1, 1))
                v = emit("gather", v, group, params=_field(1, 1))
            out = attn + "o_proj"

        scores = emit("matmul", q, k, params=_field(2, 1))
        masked = emit("add", graph.affine(scores, attention_scale), causal)
        probs = emit("softmax", masked, params=_field(1, 3))
        merged = emit("transpose", emit("matmul", probs, v), params=_dims(0, 2, 1, 3))
        context = emit("reshape", merged, params=_dims(1, length, heads * dim))
        x = residual_add(x, project(context, out, heads * dim, hidden, gpt or raw.get("attention_bias", False)))
        mlp = base + "mlp."
        if gpt:
            h = project(norm(x, base + "ln_2"), mlp + "c_fc", hidden, inner, True)
            h = emit("gelu", h, params=_field(1, int(raw.get("activation_function") != "gelu")))
            residual = project(h, mlp + "c_proj", inner, hidden, True)
        else:
            h = norm(x, base + "post_attention_layernorm")
            bias = raw.get("mlp_bias", False)
            gate = project(h, mlp + "gate_proj", hidden, inner, bias)
            silu = emit("multiply", gate, emit("activation", gate, params=_field(40, b"")))
            up = project(h, mlp + "up_proj", hidden, inner, bias)
            residual = project(emit("multiply", silu, up), mlp + "down_proj", inner, hidden, bias)
        x = residual_add(x, residual)

    x = norm(x, "ln_f" if gpt else "norm")
    # Right-pad mask [1,1,0,...] times this difference matrix -> [0,1,0,...].
    difference = np.eye(length, dtype=np.float32) - np.eye(length, k=-1, dtype=np.float32)
    select = emit("matmul", "attention_mask", constant(difference))
    last = emit("matmul", select, emit("reshape", x, params=_dims(length, hidden)))
    if logit_divisor != 1:
        last = graph.affine(last, 1 / logit_divisor)
    if raw.get("tie_word_embeddings", gpt):
        emit("matmul", last, table, params=_field(2, 1), name="logits")
    else:
        if "lm_head.weight" not in keys:
            raise ValueError("Missing untied decoder weight: lm_head.weight")
        graph.linear(last, read_tensor(source, "lm_head.weight", (vocab, hidden), family), name="logits")
    return graph.layers


def convert(snapshot: Path, dest: Path, task: str, length: int, progress) -> dict:
    from safetensors import safe_open

    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    decoders.validate_config(raw, task, length)
    if not supports_config(raw, task):
        raise ValueError("This decoder variant requires the full ML Program converter.")
    generation = snapshot / "generation_config.json"
    settings = json.loads(generation.read_text(encoding="utf-8")) if generation.exists() else {}
    eos = settings.get("eos_token_id")
    if eos is None:
        eos = raw.get("eos_token_id")
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    if any(type(t) is not int or not 0 <= t < raw["vocab_size"] for t in eos):
        raise ValueError("An end-of-sequence token is outside this model's vocabulary.")
    with safe_open(snapshot / "model.safetensors", framework="numpy") as source:
        layers = _network(raw, source, length, progress)
    progress("Saving the Core ML neural network")
    _package(dest, layers, length, "logits", raw["vocab_size"])
    return {"labels": [], "eos_token_ids": eos}
