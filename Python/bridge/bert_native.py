"""Direct Core ML neuralNetwork exporter for BERT, DistilBERT and RoBERTa.

This path uses NumPy and safetensors and can run without PyTorch or coremltools.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path

from .encoders import validate_config as validate_encoder
from .network import Graph, _dims, _field, _package, _weights, read_tensor


_FAMILIES = {"bert": "BERT", "distilbert": "DistilBERT", "roberta": "RoBERTa"}


def supports_config(raw: dict, task: str) -> bool:
    """Additional checks for choosing this path after general encoder validation."""
    family = raw.get("model_type")
    activation = "activation" if family == "distilbert" else "hidden_act"
    return (
        family in _FAMILIES and task in ("embedding", "classification")
        and raw.get("position_embedding_type", "absolute") == "absolute"
        and raw.get(activation, "gelu") == "gelu"
        and not raw.get("pruned_heads")
    )


def validate_config(raw: dict, task: str, length: int) -> dict:
    """Return a validated configuration with the same dimension names for all encoders."""
    validate_encoder(raw, task, length)
    if not supports_config(raw, task):
        raise ValueError("Direct export requires an unpruned encoder with GELU and absolute positions.")
    if raw["model_type"] == "distilbert":
        raw = {
            **raw, "hidden_size": raw.get("dim", raw.get("hidden_size")),
            "num_attention_heads": raw.get("n_heads", raw.get("num_attention_heads")),
            "num_hidden_layers": raw.get("n_layers", raw.get("num_hidden_layers")),
            "intermediate_size": raw.get("hidden_dim"), "layer_norm_eps": 1e-12,
        }
    for key in ("hidden_size", "num_attention_heads", "num_hidden_layers",
                "intermediate_size", "max_position_embeddings", "vocab_size"):
        if type(raw.get(key)) is not int or raw[key] < 1:
            raise ValueError(f"Invalid encoder setting: {key}")
    if raw["hidden_size"] % raw["num_attention_heads"]:
        raise ValueError("The encoder hidden size must be divisible by its number of heads.")
    types = raw.get("type_vocab_size", 2)
    if type(types) is not int or types < 1:
        raise ValueError("Invalid encoder setting: type_vocab_size")
    epsilon = raw.get("layer_norm_eps", 1e-12)
    if type(epsilon) not in (int, float) or not 0 < epsilon < math.inf:
        raise ValueError("Invalid encoder setting: layer_norm_eps")
    # A direct export stores FP32 weights inline. Reject oversized encoders
    # before allocating any tables, using just their largest matrices.
    hidden = raw["hidden_size"]
    matrices = 4 * hidden**2 + 2 * hidden * raw["intermediate_size"]
    if 4 * (raw["vocab_size"] * hidden + raw["num_hidden_layers"] * matrices) >= 2**31:
        raise ValueError("Model exceeds the protobuf size limit. Use the ML Program exporter.")
    return raw


def _network(raw: dict, source, length: int, progress: Callable[[str], None], classes: int):
    family = raw["model_type"]
    title = _FAMILIES[family]
    hidden = raw["hidden_size"]
    heads = raw["num_attention_heads"]
    head_size = hidden // heads
    inner = raw["intermediate_size"]
    epsilon = float(raw.get("layer_norm_eps", 1e-12))
    graph = Graph()
    emit, constant, affine = graph.emit, graph.constant, graph.affine
    keys = set(source.keys())
    prefix = family + "." if f"{family}.embeddings.word_embeddings.weight" in keys else ""

    def tensor(name, *shape):
        # Classifiers store their head alongside the encoder module.
        key = name if name.startswith(("classifier.", "pre_classifier.")) else prefix + name
        if key not in keys:
            raise ValueError(f"Missing {title} weight: {key}")
        return read_tensor(source, key, shape, title)

    def norm(x, path):
        params = _dims(hidden) + _field(2, epsilon)
        params += _weights(3, tensor(path + ".weight", hidden))
        params += _weights(4, tensor(path + ".bias", hidden))
        return emit("layer_norm", x, params=params)

    def linear(x, path, width=hidden, output=hidden, name=None):
        return graph.linear(x, tensor(path + ".weight", output, width),
                            tensor(path + ".bias", output), name=name)

    def split_heads(x):
        reshaped = emit("reshape", x, params=_dims(1, length, heads, head_size))
        return emit("transpose", reshaped, params=_dims(0, 2, 1, 3))

    progress(f"Building {title} word and position embeddings")
    table = constant(tensor("embeddings.word_embeddings.weight", raw["vocab_size"], hidden))
    words = emit("gather", table, "input_ids")
    positions = tensor("embeddings.position_embeddings.weight", raw["max_position_embeddings"], hidden)
    if family != "distilbert":
        types = tensor("embeddings.token_type_embeddings.weight", raw.get("type_vocab_size", 2), hidden)
        positions = positions + types[0]
    if family == "roberta":
        # Position IDs skip padding IDs, independently of the attention mask.
        pad = float(raw.get("pad_token_id", 1))
        valid = emit("not_equal", "input_ids", params=_field(1, pad))
        counts = emit("cumsum", valid, params=_field(1, 1))
        indices = affine(emit("multiply", counts, valid), 1.0, pad)
        offset = emit("gather", constant(positions), indices)
    else:
        offset = constant(positions[:length])
    x = norm(emit("add", words, offset), "embeddings.LayerNorm")

    if family == "distilbert":
        stack = "transformer.layer"
        projections = ("attention.q_lin", "attention.k_lin", "attention.v_lin")
        projection, attention_norm = "attention.out_lin", "sa_layer_norm"
        expand, contract, output_norm = "ffn.lin1", "ffn.lin2", "output_layer_norm"
    else:
        stack = "encoder.layer"
        projections = ("attention.self.query", "attention.self.key", "attention.self.value")
        projection, attention_norm = "attention.output.dense", "attention.output.LayerNorm"
        expand, contract, output_norm = "intermediate.dense", "output.dense", "output.LayerNorm"
    # A [1, length] mask broadcasts over heads and query positions.
    bias = affine("attention_mask", 10000.0, -10000.0)
    for i in range(raw["num_hidden_layers"]):
        progress(f"Building {title} encoder layer {i + 1} of {raw['num_hidden_layers']}")
        base = f"{stack}.{i}."
        q, k, v = (split_heads(linear(x, base + path)) for path in projections)
        scores = emit("matmul", q, k, params=_field(2, 1))  # transpose key
        masked = emit("add", affine(scores, 1.0 / math.sqrt(head_size)), bias)
        probs = emit("softmax", masked, params=_field(1, 3))
        context = emit("matmul", probs, v)
        merged = emit("transpose", context, params=_dims(0, 2, 1, 3))
        context = emit("reshape", merged, params=_dims(1, length, hidden))
        attention = linear(context, base + projection)
        x = norm(emit("add", x, attention), base + attention_norm)
        feed = emit("gelu", linear(x, base + expand, output=inner))
        residual = linear(feed, base + contract, width=inner)
        x = norm(emit("add", x, residual), base + output_norm)

    if classes:
        progress(f"Building the {title} classification head")
        # All three classify the first token. ActivationParams 30 = tanh, 10 = ReLU.
        pooler, activation, head = {
            "bert": ("pooler.dense", 30, "classifier"),
            "distilbert": ("pre_classifier", 10, "classifier"),
            "roberta": ("classifier.dense", 30, "classifier.out_proj"),
        }[family]
        sequence = emit("reshape", x, params=_dims(length, hidden))
        first = emit("gather", sequence, constant([0]))
        pooled = emit("activation", linear(first, pooler), params=_field(activation, b""))
        linear(pooled, head, output=classes, name="logits")
        return graph.layers

    mask = emit("reshape", "attention_mask", params=_dims(1, length, 1))
    total = emit("sum", emit("multiply", x, mask), params=_dims(1))
    count = emit("sum", "attention_mask", params=_dims(1) + _field(2, 1))
    mean = emit("divide", total, emit("max", count, constant([1.0])))
    magnitude = emit("l2", mean, params=_dims(1) + _field(2, 1))
    emit("divide", mean, emit("max", magnitude, constant([1e-6])), name="embedding")
    return graph.layers


def convert(
    snapshot: Path, dest: Path, task: str, length: int, progress: Callable[[str], None]
) -> dict:
    """Write a standard Core ML neural network in a fresh staging directory."""
    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    raw = validate_config(raw, task, length)
    weights = snapshot / "model.safetensors"
    if not weights.is_file():
        raise ValueError("Direct export needs one model.safetensors file.")
    from safetensors import safe_open

    labels = raw.get("id2label") or {}
    classes = (len(labels) or raw.get("num_labels", 2)) if task == "classification" else 0
    with safe_open(weights, framework="numpy") as source:
        layers = _network(raw, source, length, progress, classes)
    progress("Saving the Core ML neural network")
    _package(dest, layers, length, "logits" if classes else "embedding", classes or raw["hidden_size"])
    return {"labels": [labels.get(str(i), f"LABEL_{i}") for i in range(classes)]}
