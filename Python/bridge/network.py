"""Minimal Core ML neuralNetwork serialization for direct, data-only export.

Schema field numbers are from Apple's Model.proto, FeatureTypes.proto and
NeuralNetwork.proto at https://apple.github.io/coremltools/mlmodel/ .
"""

import json
import struct
import uuid
from pathlib import Path


_LAYERS = {
    "not_equal": 820, "cumsum": 1455, "unary": 220, "mean": 1280,
    "activation": 130, "gelu": 795, "max": 875, "add": 880, "divide": 890,
    "multiply": 900, "gather": 930, "softmax": 950, "transpose": 985,
    "matmul": 1045, "constant": 1070, "reshape": 1140,
    "l2": 1255, "sum": 1270, "layer_norm": 1350,
}


def _varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("Expected a nonnegative protobuf value.")
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(index: int, value) -> bytes:
    """The three protobuf wire types used here: varint, float32, bytes."""
    key = index << 3
    if isinstance(value, int):
        return _varint(key) + _varint(value)
    if isinstance(value, float):
        return _varint(key | 5) + struct.pack("<f", value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(key | 2) + _varint(len(value)) + value


def _dims(*shape: int) -> bytes:
    return _field(1, b"".join(map(_varint, shape)))


def _weights(index: int, tensor) -> bytes:
    return _field(index, _field(1, tensor.astype("<f4", copy=False).tobytes()))


def _feature(name: str, size: int, dtype: int) -> bytes:
    array = _dims(1, size) + _field(2, dtype)
    return _field(1, name) + _field(3, _field(5, array))


def _package(dest: Path, layers: list[bytes], length: int, output: str, width: int) -> None:
    package = dest / "Model.mlpackage"
    files = package / "Data" / "com.apple.CoreML"
    files.mkdir(parents=True)
    inputs = ("input_ids", "attention_mask")
    description = b"".join(_field(1, _feature(name, length, 131104)) for name in inputs)
    description += _field(10, _feature(output, width, 65568))
    mapping = _field(5, 1)  # EXACT_ARRAY_MAPPING
    graph_size = len(mapping) + sum(map(len, layers))
    if graph_size >= 2**31:
        raise ValueError("Model exceeds the protobuf size limit. Use the ML Program exporter.")
    # Stream the layers to avoid a second full copy of the network in memory.
    with (files / "Model.mlmodel").open("wb") as model:
        model.write(_field(1, 5) + _field(2, description))
        model.write(_varint((500 << 3) | 2) + _varint(graph_size))
        model.write(mapping)
        model.writelines(layers)
    root = str(uuid.uuid4()).upper()
    manifest = {
        "fileFormatVersion": "1.0.0",
        "rootModelIdentifier": root,
        "itemInfoEntries": {root: {
            "author": "com.apple.CoreML",
            "description": "CoreML Model Specification",
            "name": "Model.mlmodel",
            "path": "com.apple.CoreML/Model.mlmodel",
        }},
    }
    (package / "Manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class Graph:
    """Append layers in dependency order and return their output names."""

    def __init__(self):
        self.layers = []

    def emit(self, kind, *inputs, params=b"", name=None):
        output = name or f"{kind}_{len(self.layers)}"
        layer = _field(1, output) + b"".join(_field(2, item) for item in inputs)
        layer += _field(3, output) + _field(_LAYERS[kind], params)
        self.layers.append(_field(1, layer))
        return output

    def constant(self, value):
        import numpy as np

        array = np.asarray(value, dtype=np.float32)
        return self.emit("constant", params=_dims(*array.shape) + _weights(2, array))

    def affine(self, x, scale, offset=0.0):
        params = _field(1, float(scale)) + _field(2, float(offset))
        return self.emit("activation", x, params=_field(5, params))

    def linear(self, x, weight, bias=None, name=None):
        # In single-input mode Core ML expects an [out, in] weight matrix.
        output, width = weight.shape
        params = _field(5, width) + _field(6, output) + _field(7, int(bias is not None))
        params += _weights(8, weight)
        if bias is not None:
            params += _weights(9, bias)
        return self.emit("matmul", x, params=params, name=name)


def read_tensor(source, key, shape, model):
    import numpy as np

    info = source.get_slice(key)
    dtype = info.get_dtype()
    if tuple(info.get_shape()) != shape or dtype not in ("F16", "F32", "F64", "BF16"):
        raise ValueError(f"Expected floating-point weights of shape {shape} for {key}.")
    if dtype == "BF16":
        # Register the bfloat16 dtype used by safetensors' NumPy loader.
        import ml_dtypes  # noqa: F401
    values = source.get_tensor(key).astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {model} weight: {key}")
    return values
