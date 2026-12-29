"""Versioned JSON ComputationalGraph (schema 0.1) and its fingerprint.

This module is deliberately dependency-free (stdlib only, no torch import)
so every Agent 02 consumer -- planner (03), Neural Engine optimization
(04), quantization (07), adaptive scheduling (08), validation (10) -- can
read a captured graph without pulling a capture backend.

Schema (additive-only evolution within a major; see docs/INTERFACES.md):

    {
      "schemaVersion": "0.1",
      "capture": {"method": "fx" | "torch.export" | "torchscript"
                            | "onnx" | "coreml-mil"},
      "nodes": [{"id", "op", "inputs": [nodeId], "attrs": {},
                 "dtype": str | None, "shape": [dim] | None,
                 "component": str | None}],
      "edges": [{"from": nodeId, "to": nodeId, "inputIndex": int}],
      "inputs":  [{"name", "nodeId", "dtype", "shape"}],
      "outputs": [{"name", "nodeId", "dtype", "shape"}],
      "state": [{"name", "kind", "dtype", "shape", "component"}],
      "components": [{"id", "nodes": [nodeId], "inputs": [nodeId],
                      "outputs": [nodeId]}],
      "boundaries": [{"source": componentId, "target": componentId}],
      "unsupportedOps": [{"op", "nodeId", "reason"}],
      "fingerprint": "cgf1:<sha256 hex>"
    }

A shape dim is exactly one of {"fixed": int}, {"dynamic": name} or
{"unknown": true}.  The three states are distinct after a JSON round
trip: a concrete example size is never silently promoted to ``dynamic``
and a missing size is never silently promoted to a fixed value.

The fingerprint is the sha256 of the canonical JSON of the graph with
the ``fingerprint`` field removed (sorted keys, compact separators).
No timestamps, paths, memory addresses or weight values are stored in
a graph, so capturing the same module twice with the same method and
example inputs reproduces the same fingerprint.
"""
import copy
import hashlib
import json
import math

SCHEMA_VERSION = "0.1"
FINGERPRINT_PREFIX = "cgf1:"
METHODS = ("fx", "torch.export", "torchscript", "onnx", "coreml-mil")

_DTYPE_BYTES = {
    "bool": 1, "uint8": 1, "int8": 1, "float16": 2, "bfloat16": 2,
    "half": 2, "int16": 2, "short": 2, "float32": 4, "int32": 4,
    "int": 4, "long": 8, "int64": 8, "float64": 8, "double": 8,
    "qint8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1,
}


class CaptureError(Exception):
    """Structured capture failure (never a bare backend exception).

    Consumers (03 fallback logic, 10 compatibility denominators) read
    ``method``/``phase``/``reason`` instead of parsing backend messages.
    ``cause_type``/``cause_message`` retain the original backend error
    for diagnosis; neither is ever stored inside a successful graph.
    """

    def __init__(self, method, phase, reason, *, cause=None, module_type=None,
                 unsupported_ops=None, attempts=None):
        self.method = method
        self.phase = phase
        self.reason = str(reason)
        self.cause_type = type(cause).__name__ if cause is not None else None
        self.cause_message = str(cause)[:1000] if cause is not None else None
        self.module_type = module_type
        self.unsupported_ops = list(unsupported_ops or [])
        self.attempts = list(attempts or [])
        super().__init__(f"[{method}/{phase}] {self.reason}")

    def to_dict(self):
        return {
            "error": "CaptureError",
            "method": self.method,
            "phase": self.phase,
            "reason": self.reason,
            "causeType": self.cause_type,
            "causeMessage": self.cause_message,
            "moduleType": self.module_type,
            "unsupportedOps": self.unsupported_ops,
            "attempts": self.attempts,
        }


# ---- shape dims ---------------------------------------------------------

def fixed_dim(size):
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"fixed dim needs a non-negative int, got {size!r}")
    return {"fixed": size}


def dynamic_dim(name):
    if not isinstance(name, str) or not name:
        raise ValueError(f"dynamic dim needs a non-empty name, got {name!r}")
    return {"dynamic": name}


def unknown_dim():
    return {"unknown": True}


def is_dim(value):
    return (isinstance(value, dict) and len(value) == 1 and (
        "fixed" in value or "dynamic" in value or "unknown" in value))


def normalize_dim(value):
    """Accept int -> fixed, str -> dynamic(name), None -> unknown, dict as-is."""
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if value is None:
        return unknown_dim()
    if isinstance(value, str):
        return dynamic_dim(value)
    return fixed_dim(int(value))


def normalize_shape(shape):
    if shape is None:
        return None
    return [normalize_dim(dim) for dim in shape]


def dim_errors(dim, where):
    if not is_dim(dim):
        return [f"{where}: dim must be exactly one of "
                f"{{'fixed': int}} | {{'dynamic': name}} | {{'unknown': true}}, got {dim!r}"]
    if "fixed" in dim and (isinstance(dim["fixed"], bool)
                           or not isinstance(dim["fixed"], int) or dim["fixed"] < 0):
        return [f"{where}: fixed dim must be a non-negative int, got {dim['fixed']!r}"]
    if "dynamic" in dim and (not isinstance(dim["dynamic"], str) or not dim["dynamic"]):
        return [f"{where}: dynamic dim needs a non-empty name, got {dim['dynamic']!r}"]
    if "unknown" in dim and dim["unknown"] is not True:
        return [f"{where}: unknown dim must be true, got {dim['unknown']!r}"]
    return []


def shape_errors(shape, where):
    if shape is None:
        return []
    if not isinstance(shape, list):
        return [f"{where}: shape must be a list of dims or null"]
    errors = []
    for index, dim in enumerate(shape):
        errors.extend(dim_errors(dim, f"{where}[{index}]"))
    return errors


# ---- canonical JSON -----------------------------------------------------

def jsonable(value, _depth=0):
    """Deterministic JSON-safe rendering of a backend attr value.

    Tensors are rendered by shape/dtype only (never values), callables by
    qualified name (never ``repr``, which embeds memory addresses), and
    non-finite floats as strings, so fingerprints stay reproducible.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"float": str(value)}
    if _depth > 6:
        return {"truncated": type(value).__name__}
    if isinstance(value, dict):
        return {str(key): jsonable(item, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item, _depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(item, _depth + 1) for item in value), key=repr)
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None and hasattr(value, "numel"):
        return {"tensorShape": [int(size) for size in shape],
                "dtype": str(dtype).replace("torch.", "")}
    qualname = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    if callable(value) and qualname:
        return {"callable": qualname}
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    return {"value": str(value)}


def canonical_graph(graph):
    """Graph copy without volatile/derived fields, JSON-safe and sorted-ready."""
    stripped = copy.deepcopy(graph)
    stripped.pop("fingerprint", None)
    return jsonable(stripped)


def canonical_json(graph):
    return json.dumps(canonical_graph(graph), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True)


def fingerprint_graph(graph):
    digest = hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest()
    return FINGERPRINT_PREFIX + digest


# ---- building / validation ----------------------------------------------

def _component_groups(nodes):
    order, groups = [], {}
    for node in nodes:
        component = node.get("component")
        if component is None:
            continue
        if component not in groups:
            groups[component] = {"id": component, "nodes": [], "inputs": [], "outputs": []}
            order.append(component)
        groups[component]["nodes"].append(node["id"])
    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        group = groups.get(node.get("component"))
        if group is None:
            continue
        for source in node.get("inputs", []):
            if by_id.get(source, {}).get("component") != node.get("component"):
                if source not in group["inputs"]:
                    group["inputs"].append(source)
    for component in order:
        group = groups[component]
        node_ids = set(group["nodes"])
        consumed = set()
        for node in nodes:
            if node["id"] in node_ids:
                continue
            for source in node.get("inputs", []):
                if source in node_ids:
                    consumed.add(source)
        group["outputs"] = [node["id"] for node in nodes
                            if node["id"] in consumed]
        group["nodes"] = [node["id"] for node in nodes if node["id"] in node_ids]
    return [groups[component] for component in order]


def _boundaries(nodes, components):
    by_id = {node["id"]: node for node in nodes}
    seen = set()
    result = []
    for node in nodes:
        for source in node.get("inputs", []):
            source_component = by_id.get(source, {}).get("component")
            target_component = node.get("component")
            if (source_component and target_component
                    and source_component != target_component):
                key = (source_component, target_component)
                if key not in seen:
                    seen.add(key)
                    result.append({"source": key[0], "target": key[1]})
    return result


def _io_entries(spec, nodes):
    by_id = {node["id"]: node for node in nodes}
    entries = []
    for item in spec or []:
        if isinstance(item, str):
            item = {"nodeId": item}
        node = by_id.get(item.get("nodeId"), {})
        entries.append({
            "name": item.get("name") or node.get("attrs", {}).get("name") or item["nodeId"],
            "nodeId": item["nodeId"],
            "dtype": item.get("dtype", node.get("dtype")),
            "shape": normalize_shape(item["shape"]) if "shape" in item else node.get("shape"),
        })
    return entries


def build_graph(*, nodes, capture_method, inputs=None, outputs=None, state=None,
                components=None, boundaries=None, unsupported_ops=None):
    """Assemble, derive edges/components/boundaries, fingerprint, validate."""
    if capture_method not in METHODS:
        raise CaptureError(capture_method, "validate",
                           f"unknown capture method {capture_method!r}; expected one of {METHODS}")
    normalized = []
    for raw in nodes:
        node = {
            "id": raw["id"],
            "op": raw["op"],
            "inputs": list(raw.get("inputs", [])),
            "attrs": jsonable(raw.get("attrs", {}) or {}),
            "dtype": raw.get("dtype"),
            "shape": normalize_shape(raw.get("shape")),
            "component": raw.get("component"),
        }
        normalized.append(node)
    derived_components = components if components is not None else _component_groups(normalized)
    graph = {
        "schemaVersion": SCHEMA_VERSION,
        "capture": {"method": capture_method},
        "nodes": normalized,
        "edges": [{"from": source, "to": node["id"], "inputIndex": index}
                  for node in normalized
                  for index, source in enumerate(node["inputs"])],
        "inputs": _io_entries(inputs, normalized),
        "outputs": _io_entries(outputs, normalized),
        "state": [{"name": entry["name"], "kind": entry.get("kind", "unknown"),
                   "dtype": entry.get("dtype"),
                   "shape": normalize_shape(entry.get("shape")),
                   "component": entry.get("component")}
                  for entry in (state or [])],
        "components": derived_components,
        "boundaries": (boundaries if boundaries is not None
                       else _boundaries(normalized, derived_components)),
        "unsupportedOps": [{"op": entry["op"], "nodeId": entry.get("nodeId"),
                            "reason": entry.get("reason", "unsupported")}
                           for entry in (unsupported_ops or [])],
    }
    graph["fingerprint"] = fingerprint_graph(graph)
    errors = validate_graph(graph)
    if errors:
        raise ValueError("invalid ComputationalGraph: " + "; ".join(errors))
    return graph


def validate_graph(graph):
    errors = []
    if not isinstance(graph, dict):
        return ["graph must be a JSON object"]
    if graph.get("schemaVersion") != SCHEMA_VERSION:
        errors.append(f"schemaVersion must be {SCHEMA_VERSION!r}, got {graph.get('schemaVersion')!r}")
    method = (graph.get("capture") or {}).get("method")
    if method not in METHODS:
        errors.append(f"capture.method must be one of {METHODS}, got {method!r}")
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        errors.append("nodes must be a non-empty list")
        nodes = []
    ids = set()
    for index, node in enumerate(nodes):
        where = f"nodes[{index}]"
        if not isinstance(node, dict):
            errors.append(f"{where}: node must be an object")
            continue
        if not node.get("id"):
            errors.append(f"{where}: node needs an id")
        elif node["id"] in ids:
            errors.append(f"{where}: duplicate node id {node['id']!r}")
        ids.add(node.get("id"))
        if not node.get("op"):
            errors.append(f"{where}: node needs an op")
        for source in node.get("inputs", []):
            if source not in ids and source not in {n.get("id") for n in nodes}:
                errors.append(f"{where}: input {source!r} is not a node id")
        errors.extend(shape_errors(node.get("shape"), f"{where}.shape"))
    expected_edges = sum(len(node.get("inputs", [])) for node in nodes if isinstance(node, dict))
    if isinstance(graph.get("edges"), list) and len(graph["edges"]) != expected_edges:
        errors.append(f"edges count {len(graph['edges'])} != node inputs count {expected_edges}")
    for section in ("inputs", "outputs"):
        for index, entry in enumerate(graph.get(section, []) or []):
            where = f"{section}[{index}]"
            if entry.get("nodeId") not in ids:
                errors.append(f"{where}: nodeId {entry.get('nodeId')!r} is not a node id")
            errors.extend(shape_errors(entry.get("shape"), f"{where}.shape"))
    for index, entry in enumerate(graph.get("state", []) or []):
        errors.extend(shape_errors(entry.get("shape"), f"state[{index}].shape"))
    component_ids = set()
    for index, component in enumerate(graph.get("components", []) or []):
        component_ids.add(component.get("id"))
        for node_id in component.get("nodes", []):
            if node_id not in ids:
                errors.append(f"components[{index}]: unknown node {node_id!r}")
    for index, boundary in enumerate(graph.get("boundaries", []) or []):
        for key in ("source", "target"):
            if boundary.get(key) not in component_ids:
                errors.append(f"boundaries[{index}].{key} {boundary.get(key)!r} is not a component id")
    for index, entry in enumerate(graph.get("unsupportedOps", []) or []):
        if not entry.get("op") or not entry.get("reason"):
            errors.append(f"unsupportedOps[{index}]: needs op and reason")
    fingerprint = graph.get("fingerprint")
    if fingerprint is not None:
        if (not isinstance(fingerprint, str)
                or not fingerprint.startswith(FINGERPRINT_PREFIX)
                or len(fingerprint) != len(FINGERPRINT_PREFIX) + 64):
            errors.append(f"fingerprint must be {FINGERPRINT_PREFIX}<64 hex chars>")
    return errors


def dumps_graph(graph):
    errors = validate_graph(graph)
    if errors:
        raise ValueError("invalid ComputationalGraph: " + "; ".join(errors))
    return json.dumps(graph, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def loads_graph(text):
    graph = json.loads(text)
    if not isinstance(graph, dict) or graph.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError(f"expected ComputationalGraph schemaVersion {SCHEMA_VERSION!r}")
    errors = validate_graph(graph)
    if errors:
        raise ValueError("invalid ComputationalGraph: " + "; ".join(errors))
    return graph


# ---- wf2 proposal (additive to Swift wf1; needs Hermes/08 review) -------

def _log_bucket(value, max_exponent):
    if not value or value <= 0:
        return 0
    return min(max_exponent, int(value).bit_length()) / max_exponent


def _fixed_product(shape):
    if not shape:
        return None
    product = 1
    for dim in shape:
        if "fixed" not in dim:
            return None
        product *= dim["fixed"]
    return product


def workload_fingerprint_v2(graph):
    """Graph-derived, content-free workload features (``wf2`` proposal).

    Additive proposal only: it does NOT replace the Swift ``wf1`` key.
    Features are bucketed counts/sizes derived from graph structure
    (never names, paths, values or prompts), so identical normalized
    graphs yield identical keys on any machine.
    """
    nodes = graph.get("nodes", [])
    state = graph.get("state", [])
    param_bytes, param_bytes_known = 0, 1
    for entry in state:
        product = _fixed_product(entry.get("shape"))
        size = _DTYPE_BYTES.get(entry.get("dtype") or "")
        if product is None or size is None:
            param_bytes_known = 0
            continue
        param_bytes += product * size
    input_bytes, input_bytes_known = 0, 1
    for entry in graph.get("inputs", []):
        product = _fixed_product(entry.get("shape"))
        size = _DTYPE_BYTES.get(entry.get("dtype") or "")
        if product is None or size is None:
            input_bytes_known = 0
            continue
        input_bytes += product * size
    dynamic_dims = unknown_dims = 0
    max_rank = 0
    for node in nodes:
        shape = node.get("shape") or []
        max_rank = max(max_rank, len(shape))
        for dim in shape:
            dynamic_dims += "dynamic" in dim
            unknown_dims += "unknown" in dim
    features = {
        "nodeCountLog": _log_bucket(len(nodes), 20),
        "stateCountLog": _log_bucket(len(state), 20),
        "paramBytesLog": _log_bucket(param_bytes, 44) if param_bytes_known else 0,
        "paramBytesKnown": param_bytes_known,
        "inputBytesLog": _log_bucket(input_bytes, 32) if input_bytes_known else 0,
        "inputBytesKnown": input_bytes_known,
        "dynamicDimCountLog": _log_bucket(dynamic_dims, 12),
        "unknownDimCountLog": _log_bucket(unknown_dims, 12),
        "maxRankLog": _log_bucket(max_rank, 8),
        "componentCountLog": _log_bucket(len(graph.get("components", [])), 8),
        "unsupportedCountLog": _log_bucket(len(graph.get("unsupportedOps", [])), 12),
        "opDiversityLog": _log_bucket(len({node.get("op") for node in nodes}), 12),
    }
    key = "wf2:" + ".".join(
        str(int(round(features[name] * 10000))) for name in sorted(features))
    return {"key": key, "features": features, "status": "proposal",
            "schemaVersion": SCHEMA_VERSION}
