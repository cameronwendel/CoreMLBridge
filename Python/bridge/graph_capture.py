"""Capture tiny torch modules into bridge.graph ComputationalGraph dicts.

Comparison slice (Agent 02, torch 2.5.1 / coremltools 9.0 in the shared
venv): FX, torch.export, TorchScript, ONNX and Core ML MIL (via
``ct.convert(..., convert_to="mlprogram", skip_model_load=True)`` --
in-memory only, nothing is saved) are each normalized into the same
schema.  Observed behaviour on the synthetic fixtures:

- ``torch.export`` carries symbolic shapes (``SymInt``) end to end, so
  dynamic dims are recovered exactly; params arrive as placeholders
  that map back to ``state_dict`` names.
- FX shape information comes from ``ShapeProp`` on a concrete example;
  a second example with a different size lets dims that *change* be
  marked ``dynamic`` instead of guessing.
- TorchScript tracing bakes data-dependent branches and exposes no
  intermediate shapes, so interior tensor nodes are ``shape: null``
  and only inputs/outputs carry concrete shapes.
- ONNX capture needs the ``onnx`` (legacy) or ``onnxscript`` (dynamo)
  package, neither of which is installed in the shared venv and no
  installs are permitted in this slice: ``capture_onnx`` therefore
  fails with a structured ``CaptureError(phase="dependency")`` there.
  ``graph_from_onnx_proto`` still implements the normalization for any
  proto-like object when a caller supplies one.
- Core ML MIL specs expose per-op tensor types; a ``RangeDim`` input
  arrives as an ``unknown`` dimension kind, so dynamic inputs are
  recorded via ``dynamic_input_dims`` (bounds are not in the spec).

No capture function branches on a model/repository/architecture name:
component attribution uses only graph metadata (module stack, node
names, caller-supplied maps).  All failures raise
``bridge.graph.CaptureError``.
"""
import copy
import io

from .graph import (CaptureError, build_graph, dynamic_dim, fixed_dim,
                    normalize_shape, unknown_dim)

_TORCH_TO_NP = {
    "float32": "float32", "float16": "float16", "bfloat16": "float16",
    "int64": "int64", "int32": "int32", "int16": "int16", "int8": "int8",
    "uint8": "uint8", "bool": "bool",
}
_MIL_DTYPES = {0: "unused", 1: "bool", 2: "string", 10: "float16",
               11: "float32", 12: "float64", 13: "bfloat16", 21: "int8",
               22: "int16", 23: "int32", 24: "int64", 31: "uint8"}
_ONNX_DTYPES = {1: "float32", 2: "uint8", 3: "int8", 4: "uint16",
                5: "int16", 6: "int32", 7: "int64", 8: "string",
                9: "bool", 10: "float16", 11: "double"}


def _module_type(module):
    return type(module).__name__ if module is not None else None


def _dtype_name(download):
    if download is None:
        return None
    return str(download).replace("torch.", "")


def _target_name(target):
    if isinstance(target, str):
        return target
    for attr in ("__qualname__", "__name__"):
        name = getattr(target, attr, None)
        if name:
            return name
    return str(target)


def _split_args(args, kwargs):
    if isinstance(args, dict):
        merged = dict(args)
        merged.update(kwargs or {})
        return (), merged
    return tuple(args or ()), dict(kwargs or {})


def _tensor_flat(value, out):
    if isinstance(value, dict):
        for item in value.values():
            _tensor_flat(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _tensor_flat(item, out)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        out.append(value)
    return out


def _state_from_module(module):
    state = []
    named = {}
    for getter, kind in ((getattr(module, "named_parameters", None), "parameter"),
                         (getattr(module, "named_buffers", None), "buffer")):
        if getter is None:
            continue
        try:
            for name, tensor in getter():
                if tensor is not None and name not in named:
                    named[name] = True
                    state.append({"name": name, "kind": kind,
                                  "dtype": _dtype_name(getattr(tensor, "dtype", None)),
                                  "shape": [int(s) for s in tensor.shape],
                                  "component": name.split(".")[0] if kind == "buffer" else None})
        except Exception:
            continue
    # Parameter components are set by capture layers with better metadata;
    # buffers keep their owning-prefix component, parameters stay neutral.
    return state


def _dynamic_hints(dynamic_input_dims):
    names = []
    for spec in (dynamic_input_dims or {}).values():
        names.extend(spec.values())
    return names[0] if len(names) == 1 else None


def _compare_dims(base, alt, hint):
    if base is None or alt is None or len(base) != len(alt):
        return [unknown_dim() for _ in (base or [])] or None
    dims = []
    for index, (left, right) in enumerate(zip(base, alt)):
        if left == right:
            dims.append(fixed_dim(int(left)))
        else:
            dims.append(dynamic_dim(hint or f"dim{index}"))
    return dims


def _concrete_dims(shape, input_name=None, dynamic_input_dims=None):
    if shape is None:
        return None
    spec = (dynamic_input_dims or {}).get(input_name or "", {})
    return [dynamic_dim(spec[axis]) if axis in spec else fixed_dim(int(size))
            for axis, size in enumerate(shape)]


def _collect_nodes(value, id_by_identity, out):
    # FX nodes are matched by the caller-supplied identity map (id(node)).
    if hasattr(value, "op") and hasattr(value, "target") and hasattr(value, "args"):
        nid = id_by_identity.get(id(value))
        if nid is not None:
            out.append(nid)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_nodes(item, id_by_identity, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_nodes(item, id_by_identity, out)


def _finish(method, module_type, builders):
    try:
        return build_graph(capture_method=method, **builders)
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError(method, "normalize", f"graph normalization failed: {exc}",
                           cause=exc, module_type=module_type) from exc


# ---- FX ------------------------------------------------------------------

def _shapeprop_shapes(gm, args, kwargs):
    from torch.fx.passes.shape_prop import ShapeProp
    ShapeProp(gm).propagate(*args, **kwargs)
    result = {}
    for node in gm.graph.nodes:
        meta = node.meta.get("tensor_meta")
        if meta is not None:
            result[node.name] = (tuple(int(s) for s in meta.shape), _dtype_name(meta.dtype))
    return result


def _fx_component(node, target_text):
    stack = node.meta.get("nn_module_stack") or {}
    paths = []
    for value in stack.values():
        path = value[0] if isinstance(value, (list, tuple)) and value else value
        if isinstance(path, str) and path:
            paths.append(path)
    if paths:
        longest = max(paths, key=len)
        return longest.split(".")[0]
    if node.op == "call_module" and target_text:
        return target_text.split(".")[0]
    return "root"


def capture_fx(module, args=(), kwargs=None, *, alt_args=None, alt_kwargs=None,
               dynamic_input_dims=None):
    """FX symbolic trace + ShapeProp shapes. ``alt_args`` replays a second
    concrete example so dims that change become ``dynamic`` (named by the
    single caller-declared dynamic input dim when there is exactly one)."""
    args, kwargs = _split_args(args, kwargs)
    alt_args, alt_kwargs = (_split_args(alt_args, alt_kwargs) if alt_args is not None
                            else (None, None))
    module_type = _module_type(module)
    try:
        import torch
        module.eval()
        gm = torch.fx.symbolic_trace(module)
    except Exception as exc:
        raise CaptureError("fx", "trace", f"FX symbolic trace failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    try:
        shapes = _shapeprop_shapes(gm, args, kwargs)
        alt_shapes = (_shapeprop_shapes(copy.deepcopy(gm), alt_args, alt_kwargs)
                      if alt_args is not None else None)
    except Exception as exc:
        raise CaptureError("fx", "shape_propagation", f"FX ShapeProp failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    hint = _dynamic_hints(dynamic_input_dims)
    id_by_identity, nodes, inputs, outputs, unsupported = {}, [], [], [], []
    output_node = None
    for index, fnode in enumerate(gm.graph.nodes):
        nid = f"n{index}"
        id_by_identity[id(fnode)] = nid
        node_inputs = []
        _collect_nodes(fnode.args, id_by_identity, node_inputs)
        _collect_nodes(fnode.kwargs, id_by_identity, node_inputs)
        base = shapes.get(fnode.name)
        alt = alt_shapes.get(fnode.name) if alt_shapes else None
        if fnode.op == "placeholder" and alt is None and base is not None:
            shape = _concrete_dims(base[0], str(fnode.target), dynamic_input_dims)
        elif alt is not None and base is not None:
            shape = _compare_dims(base[0], alt[0], hint)
        elif base is not None:
            shape = _concrete_dims(base[0])
        else:
            shape = None
        attrs = {}
        if fnode.op in ("placeholder", "call_module", "get_attr"):
            attrs["target"] = str(fnode.target)
        elif fnode.op == "call_function":
            attrs["target"] = _target_name(fnode.target)
        elif fnode.op == "call_method":
            attrs["target"] = str(fnode.target)
        if fnode.op == "call_module":
            try:
                attrs["moduleType"] = type(gm.get_submodule(str(fnode.target))).__name__
            except Exception:
                pass
        node = {"id": nid, "op": fnode.op, "inputs": node_inputs, "attrs": attrs,
                "dtype": base[1] if base else None, "shape": shape,
                "component": _fx_component(fnode, attrs.get("target"))}
        nodes.append(node)
        if fnode.op == "placeholder":
            inputs.append({"name": str(fnode.target), "nodeId": nid})
        if fnode.op == "output":
            output_node = node
            outputs = [{"name": "output" if len(node_inputs) == 1 else f"output{i}",
                        "nodeId": source} for i, source in enumerate(node_inputs)]
        target_text = attrs.get("target", "")
        if fnode.op in ("getattr", "getitem") or target_text in ("getattr", "getitem") \
                or target_text.endswith("getitem") or "nonzero" in target_text \
                or target_text in ("item", "_item"):
            unsupported.append({"op": attrs.get("target") or fnode.op, "nodeId": nid,
                                "reason": "python_or_data_dependent_access_not_portable"})
    return _finish("fx", module_type, {
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "state": _state_from_module(module), "unsupported_ops": unsupported})


# ---- torch.export ---------------------------------------------------------

def _export_component(node, state_name=None):
    stack = node.meta.get("nn_module_stack") or {}
    paths = []
    for key, value in stack.items():
        path = value[0] if isinstance(value, (list, tuple)) and value else value
        if isinstance(path, str) and path:
            paths.append(path)
    if paths:
        return max(paths, key=len).split(".")[0]
    if state_name:
        return state_name.split(".")[0]
    return "root"


def _fake_dims(shape, symbol_names, bounds):
    dims, used = [], {}
    for dim in shape or ():
        if isinstance(dim, int) and not isinstance(dim, bool):
            dims.append(fixed_dim(dim))
        else:
            text = str(dim)
            name = (symbol_names or {}).get(text, text)
            dims.append(dynamic_dim(name))
            if text in bounds:
                used[name] = bounds[text]
    return dims, used


def capture_export(module, args=(), kwargs=None, *, dynamic_shapes=None,
                   dynamic_dim_names=None):
    """torch.export capture; symbolic dims (``s0`` ...) become ``dynamic``
    dims, renamed via ``dynamic_dim_names`` when the caller knows the
    symbol-to-name mapping (export itself does not preserve Dim names)."""
    args, kwargs = _split_args(args, kwargs)
    module_type = _module_type(module)
    try:
        from torch.export import export as export_fn
        module.eval()
        ep = export_fn(module, args, kwargs, dynamic_shapes=dynamic_shapes)
    except Exception as exc:
        raise CaptureError("torch.export", "trace", f"torch.export failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    gm = ep.graph_module
    param_names = {name for name, _ in module.named_parameters()} \
        if hasattr(module, "named_parameters") else set()
    buffer_names = {name for name, _ in module.named_buffers()} \
        if hasattr(module, "named_buffers") else set()
    bounds = {}
    for sym, constraint in (ep.range_constraints or {}).items():
        lower = getattr(constraint, "lower", None)
        upper = getattr(constraint, "upper", None)
        bounds[str(sym)] = [lower, upper]
    placeholder_state = {}
    placeholder_names = {str(n.target) for n in gm.graph.nodes if n.op == "placeholder"}
    for key in ep.state_dict:
        candidate = "p_" + key.replace(".", "_")
        if candidate in placeholder_names:
            placeholder_state[candidate] = key
    id_by_identity, nodes, inputs, outputs, unsupported = {}, [], [], [], []
    for index, fnode in enumerate(gm.graph.nodes):
        nid = f"n{index}"
        id_by_identity[id(fnode)] = nid
        node_inputs = []
        _collect_nodes(fnode.args, id_by_identity, node_inputs)
        _collect_nodes(fnode.kwargs, id_by_identity, node_inputs)
        value = fnode.meta.get("val")
        attrs = {}
        state_name = placeholder_state.get(str(fnode.target)) if fnode.op == "placeholder" else None
        if fnode.op == "placeholder":
            attrs["name"] = str(fnode.target)
        if state_name:
            attrs["stateName"] = state_name
        if fnode.op in ("call_function", "call_method", "call_module"):
            attrs["target"] = _target_name(fnode.target)
        shape, dtype = None, None
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            shape, used = _fake_dims(value.shape, dynamic_dim_names, bounds)
            if used:
                attrs["dynamicBounds"] = used
            dtype = _dtype_name(value.dtype)
        elif value is not None:
            attrs["sympyValue"] = str(value)
        node = {"id": nid, "op": fnode.op, "inputs": node_inputs, "attrs": attrs,
                "dtype": dtype, "shape": shape,
                "component": _export_component(fnode, state_name)}
        nodes.append(node)
        if fnode.op == "placeholder" and not state_name:
            inputs.append({"name": str(fnode.target), "nodeId": nid})
        if fnode.op == "output":
            outputs = [{"name": "output" if len(node_inputs) == 1 else f"output{i}",
                        "nodeId": source} for i, source in enumerate(node_inputs)]
        target_text = attrs.get("target", "")
        if any(pat in target_text for pat in ("nonzero", "_local_scalar_dense", "aten.item")):
            unsupported.append({"op": target_text, "nodeId": nid,
                                "reason": "data_dependent_scalar_or_shape"})
    state = []
    for name, tensor in ep.state_dict.items():
        shape, _ = _fake_dims(getattr(tensor, "shape", ()), dynamic_dim_names, bounds)
        state.append({"name": name,
                      "kind": "parameter" if name in param_names else
                              "buffer" if name in buffer_names else "unknown",
                      "dtype": _dtype_name(getattr(tensor, "dtype", None)),
                      "shape": shape, "component": None})
    return _finish("torch.export", module_type, {
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "state": state, "unsupported_ops": unsupported})


# ---- TorchScript ----------------------------------------------------------

def _ts_is_self(value):
    text = str(value.type())
    return text.startswith("__torch__") or value.debugName().startswith("self")


def capture_torchscript(module, args=(), kwargs=None, *, alt_args=None,
                        dynamic_input_dims=None):
    """TorchScript trace. Interior shapes are null (the traced graph does
    not carry them); inputs get example shapes and outputs are compared
    against ``alt_args`` when supplied, otherwise the example output."""
    args, kwargs = _split_args(args, kwargs)
    alt_args, _ = (_split_args(alt_args, None) if alt_args is not None else (None, None))
    module_type = _module_type(module)
    try:
        import torch
        module.eval()
        with torch.no_grad():
            traced = torch.jit.trace(module, args + tuple(kwargs.values()),
                                       check_trace=False) if kwargs else \
                torch.jit.trace(module, args, check_trace=False)
    except Exception as exc:
        raise CaptureError("torchscript", "trace", f"TorchScript trace failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    return graph_from_torchscript(traced, args, alt_args=alt_args,
                                  dynamic_input_dims=dynamic_input_dims,
                                  module_type=module_type)


def graph_from_torchscript(traced, args=(), *, alt_args=None,
                           dynamic_input_dims=None, module_type=None):
    """Normalize the actual TorchScript module supplied to Core ML conversion.

    No retracing occurs. Inlining exposes the operations of nested modules;
    shape metadata is limited to supplied examples and observed outputs.
    """
    args, _ = _split_args(args, None)
    tensors = _tensor_flat(args, [])
    import torch
    with torch.no_grad():
        outputs_now = _tensor_flat(traced(*args), []) if args else []
        outputs_alt = _tensor_flat(traced(*alt_args), []) if alt_args is not None else None
    hint = _dynamic_hints(dynamic_input_dims)
    graph = traced.inlined_graph
    module_type = module_type or _module_type(traced)
    nodes, inputs, outputs, unsupported = [], [], [], []
    value_id = {}
    constant_values = {}

    def add(op, node_inputs, attrs, dtype=None, shape=None):
        nid = f"n{len(nodes)}"
        nodes.append({"id": nid, "op": op, "inputs": node_inputs, "attrs": attrs,
                      "dtype": dtype, "shape": shape, "component": "root"})
        return nid

    tensor_index = 0
    for value in graph.inputs():
        name = value.debugName()
        if _ts_is_self(value):
            nid = add("placeholder", [], {"name": name, "kind": "self"})
        else:
            tensor = tensors[tensor_index] if tensor_index < len(tensors) else None
            tensor_index += 1
            shape = _concrete_dims(tuple(tensor.shape), name, dynamic_input_dims) \
                if tensor is not None else None
            nid = add("placeholder", [], {"name": name, "kind": "input"},
                      _dtype_name(getattr(tensor, "dtype", None)), shape)
            inputs.append({"name": name, "nodeId": nid})
        value_id[value] = nid
    for tnode in graph.nodes():
        node_inputs = []
        for arg in tnode.inputs():
            source = value_id.get(arg)
            if source is not None:
                node_inputs.append(source)
            else:  # graph input not enumerated above (defensive): materialize it
                source = add("placeholder", [], {"name": arg.debugName(), "kind": "input"})
                value_id[arg] = source
                node_inputs.append(source)
        attrs = {}
        if tnode.kind() == "prim::Constant":
            try:
                attrs["value"] = tnode.output().toIValue()
            except Exception:
                pass
        outputs_of_node = list(tnode.outputs())
        if tnode.kind() == "prim::Constant" and len(outputs_of_node) == 1:
            try:
                constant_values[outputs_of_node[0]] = outputs_of_node[0].toIValue()
            except Exception:
                pass
        args_of_node = list(tnode.inputs())
        if tnode.kind() == "prim::ListConstruct" and all(v in constant_values for v in args_of_node):
            constant_values[outputs_of_node[0]] = [constant_values[v] for v in args_of_node]
        shape = None
        source = nodes[int(node_inputs[0][1:])] if node_inputs else None
        source_shape = source.get("shape") if source else None
        if tnode.kind() == "aten::permute" and len(args_of_node) > 1:
            dims = constant_values.get(args_of_node[1])
            if isinstance(dims, list) and all(type(d) is int for d in dims):
                attrs["dims"] = dims
                rank = len(dims)
                order = [d + rank if d < 0 else d for d in dims]
                if source_shape is not None and len(source_shape) == rank and sorted(order) == list(range(rank)):
                    shape = [source_shape[d] for d in order]
        if tnode.kind() == "aten::transpose" and len(args_of_node) > 2:
            d0, d1 = (constant_values.get(v) for v in args_of_node[1:3])
            if type(d0) is int and type(d1) is int:
                attrs.update(dim0=d0, dim1=d1)
                if source_shape and -len(source_shape) <= d0 < len(source_shape) and -len(source_shape) <= d1 < len(source_shape):
                    shape = list(source_shape)
                    a, b = d0 % len(shape), d1 % len(shape)
                    shape[a], shape[b] = shape[b], shape[a]
        nid = add(tnode.kind(), node_inputs, attrs,
                  dtype=source.get("dtype") if shape is not None else None, shape=shape)
        for produced in outputs_of_node:
            value_id[produced] = nid
        if tnode.kind() in ("prim::If", "prim::Loop") or "nonzero" in tnode.kind() \
                or tnode.kind().endswith("::item"):
            unsupported.append({"op": tnode.kind(), "nodeId": nid,
                                "reason": "control_flow_or_data_dependent_op"})
    for position, value in enumerate(graph.outputs()):
        nid = value_id.get(value)
        if nid is None:
            continue
        node = next(item for item in nodes if item["id"] == nid)
        tensor = outputs_now[position] if position < len(outputs_now) else None
        if tensor is not None:
            node["dtype"] = _dtype_name(tensor.dtype)
            if outputs_alt is not None and position < len(outputs_alt):
                node["shape"] = _compare_dims(tuple(tensor.shape),
                                              tuple(outputs_alt[position].shape), hint)
            else:
                node["shape"] = _concrete_dims(tuple(tensor.shape))
        outputs.append({"name": "output" if len(outputs_now) == 1 else f"output{position}",
                        "nodeId": nid})
    return _finish("torchscript", module_type, {
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "state": _state_from_module(traced), "unsupported_ops": unsupported})


# ---- ONNX -----------------------------------------------------------------

def _onnx_shape(value_info):
    tensor_type = getattr(value_info, "type", None)
    tensor_type = getattr(tensor_type, "tensor_type", None)
    if tensor_type is None:
        return None, None
    dims = []
    shape = getattr(tensor_type, "shape", None)
    for dim in getattr(shape, "dim", []) if shape is not None else []:
        if getattr(dim, "dim_value", 0):
            dims.append(fixed_dim(int(dim.dim_value)))
        elif getattr(dim, "dim_param", ""):
            dims.append(dynamic_dim(str(dim.dim_param)))
        else:
            dims.append(unknown_dim())
    dtype = _ONNX_DTYPES.get(getattr(tensor_type, "elem_type", 0))
    return dims or None, dtype


def graph_from_onnx_proto(proto):
    """Normalize any ONNX ModelProto-shaped object (duck-typed graph with
    ``node``/``input``/``output``/``initializer``/``value_info``)."""
    graph = proto.graph
    shapes = {}
    for holder in (getattr(graph, "input", []), getattr(graph, "output", []),
                   getattr(graph, "value_info", [])):
        for info in holder:
            shapes[info.name] = _onnx_shape(info)
    initializers = {item.name: item for item in getattr(graph, "initializer", [])}
    nodes, inputs, outputs, unsupported = [], [], [], []
    value_id = {}

    def add(op, node_inputs, attrs, dtype=None, shape=None, component="root", name=None):
        nid = f"n{len(nodes)}"
        nodes.append({"id": nid, "op": op, "inputs": node_inputs, "attrs": attrs,
                      "dtype": dtype, "shape": shape, "component": component})
        if name:
            value_id[name] = nid
        return nid

    state = []
    for name, item in initializers.items():
        dims = []
        for size in getattr(item, "dims", []):
            dims.append(fixed_dim(int(size)))
        state.append({"name": name, "kind": "initializer",
                      "dtype": _ONNX_DTYPES.get(getattr(item, "data_type", 0)),
                      "shape": dims or None, "component": None})
        add("initializer", [], {"stateName": name}, state[-1]["dtype"], dims or None,
            name=name)
    for info in getattr(graph, "input", []):
        if info.name in initializers:
            continue
        dims, dtype = shapes.get(info.name, (None, None))
        nid = add("placeholder", [], {"name": info.name}, dtype, dims, name=info.name)
        inputs.append({"name": info.name, "nodeId": nid})
    for onode in getattr(graph, "node", []):
        node_inputs = [value_id[src] for src in onode.input if src in value_id]
        attrs = {"name": getattr(onode, "name", ""),
                 "domain": getattr(onode, "domain", "") or "",
                 "target": getattr(onode, "op_type", "")}
        for attr in getattr(onode, "attribute", []) or []:
            attrs[str(attr.name)] = {"ints": [int(v) for v in getattr(attr, "ints", [])],
                                     "i": getattr(attr, "i", None),
                                     "f": getattr(attr, "f", None),
                                     "s": _onnx_bytes_text(getattr(attr, "s", b""))}
        first_output = onode.output[0] if onode.output else None
        dims, dtype = shapes.get(first_output, (None, None))
        component = str(attrs["name"]).split("/")[0] if "/" in str(attrs["name"]) else "root"
        add(getattr(onode, "op_type", "unknown"), node_inputs, attrs, dtype, dims,
            component=component, name=first_output)
        for extra in list(onode.output)[1:]:
            value_id[extra] = nodes[-1]["id"]
        if getattr(onode, "op_type", "") in ("NonZero", "If", "Loop"):
            unsupported.append({"op": onode.op_type, "nodeId": nodes[-1]["id"],
                                "reason": "control_flow_or_data_dependent_op"})
    for info in getattr(graph, "output", []):
        if info.name in value_id:
            dims, dtype = shapes.get(info.name, (None, None))
            outputs.append({"name": info.name, "nodeId": value_id[info.name],
                            "dtype": dtype, "shape": dims})
    return _finish("onnx", _module_type(proto), {
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "state": state, "unsupported_ops": unsupported})


def _onnx_bytes_text(raw):
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return raw


def capture_onnx(module, args=(), kwargs=None, *, input_names=None,
                 output_names=None, dynamic_axes=None, opset_version=18):
    """ONNX capture via ``torch.onnx.export`` (legacy exporter).  Raises a
    structured dependency CaptureError when the ``onnx`` package is absent
    (the shared-venv situation in this slice), instead of leaking it."""
    args, kwargs = _split_args(args, kwargs)
    module_type = _module_type(module)
    try:
        import torch
    except Exception as exc:
        raise CaptureError("onnx", "dependency", f"torch unavailable: {exc}",
                           cause=exc, module_type=module_type) from exc
    try:
        import onnx  # noqa: F401
    except Exception as exc:
        raise CaptureError("onnx", "dependency",
                           "ONNX capture unavailable: the 'onnx' package is not "
                           "installed in the shared venv (no installs permitted)",
                           cause=exc, module_type=module_type) from exc
    names = list(input_names or [f"input{i}" for i in range(len(args))])
    try:
        buffer = io.BytesIO()
        module.eval()
        with torch.no_grad():
            torch.onnx.export(module, args, buffer, input_names=names,
                              output_names=list(output_names or ["output"]),
                              dynamic_axes=dynamic_axes, opset_version=opset_version,
                              dynamo=False)
        proto = onnx.load_model(io.BytesIO(buffer.getvalue()))
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError("onnx", "trace", f"ONNX export failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    return graph_from_onnx_proto(proto)


# ---- Core ML MIL ----------------------------------------------------------

def _mil_repeated(tensor, field):
    attr = getattr(tensor, field, None)
    if attr is None:
        return []
    values = getattr(attr, "values", attr)
    try:
        return list(values)
    except TypeError:
        return [values]


def _mil_immediate(value):
    try:
        immediate = value.immediateValue
    except Exception:
        return None
    tensor = getattr(immediate, "tensor", None)
    if tensor is None:
        return None
    floats = [float(v) for v in _mil_repeated(tensor, "floats")]
    ints = [int(v) for v in _mil_repeated(tensor, "ints")]
    strings = [str(v) for v in _mil_repeated(tensor, "strings")]
    bools = [bool(v) for v in _mil_repeated(tensor, "bools")]
    if floats:
        return {"floats": floats[:16], "count": len(floats)}
    if ints:
        return {"ints": ints[:16], "count": len(ints)}
    if strings:
        return {"strings": strings[:4]}
    if bools:
        return {"bools": bools}
    return {"tensorShape": [int(d.constant.size) if d.HasField("constant") else None
                            for d in getattr(tensor, "dimensions", [])]}


def _mil_dims(tensor_type, input_name=None, axis_hint=0, dynamic_input_dims=None):
    dims = []
    for axis, dim in enumerate(getattr(tensor_type, "dimensions", [])):
        fields = {field.name: sub for field, sub in dim.ListFields()}
        if "constant" in fields:
            dims.append(fixed_dim(int(fields["constant"].size)))
        elif "rangedDim" in fields or "ranged_dim" in fields:
            key = "rangedDim" if "rangedDim" in fields else "ranged_dim"
            ranged = fields[key]
            name = f"{input_name}.dim{axis}" if input_name else f"dim{axis}"
            dims.append(dynamic_dim(name))
        else:
            spec = (dynamic_input_dims or {}).get(input_name or "", {})
            dims.append(dynamic_dim(spec[axis]) if axis in spec else unknown_dim())
    return dims or None


def _mil_dtype(tensor_type):
    return _MIL_DTYPES.get(int(getattr(tensor_type, "dataType", 0)))


def _mil_graph_from_spec(spec, module, module_type, output_name, dynamic_input_dims):
    functions = list(spec.mlProgram.functions.values())
    if not functions:
        raise CaptureError("coreml-mil", "normalize", "MIL spec has no functions",
                           module_type=module_type)
    function = functions[0]
    nodes, inputs, outputs, unsupported = [], [], [], []
    value_id = {}

    def add(op, node_inputs, attrs, dtype=None, shape=None, name=None):
        nid = f"n{len(nodes)}"
        nodes.append({"id": nid, "op": op, "inputs": node_inputs, "attrs": attrs,
                      "dtype": dtype, "shape": shape, "component": "root"})
        if name:
            value_id[name] = nid
        return nid

    for finput in function.inputs:
        dims = _mil_dims(finput.type.tensorType, finput.name,
                         dynamic_input_dims=dynamic_input_dims)
        nid = add("placeholder", [], {"name": finput.name},
                  _mil_dtype(finput.type.tensorType), dims, name=finput.name)
        inputs.append({"name": finput.name, "nodeId": nid})
    for block_name, block in function.block_specializations.items():
        for op in block.operations:
            node_inputs, attrs = [], {}
            if len(function.block_specializations) > 1:
                attrs["block"] = str(block_name)
            for key, value in op.inputs.items():
                ref = getattr(value, "name", "") or ""
                if ref and ref in value_id:
                    node_inputs.append(value_id[ref])
                else:
                    immediate = _mil_immediate(value)
                    if immediate is not None:
                        attrs[key] = immediate
            for key, value in op.attributes.items():
                if key == "name":
                    continue
                immediate = _mil_immediate(value)
                if immediate is not None:
                    attrs[key] = immediate
            dtype, dims = None, None
            if op.outputs:
                tensor_type = op.outputs[0].type.tensorType
                dtype = _mil_dtype(tensor_type)
                dims = _mil_dims(tensor_type)
            if op.type == "const" and "val" in op.attributes:
                attrs["constValue"] = _mil_immediate(op.attributes["val"])
            nid = add(op.type, node_inputs, attrs, dtype, dims,
                      name=op.outputs[0].name if op.outputs else None)
            for extra in list(op.outputs)[1:]:
                value_id[extra.name] = nid
            if getattr(op, "blocks", None):
                unsupported.append({"op": op.type, "nodeId": nid,
                                    "reason": "nested_blocks_not_normalized"})
    produced = set()
    for node in nodes:
        produced.update(node["inputs"])
    for node in reversed(nodes):
        if node["op"] != "placeholder" and node["id"] not in produced:
            outputs.append({"name": output_name, "nodeId": node["id"]})
            break
    return _finish("coreml-mil", module_type, {
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "state": _state_from_module(module), "unsupported_ops": unsupported})


def capture_coreml_mil(module, args=(), kwargs=None, *, input_names=None,
                       output_name="output", dynamic_input_dims=None,
                       compute_precision="float32"):
    """Core ML MIL capture: trace, convert in memory to an mlprogram spec
    (``skip_model_load=True``, nothing saved), then normalize MIL ops."""
    args, kwargs = _split_args(args, kwargs)
    if kwargs:
        raise CaptureError("coreml-mil", "validate",
                           "MIL capture accepts positional tensor args only",
                           module_type=_module_type(module))
    module_type = _module_type(module)
    try:
        import torch
        import coremltools as ct
        import numpy as np
        module.eval()
        with torch.no_grad():
            traced = torch.jit.trace(module, args, check_trace=False)
    except Exception as exc:
        raise CaptureError("coreml-mil", "trace", f"MIL pre-trace failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    names = list(input_names or [f"input{i}" for i in range(len(args))])
    tensor_types = []
    for name, tensor in zip(names, args):
        np_dtype = getattr(np, _TORCH_TO_NP.get(_dtype_name(tensor.dtype), "float32"))
        shape = tuple(int(s) for s in tensor.shape)
        ranged = (dynamic_input_dims or {}).get(name, {})
        ct_shape = tuple(ct.RangeDim(1, max(1, int(shape[axis]))) if axis in ranged else int(size)
                         for axis, size in enumerate(shape))
        tensor_types.append(ct.TensorType(name=name, shape=ct_shape, dtype=np_dtype))
    try:
        precision = ct.precision.FLOAT16 if compute_precision == "float16" else ct.precision.FLOAT32
        mlmodel = ct.convert(traced, source="pytorch", convert_to="mlprogram",
                             inputs=tensor_types,
                             outputs=[ct.TensorType(name=output_name, dtype=np.float32)],
                             compute_precision=precision,
                             minimum_deployment_target=ct.target.macOS14,
                             skip_model_load=True)
        spec = mlmodel.get_spec()
    except Exception as exc:
        raise CaptureError("coreml-mil", "convert", f"Core ML MIL conversion failed: {exc}",
                           cause=exc, module_type=module_type) from exc
    try:
        return _mil_graph_from_spec(spec, module, module_type, output_name, dynamic_input_dims)
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError("coreml-mil", "normalize", f"MIL normalization failed: {exc}",
                           cause=exc, module_type=module_type) from exc


# ---- dispatch --------------------------------------------------------------

_ALIASES = {"fx": "fx", "export": "torch.export", "torch.export": "torch.export",
            "torchscript": "torchscript", "torch.jit.trace": "torchscript",
            "onnx": "onnx", "coreml-mil": "coreml-mil", "mil": "coreml-mil",
            "coreml_mil": "coreml-mil"}

_DISPATCH = {"fx": capture_fx, "torch.export": capture_export,
             "torchscript": capture_torchscript, "onnx": capture_onnx,
             "coreml-mil": capture_coreml_mil}


def capture(module, args=(), kwargs=None, *, method="fx", **method_kwargs):
    """Capture ``module`` with one method (see MATCHING capture_* fn)."""
    canonical = _ALIASES.get(str(method).lower())
    if canonical is None:
        raise CaptureError(str(method), "validate",
                           f"unknown capture method {method!r}; expected one of {sorted(_DISPATCH)}",
                           module_type=_module_type(module))
    return _DISPATCH[canonical](module, args, kwargs, **method_kwargs)


def capture_any(module, args=(), kwargs=None, *,
                methods=("torch.export", "fx", "torchscript", "coreml-mil", "onnx"),
                method_kwargs=None):
    """Try methods in order; return ``(graph, attempts)`` where attempts is
    a list of structured per-method outcomes.  Raises one CaptureError
    aggregating every attempt when all methods fail."""
    attempts = []
    method_kwargs = method_kwargs or {}
    for method in methods:
        canonical = _ALIASES.get(str(method).lower(), str(method))
        fn = _DISPATCH.get(canonical)
        if fn is None:
            attempts.append({"method": str(method), "status": "failed",
                             "error": CaptureError(str(method), "validate",
                                                    "unknown method").to_dict()})
            continue
        extra = method_kwargs.get(canonical) or method_kwargs.get(method) or {}
        import inspect
        allowed = set(inspect.signature(fn).parameters)
        filtered = {key: value for key, value in extra.items() if key in allowed}
        try:
            graph = capture(module, args, kwargs, method=canonical, **filtered)
            attempts.append({"method": canonical, "status": "ok", "error": None})
            return graph, attempts
        except CaptureError as exc:
            attempts.append({"method": canonical, "status": "failed",
                             "error": exc.to_dict()})
    raise CaptureError("any", "capture", "all capture methods failed",
                       module_type=_module_type(module), attempts=attempts)
