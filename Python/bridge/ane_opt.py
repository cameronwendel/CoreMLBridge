"""Pattern-based ANE-oriented graph transforms over ComputationalGraph 0.1.

Agent 04 slice. Pure functions only: every transform deep-copies its input,
never mutates it, and returns a brand-new validated graph (or an unchanged
deep copy when nothing matches) plus a structured record. Patterns are
recognized from op/target names, attrs and shapes only -- never from a
model, repository, module or component name.

Ownership (INTERFACES.md R2.5/R3.5): Agent 07 owns the canonical
``OptimizationCandidate`` / ``PrecisionProfile`` schemas. Agent 07's schema
is not present in this tree yet, so this module defines NO candidate or
precision schema. It only builds clearly-marked additive metadata
(``ane-transform-metadata-proposal/0.1``) keyed by transform id, which a
future Agent 07 candidate record can carry under the single additive key
``aneTransformMetadata`` (see :func:`with_ane_metadata`). Any naming/shape
conflict with Agent 07's schema is for Hermes to resolve.

Transforms (all are exact algebraic identities, not heuristics):

1. ``ane.redundant_transpose_pair_elimination``
   ``permute(permute(x, p), q)`` where ``q`` is the inverse of ``p``
   composes to the identity permutation, so both nodes are removed and
   consumers are rewired to ``x``. Composition rule: axis ``i`` of the
   result takes axis ``p[q[i]]`` of ``x``; identity iff ``p[q[i]] == i``
   for all ``i``. Swap-form transposes (``dim0``/``dim1``) are expanded to
   a full permutation only when the input rank is known. A pair whose
   intermediate tensor also feeds another node (or is a graph output) is
   left unchanged: removing it would change that other consumer/output.

2. ``ane.linear_projection_to_conv1x1_channels_first``
   ``permute(linear(x, W, b), (0, 2, 1))`` for rank-3 ``x[B, T, Cin]``
   and ``W[Cout, Cin]`` is rewritten as
   ``conv1x1(permute(x, (0, 2, 1)), W, b)`` with ``W`` reinterpreted as
   ``[Cout, Cin, 1]`` (conv weight layout; the graph keeps the original
   weight node/state entry, expansion happens at lowering -- see
   ``docs/agents/ANE-RESEARCH-04.md``). Proof: conv1d with kernel 1 gives
   ``y[n, co, t] = sum_ci W[co, ci] * x[n, t, ci] + b[co]``, which is
   exactly ``linear(x)[n, t, co]`` transposed. ``B``/``T`` may be dynamic
   or unknown; ``Cin``/``Cout`` must be fixed and consistent. This is the
   algebraic core of Apple's channels-first projection guidance (their
   deployment form is 4D ``(B, C, 1, S)`` Conv2d -- lowering to that form
   is Agent 03/compiler work, not claimed here). Matmul/Gemm-shaped
   projections are deliberately NOT matched.

3. ``ane.reshape_chain_simplification``
   A sole-consumer chain of reshapes ``reshape(reshape(x, s1), s2)``
   equals the single ``reshape(x, sk)`` because every reshape preserves
   the flat element order and count. When the resolved final shape is
   provably the source shape (all source dims fixed and equal), the whole
   chain is eliminated instead. ``-1`` dims are resolved only when the
   source element count is known. A chain whose intermediate tensor feeds
   another node (or is a graph output) is left unchanged.

None of these transforms asserts anything about ANE execution or speed.
They only remove/replace graph nodes. Hardware evidence levels stay
Planned at best for prior probes (see docs/agents/AGENT-04.md); no
transform here produces Verified/Beneficial evidence.
"""
import copy
import re

from .graph import SCHEMA_VERSION, build_graph, validate_graph

__all__ = [
    "TRANSFORM_REDUNDANT_TRANSPOSE_PAIR",
    "TRANSFORM_LINEAR_TO_CONV1X1",
    "TRANSFORM_RESHAPE_SIMPLIFICATION",
    "ANE_TRANSFORM_IDS",
    "METADATA_SCHEMA",
    "METADATA_KEY",
    "eliminate_redundant_transposes",
    "linear_projection_to_conv1x1",
    "simplify_reshape_chains",
    "apply_ane_transforms",
    "build_ane_metadata",
    "with_ane_metadata",
]

TRANSFORM_REDUNDANT_TRANSPOSE_PAIR = "ane.redundant_transpose_pair_elimination"
TRANSFORM_LINEAR_TO_CONV1X1 = "ane.linear_projection_to_conv1x1_channels_first"
TRANSFORM_RESHAPE_SIMPLIFICATION = "ane.reshape_chain_simplification"
ANE_TRANSFORM_IDS = (
    TRANSFORM_REDUNDANT_TRANSPOSE_PAIR,
    TRANSFORM_LINEAR_TO_CONV1X1,
    TRANSFORM_RESHAPE_SIMPLIFICATION,
)

# Additive proposal only -- NOT an OptimizationCandidate schema (Agent 07).
METADATA_SCHEMA = "ane-transform-metadata-proposal/0.1"
METADATA_KEY = "aneTransformMetadata"

_TRANSPOSE_KINDS = ("transpose", "permute")
_SHAPE_ATTR_KEYS = ("shape", "targetshape", "size", "newshape", "dims")


# ---- input handling -------------------------------------------------------

def _check_graph(graph):
    if not isinstance(graph, dict):
        raise ValueError("graph must be a ComputationalGraph dict")
    errors = validate_graph(graph)
    if errors:
        raise ValueError("invalid ComputationalGraph: " + "; ".join(errors))
    if graph.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError(
            f"expected ComputationalGraph schemaVersion {SCHEMA_VERSION!r}, "
            f"got {graph.get('schemaVersion')!r}")


def _by_id(graph):
    return {node["id"]: node for node in graph.get("nodes", [])}


def _consumers(graph):
    """node id -> [consumer node ids] in graph order (one per input slot)."""
    consumers = {}
    for node in graph.get("nodes", []):
        for source in node.get("inputs", []):
            consumers.setdefault(source, []).append(node["id"])
    return consumers


def _unsupported_ids(graph):
    return {entry.get("nodeId") for entry in graph.get("unsupportedOps", []) or []
            if entry.get("nodeId") is not None}


def _output_ids(graph):
    return {entry.get("nodeId") for entry in graph.get("outputs", []) or []}


def _rebuild(graph, nodes, replacements):
    """Rebuild a validated graph 0.1 from ``nodes``.

    ``replacements`` maps removed node ids to surviving ids; node inputs
    and graph input/output entries referencing removed ids are rewired.
    Edges/components/boundaries/fingerprint are re-derived by build_graph.
    """
    def remap(node_id):
        seen = set()
        while node_id in replacements and node_id not in seen:
            seen.add(node_id)
            node_id = replacements[node_id]
        return node_id

    rewired = []
    for node in nodes:
        node = copy.deepcopy(node)
        node["inputs"] = [remap(source) for source in node.get("inputs", [])]
        rewired.append(node)
    inputs = copy.deepcopy(graph.get("inputs", []) or [])
    for entry in inputs:
        if entry.get("nodeId") in replacements:
            entry["nodeId"] = remap(entry["nodeId"])
    outputs = copy.deepcopy(graph.get("outputs", []) or [])
    for entry in outputs:
        if entry.get("nodeId") in replacements:
            entry["nodeId"] = remap(entry["nodeId"])
    surviving = {node["id"] for node in rewired}
    unsupported = [copy.deepcopy(entry)
                   for entry in (graph.get("unsupportedOps", []) or [])
                   if entry.get("nodeId") in surviving]
    return build_graph(
        nodes=rewired,
        capture_method=(graph.get("capture") or {}).get("method"),
        inputs=inputs,
        outputs=outputs,
        state=copy.deepcopy(graph.get("state", []) or []),
        unsupported_ops=unsupported,
    )


def _fresh_id(base, existing_ids):
    candidate = f"{base}__ane"
    counter = 1
    while candidate in existing_ids:
        counter += 1
        candidate = f"{base}__ane{counter}"
    return candidate


# ---- attr / shape decoding -------------------------------------------------

def _norm_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _attrs(node):
    """Attr dict keyed by normalized names (capture spellings vary)."""
    return {_norm_key(key): value
            for key, value in (node.get("attrs") or {}).items()}


def _unwrap_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        if "fixed" in value:
            return _unwrap_int(value["fixed"])
        if "i" in value:
            return _unwrap_int(value["i"])
        if "ints" in value and isinstance(value["ints"], list) \
                and len(value["ints"]) == 1:
            return _unwrap_int(value["ints"][0])
    return None


def _unwrap_int_list(value):
    if isinstance(value, dict) and isinstance(value.get("ints"), list):
        value = value["ints"]
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        number = _unwrap_int(item)
        if number is None:
            return None
        out.append(number)
    return out


def _kind(node):
    """Capture-agnostic op kind from node op / attrs.target tokens only."""
    raw = [str(node.get("op") or ""), str((node.get("attrs") or {}).get("target") or "")]
    tokens = set()
    for text in raw:
        tokens.update(token for token in re.split(r"[^a-z0-9]+", text.lower()) if token)
    if "permute" in tokens:
        return "permute"
    if "transpose" in tokens:
        return "transpose"
    if "reshape" in tokens or "view" in tokens:
        return "reshape"
    if "linear" in tokens:
        return "linear"
    return None


def _transpose_inputs_valid(node, by_id, capture_method):
    """Accept explicit argument edges only when they prove the recorded axes.

    Other capture formats retain the existing unary contract. TorchScript
    represents literal integers as prim::Constant and a permutation list as
    prim::ListConstruct; dynamic or inconsistent operands are not evidence.
    """
    inputs = node.get("inputs", [])
    if len(inputs) == 1:
        return True
    if capture_method != "torchscript":
        return False

    def literal(node_id):
        item = by_id.get(node_id, {})
        if item.get("op") != "prim::Constant" or item.get("inputs"):
            return None
        return _unwrap_int((item.get("attrs") or {}).get("value"))

    attrs = _attrs(node)
    if node.get("op") == "aten::permute" and len(inputs) == 2:
        item = by_id.get(inputs[1], {})
        if item.get("op") != "prim::ListConstruct":
            return False
        values = [literal(v) for v in item.get("inputs", [])]
        return bool(values) and None not in values and values == _unwrap_int_list(attrs.get("dims"))
    if node.get("op") == "aten::transpose" and len(inputs) == 3:
        values = [literal(v) for v in inputs[1:]]
        return None not in values and values == [_unwrap_int(attrs.get("dim0")),
                                                  _unwrap_int(attrs.get("dim1"))]
    return False


def _permutation(node, by_id):
    """Full permutation list for a transpose/permute node, or None.

    Swap-form (dim0/dim1) needs a known rank: from the input node's shape
    length, else an explicit rank/ndim attr. Without a provable rank the
    permutation is unknown and callers must leave the node unchanged.
    """
    attrs = _attrs(node)
    for key in ("dims", "perm", "permutation", "axes"):
        if key in attrs:
            values = _unwrap_int_list(attrs[key])
            if values is None or not values:
                return None
            rank = len(values)
            normalized = [value + rank if value < 0 else value for value in values]
            if sorted(normalized) != list(range(rank)):
                return None
            return normalized
    dim0 = _unwrap_int(attrs.get("dim0")) if "dim0" in attrs else None
    dim1 = _unwrap_int(attrs.get("dim1")) if "dim1" in attrs else None
    if dim0 is None or dim1 is None:
        return None
    rank = None
    inputs = node.get("inputs", [])
    if inputs and inputs[0] in by_id:
        shape = by_id[inputs[0]].get("shape")
        if isinstance(shape, list):
            rank = len(shape)
    if rank is None:
        rank = _unwrap_int(attrs.get("rank"))
        if rank is None:
            rank = _unwrap_int(attrs.get("ndim"))
    if rank is None or rank <= 0:
        return None
    if not (-rank <= dim0 < rank and -rank <= dim1 < rank):
        return None
    dim0 %= rank
    dim1 %= rank
    perm = list(range(rank))
    perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
    return perm


def _fixed_sizes(shape):
    """[int|None] per dim: fixed value, or None for dynamic/unknown."""
    if not isinstance(shape, list):
        return None
    sizes = []
    for dim in shape:
        sizes.append(dim["fixed"] if isinstance(dim, dict) and "fixed" in dim else None)
    return sizes


def _total_count(shape):
    """Element count when every dim is a positive fixed int, else None."""
    sizes = _fixed_sizes(shape)
    if sizes is None or any(size is None or size <= 0 for size in sizes):
        return None
    total = 1
    for size in sizes:
        total *= size
    return total


def _reshape_target(node):
    attrs = _attrs(node)
    for key in _SHAPE_ATTR_KEYS:
        if key in attrs:
            return _unwrap_int_list(attrs[key])
    return None


def _resolve_target(target, total):
    """Resolve one ``-1`` in ``target`` against ``total``.

    Returns (resolved_or_None, error_reason_or_None). Unresolved (no known
    total) is (None, None); a provable mismatch is (None, reason).
    """
    if target is None:
        return None, "reshape_target_unknown"
    if sum(1 for value in target if value == -1) > 1 \
            or any(value < -1 for value in target):
        return None, "reshape_target_invalid"
    if -1 not in target:
        if total is not None:
            product = 1
            for value in target:
                product *= value
            if product != total:
                return None, "reshape_numel_mismatch"
        return list(target), None
    if total is None:
        return None, None
    known_product = 1
    for value in target:
        if value != -1:
            known_product *= value
    if known_product <= 0 or total % known_product != 0:
        return None, "reshape_numel_mismatch"
    return [total // known_product if value == -1 else value for value in target], None


# ---- transform 1: redundant transpose pair ---------------------------------

def _scan_transpose_pair(graph):
    by_id = _by_id(graph)
    consumers = _consumers(graph)
    outputs = _output_ids(graph)
    unsupported = _unsupported_ids(graph)
    skipped = []
    for node in graph.get("nodes", []):
        if _kind(node) not in _TRANSPOSE_KINDS or not _transpose_inputs_valid(
                node, by_id, (graph.get("capture") or {}).get("method")):
            continue
        first_id = node["inputs"][0]
        first = by_id.get(first_id)
        if first is None or _kind(first) not in _TRANSPOSE_KINDS \
                or not _transpose_inputs_valid(first, by_id, (graph.get("capture") or {}).get("method")):
            continue
        entry = {"nodeIds": [first_id, node["id"]]}
        if first_id in unsupported or node["id"] in unsupported:
            skipped.append({**entry, "reason": "unsupported_op_marked"})
            continue
        if consumers.get(first_id) != [node["id"]]:
            skipped.append({**entry, "reason": "intermediate_fanout"})
            continue
        if first_id in outputs:
            skipped.append({**entry, "reason": "intermediate_is_graph_output"})
            continue
        perm_first = _permutation(first, by_id)
        perm_second = _permutation(node, by_id)
        if perm_first is None or perm_second is None:
            skipped.append({**entry, "reason": "permutation_unknown"})
            continue
        if len(perm_first) != len(perm_second):
            skipped.append({**entry, "reason": "permutation_rank_mismatch"})
            continue
        source_id = first["inputs"][0]
        source_shape = by_id.get(source_id, {}).get("shape")
        if ((graph.get("capture") or {}).get("method") == "torchscript"
                and (len(first.get("inputs", [])) > 1 or len(node.get("inputs", [])) > 1)
                and not isinstance(source_shape, list)):
            skipped.append({**entry, "reason": "input_rank_unknown"})
            continue
        if isinstance(source_shape, list) and len(source_shape) != len(perm_first):
            skipped.append({**entry, "reason": "permutation_rank_mismatch"})
            continue
        composed = [perm_first[perm_second[i]] for i in range(len(perm_first))]
        if composed != list(range(len(perm_first))):
            skipped.append({**entry, "reason": "non_inverse_permutation"})
            continue
        return {"first": first, "second": node, "source_id": source_id,
                "perm_first": perm_first, "perm_second": perm_second}, skipped
    return None, skipped


def eliminate_redundant_transposes(graph):
    """Remove inverse transpose/permute pairs. See module docstring."""
    _check_graph(graph)
    current = copy.deepcopy(graph)
    applied = []
    skipped = []
    for _ in range(len(graph.get("nodes", [])) + 2):
        match, skipped = _scan_transpose_pair(current)
        if match is None:
            break
        first, second = match["first"], match["second"]
        source_id = match["source_id"]
        removed = {first["id"], second["id"]}
        nodes = [node for node in current.get("nodes", []) if node["id"] not in removed]
        rewired = sorted({node["id"] for node in current.get("nodes", [])
                          if second["id"] in node.get("inputs", [])})
        current = _rebuild(current, nodes,
                           {second["id"]: source_id, first["id"]: source_id})
        applied.append({
            "removedNodeIds": [first["id"], second["id"]],
            "sourceNodeId": source_id,
            "rewiredNodeIds": rewired,
            "permutations": [match["perm_first"], match["perm_second"]],
            "reason": "inverse_permutations_compose_to_identity",
        })
    record = {"transformId": TRANSFORM_REDUNDANT_TRANSPOSE_PAIR,
              "applied": applied, "skipped": skipped}
    return current, record


# ---- transform 2: linear projection -> channels-first conv1x1 -------------

def _scan_linear_to_conv(graph):
    by_id = _by_id(graph)
    consumers = _consumers(graph)
    outputs = _output_ids(graph)
    unsupported = _unsupported_ids(graph)
    skipped = []
    for node in graph.get("nodes", []):
        if _kind(node) != "permute" or len(node.get("inputs", [])) != 1:
            continue
        linear_id = node["inputs"][0]
        linear = by_id.get(linear_id)
        if linear is None or _kind(linear) != "linear":
            continue
        entry = {"nodeIds": [linear_id, node["id"]]}
        if linear_id in unsupported or node["id"] in unsupported:
            skipped.append({**entry, "reason": "unsupported_op_marked"})
            continue
        perm = _permutation(node, by_id)
        if perm is None:
            skipped.append({**entry, "reason": "permutation_unknown"})
            continue
        if perm != [0, 2, 1]:
            skipped.append({**entry, "reason": "not_channels_first_permutation"})
            continue
        if consumers.get(linear_id) != [node["id"]]:
            skipped.append({**entry, "reason": "intermediate_fanout"})
            continue
        if linear_id in outputs:
            skipped.append({**entry, "reason": "intermediate_is_graph_output"})
            continue
        if len(linear.get("inputs", [])) not in (2, 3):
            skipped.append({**entry, "reason": "linear_arity_mismatch"})
            continue
        x_id, weight_id = linear["inputs"][0], linear["inputs"][1]
        bias_id = linear["inputs"][2] if len(linear["inputs"]) == 3 else None
        x_node, weight_node = by_id.get(x_id), by_id.get(weight_id)
        x_shape = x_node.get("shape") if x_node else None
        weight_sizes = _fixed_sizes(weight_node.get("shape")) if weight_node else None
        if not isinstance(x_shape, list) or len(x_shape) != 3:
            skipped.append({**entry, "reason": "input_rank_unknown_or_not_3"})
            continue
        if weight_sizes is None or len(weight_sizes) != 2 \
                or any(size is None or size <= 0 for size in weight_sizes):
            skipped.append({**entry, "reason": "weight_shape_unknown_or_not_rank2"})
            continue
        cout, cin = weight_sizes
        x_sizes = _fixed_sizes(x_shape)
        if x_sizes[2] != cin:
            skipped.append({**entry, "reason": "shape_mismatch_input_weight"})
            continue
        if bias_id is not None:
            bias_node = by_id.get(bias_id)
            bias_sizes = _fixed_sizes(bias_node.get("shape")) if bias_node else None
            if bias_sizes is None or len(bias_sizes) != 1 or bias_sizes[0] != cout:
                skipped.append({**entry, "reason": "bias_shape_mismatch"})
                continue
        linear_sizes = _fixed_sizes(linear.get("shape"))
        if linear_sizes is not None and len(linear_sizes) != 3:
            skipped.append({**entry, "reason": "output_rank_mismatch"})
            continue
        if linear_sizes is not None and len(linear_sizes) == 3 \
                and linear_sizes[2] is not None and linear_sizes[2] != cout:
            skipped.append({**entry, "reason": "output_shape_mismatch"})
            continue
        return {"linear": linear, "permute": node, "x_id": x_id,
                "weight_id": weight_id, "bias_id": bias_id,
                "cin": cin, "cout": cout, "x_shape": x_shape}, skipped
    return None, skipped


def linear_projection_to_conv1x1(graph):
    """Rewrite permute(linear(x,W,b),(0,2,1)) as channels-first conv1x1."""
    _check_graph(graph)
    current = copy.deepcopy(graph)
    applied = []
    skipped = []
    for _ in range(len(graph.get("nodes", [])) + 2):
        match, skipped = _scan_linear_to_conv(current)
        if match is None:
            break
        linear, permute = match["linear"], match["permute"]
        x_shape = match["x_shape"]
        existing = {node["id"] for node in current.get("nodes", [])}
        pre_id = _fresh_id(permute["id"] + "_pre", existing)
        conv_id = _fresh_id(permute["id"] + "_conv1x1", existing | {pre_id})
        pre_node = copy.deepcopy(permute)
        pre_node["id"] = pre_id
        pre_node["inputs"] = [match["x_id"]]
        pre_attrs = {key: value for key, value in (pre_node.get("attrs") or {}).items()
                     if _norm_key(key) not in ("perm", "permutation", "axes")}
        pre_attrs["dims"] = [0, 2, 1]
        pre_node["attrs"] = pre_attrs
        pre_node["shape"] = [x_shape[0], x_shape[2], x_shape[1]]
        pre_node["dtype"] = copy.deepcopy(
            (_by_id(current).get(match["x_id"]) or {}).get("dtype"))
        conv_inputs = [pre_id, match["weight_id"]]
        if match["bias_id"] is not None:
            conv_inputs.append(match["bias_id"])
        conv_shape = permute.get("shape") if isinstance(permute.get("shape"), list) \
            else [x_shape[0], {"fixed": match["cout"]}, x_shape[1]]
        conv_node = {
            "id": conv_id,
            "op": "call_function",
            "inputs": conv_inputs,
            "attrs": {
                "target": "conv1d",
                "kernelSize": [1],
                "stride": [1],
                "padding": [0],
                "weightLayoutInput": [match["cout"], match["cin"]],
                "weightLayoutExpanded": [match["cout"], match["cin"], 1],
                "appleLayout4D": "(B,C,1,S)",
                "weightLayout4D": [match["cout"], match["cin"], 1, 1],
            },
            "dtype": linear.get("dtype") or permute.get("dtype"),
            "shape": copy.deepcopy(conv_shape),
            "component": permute.get("component"),
        }
        removed = {linear["id"], permute["id"]}
        nodes = []
        for node in current.get("nodes", []):
            if node["id"] == linear["id"]:
                nodes.extend([pre_node, conv_node])
            if node["id"] not in removed:
                nodes.append(node)
        current = _rebuild(current, nodes, {permute["id"]: conv_id})
        applied.append({
            "removedNodeIds": [linear["id"], permute["id"]],
            "addedNodeIds": [pre_id, conv_id],
            "sourceNodeId": match["x_id"],
            "weightNodeId": match["weight_id"],
            "biasNodeId": match["bias_id"],
            "kernelSize": [1],
            "weightLayoutInput": [match["cout"], match["cin"]],
            "weightLayoutExpanded": [match["cout"], match["cin"], 1],
            "reason": "linear_then_transpose_equals_channels_first_conv1x1",
        })
    record = {"transformId": TRANSFORM_LINEAR_TO_CONV1X1,
              "applied": applied, "skipped": skipped}
    return current, record


# ---- transform 3: reshape chain simplification -----------------------------

def _scan_reshape_chain(graph):
    by_id = _by_id(graph)
    consumers = _consumers(graph)
    outputs = _output_ids(graph)
    unsupported = _unsupported_ids(graph)
    skipped = []
    seen_skipped = set()
    for node in graph.get("nodes", []):
        if _kind(node) != "reshape" or len(node.get("inputs", [])) != 1:
            continue
        source_id = node["inputs"][0]
        source = by_id.get(source_id)
        if source is None:
            continue
        chain = [node]
        current = node
        while True:
            next_consumers = consumers.get(current["id"], [])
            if len(next_consumers) != 1:
                break
            nxt = by_id.get(next_consumers[0])
            # Sole consumer must be a reshape of exactly this tensor.
            if nxt is None or _kind(nxt) != "reshape" \
                    or nxt.get("inputs", []) != [current["id"]]:
                break
            chain.append(nxt)
            current = nxt
        chain_ids = [item["id"] for item in chain]
        key = tuple(chain_ids)
        entry = {"nodeIds": chain_ids}

        def skip(reason):
            if key not in seen_skipped:
                seen_skipped.add(key)
                skipped.append({**entry, "reason": reason})

        if any(item_id in unsupported for item_id in chain_ids):
            skip("unsupported_op_marked")
            continue
        if any(item_id in outputs for item_id in chain_ids[:-1]):
            skip("intermediate_is_graph_output")
            continue
        targets = [_reshape_target(item) for item in chain]
        if any(target is None for target in targets):
            skip("reshape_target_unknown")
            continue
        total = _total_count(source.get("shape"))
        # With an unknown element count, removing an intermediate reshape
        # can remove a runtime shape constraint (including divisibility by a
        # fixed dimension). Preserve the chain unless its count is known.
        if total is None and len(chain) > 1:
            skip("reshape_source_numel_unknown")
            continue
        running_total = total
        bad_reason = None
        resolved_final = None
        for index, target in enumerate(targets):
            resolved, error = _resolve_target(target, running_total)
            if error is not None:
                bad_reason = error
                break
            if resolved is not None:
                running_total = 1
                for value in resolved:
                    running_total *= value
                if index == len(targets) - 1:
                    resolved_final = resolved
        if bad_reason is not None:
            skip(bad_reason)
            continue
        source_sizes = _fixed_sizes(source.get("shape"))
        source_all_fixed = source_sizes is not None \
            and all(size is not None for size in source_sizes)
        if resolved_final is None and source_all_fixed:
            resolved, error = _resolve_target(targets[-1], total)
            if error is not None:
                skip(error)
                continue
            resolved_final = resolved
        is_identity = source_all_fixed and resolved_final is not None \
            and resolved_final == list(source_sizes)
        if len(chain) == 1:
            if is_identity:
                return {"chain": chain, "source_id": source_id,
                        "final_target": targets[-1],
                        "resolved_final": resolved_final,
                        "eliminate": True}, skipped
            skip("non_identity_reshape")
            continue
        return {"chain": chain, "source_id": source_id,
                "final_target": targets[-1],
                "resolved_final": resolved_final,
                "eliminate": is_identity}, skipped
    return None, skipped


def simplify_reshape_chains(graph):
    """Fuse sole-consumer reshape chains; eliminate provable identities."""
    _check_graph(graph)
    current = copy.deepcopy(graph)
    applied = []
    skipped = []
    for _ in range(len(graph.get("nodes", [])) + 2):
        match, skipped = _scan_reshape_chain(current)
        if match is None:
            break
        chain = match["chain"]
        source_id = match["source_id"]
        chain_ids = [item["id"] for item in chain]
        if match["eliminate"]:
            removed = set(chain_ids)
            nodes = [node for node in current.get("nodes", [])
                     if node["id"] not in removed]
            replacements = {item_id: source_id for item_id in chain_ids}
            applied.append({
                "removedNodeIds": chain_ids,
                "keptNodeId": None,
                "sourceNodeId": source_id,
                "finalShape": match["final_target"],
                "resolvedShape": match["resolved_final"],
                "reason": "reshape_target_equals_source_shape",
            })
        else:
            first = copy.deepcopy(chain[0])
            first["inputs"] = [source_id]
            attrs = {key: value for key, value in (first.get("attrs") or {}).items()
                     if _norm_key(key) not in _SHAPE_ATTR_KEYS}
            attrs["shape"] = list(match["final_target"])
            first["attrs"] = attrs
            if match["resolved_final"] is not None:
                first["shape"] = [{"fixed": value} for value in match["resolved_final"]]
            elif isinstance(chain[-1].get("shape"), list):
                first["shape"] = copy.deepcopy(chain[-1]["shape"])
            removed = set(chain_ids[1:])
            nodes = []
            for node in current.get("nodes", []):
                if node["id"] == first["id"]:
                    nodes.append(first)
                elif node["id"] not in removed:
                    nodes.append(node)
            replacements = {item_id: first["id"] for item_id in chain_ids[1:]}
            applied.append({
                "removedNodeIds": chain_ids[1:],
                "keptNodeId": first["id"],
                "sourceNodeId": source_id,
                "finalShape": match["final_target"],
                "resolvedShape": match["resolved_final"],
                "reason": "consecutive_reshapes_compose_to_final_shape",
            })
        current = _rebuild(current, nodes, replacements)
    record = {"transformId": TRANSFORM_RESHAPE_SIMPLIFICATION,
              "applied": applied, "skipped": skipped}
    return current, record


# ---- combined application + additive metadata ------------------------------

_TRANSFORMS = {
    TRANSFORM_REDUNDANT_TRANSPOSE_PAIR: eliminate_redundant_transposes,
    TRANSFORM_LINEAR_TO_CONV1X1: linear_projection_to_conv1x1,
    TRANSFORM_RESHAPE_SIMPLIFICATION: simplify_reshape_chains,
}


def build_ane_metadata(base_graph, candidate_graph, records):
    """Additive ANE metadata keyed by transform id (proposal, not a schema).

    ``records`` is a dict mapping transform id -> per-transform record as
    returned by the transform functions (missing ids get empty records).
    No OptimizationCandidate/PrecisionProfile fields are defined here.
    """
    transforms = {}
    for transform_id in ANE_TRANSFORM_IDS:
        record = (records or {}).get(transform_id) or {}
        transforms[transform_id] = {
            "applied": copy.deepcopy(record.get("applied", [])),
            "skipped": copy.deepcopy(record.get("skipped", [])),
        }
    return {
        "schema": METADATA_SCHEMA,
        "status": "proposal",
        "contractOwner": ("Agent 07 owns canonical OptimizationCandidate/"
                          "PrecisionProfile; this metadata is additive only"),
        "baseFingerprint": (base_graph or {}).get("fingerprint"),
        "candidateFingerprint": (candidate_graph or {}).get("fingerprint"),
        "transforms": transforms,
    }


def apply_ane_transforms(graph, transform_ids=None):
    """Apply transforms in canonical order. Returns (new_graph, metadata)."""
    _check_graph(graph)
    wanted = list(ANE_TRANSFORM_IDS if transform_ids is None else transform_ids)
    unknown = [item for item in wanted if item not in _TRANSFORMS]
    if unknown:
        raise ValueError(f"unknown ANE transform ids {unknown!r}; "
                         f"expected subset of {list(ANE_TRANSFORM_IDS)!r}")
    current = copy.deepcopy(graph)
    records = {}
    for transform_id in ANE_TRANSFORM_IDS:
        if transform_id not in wanted:
            continue
        current, record = _TRANSFORMS[transform_id](current)
        records[transform_id] = record
    metadata = build_ane_metadata(graph, current, records)
    return current, metadata


def with_ane_metadata(candidate, metadata):
    """Return a copy of an Agent 07 candidate carrying ANE metadata.

    The candidate itself is Agent 07's contract: this helper only adds the
    single additive ``aneTransformMetadata`` key and touches nothing else.
    The input candidate dict is never mutated.
    """
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a dict (Agent 07 OptimizationCandidate)")
    result = copy.deepcopy(candidate)
    result[METADATA_KEY] = copy.deepcopy(metadata)
    return result
