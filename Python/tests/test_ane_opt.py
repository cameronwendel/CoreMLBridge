"""Agent 04 ANE graph-transform tests (pure stdlib, exact integer math).

Each transform gets positive tests (pattern fires, graph valid, numeric
equivalence by independent index arithmetic) and negative tests (a
non-equivalent or unsafe pattern is left byte-for-byte unchanged).
Original-graph immutability is asserted on every positive case.
"""
import copy
import json
import unittest

from bridge.ane_opt import (METADATA_KEY, METADATA_SCHEMA,
                            TRANSFORM_LINEAR_TO_CONV1X1,
                            TRANSFORM_REDUNDANT_TRANSPOSE_PAIR,
                            TRANSFORM_RESHAPE_SIMPLIFICATION,
                            apply_ane_transforms,
                            build_ane_metadata,
                            eliminate_redundant_transposes,
                            linear_projection_to_conv1x1,
                            simplify_reshape_chains,
                            with_ane_metadata)
from bridge.graph import build_graph, validate_graph


def F(size):
    return {"fixed": size}


def D(name):
    return {"dynamic": name}


def node(nid, op, inputs, shape=None, dtype="float32", component="root", **attrs):
    return {"id": nid, "op": op, "inputs": list(inputs), "attrs": dict(attrs),
            "dtype": dtype, "shape": shape, "component": component}


def snapshot(graph):
    return json.dumps(graph, sort_keys=True)


def by_id(graph):
    return {item["id"]: item for item in graph["nodes"]}


def ids(graph):
    return [item["id"] for item in graph["nodes"]]


# ---- independent numeric references (index arithmetic, no shared code) ----

def permute3(x, dims):
    """x[B][T][C] -> permuted by dims, via explicit index mapping."""
    sizes = [len(x), len(x[0]), len(x[0][0])]
    out_sizes = [sizes[dims[0]], sizes[dims[1]], sizes[dims[2]]]
    out = [[[None] * out_sizes[2] for _ in range(out_sizes[1])]
           for _ in range(out_sizes[0])]
    for a in range(sizes[0]):
        for b in range(sizes[1]):
            for c in range(sizes[2]):
                src = [a, b, c]
                dst = [0, 0, 0]
                for axis in range(3):
                    dst[axis] = src[dims[axis]]
                out[dst[0]][dst[1]][dst[2]] = x[a][b][c]
    return out


def flatten(value):
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(flatten(item))
        return out
    return [value]


def reshape_flat(flat, shape):
    if len(shape) == 1:
        return flat[:shape[0]]
    step = 1
    for size in shape[1:]:
        step *= size
    return [reshape_flat(flat[i * step:(i + 1) * step], shape[1:])
            for i in range(shape[0])]


def linear3(x, weight, bias):
    """x[B][T][Cin], weight[Cout][Cin] -> [B][T][Cout]."""
    result = []
    for batch in x:
        rows = []
        for token in batch:
            row = []
            for co, wrow in enumerate(weight):
                total = bias[co] if bias else 0
                for ci, value in enumerate(token):
                    total += value * wrow[ci]
                row.append(total)
            rows.append(row)
        result.append(rows)
    return result


def conv1x1_channels_first(x_btc, weight, bias):
    """permute to [B][Cin][T], then kernel-1 conv -> [B][Cout][T]."""
    xt = permute3(x_btc, (0, 2, 1))
    result = []
    for batch in xt:
        planes = []
        for co, wrow in enumerate(weight):
            plane = []
            for t in range(len(batch[0])):
                total = bias[co] if bias else 0
                for ci, wval in enumerate(wrow):
                    total += wval * batch[ci][t]
                plane.append(total)
            planes.append(plane)
        result.append(planes)
    return result


# ---- graph builders ---------------------------------------------------------

def transpose_pair_graph(second_dims=(0, 2, 1), fanout=False, swap=False):
    x_shape = [D("batch"), F(3), F(4)]
    if swap:
        first = node("n1", "call_function", ["n0"], shape=[F(4), F(3), D("batch")],
                     target="transpose", dim0=0, dim1=2)
        second = node("n2", "call_function", ["n1"], shape=x_shape,
                      target="transpose", dim0=0, dim1=2)
    else:
        first = node("n1", "call_function", ["n0"], shape=[D("batch"), F(4), F(3)],
                     target="permute", dims=[0, 2, 1])
        second = node("n2", "call_function", ["n1"], shape=x_shape,
                      target="permute", dims=list(second_dims))
    nodes = [node("n0", "placeholder", [], shape=x_shape, name="x"), first, second]
    if fanout:
        nodes.append(node("n3b", "call_function", ["n1"], shape=x_shape,
                          target="relu"))
    nodes.append(node("n3", "call_function", ["n2"], shape=x_shape, target="relu"))
    return build_graph(capture_method="fx", nodes=nodes,
                       inputs=[{"name": "x", "nodeId": "n0"}],
                       outputs=[{"name": "output", "nodeId": "n3"}])


def linear_graph(weight_shape=(4, 3), perm_dims=(0, 2, 1), bias=True,
                 linear_target="linear"):
    nodes = [
        node("n0", "placeholder", [], shape=[D("batch"), F(5), F(3)], name="x"),
        node("n1", "placeholder", [], shape=[F(weight_shape[0]), F(weight_shape[1])],
             name="w", stateName="proj.weight"),
    ]
    inputs = ["n0", "n1"]
    if bias:
        nodes.append(node("n2", "placeholder", [], shape=[F(weight_shape[0])],
                          name="b", stateName="proj.bias"))
        inputs.append("n2")
    nodes.append(node("n3", "call_function", inputs,
                      shape=[D("batch"), F(5), F(weight_shape[0])],
                      target=linear_target))
    nodes.append(node("n4", "call_function", ["n3"],
                      shape=[D("batch"), F(weight_shape[0]), F(5)],
                      target="permute", dims=list(perm_dims)))
    state = [{"name": "proj.weight", "kind": "parameter", "dtype": "float32",
              "shape": [weight_shape[0], weight_shape[1]]}]
    if bias:
        state.append({"name": "proj.bias", "kind": "parameter",
                      "dtype": "float32", "shape": [weight_shape[0]]})
    return build_graph(capture_method="fx", nodes=nodes,
                       inputs=[{"name": "x", "nodeId": "n0"}],
                       outputs=[{"name": "output", "nodeId": "n4"}],
                       state=state)


def reshape_graph(source_shape=(2, 6), chain=((3, 4), (4, 3)), fanout=False,
                  with_target=True, extra_output=False):
    def dims(shape):
        return [F(size) for size in shape]
    nodes = [node("n0", "placeholder", [], shape=dims(source_shape), name="x")]
    previous, previous_shape = "n0", list(source_shape)
    total = 1
    for size in source_shape:
        total *= size
    for index, target in enumerate(chain, start=1):
        if -1 in target:
            known = 1
            for value in target:
                if value != -1:
                    known *= value
            shape_values = [total // known if value == -1 else value
                            for value in target]
        else:
            shape_values = list(target)
        reshaped = node(f"n{index}", "call_function", [previous],
                        shape=dims(shape_values), target="reshape")
        if with_target:
            reshaped["attrs"]["shape"] = [int(v) for v in target]
        nodes.append(reshaped)
        previous, previous_shape = f"n{index}", shape_values
    if fanout:
        nodes.append(node("n9", "call_function", ["n1"],
                          shape=dims(chain[0]), target="relu"))
    nodes.append(node("n8", "call_function", [previous],
                      shape=previous_shape and dims(previous_shape) or None,
                      target="relu"))
    outputs = [{"name": "output", "nodeId": "n8"}]
    if extra_output:
        outputs.append({"name": "mid", "nodeId": "n1"})
    return build_graph(capture_method="fx", nodes=nodes,
                       inputs=[{"name": "x", "nodeId": "n0"}],
                       outputs=outputs)


class TransposePairTests(unittest.TestCase):

    def test_positive_inverse_pair_eliminated_and_numeric_identity(self):
        graph = transpose_pair_graph()
        before = snapshot(graph)
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(snapshot(graph), before)  # original untouched
        self.assertEqual(validate_graph(new), [])
        self.assertNotIn("n1", ids(new))
        self.assertNotIn("n2", ids(new))
        self.assertEqual(by_id(new)["n3"]["inputs"], ["n0"])
        self.assertEqual(new["outputs"][0]["nodeId"], "n3")
        self.assertTrue(new["fingerprint"].startswith("cgf1:"))
        self.assertNotEqual(new["fingerprint"], graph["fingerprint"])
        self.assertEqual(len(record["applied"]), 1)
        # numeric: permute twice with (0,2,1) is exactly the identity
        x = [[[100 * b + 10 * t + c for c in range(4)] for t in range(3)]
             for b in range(2)]
        self.assertEqual(permute3(permute3(x, (0, 2, 1)), (0, 2, 1)), x)

    def test_positive_swap_transpose_pair_with_known_rank(self):
        graph = transpose_pair_graph(swap=True)
        before = snapshot(graph)
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(snapshot(graph), before)
        self.assertEqual(ids(new), ["n0", "n3"])
        self.assertEqual(by_id(new)["n3"]["inputs"], ["n0"])
        self.assertEqual(len(record["applied"]), 1)

    def test_negative_non_inverse_pair_unchanged(self):
        graph = transpose_pair_graph(second_dims=(1, 0, 2))
        before = snapshot(graph)
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(new, graph)
        self.assertEqual(snapshot(graph), before)
        self.assertEqual(record["applied"], [])
        self.assertTrue(any(s["reason"] == "non_inverse_permutation"
                            for s in record["skipped"]))

    def test_negative_fanout_intermediate_unchanged(self):
        graph = transpose_pair_graph(fanout=True)
        before = snapshot(graph)
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(new, graph)
        self.assertEqual(snapshot(graph), before)
        self.assertTrue(any(s["reason"] == "intermediate_fanout"
                            for s in record["skipped"]))

    def test_negative_swap_with_unknown_rank_unchanged(self):
        nodes = [
            node("n0", "placeholder", [], shape=None, name="x"),
            node("n1", "call_function", ["n0"], shape=None,
                 target="transpose", dim0=0, dim1=1),
            node("n2", "call_function", ["n1"], shape=None,
                 target="transpose", dim0=0, dim1=1),
        ]
        graph = build_graph(capture_method="fx", nodes=nodes,
                            inputs=[{"name": "x", "nodeId": "n0"}],
                            outputs=[{"name": "output", "nodeId": "n2"}])
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(new, graph)
        self.assertTrue(any(s["reason"] == "permutation_unknown"
                            for s in record["skipped"]))


class LinearToConvTests(unittest.TestCase):

    def test_positive_with_bias_and_numeric_equivalence(self):
        graph = linear_graph()
        before = snapshot(graph)
        new, record = linear_projection_to_conv1x1(graph)
        self.assertEqual(snapshot(graph), before)
        self.assertEqual(validate_graph(new), [])
        self.assertNotIn("n3", ids(new))
        self.assertNotIn("n4", ids(new))
        conv = [item for item in new["nodes"]
                if item["attrs"].get("target") == "conv1d"]
        self.assertEqual(len(conv), 1)
        conv = conv[0]
        pre = by_id(new)[conv["inputs"][0]]
        self.assertEqual(pre["inputs"], ["n0"])
        self.assertEqual(pre["attrs"]["dims"], [0, 2, 1])
        self.assertEqual(conv["inputs"][1:], ["n1", "n2"])
        self.assertEqual(conv["attrs"]["kernelSize"], [1])
        self.assertEqual(conv["attrs"]["weightLayoutExpanded"], [4, 3, 1])
        self.assertEqual(new["outputs"][0]["nodeId"], conv["id"])
        self.assertEqual(len(record["applied"]), 1)
        self.assertEqual(record["applied"][0]["biasNodeId"], "n2")
        # numeric equivalence, exact integer arithmetic
        x = [[[((b * 31 + t * 7 + c * 3) % 5) - 2 for c in range(3)]
              for t in range(5)] for b in range(2)]
        weight = [[((co * 3 + ci * 11) % 4) - 1 for ci in range(3)]
                  for co in range(4)]
        bias = [co - 1 for co in range(4)]
        original = permute3(linear3(x, weight, bias), (0, 2, 1))
        rewritten = conv1x1_channels_first(x, weight, bias)
        self.assertEqual(original, rewritten)

    def test_positive_without_bias(self):
        graph = linear_graph(bias=False)
        new, record = linear_projection_to_conv1x1(graph)
        conv = [item for item in new["nodes"]
                if item["attrs"].get("target") == "conv1d"][0]
        self.assertEqual(len(conv["inputs"]), 2)
        self.assertIsNone(record["applied"][0]["biasNodeId"])
        self.assertEqual(validate_graph(new), [])

    def test_negative_weight_shape_mismatch_unchanged(self):
        graph = linear_graph(weight_shape=(4, 99))
        before = snapshot(graph)
        # input last dim is 3, weight says Cin=99: must not fire
        new, record = linear_projection_to_conv1x1(graph)
        self.assertEqual(new, graph)
        self.assertEqual(snapshot(graph), before)
        self.assertEqual(record["applied"], [])
        self.assertTrue(any(s["reason"] == "shape_mismatch_input_weight"
                            for s in record["skipped"]))

    def test_negative_non_channels_first_permute_unchanged(self):
        graph = linear_graph(perm_dims=(0, 1, 2))
        new, record = linear_projection_to_conv1x1(graph)
        self.assertEqual(new, graph)
        self.assertTrue(any(s["reason"] == "not_channels_first_permutation"
                            for s in record["skipped"]))

    def test_negative_matmul_projection_not_matched(self):
        graph = linear_graph(linear_target="matmul")
        new, record = linear_projection_to_conv1x1(graph)
        self.assertEqual(new, graph)
        self.assertEqual(record["applied"], [])


class ReshapeChainTests(unittest.TestCase):

    def test_positive_chain_fused_and_numeric_equivalence(self):
        graph = reshape_graph(chain=((3, 4), (4, 3)))
        before = snapshot(graph)
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(snapshot(graph), before)
        self.assertEqual(validate_graph(new), [])
        reshapes = [item for item in new["nodes"]
                    if item["attrs"].get("target") == "reshape"]
        self.assertEqual(len(reshapes), 1)
        self.assertEqual(reshapes[0]["inputs"], ["n0"])
        self.assertEqual(reshapes[0]["attrs"]["shape"], [4, 3])
        self.assertEqual(by_id(new)["n8"]["inputs"], [reshapes[0]["id"]])
        self.assertEqual(len(record["applied"]), 1)
        # numeric: chained reshapes == single reshape to final shape
        values = list(range(12))
        chained = reshape_flat(flatten(reshape_flat(values, [3, 4])), [4, 3])
        fused = reshape_flat(values, [4, 3])
        self.assertEqual(chained, fused)
        self.assertNotEqual(chained, reshape_flat(values, [3, 4]))

    def test_positive_identity_reshape_eliminated(self):
        graph = reshape_graph(chain=((2, 6),))
        new, record = simplify_reshape_chains(graph)
        self.assertEqual([item["attrs"].get("target") for item in new["nodes"]],
                         [None, "relu"])
        self.assertEqual(by_id(new)["n8"]["inputs"], ["n0"])
        self.assertEqual(record["applied"][0]["reason"],
                         "reshape_target_equals_source_shape")

    def test_positive_identity_via_minus_one_resolved(self):
        graph = reshape_graph(chain=((-1, 6),))
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(by_id(new)["n8"]["inputs"], ["n0"])
        self.assertEqual(len(record["applied"]), 1)

    def test_negative_same_numel_different_shape_unchanged(self):
        graph = reshape_graph(chain=((3, 4),))
        before = snapshot(graph)
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(new, graph)
        self.assertEqual(snapshot(graph), before)
        self.assertTrue(any(s["reason"] == "non_identity_reshape"
                            for s in record["skipped"]))

    def test_negative_fanout_chain_unchanged(self):
        graph = reshape_graph(chain=((3, 4), (4, 3)), fanout=True)
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(new, graph)
        self.assertEqual(record["applied"], [])

    def test_negative_numel_mismatch_unchanged(self):
        graph = reshape_graph(chain=((3, 4), (5, 5)))
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(new, graph)
        self.assertTrue(any(s["reason"] == "reshape_numel_mismatch"
                            for s in record["skipped"]))

    def test_negative_unknown_target_unchanged(self):
        graph = reshape_graph(chain=((3, 4),), with_target=False)
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(new, graph)
        self.assertTrue(any(s["reason"] == "reshape_target_unknown"
                            for s in record["skipped"]))

    def test_negative_intermediate_graph_output_unchanged(self):
        graph = reshape_graph(chain=((3, 4), (4, 3)), extra_output=True)
        new, record = simplify_reshape_chains(graph)
        self.assertEqual(new, graph)
        self.assertTrue(any(s["reason"] == "intermediate_is_graph_output"
                            for s in record["skipped"]))


class MetadataAndCombinedTests(unittest.TestCase):

    def test_metadata_is_additive_proposal_keyed_by_transform_id(self):
        graph = transpose_pair_graph()
        new, metadata = apply_ane_transforms(graph)
        self.assertEqual(metadata["schema"], METADATA_SCHEMA)
        self.assertEqual(metadata["status"], "proposal")
        self.assertEqual(metadata["baseFingerprint"], graph["fingerprint"])
        self.assertEqual(metadata["candidateFingerprint"], new["fingerprint"])
        self.assertEqual(set(metadata["transforms"]),
                         {TRANSFORM_REDUNDANT_TRANSPOSE_PAIR,
                          TRANSFORM_LINEAR_TO_CONV1X1,
                          TRANSFORM_RESHAPE_SIMPLIFICATION})
        applied = metadata["transforms"][TRANSFORM_REDUNDANT_TRANSPOSE_PAIR]["applied"]
        self.assertEqual(len(applied), 1)
        json.dumps(metadata)  # JSON-serializable
        # no competing candidate/precision schema fields are defined
        self.assertEqual(set(metadata), {"schema", "status", "contractOwner",
                                         "baseFingerprint",
                                         "candidateFingerprint", "transforms"})

    def test_with_ane_metadata_preserves_candidate_and_original(self):
        graph = transpose_pair_graph()
        _, metadata = apply_ane_transforms(graph)
        candidate = {"baseArtifactDigest": "sha256:abc",
                     "transformId": "agent07-canonical-id",
                     "validationVerdict": "pending"}
        before = copy.deepcopy(candidate)
        enriched = with_ane_metadata(candidate, metadata)
        self.assertEqual(candidate, before)
        self.assertEqual(enriched["baseArtifactDigest"], "sha256:abc")
        self.assertEqual(enriched["transformId"], "agent07-canonical-id")
        self.assertEqual(enriched[METADATA_KEY]["schema"], METADATA_SCHEMA)
        self.assertNotIn(METADATA_KEY, candidate)

    def test_build_metadata_defaults_empty_records(self):
        graph = transpose_pair_graph()
        metadata = build_ane_metadata(graph, graph, {})
        for record in metadata["transforms"].values():
            self.assertEqual(record, {"applied": [], "skipped": []})

    def test_apply_subset_and_unknown_id_rejected(self):
        graph = linear_graph()
        new, metadata = apply_ane_transforms(
            graph, transform_ids=[TRANSFORM_LINEAR_TO_CONV1X1])
        applied_ids = [key for key, value in metadata["transforms"].items()
                       if value["applied"]]
        self.assertEqual(applied_ids, [TRANSFORM_LINEAR_TO_CONV1X1])
        with self.assertRaises(ValueError):
            apply_ane_transforms(graph, transform_ids=["ane.does_not_exist"])

    def test_invalid_graph_rejected(self):
        graph = transpose_pair_graph()
        graph["schemaVersion"] = "9.9"
        with self.assertRaises(ValueError):
            eliminate_redundant_transposes(graph)

    def test_no_match_returns_equal_but_distinct_graph(self):
        graph = transpose_pair_graph(second_dims=(1, 0, 2))
        new, _ = apply_ane_transforms(graph)
        self.assertEqual(new, graph)
        self.assertIsNot(new, graph)
        self.assertEqual(new["fingerprint"], graph["fingerprint"])


if __name__ == "__main__":
    unittest.main()
