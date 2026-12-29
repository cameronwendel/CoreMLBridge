"""Execute original and rewritten graph nodes with real FP32/FP16 tensors.

These tests check algebra and encoded attributes, not Core ML lowering, ANE
placement, or performance. All tensors and models are generated locally.
"""
import copy
import unittest

import torch
import torch.nn.functional as F

from bridge.ane_opt import (eliminate_redundant_transposes,
                            linear_projection_to_conv1x1,
                            simplify_reshape_chains)
from bridge.graph import build_graph
from test_ane_opt import (D, F as fixed, linear_graph, node, reshape_graph,
                          transpose_pair_graph)


def execute(graph, inputs):
    """Interpret node wiring and attributes rather than transform records."""
    values = dict(inputs)
    for n in graph["nodes"]:
        if n["op"] == "placeholder":
            continue
        args = [values[x] for x in n["inputs"]]
        attrs = n["attrs"]
        target = attrs["target"]
        if target == "permute":
            result = args[0].permute(*attrs["dims"])
        elif target == "transpose":
            result = args[0].transpose(attrs["dim0"], attrs["dim1"])
        elif target == "reshape":
            result = args[0].reshape(*attrs["shape"])
        elif target == "relu":
            result = F.relu(args[0])
        elif target == "linear":
            result = F.linear(*args)
        elif target == "conv1d":
            weight = args[1].reshape(*attrs["weightLayoutExpanded"])
            bias = args[2] if len(args) > 2 else None
            result = F.conv1d(args[0], weight, bias, stride=attrs["stride"],
                              padding=attrs["padding"])
            assert attrs["kernelSize"] == list(weight.shape[2:])
            assert attrs["weightLayoutInput"] == list(args[1].shape)
        else:
            raise AssertionError(f"unhandled graph target {target}")
        values[n["id"]] = result
    return [values[entry["nodeId"]] for entry in graph["outputs"]]


class TensorEquivalenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def check_graph(self, graph, transform, tensors):
        before = copy.deepcopy(graph)
        transformed, record = transform(graph)
        self.assertTrue(record["applied"])
        self.assertEqual(graph, before)
        actual = execute(transformed, tensors)
        expected = execute(graph, tensors)
        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected):
            self.assertEqual(a.shape, e.shape)
            if a.dtype == torch.float16:
                torch.testing.assert_close(a, e, rtol=2e-3, atol=2e-3)
            else:
                torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-6)

    def test_inverse_permute_and_swap(self):
        for dtype in (torch.float32, torch.float16):
            for swap in (False, True):
                with self.subTest(dtype=dtype, swap=swap):
                    self.check_graph(transpose_pair_graph(swap=swap),
                                     eliminate_redundant_transposes,
                                     {"n0": torch.randn(2, 3, 4, dtype=dtype)})

    def test_linear_to_conv1x1_with_and_without_bias(self):
        for dtype in (torch.float32, torch.float16):
            for bias in (False, True):
                for batch in (1, 3):
                    with self.subTest(dtype=dtype, bias=bias, batch=batch):
                        tensors = {"n0": torch.randn(batch, 5, 3, dtype=dtype),
                                   "n1": torch.randn(4, 3, dtype=dtype)}
                        if bias:
                            tensors["n2"] = torch.randn(4, dtype=dtype)
                        self.check_graph(linear_graph(bias=bias), linear_projection_to_conv1x1, tensors)

    def test_reshape_fusion_and_identity(self):
        for dtype in (torch.float32, torch.float16):
            for chain in (((3, 4), (4, 3)), ((3, 4), (2, 6)), ((-1, 4), (4, -1))):
                with self.subTest(dtype=dtype, chain=chain):
                    self.check_graph(reshape_graph(chain=chain), simplify_reshape_chains,
                                     {"n0": torch.randn(2, 6, dtype=dtype)})

    def test_invalid_swap_dimensions_are_not_silently_wrapped(self):
        graph = transpose_pair_graph(swap=True)
        for n in graph["nodes"]:
            if n["attrs"].get("target") == "transpose":
                n["attrs"]["dim0"] = 3
        transformed, record = eliminate_redundant_transposes(graph)
        self.assertFalse(record["applied"])
        self.assertEqual(graph, transformed)
        with self.assertRaises((IndexError, RuntimeError)):
            execute(graph, {"n0": torch.randn(2, 3, 4)})

    def test_unknown_numel_does_not_drop_intermediate_constraint(self):
        nodes = [node("x", "placeholder", [], shape=[D("batch"), fixed(4)], name="x"),
                 node("r1", "call_function", ["x"], shape=[fixed(2), fixed(4)],
                      target="reshape"),
                 node("r2", "call_function", ["r1"], shape=None,
                      target="reshape")]
        nodes[1]["attrs"]["shape"] = [2, 4]
        nodes[2]["attrs"]["shape"] = [-1]
        graph = build_graph(nodes=nodes, capture_method="fx",
                            inputs=[{"name": "x", "nodeId": "x"}],
                            outputs=[{"name": "out", "nodeId": "r2"}])
        transformed, record = simplify_reshape_chains(graph)
        self.assertFalse(record["applied"])
        self.assertEqual(graph, transformed)
        with self.assertRaises(RuntimeError):
            execute(transformed, {"x": torch.randn(3, 4)})
        self.assertEqual(execute(transformed, {"x": torch.randn(2, 4)})[0].shape,
                         torch.Size([8]))

    def test_incompatible_linear_shapes_are_not_rewritten(self):
        graph = linear_graph(weight_shape=(4, 2))
        transformed, record = linear_projection_to_conv1x1(graph)
        self.assertFalse(record["applied"])
        self.assertEqual(graph, transformed)
        with self.assertRaises(RuntimeError):
            execute(transformed, {"n0": torch.randn(1, 5, 3), "n1": torch.randn(4, 2),
                                  "n2": torch.randn(4)})


if __name__ == "__main__":
    unittest.main()
