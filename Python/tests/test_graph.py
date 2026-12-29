import json
import unittest
from types import SimpleNamespace

from bridge.graph import (CaptureError, build_graph, dumps_graph,
                          fingerprint_graph, loads_graph, validate_graph,
                          workload_fingerprint_v2)
from bridge.graph_capture import graph_from_onnx_proto


def manual_graph():
    return build_graph(
        capture_method="fx",
        nodes=[
            {"id": "n0", "op": "placeholder", "inputs": [],
             "attrs": {"name": "x"}, "dtype": "float32",
             "shape": [{"dynamic": "batch"}, {"fixed": 4}],
             "component": "vision"},
            {"id": "n1", "op": "call_function", "inputs": ["n0"],
             "attrs": {"target": "relu"}, "dtype": "float32",
             "shape": [{"dynamic": "batch"}, {"fixed": 4}],
             "component": "vision"},
            {"id": "n2", "op": "call_module", "inputs": ["n1"],
             "attrs": {"target": "head"}, "dtype": "float32",
             "shape": [{"unknown": True}],
             "component": "head"},
        ],
        inputs=[{"name": "x", "nodeId": "n0"}],
        outputs=[{"name": "output", "nodeId": "n2"}],
        state=[{"name": "head.weight", "kind": "parameter",
                "dtype": "float32", "shape": [1, 4]}],
    )


class GraphSchemaTests(unittest.TestCase):
    def test_dim_states_are_distinct_after_json_round_trip(self):
        graph = manual_graph()
        loaded = loads_graph(dumps_graph(graph))
        dims = loaded["nodes"][0]["shape"]
        self.assertEqual(dims[0], {"dynamic": "batch"})
        self.assertEqual(dims[1], {"fixed": 4})
        self.assertEqual(loaded["nodes"][2]["shape"], [{"unknown": True}])
        self.assertEqual(len({json.dumps(d, sort_keys=True) for d in
                              (dims[0], dims[1], loaded["nodes"][2]["shape"][0])}), 3)

    def test_edges_components_and_boundaries_are_derived(self):
        graph = manual_graph()
        self.assertEqual(graph["schemaVersion"], "0.1")
        self.assertEqual(graph["capture"]["method"], "fx")
        self.assertEqual(graph["edges"], [
            {"from": "n0", "to": "n1", "inputIndex": 0},
            {"from": "n1", "to": "n2", "inputIndex": 0},
        ])
        self.assertEqual({c["id"] for c in graph["components"]}, {"vision", "head"})
        self.assertEqual(graph["boundaries"],
                         [{"source": "vision", "target": "head"}])
        self.assertEqual(validate_graph(graph), [])

    def test_fingerprint_reproducible_and_sensitive(self):
        first, second = manual_graph(), manual_graph()
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(first["fingerprint"], fingerprint_graph(second))
        changed = manual_graph()
        changed["nodes"][0]["shape"] = [{"fixed": 2}, {"fixed": 4}]
        self.assertNotEqual(fingerprint_graph(changed), first["fingerprint"])

    def test_validation_rejects_bad_dims_refs_and_schema(self):
        graph = manual_graph()
        graph["nodes"][0]["shape"] = [{"fixed": 2, "dynamic": "batch"}]
        self.assertTrue(any("exactly one of" in e for e in validate_graph(graph)))
        graph = manual_graph()
        graph["nodes"][1]["inputs"] = ["missing"]
        self.assertTrue(any("not a node id" in e for e in validate_graph(graph)))
        graph = manual_graph()
        graph["schemaVersion"] = "9.9"
        with self.assertRaises(ValueError):
            loads_graph(json.dumps(graph))

    def test_wf2_proposal_is_stable_and_content_free(self):
        graph = manual_graph()
        result = workload_fingerprint_v2(graph)
        self.assertTrue(result["key"].startswith("wf2:"))
        self.assertEqual(result["status"], "proposal")
        self.assertEqual(result["key"], workload_fingerprint_v2(graph)["key"])
        self.assertNotIn("head", result["key"])
        self.assertNotIn("vision", json.dumps(result["features"]))

    def test_capture_error_is_structured(self):
        error = CaptureError("fx", "trace", "boom", cause=RuntimeError("bad"),
                             module_type="Tiny")
        payload = error.to_dict()
        self.assertEqual(payload["error"], "CaptureError")
        self.assertEqual(payload["method"], "fx")
        self.assertEqual(payload["phase"], "trace")
        self.assertEqual(payload["causeType"], "RuntimeError")
        json.dumps(payload)


def _vt(name, dims, elem_type=1):
    dim_objs = [SimpleNamespace(dim_value=value if isinstance(value, int) else 0,
                                dim_param=value if isinstance(value, str) else "")
                for value in dims]
    return SimpleNamespace(
        name=name,
        type=SimpleNamespace(tensor_type=SimpleNamespace(
            shape=SimpleNamespace(dim=dim_objs), elem_type=elem_type)))


class OnnxProtoNormalizationTests(unittest.TestCase):
    def test_fake_proto_dims_state_and_ops(self):
        weight = _vt("weight", [4, 3], elem_type=1)
        weight.dims = [4, 3]
        weight.data_type = 1
        proto = SimpleNamespace(graph=SimpleNamespace(
            node=[SimpleNamespace(name="conv1", op_type="Conv", domain="",
                                  input=["x", "weight"], output=["y"],
                                  attribute=[])],
            input=[_vt("x", ["batch", 3])],
            output=[_vt("y", [4])],
            initializer=[weight],
            value_info=[_vt("y", [0])],
        ))
        graph = graph_from_onnx_proto(proto)
        self.assertEqual(graph["capture"]["method"], "onnx")
        self.assertEqual(validate_graph(graph), [])
        self.assertEqual(graph["state"][0]["name"], "weight")
        self.assertEqual(graph["inputs"][0]["shape"],
                         [{"dynamic": "batch"}, {"fixed": 3}])
        self.assertEqual(graph["nodes"][-1]["op"], "Conv")
        # The value_info entry for y carries an unknown dim (dim neither set).
        self.assertEqual(graph["nodes"][-1]["shape"], [{"unknown": True}])


if __name__ == "__main__":
    unittest.main()
