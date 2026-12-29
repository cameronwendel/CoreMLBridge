"""Live adapter graph capture using local traces and a fake Core ML sink."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from bridge import decoders, encoders
from bridge.graph import dumps_graph, loads_graph


class TinyText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, ids, mask):
        return self.proj((ids * mask).float())


class FakeModel:
    def save(self, path):
        Path(path).mkdir()


class LiveGraphTests(unittest.TestCase):
    def test_adapters_capture_the_trace_actually_converted(self):
        args = (torch.zeros((1, 4), dtype=torch.int32), torch.ones((1, 4), dtype=torch.int32))
        trace = torch.jit.trace(TinyText().eval(), args)
        for adapter, task, extra in ((encoders, "embedding", []), (decoders, "generation", [2])):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "config.json").write_text(json.dumps({"model_type": "bert"}))
                with patch.object(adapter, "_trace", return_value=(trace, extra)), \
                     patch("coremltools.convert", return_value=FakeModel()) as convert:
                    info = adapter.convert(root, root, task, 4, lambda _: None)
                self.assertIs(convert.call_args.args[0], trace)
                graph = info["graph"]
                self.assertEqual(graph["capture"]["method"], "torchscript")
                self.assertTrue(any(node["op"] == "aten::linear" for node in graph["nodes"]))
                self.assertEqual(loads_graph(dumps_graph(graph))["fingerprint"], graph["fingerprint"])

    def test_capture_failure_does_not_block_export(self):
        args = (torch.zeros((1, 4), dtype=torch.int32), torch.ones((1, 4), dtype=torch.int32))
        trace = torch.jit.trace(TinyText().eval(), args)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(decoders, "_trace", return_value=(trace, [])), \
                 patch("coremltools.convert", return_value=FakeModel()), \
                 patch("bridge.graph_capture.graph_from_torchscript", side_effect=RuntimeError("capture failed")):
                info = decoders.convert(root, root, "generation", 4, lambda _: None)
            self.assertIsNone(info["graph"])
            self.assertTrue((root / "Model.mlpackage").exists())

class ComponentGraphTests(unittest.TestCase):
    def test_permutation_metadata_and_concrete_shapes(self):
        from bridge.graph_capture import graph_from_torchscript
        class Permutations(torch.nn.Module):
            def forward(self, x):
                return x.permute(0, 2, 1).transpose(1, 2)
        args = (torch.randn(2, 3, 4),)
        traced = torch.jit.trace(Permutations(), args)
        graph = graph_from_torchscript(traced, args)
        perm = next(n for n in graph["nodes"] if n["op"] == "aten::permute")
        trans = next(n for n in graph["nodes"] if n["op"] == "aten::transpose")
        self.assertEqual(perm["attrs"]["dims"], [0, 2, 1])
        self.assertEqual(perm["shape"], [{"fixed": 2}, {"fixed": 4}, {"fixed": 3}])
        self.assertEqual((trans["attrs"]["dim0"], trans["attrs"]["dim1"]), (1, 2))
        self.assertEqual(trans["shape"], [{"fixed": 2}, {"fixed": 3}, {"fixed": 4}])

    def test_component_export_saves_graph_of_converted_trace(self):
        import numpy as np
        from bridge.component import export
        class Wrapper(torch.nn.Module):
            def forward(self, x):
                return x.permute(0, 2, 1)
        samples = [{"x": np.ones((1, 2, 3), np.float32)},
                   {"x": np.zeros((1, 2, 3), np.float32)}]
        class Saved:
            def predict(self, sample):
                return {"logits": sample["x"].transpose(0, 2, 1)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Model.mlpackage"
            with patch("coremltools.convert", return_value=FakeModel()) as convert, \
                 patch("coremltools.models.MLModel", return_value=Saved()):
                export(Wrapper(), samples, path, "logits")
            graph = loads_graph(path.with_suffix(".graph.json").read_text())
            self.assertTrue(any(n["op"] == "aten::permute" for n in graph["nodes"]))
            self.assertTrue(hasattr(convert.call_args.args[0], "inlined_graph"))
