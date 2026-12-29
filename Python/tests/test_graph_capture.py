import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bridge.graph import CaptureError, dumps_graph, loads_graph, validate_graph
from bridge.graph_capture import capture, capture_any, capture_onnx


class AttnLikeTiny(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        scores = self.q(x) @ self.k(x).transpose(-1, -2) / (x.shape[-1] ** 0.5)
        return self.out(torch.softmax(scores, dim=-1) @ self.v(x))


class VisionConvTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(64, 5)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv(x)), 2)
        return self.fc(x.flatten(1))


class AudioConvTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 4, 5, padding=2)
        self.fc = nn.Linear(32, 3)

    def forward(self, x):
        x = F.avg_pool1d(F.relu(self.conv(x)), 2)
        return self.fc(x.flatten(1))


class TwoBranchTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = VisionConvTiny()
        self.audio = AudioConvTiny()
        self.head = nn.Linear(8, 2)

    def forward(self, img, aud):
        joined = torch.cat([self.vision(img), self.audio(aud)], dim=-1)
        return self.head(joined)


class ZxqvUnseenGatedBlock(nn.Module):
    """Tiny gated depthwise architecture invented for this test only."""

    def __init__(self, channels=8):
        super().__init__()
        self.dw = nn.Conv1d(channels, channels, 5, padding=2, groups=channels)
        self.gate = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, 3)

    def forward(self, x):
        hidden = self.dw(x.transpose(1, 2)).transpose(1, 2)
        hidden = hidden * F.silu(self.gate(hidden))
        hidden = self.norm(hidden)
        return self.head(hidden.mean(dim=1))


class DataDependentTiny(nn.Module):
    def forward(self, x):
        return x * 2 if x.sum().item() > 0 else x * 3


FIXTURES = {
    "attention-like": lambda: (AttnLikeTiny().eval(), (torch.randn(2, 3, 8),)),
    "vision-conv": lambda: (VisionConvTiny().eval(), (torch.randn(2, 3, 8, 8),)),
    "audio-conv": lambda: (AudioConvTiny().eval(), (torch.randn(2, 1, 16),)),
    "two-branch": lambda: (TwoBranchTiny().eval(),
                           (torch.randn(2, 3, 8, 8), torch.randn(2, 1, 16))),
}


class CaptureComparisonTests(unittest.TestCase):
    def test_fx_export_torchscript_capture_every_fixture(self):
        for label, make in FIXTURES.items():
            module, args = make()
            for method in ("fx", "torch.export", "torchscript"):
                with self.subTest(fixture=label, method=method):
                    graph = capture(module, args, method=method)
                    self.assertEqual(validate_graph(graph), [])
                    self.assertEqual(graph["capture"]["method"], method)
                    self.assertTrue(graph["fingerprint"].startswith("cgf1:"))
                    self.assertTrue(graph["inputs"])
                    self.assertTrue(graph["outputs"])
                    self.assertTrue(graph["state"])
                    loaded = loads_graph(dumps_graph(graph))
                    self.assertEqual(loaded["fingerprint"], graph["fingerprint"])

    def test_fx_two_example_shape_comparison_marks_dynamic(self):
        module, args = FIXTURES["vision-conv"]()
        graph = capture(module, args, method="fx",
                        alt_args=(torch.randn(3, 3, 8, 8),),
                        dynamic_input_dims={"x": {0: "batch"}})
        self.assertEqual(graph["inputs"][0]["shape"][0], {"dynamic": "batch"})
        self.assertEqual(graph["inputs"][0]["shape"][1], {"fixed": 3})
        conv = next(n for n in graph["nodes"] if n["op"] == "call_module")
        self.assertEqual(conv["shape"][0], {"dynamic": "batch"})

    def test_export_symbolic_batch_dim(self):
        from torch.export import Dim
        batch = Dim("batch", min=1, max=16)
        module, args = FIXTURES["attention-like"]()
        graph = capture(module, args, method="torch.export",
                        dynamic_shapes={"x": {0: batch}},
                        dynamic_dim_names={"s0": "batch"})
        self.assertEqual(graph["inputs"][0]["shape"][0], {"dynamic": "batch"})
        self.assertEqual(graph["inputs"][0]["shape"][1], {"fixed": 3})
        self.assertIn("q.weight", {s["name"] for s in graph["state"]})
        self.assertTrue(any(n["attrs"].get("stateName") == "q.weight"
                            for n in graph["nodes"]))

    def test_fx_multimodal_component_boundaries(self):
        module, args = FIXTURES["two-branch"]()
        graph = capture(module, args, method="fx")
        components = {c["id"] for c in graph["components"]}
        self.assertTrue({"vision", "audio"} <= components)
        self.assertTrue(any(b["source"] in ("vision", "audio")
                            for b in graph["boundaries"]))

    def test_torchscript_inputs_fixed_interior_unknown(self):
        module, args = FIXTURES["vision-conv"]()
        graph = capture(module, args, method="torchscript")
        self.assertEqual(graph["inputs"][0]["shape"][0], {"fixed": 2})
        self.assertTrue(any(n["op"] == "aten::relu" for n in graph["nodes"]))
        self.assertIn("conv.weight", {s["name"] for s in graph["state"]})

    def test_fingerprint_reproducible_same_module_twice(self):
        module, args = FIXTURES["vision-conv"]()
        for method in ("fx", "torch.export"):
            with self.subTest(method=method):
                first = capture(module, args, method=method)
                second = capture(module, args, method=method)
                self.assertEqual(first["fingerprint"], second["fingerprint"])

    def test_mil_capture_vision_ops_and_stability(self):
        module, args = FIXTURES["vision-conv"]()
        graph = capture(module, args, method="coreml-mil",
                        input_names=["input"])
        self.assertEqual(validate_graph(graph), [])
        ops = {n["op"] for n in graph["nodes"]}
        self.assertTrue({"conv", "relu", "max_pool"} <= ops)
        self.assertEqual(graph["inputs"][0]["dtype"], "float32")
        again = capture(module, args, method="coreml-mil",
                        input_names=["input"])
        self.assertEqual(graph["fingerprint"], again["fingerprint"])

    def test_onnx_structured_when_package_missing(self):
        module, args = FIXTURES["vision-conv"]()
        try:
            graph = capture_onnx(module, args)
        except CaptureError as exc:
            payload = exc.to_dict()
            self.assertEqual(payload["method"], "onnx")
            self.assertEqual(payload["phase"], "dependency")
            self.assertEqual(payload["causeType"], "ModuleNotFoundError")
        else:  # environments that do ship onnx must still normalize
            self.assertEqual(validate_graph(graph), [])

    def test_unseen_architecture_has_no_name_specific_code(self):
        module = ZxqvUnseenGatedBlock().eval()
        args = (torch.randn(2, 16, 8),)
        for method in ("fx", "torch.export"):
            with self.subTest(method=method):
                graph = capture(module, args, method=method)
                self.assertEqual(validate_graph(graph), [])
                first = graph["fingerprint"]
                self.assertEqual(first, capture(module, args, method=method)["fingerprint"])
        bridge_dir = Path(__file__).resolve().parent.parent / "bridge"
        sources = (bridge_dir / "graph.py").read_text() + \
            (bridge_dir / "graph_capture.py").read_text()
        for forbidden in ("Zxqv", "VisionConvTiny", "AttnLikeTiny",
                          "TwoBranchTiny", "DataDependentTiny"):
            self.assertNotIn(forbidden, sources)


class CaptureFailureTests(unittest.TestCase):
    def test_data_dependent_fx_and_export_fail_structured(self):
        module = DataDependentTiny().eval()
        args = (torch.randn(2, 3),)
        for method in ("fx", "torch.export"):
            with self.subTest(method=method):
                with self.assertRaises(CaptureError) as caught:
                    capture(module, args, method=method)
                payload = caught.exception.to_dict()
                self.assertEqual(payload["method"], method)
                self.assertEqual(payload["phase"], "trace")
                self.assertTrue(payload["reason"])

    def test_unknown_method_is_structured(self):
        module, args = FIXTURES["vision-conv"]()
        with self.assertRaises(CaptureError) as caught:
            capture(module, args, method="teleport")
        self.assertEqual(caught.exception.to_dict()["phase"], "validate")

    def test_capture_any_falls_back_with_attempts(self):
        module = DataDependentTiny().eval()
        graph, attempts = capture_any(module, (torch.randn(2, 3),),
                                      methods=("fx", "torchscript"))
        self.assertEqual(graph["capture"]["method"], "torchscript")
        self.assertEqual([(a["method"], a["status"]) for a in attempts],
                         [("fx", "failed"), ("torchscript", "ok")])
        self.assertEqual(attempts[0]["error"]["error"], "CaptureError")


if __name__ == "__main__":
    unittest.main()
