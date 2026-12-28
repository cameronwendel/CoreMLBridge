"""Run real Core ML next-token prediction without installing coremltools."""

import json
import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from bridge import decoder_native
from bridge.decoders import SUPPORTED_MODELS
from native_predictions import coreml_predictions
from test_decoders import _tiny_decoder, _probes


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("torch", "transformers", "numpy", "safetensors")),
    "PyTorch and Transformers needed to create test checkpoints",
)
class DirectDecoderTests(unittest.TestCase):
    def test_invalid_decoder_fails_before_writing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            _tiny_decoder("llama", snapshot)
            config = snapshot / "config.json"
            raw = json.loads(config.read_text())
            for change in ({"num_key_value_heads": 3}, {"rms_norm_eps": 0}, {"head_dim": 3},
                           {"num_hidden_layers": 3}, {"hidden_act": "relu"}):
                with self.subTest(change=change):
                    config.write_text(json.dumps({**raw, **change}))
                    with self.assertRaises(ValueError):
                        decoder_native.convert(snapshot, snapshot, "generation", 8, lambda _: None)
                    self.assertFalse((snapshot / "Model.mlpackage").exists())

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("swift"), "Requires Swift and macOS")
    def test_native_scores_match_unpadded_pytorch(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            jobs, refs = [], []
            for family in SUPPORTED_MODELS:
                snapshot = Path(tmp) / family
                model = _tiny_decoder(family, snapshot)
                dest = snapshot / "export"
                result = decoder_native.convert(snapshot, dest, "generation", 8, lambda _: None)
                self.assertEqual(result, {"labels": [], "eos_token_ids": [2, 3]})
                probes = list(_probes(model))
                jobs.append(dict(package=str(dest / "Model.mlpackage"), output="logits",
                                 ids=probes[0][0][0].tolist(),
                                 masks=[mask[0].tolist() for _, mask, _ in probes]))
                refs.append([expected[0].tolist() for _, _, expected in probes])
            actual = coreml_predictions(jobs)
            for family, result, expected in zip(SUPPORTED_MODELS, actual, refs, strict=True):
                with self.subTest(family=family):
                    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=2e-6)
