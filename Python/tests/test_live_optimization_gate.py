"""Promotion checks for the app's weight-compression path (offline fakes)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from bridge.optimization import _text_task_check, optimize


class TextTaskChecks(unittest.TestCase):
    def test_classification_label_flip_is_rejected(self):
        baseline = [[0.01, 0.0]] * 8
        candidate = [row[:] for row in baseline]
        candidate[3] = [-0.01, 0.0]
        with self.assertRaisesRegex(ValueError, "labelAgreement"):
            _text_task_check("classification", baseline, candidate)

    def test_invalid_and_ambiguous_embedding_outputs_fail(self):
        zero = [[0.0, 0.0]] * 8
        with self.assertRaisesRegex(ValueError, "zero norm"):
            _text_task_check("embedding", zero, zero)
        tied = [[1.0, 0.0]] * 8
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            _text_task_check("embedding", tied, tied)
        with self.assertRaisesRegex(ValueError, "shape"):
            _text_task_check("classification", [[1.0]] * 8, [[1.0]] * 8)

    def test_classification_agreement_passes(self):
        rows = [[float(i), 1.0] for i in range(8)]
        self.assertIn("all labels matched", _text_task_check("classification", rows, rows))

    def test_embedding_retrieval_agreement_passes(self):
        rows = np.random.default_rng(7).normal(size=(8, 5))
        self.assertIn("all top retrieval results matched", _text_task_check("embedding", rows, rows))


class PromotionChecks(unittest.TestCase):
    def test_held_out_label_flip_leaves_original_and_no_candidate(self):
        import coremltools as ct
        import coremltools.optimize.coreml as cto
        from bridge import encoders, pipeline

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "original"
            (folder / "source").mkdir(parents=True)
            (folder / "source" / "config.json").write_text("{}")
            (folder / "source" / "model.safetensors").write_bytes(b"source")
            (folder / "Model.mlpackage").mkdir()
            (folder / "Model.mlpackage" / "Manifest.json").write_text("original")
            (folder / "tokenizer.json").write_text("original tokenizer")
            manifest = {"task": "classification", "length": 4, "vocabSize": 100, "padID": 0}
            (folder / "bridge.json").write_text(json.dumps(manifest))
            before = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

            class Traced:
                def __call__(self, ids, mask):
                    return torch.tensor([[0.01, 0.0]])

            class FakeModel:
                def get_spec(self):
                    op = SimpleNamespace(type="constexpr_affine_dequantize")
                    block = SimpleNamespace(operations=[op])
                    fn = SimpleNamespace(block_specializations={"block": block})
                    return SimpleNamespace(mlProgram=SimpleNamespace(functions={"main": fn}))

                def save(self, path):
                    Path(path).mkdir()

                def predict(self, inputs):
                    # The numerical tolerance passes, but one text label flips.
                    value = -0.01 if inputs["attention_mask"][0, 1] == 0 and inputs["input_ids"][0, 0] == 4 else 0.01
                    return {"logits": np.array([[value, 0.0]], dtype=np.float32)}

            class Tokenizer:
                def __init__(self):
                    self.count = 0
                def encode(self, text, add_special_tokens=True):
                    self.count += 1
                    return SimpleNamespace(ids=[self.count])

            fake = FakeModel()
            with patch.object(encoders, "_trace", return_value=(Traced(), None)), \
                 patch.object(pipeline, "tokenizer", return_value=Tokenizer()), \
                 patch.object(ct.models, "MLModel", return_value=fake), \
                 patch.object(cto, "linear_quantize_weights", return_value=fake):
                with self.assertRaisesRegex(ValueError, "labelAgreement"):
                    optimize({"folder": str(folder), "library": str(root / "library"), "precision": "int8"}, lambda _: None)
            after = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            self.assertEqual(list((root / "library").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
