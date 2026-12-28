"""Offline parity checks for the direct encoder exporter without coremltools."""

import json
import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from bridge import bert_native
from native_predictions import coreml_predictions


class DirectBertPreflightTests(unittest.TestCase):
    def test_requires_standard_unpruned_encoders(self):
        raw = dict(model_type="bert", hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                   intermediate_size=32, vocab_size=32, max_position_embeddings=16)
        for task in ("embedding", "classification"):
            bert_native.validate_config(raw, task, 8)
            for change in ({"hidden_act": "relu"}, {"position_embedding_type": "relative_key"},
                           {"model_type": "t5"}, {"pruned_heads": {"0": [0]}},
                           {"hidden_size": 15}, {"type_vocab_size": 0}, {"layer_norm_eps": 0.0}):
                with self.subTest(task=task, change=change), self.assertRaises(ValueError):
                    bert_native.validate_config({**raw, **change}, task, 8)
        with self.assertRaisesRegex(ValueError, "protobuf size limit"):
            bert_native.validate_config({**raw, "vocab_size": 2**28}, "embedding", 8)
        self.assertFalse(bert_native.supports_config({"model_type": "distilbert", "activation": "relu"},
                                                     "classification"))
        self.assertFalse(bert_native.supports_config(raw, "generation"))


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("torch", "transformers", "safetensors", "numpy")),
    "Requires PyTorch and Transformers to create reference checkpoints",
)
class DirectBertTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def make_classifier(self, family="bert"):
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification

        self.snapshot = self.root / family
        torch.manual_seed(8239)
        config = AutoConfig.for_model(
            family, vocab_size=32, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, max_position_embeddings=16,
            id2label={2: "third", 1: "middle", 0: "first"},
            **({"hidden_dim": 32} if family == "distilbert" else {"intermediate_size": 32}),
        )
        self.model = AutoModelForSequenceClassification.from_config(config).eval()
        self.model.save_pretrained(self.snapshot, safe_serialization=True)

    def export(self, task):
        return bert_native.convert(self.snapshot, self.snapshot / task, task, 8, lambda _: None)

    def test_incomplete_head_and_invalid_weights_are_rejected(self):
        from safetensors.torch import save_file

        self.make_classifier()
        weights = self.snapshot / "model.safetensors"
        for key in ("classifier.bias", "bert.pooler.dense.weight"):
            with self.subTest(key=key):
                tensors = self.model.state_dict()
                del tensors[key]
                save_file(tensors, weights)
                with self.assertRaisesRegex(ValueError, "Missing BERT weight"):
                    self.export("classification")
        tensors = self.model.state_dict()
        tensors["classifier.weight"][0, 0] = float("nan")
        save_file(tensors, weights)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.export("classification")
        self.assertFalse((self.snapshot / "classification").exists())

    @unittest.skipUnless(find_spec("ml_dtypes"), "BF16 requires ml-dtypes")
    def test_bfloat16_and_default_labels(self):
        self.make_classifier()
        self.model.bfloat16().save_pretrained(self.snapshot, safe_serialization=True)
        config = self.snapshot / "config.json"
        raw = json.loads(config.read_text())
        del raw["id2label"]
        raw["num_labels"] = 3
        config.write_text(json.dumps(raw))
        metadata = self.export("classification")
        self.assertEqual(metadata["labels"], ["LABEL_0", "LABEL_1", "LABEL_2"])

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("swift"), "Needs macOS and Swift")
    def test_coreml_matches_pytorch_for_classification_and_embedding(self):
        import numpy as np
        import torch

        # Real IDs in masked positions catch ignored attention masks. The internal
        # pad token (1) also checks RoBERTa's separate position-index calculation.
        ids = torch.tensor([[13, 1, 21, 3, 4, 8, 2, 31]], dtype=torch.int32)
        masks = [[1] * n + [0] * (8 - n) for n in (1, 3, 8)]
        jobs, expected = [], []
        for family in ("bert", "distilbert", "roberta"):
            self.make_classifier(family)
            logits, embeddings = [], []
            with torch.no_grad():
                for mask in masks:
                    prefix = ids[:, :sum(mask)]
                    active = torch.ones_like(prefix)
                    logits.append(self.model(prefix, attention_mask=active).logits[0].tolist())
                    hidden = self.model.base_model(prefix, attention_mask=active).last_hidden_state
                    embeddings.append(torch.nn.functional.normalize(hidden.mean(1))[0].tolist())

            self.assertEqual(self.export("classification")["labels"], ["first", "middle", "third"])
            self.assertEqual(self.export("embedding")["labels"], [])
            for task, output in (("classification", "logits"), ("embedding", "embedding")):
                jobs.append(dict(package=str(self.snapshot / task / "Model.mlpackage"), output=output,
                                 ids=ids[0].tolist(), masks=masks))
            expected.extend([logits, embeddings])
        for job, actual, reference in zip(jobs, coreml_predictions(jobs), expected, strict=True):
            with self.subTest(package=job["package"]):
                np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-6)
