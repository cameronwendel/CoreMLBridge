"""No network or pretrained checkpoints required."""

import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from bridge.encoders import _trace, convert, validate_config


class EncoderPreflightTests(unittest.TestCase):
    def test_encoder_limits(self):
        validate_config({"model_type": "bert"}, "embedding", 512)
        roberta = {"model_type": "roberta", "max_position_embeddings": 514}
        validate_config(roberta, "embedding", 512)
        for length in (1, 513, 514):
            with self.subTest(length=length), self.assertRaises(ValueError):
                validate_config(roberta, "embedding", length)

    def test_rejects_unsupported_weights_and_heads(self):
        for override in (
            {"model_type": "llama"},
            {"is_decoder": True},
            {"quantization_config": {"bits": 4}},
            {"transformers_weights": "../other.safetensors"},
            {"architectures": ["BertForTokenClassification"]},
            {"num_labels": 1},
            {"id2label": {"0": "cat", "3": "dog"}},
            {"problem_type": "multi_label_classification"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config({"model_type": "bert", **override}, "classification", 8)


def _tiny_classifier(family, snapshot):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    torch.manual_seed(29)
    config = AutoConfig.for_model(
        family,
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
        id2label={1: "yes", 0: "no"},
        **({"hidden_dim": 32} if family == "distilbert" else {"intermediate_size": 32}),
    )
    model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")
    model.eval().save_pretrained(snapshot, safe_serialization=True)
    return model


def _probes(model, task):
    """Independent references for both padded and full sequences."""
    import torch

    for count in (4, 8):
        ids = torch.tensor([[5, 8, 9, 6, 3, 4, 2, 7]], dtype=torch.int32)
        ids[:, count:] = model.config.pad_token_id
        mask = torch.ones_like(ids)
        mask[:, count:] = 0
        with torch.no_grad():
            if task == "classification":
                expected = model(input_ids=ids, attention_mask=mask).logits
            else:
                hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
                pooled = hidden[:, :count].mean(1)
                expected = pooled / pooled.norm(dim=1, keepdim=True)
        yield ids, mask, expected


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("torch", "transformers", "safetensors")),
    "PyTorch and Transformers are required for tracing",
)
class EncoderExportTests(unittest.TestCase):
    def test_incomplete_weights_cannot_silently_create_random_classifier(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            _tiny_classifier("bert", snapshot)
            file = snapshot / "model.safetensors"
            weights = load_file(file)
            del weights["classifier.weight"]
            file.unlink()
            save_file(weights, file, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "classification weights"):
                _trace(snapshot, "classification", 8, lambda _: None)

    def test_trace_matches_original_models(self):
        import torch

        for family in ("bert", "distilbert", "roberta", "electra", "deberta-v2"):
            with tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                model = _tiny_classifier(family, snapshot)
                for task in ("classification", "embedding"):
                    with self.subTest(family=family, task=task):
                        trace, labels = _trace(snapshot, task, 8, lambda _: None)
                        self.assertEqual(labels, ["no", "yes"] if task == "classification" else [])
                        for ids, mask, expected in _probes(model, task):
                            torch.testing.assert_close(trace(ids, mask), expected)

    @unittest.skipUnless(
        sys.platform == "darwin" and find_spec("coremltools"),
        "Core ML prediction requires macOS and coremltools",
    )
    def test_coreml_predictions_match_torch(self):
        import coremltools as ct
        import numpy as np

        for family in ("bert", "distilbert", "roberta"):
            with tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                model = _tiny_classifier(family, snapshot)
                for task in ("classification", "embedding"):
                    with self.subTest(family=family, task=task):
                        dest = snapshot / task
                        convert(snapshot, dest, task, 8, lambda _: None)
                        exported = ct.models.MLModel(
                            str(dest / "Model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY
                        )
                        output = "logits" if task == "classification" else "embedding"
                        for ids, mask, expected in _probes(model, task):
                            result = exported.predict({
                                "input_ids": ids.numpy(), "attention_mask": mask.numpy()
                            })
                            np.testing.assert_allclose(
                                result[output], expected.numpy(), rtol=0.02, atol=0.002
                            )
