"""Offline decoder tests using tiny, locally generated safetensors."""

import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from bridge.decoders import SUPPORTED_MODELS, _trace, convert, validate_config


class DecoderPreflightTests(unittest.TestCase):
    def test_config_and_context_limits(self):
        for family in SUPPORTED_MODELS:
            limit = "n_positions" if family == "gpt2" else "max_position_embeddings"
            raw = {"model_type": family, limit: 128}
            validate_config(raw, "generation", 128)
            for length in (1, 129):
                with self.subTest(family=family, length=length), self.assertRaises(ValueError):
                    validate_config(raw, "generation", length)
        validate_config({"model_type": "llama", "rope_scaling": {"rope_type": "llama3"}},
                        "generation", 128)
        validate_config({"model_type": "qwen2", "use_sliding_window": False, "sliding_window": 32768},
                        "generation", 128)

    def test_rejects_incompatible_checkpoints(self):
        for override in (
            {"model_type": "t5"},
            {"architectures": ["GPT2ForSequenceClassification"]},
            {"is_encoder_decoder": True},
            {"add_cross_attention": True},
            {"scale_attn_weights": False},
            {"quantization": {"bits": 4}},
            {"transformers_weights": "../other.safetensors"},
            {"model_type": "qwen2", "layer_types": ["full_attention", "sliding_attention"]},
            {"model_type": "llama", "rope_scaling": {"type": "dynamic"}},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config({"model_type": "gpt2", **override}, "generation", 8)
        with self.assertRaises(ValueError):
            validate_config({"model_type": "llama"}, "classification", 8)


def _tiny_decoder(family, snapshot):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(43)
    config = AutoConfig.for_model(
        family,
        vocab_size=48,
        max_position_embeddings=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        bos_token_id=1,
        eos_token_id=2,
        **(dict(embedding_multiplier=2.5, attention_multiplier=0.25,
                residual_multiplier=0.7, logits_scaling=1.5) if family == "granite" else {}),
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    model.generation_config.eos_token_id = [2, 3]
    model.save_pretrained(snapshot, safe_serialization=True)
    return model


def _probes(model):
    import torch

    # Leave nonzero tokens in the padded tail to test causality independently.
    ids = torch.tensor([[11, 13, 12, 25, 1, 4, 32, 17]], dtype=torch.int32)
    for n in (1, 3, 7, 8):
        mask = torch.ones_like(ids)
        mask[:, n:] = 0
        with torch.no_grad():
            expected = model(ids[:, :n], use_cache=False).logits[:, -1]
        yield ids, mask, expected


@unittest.skipUnless(
    all(find_spec(dep) for dep in ("torch", "transformers", "safetensors")),
    "PyTorch and Transformers are required for tracing",
)
class DecoderExportTests(unittest.TestCase):
    def test_traced_scores_match_unpadded_source(self):
        import torch

        for family in SUPPORTED_MODELS:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                model = _tiny_decoder(family, snapshot)
                trace, eos = _trace(snapshot, "generation", 8, lambda _: None)
                self.assertEqual(eos, [2, 3])
                for ids, mask, expected in _probes(model):
                    torch.testing.assert_close(trace(ids, mask), expected)

    def test_transformers_registry_decoders(self):
        import torch

        for family in ("cohere", "gemma"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                model = _tiny_decoder(family, Path(tmp))
                trace, _ = _trace(Path(tmp), "generation", 8, lambda _: None)
                for ids, mask, expected in _probes(model):
                    torch.testing.assert_close(trace(ids, mask), expected)

    def test_incomplete_checkpoint_fails_before_export(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            _tiny_decoder("llama", snapshot)
            checkpoint = snapshot / "model.safetensors"
            weights = load_file(checkpoint)
            del weights["lm_head.weight"]
            checkpoint.unlink()
            save_file(weights, checkpoint, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "decoder weights"):
                _trace(snapshot, "generation", 8, lambda _: None)

    @unittest.skipUnless(
        sys.platform == "darwin" and find_spec("coremltools"),
        "Core ML prediction requires macOS and coremltools",
    )
    def test_coreml_scores_match_unpadded_source(self):
        import coremltools as ct
        import numpy as np

        for family in SUPPORTED_MODELS:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                model = _tiny_decoder(family, snapshot)
                dest = snapshot / "export"
                metadata = convert(snapshot, dest, "generation", 8, lambda _: None)
                self.assertEqual(metadata["labels"], [])
                self.assertEqual(metadata["eos_token_ids"], [2, 3])
                self.assertEqual(metadata["graph"]["capture"]["method"], "torchscript")
                exported = ct.models.MLModel(
                    str(dest / "Model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY
                )
                for ids, mask, expected in _probes(model):
                    result = exported.predict({
                        "input_ids": ids.numpy(), "attention_mask": mask.numpy()
                    })
                    np.testing.assert_allclose(result["logits"], expected.numpy(),
                                               rtol=0.02, atol=0.002)
