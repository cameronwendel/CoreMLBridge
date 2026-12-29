"""Offline end-to-end tests for the explicit GPT-2 Core ML cache."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
from bridge import stateful_decoder


class StatefulDecoderTests(unittest.TestCase):
    def test_cache_precision_retry_requires_a_validated_package(self):
        from bridge.pipeline import _build_variants
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = dict(task="generation", family="gpt2", length=16, format="decoder-direct")
            def build(snapshot, target, length, progress, precision="float16"):
                if precision == "float16":
                    raise stateful_decoder.ParityError("failed reference comparison")
                target.mkdir()
                (target / "Manifest.json").write_text("{}")
                return {"stateful_decoder": {"precision": precision}}
            with patch.object(stateful_decoder, "convert", side_effect=build) as convert:
                _build_variants(root, root, manifest, lambda _: None)
            self.assertEqual(convert.call_count, 2)
            self.assertEqual(manifest["stateful_decoder"]["precision"], "float32")
            self.assertEqual(manifest["validatedVariants"], {"coreml-kv": "StatefulDecoder.mlpackage"})

    def test_wrapper_reuses_cache_and_resets(self):
        torch.manual_seed(31)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=12,
            n_embd=16, n_layer=2, n_head=2)).eval()
        decoder = stateful_decoder._wrapper(model, 8)
        for sequence in ([1, 3, 5, 7], [2, 4, 6]):
            cache = torch.zeros((4, 2, 8, 8))
            with torch.no_grad():
                for pos, token in enumerate(sequence):
                    actual, cache = decoder(torch.tensor([[token]], dtype=torch.int32),
                                            torch.tensor([pos], dtype=torch.int32), cache)
                    expected = model(torch.tensor([sequence[:pos + 1]]), use_cache=False).logits[:, -1]
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                    self.assertEqual(actual.argmax().item(), expected.argmax().item())

    def test_coreml_package_executes_and_cleans_up_on_failure(self):
        import coremltools as ct
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(31)
            GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=12,
                n_embd=16, n_layer=2, n_head=2, eos_token_id=2)).eval().save_pretrained(root / 'source')
            package = root / 'StatefulDecoder.mlpackage'
            result = stateful_decoder.convert(root / 'source', package, 8, lambda _: None)
            spec = result['stateful_decoder']
            self.assertEqual(spec['mode'], 'explicit')
            self.assertEqual(spec['cache_shape'], [4, 2, 8, 8])
            self.assertTrue((package / 'Manifest.json').exists())
            model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)
            inputs = {'input_ids': np.array([[1]], dtype=np.int32),
                      'position': np.array([0], dtype=np.int32),
                      'cache': np.zeros(spec['cache_shape'], dtype=np.float32)}
            first = model.predict(inputs)
            self.assertGreater(float(np.max(np.abs(first['cache_out']))), 0)
            np.testing.assert_array_equal(first['logits'], model.predict(inputs)['logits'])
            with patch.object(ct.models.MLModel, 'predict', side_effect=RuntimeError('prediction failed')):
                with self.assertRaisesRegex(RuntimeError, 'prediction failed'):
                    stateful_decoder.convert(root / 'source', package, 8, lambda _: None)
            self.assertFalse(package.exists())

    def test_rotary_gqa_coreml_packages(self):
        for family in ("llama", "mistral", "qwen2"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                torch.manual_seed(43)
                config = AutoConfig.for_model(family, vocab_size=32,
                    max_position_embeddings=16, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4)
                AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval().save_pretrained(root / "source")
                info = stateful_decoder.convert(root / "source", root / "StatefulDecoder.mlpackage", 8, lambda _: None)
                self.assertEqual(info["stateful_decoder"]["cache_shape"], [4, 2, 8, 4])

    def test_rejects_other_families_before_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'model_type': 'qwen3'}))
            with self.assertRaisesRegex(ValueError, 'only'):
                stateful_decoder.convert(root, root / 'out.mlpackage', 8, lambda _: None)


if __name__ == '__main__':
    unittest.main()
