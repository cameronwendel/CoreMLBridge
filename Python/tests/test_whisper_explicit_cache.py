"""Tiny local checks for Whisper's cached self-attention arithmetic."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
from bridge.whisper_cache import _wrapper, convert
from bridge.whisper_bridge import run


class WhisperExplicitCacheTests(unittest.TestCase):
    def test_runtime_resets_cache_and_propagates_failure(self):
        seen = []
        class Encoder:
            def predict(self, inputs):
                return {"hidden_states": np.zeros((1, 10, 16), dtype=np.float32)}
        class Decoder:
            def predict(self, inputs):
                seen.append((int(inputs["position"][0]), inputs["cache"].copy()))
                scores = np.zeros((1, 32), dtype=np.float32)
                scores[0, 4] = 1
                return {"logits": scores, "cache_out": inputs["cache"] + 1}
        def model(path, **kwargs):
            if str(path).endswith("Model.mlpackage"):
                return Encoder()
            if str(path).endswith("DecoderCache.mlpackage"):
                return Decoder()
            raise AssertionError("full decoder must not load")
        processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: str(ids)))
        settings = {"prompt": [1, 3], "length": 8, "pad": 0, "eos": 2, "suppress": [],
                    "initialSuppress": [], "rate": 16000, "samples": 100,
                    "cache": {"package": "DecoderCache.mlpackage", "mode": "explicit",
                              "cache_shape": [4, 2, 8, 8], "cache_dtype": "float32", "context_length": 8}}
        manifest = {"validated": True, "whisper": settings,
                    "validatedVariants": {"coreml-kv": "DecoderCache.mlpackage"}}
        request = {"folder": "/tmp/model", "media": "/tmp/audio", "engine": "coreml-kv", "limit": 2}
        with patch("bridge.modalities.load", return_value=(processor, None)), \
             patch("soundfile.read", return_value=(np.zeros(10, dtype=np.float32), 16000)), \
             patch("bridge.whisper_bridge._features", return_value={}), \
             patch("coremltools.models.MLModel", side_effect=model):
            self.assertEqual(run(request, manifest)["cacheExecution"], "used")
            self.assertEqual(run(request, manifest)["cacheExecution"], "used")
        self.assertEqual([pos for pos, _ in seen], [0, 1, 2, 0, 1, 2])
        self.assertFalse(np.any(seen[0][1]))
        self.assertFalse(np.any(seen[3][1]))
        class Broken(Decoder):
            def predict(self, inputs):
                raise RuntimeError("cache failure")
        with patch("bridge.modalities.load", return_value=(processor, None)), \
             patch("soundfile.read", return_value=(np.zeros(10, dtype=np.float32), 16000)), \
             patch("bridge.whisper_bridge._features", return_value={}), \
             patch("coremltools.models.MLModel", side_effect=lambda path, **kw: Encoder() if str(path).endswith("Model.mlpackage") else Broken()):
            with self.assertRaisesRegex(RuntimeError, "cache failure"):
                run(request, manifest)

    def test_coreml_cache_export(self):
        torch.manual_seed(29)
        config = WhisperConfig(vocab_size=32, d_model=16, decoder_layers=2, encoder_layers=2,
            decoder_attention_heads=2, encoder_attention_heads=2, decoder_ffn_dim=32,
            encoder_ffn_dim=32, max_target_positions=12, max_source_positions=10,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
        model = WhisperForConditionalGeneration(config).eval()
        memories = [np.random.default_rng(i).normal(size=(1, 10, 16)).astype(np.float32) for i in range(2)]
        settings = {'length': 8, 'prompt': [1, 3], 'suppress': [], 'initialSuppress': []}
        with TemporaryDirectory() as directory:
            package = Path(directory) / 'DecoderCache.mlpackage'
            info = convert(model, memories, settings, package, lambda _: None)
            self.assertEqual(info['cache_shape'], [4, 2, 8, 8])
            self.assertTrue((package / 'Manifest.json').exists())
            with patch('coremltools.models.MLModel.predict', side_effect=RuntimeError('bad prediction')):
                with self.assertRaisesRegex(RuntimeError, 'bad prediction'):
                    convert(model, memories, settings, package, lambda _: None)
            self.assertFalse(package.exists())

    def test_matches_full_prefix_and_separate_memory(self):
        torch.manual_seed(29)
        config = WhisperConfig(vocab_size=32, d_model=16, decoder_layers=2, encoder_layers=2,
            decoder_attention_heads=2, encoder_attention_heads=2, decoder_ffn_dim=32,
            encoder_ffn_dim=32, max_target_positions=12, max_source_positions=10,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
        model = WhisperForConditionalGeneration(config).eval()
        wrapper = _wrapper(model, 8)
        with torch.no_grad():
            for memory in (torch.randn(1, 10, 16), torch.randn(1, 10, 16)):
                cache = torch.zeros((4, 2, 8, 8))
                ids = [1, 3, 4, 5]
                for position, token in enumerate(ids):
                    actual, cache = wrapper(torch.tensor([[token]], dtype=torch.int32),
                        torch.tensor([position], dtype=torch.int32), memory, cache)
                    hidden = model.model.decoder(input_ids=torch.tensor([ids[:position+1]]),
                        encoder_hidden_states=memory, use_cache=False).last_hidden_state
                    expected = model.proj_out(hidden[:, -1])
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                    self.assertEqual(actual.argmax().item(), expected.argmax().item())
