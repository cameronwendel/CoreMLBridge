"""Offline coverage for request-owned Whisper decoder caches."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from bridge.component import reference
from bridge.state import DecoderCacheSession, PositionError, SessionMismatchError
from bridge.whisper_bridge import _CachedSourceDecoder, _stages, _step
from bridge import modalities, whisper_bridge


class DecoderCacheSessionTests(unittest.TestCase):
    def test_prefix_capacity_reset_and_session_fence(self):
        state = DecoderCacheSession("A", 3)
        fence = state.fence
        self.assertEqual(state.input_for("A", [1, 2], fence=fence), ((1, 2), None))
        cache = object()
        state.commit("A", [1, 2], cache, fence=fence)
        self.assertEqual(state.input_for("A", [1, 2, 3], fence=fence), ((3,), cache))
        with self.assertRaises(PositionError):
            state.input_for("A", [1, 4, 3], fence=fence)
        with self.assertRaises(SessionMismatchError):
            state.input_for("B", [1, 2, 3], fence=fence)
        next_fence = state.reset("A", fence=fence)
        with self.assertRaises(SessionMismatchError):
            state.input_for("A", [1], fence=fence)
        self.assertEqual(state.input_for("A", [5], fence=next_fence), ((5,), None))
        other = DecoderCacheSession("B", 3)
        self.assertEqual(other.input_for("B", [9], fence=other.fence), ((9,), None))


class WhisperCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        config = WhisperConfig(vocab_size=32, num_mel_bins=8, d_model=16,
            encoder_layers=1, decoder_layers=2, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
            max_source_positions=50, max_target_positions=12, bos_token_id=1,
            decoder_start_token_id=1, eos_token_id=2, pad_token_id=0,
            begin_suppress_tokens=[], suppress_tokens=[])
        self.model = WhisperForConditionalGeneration(config).eval()
        self.memory = torch.randn(1, 50, 16).numpy()
        self.settings = dict(suppress=[], initialSuppress=[])
        _, self.baseline = _stages(self.model, 8)

    def baseline_scores(self, ids):
        return reference(self.baseline, _step(ids, self.memory, 8, 0))

    def test_prefill_and_incremental_decode_match_full_prefix(self):
        cached = _CachedSourceDecoder(self.model, self.memory, 8)
        for ids in ([1, 3], [1, 3, 4], [1, 3, 4, 5]):
            baseline = self.baseline_scores(ids)
            result = cached.scores(ids, baseline, self.settings, False)
            np.testing.assert_allclose(result, baseline, atol=1e-4, rtol=1e-4)
            self.assertTrue(cached.enabled)
        self.assertTrue(cached.used)
        other = _CachedSourceDecoder(self.model, self.memory, 8)
        self.assertNotEqual(cached.session_id, other.session_id)
        baseline = self.baseline_scores([1, 7])
        np.testing.assert_allclose(other.scores([1, 7], baseline, self.settings, True), baseline,
                                   atol=1e-4, rtol=1e-4)
        self.assertTrue(other.enabled)

    def test_mismatch_discards_cache_and_falls_back(self):
        cached = _CachedSourceDecoder(self.model, self.memory, 8)
        baseline = self.baseline_scores([1, 3]) + 10
        np.testing.assert_array_equal(cached.scores([1, 3], baseline, self.settings, True), baseline)
        self.assertFalse(cached.enabled)
        second = self.baseline_scores([1, 3, 4])
        np.testing.assert_array_equal(cached.scores([1, 3, 4], second, self.settings, False), second)

    def test_unsupported_cache_falls_back(self):
        model = SimpleNamespace(model=SimpleNamespace(decoder=Mock(side_effect=TypeError("unsupported"))))
        cached = _CachedSourceDecoder(model, self.memory, 8)
        baseline = self.baseline_scores([1, 3])
        np.testing.assert_array_equal(cached.scores([1, 3], baseline, self.settings, True), baseline)
        self.assertFalse(cached.enabled)

    def test_source_run_exercises_request_cache_and_matches_fallback(self):
        features = np.zeros((1, 8, 100), dtype=np.float32)
        processor = SimpleNamespace(
            feature_extractor=lambda *a, **kw: SimpleNamespace(input_features=features),
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: str(ids)))
        settings = dict(prompt=[1, 3], length=8, pad=0, eos=2, suppress=[],
                        initialSuppress=[], rate=16000, samples=16000)
        request = dict(folder="/unused", media="/unused.wav", policy="cpuOnly",
                       engine="source", limit=3)
        manifest = dict(whisper=settings, validated=True)
        with patch.object(modalities, "load", return_value=(processor, self.model)), \
             patch("soundfile.read", return_value=(np.zeros(100, np.float32), 16000)), \
             patch.object(whisper_bridge, "_CachedSourceDecoder",
                          side_effect=AssertionError("default must not allocate cache")) as observed:
            baseline = whisper_bridge.run(request, manifest)
            observed.assert_not_called()
        with patch.object(modalities, "load", return_value=(processor, self.model)), \
             patch("soundfile.read", return_value=(np.zeros(100, np.float32), 16000)):
            actual = whisper_bridge.run(dict(request, validateDecoderCache=True), manifest)
        self.assertEqual(actual["cacheValidation"], "matched")
        self.assertNotIn("cacheValidation", baseline)
        self.assertEqual(actual["text"], baseline["text"])
        self.assertEqual(actual["outputTokens"], baseline["outputTokens"])
