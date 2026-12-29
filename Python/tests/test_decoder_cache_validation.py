"""Opt-in causal-cache shadow validation; all fixtures are local."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from bridge import pipeline, text_source


class DecoderCacheValidationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.model = GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_positions=16, n_embd=16, n_layer=2, n_head=2,
            bos_token_id=1, eos_token_id=None, pad_token_id=0)).eval()
        self.tokenizer = SimpleNamespace(
            encode=lambda *args, **kwargs: SimpleNamespace(ids=[1, 3, 4]),
            decode=lambda ids, **kwargs: str(ids))

    def infer(self, **kwargs):
        with patch.object(pipeline, "tokenizer", return_value=self.tokenizer):
            return text_source.infer(Path("/unused"), "generation", "hi", 3, 12,
                                     model=self.model, **kwargs)

    def test_default_never_invokes_shadow_validation(self):
        with patch.object(text_source, "_validate_decoder_cache", side_effect=AssertionError("unexpected")):
            result = self.infer()
        self.assertEqual(result["outputTokens"], 3)
        self.assertNotIn("cacheValidation", result)

    def test_opt_in_checks_prefill_and_decode_without_changing_output(self):
        default = self.infer()
        checked = self.infer(validate_decoder_cache=True)
        self.assertEqual(checked["text"], default["text"])
        self.assertEqual(checked["outputTokens"], default["outputTokens"])
        self.assertEqual(checked["cacheValidation"], {"status": "matched", "steps": 3})

    def test_unsupported_or_mismatched_cache_keeps_generation_output(self):
        default = self.infer()
        with patch.object(text_source, "_validate_decoder_cache",
                          return_value={"status": "unsupported", "steps": 0}):
            checked = self.infer(validate_decoder_cache=True)
        self.assertEqual(checked["text"], default["text"])
        self.assertEqual(checked["cacheValidation"]["status"], "unsupported")
        unsupported = Mock(side_effect=TypeError("no cache support"))
        self.assertEqual(text_source._validate_decoder_cache(unsupported, [1, 2, 3], 2, 8),
                         {"status": "unsupported", "steps": 0})

        class Mismatch:
            def __call__(self, *, input_ids, use_cache, **kwargs):
                logits = torch.zeros((1, input_ids.shape[1], 3))
                if use_cache:
                    logits[..., 1] = 1
                return SimpleNamespace(logits=logits, past_key_values=object())
        self.assertEqual(text_source._validate_decoder_cache(Mismatch(), [1, 2, 3], 2, 8),
                         {"status": "mismatch", "steps": 0})
