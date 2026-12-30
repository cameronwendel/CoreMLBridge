"""Offline exports using small genuine Transformers architecture modules."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import coremltools as ct
from transformers import (MambaConfig, MambaForCausalLM, JambaConfig, JambaForCausalLM,
                          Qwen2MoeConfig, Qwen2MoeForCausalLM)
from transformers import FalconH1Config, FalconH1ForCausalLM
from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM
from bridge import architectures


def models():
    common = dict(vocab_size=16, hidden_size=8, num_hidden_layers=2,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False)
    return [
        (GraniteMoeHybridConfig(**common, intermediate_size=16, shared_intermediate_size=16,
             num_local_experts=0, num_experts_per_tok=0, num_attention_heads=2, num_key_value_heads=1,
             layer_types=["mamba", "attention"], mamba_n_heads=2, mamba_d_head=4,
             mamba_expand=1, mamba_d_state=4, mamba_n_groups=1, mamba_chunk_size=8,
             position_embedding_type="nope"), GraniteMoeHybridForCausalLM),
        (FalconH1Config(**common, intermediate_size=16, num_attention_heads=2,
             num_key_value_heads=1, mamba_d_ssm=8, mamba_n_heads=2, mamba_d_head=4,
             mamba_n_groups=1, mamba_d_state=4, mamba_chunk_size=8, mamba_rms_norm=False,
             ssm_in_multiplier=1.25, ssm_out_multiplier=0.2357), FalconH1ForCausalLM),
        (MambaConfig(**common, state_size=4, conv_kernel=2, expand=1), MambaForCausalLM),
        (JambaConfig(**common, intermediate_size=16, num_attention_heads=2,
                     num_key_value_heads=2, num_experts=2, num_experts_per_tok=1,
                     attn_layer_period=2, attn_layer_offset=1, expert_layer_period=2,
                     expert_layer_offset=1, mamba_d_state=4, mamba_d_conv=2,
                     mamba_expand=1, use_mamba_kernels=False), JambaForCausalLM),
        (Qwen2MoeConfig(**common, intermediate_size=16, num_attention_heads=2,
                        num_key_value_heads=2, num_experts=2, num_experts_per_tok=1,
                        moe_intermediate_size=8, shared_expert_intermediate_size=8), Qwen2MoeForCausalLM),
    ]


def _tiny(family, folder):
    """Write deterministic, data-only Transformers fixtures for integration tests."""
    from tokenizers import Tokenizer, models as token_models, pre_tokenizers
    config, cls = next((config, cls) for config, cls in models() if config.model_type == family)
    torch.manual_seed(17)
    model = cls(config).eval()
    folder = Path(folder)
    model.save_pretrained(folder, safe_serialization=True)
    tokenizer = Tokenizer(token_models.WordLevel({f"word{i}": i for i in range(config.vocab_size)}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer.json"))
    return model


class ArchitectureTests(unittest.TestCase):
    def test_real_model_exports_and_coreml_parity(self):
        for config, cls in models():
            with self.subTest(family=config.model_type), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(17)
                source = cls(config).eval()
                snapshot = Path(tmp) / "source"
                source.save_pretrained(snapshot, safe_serialization=True)
                target = Path(tmp) / "out"
                info = architectures.convert(snapshot, target, "generation", 4, lambda _: None)
                self.assertIsNone(info["validation_error"])
                compiled = ct.models.MLModel(str(target / "Model.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
                for prefix in ([1], [1, 4, 3], [2, 5, 7, 8]):
                    ids = np.zeros((1, 4), dtype=np.int32)
                    mask = np.zeros((1, 4), dtype=np.int32)
                    ids[0, :len(prefix)] = prefix
                    mask[0, :len(prefix)] = 1
                    with torch.no_grad():
                        expected = source(input_ids=torch.tensor([prefix]), use_cache=False,
                                          return_dict=True).logits[:, -1].numpy()
                    actual = compiled.predict({"input_ids": ids, "attention_mask": mask})["logits"]
                    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
                    self.assertEqual(actual.argmax(), expected.argmax())

    def test_inspection_routes_and_fallback(self):
        from bridge import source
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "model"
            _tiny("jamba", snapshot)
            request = {"source": str(snapshot), "local": True, "length": 4}
            metadata, _, _ = source.inspect(request)
            self.assertEqual(metadata["task"], "generation")
            self.assertEqual(metadata["format"], "mlprogram")
            path = snapshot / "config.json"
            raw = json.loads(path.read_text())
            raw["num_experts"] = 16
            path.write_text(json.dumps(raw))
            metadata, _, _ = source.inspect(request)
            self.assertEqual(metadata["format"], "source-only")
            raw["auto_map"] = {"AutoModelForCausalLM": "evil.Model"}
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "custom code"):
                source.inspect(request)

    def test_saved_validation_rejects_bad_or_unavailable_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            _tiny("mamba", folder)
            class BadPrediction:
                def predict(self, inputs):
                    return {"logits": np.full((1, 16), np.nan, dtype=np.float32)}
            with patch.object(ct.models, "MLModel", return_value=BadPrediction()):
                error = architectures._validate_saved(folder, Path(tmp) / "bad", "generation", 4, lambda _: None)
                self.assertIn("differ", error)
            class CloseWrongWinner:
                def predict(self, inputs):
                    values = np.zeros((1, 16), dtype=np.float32)
                    values[0, 1] = 0.01
                    return {"logits": values}
            class SimpleSource:
                config = SimpleNamespace(vocab_size=16)
                def __call__(self, **kwargs):
                    values = torch.zeros((1, 1, 16))
                    values[0, 0, 0] = 0.01
                    return SimpleNamespace(logits=values)
            with patch("bridge.text_source.load", return_value=SimpleSource()), \
                    patch.object(ct.models, "MLModel", return_value=CloseWrongWinner()):
                error = architectures._validate_saved(folder, Path(tmp) / "bad", "generation", 4, lambda _: None)
                self.assertIn("greedy token", error)
            with patch.object(ct.models, "MLModel", side_effect=RuntimeError("no runtime")):
                error = architectures._validate_saved(folder, Path(tmp) / "bad", "generation", 4, lambda _: None)
                self.assertIn("unavailable", error)

    def test_packed_top_two_matches_source(self):
        config, cls = next((c, k) for c, k in models() if c.model_type == "qwen2_moe")
        config.num_experts, config.num_experts_per_tok = 12, 2
        torch.manual_seed(23)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls(config).half().eval().save_pretrained(root, safe_serialization=True)
            self.assertTrue(architectures._packed_experts(config.to_dict(), 4))
            info = architectures.convert(root, root / "out", "generation", 4, lambda _: None)
            self.assertIsNone(info["validation_error"])

    def test_oversized_experts_run_source_fallback(self):
        from bridge import source, text_source
        from tokenizers import Tokenizer, models as token_models, pre_tokenizers
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            config, cls = next((c, k) for c, k in models() if c.model_type == "qwen2_moe")
            config.num_experts = 65
            torch.manual_seed(17)
            model = cls(config).eval()
            model.save_pretrained(folder, safe_serialization=True)
            tok = Tokenizer(token_models.WordLevel({f"word{i}": i for i in range(config.vocab_size)}))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(folder / "tokenizer.json"))
            metadata, _, _ = source.inspect({"source": str(folder), "local": True, "length": 4})
            self.assertEqual(metadata["format"], "source-only")
            result = text_source.infer(folder, "generation", "word1 word4", 1, 4)
            with torch.no_grad():
                token = model(torch.tensor([[1, 4]]), use_cache=False).logits[0, -1].argmax().item()
            self.assertEqual(result["text"], tok.decode([token], skip_special_tokens=True))
            self.assertEqual(result["outputTokens"], 1)

    def test_dense_expert_limit_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "Dense expert export exceeds"):
            architectures.validate_config({"model_type": "jamba", "num_experts": 16,
                                           "num_hidden_layers": 2}, "generation", 4)


if __name__ == "__main__":
    unittest.main()
