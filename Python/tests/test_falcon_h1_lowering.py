"""Tiny synthetic Falcon H1 source-to-Core ML parity checks."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import coremltools as ct
from transformers import FalconH1Config, FalconH1ForCausalLM
from bridge import architectures, source


class FalconH1Tests(unittest.TestCase):
    def test_lowering_and_saved_coreml_match_source(self):
        for norm, before in ((False, True), (True, True), (True, False)):
            with self.subTest(norm=norm, before=before), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(17)
                config = FalconH1Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                    mamba_d_ssm=16, mamba_n_heads=2, mamba_d_head=8, mamba_n_groups=1,
                    mamba_d_state=4, mamba_d_conv=3, mamba_chunk_size=4,
                    mamba_rms_norm=norm, mamba_norm_before_gate=before, ssm_multipliers=[0.8, 1.1, 0.7, 1.2, 0.9],
                    ssm_in_multiplier=0.75, use_cache=False)
                source = FalconH1ForCausalLM(config).eval()
                snapshot, target = Path(tmp) / 'source', Path(tmp) / 'out'
                source.save_pretrained(snapshot, safe_serialization=True)
                result = architectures.convert(snapshot, target, 'generation', 4, lambda _: None)
                self.assertIsNone(result['validation_error'])
                model = ct.models.MLModel(str(target / 'Model.mlpackage'), compute_units=ct.ComputeUnit.CPU_ONLY)
                for prefix in ([1], [1, 4, 3], [2, 5, 7, 8]):
                    ids = np.zeros((1, 4), dtype=np.int32)
                    mask = np.zeros((1, 4), dtype=np.int32)
                    ids[0, :len(prefix)] = prefix
                    mask[0, :len(prefix)] = 1
                    with torch.no_grad():
                        expected = source(input_ids=torch.tensor([prefix]), use_cache=False).logits[:, -1].numpy()
                    actual = model.predict({'input_ids': ids, 'attention_mask': mask})['logits']
                    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
                    self.assertEqual(actual.argmax(), expected.argmax())

    def test_inspection_routes_unsupported_groups_to_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = FalconH1Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                mamba_d_ssm=8, mamba_n_heads=2, mamba_d_head=4, mamba_d_state=4,
                mamba_n_groups=1, mamba_chunk_size=4)
            FalconH1ForCausalLM(config).save_pretrained(folder, safe_serialization=True)
            (folder / "tokenizer.json").write_text("{}")
            request = {"source": str(folder), "local": True, "task": "auto", "length": 4}
            self.assertEqual(source.inspect(request)[0]["format"], "mlprogram")
            path = folder / "config.json"
            raw = json.loads(path.read_text())
            raw["mamba_n_groups"] = 2
            path.write_text(json.dumps(raw))
            self.assertEqual(source.inspect(request)[0]["format"], "source-only")

    def test_multigroup_and_long_context_are_source_only(self):
        for raw, length in [({'mamba_n_groups': 2}, 4), ({'mamba_n_groups': 1}, 257)]:
            with self.assertRaisesRegex(ValueError, 'Falcon H1 hybrid export requires'):
                architectures.validate_config({'model_type': 'falcon_h1', **raw}, 'generation', length)
