"""Local Qwen3 retrieval fixtures: no network or downloaded model required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen3Config, Qwen3ForCausalLM

from bridge import encoders, ingest, source, text_source


class QwenEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name) / 'Qwen3-Embedding-0.6B'
        self.folder.mkdir()
        torch.manual_seed(7)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8,
                             max_position_embeddings=32, pad_token_id=0)
        causal = Qwen3ForCausalLM(config).eval()
        self.model = causal.model
        causal.save_pretrained(self.folder, safe_serialization=True)
        tok = Tokenizer(WordLevel({'[PAD]': 0, '[UNK]': 1, 'hello': 2, 'world': 3}, unk_token='[UNK]'))
        tok.pre_tokenizer = Whitespace()
        tok.save(str(self.folder / 'tokenizer.json'))

    def tearDown(self):
        self.temp.cleanup()

    def test_inspection_routes_embedding_and_preserves_generation(self):
        request = {'source': str(self.folder), 'local': True, 'length': 8}
        meta, _, names = source.inspect(request)
        self.assertEqual((meta['task'], meta['format']), ('embedding', 'mlprogram'))
        self.assertEqual(ingest.inspect_local(self.folder, length=8)['task'], 'embedding')
        self.assertIn('model.safetensors', names)
        self.model.config.tie_word_embeddings = True
        causal = Qwen3ForCausalLM(self.model.config)
        causal.save_pretrained(self.folder, safe_serialization=True)
        self.assertEqual(source.inspect(request)[0]['task'], 'embedding')
        self.assertEqual(ingest.inspect_local(self.folder, length=8)['task'], 'embedding')
        self.assertEqual(source.inspect({**request, 'task': 'embedding'})[0]['task'], 'embedding')
        self.assertEqual(source.inspect({**request, 'task': 'generation'})[0]['task'], 'generation')
        loaded = text_source.load(self.folder, 'embedding')
        self.assertTrue(torch.equal(loaded.embed_tokens.weight, causal.model.embed_tokens.weight))
        generic = Path(self.temp.name) / 'ordinary-qwen3'
        self.folder.rename(generic)
        request['source'] = str(generic)
        self.assertEqual(source.inspect(request)[0]['task'], 'generation')
        self.assertEqual(ingest.inspect_local(generic, length=8)['task'], 'generation')
        self.assertEqual(source.inspect({**request, 'task': 'embedding'})[0]['task'], 'embedding')
        with self.assertRaises(ValueError):
            source.inspect({**request, 'task': 'embedding', 'exporter': 'direct'})

    def test_snapshot_identity_and_other_family(self):
        from bridge.registry import is_qwen_embedding
        self.assertTrue(is_qwen_embedding('qwen3', 'Qwen/Qwen3-Embedding-0.6B'))
        self.assertFalse(is_qwen_embedding('llama', 'Qwen/Qwen3-Embedding-0.6B'))
        snapshot = Path(self.temp.name) / 'models--Qwen--Qwen3-Embedding-0.6B' / 'snapshots' / ('a' * 40)
        snapshot.parent.mkdir(parents=True)
        self.folder.rename(snapshot)
        self.assertEqual(source.inspect({'source': str(snapshot), 'local': True, 'length': 8})[0]['task'], 'embedding')
        self.assertEqual(ingest.inspect_local(snapshot, length=8)['task'], 'embedding')

    def test_source_trace_and_coreml_match_last_unmasked_token(self):
        import coremltools as ct
        traced, labels = encoders._trace(self.folder, 'embedding', 8, lambda _: None)
        self.assertEqual(labels, [])
        dest = self.folder / 'output'
        info = encoders.convert(self.folder, dest, 'embedding', 8, lambda _: None)
        self.assertEqual(info['labels'], [])
        self.assertEqual(info['precision'], 'float32')
        coreml = ct.models.MLModel(str(dest / 'Model.mlpackage'), compute_units=ct.ComputeUnit.CPU_ONLY)
        for ids, mask in [([2, 3, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]),
                          ([0, 0, 0, 0, 0, 0, 2, 3], [0, 0, 0, 0, 0, 0, 1, 1]),
                          ([2, 3, 4, 5, 6, 7, 8, 9], [1] * 8)]:
            ti = torch.tensor([ids], dtype=torch.int32)
            tm = torch.tensor([mask], dtype=torch.int32)
            with torch.no_grad():
                hidden = self.model(input_ids=ti, attention_mask=tm, use_cache=False).last_hidden_state
                expected = torch.nn.functional.normalize(hidden[:, max(i for i, v in enumerate(mask) if v)], dim=1, eps=1e-6).numpy()
                actual = traced(ti, tm).numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)
            output = coreml.predict({'input_ids': ti.numpy(), 'attention_mask': tm.numpy()})['embedding']
            np.testing.assert_allclose(output, expected, atol=1e-4, rtol=1e-3)
        result = text_source.infer(self.folder, 'embedding', 'hello world', 1, 8)
        with torch.no_grad():
            hidden = self.model(input_ids=torch.tensor([[2, 3]]), use_cache=False).last_hidden_state
            expected = torch.nn.functional.normalize(hidden[:, -1], dim=1, eps=1e-6)[0].numpy()
        np.testing.assert_allclose(result['vector'], expected, atol=1e-5, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
