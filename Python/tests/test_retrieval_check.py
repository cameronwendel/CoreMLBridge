"""Small, offline checks for the retrieval diagnostic's ranking and guards."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location("retrieval_check", Path(__file__).resolve().parents[2] / "scripts/check-retrieval.py")
retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)


class RetrievalCheckTests(unittest.TestCase):
    def test_metrics_use_explicit_targets_and_stable_ties(self):
        result = retrieval.metrics([[1, 0], [0, 1]], [[1, 0], [1, 0], [0, 1]],
                                   ["first", "second", "third"], [{"second"}, {"third"}])
        self.assertEqual(result["ranks"], [2, 1])
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["mrr"], 0.75)

    def test_rejects_bad_vectors_and_targets(self):
        cases = [([[1, 2]], [[1]], ["a"], [{"a"}]),
                 ([[float("nan"), 1]], [[1, 2]], ["a"], [{"a"}]),
                 ([[0, 0]], [[1, 2]], ["a"], [{"a"}]),
                 ([[1, 2]], [[1, 2]], ["a"], [{"unknown"}])]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                retrieval.metrics(*args)

    def test_input_length_rejected_instead_of_truncated(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                class Encoded:
                    ids = [1, 2, 3]
                return Encoded()
        with self.assertRaises(ValueError):
            retrieval.encode_inputs(Tokenizer(), ["question"], 2, 0)
        ids, mask = retrieval.encode_inputs(Tokenizer(), ["question"], 4, 0)[0]
        np.testing.assert_array_equal(ids, [[1, 2, 3, 0]])
        np.testing.assert_array_equal(mask, [[1, 1, 1, 0]])

    def test_qwen_source_matches_last_unpadded_token(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        config = Qwen3Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=4, max_position_embeddings=16,
                             pad_token_id=0)
        model = Qwen3Model(config).eval()
        ids = np.array([[2, 3, 4, 0, 0]], dtype=np.int32)
        mask = np.array([[1, 1, 1, 0, 0]], dtype=np.int32)
        actual = retrieval.source_embedding(model, ids, mask)
        padded = retrieval.source_embedding(model, ids, mask, drop_padding=False)
        with torch.no_grad():
            hidden = model(input_ids=torch.tensor([[2, 3, 4]]), attention_mask=torch.ones(1, 3, dtype=torch.long)).last_hidden_state
            expected = torch.nn.functional.normalize(hidden[:, -1], dim=1, eps=1e-6).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(padded, expected, atol=1e-5, rtol=1e-4)

    def test_tokenizer_disables_serialized_padding_and_truncation(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        tok = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        tok.enable_padding(length=6, pad_id=0, pad_token="[PAD]")
        tok.enable_truncation(max_length=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            tok.save(str(path))
            loaded = retrieval.prepare_tokenizer(path)
            self.assertEqual(loaded.encode("hello world").ids, [2, 3])
            with self.assertRaises(ValueError):
                retrieval.encode_inputs(loaded, ["hello world"], 1, 0)

    def test_parity_requires_every_document_and_ranking(self):
        results = {"source": {}}
        self.assertFalse(retrieval.parity({"results": results}))
        row = {"top1_agreement_with_source": 1.0, "min_cosine_to_source": 0.995}
        results["baseline"] = row
        self.assertTrue(retrieval.parity({"results": results}))
        results["variant"] = dict(row, min_cosine_to_source=0.994)
        self.assertFalse(retrieval.parity({"results": results}))
        results["variant"] = dict(row, top1_agreement_with_source=0.875)
        self.assertFalse(retrieval.parity({"results": results}))

    def test_package_keys_are_checked(self):
        def model(inputs, outputs):
            features = lambda names: [SimpleNamespace(name=name) for name in names]
            desc = SimpleNamespace(input=features(inputs), output=features(outputs))
            return SimpleNamespace(get_spec=lambda: SimpleNamespace(description=desc))
        retrieval.check_package_keys(model(["input_ids", "attention_mask"], ["embedding"]))
        with self.assertRaises(ValueError):
            retrieval.check_package_keys(model(["input_ids"], ["embedding"]))
        with self.assertRaises(ValueError):
            retrieval.check_package_keys(model(["input_ids", "attention_mask"], ["logits"]))


if __name__ == "__main__":
    unittest.main()
