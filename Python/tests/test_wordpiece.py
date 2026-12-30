import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bridge import ingest, pipeline, source, wordpiece


class WordPieceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'hello', 'world', '!', 'un', '##aff', '##able', 'cafe']
        (self.root / 'vocab.txt').write_text('\n'.join(self.vocab) + '\n')
        (self.root / 'tokenizer_config.json').write_text(json.dumps({'do_lower_case': True}))
        (self.root / 'config.json').write_text(json.dumps({'model_type': 'bert', 'vocab_size': len(self.vocab), 'max_position_embeddings': 16, 'hidden_size': 16, 'intermediate_size': 32, 'num_attention_heads': 2, 'num_hidden_layers': 1}))
        (self.root / 'model.safetensors').write_bytes(b'fixture')
        self.request = {'local': True, 'source': str(self.root), 'library': str(self.root / 'library'), 'length': 8, 'task': 'auto'}

    def test_uncased_wordpiece_and_specials(self):
        tok = wordpiece.build(self.root / 'vocab.txt', {'do_lower_case': True}, 'bert', len(self.vocab), 0)
        self.assertEqual(tok.encode('Héllo, WORLD! unaffable café').ids, [2, 5, 1, 6, 7, 8, 9, 10, 11, 3])
        self.assertEqual(tok.decode([2, 5, 6, 3], skip_special_tokens=True), 'hello world')
        self.assertEqual(tok.encode('[MASK]').ids, [2, 4, 3])

    def test_inspection_plans_required_files(self):
        metadata, _, files = source.inspect(self.request)
        self.assertEqual(set(files), {'config.json', 'vocab.txt', 'tokenizer_config.json', 'model.safetensors'})
        self.assertEqual(metadata['family'], 'bert')
        self.assertNotEqual(ingest.inspect_local(self.root, length=8)['ingestionStatus'], 'blocked')
        self.assertFalse((self.root / 'tokenizer.json').exists())

    def test_conversion_keeps_source_and_publishes_tokenizer(self):
        def export(snapshot, output, task, length, progress):
            self.assertEqual(pipeline.encode(snapshot, "HELLO!")["ids"], [2, 5, 7, 3])
            (output / "Model.mlpackage").mkdir()
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": []}
        with patch("importlib.util.find_spec", return_value=object()), patch.object(
                pipeline.encoders, "convert", side_effect=export), patch.object(
                pipeline, "validate_text", return_value=(True, "ok")):
            dest = Path(pipeline.convert(self.request, lambda _: None)["path"])
        self.assertFalse((self.root / "tokenizer.json").exists())
        self.assertTrue((dest / "source" / "vocab.txt").is_file())
        self.assertTrue((dest / "source" / "tokenizer.json").is_file())
        self.assertEqual(pipeline.encode(dest, "HELLO!")["ids"], [2, 5, 7, 3])
        self.assertEqual(pipeline.encode(dest / "source", "HELLO!")["ids"], [2, 5, 7, 3])

    def test_invalid_and_unsupported_fail_closed(self):
        for cfg in ({}, {'do_lower_case': True, 'auto_map': {}}, {'do_lower_case': True, 'do_basic_tokenize': False}, {'do_lower_case': 'true'}):
            (self.root / 'tokenizer_config.json').write_text(json.dumps(cfg))
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                source.inspect(self.request)
            self.assertEqual(ingest.inspect_local(self.root, length=8)['ingestionStatus'], 'blocked')
        (self.root / 'tokenizer_config.json').write_text('{"do_lower_case":true}')
        (self.root / 'vocab.txt').write_text('\n'.join(self.vocab[:-1] + ['[UNK]']))
        with self.assertRaises(ValueError):
            source.inspect(self.request)

    def test_inspection_bounds_metadata_before_download(self):
        for size in (None, 0, 16 * 1024 * 1024 + 1):
            with self.subTest(size=size), self.assertRaises(ValueError):
                wordpiece.required_files({"vocab.txt": size, "tokenizer_config.json": 10},
                                         "distilbert", "classification")

    def test_added_tokens_require_fast_tokenizer(self):
        (self.root / "added_tokens.json").write_text('{"new": 12}')
        with self.assertRaises(ValueError):
            source.inspect(self.request)
        self.assertEqual(ingest.inspect_local(self.root, length=8)["ingestionStatus"], "blocked")

    def test_fast_tokenizer_takes_precedence(self):
        (self.root / 'tokenizer.json').write_text('{}')
        (self.root / 'tokenizer_config.json').write_text('broken')
        self.assertIn('tokenizer.json', source.inspect(self.request)[2])

if __name__ == '__main__':
    unittest.main()
