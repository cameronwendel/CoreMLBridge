"""Offline contract checks for multimodal imports and recovery."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from bridge import pipeline, source

class ModalityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'source'
        self.src.mkdir()
        (self.src / 'model.safetensors').write_bytes(b'weights')
        (self.src / 'preprocessor_config.json').write_text('{}')
        self.request = {'source': str(self.src), 'local': True, 'length': 8,
                        'library': str(self.root / 'library'), 'task': 'auto'}
    def config(self, family, architecture):
        (self.src / 'config.json').write_text(json.dumps({'model_type': family, 'architectures': [architecture]}))
    def test_inspection_does_not_require_tokenizer_for_vision_or_audio(self):
        for family, arch, task in [('vit','ViTForImageClassification','imageClassification'),
                                   ('wav2vec2','Wav2Vec2ForAudioClassification','audioClassification'),
                                   ('whisper','WhisperForConditionalGeneration','speechRecognition'),
                                   ('clip','CLIPModel','imageText')]:
            self.config(family, arch)
            metadata, _, files = source.inspect(self.request)
            self.assertEqual(metadata['task'], task)
            self.assertIn('preprocessor_config.json', files)
            self.assertNotIn('tokenizer.json', files)
    def test_mixed_attention_is_inspected_as_source_only(self):
        self.config('llama', 'LlamaForCausalLM')
        (self.src / 'config.json').write_text(json.dumps({'model_type': 'llama', 'architectures': ['LlamaForCausalLM'],
            'vocab_size': 8, 'max_position_embeddings': 32, 'layer_types': ['full_attention', 'sliding_attention']}))
        (self.src / 'tokenizer.json').write_text('{}')
        metadata, _, _ = source.inspect(self.request)
        self.assertEqual(metadata['format'], 'source-only')
        self.assertEqual(metadata['task'], 'generation')

    def test_failed_component_does_not_publish_orphan_graph(self):
        self.config('vit', 'ViTForImageClassification')
        def fail_after_capture(folder, output, progress):
            (output / 'Model.graph.json').write_text('{}')
            raise ValueError('later validation failed')
        with patch('bridge.modalities.load', return_value=(None, None)), \
                patch('bridge.modalities.convert_image', side_effect=fail_after_capture):
            folder = Path(pipeline.convert(self.request, lambda _: None)['path'])
        self.assertEqual(json.loads((folder / 'bridge.json').read_text())['status'], 'alternative')
        self.assertFalse((folder / 'Model.graph.json').exists())

    def test_whisper_failed_outer_validation_removes_both_component_graphs(self):
        self.config('whisper', 'WhisperForConditionalGeneration')
        def fail_after_capture(folder, output, length, progress):
            for name in ('Model', 'Decoder'):
                (output / (name + '.graph.json')).write_text('{}')
            raise ValueError('handoff mismatch')
        with patch('bridge.modalities.load', return_value=(None, None)), \
                patch('bridge.whisper_bridge.prepare', side_effect=fail_after_capture):
            folder = Path(pipeline.convert(self.request, lambda _: None)['path'])
        meta = json.loads((folder / 'bridge.json').read_text())
        self.assertEqual(meta['status'], 'alternative')
        self.assertIn('handoff mismatch', meta['diagnostic'])
        self.assertFalse((folder / 'Model.graph.json').exists())
        self.assertFalse((folder / 'Decoder.graph.json').exists())

    def test_approval_and_recovery_retain_source_and_diagnostic(self):
        self.config('vit', 'ViTForImageClassification')
        with self.assertRaisesRegex(ValueError, 'approved'):
            pipeline.convert({**self.request, 'approvedFiles': ['config.json']}, lambda _: None)
        with patch('bridge.modalities.load', return_value=(None, None)), patch('bridge.modalities.convert_image', side_effect=ValueError('unsupported operation')):
            folder = Path(pipeline.convert(self.request, lambda _: None)['path'])
        meta = json.loads((folder / 'bridge.json').read_text())
        self.assertEqual(meta['status'], 'alternative')
        self.assertFalse(meta['validated'])
        self.assertTrue(meta['hasSource'])
        self.assertIn('unsupported operation', meta['diagnostic'])
        self.assertEqual((folder / 'source' / 'model.safetensors').read_bytes(), b'weights')
        self.assertFalse((folder / 'source' / 'model.safetensors').is_symlink())


class TextFallbackTests(unittest.TestCase):
    def test_conversion_failure_keeps_runnable_source(self):
        try:
            from transformers import BertConfig, BertModel
            from tokenizers import Tokenizer, models, pre_tokenizers
            import torch
        except ImportError:
            self.skipTest('Requires Transformers, torch and tokenizers')
        from bridge import text_source
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'source'
            src.mkdir()
            config = BertConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
                                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=16)
            BertModel(config, add_pooling_layer=False).eval().save_pretrained(src, safe_serialization=True)
            tok = Tokenizer(models.WordLevel({'[UNK]': 0, 'test': 1, 'hello': 2, '[PAD]': 3}, unk_token='[UNK]'))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(src / 'tokenizer.json'))
            request = {'source': str(src), 'local': True, 'library': str(root / 'library'),
                       'task': 'embedding', 'length': 8, 'exporter': 'mlprogram'}
            with patch('bridge.encoders.convert', side_effect=ValueError('forced exporter failure')):
                folder = Path(pipeline.convert(request, lambda _: None)['path'])
            meta = json.loads((folder / 'bridge.json').read_text())
            self.assertEqual(meta['status'], 'alternative')
            self.assertIn('forced exporter failure', meta['diagnostic'])
            result = text_source.run({'folder': str(folder), 'text': 'hello test', 'engine': 'source'})
            self.assertEqual(len(result['vector']), 8)
            self.assertAlmostEqual(sum(v*v for v in result['vector']), 1.0, places=5)
            self.assertEqual(result['outputTokens'], 0)

    def test_classification_fallback_preserves_labels(self):
        try:
            from transformers import BertConfig, BertForSequenceClassification
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("Requires Transformers and tokenizers")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.mkdir()
            config = BertConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
                                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=16,
                                id2label={0: "negative", 1: "positive"})
            BertForSequenceClassification(config).eval().save_pretrained(src, safe_serialization=True)
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "test": 1, "hello": 2, "[PAD]": 3}, unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(src / "tokenizer.json"))
            request = {"source": str(src), "local": True, "library": str(root / "library"),
                       "task": "classification", "length": 8, "exporter": "mlprogram"}
            with patch("bridge.encoders.convert", side_effect=ValueError("forced exporter failure")):
                folder = Path(pipeline.convert(request, lambda _: None)["path"])
            meta = json.loads((folder / "bridge.json").read_text())
            self.assertEqual(meta["labels"], ["negative", "positive"])
            self.assertEqual(meta["status"], "alternative")


if __name__ == '__main__':
    unittest.main()
