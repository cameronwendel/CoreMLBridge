"""Offline integration check for a locally available BERT fixture."""
import json
import tempfile
import sys
from importlib.util import find_spec
import unittest
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from bridge import encoders, pipeline

@unittest.skipUnless(sys.platform == 'darwin' and all(find_spec(n) for n in
    ('torch', 'coremltools', 'transformers', 'tokenizers')), 'Requires Apple converter')
class BertLayoutRoundTrip(unittest.TestCase):
    def test_app_import_with_validated_layout_package(self):
        from test_encoders import _tiny_classifier
        from tokenizers import Tokenizer, models, pre_tokenizers
        with tempfile.TemporaryDirectory() as root:
            fixture = Path(root) / 'bert'
            model = _tiny_classifier('bert', fixture)
            tokenizer = Tokenizer(models.WordLevel({f'word{i}': i for i in range(model.config.vocab_size)}))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.save(str(fixture / 'tokenizer.json'))
            path = Path(pipeline.convert({'source': str(fixture), 'local': True, 'library': str(Path(root) / 'library'),
                'task': 'classification', 'length': 8, 'exporter': 'mlprogram',
                'buildVariants': True}, lambda _: None)['path'])
            manifest = json.loads((path / 'bridge.json').read_text())
            self.assertTrue(manifest['validated'])
            self.assertEqual(manifest['status'], 'full')
            self.assertEqual(manifest['validatedVariants']['coreml-layout'], 'Layout.mlpackage')
            self.assertGreater(manifest['layout']['rewrites'], 0)
            model = ct.models.MLModel(str(path / 'Layout.mlpackage'), compute_units=ct.ComputeUnit.CPU_ONLY)
            ops = [op.type for f in model.get_spec().mlProgram.functions.values()
                   for block in f.block_specializations.values() for op in block.operations]
            self.assertIn('conv', ops)
            trace, _ = encoders._trace(fixture, 'classification', 8, lambda _: None)
            ids = np.array([[3, 5, 7, 9, 11, 13, 0, 0]], dtype=np.int32)
            mask = np.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=np.int32)
            with torch.no_grad():
                expected = trace(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
            actual = model.predict({'input_ids': ids, 'attention_mask': mask})['logits']
            np.testing.assert_allclose(actual, expected, rtol=.02, atol=.02)
            self.assertEqual(np.argmax(actual), np.argmax(expected))
