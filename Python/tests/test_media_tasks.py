import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/check-media-tasks.py'
spec = importlib.util.spec_from_file_location('media_tasks', SCRIPT)
media = importlib.util.module_from_spec(spec)
spec.loader.exec_module(media)


class MediaTaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name, color in [('a.png', 'red'), ('b.png', 'blue')]:
            Image.new('RGB', (4, 4), color).save(self.root / name)
        sf.write(self.root / 'speech.wav', np.ones(1600, dtype=np.float32) * .1, 16000)
        self.raw = {'clip': [{'image': 'a.png', 'caption': 'red object'}, {'image': 'b.png', 'caption': 'blue object'}],
                    'vit': [{'image': 'a.png', 'labels': ['red']}],
                    'whisper': [{'audio': 'speech.wav', 'transcript': 'hello world'}]}
        self.path = self.root / 'cases.json'
        self.path.write_text(json.dumps(self.raw))
        self.cases = media.load_cases(self.path, {'rate': 16000, 'samples': 480000})
        self.models = {'clip': 'clip', 'vit': 'vit', 'whisper': 'whisper'}

    def tearDown(self):
        self.temp.cleanup()

    def runner(self, worker, folder, engine, path, text='', limit=128):
        source = engine == 'source'
        if folder == 'clip':
            matched = ('a.png' in path and text == 'red object') or ('b.png' in path and text == 'blue object')
            return {'text': f'Image–text cosine similarity: {0.8 if matched else 0.2:.5f}',
                    'plan': 'Image: PyTorch CPU · Text: PyTorch CPU' if source else 'Image: Core ML · Text: Core ML'}
        if folder == 'vit':
            return {'text': 'red', 'logits': [2.0, 1.0], 'plan': 'Transformers local source; CPU' if source else 'Core ML; device execution unverified'}
        return {'text': 'Hello world!', 'outputTokens': 3, 'plan': 'PyTorch CPU' if source else 'Core ML encoder and decoder'}

    def test_success_and_wer(self):
        result = media.validate(self.cases, self.models, runner=self.runner, whisper_token_limit=10)
        self.assertEqual(result['clip']['retrieval_top1']['coreml'], (1.0, 1.0))
        self.assertEqual(result['whisper'][0]['coreml_wer'], 0)
        self.assertEqual(media.wer('one two', 'one three two'), .5)

    def test_hybrid_and_wrong_task_fail(self):
        def hybrid(worker, folder, engine, path, text='', limit=128):
            result = self.runner(worker, folder, engine, path, text, limit)
            if folder == 'clip' and engine == 'coreml':
                result['plan'] = 'Image: Core ML · Text: PyTorch CPU'
            return result
        with self.assertRaisesRegex(ValueError, 'route'):
            media.validate(self.cases, self.models, runner=hybrid)
        self.cases['vit'][0]['labels'] = ['other']
        with self.assertRaisesRegex(ValueError, 'label'):
            media.validate(self.cases, self.models, runner=self.runner)

    def test_ties_and_parity_fail(self):
        self.assertEqual(media.retrieval([[.5, .5], [.5, .5]]), (0, 0))
        def divergent(worker, folder, engine, path, text='', limit=128):
            result = self.runner(worker, folder, engine, path, text, limit)
            if folder == 'clip' and engine == 'coreml':
                result['text'] = 'Image–text cosine similarity: 0.50000'
            return result
        with self.assertRaisesRegex(ValueError, 'CLIP retrieval/parity'):
            media.validate(self.cases, self.models, runner=divergent)

    def test_truncation_and_speech_accuracy_fail(self):
        with self.assertRaisesRegex(ValueError, 'truncated'):
            media.validate(self.cases, self.models, runner=self.runner, whisper_token_limit=3)
        self.cases['whisper'][0]['transcript'] = 'completely different speech'
        with self.assertRaisesRegex(ValueError, 'WER'):
            media.validate(self.cases, self.models, runner=self.runner)

    def test_invalid_inputs_fail(self):
        self.raw['clip'][1]['image'] = 'a.png'
        self.path.write_text(json.dumps(self.raw))
        with self.assertRaisesRegex(ValueError, 'distinct'):
            media.load_cases(self.path, {'rate': 16000, 'samples': 480000})
        self.raw['clip'][1]['image'] = 'b.png'
        sf.write(self.root / 'speech.wav', np.zeros(1600), 16000)
        self.path.write_text(json.dumps(self.raw))
        with self.assertRaisesRegex(ValueError, 'silent'):
            media.load_cases(self.path, {'rate': 16000, 'samples': 480000})

    def test_missing_component_fails(self):
        (self.root / 'source').mkdir()
        (self.root / 'bridge.json').write_text(json.dumps({'task': 'imageText', 'family': 'clip', 'status': 'full', 'hasSource': True, 'validated': True, 'components': ['Model.mlpackage']}))
        with self.assertRaisesRegex(ValueError, 'components'):
            media.load_model(self.root, 'imageText', 'clip', ['Model.mlpackage', 'Text.mlpackage'])


if __name__ == '__main__':
    unittest.main()
