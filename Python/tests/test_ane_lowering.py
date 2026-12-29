import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
import coremltools as ct
from bridge.ane_lowering import export_candidate, export_text_candidate
from bridge.component import export as export_component


class Projection(torch.nn.Module):
    def __init__(self, fanout=False):
        super().__init__()
        self.linear = torch.nn.Linear(4, 6)
        self.fanout = fanout

    def forward(self, x):
        y = self.linear(x)
        z = y.permute(0, 2, 1)
        return z + y.sum() if self.fanout else z


class LoweringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = Projection().eval()
        self.samples = [{'x': np.random.default_rng(i).normal(size=(1, 3, 4)).astype(np.float32)}
                        for i in (3, 4)]
        self.traced = torch.jit.trace(self.model, torch.from_numpy(self.samples[0]['x']))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'candidate.mlpackage'

    def test_real_package_contains_conv_and_matches_source(self):
        result = export_candidate(self.traced, self.samples, self.path, 'out')
        self.assertEqual(result['rewrites'], 1)
        model = ct.models.MLModel(str(self.path), compute_units=ct.ComputeUnit.CPU_ONLY)
        ops = [op.type for f in model.get_spec().mlProgram.functions.values()
               for block in f.block_specializations.values() for op in block.operations]
        self.assertIn('conv', ops)
        self.assertNotIn('linear', ops)
        for sample in self.samples:
            expected = self.model(torch.from_numpy(sample['x'])).detach().numpy()
            np.testing.assert_allclose(model.predict(sample)['out'], expected, atol=.02, rtol=.02)

    def test_plain_linear_output_preserves_layout(self):
        model = torch.nn.Linear(4, 6).eval()
        traced = torch.jit.trace(model, torch.from_numpy(self.samples[0]['x']))
        result = export_candidate(traced, self.samples, self.path, 'out')
        self.assertEqual(result['rewrites'], 1)
        saved = ct.models.MLModel(str(self.path), compute_units=ct.ComputeUnit.CPU_ONLY)
        actual = saved.predict(self.samples[1])['out']
        expected = model(torch.from_numpy(self.samples[1]['x'])).detach().numpy()
        self.assertEqual(actual.shape, (1, 3, 6))
        np.testing.assert_allclose(actual, expected, rtol=.02, atol=.02)

    def test_fanout_and_failed_parity_leave_no_candidate(self):
        traced = torch.jit.trace(Projection(fanout=True).eval(), torch.from_numpy(self.samples[0]['x']))
        self.assertEqual(export_candidate(traced, self.samples, self.path, 'out')['rewrites'], 1)
        import shutil
        shutil.rmtree(self.path)
        self.assertIsNone(export_candidate(self.traced, self.samples, self.path, 'out', check=lambda a, b: False))
        self.assertFalse(self.path.exists())

    def test_text_task_checks_and_distinct_probes(self):
        for task in ('classification', 'generation', 'embedding'):
            metadata = {'length': 4, 'vocabSize': 10, 'padID': 0, 'task': task}
            with patch('bridge.ane_lowering.export_candidate') as candidate:
                export_text_candidate(self.traced, None, self.path, metadata, lambda _: None)
                args, kwargs = candidate.call_args
                self.assertFalse(np.array_equal(args[1][0]['attention_mask'], args[1][1]['attention_mask']))
                check = kwargs['check']
                self.assertTrue(check(np.array([[1., 0.]]), np.array([[1., 0.]])))
                self.assertFalse(check(np.array([[0., 1.]]), np.array([[1., 0.]])))

    def test_component_export_opt_in(self):
        original = self.path.parent / 'Model.mlpackage'
        export_component(self.model, self.samples, original, 'out', ane_candidate=True)
        self.assertTrue(original.exists())
        self.assertTrue((self.path.parent / 'Model.ane.mlpackage').exists())

    def test_existing_package_and_insufficient_samples_untouched(self):
        self.path.mkdir()
        (self.path / 'keep').write_text('original')
        self.assertIsNone(export_candidate(self.traced, self.samples, self.path, 'out'))
        self.assertEqual((self.path / 'keep').read_text(), 'original')
        other = self.path.parent / 'other.mlpackage'
        self.assertIsNone(export_candidate(self.traced, self.samples[:1], other, 'out'))
        self.assertFalse(other.exists())
