"""Literal-operand proof for permutation pairs captured from TorchScript."""
import copy
import unittest

import torch

from bridge.ane_opt import eliminate_redundant_transposes
from bridge.graph import build_graph
from bridge.graph_capture import graph_from_torchscript


class Pair(torch.nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 1).transpose(1, 2)


def fixture():
    sample = (torch.randn(2, 3, 4),)
    return graph_from_torchscript(torch.jit.trace(Pair(), sample), sample)


def rebuild(graph):
    return build_graph(nodes=graph['nodes'], capture_method='torchscript',
                       inputs=graph['inputs'], outputs=graph['outputs'],
                       state=graph['state'], unsupported_ops=graph['unsupportedOps'])


class TracedPermutationTests(unittest.TestCase):
    def test_real_trace_produces_candidate(self):
        graph = fixture()
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(len(record['applied']), 1)
        self.assertFalse(any(n['op'] in ('aten::permute', 'aten::transpose') for n in new['nodes']))
        self.assertEqual(new['outputs'][0]['nodeId'], graph['inputs'][0]['nodeId'])

    def test_unknown_or_contradictory_operands_are_not_rewritten(self):
        for defect in ('dynamic', 'mismatch', 'wrong_op', 'extra_input', 'unknown_rank'):
            with self.subTest(defect=defect):
                graph = copy.deepcopy(fixture())
                perm = next(n for n in graph['nodes'] if n['op'] == 'aten::permute')
                axis_list = next(n for n in graph['nodes'] if n['id'] == perm['inputs'][1])
                const = next(n for n in graph['nodes'] if n['id'] == axis_list['inputs'][1])
                if defect == 'dynamic':
                    const['op'] = 'placeholder'
                elif defect == 'mismatch':
                    perm['attrs']['dims'] = [0, 1, 2]
                elif defect == 'wrong_op':
                    axis_list['op'] = 'custom::ListConstruct'
                elif defect == 'extra_input':
                    perm['inputs'].append(const['id'])
                else:
                    next(n for n in graph['nodes'] if n['id'] == perm['inputs'][0])['shape'] = None
                graph = rebuild(graph)
                new, record = eliminate_redundant_transposes(graph)
                self.assertEqual(record['applied'], [])
                self.assertEqual(new, graph)

    def test_intermediate_fanout_is_never_removed(self):
        graph = fixture()
        perm = next(n for n in graph['nodes'] if n['op'] == 'aten::permute')
        graph['outputs'].append({'name': 'intermediate', 'nodeId': perm['id']})
        graph = rebuild(graph)
        new, record = eliminate_redundant_transposes(graph)
        self.assertEqual(record['applied'], [])
        self.assertEqual(new, graph)
