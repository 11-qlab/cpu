"""Composition extraction must separate workloads that shapes cannot."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

import gpu_operation_composition as GC

D = GC.PROB_DIR


def _sig(name):
    return GC.composition(os.path.join(D, name))['signature']


@pytest.mark.parametrize('a,b', [
    ('17_Conv2d_InstanceNorm_Divide.py',
     '46_Conv2d_Subtract_Tanh_Subtract_AvgPool.py'),
    ('36_RMSNorm_.py', '40_LayerNorm.py'),
    ('63_conv_standard_2D__square_input__square_kernel.py',
     '82_conv_depthwise_2D_square_input_square_kernel.py'),
    ('4_FP8_Matmul.py', '9_FP4_BlockScaled_Matmul.py'),
])
def test_same_shapes_different_composition(a, b):
    """These pairs share input shapes and differ in latency. The extractor must
    give them different signatures -- this is the whole point."""
    assert _sig(a) != _sig(b), f'{a} and {b} collapsed to one signature'


def test_same_problem_is_stable():
    """Two calls on the same file must agree."""
    a = _sig('1_Square_matrix_multiplication_.py')
    b = _sig('1_Square_matrix_multiplication_.py')
    assert a == b


def test_incomplete_extraction_is_flagged_not_dropped():
    """A loop or branch means the graph may be incomplete; that must be visible."""
    comps = GC.all_compositions()
    statuses = {v['status'] for v in comps.values()}
    assert 'INCOMPLETE' in statuses, (
        'no problem reported an incomplete extraction, which is unlikely for a '
        'suite containing MoE and recurrent models')
    for v in comps.values():
        if v['status'] == 'INCOMPLETE':
            assert v['incomplete'], 'INCOMPLETE without a reason'


def test_depthwise_is_distinguished_by_attribute():
    """Same operation name, different groups -- the attribute must carry it."""
    std = GC.composition(os.path.join(
        D, '63_conv_standard_2D__square_input__square_kernel.py'))
    dw = GC.composition(os.path.join(
        D, '82_conv_depthwise_2D_square_input_square_kernel.py'))
    # both are nn.Conv2d; the discriminator is the groups expression, not the
    # operation name. The standard kernel passes groups=groups, the depthwise one
    # groups=in_channels, and rendering non-literals as '<expr>' erased that.
    assert std['signature'] != dw['signature'], 'conv variants collapsed'
    assert any('groups=in_channels' in o for o in dw['ops']), dw['ops']
    assert not any('groups=in_channels' in o for o in std['ops']), std['ops']
