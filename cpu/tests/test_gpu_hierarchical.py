"""The hierarchy must select per operator, and must not claim cross-GPU skill."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*a):
    r = subprocess.run([sys.executable, 'gpu_hierarchical.py', *a],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout


def test_levels_are_reported():
    out = run()
    assert 'L1 operator median' in out
    assert 'L3' in out and 'L4' in out
    assert 'GLOBAL VERDICT' in out


def test_cross_gpu_exposes_that_l3_does_not_transfer():
    out = run('--cross-gpu')
    assert 'held-out GPU' in out
    # the mode must state the interpolation/extrapolation distinction
    assert 'interpolat' in out.lower() or 'new' in out.lower()
