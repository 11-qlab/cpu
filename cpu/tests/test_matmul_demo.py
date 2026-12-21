"""The matmul demo must not present impossible numbers as usable."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_matmul_demo_flags_monotonicity_violation():
    """512^3 cannot be faster than 256^3; the demo must say so."""
    r = subprocess.run([sys.executable, 'matmul_demo.py',
                        '--sizes', '32,64,128,256,512'],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    out = r.stdout
    assert 'coverage in the fitted pool' in out
    # The wording changed when monotonicity was demoted from a physical law to
    # a heuristic; the test asserts the behaviour, not the phrase.
    assert ('non-monotonic step' in out or 'monotonicity violation' in out), (
        'extrapolation produced a non-monotonic prediction and the demo did '
        'not flag it')
    assert 'measure' in out.lower()
    # and it must not claim the ranking is usable in that case
    assert 'ranking is broken' in out
    assert 'Their ranking is still usable' not in out
