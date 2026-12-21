"""The applicability check must separate usable from unusable, with reasons."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    r = subprocess.run([sys.executable, 'can_surrogate.py', *args],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout


def test_in_range_shape_is_usable():
    out = run('--op', 'conv', '--dims', '2', '--shape', '32,32',
              '--cin', '3', '--cout', '16', '--kernel', '3')
    assert '4 of 4 variants usable' in out
    assert 'MEASURE' not in out


def test_out_of_range_shape_is_refused_with_reasons():
    out = run('--op', 'conv', '--dims', '2', '--shape', '64,64',
              '--cin', '3', '--cout', '32', '--kernel', '3')
    assert '0 of 4 variants usable' in out
    # the reasons must name what is out of range, not just refuse
    assert 'cout=32 outside' in out
    assert 'above gate' in out


def test_matmul_beyond_pool_is_refused():
    out = run('--op', 'matmul', '--M', '512', '--N', '512', '--K', '512')
    assert '0 of 1 variants usable' in out
    assert 'outside' in out


def test_mismatched_arguments_are_rejected():
    """--M on a conv invocation must fail, not be silently ignored."""
    import subprocess
    r = subprocess.run([sys.executable, 'can_surrogate.py', '--op', 'conv',
                        '--shape', '32,32', '--M', '512'],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0, '--M was silently ignored on a conv invocation'
    assert 'matmul only' in (r.stderr + r.stdout)


def test_matmul_rejects_conv_arguments():
    import subprocess
    r = subprocess.run([sys.executable, 'can_surrogate.py', '--op', 'matmul',
                        '--M', '128', '--N', '128', '--K', '128',
                        '--cin', '5'],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0, '--cin was silently ignored on a matmul invocation'
    assert 'conv/pool/reduce' in (r.stderr + r.stdout)
