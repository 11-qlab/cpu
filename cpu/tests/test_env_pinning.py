"""Enforce the project's single most important invariant.

The previous handoff calls label hygiene the most important finding in the
project: multi-threaded BLAS inflates small matmul/im2col labels by 30-100x
(MRE 11061% -> 111% once pinned). The guard is `import _env` before numpy.

Nothing enforced it. An audit on 2026-12-16 found 10 of 33 numpy-using modules
unpinned, including `stratified_train.py` -- the script that produced the
numbers in the original handoff -- and `prod_model.py`, where `import _env` sat
*after* `import numpy` and therefore did nothing at all.

`sitecustomize.py` is not a substitute: it is only imported when the repo root
is the working directory at interpreter startup, so it silently fails to
protect a script run from anywhere else.

This test fails the build if any module imports numpy without pinning first.
"""
import ast
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Files that legitimately import numpy without pinning.
ALLOW = {
    '_env.py',          # is the pin
    'sitecustomize.py',  # sets the env vars directly
}


def _first_imports(tree):
    """Line numbers of the first `_env` and first `numpy` imports at module level."""
    env = np = None
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split('.')[0]
                if root == '_env' and env is None:
                    env = node.lineno
                if root == 'numpy' and np is None:
                    np = node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split('.')[0]
            if root == '_env' and env is None:
                env = node.lineno
            if root == 'numpy' and np is None:
                np = node.lineno
    return env, np


def _modules():
    for p in sorted(ROOT.glob('*.py')):
        if p.name in ALLOW:
            continue
        src = p.read_text()
        if 'numpy' not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:      # pragma: no cover
            continue
        yield p, tree


def test_every_module_pins_blas_before_numpy():
    offenders = []
    for p, tree in _modules():
        env, np = _first_imports(tree)
        if np is None:
            continue
        if env is None:
            offenders.append(f'{p.name}: imports numpy, never imports _env')
        elif env > np:
            offenders.append(f'{p.name}: _env at line {env} but numpy at {np}')
    assert not offenders, (
        'BLAS not pinned before numpy -- labels will be inflated 30-100x:\n  '
        + '\n  '.join(offenders))


def test_env_module_sets_the_expected_vars():
    import _env  # noqa: F401
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        assert os.environ.get(var) == '1', f'{var} not pinned to 1'


def test_features_module_is_importable_and_complete():
    import features
    assert len(features.FEATURE_NAMES) == len(set(features.FEATURE_NAMES))
    assert len(features.FEATURE_NAMES) >= 45


def test_build_script_resolves_headers_and_library():
    """The three things that must line up, against a simulated XNNPACK tree.

    Modelled on the real layout that failed twice:
      XNNPACK/include/xnnpack.h
      XNNPACK/build/local/libXNNPACK.so.0.0     (versioned, no dev symlink)
      XNNPACK/build/local/pthreadpool-source/include/pthreadpool.h
    """
    import subprocess
    import tempfile
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    script = root / 'build_xnnpack_shim.sh'
    assert script.exists()
    with tempfile.TemporaryDirectory() as td:
        t = pathlib.Path(td)
        inc = t / 'XNNPACK' / 'include'
        build = t / 'XNNPACK' / 'build' / 'local'
        ppinc = build / 'pthreadpool-source' / 'include'
        for d in (inc, build, ppinc):
            d.mkdir(parents=True)
        (inc / 'xnnpack.h').write_text('#include <pthreadpool.h>\n')
        (ppinc / 'pthreadpool.h').write_text('typedef int x;\n')
        # deliberately versioned-only: -lXNNPACK would fail on this
        (build / 'libXNNPACK.so.0.0').write_text('')
        r = subprocess.run(['bash', str(script)], capture_output=True, text=True,
                           env={'PATH': '/usr/bin:/bin', 'HOME': str(t),
                                'XNNPACK_INCLUDE': str(inc)})
        out = r.stdout + r.stderr
        assert str(inc / 'xnnpack.h') in out, out
        assert 'pthreadpool  ' in out, out
        assert 'pthreadpool.h not found' not in out, out
        assert 'xnnpack.h not found' not in out, out
        assert 'libXNNPACK.so.0.0' in out, out
        assert '-lXNNPACK' not in out, 'must link the file, not -lXNNPACK'
        # it may stop at gcc (absent here), but never on a resolution error
        assert 'gcc: command not found' in out or r.returncode == 0, out


def test_xnnpack_loader_error_names_the_cause(tmp_path, monkeypatch):
    """A built-but-unloadable shim must say why, not raise a bare OSError.

    The shim links libXNNPACK.so by absolute path at build time, but the
    runtime linker still searches LD_LIBRARY_PATH, so a successful build can
    still fail at first use.
    """
    import importlib
    import benchmark
    fake = tmp_path / 'libxnnpack_conv.so'
    fake.write_bytes(b'\x7fELF not really a library')
    monkeypatch.setattr(benchmark, '_XNN_PATH', fake)
    monkeypatch.setattr(benchmark, '_XNN', None)
    with pytest.raises(RuntimeError) as exc:
        benchmark._xnn()
    msg = str(exc.value)
    assert 'LD_LIBRARY_PATH' in msg, msg
    assert 'cannot open' in msg or 'invalid' in msg or 'file too short' in msg, msg
