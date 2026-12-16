"""Shared test configuration.

Some tests exercise the C kernels, which are compiled on first use and need
`gcc`. The analysis box has no compiler, so those tests are skipped there
rather than failing the suite -- `make test` should be green everywhere.
"""
import pathlib
import shutil

import pytest

_GCC = shutil.which('gcc') is not None

# Files whose tests build and call ckernels/conv.so.
_NEEDS_GCC = {'test_smoke.py', 'test_ckernels.py', 'test_prod_smoke.py'}


def pytest_collection_modifyitems(config, items):
    if _GCC:
        return
    skip = pytest.mark.skip(reason='needs gcc to build ckernels/conv.so')
    for item in items:
        if pathlib.Path(str(item.fspath)).name in _NEEDS_GCC:
            item.add_marker(skip)
