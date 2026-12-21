"""The dataset checker must diagnose the current data, not flatter it."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_flags_the_known_weaknesses():
    r = subprocess.run([sys.executable, 'gpu_data_check.py',
                        'data/gpu_kernelbench_v3.csv'],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    out = r.stdout
    # rows are LLM samples, not implementations
    assert 'rows-are-implementations' in out and 'FAIL' in out
    # almost every operator has too few distinct problems
    assert 'shape-variation-per-op' in out
    # ref_ms is missing for more than half the rows
    assert 'reference-time-present' in out
    # and it must not exit 0 while failing
    assert r.returncode == 1


def test_reports_missing_measurement_metadata():
    r = subprocess.run([sys.executable, 'gpu_data_check.py',
                        'data/gpu_kernelbench_v3.csv', '--json'],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    import json
    rows = json.loads(r.stdout)
    names = {x['check'] for x in rows}
    assert 'spread-recorded' in names
    assert 'load-recorded' in names
    assert not next(x for x in rows if x['check'] == 'spread-recorded')['ok']
