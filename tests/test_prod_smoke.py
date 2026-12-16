import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import _env  # noqa: F401
import numpy as np


def test_runner_produces_accepted_label():
    from schema import Candidate
    from prod_runner import Runner
    c = Candidate(op='matmul', dims=2, variant='basic',
                  in_shape=(64, 64), M=64, N=64, K=64)
    # Production defaults: warmup=5, min_reps=25, stability metric p10/min < 2.0
    r = Runner(pin_cpu=0)
    res = r.measure(c)
    assert res.latency_ns > 0
    # variance == p10/min >= 1.0 by construction; accepted means < 2.0
    assert res.variance >= 1.0
    assert res.accepted, f'stability={res.variance:.3f} (want < 2.0)'


def test_runner_rejects_unstable_label_on_tiny_kernel():
    """A tiny kernel's timing is dominated by noise; either it accepts
    (fast-end consistent) or rejects cleanly (never a crash)."""
    from schema import Candidate
    from prod_runner import Runner
    c = Candidate(op='reduce', dims=1, variant='basic',
                  in_shape=(32,), channels_in=1)
    r = Runner(pin_cpu=0, min_reps=10)
    res = r.measure(c)
    assert res.latency_ns > 0
    assert isinstance(res.accepted, bool)


def test_candidate_space_bounded():
    from generate_candidates import generate
    from prod_candidates import generate_space
    c = next(c for c in generate()
             if c.op == 'conv' and c.dims == 2 and c.kernel == 3)
    space = generate_space(c, budget=200)
    assert 1 <= len(space) <= 200
    assert all(isinstance(item, tuple) and len(item) == 2 for item in space)
    # axes are non-trivial (real tiled C kernel exists now)
    assert any(ax.tile_h > 1 or ax.tile_w > 1 for _, ax in space)


def test_features_extend_base():
    from generate_candidates import generate
    from prod_features import extract, FEATURE_NAMES
    from prod_candidates import OptAxes
    c = next(c for c in generate() if c.op == 'conv' and c.dims == 2)
    ax = OptAxes(tile_h=32, tile_w=32, vector=4, unroll=2, threads=1)
    f = extract(c, axes=ax)
    assert set(f.keys()) == set(FEATURE_NAMES)
    assert f['tile_area'] == 1024
    assert f['vector'] == 4


def test_orchestrator_cache_hit():
    from schema import Candidate
    from prod_orchestrator import Orchestrator
    from prod_candidates import OptAxes
    c = Candidate(op='matmul', dims=2, variant='basic',
                  in_shape=(32, 32), M=32, N=32, K=32)
    ax = OptAxes(tile_h=1, tile_w=1, vector=1, unroll=1, threads=1)
    orch = Orchestrator(workers=1, cache_path='/tmp/kbench_test_cache.pkl',
                        timeout_s=10)
    try:
        # New API: label expects (candidate, axes) tuples
        r1 = orch.label([(c, ax)])[0]
        assert r1['latency_ns'] > 0
        # Second call with same (c, axes) must hit the cache
        stats_before = dict(orch.stats())
        orch.label([(c, ax)])
        stats_after = orch.stats()
        assert stats_after['hits'] == stats_before['hits'] + 1
    finally:
        orch.close()


def test_tiled_kernel_differs_from_untiled():
    """The whole point of option B: tile/unroll must change the label."""
    from generate_candidates import generate
    from benchmark import run
    from prod_candidates import OptAxes
    c = next(c for c in generate()
             if c.op == 'conv' and c.dims == 2
             and c.in_shape == (32, 32) and c.channels_out == 8 and c.kernel == 3)
    # tile=1 (bad) vs full tile + unroll=8 (good)
    bad = run(c, OptAxes(1, 1, 1, 1, 1), repeat=11, warmup=3)[0]
    good = run(c, OptAxes(32, 32, 1, 8, 1), repeat=11, warmup=3)[0]
    # Must differ by >=20%. It should be 1.5-4x but be conservative on noisy CI.
    ratio = bad / good
    assert ratio > 1.2, f'tile spread only {ratio:.2f}x; tiled kernel not effective'
