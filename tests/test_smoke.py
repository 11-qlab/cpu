import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from schema import Candidate
from features import extract, FEATURE_NAMES
from benchmark import run as bench
from generate_candidates import generate
from model import Ranker


def test_features_keys():
    c = Candidate(op='conv', dims=2, variant='direct', in_shape=(8, 8),
                  channels_in=1, channels_out=4, kernel=3)
    f = extract(c)
    assert set(f.keys()) == set(FEATURE_NAMES)
    assert f['flops_log'] > 0


def test_benchmark_conv2d():
    c = Candidate(op='conv', dims=2, variant='direct', in_shape=(16, 16),
                  channels_in=1, channels_out=4, kernel=3)
    t, syn = bench(c, repeat=1, warmup=0)
    assert t > 0 and syn == 0


def test_benchmark_matmul():
    c = Candidate(op='matmul', dims=2, variant='basic',
                  in_shape=(32, 32), M=32, N=32, K=32)
    t, _ = bench(c, repeat=1, warmup=0)
    assert t > 0


def test_generator_has_all_dims():
    cs = generate()
    assert any(c.dims == 1 for c in cs)
    assert any(c.dims == 2 for c in cs)
    assert any(c.dims == 3 for c in cs)


def test_ranker_fit_predict():
    cs = generate()[:40]
    import random
    random.shuffle(cs)
    lats = [bench(c, repeat=1, warmup=0)[0] for c in cs[:20]]
    r = Ranker().fit(cs[:20], lats)
    p = r.predict(cs[20:30])
    assert len(p) == 10
