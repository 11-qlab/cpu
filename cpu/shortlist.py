import _env  # noqa: F401
"""Rank a candidate pool you have never benchmarked, with intervals and a
distribution warning.

Everything measured so far is in-distribution: candidates held out from the
same 513-candidate pool the model was fitted on. That is the easy case. The
project's actual claim is that prediction can replace an expensive run on
*new* workloads, and a model that silently extrapolates is worse than no model
at all -- it returns a confident number for a shape it has never seen.

So this does three things:

  1. ranks a pool by predicted latency (the ranker, unchanged)
  2. attaches a conformal interval to each prediction (the interval, unchanged)
  3. flags candidates that fall outside the reference distribution

The flag is a nearest-neighbour test in standardised feature space: a candidate
whose distance to its closest reference point exceeds the 95th percentile of
reference-to-reference distances is extrapolating, and its interval should not
be trusted. That is a cheap, honest guard -- it does not claim to detect every
kind of shift, only "this is unlike anything the model was fitted on".

Usage
-----
    python3 shortlist.py --model data/model.pkl --reference data/bench_arm64_400.csv
    python3 shortlist.py ... --pool-file candidates.json
    python3 shortlist.py ... --topk 15 --alpha 0.10
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import features
import schema
from conformal import ConformalRanker
from generate_candidates import generate
from model import from_dataframe


def reference_matrix(cands, names):
    return np.array([[features.get(c, k) for k in names] for c in cands],
                    dtype=float)


class DistributionGuard:
    """Flags candidates unlike the reference set.

    Deliberately simple: standardise on the reference, then compare each
    candidate's nearest-neighbour distance against the reference's own
    distribution of nearest-neighbour distances. No assumption about the
    shape of the data, and it costs one extra column of arithmetic.
    """

    def __init__(self, cands, names, percentile=95):
        X = reference_matrix(cands, names)
        self.names = list(names)
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std
        self.nn = NearestNeighbors(n_neighbors=2).fit(Xs)
        d, _ = self.nn.kneighbors(Xs)
        self.threshold = float(np.percentile(d[:, 1], percentile))
        self.percentile = percentile

    def score(self, cands):
        X = reference_matrix(cands, self.names)
        Xs = (X - self.mean) / self.std
        d, _ = self.nn.kneighbors(Xs, n_neighbors=1)
        dist = d[:, 0]
        return dist, dist > self.threshold


# Dispatch floor. Below about this latency a measurement is the Python/NumPy
# call machinery rather than the kernel, so candidates there cannot be ranked
# and should be treated as a tie group.
#
# Published overheads (report 13.28): NumPy call overhead 0.6 us (d2l TVM
# chapter), np.ones(1).sum() 1166 ns flat from 1 to 100 elements
# (byanshuman.page), NumPy small-array ops 345-1550 ns (lightarray vs NumPy
# 2.5.3). PyTorch dispatch is 6-11 us on real CUDA tensors, which is why a
# torch-based harness has a much higher floor.
#
# Measured on this pool: the fastest candidate is 1.54 us, at the top of the
# NumPy range. Excluding the three candidates under 3 us leaves median top-20
# regret unchanged at 1.8% and cuts its standard deviation 3x (3.6 -> 1.2).
DISPATCH_FLOOR_US = 3.0


def at_floor(cands, lat, floor_us=DISPATCH_FLOOR_US):
    """Candidates whose latency is at or below the dispatch floor.

    Returns (mask, note). These should not be ranked: their measured latency is
    the call overhead, not a property of the kernel, so any ordering among them
    is noise. Rank the rest and treat these as a tie group.
    """
    lat = np.asarray(lat, float)
    mask = lat <= floor_us * 1e-6
    n = int(mask.sum())
    if n == 0:
        return mask, f'no candidates at or below the {floor_us} us floor'
    return mask, (f'{n} candidate(s) at or below the {floor_us} us dispatch '
                  f'floor -- treat as a tie group, do not rank')


def load_pool(path=None):
    if path is None:
        return generate()
    with open(path) as f:
        specs = json.load(f)
    from schema import Candidate
    return [Candidate(**s) for s in specs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='data/model.pkl')
    ap.add_argument('--reference', default='data/bench_arm64_400.csv',
                    help='label CSV the model was trained on (see model_info.py)')
    ap.add_argument('--pool-file', default=None,
                    help='JSON list of Candidate kwargs; default is the '
                         'generated 513-candidate pool')
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--alpha', type=float, default=0.10,
                    help='miscoverage for the conformal interval (0.10 = 90%%)')
    ap.add_argument('--profile', default=None)
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        obj = pickle.load(f)
    ranker = obj['ranker'] if isinstance(obj, dict) else obj
    meta = obj.get('meta', {}) if isinstance(obj, dict) else {}

    profile = args.profile or getattr(ranker, 'machine', None) or 'x86_avx2'
    schema.set_machine(profile)
    if meta.get('machine_profile') and meta['machine_profile'] != profile:
        print(f'warning: model was fitted under {meta["machine_profile"]}, '
              f'running under {profile}')

    ref_cands, ref_lat, _ = from_dataframe(pd.read_csv(args.reference))
    ref_lat = np.asarray(ref_lat, float)
    names = getattr(ranker, 'feature_names', features.V2_NAMES)

    # Re-calibrate on the reference labels so the interval reflects this model
    # on this data, rather than inheriting whatever it was fitted with.
    cr = ConformalRanker(alpha=args.alpha, model='huber').fit(ref_cands, ref_lat)
    cr.ranker = ranker
    p_ref = ranker.predict(ref_cands)
    scores = np.abs(np.log(p_ref) - np.log(ref_lat))
    k = int(np.ceil((len(scores) + 1) * (1 - args.alpha)))
    cr.scale_ = float(np.sort(scores)[min(k, len(scores)) - 1])

    guard = DistributionGuard(ref_cands, names)

    pool = load_pool(args.pool_file)
    pred = ranker.predict(pool)
    lo, hi = cr.predict_interval(pool)
    dist, ood = guard.score(pool)

    order = np.argsort(pred)[:args.topk]
    print(f'model      {args.model}  ({meta.get("model", getattr(ranker, "selected_model", "?"))}, '
          f'{len(names)} features, profile {profile})')
    print(f'reference  {args.reference}  ({len(ref_cands)} labels)')
    print(f'interval   {1 - args.alpha:.0%} conformal, width factor '
          f'{np.exp(cr.scale_):.2f}x')
    print(f'pool       {len(pool)} candidates, {int(ood.sum())} outside the '
          f'reference distribution\n')
    print(f'{"#":>3s} {"class":22s} {"shape":14s} {"pred us":>9s} '
          f'{"90% interval":>20s} {"flag":>6s}')
    for rank, i in enumerate(order, 1):
        c = pool[i]
        flag = 'OOD' if ood[i] else ''
        print(f'{rank:3d} {c.op + "/d" + str(c.dims) + "/" + c.variant:22s} '
              f'{str(c.in_shape):14s} {pred[i]*1e6:9.1f} '
              f'{lo[i]*1e6:9.1f} - {hi[i]*1e6:8.1f} {flag:>6s}')

    if ood[order].any():
        print(f'\nWARNING: {int(ood[order].sum())} of the top {args.topk} are '
              f'outside the reference distribution. Their intervals are not '
              f'calibrated for that region -- benchmark those before trusting '
              f'the ranking.')


if __name__ == '__main__':
    main()
