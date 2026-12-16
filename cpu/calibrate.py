import _env  # noqa: F401
"""Calibrate a model for a new backend with a handful of labels.

Adding a backend (a new implementation of an existing operator) does not break
the model's *ranking* -- it breaks its *level*. Measured on XNNPACK, which was
absent from every earlier label set:

    labels for the new backend    p50      p90     spearman
              0               731.8%   877.9%      0.971
              5                13.4%    28.8%      0.970
             10                12.5%    27.6%      0.970

Ranking is already right; only the scale is wrong, by roughly 8x. A single
multiplicative shift estimated from a few labels fixes it. No retraining.

This is the opposite of the cross-machine case (§13.8), where the shift did
nothing -- there the *slopes* differed, so ranking was broken and no scalar
could help. Here the machine and operator are the same and only the
implementation changed.

Usage
-----
    python3 calibrate.py --model data/model.pkl --labels new_backend.csv \\
                         --variant xnnpack

The labels CSV is a normal bench.csv containing only candidates of the new
backend (any small number). Prints the shift and the calibrated accuracy.
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import features
import schema
from model import from_dataframe


def load_model(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return obj['ranker'], obj.get('meta', {})
    return obj, {}


def calibrate(ranker, cal_cands, cal_lat):
    """Median log-ratio between truth and prediction -> multiplicative shift."""
    p = ranker.predict(cal_cands)
    return float(np.median(np.log(cal_lat) - np.log(np.maximum(p, 1e-12))))


def score(ranker, cands, lat, shift=0.0):
    p = ranker.predict(cands) * np.exp(shift)
    rel = np.abs(p - lat) / lat
    rho = spearmanr(p, lat).statistic
    return {'p50': float(np.median(rel)) * 100,
            'p90': float(np.percentile(rel, 90)) * 100,
            'spearman': float(rho) if np.isfinite(rho) else float('nan'),
            'ratio': float(np.median(p / lat))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='data/model.pkl')
    ap.add_argument('--labels', required=True,
                    help='bench.csv of candidates from the new backend')
    ap.add_argument('--holdout', type=float, default=0.5,
                    help='fraction used to *check* the shift; rest calibrates it')
    ap.add_argument('--variant', default=None,
                    help='restrict to this variant (default: all rows)')
    args = ap.parse_args()

    ranker, meta = load_model(args.model)
    profile = meta.get('machine_profile') or getattr(ranker, 'machine', None) or 'x86_avx2'
    schema.set_machine(profile)

    df = pd.read_csv(args.labels)
    if args.variant:
        df = df[df.variant == args.variant].reset_index(drop=True)
    cands, lat, _ = from_dataframe(df)
    lat = np.asarray(lat, float)
    if len(cands) < 4:
        raise SystemExit(f'need at least 4 labels, got {len(cands)}')

    idx = np.random.default_rng(0).permutation(len(cands))
    n_cal = max(3, int(round(len(cands) * (1 - args.holdout))))
    cal, hold = idx[:n_cal], idx[n_cal:]

    before = score(ranker, [cands[i] for i in hold], lat[hold])
    shift = calibrate(ranker, [cands[i] for i in cal], lat[cal])
    after = score(ranker, [cands[i] for i in hold], lat[hold], shift=shift)

    print(f'model        {args.model} ({meta.get("model", "?")}, profile {profile})')
    print(f'new backend  {args.variant or "all rows"}  ({len(cands)} labels)')
    print(f'calibrated on {n_cal}, checked on {len(hold)}\n')
    print(f'{"":10s} {"p50":>8s} {"p90":>8s} {"spearman":>9s} {"pred/true":>10s}')
    for tag, s in (('before', before), ('after', after)):
        print(f'{tag:10s} {s["p50"]:7.1f}% {s["p90"]:7.1f}% '
              f'{s["spearman"]:9.3f} {s["ratio"]:10.3f}')
    print(f'\nshift {shift:+.4f} in log space  (x{np.exp(shift):.3f} on latency)')
    print('Apply it as: pred_calibrated = pred * '
          f'{np.exp(shift):.3f}')


if __name__ == '__main__':
    main()
