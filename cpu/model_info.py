import _env  # noqa: F401
"""Print what a saved model was trained on, and whether it matches your data.

    python3 model_info.py data/model.pkl
    python3 model_info.py data/model.pkl --data data/bench.csv

The second form checks the model's recorded label statistics against a CSV and
says whether that CSV looks like the data the model was fitted on. A model whose
provenance is unknown cannot be audited: you cannot tell whether the numbers you
measure are in-sample or out-of-sample.
"""
import argparse
import pickle
import sys

import pandas as pd


def load(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        return obj, {}
    return obj.get('ranker'), obj.get('meta', {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--data', default=None,
                    help='label CSV to compare the recorded provenance against')
    args = ap.parse_args()

    ranker, meta = load(args.model)
    print(f'model: {args.model}')
    if not meta:
        print('  WARNING: no provenance recorded (model saved by an older '
              'train.py). It is not possible to tell which labels it used.')
    else:
        for k in ('created', 'source', 'n_labels', 'machine_profile', 'model',
                  'requested_model', 'n_features', 'sklearn_version'):
            if k in meta:
                print(f'  {k:17s} {meta[k]}')

    print(f'  {"machine (live)":17s} {getattr(ranker, "machine", "<not recorded>")}')

    if args.data:
        df = pd.read_csv(args.data)
        print(f'\ncompared against {args.data}')
        print(f'  rows              {len(df)}')
        print(f'  max latency us    {df.latency_s.max()*1e6:.1f}')
        print(f'  median latency us {df.latency_s.median()*1e6:.1f}')
        if meta.get('label_max_us') is not None:
            same_n = len(df) == meta.get('n_labels')
            same_max = abs(df.latency_s.max() * 1e6 - meta['label_max_us']) < 0.5
            if same_n and same_max:
                print('\n  => this looks like the training data (row count and '
                      'slowest label both match)')
            else:
                print('\n  => this is NOT the training data:')
                if not same_n:
                    print(f'     rows {len(df)} vs {meta.get("n_labels")} at fit time')
                if not same_max:
                    print(f'     slowest label {df.latency_s.max()*1e6:.1f} us vs '
                          f'{meta["label_max_us"]:.1f} us at fit time')
                print('     Any score measured on it is out-of-sample.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
