import _env  # noqa: F401  pins BLAS threads before numpy
"""regret@K curve on a held-out set. Resolves whether the surrogate is
useful for top-1 selection (regret@1 small) or only shortlisting
(regret@1 large, regret@10 small)."""
import argparse, random, pickle, os
import numpy as np
import pandas as pd
from tqdm import tqdm

from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, regret_at_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='data/model.pkl')
    ap.add_argument('--n-test', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1)   # different from train seed
    ap.add_argument('--ks', type=str, default='1,5,10,20,50')
    ap.add_argument('--out', type=str, default='data/regret_curve.csv')
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        ranker: Ranker = pickle.load(f)['ranker']

    pool = generate()
    random.Random(args.seed).shuffle(pool)
    test = pool[: args.n_test]

    true_lat = np.array([bench(c)[0] for c in tqdm(test, desc='bench')])
    pred_lat = ranker.predict(test)
    ks = [int(x) for x in args.ks.split(',')]

    rows = []
    for k in ks:
        kk = min(k, len(true_lat))
        reg = regret_at_k(pred_lat, true_lat, k=kk)
        denom = float(np.sort(true_lat)[:kk].sum()) + 1e-12
        rows.append({'k': kk,
                     'regret_s': reg,
                     'regret_frac': reg / denom,
                     'true_topk_sum_s': float(np.sort(true_lat)[:kk].sum()),
                     'pred_topk_sum_s': float(true_lat[np.argsort(pred_lat)[:kk]].sum())})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f'\n[saved] {args.out}')
    print(df.to_string(index=False,
          float_format=lambda x: f'{x:.4g}'))


if __name__ == '__main__':
    main()
