import _env  # noqa: F401  pins BLAS threads before numpy
import argparse, pickle, random, os
import pandas as pd
from tqdm import tqdm

from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, evaluate, to_dataframe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-bench', type=int, default=200)
    ap.add_argument('--out', type=str, default='data/model.pkl')
    ap.add_argument('--data', type=str, default='data/bench.csv')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(args.data) or '.', exist_ok=True)

    pool = generate()
    random.Random(args.seed).shuffle(pool)
    train_set = pool[: args.n_bench]
    hold_set = pool[args.n_bench: args.n_bench + 100]

    cands, lats, syns = [], [], []
    print(f'[bench] {len(train_set)} candidates...')
    for c in tqdm(train_set):
        t, s = bench(c)
        cands.append(c); lats.append(t); syns.append(s)

    to_dataframe(cands, lats, syns).to_csv(args.data, index=False)
    print(f'[saved] {args.data}')

    ranker = Ranker().fit(cands, lats)
    print('[fit] done')

    h_c, h_l, h_s = [], [], []
    print(f'[bench] {len(hold_set)} held-out candidates...')
    for c in tqdm(hold_set):
        t, s = bench(c)
        h_c.append(c); h_l.append(t); h_s.append(s)

    if h_c:
        m = evaluate(ranker, h_c, h_l, k=10)
        print(f'[eval] held-out  spearman={m["spearman"]:+.3f}  '
              f'top-{m["k"]} hit={m["top_k_hit"]:.2f}  '
              f'regret={m["regret_s"]*1e3:+.3f} ms '
              f'({m["regret_frac"]*100:.1f}% of true-top-{m["k"]})')

    with open(args.out, 'wb') as f:
        pickle.dump({'ranker': ranker}, f)
    print(f'[saved] {args.out}')


if __name__ == '__main__':
    main()
