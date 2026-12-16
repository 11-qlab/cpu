import _env  # noqa: F401  pins BLAS threads before numpy
"""Diagnose top-1 misses: which candidate does the model pick, what is the
true top-1, and which classes are blind spots (in true-top-N but not in
pred-top-M)."""
import argparse, pickle, random
import numpy as np
from generate_candidates import generate
from benchmark import run as bench
from model import Ranker


def fmt(c, pred, true):
    return (f"pred={pred*1e6:8.2f}us  true={true*1e6:8.2f}us  "
            f"{c.op:6s} d={c.dims} {c.variant:8s} "
            f"shape={c.in_shape} cin={c.channels_in} cout={c.channels_out} k={c.kernel}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='data/model_active.pkl')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--topn', type=int, default=10)
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        ranker: Ranker = pickle.load(f)['ranker']

    pool = generate()
    random.Random(args.seed).shuffle(pool)
    test = pool[: args.n_test]
    true_lat = np.array([bench(c)[0] for c in test])
    pred_lat = ranker.predict(test)

    print(f'=== TRUE top-{args.topn} (ground truth) ===')
    for i in np.argsort(true_lat)[: args.topn]:
        print('  ' + fmt(test[i], pred_lat[i], true_lat[i]))

    print(f'\n=== PRED top-{args.topn} (what surrogate picks) ===')
    for i in np.argsort(pred_lat)[: args.topn]:
        print('  ' + fmt(test[i], pred_lat[i], true_lat[i]))

    top1_pred = int(np.argmin(pred_lat))
    top1_true = int(np.argmin(true_lat))
    print('\n=== TOP-1 MISS ===')
    print('  pred top-1: ' + fmt(test[top1_pred], pred_lat[top1_pred], true_lat[top1_pred]))
    print('  true top-1: ' + fmt(test[top1_true], pred_lat[top1_true], true_lat[top1_true]))
    print(f'  regret    = {(true_lat[top1_pred] - true_lat[top1_true])*1e6:.2f} us')

    # Blind spots: in true-top-5 but never enters pred-top-20
    true_top5 = set(np.argsort(true_lat)[:5])
    pred_top20 = set(np.argsort(pred_lat)[:20])
    missing = true_top5 - pred_top20
    if missing:
        print('\n=== In TRUE top-5 but NOT in PRED top-20 (blind spots) ===')
        for i in missing:
            print('  ' + fmt(test[i], pred_lat[i], true_lat[i]))
    else:
        print('\n(no true-top-5 candidate is missing from pred-top-20)')


if __name__ == '__main__':
    main()
