import _env  # noqa: F401  pins BLAS threads before numpy
"""Identify the two persistent bugs:
  1) which candidate is the k=20 32ms spike
  2) is pool(128,k=2) a timing-noise issue or a real model error
  3) top under/over-predictions (feature blind spots)"""
import argparse, pickle, random, time
import numpy as np
from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, regret_at_k


def fmt(c):
    return (f"{c.op:6s} d={c.dims} {c.variant:8s} {c.in_shape} "
            f"cin={c.channels_in} cout={c.channels_out} k={c.kernel}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='data/model_active_q.pkl')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    ranker = pickle.load(open(args.model, 'rb'))['ranker']
    pool = generate()
    random.Random(args.seed).shuffle(pool)
    test = pool[: args.n_test]

    true_lat = np.array([bench(c)[0] for c in test])
    pred_lat = ranker.predict(test)

    # 1) k=20 culprit
    top20 = np.argsort(pred_lat)[:20]
    contrib = []
    for i in top20:
        contrib.append((true_lat[i], i, pred_lat[i]))
    contrib.sort(reverse=True)
    print("=== Top-3 regret contributors in pred-top-20 ===")
    for true_t, i, pred_t in contrib[:3]:
        print(f"  true={true_t*1e6:9.2f}us  pred={pred_t*1e6:9.2f}us  {fmt(test[i])}")

    # top-1 detail
    t1 = int(np.argmin(true_lat)); p1 = int(np.argmin(pred_lat))
    print("=== Top-1 detail ===")
    print(f"  true top-1: pred={pred_lat[t1]*1e6:7.2f}us  true={true_lat[t1]*1e6:7.2f}us  {fmt(test[t1])}")
    print(f"  pred top-1: pred={pred_lat[p1]*1e6:7.2f}us  true={true_lat[p1]*1e6:7.2f}us  {fmt(test[p1])}")
    print()

    # 2) pool(128,k=2) timing noise check
    print("\n=== pool(128,k=2) timing distribution (30 repeats) ===")
    target = None
    for c in test:
        if c.op == 'pool' and c.dims == 1 and c.in_shape == (128,) and c.kernel == 2:
            target = c
            break
    if target is not None:
        from benchmark import _fn
        fn = _fn(target)
        fn()  # warmup
        ts = []
        for _ in range(30):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        ts = np.array(ts) * 1e6
        print(f"  min={ts.min():.2f}us  median={np.median(ts):.2f}us  "
              f"mean={ts.mean():.2f}us  max={ts.max():.2f}us  std={ts.std():.2f}us")
        print(f"  p10={np.percentile(ts,10):.2f}  p90={np.percentile(ts,90):.2f}")
        pred = ranker.predict([target])[0] * 1e6
        print(f"  pred={pred:.2f}us")
    else:
        print("  (not found in test set)")

    # 3) top under/over predictions
    diff = true_lat - pred_lat
    print("\n=== Top-5 UNDER-predictions (model says fast, really slow) ===")
    for i in np.argsort(diff)[-5:][::-1]:
        print(f"  pred={pred_lat[i]*1e6:8.2f}us  true={true_lat[i]*1e6:8.2f}us  "
              f"ratio={true_lat[i]/max(pred_lat[i],1e-9):6.1f}x  {fmt(test[i])}")

    print("\n=== Top-5 OVER-predictions (model says slow, really fast) ===")
    for i in np.argsort(diff)[:5]:
        print(f"  pred={pred_lat[i]*1e6:8.2f}us  true={true_lat[i]*1e6:8.2f}us  "
              f"ratio={pred_lat[i]/max(true_lat[i],1e-9):6.1f}x  {fmt(test[i])}")


if __name__ == '__main__':
    main()
