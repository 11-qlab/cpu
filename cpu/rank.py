import _env  # noqa: F401  pins BLAS threads before numpy
import argparse, pickle, os
import pandas as pd
from features import FEATURE_NAMES, extract
from generate_candidates import generate
from model import Ranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='data/model.pkl')
    ap.add_argument('--topk', type=int, default=20)
    ap.add_argument('--out', type=str, default='data/ranked.csv')
    args = ap.parse_args()

    with open(args.model, 'rb') as f:
        ranker: Ranker = pickle.load(f)['ranker']

    pool = generate()
    pred = ranker.predict(pool)

    # (pred latency, bytes_read) — deterministic tie-break for near-equal preds
    order = sorted(range(len(pool)),
                   key=lambda i: (pred[i], extract(pool[i])['bytes_rw_log']))

    rows = []
    for r, i in enumerate(order[: args.topk]):
        c = pool[i]
        row = {'rank': r, 'pred_latency_ms': float(pred[i]) * 1e3,
               'op': c.op, 'dims': c.dims, 'variant': c.variant,
               'in_shape': str(c.in_shape),
               'cin': c.channels_in, 'cout': c.channels_out, 'kernel': c.kernel}
        row.update(extract(c))
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f'[saved] {args.out}  (top-{args.topk})')
    print(df[['rank', 'op', 'dims', 'variant', 'in_shape', 'pred_latency_ms']]
          .to_string(index=False))


if __name__ == '__main__':
    main()
