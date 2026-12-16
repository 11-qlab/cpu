import _env  # noqa: F401  pins BLAS threads before numpy
import argparse, pickle, random, os
import pandas as pd
from tqdm import tqdm

from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, evaluate, to_dataframe, from_dataframe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-bench', type=int, default=200)
    ap.add_argument('--out', type=str, default='data/model.pkl')
    ap.add_argument('--data', type=str, default='data/bench.csv')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--feature-set', default='v2', choices=('v2', 'v3'),
                    help="v2 = the 54 features every published number uses; "
                         "v3 = v2 + explicit py_calls and op x variant identity "
                         "(same or better accuracy, physically interpretable "
                         "weights -- see HANDOFF_REPORT 13.4)")
    ap.add_argument('--machine-profile', default='x86_avx2',
                    help='microarchitecture the labels came from; must match '
                         'the box that produced them (see schema.MACHINE_PROFILES)')
    ap.add_argument('--model', default='auto',
                    choices=('auto', 'huber', 'ridge', 'gbm'))
    ap.add_argument('--from-csv', default=None,
                    help='retrain from an existing label CSV instead of '
                         'benchmarking. Use this when the labels already '
                         'exist (they are the expensive part).')
    ap.add_argument('--skip-variant', action='append', default=[],
                    help='drop candidates of this variant before sampling, '
                         'e.g. --skip-variant xnnpack when the shim is not '
                         'built. Repeatable.')
    ap.add_argument('--repeat', type=int, default=7,
                    help='timed repetitions per candidate; the label is the '
                         'minimum (default 7). Raising it lowers labels '
                         'systematically -- see label_variance.py -- so if you '
                         'change it, relabel the whole pool, never part of it.')
    ap.add_argument('--counters', action='store_true',
                    help='capture perf counters per label (Path B). Needs a '
                         'PMU; see perf_counters.available().')
    args = ap.parse_args()

    repeat = args.repeat

    def bench_fn(c, axes=None):
        return bench(c, axes, repeat=repeat)
    if args.counters:
        from perf_counters import available, CounterGroup
        from benchmark import run_with_counters
        state, why = available()
        print(f'[counters] {state}: {why}')
        if state != 'full':
            raise SystemExit(
                'hardware counters unavailable, so --counters would write a '
                'CSV that counter_predictor.py cannot use. Run perf_counters.py '
                'to see why, or drop --counters.')
        group = CounterGroup()
        def bench_fn(c, axes=None):
            return run_with_counters(c, axes, repeat=repeat, group=group)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    if args.from_csv:
        # NOTE: no local `from model import Ranker` here. A local import binds
        # the name for the whole function, so the benchmarking path below would
        # hit UnboundLocalError when this branch did not run.
        import numpy as np
        import pandas as pd
        from schema import set_machine
        set_machine(args.machine_profile)
        df = pd.read_csv(args.from_csv)
        cands, lats, _ = from_dataframe(df)
        print(f'[load] {len(cands)} labelled candidates from {args.from_csv}')
        ranker = Ranker(args.model, feature_set=args.feature_set).fit(
            cands, np.asarray(lats, float))
        print(f'[fit] model={ranker.selected_model} profile={ranker.machine}')
        with open(args.out, 'wb') as f:
            pickle.dump({'ranker': ranker,
                         'meta': _provenance(args, df, ranker, len(cands))}, f)
        print(f'[saved] {args.out}')
        return
    os.makedirs(os.path.dirname(args.data) or '.', exist_ok=True)

    pool = generate()
    if args.skip_variant:
        before = len(pool)
        pool = [c for c in pool if c.variant not in set(args.skip_variant)]
        print(f'[skip] {before - len(pool)} candidates dropped '
              f'({", ".join(args.skip_variant)}); pool now {len(pool)}')
    if args.n_bench > len(pool):
        raise SystemExit(f'--n-bench {args.n_bench} exceeds pool size {len(pool)}')
    random.Random(args.seed).shuffle(pool)
    train_set = pool[: args.n_bench]
    hold_set = pool[args.n_bench: args.n_bench + 100]

    cands, lats, syns, ctrs = [], [], [], []
    print(f'[bench] {len(train_set)} candidates...')
    for c in tqdm(train_set):
        out = bench_fn(c)
        t, s = out[0], out[1]
        cands.append(c); lats.append(t); syns.append(s)
        if args.counters:
            ctrs.append(out[2])

    df = to_dataframe(cands, lats, syns)
    if args.counters:
        for k in ctrs[0]:
            df[k] = [d.get(k, 0) for d in ctrs]
    df.to_csv(args.data, index=False)
    print(f'[saved] {args.data}')

    ranker = Ranker(args.model, feature_set=args.feature_set).fit(cands, lats)
    print('[fit] done')

    h_c, h_l, h_s = [], [], []
    print(f'[bench] {len(hold_set)} held-out candidates...')
    for c in tqdm(hold_set):
        out = bench_fn(c)
        t, s = out[0], out[1]
        h_c.append(c); h_l.append(t); h_s.append(s)

    if h_c:
        m = evaluate(ranker, h_c, h_l, k=10)
        print(f'[eval] held-out  spearman={m["spearman"]:+.3f}  '
              f'top-{m["k"]} hit={m["top_k_hit"]:.2f}  '
              f'regret={m["regret_s"]*1e3:+.3f} ms '
              f'({m["regret_frac"]*100:.1f}% of true-top-{m["k"]})')

    with open(args.out, 'wb') as f:
        pickle.dump({'ranker': ranker,
                     'meta': _provenance(args, df, ranker, len(cands))}, f)
    print(f'[saved] {args.out}')


def _provenance(args, df, ranker, n):
    """What a model needs to carry so it can be trusted later.

    A model pickle that does not say which labels, which machine profile and
    which feature set produced it cannot be audited -- you cannot even tell
    whether the data you have is the data it was fitted on.
    """
    import datetime
    import sklearn
    from features import FEATURE_NAMES
    return {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'source': args.from_csv or args.data,
        'n_labels': int(n),
        'machine_profile': ranker.machine,
        'model': ranker.selected_model,
        'requested_model': args.model,
        'n_features': len(ranker.feature_names),
        'feature_set': getattr(ranker, 'feature_set', 'v2'),
        'sklearn_version': sklearn.__version__,
        'label_max_us': float(df['latency_s'].max() * 1e6),
        'label_median_us': float(df['latency_s'].median() * 1e6),
    }


if __name__ == '__main__':
    main()
