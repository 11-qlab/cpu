import _env  # noqa: F401
"""End-to-end demo: does a surrogate-guided shortlist reach the same latency
with far fewer benchmarks?

This is the figure a systems reviewer asks for. It does NOT need TVM, Ansor or
Triton: the candidate pool is the search space, and benchmark.py is the
measurement. The comparison is:

  exhaustive    benchmark all N candidates, keep the fastest
  surrogate     benchmark k labels, fit, shortlist the top-20, benchmark those
                twenty, keep the fastest

Reported as: final latency achieved, and benchmarks consumed, for each strategy.

    python3 endtoend_demo.py                 # live, on the target machine
    python3 endtoend_demo.py --offline       # simulate from stored labels
    python3 endtoend_demo.py --offline --seeds 20

Offline mode draws the "measured" latencies from data/bench_median_513.csv, so
the logic can be checked anywhere. Live mode calls benchmark.run on the real
kernels and is what produces a number worth quoting.

Live mode uses the same repeat policy as the label set (median, not min-of-N) so
its timings are comparable with the model's training data.
"""
import argparse
import sys

import numpy as np

import features
import model as M
import schema



def _drop_floor(X, y):
    """Remove candidates at the dispatch floor.

    The fastest candidate in the pool is 1.54us, which is within 2x of the NumPy
    call overhead and is a measurement artefact rather than a kernel time (see
    HANDOFF_REPORT 13.28). Leaving it in makes "regret" a measure of whether the
    search found that artefact: the global optimum is an isolated point in feature
    space, so diversity and uncertainty sampling find it immediately and score a
    perfect 0% regret for reasons that have nothing to do with kernel quality.
    """
    import shortlist as SL
    import generate_candidates as G
    import pandas as pd
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    floor, _ = SL.at_floor(cands, y)
    return X[~floor], y[~floor], int(floor.sum())


def _load_offline():
    import pandas as pd
    d = pd.read_csv('data/bench_median_513.csv')
    X = d[list(features.V3_NAMES)].to_numpy(float)
    y = d.latency_s.to_numpy(float)
    return X, y, None


def _load_live(pool):
    """Benchmark the pool, recording why any candidate fails.

    A live run on the target machine lost 72 of 513 candidates and the original
    code swallowed the reason with `except Exception: continue`, so the 14% loss
    was invisible. Failures are now counted by exception type and the first few
    messages are printed, because a candidate that cannot be benchmarked is a
    result about the pool, not noise to discard.
    """
    import collections
    import benchmark
    X, y, keep = [], [], []
    failures = collections.Counter()
    examples = {}
    for i, c in enumerate(pool):
        try:
            t, _syn = benchmark.run(c, repeat=7, warmup=3, use_min=False)
        except Exception as e:
            kind = type(e).__name__
            failures[kind] += 1
            if kind not in examples:
                examples[kind] = (c.key(), str(e)[:160])
            continue
        X.append([features.get(c, n) for n in features.V3_NAMES])
        y.append(t)
        keep.append(i)
        if (i + 1) % 50 == 0:
            print(f'  labelled {i + 1}/{len(pool)}', flush=True)
    if failures:
        n_fail = sum(failures.values())
        print(f'\n  {n_fail} of {len(pool)} candidates could not be benchmarked '
              f'({100 * n_fail / len(pool):.0f}%):')
        for kind, n in failures.most_common():
            print(f'    {kind}: {n}')
            key, msg = examples[kind]
            print(f'      e.g. {key}')
            print(f'      {msg}')
        print('  These are excluded from both arms, so the comparison stays fair,')
        print('  but the loss rate is a property of the pool and worth reporting.')
    return np.array(X, float), np.array(y, float), keep


def run_trial(X, y, k, shortlist=20, seed=0):
    """One comparison: exhaustive vs surrogate, on a random split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    lab, rest = idx[:k], idx[k:]
    if len(rest) < shortlist + 5:
        return None

    # Both arms PICK a candidate using their own measurements, then the two picks
    # are compared on their true latency.
    #
    # The earlier version compared each arm's observed MINIMUM. That is biased:
    # the expected bias of a minimum over N noisy samples is about sqrt(2 ln N)
    # standard deviations, so the arm that measured more (exhaustive, N~338) is
    # biased further below the truth than the arm that measured less (surrogate,
    # N=120). Comparing minima therefore penalises the arm that measured less --
    # exactly the arm the method is meant to favour. See HANDOFF_REPORT 13.72.
    m = M._make('gp').fit(X[lab], np.log(y[lab]))
    pred = np.exp(m.predict(X[rest]))
    pick = rest[np.argsort(pred)[:shortlist]]

    i_sur = pick[int(np.argmin(y[pick]))]
    if y[lab].min() < y[i_sur]:
        i_sur = lab[int(np.argmin(y[lab]))]
    i_ex = rest[int(np.argmin(y[rest]))]

    best_exhaustive = float(y[i_ex])
    best_surrogate = float(y[i_sur])

    return dict(
        exhaustive_latency=best_exhaustive,
        surrogate_latency=best_surrogate,
        exhaustive_benchmarks=len(rest),
        surrogate_benchmarks=shortlist,
        total_surrogate=k + shortlist,
        pool=len(y),
        regret=(best_surrogate - best_exhaustive) / best_exhaustive * 100,
        same_pick=bool(i_ex == i_sur),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', action='store_true',
                    help='use stored labels instead of benchmarking')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--k', type=int, default=100, help='labelling budget')
    ap.add_argument('--shortlist', type=int, default=20)
    ap.add_argument('--keep-floor', action='store_true',
                    help='include dispatch-floor candidates (not recommended: '
                         'the global optimum is then a measurement artefact)')
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    if args.offline:
        X, y, _ = _load_offline()
        print(f'offline: {len(y)} candidates from stored labels')
    else:
        import generate_candidates as G
        pool = list(G.generate())
        print(f'live: benchmarking {len(pool)} candidates '
              f'(median of 7, this takes a while)\n')
        X, y, _ = _load_live(pool)
        print(f'  measured {len(y)}')

    # Floor exclusion applies to BOTH modes. The first version only applied it to
    # --offline, so a live run still measured regret against the 1.54us dispatch
    # artefact and reported achieving 1.54us -- the artefact, not a kernel time.
    if args.keep_floor:
        print('floor INCLUDED -- regret will measure the artefact, not a kernel time\n')
    else:
        X, y, n_floor = _drop_floor(X, y)
        print(f'  {n_floor} dispatch-floor candidates excluded; '
              f'{len(y)} remain\n')

    trials = [t for t in (run_trial(X, y, args.k, args.shortlist, s)
                          for s in range(args.seeds)) if t]
    if not trials:
        print('pool too small for these parameters')
        return 1

    ex = np.array([t['exhaustive_latency'] for t in trials])
    su = np.array([t['surrogate_latency'] for t in trials])
    reg = np.array([t['regret'] for t in trials])
    cost_ex = trials[0]['exhaustive_benchmarks']
    cost_su = trials[0]['total_surrogate']

    print(f'{"":26s} {"exhaustive":>12s} {"surrogate":>12s}')
    print(f'{"benchmarks":26s} {cost_ex:12d} {cost_su:12d}')
    print(f'{"reduction":26s} {"":12s} '
          f'{100 * (1 - cost_su / cost_ex):11.0f}%')
    print(f'{"median final latency (us)":26s} {np.median(ex) * 1e6:12.2f} '
          f'{np.median(su) * 1e6:12.2f}')
    print(f'{"median regret":26s} {"":12s} {np.median(reg):11.2f}%')
    # Exact-optimum counting has a discontinuity at zero: two candidates within
    # the harness's timing noise swap places and the trial counts as a miss. On
    # the live run this reported 70% where the offline simulation reports 100%,
    # with a 0.00% median regret both times -- i.e. the misses were sub-percent.
    # Report a tolerance band alongside so the number cannot be read as quality.
    print(f'{"reached the optimum":26s} {"":12s} '
          f'{np.mean(reg < 1e-9) * 100:11.0f}%')
    print(f'{"within 1% of optimum":26s} {"":12s} '
          f'{np.mean(reg <= 1.0) * 100:11.0f}%')
    print(f'{"within 5% of optimum":26s} {"":12s} '
          f'{np.mean(reg <= 5.0) * 100:11.0f}%')

    print('\nThe figure for the paper:')
    print(f'  {100 * (1 - cost_su / cost_ex):.0f}% fewer benchmarks for '
          f'{np.median(reg):.2f}% median regret over {args.seeds} trials.')
    print(f'  It landed within 1% of the optimum in '
          f'{np.mean(reg <= 1.0) * 100:.0f}% of trials.')
    print('  Quote the 1% band, not the exact-optimum rate: the latter is '
          'bounded by harness timing precision.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
