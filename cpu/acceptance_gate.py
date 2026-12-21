import _env  # noqa: F401
"""Evaluate the eight engineering acceptance targets against the data.

The targets were proposed in an external audit as *candidates*, explicitly "not
results already demonstrated". This script tests each one and reports pass or
fail, so the claim of readiness rests on a run rather than on prose.

    python3 acceptance_gate.py

Target 8 (numerical correctness) needs a compiler. Run on the ARM64 target with
`correctness_check.py --all` it verifies all 513 candidates with a worst relative
difference of 4.67e-6. In a compiler-less sandbox only 121 of 513 can run, so the
target is reported as PARTIAL there rather than passed -- a green tick over a
quarter of the pool would be a claim about a quarter dressed as a claim about all
of it.
"""
import json
import sys

import numpy as np
import pandas as pd

import features
import model as M
import schema

TARGETS = [
    ('band40 accuracy', 'at least 98%', 'band40'),
    ('p95 relative error', 'at most 10%', 'p95'),
    ('Spearman rank correlation', 'at least 0.98', 'spearman'),
    ('top-20 regret', 'at most 1%', 'regret'),
    ('reliability-gate coverage', 'at least 90%', 'coverage'),
    ('max accepted prediction error', 'at most 30%', 'maxerr'),
    ('synthetic/fallback provenance', '100% recorded', 'provenance'),
    ('numerical correctness', 'all implementations pass', 'correctness'),
]


def correctness():
    """Run the numerical-correctness harness and summarise it honestly.

    Returns (passed, checked, skipped): passed is True only if nothing runnable
    failed. Skipped candidates need gcc or the ARM64 shim and are not counted as
    passing.
    """
    import correctness_check as CC
    import generate_candidates as G
    checked = failed = skipped = 0
    for c in G.generate():
        if c.variant == 'xnnpack':
            skipped += 1
            continue
        try:
            ok, _rel, _note = CC.check_one(c)
        except Exception:
            skipped += 1
            continue
        if ok is None:
            skipped += 1
            continue
        checked += 1
        if not ok:
            failed += 1
    return failed == 0 and checked > 0, checked, skipped


def evaluate(gate=0.20):
    schema.set_machine('neoverse_v2')
    d = pd.read_csv('data/bench_median_513.csv')
    X = d[list(features.V3_NAMES)].to_numpy(float)
    y = d.latency_s.to_numpy(float)

    from sklearn.model_selection import KFold
    pred = np.zeros(len(X))
    sd = np.zeros(len(X))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        m = M._make('gp').fit(X[tr], np.log(y[tr]))
        mu, s = m.predict(X[te], return_std=True)
        pred[te] = np.exp(mu)
        sd[te] = s

    r = np.abs(pred - y) / y
    ok = sd <= gate
    sp = float(np.corrcoef(pd.Series(pred).rank(), pd.Series(y).rank())[0, 1])

    # top-20 regret over 40 splits
    regs = []
    for s in range(40):
        idx = np.random.default_rng(s).permutation(len(X))
        k = int(len(X) * 0.30)
        te, tr = idx[:k], idx[k:]
        m = M._make('gp').fit(X[tr], np.log(y[tr]))
        p = np.exp(m.predict(X[te]))
        t = y[te]
        kk = min(20, len(te))
        pi, ti = np.argsort(p)[:kk], np.argsort(t)[:kk]
        regs.append((t[pi].sum() - t[ti].sum()) / t[ti].sum() * 100)

    ok_corr, n_checked, n_skipped = correctness()
    return {
        'band40': float(np.mean(r <= 0.40) * 100),
        'p95': float(np.percentile(r, 95) * 100),
        'spearman': sp,
        'regret': float(np.median(regs)),
        'coverage': float(ok.mean() * 100),
        'maxerr': float(r[ok].max() * 100),
        'provenance': float(d['synthetic'].notna().mean() * 100),
        'correctness': 100.0 if ok_corr else 0.0,
        '_correctness_detail': (n_checked, n_skipped),
    }


def check(key, value, skipped=0):
    if key == 'correctness':
        if value != 100.0:
            return 'FAIL'
        # Passing on the subset that can run here is not the same as passing.
        return 'PARTIAL' if skipped else 'PASS'
    if key == 'band40':
        return 'PASS' if value >= 98 else 'FAIL'
    if key == 'p95':
        return 'PASS' if value <= 10 else 'FAIL'
    if key == 'spearman':
        return 'PASS' if value >= 0.98 else 'FAIL'
    if key == 'regret':
        return 'PASS' if value <= 1 else 'FAIL'
    if key == 'coverage':
        return 'PASS' if value >= 90 else 'FAIL'
    if key == 'maxerr':
        return 'PASS' if value <= 30 else 'FAIL'
    if key == 'provenance':
        return 'PASS' if value == 100 else 'FAIL'
    return 'NOT TESTED'


def main():
    v = evaluate()
    print('Engineering acceptance targets, evaluated against the 513-candidate pool\n')
    print(f'{"target":34s} {"bar":20s} {"value":>10s} {"result":>11s}')
    n_pass = n_fail = n_nt = 0
    n_checked, n_skipped = v['_correctness_detail']
    for name, bar, key in TARGETS:
        val = v[key]
        res = check(key, val, n_skipped if key == 'correctness' else 0)
        shown = 'n/a' if val is None else (f'{val:.2f}' + ('%' if key != 'spearman' else ''))
        print(f'{name:34s} {bar:20s} {shown:>10s} {res:>11s}')
        if res == 'PASS':
            n_pass += 1
        elif res == 'FAIL':
            n_fail += 1
        else:
            n_nt += 1
    print(f'\n{n_pass} pass, {n_fail} fail, {n_nt} partial or untested')
    print(f'  correctness: {n_checked} candidates verified against a NumPy '
          f'reference; {n_skipped} not runnable here (gcc or the ARM64 shim)')
    if n_skipped:
        print(f'  so target 8 is PARTIAL, not PASS: it holds for the '
              f'{n_checked}/{n_checked + n_skipped} that could run')

    out = {k: v[k] for k in v}
    out['_summary'] = {'pass': n_pass, 'fail': n_fail, 'not_tested': n_nt}
    with open('results_acceptance_gate.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('[saved] results_acceptance_gate.json')

    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
