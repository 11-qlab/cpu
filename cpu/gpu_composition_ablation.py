import _env  # noqa: F401
"""A/B/C/D ablation: does composition information improve prediction?

The extractor separates 13 of 13 shape-collision groups (§13.85). That is a
representation result. This asks the next question, with everything else held fixed:

    A  existing shape + hardware features            (the 9.8% baseline)
    B  A + operation sequence
    C  B + operation attributes
    D  C + graph structure and semantic work

Identical splits, seeds and model configuration across all four. The per-operator
selection rule is unchanged, so any difference is attributable to the features.

    python3 gpu_composition_ablation.py
    python3 gpu_composition_ablation.py --unseen-composition
    python3 gpu_composition_ablation.py --json

Two evaluation populations are reported separately, because an overall median can hide
whether the extractor solved the problem it was built for:

    collision population     the 13 groups shapes could not separate
    other workloads          everything else

Two protocols, because they answer different questions and must not be combined into
one headline:

    default               known composition, unseen problems (interpolation)
    --unseen-composition  entire composition signatures held out (generalisation)
"""
import argparse
import json

import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd


import model as M


def load():
    import gpu_hierarchical as GH
    import gpu_operation_composition as GC
    df = GH.load('shaped').reset_index(drop=True)
    X = GH.workload_features(df)
    comps = GC.all_compositions()

    def comp(p):
        return comps.get(p + '.py', {})

    # two signatures: sequence only, and sequence with attributes
    def seq_sig(ops):
        import hashlib
        names = [o.split('[')[0] for o in ops]
        return hashlib.sha256('|'.join(names).encode()).hexdigest()[:12]

    df['sig_seq'] = [seq_sig(comp(p)['ops']) if comp(p).get('ops') else 'none'
                     for p in df.pname]
    df['sig_full'] = [comp(p).get('signature') or 'none' for p in df.pname]
    df['n_ops'] = [comp(p).get('n_ops', 0) for p in df.pname]
    st = structural(df, comps)
    return df, X, comps, st


def onehot(values):
    cats = sorted(set(values))
    idx = {c: i for i, c in enumerate(cats)}
    out = np.zeros((len(values), len(cats)))
    for i, v in enumerate(values):
        out[i, idx[v]] = 1.0
    return out, cats


CATEGORIES = {
    'matmul': {'matmul', 'bmm', 'mm', 'einsum', '?Linear'},
    'conv': {'conv2d', 'conv1d', 'conv3d', '?Conv2d', '?Conv1d', '?Conv3d'},
    'norm': {'layer_norm', 'group_norm', 'batch_norm', 'instance_norm', 'rms_norm',
             '?LayerNorm', '?GroupNorm', '?BatchNorm2d', '?InstanceNorm2d',
             '?RMSNorm'},
    'act': {'relu', 'gelu', 'silu', 'sigmoid', 'tanh', '?ReLU', '?GELU', '?SiLU',
            '?Tanh'},
    'red': {'sum', 'mean', 'max', 'min', 'argmax', 'cumsum', 'prod'},
    'elem': {'add', 'sub', 'mul', 'div', 'pow', 'sqrt', 'exp', 'log', 'abs', 'neg'},
}


def structural(df, comps):
    """Operation counts by category, plus depth.

    A one-hot cannot represent a composition that never appears in training, which is
    31 of 32 cases here. Structural features do not have that problem: every category
    occurs across many problems, so the model can learn from them even when the exact
    composition is unseen. This is the representation the ablation should test.
    """
    rows = []
    for p in df.pname:
        c = comps.get(p + '.py', {})
        ops = [o.split('[')[0] for o in c.get('ops', [])]
        counts = [float(sum(1 for o in ops if o in s))
                  for s in CATEGORIES.values()]
        rows.append(counts + [float(len(ops)), np.log1p(len(ops))])
    return np.array(rows, float)


def features(df, X, level, struct):
    """Feature matrix at a given ablation level."""
    if level == 'A':
        return X
    if level == 'B':
        return np.hstack([X, struct])
    if level == 'C':
        oh, _ = onehot(df.sig_seq.tolist())
        return np.hstack([X, struct, oh])
    if level == 'D':
        oh, _ = onehot(df.sig_full.tolist())
        return np.hstack([X, struct, oh])
    raise ValueError(level)


def collision_flags(df):
    """Which cells belong to a shape-collision group."""

    import gpu_hierarchical as GH
    base = GH.workload_features(df)
    sig = {}
    for i, x in enumerate(base):
        sig.setdefault(tuple(np.round(x, 6)), []).append(i)
    flag = np.zeros(len(df), bool)
    for v in sig.values():
        if len(v) > 1:
            flag[v] = True
    return flag


def run(df, X, struct, level, collision, unseen_comp=False, min_train=40,
        holdout='problem'):
    """Leave-one-problem-out at one feature level."""
    Xl = features(df, X, level, struct)
    errs, is_coll = [], []
    collapsed = []
    # holdout='problem'   -- leave one problem out (its shapes may still appear
    #                        elsewhere, which leaks: 52% of held-out cells had
    #                        their shape in training)
    # holdout='shape'     -- leave one shape signature out, so no test cell has a
    #                        twin in training
    if holdout == 'shape':
        keys = np.array([str(tuple(np.round(x, 6))) for x in X])
    elif unseen_comp:
        keys = df.sig_full.to_numpy()
    else:
        keys = df.pname.to_numpy()
    groups = pd.unique(keys)
    for g in groups:
        te_mask = (keys == g)
        if unseen_comp and holdout == 'problem':
            te_mask = (df.sig_full == g).to_numpy()
        tr_mask = ~te_mask
        if tr_mask.sum() < min_train or te_mask.sum() < 1:
            continue
        import gpu_hierarchical as GH
        tr, te = df[tr_mask], df[te_mask]
        btr = GH.level_predict(2, tr, tr)
        bte = GH.level_predict(2, te, te)
        resid = (np.log(tr.ref_ms.to_numpy(float) / tr.best_ms.to_numpy(float))
                 - np.log(btr))
        mu, sd = Xl[tr_mask].mean(0), Xl[tr_mask].std(0)
        sd[sd == 0] = 1
        m = M._make('gp').fit((Xl[tr_mask] - mu) / sd, resid)
        Zte = (Xl[te_mask] - mu) / sd
        # Did this fold fit anything? A model that returns a constant reports the
        # baseline's accuracy as its own (report 13.88). Counting these is the
        # difference between "the features do not help" and "there is no model".
        fit = M.check_fitted(m, Zte)
        collapsed.append(fit['constant'])
        p = m.predict(Zte)
        if isinstance(p, tuple):
            p = p[0]
        pred = te.ref_ms.to_numpy(float) / np.exp(np.log(bte) + p)
        true = te.best_ms.to_numpy(float)
        errs.extend(np.abs(pred - true) / true * 100)
        is_coll.extend(collision[te_mask])
    return np.array(errs), np.array(is_coll), collapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unseen-composition', action='store_true')
    ap.add_argument('--holdout-shape', action='store_true',
                    help='hold out shape signatures rather than problems. '
                         'Leave-one-problem-out leaks: 52%% of held-out cells have '
                         'their shape present in training.')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df, X, comps, struct = load()
    collision = collision_flags(df)
    proto = ('unseen composition' if args.unseen_composition
             else 'known composition, unseen problem')
    print(f'population: {len(df)} cells, {df.pname.nunique()} problems, '
          f'{df.sig_full.nunique()} distinct compositions')
    print(f'protocol: {proto}')
    print(f'collision cells: {collision.sum()} of {len(df)}\n')

    # Can this dataset answer the question at all? A one-hot feature can only help
    # at test time if the category appears in training. Holding out a problem also
    # holds out its composition whenever that composition is unique to it.
    shared = df.groupby('sig_full').pname.nunique()
    n_shared = int((shared > 1).sum())
    n_single = int((shared == 1).sum())
    print(f'compositions shared by >1 problem: {n_shared} of {len(shared)}')
    if n_single > 0.8 * len(shared):
        print(f'  {n_single} compositions are unique to one problem, so leave-one-')
        print('  problem-out always holds the composition out too. The one-hot is')
        print('  all-zero at test time and cannot carry information.')
        print('  THIS ABLATION CANNOT ANSWER ITS QUESTION ON THIS DATASET.')
        print('  It needs multiple problems per composition -- different shapes,')
        print('  same operation chain -- which is a data-collection requirement,')
        print('  not a modelling one.\n')

    rows = []
    print(f'{"level":6s} {"features":28s} {"n":>4s} {"overall":>9s} '
          f'{"collision":>10s} {"other":>8s} {"within2x":>9s}   fits')
    for level, desc in (('A', 'shape + hardware'),
                        ('B', '+ op counts by category'),
                        ('C', '+ composition one-hot'),
                        ('D', '+ one-hot with attributes')):
        err, is_c, _col = run(df, X, struct, level, collision,
                              unseen_comp=args.unseen_composition,
                              holdout='shape' if args.holdout_shape else 'problem')
        if len(err) == 0:
            print(f'{level:6s} {desc:28s} no feasible folds')
            continue
        med = float(np.median(err))
        col = float(np.median(err[is_c])) if is_c.any() else float('nan')
        oth = float(np.median(err[~is_c])) if (~is_c).any() else float('nan')
        w2 = float(np.mean(err <= 100) * 100)
        n_col = sum(_col)
        print(f'{level:6s} {desc:28s} {len(err):4d} {med:8.1f}% '
              f'{col:9.1f}% {oth:7.1f}% {w2:8.0f}%   '
              f'{n_col}/{len(_col)} folds not fitted')
        rows.append(dict(level=level, overall=med, collision=col, other=oth,
                         within2x=w2, n=int(len(err)),
                         folds_not_fitted=int(n_col), folds=int(len(_col))))

    if len(rows) >= 2:
        a = rows[0]
        print('\ninterpretation (against level A):')
        for r in rows[1:]:
            d_all = r['overall'] - a['overall']
            d_col = r['collision'] - a['collision']
            d_oth = r['other'] - a['other']
            print(f'  {r["level"]}: overall {d_all:+.1f} pp, '
                  f'collision {d_col:+.1f} pp, other {d_oth:+.1f} pp')
        print()
        # If almost no fold produced a fitted model, the differences between
        # levels are the baseline's, not the features'. Say so before interpreting.
        unfitted = [r['folds_not_fitted'] / max(r['folds'], 1) for r in rows]
        if min(unfitted) > 0.8:
            print(f'  In {min(unfitted) * 100:.0f}-{max(unfitted) * 100:.0f}% of folds '
                  f'no model was fitted at all.')
            print('  The differences above are the baseline plus a constant, not a')
            print('  feature effect. Treat them as noise until more folds fit.')
            if args.json:
                print(json.dumps(rows, indent=2))
            return 0
        best = min(rows, key=lambda r: r['overall'])
        if best['level'] == 'A':
            print('  Composition features did not improve prediction.')
            print('  The information is now represented correctly; the model needs a')
            print('  different way to use it, or more data to use it with.')
        elif best['collision'] < a['collision'] and best['other'] <= a['other'] + 1:
            print(f'  {best["level"]} improves the collision population without')
            print('  degrading the rest: composition features solve a specific')
            print('  population problem.')
        else:
            print(f'  {best["level"]} improves overall but the collision population')
            print('  is not specifically helped -- check whether it is memorising')
            print('  composition identities rather than using them.')

    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
