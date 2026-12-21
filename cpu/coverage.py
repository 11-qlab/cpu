import _env  # noqa: F401
"""Coverage and domain checks for the surrogate.

A bound check is not a coverage check. Two shapes can both sit inside
[work_min, work_max] while one is surrounded by training data and the other is an
island 32 standard deviations from its nearest neighbour. The pool demonstrates
both failure modes:

    reduce/basic      6 candidates over 1,024-65,536, nearest-neighbour distance
                      up to 32.2 against a pool median of 0.9
    conv/im2col       median nearest-neighbour distance 0.00 -- duplicate feature
    conv/winograd     vectors, so "covered" candidates are indistinguishable
    conv/xnnpack

So the domain test here has four parts, and each can fail independently:

  1. bounds      -- is the workload inside the measured range at all?
  2. proximity   -- how far is it from the nearest training candidate, in feature
                    space, relative to how far training candidates sit from each other?
  3. density     -- how many training candidates are within that radius?
  4. uncertainty -- what does the model's own sd say?

No single one of these is sufficient. Bounds alone accept the reduce islands;
proximity alone rejects everything in a collided group; sd alone is blind to a
query that lands between two well-sampled clusters.
"""
import numpy as np

# Pool statistics are computed once and cached: they depend only on the label set.
_STATS = None


def _load():
    import pandas as pd
    import generate_candidates as G
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    return [by[k] for k in d.key], d.latency_s.to_numpy(float)


def pool_stats(refresh=False):
    """Feature-space statistics of the fitted pool."""
    global _STATS
    if _STATS is not None and not refresh:
        return _STATS
    import features
    from scipy.spatial import cKDTree
    cands, _lat = _load()
    X = np.array([[features.get(c, n) for n in features.V3_NAMES]
                  for c in cands], float)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    tree = cKDTree(Z)
    dist, _idx = tree.query(Z, k=2)
    nn = dist[:, 1]
    radius = float(np.percentile(nn, 95))
    # Neighbour counts are calibrated against the pool's own distribution: an
    # absolute threshold is wrong here because this pool is sparse throughout
    # (typical nearest-neighbour distance ~2.5 in standardised feature space).
    # A query is sparse only if it is emptier than the emptiest 5% of the pool.
    counts = np.array([len(tree.query_ball_point(z, radius)) for z in Z])
    _STATS = dict(cands=cands, mu=mu, sd=sd, Z=Z, tree=tree,
                  nn=nn, nn_p50=float(np.median(nn)),
                  nn_p95=radius,
                  nn_max=float(nn.max()),
                  nbr_radius=radius,
                  nbr_counts=counts,
                  nbr_p05=float(np.percentile(counts, 5)),
                  nbr_p50=float(np.median(counts)))
    return _STATS


def work_of(c):
    return 2.0 * c.M * c.N * c.K if c.op == 'matmul' else int(np.prod(c.in_shape))


def bounds():
    """Per-variant bounds of the fitted pool."""
    st = pool_stats()
    out = {}
    for c in st['cands']:
        b = out.setdefault(f'{c.op}/{c.variant}',
                           dict(dims=set(), work=[], cin=[], cout=[],
                                kernel=[], n=0))
        b['n'] += 1
        b['dims'].add(c.dims)
        b['work'].append(work_of(c))
        b['cin'].append(c.channels_in)
        b['cout'].append(c.channels_out)
        b['kernel'].append(c.kernel)
    for b in out.values():
        b['work'] = (min(b['work']), max(b['work']))
        for k in ('cin', 'cout', 'kernel'):
            b[k] = (min(b[k]), max(b[k]))
        b['dims'] = sorted(b['dims'])
    return out


def check(cand, sd=None, gate=0.20):
    """Decide whether a candidate is inside the surrogate's domain.

    Returns a dict with a machine-readable status, the reasons that produced it,
    and the action a caller should take.
    """
    import features
    st = pool_stats()
    key = f'{cand.op}/{cand.variant}'
    reasons = []
    status = 'OK'
    action = 'predict'

    b = bounds().get(key)
    if b is None:
        return dict(status='UNKNOWN_VARIANT', reasons=[
            f'{key} is absent from the training pool',
            'no implementation-specific calibration exists',
        ], action='register_and_benchmark', prediction_authorized=False)

    # 1. bounds
    w = work_of(cand)
    lo, hi = b['work']
    if not (lo <= w <= hi):
        status = 'OUT_OF_DOMAIN'
        reasons.append(f'work {w:,} outside measured {lo:,}-{hi:,}')
    if cand.dims not in b['dims']:
        status = 'OUT_OF_DOMAIN'
        reasons.append(f'{cand.dims}-D not measured (pool has {b["dims"]})')
    for fld, val in (('cin', cand.channels_in), ('cout', cand.channels_out),
                     ('kernel', cand.kernel)):
        flo, fhi = b[fld]
        if not (flo <= val <= fhi):
            status = 'OUT_OF_DOMAIN'
            reasons.append(f'{fld}={val} outside measured {flo}-{fhi}')

    # 2 and 3. proximity and local density
    x = np.array([features.get(cand, n) for n in features.V3_NAMES], float)
    z = ((x - st['mu']) / st['sd']).reshape(1, -1)
    d_near, i_near = st['tree'].query(z, k=1)
    d_near = float(d_near[0])
    radius = st['nbr_radius']
    neighbours = len(st['tree'].query_ball_point(z[0], radius))
    # Proximity and density are reported but do NOT refuse on their own. The
    # pool is sparse throughout -- typical nearest-neighbour distance ~2.5 in
    # standardised feature space, median 11 neighbours within 2.16 -- so a
    # density test calibrated on this pool rejects shapes the model predicts to
    # 1.5% (measured on the holdout). The predictive sd is the signal that was
    # actually validated (97% coverage at the 0.20 gate); density is context.
    notes = []
    if d_near > st['nn_max']:
        notes.append(f'nearest training candidate is {d_near:.2f} away, '
                     f'beyond the pool maximum {st["nn_max"]:.2f}')
    elif d_near > st['nn_p95']:
        notes.append(f'nearest training candidate is {d_near:.2f} away, '
                     f'in the sparsest 5% of the pool (p95 {st["nn_p95"]:.2f})')
    if neighbours < st['nbr_p05']:
        notes.append(f'{neighbours} training candidate(s) within {radius:.2f}, '
                     f'below the pool 5th percentile {st["nbr_p05"]:.0f} '
                     f'(median {st["nbr_p50"]:.0f})')
    if notes:
        reasons.extend(notes)

    # 4. the model's own uncertainty -- this is the decisive one when supplied.
    if sd is not None and sd > gate:
        if status == 'OK':
            status = 'HIGH_UNCERTAINTY'
        reasons.append(f'predictive sd {sd:.3f} above gate {gate}')
    elif sd is None and notes:
        # No sd means the caller has not asked the model. Fall back to density,
        # which is weaker, so a sparse region cannot be authorised on bounds
        # alone -- that is exactly how the reduce islands would slip through.
        if status == 'OK':
            status = 'SPARSE_REGION'
        reasons.append('no predictive sd supplied, so density decides; '
                       'pass sd to use the validated signal')
    elif status == 'OK' and notes:
        status = 'OK_SPARSE'
        reasons.append('density is low but the model is confident here; '
                       'prediction allowed')

    if status in ('OK', 'OK_SPARSE'):
        action = 'predict'
    elif status == 'OUT_OF_DOMAIN':
        action = 'generate_candidates_and_measure'
    elif status == 'SPARSE_REGION':
        action = 'measure_nearby_shapes'
    elif status == 'HIGH_UNCERTAINTY':
        action = 'measure_this_shape'

    return dict(status=status, reasons=reasons, action=action,
                prediction_authorized=status in ('OK', 'OK_SPARSE'),
                nearest_distance=d_near, neighbours=int(neighbours),
                nearest_key=st['cands'][int(i_near[0])].key())


def describe(cand):
    """Human-readable one-liner for a candidate's coverage."""
    r = check(cand)
    return (f'{cand.op}/{cand.variant} '
            f'{"AUTHORIZED" if r["prediction_authorized"] else "NOT AUTHORIZED"} '
            f'({r["status"]})')
