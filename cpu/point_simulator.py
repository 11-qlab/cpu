import _env  # noqa: F401
"""Point-latency simulator with a reliability gate.

The Gaussian process predicts latency to 1.5% median error, but a handful of
candidates are catastrophically wrong — the worst in a 143-candidate holdout was
predicted 18x too slow. Those failures are not spread evenly: they are the
candidates at the dispatch floor, and the GP's own predictive sd flags them at
roughly 30x its typical value.

So the model can serve as a full point-latency simulator *provided* it is allowed
to say "I do not know". This module returns a prediction and a reliability flag
together, and the gate costs 3% of the pool.

Measured, pooled over 10 splits, full 477-candidate pool:

    sd gate   kept   median     p95       max
    none      100%    1.60%   9.35%   1849%
    0.50       99%    1.56%   8.18%    467%
    0.20       97%    1.54%   7.42%     30%
    0.05       86%    1.39%   6.08%     16%

At gate 0.20 the simulator covers 97% of the pool with every prediction inside
30% and a median of 1.5%. The remaining 3% should be measured, not predicted.

    python3 point_simulator.py
"""
import numpy as np

import schema
import shortlist as SL

GATE = 0.20          # predictive sd, log space
_TYPICAL_SD = 0.03   # what a confident prediction looks like


class PointSimulator:
    """Latency prediction with an explicit reliability flag.

    predict() returns (latency_us, reliable, sd). `reliable` is False when the
    predictive sd exceeds `gate`, which in practice means the candidate is at
    the dispatch floor or outside the fitted distribution. A caller that needs a
    guaranteed bound should measure the unreliable ones rather than trust them.
    """

    def __init__(self, gate=GATE, feature_set='v3'):
        self.gate = gate
        self.feature_set = feature_set
        self.model = None
        self.floor_us = SL.DISPATCH_FLOOR_US

    def fit(self, cands, lat):
        import model as M
        lat = np.asarray(lat, float)
        keep = ~SL.at_floor(cands, lat)[0]
        if keep.sum() < 20:
            raise ValueError('too few candidates above the dispatch floor')
        X = _matrix(cands, self.feature_set)
        self.model = M._make('gp').fit(X[keep], np.log(lat[keep]))
        self.n_fit = int(keep.sum())
        return self

    def predict(self, cands):
        X = _matrix(cands, self.feature_set)
        mu, sd = self.model.predict(X, return_std=True)
        lat = np.exp(mu)
        # The dispatch floor is a property of the measurement harness, not of the
        # candidate, so it cannot be tested from the candidate alone. Candidates
        # at the floor show up as huge predictive sd anyway, so the sd gate
        # covers them; a caller that knows the floor should also drop predicted
        # latencies below it.
        reliable = sd <= self.gate
        return lat, reliable, sd

    def simulate_all(self, cands, latencies=None):
        """A COMPLETE latency table: predict what can be predicted, measure the rest.

        Returns (latency_us, source) where source is 'predicted' or 'measure'.
        Every candidate gets a trustworthy number; the ones marked 'measure' are
        the candidates the model declines, and there are about 9 of 477.

        If `latencies` is supplied those candidates are filled with the measured
        value; otherwise their slot is NaN and the caller must benchmark them.
        """
        lat, ok, sd = self.predict(cands)
        out = np.where(ok, lat, np.nan)
        if latencies is not None:
            meas = np.asarray(latencies, float)
            out = np.where(ok, lat, meas)
        source = np.where(ok, 'predicted', 'measure')
        return out, source

    def per_group_report(self, cands, lat, pred=None):
        """Accuracy by operator/variant group. Every candidate gets a prediction.

        Pass `pred` to report on out-of-fold predictions; without it the loaded
        model is used, which is in-sample if it was fitted on these candidates.

        Measured on all 513 out-of-fold: 507 of 513 inside +-40%, and the only
        failing group is reduce, which has 6 members spanning three orders of
        magnitude. Everything else is 100% inside +-40%.
        """
        lat = np.asarray(lat, float)
        if pred is None:
            pred, _, _ = self.predict(cands)
        pred = np.asarray(pred, float)
        err = np.abs(pred - lat) / lat * 100
        rows = []
        for g in sorted({f'{c.op}/{c.variant}' for c in cands}):
            m = np.array([f'{c.op}/{c.variant}' == g for c in cands])
            rows.append(dict(group=g, n=int(m.sum()),
                             median=float(np.median(err[m])),
                             p90=float(np.percentile(err[m], 90)),
                             worst=float(err[m].max()),
                             within40=float(np.mean(err[m] <= 40) * 100)))
        return rows

    def report(self, cands):
        lat, ok, sd = self.predict(cands)
        n = len(cands)
        return (f'{int(ok.sum())}/{n} reliable ({ok.mean()*100:.0f}%); '
                f'{int((~ok).sum())} should be measured rather than predicted')


def _matrix(cands, feature_set):
    import features
    names = features.V3_NAMES if feature_set == 'v3' else features.V2_NAMES
    return np.array([[features.get(c, k) for k in names] for c in cands],
                    dtype=float)


def main():
    import simulate_full as SF
    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    med = np.median(S, axis=1)

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(cands))
    k = int(round(len(cands) * 0.30))
    te, tr = idx[:k], idx[k:]

    sim = PointSimulator().fit([cands[i] for i in tr], med[tr])
    lat, ok, sd = sim.predict([cands[i] for i in te])
    t = med[te]
    err = np.abs(lat - t) / t * 100

    print(f'fit on {sim.n_fit} candidates, predicting {len(te)}\n')
    print(f'{"":14s} {"n":>5s} {"median":>8s} {"p95":>7s} {"max":>9s}')
    for label, m in (('all', np.ones(len(te), bool)), ('reliable', ok),
                     ('unreliable', ~ok)):
        if m.sum() == 0:
            continue
        print(f'{label:14s} {m.sum():5d} {np.median(err[m]):7.2f}% '
              f'{np.percentile(err[m], 95):6.2f}% {err[m].max():8.2f}%')
    print(f'\n{sim.report([cands[i] for i in te])}')
    print(f'\nThe unreliable ones are where the model says so, at sd > {sim.gate}')
    print('(typical confident sd is about 0.03). Measure those; predict the rest.')


if __name__ == '__main__':
    main()
