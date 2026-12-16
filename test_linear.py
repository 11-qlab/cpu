import _env  # noqa: F401
import pickle, random
import numpy as np
from sklearn.linear_model import Ridge, HuberRegressor
from scipy.stats import spearmanr

from generate_candidates import generate
from benchmark import run as bench
from features import FEATURE_NAMES, extract


def featurize(cands):
    return np.array([[extract(c)[k] for k in FEATURE_NAMES] for c in cands], dtype=np.float64)


def main():
    pool = generate()
    random.Random(0).shuffle(pool)

    # Reproduce the same split as stratified_train: shuffle → last 113 held out
    n_total = 400
    train = pool[:n_total]
    hold = pool[n_total:]

    print(f'bench {len(train)} train, {len(hold)} hold...')
    train_lats = np.array([bench(c)[0] for c in train], dtype=float)
    hold_lats = np.array([bench(c)[0] for c in hold], dtype=float)

    X_train = featurize(train)
    X_hold = featurize(hold)
    X_all = featurize(pool)
    y_train_log = np.log(np.maximum(train_lats, 1e-12))

    models = {
        'Ridge(1.0)':     Ridge(alpha=1.0),
        'Ridge(10.0)':    Ridge(alpha=10.0),
        'Ridge(100.0)':   Ridge(alpha=100.0),
        'Huber':          HuberRegressor(max_iter=500),
    }

    for name, m in models.items():
        m.fit(X_train, y_train_log)
        pred_hold = np.exp(m.predict(X_hold))
        pred_all = np.exp(m.predict(X_all))

        rel_err = np.abs(pred_all - np.array([bench(c)[0] for c in pool])) / np.array([bench(c)[0] for c in pool])
        slow_mask = np.array([bench(c)[0] for c in pool]) > 20e-6

        rho, _ = spearmanr(m.predict(X_hold), hold_lats)
        print(f'{name:15s}  spearman={rho:+.3f}  '
              f'MRE_slow={rel_err[slow_mask].max()*100:6.1f}%  '
              f'p95_slow={np.percentile(rel_err[slow_mask], 95)*100:5.1f}%  '
              f'MAPE={rel_err.mean()*100:5.1f}%')


if __name__ == '__main__':
    main()
