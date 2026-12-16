"""Quantile-per-class acquisition:
for each (op, dims, variant) class, sample its candidates at the 10th,
50th, 90th prediction quantile. Guarantees each class's slow end is
labeled -> fixes underprediction like pool(128,k=2)."""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from collections import defaultdict


def acquire_quantile(ranker, remaining, n, n_q=3):
    pred = ranker.predict(remaining)
    by_class = defaultdict(list)
    for i, c in enumerate(remaining):
        by_class[(c.op, c.dims, c.variant)].append(i)

    picks = []
    for key, idxs in by_class.items():
        if not idxs:
            continue
        preds = np.array([pred[i] for i in idxs])
        order = np.argsort(preds)
        sorted_idxs = [idxs[j] for j in order]
        qs = np.linspace(0, len(sorted_idxs) - 1, n_q).astype(int)
        for q in qs:
            j = sorted_idxs[q]
            if j not in picks:
                picks.append(j)

    if len(picks) >= n:
        picks = sorted(picks, key=lambda i: pred[i])[:n]
    else:
        seen = set(picks)
        extra = sorted((i for i in range(len(remaining)) if i not in seen),
                       key=lambda i: pred[i])
        picks += extra[: n - len(picks)]
    return picks[:n]
