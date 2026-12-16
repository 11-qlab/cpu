"""Workload-balanced EI: pick top-1 from each workload in round-robin,
then fill remaining budget from global EI. Prevents one workload from
dominating the training set."""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from collections import defaultdict
from prod_acquire import expected_improvement, thompson_sampling


def balanced_ei(ranker, X_pool, wl_ids, n, best_per_wl, method='ei'):
    """Round-robin across workloads. Each workload gets at most ceil(n/n_wl)
    picks. Within a workload, use EI (or thompson) against that workload's best."""
    by_wl = defaultdict(list)
    for i, wl in enumerate(wl_ids):
        by_wl[wl].append(i)

    n_wl = len(by_wl)
    per_wl_cap = max(1, int(np.ceil(n / n_wl)) + 1)

    picks = []
    per_wl_count = defaultdict(int)

    # Round 1: 1 per workload via each workload's own EI
    for wl, idxs in by_wl.items():
        if len(picks) >= n:
            break
        best = best_per_wl.get(wl, float('inf'))
        if method == 'ei':
            order = expected_improvement(ranker, X_pool[idxs], n=len(idxs),
                                         best_so_far=best)
            pick_local = order[-1]  # expected_improvement returns descending EI
        else:
            order = thompson_sampling(ranker, X_pool[idxs], n=1)
            pick_local = order[0]
        picks.append(idxs[pick_local])
        per_wl_count[wl] += 1

    # Round 2+: round-robin again, respecting per-workload cap
    round_num = 1
    while len(picks) < n:
        progressed = False
        for wl, idxs in by_wl.items():
            if len(picks) >= n:
                break
            if per_wl_count[wl] >= per_wl_cap:
                continue
            unl_local = [j for j, g in enumerate(idxs) if g not in set(picks)]
            if not unl_local:
                continue
            unl_global = [idxs[j] for j in unl_local]
            best = best_per_wl.get(wl, float('inf'))
            if method == 'ei':
                order = expected_improvement(ranker, X_pool[unl_global],
                                             n=len(unl_global), best_so_far=best)
                pick_global = unl_global[order[-1]]
            else:
                order = thompson_sampling(ranker, X_pool[unl_global], n=1)
                pick_global = unl_global[order[0]]
            picks.append(pick_global)
            per_wl_count[wl] += 1
            progressed = True
        round_num += 1
        if not progressed:
            break

    return picks[:n]
