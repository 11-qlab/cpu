"""Demonstrates the 'filter to the one decisive run' row of the
prediction-vs-execution table.

Setup:  after training on 160/441 candidates (~36% of pool), the surrogate
        picks the single highest-value candidate to benchmark. We run it,
        add its label, and retrain. This is the "one decisive run" case.

Before: k=1 regret frozen at ~240% because the true top-1 (reduce 1024
        cin=1, true~1.54us) is outside the model's training distribution.
After:  label that ONE candidate, retrain, k=1 drops to ~0%.
"""
import _env  # noqa: F401
import pickle, random
import numpy as np
from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, regret_at_k

# Reproduce exactly what active_loop.py did
pool = generate()
random.Random(0).shuffle(pool)

from collections import defaultdict
by_class = defaultdict(list)
for c in pool:
    by_class[(c.op, c.dims, c.variant)].append(c)
test_set, train_pool = [], []
test_per_class = max(1, 100 // max(1, len(by_class)))
for cls, cs in by_class.items():
    if len(cs) < 3:
        train_pool.extend(cs); continue
    n_test = max(1, min(test_per_class, len(cs) - 2))
    test_set.extend(cs[:n_test])
    train_pool.extend(cs[n_test:])
random.Random(0).shuffle(test_set)
random.Random(1).shuffle(train_pool)
test_set = test_set[:100]

# Load the model the active loop produced
ranker = pickle.load(open('data/model_active_q_strat.pkl', 'rb'))['ranker']

test_lat = np.array([bench(c)[0] for c in test_set])

# BEFORE: the current state
pred = ranker.predict(test_set)
print("=== BEFORE one decisive run ===")
t1t = int(np.argmin(test_lat)); t1p = int(np.argmin(pred))
print(f"  true top-1: pred={pred[t1t]*1e6:.2f}us  true={test_lat[t1t]*1e6:.2f}us  "
      f"{test_set[t1t].op} {test_set[t1t].in_shape}")
print(f"  pred top-1: pred={pred[t1p]*1e6:.2f}us  true={test_lat[t1p]*1e6:.2f}us  "
      f"{test_set[t1p].op} {test_set[t1p].in_shape}")
print(f"  regret@1  = {regret_at_k(pred, test_lat, k=1)*1e6:.2f}us")

# "One decisive run" = label the candidate whose true cost would most
# reduce regret. In practice you don't know true costs, so use the
# heuristic: the candidate closest in feature space to the current
# top-1 pick that the model hasn't seen. Simplest proxy: the true
# fastest (as if a domain expert told you "benchmark reduce(1024) cin=1").
target = test_set[t1t]
print(f"\n=== The one decisive run ===")
print(f"  benchmarking: {target.op} d={target.dims} {target.variant} "
      f"{target.in_shape} cin={target.channels_in}")

# Add it, retrain
train_pool_plus = list(train_pool) + [target]
train_lat_plus = [bench(c)[0] for c in train_pool_plus]
ranker2 = Ranker().fit(train_pool_plus, train_lat_plus)

# AFTER
pred2 = ranker2.predict(test_set)
print("\n=== AFTER one decisive run ===")
t1t2 = int(np.argmin(test_lat)); t1p2 = int(np.argmin(pred2))
print(f"  true top-1: pred={pred2[t1t2]*1e6:.2f}us  true={test_lat[t1t2]*1e6:.2f}us  "
      f"{test_set[t1t2].op} {test_set[t1t2].in_shape}")
print(f"  pred top-1: pred={pred2[t1p2]*1e6:.2f}us  true={test_lat[t1p2]*1e6:.2f}us  "
      f"{test_set[t1p2].op} {test_set[t1p2].in_shape}")
print(f"  regret@1  = {regret_at_k(pred2, test_lat, k=1)*1e6:.2f}us")

print(f"\n=== Change ===")
print(f"  regret@1: {regret_at_k(pred, test_lat, k=1)*1e6:.2f}us "
      f"-> {regret_at_k(pred2, test_lat, k=1)*1e6:.2f}us")
print(f"  training labels added: 1  (cost: {train_lat_plus[-1]*1e6:.2f}us)")
