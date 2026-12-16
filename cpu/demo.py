import _env  # noqa: F401  pins BLAS threads before numpy
import random
from generate_candidates import generate
from benchmark import run as bench
from features import extract
from model import Ranker, evaluate

pool = generate()
random.Random(0).shuffle(pool)
train_set = pool[:150]
test_set = pool[150:250]

print(f'total candidates: {len(pool)}')

cands, lats = [], []
for c in train_set:
    t, _ = bench(c)
    cands.append(c); lats.append(t)
print(f'benchmarked {len(cands)} for training')

ranker = Ranker().fit(cands, lats)

test_lat = [bench(c)[0] for c in test_set]
m = evaluate(ranker, test_set, test_lat, k=10)
print(f'held-out spearman={m["spearman"]:+.3f}  top-{m["k"]} hit={m["top_k_hit"]:.2f}  '
      f'regret={m["regret_s"]*1e3:+.3f} ms ({m["regret_frac"]*100:.1f}%)')

print('\nTop-10 predicted-fastest (from full pool):')
pred = ranker.predict(pool)
order = sorted(range(len(pool)),
               key=lambda i: (pred[i], extract(pool[i])['bytes_rw_log']))[:10]
for i in order:
    c = pool[i]
    print(f'  pred={pred[i]*1e3:8.4f} ms  {c.op:6s} d={c.dims} '
          f'{c.variant:8s} {c.in_shape}')
