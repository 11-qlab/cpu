"""Layer 6: parallel benchmark orchestration with timeout + cache."""
import _env  # noqa: F401
import hashlib
import json
import pickle
import signal
import os
from pathlib import Path
from multiprocessing import get_context

from schema import Candidate
from prod_runner import Runner


class Cache:
    def __init__(self, path='data/label_cache.pkl'):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            try:
                self.data = pickle.loads(self.path.read_bytes())
            except Exception:
                self.data = {}

    def key(self, c: Candidate, axes=None) -> str:
        s = json.dumps([c.__dict__, None if axes is None else axes.__dict__],
                       sort_keys=True, default=list)
        return hashlib.sha1(s.encode()).hexdigest()[:16]

    def get(self, c, axes=None):
        return self.data.get(self.key(c, axes))

    def put(self, c, result, axes=None):
        self.data[self.key(c, axes)] = result

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.data))


def _safe_worker(c: Candidate, axes, timeout_s: int, pin_cpu: int) -> dict:
    def handler(signum, frame):
        raise TimeoutError(f'>{timeout_s}s')
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout_s)
    try:
        r = Runner(pin_cpu=pin_cpu)
        return r.measure(c, axes).to_dict()
    except Exception as e:
        return {'error': str(e), 'latency_ns': 0, 'accepted': False}
    finally:
        signal.alarm(0)


class Orchestrator:
    def __init__(self, workers=4, cache_path='data/label_cache.pkl',
                 timeout_s=30):
        self.workers = max(1, workers)
        self.ctx = get_context('fork') if os.name == 'posix' else get_context()
        self.pool = self.ctx.Pool(self.workers)
        self.cache = Cache(cache_path)
        self.timeout_s = timeout_s
        self._hits = 0
        self._misses = 0

    def label(self, items):
        """items = [(candidate, axes_or_none), ...]. Returns list of result dicts."""
        results = [None] * len(items)
        pending = []

        for i, (c, axes) in enumerate(items):
            cached = self.cache.get(c, axes)
            if cached is not None:
                results[i] = cached
                self._hits += 1
                continue
            cpu = i % (os.cpu_count() or 1)
            fut = self.pool.apply_async(_safe_worker, (c, axes, self.timeout_s, cpu))
            pending.append((i, fut))

        for i, fut in pending:
            try:
                r = fut.get(timeout=self.timeout_s * 2)
            except Exception as e:
                r = {'error': str(e), 'latency_ns': 0, 'accepted': False}
            results[i] = r
            self.cache.put(items[i][0], r, items[i][1])
            self._misses += 1

        self.cache.save()
        return results

    def stats(self):
        return {'hits': self._hits, 'misses': self._misses,
                'workers': self.workers}

    def close(self):
        self.pool.close()
        self.pool.join()
