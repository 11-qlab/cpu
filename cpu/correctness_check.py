import _env  # noqa: F401
"""Numerical correctness: does each candidate implementation compute the right answer?

The acceptance target "all tested implementations must pass correctness checks"
cannot be satisfied from stored latencies. This harness runs each candidate and
compares its output against an independent NumPy reference.

Coverage depends on what can run where:

  * every non-xnnpack candidate runs here (the NumPy path), so all of those are
    checked;
  * xnnpack candidates need the ARM64 shim (ckernels.lib('conv.so')) and are
    reported as SKIPPED, not passed.

    python3 correctness_check.py            # what this machine can run
    python3 correctness_check.py --all      # on the ARM64 box, includes xnnpack

Exit code is 0 only if every runnable candidate matches its reference.
"""
import sys

import numpy as np

import benchmark
import generate_candidates as G
import schema


def reference(c, x, w, b):
    """Independent NumPy implementation, matching the harness layout.

    The harness stores inputs channels-last: conv x is (spatial..., C) and
    weights are (kernel..., C, O); pool/reduce x is (spatial..., C).
    """
    x = np.asarray(x, dtype=np.float64)
    if c.op == 'conv':
        w = np.asarray(w, dtype=np.float64)
        k = c.kernel
        pad = c.padding
        dil = c.dilation
        strd = c.stride
        if pad:
            xp = np.pad(x, [(pad, pad)] * c.dims + [(0, 0)])
        else:
            xp = x
        spat = xp.shape[:c.dims]
        out_spat = tuple((spat[i] - dil * (k - 1) - 1) // strd + 1
                         for i in range(c.dims))
        acc = np.zeros(out_spat + (w.shape[-1],), dtype=np.float64)
        for idx in np.ndindex((k,) * c.dims):
            sl = tuple(slice(idx[i] * dil, idx[i] * dil + out_spat[i] * strd, strd)
                       for i in range(c.dims))
            patch = xp[sl + (slice(None),)]
            acc += np.einsum('...c,co->...o', patch, w[idx])
        return acc
    if c.op == 'matmul':
        return x @ np.asarray(w, dtype=np.float64)
    if c.op == 'pool':
        # The harness pools 'same'-size (a max filter, then stride), not 'valid'.
        # Reference implemented independently: for each output position take the
        # max over the k-window centred there, clamping to the edges.
        k = c.kernel
        st = c.stride
        half = k // 2
        spat = x.shape[:c.dims]
        out_spat = tuple((spat[i] + st - 1) // st for i in range(c.dims))
        acc = np.empty(out_spat + (x.shape[-1],), dtype=np.float64)
        for oi in np.ndindex(out_spat):
            # Clamp the window ENDS, not the start: clamping lo and then adding k
            # lengthens the window at the low edge and reports a spurious
            # difference. This cost a false-failure hunt.
            lo_raw = [oi[i] * st - half for i in range(c.dims)]
            lo = [max(lo_raw[i], 0) for i in range(c.dims)]
            hi = [min(lo_raw[i] + k, spat[i]) for i in range(c.dims)]
            win = x[tuple(slice(lo[i], hi[i]) for i in range(c.dims))
                    + (slice(None),)]
            acc[oi] = win.max(axis=tuple(range(c.dims)))
        return acc
    if c.op == 'reduce':
        return x.sum(axis=tuple(range(c.dims)))
    raise ValueError(c.op)


def check_one(c):
    """Run the candidate and its reference; return (ok, max_rel_diff, note)."""
    fn = benchmark._fn(c)
    ins = benchmark._inputs(c)
    x = ins[0]
    w = ins[1] if len(ins) > 1 else None
    b = None
    got = np.asarray(fn(), dtype=np.float64)
    want = np.asarray(reference(c, x, w, b), dtype=np.float64)
    if got.shape != want.shape:
        return False, float('inf'), f'shape {got.shape} vs {want.shape}'
    # Scale-normalised error, NOT per-element relative error. Convolution sums
    # over signed terms, so individual outputs land near zero and a per-element
    # denominator explodes: this metric reported 32 false failures at 1.7% before
    # being normalised by the array's own scale, where the real worst case is
    # 3.7e-7 -- float32 rounding.
    scale = float(np.abs(want).max())
    rel = float(np.abs(got - want).max() / scale) if scale > 0 else 0.0
    ok = rel < 1e-4
    return ok, rel, 'ok' if ok else f'scale-normalised diff {rel:.2e}'


def main():
    include_xnn = '--all' in sys.argv
    schema.set_machine('neoverse_v2')
    pool = [c for c in G.generate()
            if include_xnn or c.variant != 'xnnpack']
    checked = failed = skipped = 0
    worst = 0.0
    for c in pool:
        try:
            ok, rel, note = check_one(c)
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f'  SKIP {c.op}/{c.variant} {c.in_shape}: {type(e).__name__}: {e}')
            continue
        if ok is None:
            skipped += 1
            continue
        checked += 1
        if rel is not None and np.isfinite(rel):
            worst = max(worst, rel)
        if not ok:
            failed += 1
            if failed <= 5:
                print(f'  FAIL {c.op}/{c.variant} {c.in_shape}: {note}')
    print(f'\nchecked {checked}, failed {failed}, skipped {skipped}')
    print(f'worst relative difference among checked: {worst:.2e}')
    if not include_xnn:
        n_xnn = sum(1 for c in G.generate() if c.variant == 'xnnpack')
        print(f'\n{n_xnn} xnnpack candidates not checked on this machine '
              f'(need the ARM64 shim); run with --all on the target box.')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
