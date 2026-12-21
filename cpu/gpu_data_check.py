import _env  # noqa: F401
"""Check a GPU kernel latency dataset against the requirements in GPU_DATA_SPEC.md.

    python3 gpu_data_check.py data/gpu_kernelbench_v3.csv
    python3 gpu_data_check.py my_collected.csv --json

Every check corresponds to a requirement that, when missing, was measurably costly
in the 104-cell attempt: the model lost to a two-parameter heuristic, and the
reasons are all visible in the dataset's shape.
"""
import argparse
import json
import sys


import pandas as pd

# thresholds from GPU_DATA_SPEC.md
MIN_SHAPES_PER_OP = 20
MIN_GPUS = 2
MIN_IMPLS_PER_CELL = 3
MIN_REPEATS = 5
MIN_CELLS = 300


def check(path):
    d = pd.read_csv(path)
    out = []

    def add(name, ok, detail, severity='fail'):
        out.append(dict(check=name, ok=bool(ok), detail=detail,
                        severity=severity))

    cols = set(d.columns)
    # 1. rows are implementations, not model samples
    if 'model' in cols and 'implementation' not in cols:
        add('rows-are-implementations', False,
            "only a 'model' column is present: rows are LLM samples, not kernel "
            "implementations. Collapse to (problem, gpu, implementation).")
    else:
        add('rows-are-implementations', True, 'ok')

    # 2. shape variation per operator
    if 'op_type' not in cols:
        add('op-coverage', False, 'no op_type column')
    else:
        per = d.groupby('op_type').problem.nunique() if 'problem' in cols else None
        if per is not None:
            thin = per[per < MIN_SHAPES_PER_OP].sort_values()
            add('shape-variation-per-op', thin.empty,
                f'{len(thin)} of {len(per)} operators have fewer than '
                f'{MIN_SHAPES_PER_OP} distinct problems: '
                f'{dict(list(thin.items())[:6])}')

    # 3. every problem on every GPU
    if {'problem', 'gpu'} <= cols:
        gpus = d.gpu.nunique()
        add('gpu-count', gpus >= MIN_GPUS, f'{gpus} GPUs (need >= {MIN_GPUS})')
        cover = d.groupby('problem').gpu.nunique()
        full = int((cover == gpus).sum())
        add('every-problem-on-every-gpu', full == len(cover),
            f'{full} of {len(cover)} problems appear on all {gpus} GPUs. '
            f'Missing cells make the machine term unidentifiable.',
            severity='warn')

    # 4. several implementations per cell
    if 'implementation' in cols and {'problem', 'gpu'} <= cols:
        n = d.groupby(['problem', 'gpu']).implementation.nunique()
        add('multiple-implementations', n.median() >= MIN_IMPLS_PER_CELL,
            f'median {n.median():.0f} implementations per (problem, gpu), '
            f'need >= {MIN_IMPLS_PER_CELL}')

    # 5. ref_ms present and comparable
    if 'ref_ms' in cols:
        frac = d.ref_ms.notna().mean()
        add('reference-time-present', frac > 0.95,
            f'{frac * 100:.0f}% of rows carry ref_ms. It is the single most '
            f'useful feature: adding it moved the GPU model 75.8% -> 58.8%.')
    else:
        add('reference-time-present', False,
            'no ref_ms column: the model loses its best feature')

    # 6. correctness and precision
    if 'correct' in cols:
        add('correctness-flag', True,
            f'{d.correct.mean() * 100:.0f}% correct; filter at fit time')
    else:
        add('correctness-flag', False, 'no correct column: cannot filter bad kernels')
    if 'precision_used' in cols or 'precision' in cols:
        p = 'precision_used' if 'precision_used' in cols else 'precision'
        add('precision-tagged', True, f'{d[p].nunique()} precisions recorded')
    else:
        add('precision-tagged', False,
            'no precision column: mixing fp32/bf16/fp8 silently is a data bug '
            'that looks like model error', severity='warn')

    # measurement protocol
    if 'spread_pct' in cols:
        add('spread-recorded', True,
            f'median spread {d.spread_pct.median():.1f}%')
    else:
        add('spread-recorded', False,
            'no spread column: a single sample hides the 3.2% within-session and '
            '42-76% between-session variance', severity='warn')
    if 'loadavg' in cols:
        add('load-recorded', True, 'load average present')
    else:
        add('load-recorded', False,
            'no loadavg: cannot tell a fast kernel from a lucky one', severity='warn')

    # size
    add('dataset-size', len(d) >= MIN_CELLS,
        f'{len(d)} cells (need >= {MIN_CELLS} for a fit worth comparing to a '
        f'heuristic)', severity='warn')
    return out, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    out, d = check(args.path)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0

    fails = sum(1 for r in out if not r['ok'] and r['severity'] == 'fail')
    warns = sum(1 for r in out if not r['ok'] and r['severity'] == 'warn')
    print(f'{args.path}: {len(d)} rows, {len(d.columns)} columns\n')
    for r in out:
        mark = 'ok  ' if r['ok'] else ('FAIL' if r['severity'] == 'fail' else 'warn')
        print(f'  [{mark}] {r["check"]}')
        if not r['ok']:
            for line in str(r['detail']).split('. '):
                if line.strip():
                    print(f'         {line.strip()}.')
    print(f'\n{fails} failure(s), {warns} warning(s)')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
