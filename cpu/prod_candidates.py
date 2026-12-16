"""Layer 2: production candidate generator.

Instead of varying op x variant, generate a Cartesian product of the
*optimization axes* (tile, vector, unroll, threads, loop order) for each
(workload, variant). This is what real autotuners search.
"""
from dataclasses import dataclass
from typing import Iterator
from schema import Candidate


@dataclass(frozen=True)
class OptAxes:
    tile_h: int
    tile_w: int
    vector: int
    unroll: int
    threads: int


def _tiles_for(shape: tuple, l1_budget: int = 32 * 1024) -> list:
    """Valid (tile_h, tile_w) pairs that fit L1 for fp32."""
    if len(shape) == 1:
        return [(h, 1) for h in (16, 32, 64, 128, 256) if h * 4 <= l1_budget]
    if len(shape) == 2:
        return [(h, w) for h in (16, 32, 64, 128)
                        for w in (16, 32, 64, 128) if h * w * 4 <= l1_budget]
    return [(h, h) for h in (8, 16, 32) if h * h * h * 4 <= l1_budget]


def _vectors_for(width: int) -> list:
    return [v for v in (1, 4, 8, 16) if width % v == 0]


def generate_space(base: Candidate, budget: int = 10000) -> list:
    """Enumerate valid (candidate, axes) combos, stratified-sample to budget.

    Axes now drive real C kernels (conv2d_tiled_f32). Full grid:
      tile_h in {1, 8, 16, oh}  -- from wasteful to full-tile
      tile_w in {1, 8, 16, ow}
      unroll in {1, 2, 4, 8}
    = up to 64 configs per workload. Times ~150 workloads = ~10k candidates.
    """
    axes_list = []
    shape = base.in_shape
    if base.dims == 2 and base.stride == 1 and base.dilation == 1 \
       and base.padding == 0:
        # Real L1 blocking in conv2d_tiled_f32 means tile actually matters
        # once (tile_h + kh) * (tile_w + kw) * C * 4 exceeds L1 (~32 KB).
        # Small shapes stay flat (nothing to block). Large shapes get a
        # non-monotone curve (sweet spot when buf fits L1). Full grid:
        #   tile in {1, 8, 16, 32, full} x unroll in {1, 2, 4, 8}
        oh = shape[0] - base.kernel + 1
        ow = shape[1] - base.kernel + 1
        tile_options = sorted({1, 8, min(16, oh), min(32, ow), oh})
        for th in tile_options:
            for tw in tile_options:
                for un in (1, 2, 4, 8):
                    if un > base.channels_out:
                        continue
                    axes_list.append(OptAxes(th, tw, 1, un, 1))
    else:
        axes_list.append(OptAxes(1, 1, 1, 1, 1))

    if len(axes_list) <= budget:
        return [(base, ax) for ax in axes_list]
    import random as _r
    _r.Random(hash(base.key()) & 0xffff).shuffle(axes_list)
    return [(base, ax) for ax in axes_list[:budget]]
    axes_list = []
    shape = base.in_shape
    l1 = 32 * 1024
    variants = ['direct', 'im2col']
    if base.dims == 2 and base.kernel == 3:
        variants.append('winograd')
    if base.dims == 2:
        variants.append('fft')

    for v in variants:
        for (th, tw) in _tiles_for(shape, l1):
            for vec in _vectors_for(th):
                for unroll in (1, 2, 4, 8):
                    if (th // unroll) < 1:
                        continue
                    for threads in (1,):
                        axes_list.append((v, OptAxes(th, tw, vec, unroll, threads)))

    # stratify: take up to budget, sampling evenly across variants & tile sizes
    if len(axes_list) <= budget:
        sampled = axes_list
    else:
        from collections import defaultdict
        buckets = defaultdict(list)
        for item in axes_list:
            key = (item[0], item[1].tile_h)
            buckets[key].append(item)
        per = max(1, budget // max(1, len(buckets)))
        sampled = []
        for items in buckets.values():
            sampled.extend(items[:per])
        sampled = sampled[:budget]

    return [(base, axes) for (_, axes) in sampled]


def iter_full_grid(base: Candidate) -> Iterator:
    for (c, axes) in generate_space(base, budget=10**9):
        yield (c, axes)


if __name__ == '__main__':
    from generate_candidates import generate
    sample = [c for c in generate() if c.op == 'conv' and c.dims == 2 and c.kernel == 3][:1]
    if sample:
        space = generate_space(sample[0], budget=200)
        print(f'generated {len(space)} configs for {sample[0]}')
        for c, ax in space[:5]:
            print(f'  variant={c.variant:8s} tile=({ax.tile_h},{ax.tile_w}) '
                  f'vec={ax.vector} unroll={ax.unroll}')
