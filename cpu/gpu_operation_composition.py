import _env  # noqa: F401
"""Extract operation composition from a KernelBench problem's Model.forward.

The GPU features describe tensor shapes. That is not enough: Conv2d and
Conv2d+InstanceNorm+Divide take the same input tensor and differ in latency by up to
4.5x, so a model given only shapes cannot separate them. 52% of cells share a shape
signature and those groups hide a median 3x latency spread (report 13.84).

This parses the reference implementation's forward pass and produces an ordered
operation sequence, so that "same shape, different computation" becomes visible.

    python3 gpu_operation_composition.py                    # all problems
    python3 gpu_operation_composition.py --file 17_Conv2d_InstanceNorm_Divide.py
    python3 gpu_operation_composition.py --collisions        # old vs new signature

What this does NOT capture, and must not be read as capturing: the compiled kernel's
actual fusion, launch count or memory traffic. `Model.forward` is the reference
computation. A submitted kernel may fuse differently. The two must be kept apart.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import sys

PROB_DIR = '/scratch/work/gpuprobs'

# Operations that produce a tensor from tensor inputs. Anything else (arithmetic on
# scalars, shape queries) is not a workload operation and would only add noise.
TENSOR_OPS = {
    'conv2d', 'conv1d', 'conv3d', 'linear', 'matmul', 'bmm', 'mm', 'einsum',
    'relu', 'gelu', 'silu', 'sigmoid', 'tanh', 'softmax', 'log_softmax',
    'layer_norm', 'group_norm', 'batch_norm', 'instance_norm', 'rms_norm',
    'max_pool2d', 'avg_pool2d', 'adaptive_avg_pool2d', 'adaptive_max_pool2d',
    'dropout', 'flatten', 'view', 'reshape', 'transpose', 'permute', 'contiguous',
    'sum', 'mean', 'max', 'min', 'argmax', 'cumsum', 'prod',
    'add', 'sub', 'mul', 'div', 'neg', 'pow', 'exp', 'log', 'sqrt', 'abs',
    'cat', 'stack', 'split', 'chunk', 'unbind', 'scaled_dot_product_attention',
    'embedding', 'interpolate', 'pad', 'clone', 'to', 'type_as',
    'sigmoid_', 'relu_', 'masked_fill', 'where',
}

# Attribute names that are attributes of a module rather than operations.
SKIP_ATTRS = {'weight', 'bias', 'shape', 'size', 'dtype', 'device', 'ndim',
              'dim', 'T', 'data', 'grad', 'numel', 'item', 'in_features',
              'out_features', 'stride', 'padding', 'dilation', 'groups'}


def _call_name(node):
    """Best-effort dotted name of a call target."""
    f = node.func
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    elif isinstance(f, ast.Call):
        # e.g. F.relu(x).view(...) -- keep the inner operation too
        inner = _call_name(f)
        if inner:
            parts.append(inner)
    return '.'.join(reversed(parts))


# Attributes that change the computation without changing the operation name. A
# standard Conv2d and a depthwise Conv2d are both `nn.Conv2d`; only `groups` tells
# them apart, and they differ in latency by up to 7.2x on identical input shapes.
SEMANTIC_KWARGS = ('groups', 'stride', 'padding', 'dilation', 'kernel_size',
                   'eps', 'dim', 'p', 'normalized_shape')


def _attrs(node):
    """Render the semantic keyword arguments of a call as a short suffix."""
    bits = []
    for kw in getattr(node, 'keywords', []):
        if kw.arg in SEMANTIC_KWARGS:
            try:
                v = ast.literal_eval(kw.value)
                bits.append(f'{kw.arg}={v}')
            except Exception:
                # A non-literal still carries meaning: groups=1 and
                # groups=in_channels are different computations. Rendering every
                # non-literal as '<expr>' collapsed them, which is exactly the
                # distinction this function exists to preserve.
                try:
                    bits.append(f'{kw.arg}={ast.unparse(kw.value)}')
                except Exception:
                    bits.append(f'{kw.arg}=<expr>')
    return ('[' + ','.join(bits) + ']') if bits else ''


def _leaf(name):
    return name.split('.')[-1] if name else ''


def _module_attrs(tree, cls='Model'):
    """Collect `self.<name> = nn.<Op>(...)` so a later `self.<name>(x)` can be
    resolved to the operation rather than to an opaque attribute."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            # keep the attributes: a depthwise Conv2d is `nn.Conv2d` plus
            # groups=in_channels, and that is the only thing distinguishing it
            # from a standard Conv2d at the same input shape
            op = _leaf(_call_name(node.value)) + _attrs(node.value)
            for t in node.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                        and t.value.id == 'self':
                    out[t.attr] = op
    return out


def _forward_node(tree, cls='Model'):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == 'forward':
                    return item
    return None


def _walk_forward(fn, modules):
    """Ordered operations, in source order, with binary operators included."""
    ops = []
    incomplete = []

    class V(ast.NodeVisitor):
        def visit_Call(self, node):
            name = _call_name(node)
            leaf = _leaf(name)
            # self.<module>(x) resolves through the module table
            if name.startswith('self.') and name.count('.') == 1:
                attr = name.split('.')[1]
                if attr in modules:
                    leaf = modules[attr]
            if leaf in TENSOR_OPS:
                ops.append(leaf + _attrs(node))
            elif leaf and leaf not in SKIP_ATTRS and not leaf.startswith('_'):
                # unknown call: record it rather than dropping it
                if leaf not in ('forward', 'size', 'getattr', 'len', 'range',
                                'print', 'int', 'float', 'tuple', 'list'):
                    ops.append(f'?{leaf}')
            self.generic_visit(node)

        def visit_BinOp(self, node):
            m = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul',
                 ast.Div: 'div', ast.Pow: 'pow'}
            kind = m.get(type(node.op))
            if kind:
                ops.append(kind)
            self.generic_visit(node)

        def visit_For(self, node):
            incomplete.append('loop')
            self.generic_visit(node)

        def visit_If(self, node):
            incomplete.append('branch')
            self.generic_visit(node)

        def visit_IfExp(self, node):
            incomplete.append('branch')
            self.generic_visit(node)

    V().visit(fn)
    return ops, sorted(set(incomplete))


def composition(path):
    """Canonical composition for one problem file."""
    src = open(path).read()
    tree = ast.parse(src)
    fn = _forward_node(tree)
    if fn is None:
        return dict(status='NO_FORWARD', ops=[], signature=None,
                    incomplete=[])
    modules = _module_attrs(tree)
    ops, incomplete = _walk_forward(fn, modules)
    sig = hashlib.sha256('|'.join(ops).encode()).hexdigest()[:16]
    return dict(status='INCOMPLETE' if incomplete else 'OK',
                ops=ops, signature=sig, incomplete=incomplete,
                n_ops=len(ops))


def all_compositions():
    out = {}
    for p in sorted(glob.glob(os.path.join(PROB_DIR, '*.py'))):
        try:
            out[os.path.basename(p)] = composition(p)
        except SyntaxError as e:
            out[os.path.basename(p)] = dict(status=f'SYNTAX {e.msg}', ops=[],
                                            signature=None, incomplete=[])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file')
    ap.add_argument('--collisions', action='store_true')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    if args.file:
        r = composition(os.path.join(PROB_DIR, args.file))
        print(json.dumps(r, indent=2))
        return 0

    comps = all_compositions()
    ok = {k: v for k, v in comps.items() if v['status'] == 'OK'}
    print(f'{len(comps)} problems parsed, {len(ok)} with a complete forward\n')
    print(f'{"problem":52s} {"ops":>4s}  composition')
    for k in list(ok)[:10]:
        seq = ' -> '.join(ok[k]['ops'][:6])
        print(f'{k[:52]:52s} {ok[k]["n_ops"]:4d}  {seq}')
    inc = {k: v for k, v in comps.items() if v['status'] != 'OK'}
    if inc:
        print(f'\n{len(inc)} incomplete: '
              f'{ {k[:24]: v["status"] for k, v in list(inc.items())[:4]} }')

    if args.collisions:
        import gpu_hierarchical as GH
        import numpy as np
        df = GH.load('shaped').reset_index(drop=True)
        X = GH.workload_features(df)
        sig = {}
        for i, x in enumerate(X):
            sig.setdefault(tuple(np.round(x, 6)), []).append(i)
        print('\nshape-signature groups that contain more than one composition:\n')
        print(f'{"problems in group":>18s} {"semantic":>9s} {"latency":>9s}  example')
        fixed = total = 0
        for k, v in sig.items():
            if len(v) < 2:
                continue
            total += 1
            probs = sorted({df.iloc[i].pname + '.py' for i in v})
            sem = {comps.get(p, {}).get('signature') for p in probs}
            sem.discard(None)
            lat = df.iloc[v].best_ms
            spread = float(lat.max() / lat.min())
            if len(sem) > 1:
                fixed += 1
            print(f'{len(probs):18d} {len(sem):9d} {spread:8.1f}x  '
                  f'{probs[0][:40]}')
        print(f'\n{total} shape-collision groups; {fixed} are separated by '
              f'composition')
        if total:
            print(f'shape-only collision rate {total} groups -> '
                  f'{total - fixed} remain indistinguishable')
    if args.json:
        print(json.dumps({k: v['ops'] for k, v in comps.items()}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
