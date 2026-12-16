#!/usr/bin/env bash
# Build ckernels/libxnnpack_conv.so -- the shim benchmark.py loads for the
# 'xnnpack' variant.
#
# Three things must line up, and getting them wrong produces confusing errors:
#
#   xnnpack.h        must match the version that built libXNNPACK.so. PyTorch
#                    ships its own copy under site-packages and it is a
#                    different ABI, so those directories are excluded.
#   pthreadpool.h    xnnpack.h includes it, and pthreadpool is a SEPARATE
#                    project, so it is usually not beside xnnpack.h.
#   libXNNPACK.so    linked by FILE, not -lXNNPACK: a runtime install often has
#                    libXNNPACK.so.0 without the unversioned .so symlink that
#                    -l requires.
#
# Overrides:
#   XNNPACK_INCLUDE=/path/to/XNNPACK/include
#   XNNPACK_PTHREADPOOL_INCLUDE=/path/to/pthreadpool/include
#   XNNPACK_LIB=/path/to/dir/or/file/libXNNPACK.so
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$here/ckernels/xnnpack_conv.c"
out="$here/ckernels/libxnnpack_conv.so"

die() { echo "error: $*" >&2; exit 1; }
bad_dir() { case "$1" in *torch*|*site-packages*|*tensorflow*|*onnxruntime*) return 0;; *) return 1;; esac; }

[ -f "$src" ] || die "missing $src"

# ---------------------------------------------------------------------------
# 1. xnnpack.h
# ---------------------------------------------------------------------------
inc="${XNNPACK_INCLUDE:-}"
if [ -n "$inc" ] && bad_dir "$inc"; then
  die "XNNPACK_INCLUDE=$inc is a bundled copy from another package;
       its xnnpack.h will not match your libXNNPACK.so."
fi
if [ -z "$inc" ]; then
  for d in /usr/local/include /usr/include "$HOME/XNNPACK/include" \
           "$HOME/projects/XNNPACK/include" "$here/../XNNPACK/include"; do
    if [ -f "$d/xnnpack.h" ] && ! bad_dir "$d"; then inc="$d"; break; fi
  done
fi
if [ -z "$inc" ]; then
  found=$(find "$HOME" /usr/local /opt -name xnnpack.h -printf '%h\n' 2>/dev/null \
          | grep -vE 'torch|site-packages|tensorflow|onnxruntime' | head -1 || true)
  if [ -n "$found" ]; then inc="$found"; fi
fi
[ -n "$inc" ] && [ -f "$inc/xnnpack.h" ] || die "no usable xnnpack.h found.
       It must match the version that built your libXNNPACK.so.
       Try: XNNPACK_INCLUDE=/path/to/XNNPACK/include $0"

# ---------------------------------------------------------------------------
# 2. pthreadpool.h  (xnnpack.h includes it; separate project)
# ---------------------------------------------------------------------------
ppinc="${XNNPACK_PTHREADPOOL_INCLUDE:-}"
if [ -z "$ppinc" ] || [ ! -f "$ppinc/pthreadpool.h" ]; then
  ppinc=""
  xroot="$(cd "$inc/.." && pwd || true)"
  for d in "$inc" "$xroot/include" "$xroot/../pthreadpool/include" \
           "$xroot/build/local/pthreadpool-source/include" \
           /usr/local/include /usr/include /usr/include/pthreadpool; do
    if [ -f "$d/pthreadpool.h" ]; then ppinc="$d"; break; fi
  done
fi
if [ -z "$ppinc" ]; then
  root="$(cd "$inc/../.." && pwd || true)"
  found=$(find "$root" "$HOME" -name pthreadpool.h -printf '%h\n' 2>/dev/null \
          | grep -vE 'torch|site-packages|tensorflow' | head -1 || true)
  if [ -n "$found" ]; then ppinc="$found"; fi
fi
[ -n "$ppinc" ] && [ -f "$ppinc/pthreadpool.h" ] || die "pthreadpool.h not found.
       xnnpack.h does #include <pthreadpool.h>, and pthreadpool is a separate
       project, so its header is usually not beside xnnpack.h.
         XNNPACK_PTHREADPOOL_INCLUDE=/path/to/pthreadpool/include $0"

# ---------------------------------------------------------------------------
# 3. libraries, resolved to actual files
# ---------------------------------------------------------------------------
resolve_lib() {
  local name="$1" hint="${2:-}" d f base root
  base="$(cd "$inc/.." && pwd || true)"
  for d in "$hint" "$base/build/local" "$base/build" "$base" \
           /usr/local/lib /usr/lib /usr/lib/aarch64-linux-gnu; do
    [ -n "$d" ] || continue
    [ -d "$d" ] || continue
    for f in "$d/lib$name.so" "$d"/lib$name.so.*; do
      if [ -f "$f" ]; then printf '%s\n' "$f"; return 0; fi
    done
  done
  root="$(cd "$inc/../.." && pwd || true)"
  found=$(find "$root" "$HOME" -name "lib$name.so*" -type f -printf '%p\n' 2>/dev/null \
          | grep -vE 'torch|site-packages|tensorflow' | head -1 || true)
  if [ -n "$found" ]; then printf '%s\n' "$found"; return 0; fi
  return 1
}

hint="${XNNPACK_LIB:-}"
if [ -n "$hint" ] && [ -f "$hint" ]; then libfile="$hint"; else
  libfile=$(resolve_lib XNNPACK "$hint" || true)
fi
[ -n "${libfile:-}" ] || die "libXNNPACK.so not found.
       Set XNNPACK_LIB=/dir/containing/it (a built XNNPACK tree usually has it
       in <build>/local/)."

ppfile=$(resolve_lib pthreadpool "" || true)

echo "xnnpack.h    $inc/xnnpack.h"
echo "pthreadpool  $ppinc/pthreadpool.h"
echo "libXNNPACK   $libfile"
if [ -n "${ppfile:-}" ]; then echo "libpthreadpool $ppfile"
else echo "libpthreadpool (assumed inside libXNNPACK)"; fi

# ---------------------------------------------------------------------------
# 4. compile
# ---------------------------------------------------------------------------
# -Werror=incompatible-pointer-types turns an ABI mismatch into a build failure
# instead of a silent miscompile.
flags=(-O3 -fPIC -shared -Werror=incompatible-pointer-types
       -I"$inc" -I"$ppinc" "$src" -o "$out" "$libfile" -lpthread -lm)
if [ -n "${ppfile:-}" ]; then flags+=("$ppfile"); fi

echo
echo "+ gcc ${flags[*]}"
gcc "${flags[@]}"

# ---------------------------------------------------------------------------
# 5. prove it loads and exports what benchmark.py calls
# ---------------------------------------------------------------------------
libdir="$(dirname "$libfile")"
LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}" python3 - "$out" <<'PY'
import ctypes, sys
path = sys.argv[1]
try:
    L = ctypes.CDLL(path)
except OSError as e:
    sys.exit(f'built but cannot load: {e}\n'
             f'If it says "cannot open shared object file", the loader cannot '
             f'find libXNNPACK.so -- add its directory to LD_LIBRARY_PATH.')
for sym in ('xnn_shim_conv2d_f32', 'xnn_shim_set_threads'):
    if not hasattr(L, sym):
        sys.exit(f'missing symbol {sym}')
print(f'ok: {path} loads and exports both shim symbols')
PY

echo
echo "Built. benchmark.py picks this up automatically."
echo "If loading fails at runtime, export the library path:"
echo "  export LD_LIBRARY_PATH=$libdir:\${LD_LIBRARY_PATH:-}"
