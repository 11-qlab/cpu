#!/usr/bin/env bash
# Assemble the handoff package and verify it before writing the zip.
#
# This exists because the packaging was ad-hoc shell each time and silently lost
# files twice: the results CSVs were copied from a directory that no longer
# existed (`cpu/` rather than `rebuild/`) with stderr suppressed, so 26 files were
# missing for many versions while the README claimed they were there. The patch
# series was also once short three commits for the same reason.
#
# Every step here fails loudly, and the counts are checked before zipping.
set -euo pipefail

WORK=${WORK:-/scratch/work}
REPO=$WORK/rebuild
# Name the package with the build date. The name was hardcoded to
# 2026-12-16 and stayed there for four days of work, so the filename said
# nothing about what was inside it.
OUT=${OUT:-/scratch/output/cpu-handoff-$(date -u +%Y-%m-%d).zip}
STAGE=$WORK/pkg

die() { echo "BUILD FAILED: $*" >&2; exit 1; }

cd "$WORK"
rm -rf "$STAGE"
mkdir -p "$STAGE/results"

# --- the repo ---------------------------------------------------------------
cp -r "$REPO" "$STAGE/cpu" || die "could not copy the repo"
rm -rf "$STAGE/cpu/.git"
find "$STAGE/cpu" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE/cpu" -name '.pytest_cache' -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE/cpu" \( -name '*.pyc' -o -name '*.so' \) -delete 2>/dev/null || true
# Build artefacts that must never ship: the model cache is 4.7 MB of pickled GP
# that is regenerated on first use, and a stale one in the package would be
# indistinguishable from a fresh fit.
rm -f "$STAGE/cpu/data/surrogate_cache.pkl"
rm -rf "$STAGE/cpu/.pytest_cache"

# --- results ----------------------------------------------------------------
# These live at the repo root, not in a results/ subdirectory.
cp "$REPO"/results_*.csv "$STAGE/results/" || die "no results_*.csv found in $REPO"
rm -f "$STAGE/cpu"/results_*.csv

# --- patches ----------------------------------------------------------------
cp "$WORK/cpu/0001-handoff.patch" "$STAGE/" || die "0001-handoff.patch missing"
# `00*.patch` stops matching at 0099 and silently drops 0100 onwards. Use a
# pattern that matches any four-digit prefix -- this is how the series came up
# one short after the hundredth commit.
cp "$WORK"/[0-9][0-9][0-9][0-9]-*.patch "$STAGE/" || die "patch series missing"

# --- documents --------------------------------------------------------------
cp "$WORK/README_ZIP.md" "$STAGE/" || die "README_ZIP.md missing"
for f in cpu-autotuner-paper paper-negatives; do
  cp "$REPO/$f.docx" "$STAGE/" || die "$f.docx missing"
  cp "$REPO/$f.pdf" "$STAGE/" || die "$f.pdf missing"
done

# --- verify before zipping --------------------------------------------------
n_patch=$(ls "$STAGE"/*.patch | wc -l)
n_res=$(ls "$STAGE"/results/*.csv | wc -l)
n_pdf=$(ls "$STAGE"/*.pdf | wc -l)
n_commits=$(cd "$REPO" && git rev-list --count 4b397a1..HEAD)

[ "$n_patch" -eq $((n_commits + 1)) ] \
  || die "patch count $n_patch != commits $n_commits + 1"
[ "$n_res" -ge 20 ] || die "only $n_res results files"
[ "$n_pdf" -eq 2 ] || die "expected 2 papers, got $n_pdf"
[ -f "$STAGE/cpu/HANDOFF_REPORT.md" ] || die "report missing"
[ -f "$STAGE/cpu/THEORY.md" ] || die "THEORY.md missing"
[ -f "$STAGE/cpu/RELATED_WORK.md" ] || die "RELATED_WORK.md missing"
[ -d "$STAGE/cpu/extdata" ] || die "extdata missing (external dataset)" 
[ ! -e "$STAGE/cpu/data/surrogate_cache.pkl" ] || die "model cache leaked into the package"

# every results file the report cites must be present
missing=$(cd "$STAGE" && python3 - <<'PY'
import re, pathlib, glob
rep = pathlib.Path('cpu/HANDOFF_REPORT.md').read_text()
cited = set(re.findall(r'`?(results_[a-z0-9_]+\.csv)`?', rep))
have = set(pathlib.Path(f).name for f in glob.glob('results/*'))
print(' '.join(sorted(cited - have)))
PY
)
[ -z "$missing" ] || die "results cited but absent: $missing"

echo "patches $n_patch, results $n_res, papers $n_pdf, commits $n_commits"

# --- zip --------------------------------------------------------------------
rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" . -x '*.pyc')
unzip -t "$OUT" >/dev/null || die "zip is corrupt"
echo "wrote $OUT ($(stat -c%s "$OUT") bytes)"
