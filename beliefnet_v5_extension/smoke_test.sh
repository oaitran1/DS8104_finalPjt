#!/bin/bash
set -e

echo "=== Smoke test: beliefnet_v5_extension ==="

source .venv/bin/activate 2>/dev/null || true

TMPDIR=$(mktemp -d)

# Quick run: tiny grid, 2 ensembles
python experiments/sbm_phase_diagram.py \
    --cores 1 \
    --ensembles 2 \
    --n-alpha 3 \
    --n-beta 3 \
    --n-mod 3 \
    --outdir "$TMPDIR"

# Verify output
python3 -c "
import numpy as np
d = np.load('$TMPDIR/phase_diagram_results.npz')
assert 's1_grid' in d.files, 'missing s1_grid'
assert 's2_grid' in d.files, 'missing s2_grid'
assert d['s1_grid'].shape == (3, 3, 3), f'bad s1 shape: {d[\"s1_grid\"].shape}'
assert d['s2_grid'].shape == (3, 3, 3), f'bad s2 shape: {d[\"s2_grid\"].shape}'
print(f'  s1_grid shape: {d[\"s1_grid\"].shape}  ✓')
print(f'  s2_grid shape: {d[\"s2_grid\"].shape}  ✓')
print(f'  s1 range: [{d[\"s1_grid\"].min():.3f}, {d[\"s1_grid\"].max():.3f}]')
print(f'  s2 range: [{d[\"s2_grid\"].min():.3f}, {d[\"s2_grid\"].max():.3f}]')
"

rm -rf "$TMPDIR"

echo "=== smoke test PASSED ==="
