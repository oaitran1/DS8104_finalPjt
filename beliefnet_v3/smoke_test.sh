#!/usr/bin/env bash
# smoke_test.sh — 1-minute sanity check for beliefnet_v3
# Runs 5 ensembles, verifies .npz output, cleans up.
set -euo pipefail

SCRIPT_DIR=$(dirname "$(realpath "$0")")

# ── Activate virtual environment ──────────────────────────────────────
VENV="${SCRIPT_DIR}/.venv"
if [ ! -d "${VENV}" ]; then
    echo "ERROR: .venv not found. Run 'bash setup.sh' first." >&2
    exit 1
fi
# shellcheck source=/dev/null
source "${VENV}/bin/activate"

# ── Create a unique temp output dir ──────────────────────────────────
OUTDIR="/tmp/beliefnet_smoke_$$"
mkdir -p "${OUTDIR}"

echo "=== beliefnet_v3 smoke test ==="
echo "Output dir: ${OUTDIR}"

# ── Run the simulator (tiny problem) ─────────────────────────────────
python "${SCRIPT_DIR}/experiments/star_graph.py" \
    --cores 1 \
    --ensembles 5 \
    --outdir "${OUTDIR}"

# ── Verify the .npz file was produced and loads correctly ─────────────
NPZ="${OUTDIR}/star_graph_v3_results.npz"
if [ ! -f "${NPZ}" ]; then
    echo "FAIL: output file not found: ${NPZ}" >&2
    exit 1
fi

python - <<EOF
import numpy as np, sys
d = np.load("${NPZ}")
required = {"fractions", "s1_probs", "s2_probs"}
missing = required - set(d.files)
if missing:
    print(f"FAIL: missing keys in npz: {missing}", file=sys.stderr)
    sys.exit(1)
assert len(d["fractions"]) == 40, "Expected 40 fractions"
assert len(d["s1_probs"]) == 40, "Expected 40 s1_probs"
print(f"NPZ keys   : {list(d.files)}")
print(f"fractions  : {d['fractions'][:4]} ...")
print(f"s1_probs   : {d['s1_probs'][:4]} ...")
print("npz load   : OK")
EOF

# ── Clean up ──────────────────────────────────────────────────────────
rm -rf "${OUTDIR}"
echo "Cleanup    : OK"
echo "=== Smoke test PASSED ==="
exit 0
