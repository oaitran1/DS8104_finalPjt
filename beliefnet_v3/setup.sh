#!/usr/bin/env bash
# setup.sh — build the beliefnet_v3 virtual environment
# Works on HPC (SLURM/module) and on a laptop (module command absent).
set -euo pipefail

SCRIPT_DIR=$(dirname "$(realpath "$0")")

echo "=== beliefnet_v3 setup ==="
echo "Project root: ${SCRIPT_DIR}"

# ── 1. Load Python module if we are on an HPC that uses Lmod ──────────
if command -v module &>/dev/null; then
    echo "Detected module system — loading miniforge/24.11.3-py3.12"
    module purge
    module load miniforge/24.11.3-py3.12
else
    echo "No 'module' command found (laptop/local env) — using system Python"
fi

# Confirm Python version
python3 --version

# ── 2. Create virtual environment ─────────────────────────────────────
VENV="${SCRIPT_DIR}/.venv"
if [ -d "${VENV}" ]; then
    echo "Virtual environment already exists at ${VENV} — skipping creation"
else
    echo "Creating virtual environment at ${VENV}"
    # Miniforge Python lacks ensurepip — fall back to --without-pip + manual bootstrap
    if ! python3 -m venv "${VENV}" 2>/dev/null; then
        echo 'Standard venv failed (no ensurepip — likely miniforge). Using --without-pip + curl bootstrap...'
        rm -rf "${VENV}"
        python3 -m venv --without-pip "${VENV}"
        source "${VENV}/bin/activate"
        curl -sS https://bootstrap.pypa.io/get-pip.py | python
        deactivate
    fi
fi

# ── 3. Activate and upgrade pip ───────────────────────────────────────
echo "Activating virtual environment"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"

echo "Upgrading pip"
pip install --upgrade pip --quiet

# ── 4. Install dependencies ───────────────────────────────────────────
echo "Installing requirements from ${SCRIPT_DIR}/requirements.txt"
pip install -r "${SCRIPT_DIR}/requirements.txt"

# ── 5. Verify imports ─────────────────────────────────────────────────
echo "Verifying imports..."
python -c "import numpy, networkx, matplotlib; print('imports ok')"

echo "=== Setup complete. Activate with: source .venv/bin/activate ==="
