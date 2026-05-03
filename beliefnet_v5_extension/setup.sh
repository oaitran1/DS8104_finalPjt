#!/bin/bash
set -e

echo "=== beliefnet_v5_extension setup ==="

# Try loading python module (HPC)
module load python/3.12 2>/dev/null || true

# Create venv
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

echo "=== Setup complete ==="
python3 -c "import numpy, networkx, scipy, matplotlib; print('imports ok')"
