#!/bin/bash
#SBATCH --job-name=beliefnet_phase
#SBATCH --output=logs/phase_diagram_%j.out
#SBATCH --error=logs/phase_diagram_%j.err
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --account=stewartlab

# ── Configuration ────────────────────────────────────────────────────
ENSEMBLES=${ENSEMBLES:-100}
N_ALPHA=${N_ALPHA:-11}
N_BETA=${N_BETA:-11}
N_MOD=${N_MOD:-9}

echo "=== beliefnet_v5 Phase Diagram ==="
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURM_NODELIST"
echo "CPUs:       $SLURM_CPUS_PER_TASK"
echo "Ensembles:  $ENSEMBLES"
echo "Grid:       ${N_ALPHA} x ${N_BETA} x ${N_MOD}"
echo "Start:      $(date)"
echo "=============================="

# Load modules
module load python/3.12 2>/dev/null || true

# Activate venv
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate 2>/dev/null || {
    echo "No .venv found — run setup.sh first"
    exit 1
}

mkdir -p results logs

python experiments/sbm_phase_diagram.py \
    --cores "$SLURM_CPUS_PER_TASK" \
    --ensembles "$ENSEMBLES" \
    --n-alpha "$N_ALPHA" \
    --n-beta "$N_BETA" \
    --n-mod "$N_MOD" \
    --outdir results/

echo "=== Finished: $(date) ==="
