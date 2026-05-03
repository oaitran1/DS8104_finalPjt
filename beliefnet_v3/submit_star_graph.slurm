#!/bin/bash
#SBATCH --job-name=star_graph_v3
#SBATCH -A stewartlab
#SBATCH --output=star_graph_v3_%j.out
#SBATCH --error=star_graph_v3_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --partition=standard

module load jupyterlab/4.4.6-py3.12

cd "$SLURM_SUBMIT_DIR"

pip install --user --quiet -r requirements.txt

python3 experiments/star_graph.py \
    --cores 40 \
    --ensembles 500 \
    --outdir experiments/

echo "Job finished at $(date)"
