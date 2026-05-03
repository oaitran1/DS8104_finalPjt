# beliefnet_v3 — Aiyappa 2024 Star-Graph Simulation

Reproduction of the belief-contagion simulation from Aiyappa et al. (2024). The simulator
builds a star graph (N=40 nodes), seeds the hub with a chosen stability label, assigns a
fraction of leaf nodes as zealots, then runs T=80 update steps per trial. Across many
ensemble trials it estimates the probability that the hub's belief flips — reproducing the
simple vs. complex contagion curves of Figure 2C from the paper.

---

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python experiments/star_graph.py --cores 1 --ensembles 5 --outdir /tmp
```

---

## HPC Setup (Tardis / SLURM)

### 1 — Upload the bundle

```bash
scp beliefnet_v3_hpc.tar.gz <your-username>@<your-cluster>:<your-project-root>/
ssh <your-username>@<your-cluster>
cd <your-project-root>/
tar -xzf beliefnet_v3_hpc.tar.gz
cd beliefnet_v3
```

### 2 — Check available Python modules

```bash
module avail python
```

This project was developed against Python 3.12. If `python/3.12` is listed use it; if
Tardis offers `python/3.11.x` or `anaconda/3-2024` that will also work. Update the
`module load` line in `setup.sh` and `submit_star_graph.slurm` to match.

### 3 — Build the virtual environment

```bash
bash setup.sh
```

`setup.sh` will:
- Load `python/3.12` via `module load` (skips gracefully if `module` is unavailable, e.g. on a laptop)
- Create `.venv/` inside the project directory
- Install all dependencies from `requirements.txt`
- Print `imports ok` on success

### 4 — Smoke test (optional but recommended)

```bash
bash smoke_test.sh
```

Runs 5 ensembles on 1 core (~5 seconds). Verifies the `.npz` output loads correctly.
Cleans up `/tmp` on exit.

---

## Full Run on HPC

### Submit the SLURM job

```bash
sbatch submit_star_graph.slurm
```

Default: 8 CPUs, 500 ensembles, output to `experiments/`. Override ensembles:

```bash
ENSEMBLES=200 sbatch submit_star_graph.slurm
```

### Monitor

```bash
squeue -u $USER          # check job status
tail -f logs/aiyappa_star_<jobid>.out   # stream stdout
```

### Expected runtime

| Ensembles | Cores | Wall time |
|-----------|-------|-----------|
| 200       | 8     | ~1.5 hr   |
| 500       | 8     | ~3 hr     |

### Outputs

After the run, `experiments/` will contain:

| File | Contents |
|------|----------|
| `star_graph_v3_results.npz` | NumPy archive: `fractions`, `s1_probs`, `s2_probs`, and run parameters |
| `fig2c_v3.png` | Figure 2C reproduction (simple vs. complex contagion curves) |

Load results in Python:
```python
import numpy as np
d = np.load("experiments/star_graph_v3_results.npz")
print(d["fractions"], d["s1_probs"], d["s2_probs"])
```

---

## Interactive Option (demo / debugging)

Request an interactive allocation, then run directly:

```bash
srun --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=8G --time=01:00:00 --pty bash
cd <your-project-root>/beliefnet_v3
module load python/3.12
source .venv/bin/activate
python experiments/star_graph.py --cores 4 --ensembles 50 --outdir /tmp
```

---

## Parameters Reference

| Argument | Default | Demo | Full run | Description |
|----------|---------|------|----------|-------------|
| `--cores` | 8 | 1–4 | 8 | Parallel worker processes (set to `$SLURM_CPUS_PER_TASK` in batch) |
| `--ensembles` | 500 | 200 | 500 | Trials per zealot fraction (40 fractions × this = total simulations) |
| `--outdir` | `experiments/` | `/tmp` | `experiments/` | Directory for `.npz` and `.png` outputs |

Fixed parameters (match the paper exactly):
- N=40, alpha=1.5, beta=1.0, sigma=0.2, T=80 (2×N steps per trial)

---

## Citation

Aiyappa, R., Flammini, A., & Ahn, Y.-Y. (2024). Emergence of simple and complex
contagion dynamics from weighted belief networks. *Science Advances*, 10(15), eadh4439.
DOI: [10.1126/sciadv.adh4439](https://doi.org/10.1126/sciadv.adh4439)

**Authors' upstream code:** [github.com/rachithaiyappa/beliefnet](https://github.com/rachithaiyappa/beliefnet).
This `beliefnet_v3/` is an independent Python re-implementation, not a fork of
the upstream repository.
