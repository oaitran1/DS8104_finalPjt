# DS8104 — Aiyappa Belief-Network Reproduction & Phase-Diagram Extension

A class project (DS8104 Network Science, UVA, Spring 2026) that reproduces and
extends the belief-contagion model from Aiyappa, Flammini, & Ahn (2024).

**Source paper:** Aiyappa, R., Flammini, A., & Ahn, Y.-Y. (2024).
*Emergence of simple and complex contagion dynamics from weighted belief networks.*
Science Advances, 10(15), eadh4439. DOI: [10.1126/sciadv.adh4439](https://doi.org/10.1126/sciadv.adh4439)

**Authors' upstream code:** [github.com/rachithaiyappa/beliefnet](https://github.com/rachithaiyappa/beliefnet) — the official simulator from the paper. Our `beliefnet_v3/` is an independent Python re-implementation; if you want the pristine authors' code, clone it from the upstream repo.

---

## What this repo lets you do

1. Re-run the original Figure 2C star-graph experiment from a clean
   re-implementation of the model.
2. Re-run a joint $(\alpha, \beta, Q)$ phase-diagram sweep on stochastic
   block-model networks — the project's main extension of the paper.
3. Regenerate every figure used in the writeup from the cached results.

---

## Two steps to replicate

The repository is intentionally minimal: one folder for the reproduction, one
folder for the extension, and a folder of pre-rendered figures. Each step has
its own `README.md` with detailed setup; this top-level file is the
orientation map.

### Step 1 — `beliefnet_v3/` (reproduction)

Independent Python re-implementation of the Aiyappa model (`SocialNetwork`,
`BeliefSystem` classes), used to reproduce **Figure 2C** of the paper on the
star graph.

```bash
cd beliefnet_v3
bash setup.sh                           # create .venv, install deps
bash smoke_test.sh                      # ~5 sec sanity check
sbatch submit_star_graph.slurm          # full Fig 2C run on a SLURM cluster
                                        # (~3 hr / 8 cores)
# or, locally:
source .venv/bin/activate
python experiments/star_graph.py --cores 1 --ensembles 5 --outdir /tmp
```

**Produces:** `experiments/star_graph_v3_results.npz` and
`experiments/fig2c_v3.png`. The pre-rendered version used in the writeup is at
`figures_v2/fig2c_reproduction_final.png`. See `beliefnet_v3/README.md` for
the full parameter reference.

### Step 2 — `beliefnet_v5_extension/` (the extension: phase diagram)

Joint $(\alpha, \beta, Q)$ phase-diagram sweep on SBM networks. Builds on the
paper's supplement (Figs. S1, S2), which explores a coarse $5 \times 5$ grid in
$(\alpha, \beta)$ at fixed $Q$. We expand to an $11 \times 11 \times 9$ grid
($N=100$, two communities, 100 ensembles per cell across two scenarios =
**217,800 simulations**) and report the *dominance gap*
$\Delta = P(\text{S1}) - P(\text{S2})$ as a single-number measure of how cleanly
the simple and complex regimes separate.

```bash
cd beliefnet_v5_extension
bash setup.sh
bash smoke_test.sh                      # 3×3×3 grid, ~1 min on a laptop
sbatch submit_phase_diagram.slurm       # full sweep on a SLURM cluster
                                        # (~3 hr / 16 cores)
jupyter notebook phase_diagram_explorer.ipynb   # interactive figure regen
```

**Produces:** the phase-diagram figures used in the writeup (the corresponding
PNGs are also pre-rendered in `figures_v2/`).

**Key findings:**
- The dominance gap peaks on the line $\alpha = \beta$ — a ridge of maximum
  discriminability between the two contagion regimes.
- Stronger community structure narrows the discriminable band but does not move
  the ridge.
- The ratio $\alpha / \beta$ is the natural control variable, not $\alpha$ or
  $\beta$ separately.
- A "rigid" regime emerges at low $\alpha$, high $\beta$ where networks lock
  into the stable basin opposite the zealots.

---

## `figures_v2/`

Pre-rendered PNGs of every figure used in the project writeup. Useful if you
want to see the results without running the full HPC sweep.

| File | Produced by | Description |
|------|-------------|-------------|
| `fig2c_reproduction_final.png` | Step 1 (v3) | Reproduction of Aiyappa Fig 2C |
| `fig1_regimes_network.png` | Step 2 (v5) | Three qualitative regimes on SBM |
| `fig2_ratio_sweep.png` | Step 2 (v5) | Dominance gap as a function of $\alpha/\beta$ |
| `fig3_heatmaps_alphabeta.png` | Step 2 (v5) | $(\alpha, \beta)$ phase diagram |
| `fig4_disc_area_vs_Q.png` | Step 2 (v5) | Modularity narrows the discriminable region |
| `figS1_state_evolution.png` | Step 2 (v5) | Belief-state composition over time per regime |
| `aiyappa_fig2_main.png` | (paper) | Reference image of the original Fig 2 for visual comparison |

---

## Quickstart for someone new (no HPC, just verify the code runs)

```bash
git clone <this-repo-url> network-share
cd network-share

# Smoke-test the reproduction (~5 sec)
cd beliefnet_v3 && bash setup.sh && bash smoke_test.sh && cd ..

# Smoke-test the phase-diagram extension (~1 min)
cd beliefnet_v5_extension && bash setup.sh && bash smoke_test.sh && cd ..
```

If both smoke tests print success, the code is working. The full HPC runs are
optional and produce identical figures with tighter error bars.

---

## Compute summary

| Step | Wall time (full run) | Hardware |
|------|----------------------|----------|
| `beliefnet_v3` Fig 2C | ~3 hr | SLURM cluster, 8 cores |
| `beliefnet_v5_extension` phase diagram | ~3 hr | SLURM cluster, 16 cores |
| Smoke tests | ~1 min each | Laptop, 1 core |

All SLURM scripts target a `standard` partition with
`module load miniforge/24.11.3-py3.12` and fall back to a local Python
environment when `module` is unavailable. Replace the cluster details and
`<your-username>@<your-cluster>` placeholders inside each `README.md` with
your own values.

---

## Repository layout

```
network-share/
├── README.md                      # this file
├── LICENSE                        # MIT
├── .gitignore
├── requirements.txt               # numpy, networkx, scipy, matplotlib, jupyter
├── beliefnet_v3/                  # Step 1 — reproduction (produces Fig 2C)
├── beliefnet_v5_extension/        # Step 2 — phase-diagram extension (main contribution)
└── figures_v2/                    # pre-rendered figures used in the writeup
```

---

## Citation

If you use the phase-diagram code or figures, please cite the original Aiyappa et
al. paper:

```bibtex
@article{aiyappa2024beliefnet,
  author  = {Aiyappa, Rachith and Flammini, Alessandro and Ahn, Yong-Yeol},
  title   = {Emergence of simple and complex contagion dynamics from weighted belief networks},
  journal = {Science Advances},
  volume  = {10},
  number  = {15},
  pages   = {eadh4439},
  year    = {2024},
  doi     = {10.1126/sciadv.adh4439},
  url     = {https://doi.org/10.1126/sciadv.adh4439}
}
```

## Acknowledgments

Course: DS8104 Network Science, University of Virginia, Spring 2026.
HPC runs were performed on a UVA Tardis SLURM cluster.
