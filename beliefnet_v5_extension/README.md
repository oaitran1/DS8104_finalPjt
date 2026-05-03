# beliefnet_v5_extension — Phase-Diagram Extension of Aiyappa et al. (2024)

DS8104 Network Science class project. Joint $(\alpha, \beta, Q)$ phase-diagram
sweep on stochastic block-model networks, extending the modularity analysis in
Figure 5 of the source paper.

## Contribution claim

> On community-structured networks, the operational distinguishability of simple- and complex-contagion regimes in the weighted-belief contagion model of Aiyappa et al. (2024) is confined to a bounded **discriminability region** of cognitive parameter space. The region is lower-bounded by the α = β diagonal; modularity tunes its extent without altering its qualitative shape. The original paper's chosen parameters (α = 1.5, β = 1.0) sit just inside this region, on its rising edge. Curves of constant α + β collapse the dominance gap onto a one-parameter (ratio-only) description in the moderate-noise regime, identifying the parameter subspace in which empirical calibration of the model on persuasion data is decidable.

## What this project does

The original paper (Figure 5) shows that **modularity** affects whether simple or complex
contagion emerges on community-structured networks, but only at **fixed** parameter values
(α=1.5, β=1.0, σ=0.2).

This extension asks: **Across the (α, β) cognitive parameter plane on community-structured networks, where is the simple- vs. complex-contagion regime distinction operationally measurable, and where does it collapse?**

We sweep a 3D grid of (α, β, modularity) on Stochastic Block Model networks (11 × 11 × 9 cells, 100 ensembles each, two scenarios) and characterize the discriminability region — the bounded subspace where the model's central qualitative claim is empirically decidable.

## Key differences from Figure 5

| Aspect | Paper (Fig. 5) | This Extension |
|--------|---------------|----------------|
| Parameters swept | modularity only | α × β × modularity |
| α, β | fixed at 1.5, 1.0 | swept 0.5–3.0 |
| Output | 1D curve | 2D/3D heatmaps |
| Network | SBM (Julia) | SBM (Python, networkx) |
| Question answered | "does modularity matter?" | "where in parameter space does each contagion type dominate?" |

## Quickstart

```bash
bash setup.sh
bash smoke_test.sh
```

Quick local run (small grid):
```bash
source .venv/bin/activate
python experiments/sbm_phase_diagram.py --cores 4 --ensembles 20 --n-alpha 5 --n-beta 5 --n-mod 5
```

## HPC (Tardis)

```bash
scp -r beliefnet_v5_extension <your-username>@<your-cluster>:/path/to/project/
ssh <your-username>@<your-cluster>
cd /path/to/project/beliefnet_v5_extension
bash setup.sh
bash smoke_test.sh
ENSEMBLES=100 sbatch submit_phase_diagram.slurm
```

## Expected runtime

| Grid | Ensembles | Cores | ~Time |
|------|-----------|-------|-------|
| 3×3×3 | 2 | 1 | ~1 min (smoke test) |
| 5×5×5 | 20 | 4 | ~15 min |
| 11×11×9 | 50 | 8 | ~3 hr |
| 11×11×9 | 100 | 16 | ~3 hr |

## Outputs

- `results/phase_diagram_results.npz` — 3D grids for simple & complex contagion
- `results/phase_diagram_alpha_beta.png` — α vs β heatmap (averaged over modularity)
- `results/phase_diagram_alpha_mod.png` — α vs modularity (at fixed β=1.0)
