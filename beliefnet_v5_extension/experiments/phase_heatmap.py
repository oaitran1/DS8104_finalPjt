#!/usr/bin/env python3
"""
F3: Modularity-averaged (α, β) phase diagrams.

Three panels:
  Left:   P(simple)  in scenario S1
  Middle: P(complex) in scenario S2
  Right:  Dominance gap Δ = P(simple) − P(complex), with α=β diagonal and
          Aiyappa's (1.5, 1.0) point annotated. The bounded sub-region of
          high |Δ| is the discriminability region.

Output: figures/fig3_heatmaps_alphabeta.{png,pdf}

Usage:
    python experiments/phase_heatmap.py
"""
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ_PATH = os.path.join(BASE, "results", "phase_diagram_results.npz")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    if not os.path.exists(NPZ_PATH):
        sys.exit(f"ERROR: missing {NPZ_PATH}; run the sweep first.")
    data = np.load(NPZ_PATH)
    alphas, betas = data["alphas"], data["betas"]
    s1_grid, s2_grid = data["s1_grid"], data["s2_grid"]
    n_nodes = int(data["n_nodes"])
    zealot_frac = float(data["zealot_fraction"])

    # Average over modularity
    s1_ab = s1_grid.mean(axis=2)
    s2_ab = s2_grid.mean(axis=2)
    diff = s1_ab - s2_ab

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    extent = [betas[0], betas[-1], alphas[0], alphas[-1]]

    # Panel 1: P(simple)
    im1 = axes[0].imshow(s1_ab, origin="lower", aspect="auto",
                         extent=extent, cmap="YlOrRd", vmin=0, vmax=1)
    axes[0].plot([alphas[0], alphas[-1]], [alphas[0], alphas[-1]],
                 "w--", alpha=0.7, lw=1.8, label=r"$\alpha = \beta$")
    axes[0].set_xlabel(r"$\beta$ (cognitive consistency)", fontsize=12)
    axes[0].set_ylabel(r"$\alpha$ (social influence)", fontsize=12)
    axes[0].set_title("P(simple): scenario S1\n(coherent zealots)", fontsize=12)
    axes[0].legend(fontsize=9, loc="upper left")
    plt.colorbar(im1, ax=axes[0], shrink=0.85)

    # Panel 2: P(complex)
    im2 = axes[1].imshow(s2_ab, origin="lower", aspect="auto",
                         extent=extent, cmap="YlGnBu", vmin=0, vmax=1)
    axes[1].plot([alphas[0], alphas[-1]], [alphas[0], alphas[-1]],
                 "w--", alpha=0.7, lw=1.8, label=r"$\alpha = \beta$")
    axes[1].set_xlabel(r"$\beta$ (cognitive consistency)", fontsize=12)
    axes[1].set_ylabel(r"$\alpha$ (social influence)", fontsize=12)
    axes[1].set_title("P(complex): scenario S2\n(incoherent zealots)", fontsize=12)
    axes[1].legend(fontsize=9, loc="upper left")
    plt.colorbar(im2, ax=axes[1], shrink=0.85)

    # Panel 3: Dominance gap with Aiyappa point
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    im3 = axes[2].imshow(diff, origin="lower", aspect="auto",
                         extent=extent, cmap="RdBu", norm=norm)
    axes[2].plot([alphas[0], alphas[-1]], [alphas[0], alphas[-1]],
                 "k--", alpha=0.6, lw=1.8, label=r"$\alpha = \beta$ (lower bound)")
    axes[2].plot(1.0, 1.5, marker="*", markersize=18,
                 markerfacecolor="yellow", markeredgecolor="red",
                 markeredgewidth=1.5, label="Aiyappa (β=1.0, α=1.5)")
    # Highlight discriminability region (|Δ|>0.3) with contour
    axes[2].contour(diff, levels=[0.3], colors=["red"], linewidths=1.5,
                    extent=extent, origin="lower")
    axes[2].set_xlabel(r"$\beta$ (cognitive consistency)", fontsize=12)
    axes[2].set_ylabel(r"$\alpha$ (social influence)", fontsize=12)
    axes[2].set_title("Dominance gap Δ = P(s) − P(c)\n(red contour: |Δ|=0.3)",
                      fontsize=12)
    axes[2].legend(fontsize=9, loc="upper left")
    plt.colorbar(im3, ax=axes[2], shrink=0.85)

    plt.suptitle(
        f"F3. (α, β) phase diagram on SBM (N={n_nodes}, zealots={zealot_frac:.0%}, "
        f"averaged over Q∈[1,5])", fontsize=13, y=1.03,
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"fig3_heatmaps_alphabeta.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  ✓ wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
