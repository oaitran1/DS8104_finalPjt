#!/usr/bin/env python3
"""
F4: Discriminability-region area as a function of modularity.

For each modularity factor Q in the sweep, count the fraction of (α, β)
cells where |Δ(α, β; Q)| ≥ τ for τ ∈ {0.1, 0.2, 0.3}. Plot the resulting
three monotone curves vs Q.

Headline claim demonstrated: the qualitative shape of the discriminability
region is preserved across modularity (all three curves trend monotonically),
while modularity tunes the *width* (curves shift up or down at fixed τ).

Output: figures/fig4_disc_area_vs_Q.{png,pdf}

Usage:
    python experiments/disc_area.py
"""
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ_PATH = os.path.join(BASE, "results", "phase_diagram_results.npz")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

THRESHOLDS = [0.1, 0.2, 0.3]
COLORS = {0.1: "#fdae61", 0.2: "#d7191c", 0.3: "#7b3294"}


def main():
    if not os.path.exists(NPZ_PATH):
        sys.exit(f"ERROR: missing {NPZ_PATH}; run the sweep first.")
    data = np.load(NPZ_PATH)
    alphas, betas, mods = data["alphas"], data["betas"], data["mod_factors"]
    s1_grid, s2_grid = data["s1_grid"], data["s2_grid"]
    diff = s1_grid - s2_grid           # shape (Nα, Nβ, Nmod)
    n_cells = diff.shape[0] * diff.shape[1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # Left: area fraction vs Q for each threshold
    for tau in THRESHOLDS:
        frac = (np.abs(diff) >= tau).reshape(-1, diff.shape[2]).mean(axis=0)
        axes[0].plot(mods, 100 * frac, marker="o", lw=2.2,
                     color=COLORS[tau], label=fr"$\tau = {tau}$")
    axes[0].set_xlabel(r"Modularity factor $Q$", fontsize=12)
    axes[0].set_ylabel(r"% of (α, β) cells with $|\Delta| \geq \tau$", fontsize=12)
    axes[0].set_title("Discriminability-region area vs. modularity", fontsize=12)
    axes[0].set_ylim(0, 100)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=10, frameon=False, loc="lower right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: same boundary contour at three Q levels, in (α, β) plane
    Q_lo, Q_mid, Q_hi = 0, len(mods) // 2, len(mods) - 1
    cs = {Q_lo: ("#92c5de", "Q=1.0 (ER-like)"),
          Q_mid: ("#9a9a9a", f"Q={mods[Q_mid]:.1f}"),
          Q_hi: ("#0571b0", f"Q={mods[Q_hi]:.1f}")}
    for qi, (color, lab) in cs.items():
        d_slice = np.abs(diff[:, :, qi])
        axes[1].contour(d_slice.T, levels=[0.3],
                        colors=[color], linewidths=2.0,
                        extent=[alphas[0], alphas[-1], betas[0], betas[-1]],
                        origin="lower")
        # dummy line for legend
        axes[1].plot([], [], color=color, lw=2.0, label=lab)
    axes[1].plot([alphas[0], alphas[-1]], [alphas[0], alphas[-1]],
                 "k--", alpha=0.5, lw=1.4, label=r"$\alpha = \beta$")
    axes[1].plot(1.5, 1.0, marker="*", markersize=16,
                 markerfacecolor="yellow", markeredgecolor="red",
                 markeredgewidth=1.5, label="Aiyappa (1.5, 1.0)")
    axes[1].set_xlabel(r"$\alpha$ (social influence)", fontsize=12)
    axes[1].set_ylabel(r"$\beta$ (cognitive consistency)", fontsize=12)
    axes[1].set_title(r"$|\Delta| = 0.3$ contour at three Q values", fontsize=12)
    axes[1].set_xlim(alphas[0], alphas[-1])
    axes[1].set_ylim(betas[0], betas[-1])
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9, frameon=False, loc="upper right")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.suptitle("F4. Modularity tunes the discriminability region width "
                 "without changing its α=β lower bound",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"fig4_disc_area_vs_Q.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  ✓ wrote {path}")
    plt.close(fig)

    # Print a summary table that goes into §4.4 of the paper
    print("\nSummary table for §4.4 (% of cells with |Δ| ≥ τ):")
    print(f"{'Q':>5}  " + "  ".join(f"τ={t}".rjust(8) for t in THRESHOLDS))
    for qi, q in enumerate(mods):
        row = [100 * float((np.abs(diff[:, :, qi]) >= t).mean()) for t in THRESHOLDS]
        print(f"{q:>5.2f}  " + "  ".join(f"{v:7.1f}%" for v in row))


if __name__ == "__main__":
    main()
