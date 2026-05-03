#!/usr/bin/env python3
"""
F2: Dominance gap as a function of α/β at three fixed total strengths.

Sweeps the ratio α/β at α+β ∈ {2, 3, 4} (constant total strength) using
linear interpolation on the existing phase_diagram_results.npz grid, then
plots:
  Left:  P(simple) and P(complex) curves
  Right: dominance gap Δ = P(simple) - P(complex)

This is the headline plot of the paper — it visualizes the discriminability
region as a 1D function of the ratio rather than a 2D heatmap.

Output: figures/fig2_ratio_sweep.{png,pdf}

Usage:
    python experiments/ratio_sweep.py
"""
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ_PATH = os.path.join(BASE, "results", "phase_diagram_results.npz")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TOTAL_STRENGTHS = [2.0, 3.0, 4.0]
COLORS = {2.0: "#1a1a1a", 3.0: "#5a5a5a", 4.0: "#9a9a9a"}
LINESTYLES = {2.0: "-", 3.0: "--", 4.0: ":"}


def main():
    if not os.path.exists(NPZ_PATH):
        sys.exit(f"ERROR: missing {NPZ_PATH}; run the sweep first.")
    data = np.load(NPZ_PATH)
    alphas, betas, mods = data["alphas"], data["betas"], data["mod_factors"]
    s1_grid, s2_grid = data["s1_grid"], data["s2_grid"]

    interp_s1 = RegularGridInterpolator((alphas, betas, mods), s1_grid,
                                        method="linear", bounds_error=False,
                                        fill_value=None)
    interp_s2 = RegularGridInterpolator((alphas, betas, mods), s2_grid,
                                        method="linear", bounds_error=False,
                                        fill_value=None)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for total in TOTAL_STRENGTHS:
        ratios = np.linspace(0.3, 3.0, 100)
        rs, s1s, s2s = [], [], []
        for r in ratios:
            a = total * r / (1 + r)
            b = total / (1 + r)
            if (a < alphas[0] or a > alphas[-1]
                    or b < betas[0] or b > betas[-1]):
                continue
            pts = np.array([[a, b, m] for m in mods])
            s1s.append(float(np.mean(interp_s1(pts))))
            s2s.append(float(np.mean(interp_s2(pts))))
            rs.append(r)
        rs = np.array(rs)
        s1s = np.array(s1s)
        s2s = np.array(s2s)

        axes[0].plot(rs, s1s, color="orangered", ls=LINESTYLES[total],
                     lw=2, alpha=0.9, label=f"P(simple), α+β={total:.0f}")
        axes[0].plot(rs, s2s, color="steelblue", ls=LINESTYLES[total],
                     lw=2, alpha=0.9, label=f"P(complex), α+β={total:.0f}")
        axes[1].plot(rs, s1s - s2s, color=COLORS[total],
                     ls="-", lw=2.2, label=f"α+β={total:.0f}")

    # Left panel cosmetic
    axes[0].axvline(1.0, color="gray", ls=":", alpha=0.5)
    axes[0].set_xlabel(r"$\alpha/\beta$ ratio", fontsize=12)
    axes[0].set_ylabel(r"$P(\text{flip})$", fontsize=12)
    axes[0].set_title("Flip probability vs. α/β", fontsize=12)
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(fontsize=8, frameon=False, ncol=1, loc="center right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right panel cosmetic — the headline
    axes[1].axhline(0, color="gray", ls=":", alpha=0.5)
    axes[1].axvline(1.0, color="gray", ls=":", alpha=0.5)
    aiyappa_ratio = 1.5
    axes[1].axvline(aiyappa_ratio, color="red", ls="--", alpha=0.5)
    axes[1].annotate("Aiyappa\n(1.5, 1.0)", xy=(aiyappa_ratio, 0.05),
                     xytext=(aiyappa_ratio + 0.15, 0.18), fontsize=9,
                     color="red", arrowprops=dict(arrowstyle="->", color="red", alpha=0.6))
    axes[1].set_xlabel(r"$\alpha/\beta$ ratio", fontsize=12)
    axes[1].set_ylabel(r"Dominance gap $\Delta = P(\text{simple}) - P(\text{complex})$",
                       fontsize=11)
    axes[1].set_title("Dominance gap vs. α/β", fontsize=12)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(fontsize=10, frameon=False, loc="upper right")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.suptitle("F2. The discriminability region in α/β space (modularity-averaged)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"fig2_ratio_sweep.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  ✓ wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
