#!/usr/bin/env python3
"""
Generate F1 (network visualization at three regimes) and S1 (state evolution)
for the CCS paper.

Three regime points are drawn from the discriminability framing:
  - Discriminable (α=1.5, β=1.0)  — Aiyappa's choice; simple succeeds, complex fails.
  - Collapsing  (α=3.0, β=0.5)    — α/β >> 1; simple/complex both flip.
  - Rigid       (α=0.5, β=3.0)    — β dominates; nothing flips.

Output: figures/fig1_regimes_network.{png,pdf} + figures/figS1_state_evolution.{png,pdf}

Usage:
    python experiments/regime_demo.py
"""
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from core.social_network import SocialNetwork

FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

REGIMES = [
    dict(alpha=1.5, beta=1.0, mod=3.0,
         label="Discriminable\n(α=1.5, β=1.0)", scenario="simple"),
    dict(alpha=3.0, beta=0.5, mod=3.0,
         label="Collapsing\n(α=3.0, β=0.5)", scenario="simple"),
    dict(alpha=0.5, beta=3.0, mod=3.0,
         label="Rigid\n(α=0.5, β=3.0)", scenario="simple"),
]

P_BASE = 0.15
COLOR_MAP = {
    "stableplus":    "#2196F3",
    "stableminus":   "#FF9800",
    "unstableplus":  "#4CAF50",
    "unstableminus": "#f44336",
}


def run_one(alpha, beta, mod, scenario="simple", seed=42):
    """Run a single SBM trial and record state composition over time."""
    p_in = min(P_BASE * mod, 0.95)
    p_out = max(P_BASE / mod, 0.01)
    if scenario == "simple":
        seed_kind, target = "unstable", "stableplus"
    else:
        seed_kind, target = "stableplus", "stableminus"
    rng = np.random.default_rng(seed)
    sn, communities = SocialNetwork.make_sbm(
        n_nodes=100, n_communities=2, p_in=p_in, p_out=p_out,
        seed_kind=seed_kind, zealot_fraction=0.3,
        alpha=alpha, beta=beta, sigma=0.2, rng=rng,
    )
    n_edges = sn.graph.number_of_edges()
    T = max(2 * n_edges, 200)
    snap_int = max(T // 20, 1)
    non_zealots = [nid for nid, ag in sn.agents.items() if not ag.zealot]

    time_pts = [0]
    fracs = {k: [] for k in COLOR_MAP}

    def record():
        labels = [sn.agents[nid].stability_label() for nid in non_zealots]
        n = len(labels)
        for k in COLOR_MAP:
            fracs[k].append(labels.count(k) / n)

    record()
    for t in range(1, T + 1):
        sn.step()
        if t % snap_int == 0 or t == T:
            time_pts.append(t)
            record()

    flipped, total = sn.count_flipped(target)
    return dict(
        sn=sn, communities=communities,
        time_pts=time_pts, fracs=fracs,
        flip_frac=(flipped / total if total > 0 else 0.0),
        T=T, alpha=alpha, beta=beta, mod=mod,
    )


def make_fig1(results, regimes, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, r, info in zip(axes, regimes, results):
        pos = nx.spring_layout(info["sn"].graph, seed=42, k=0.3)
        node_colors, node_sizes = [], []
        for nid in info["sn"].graph.nodes():
            lbl = info["sn"].agents[nid].stability_label()
            node_colors.append(COLOR_MAP.get(lbl, "gray"))
            node_sizes.append(120 if info["sn"].agents[nid].zealot else 40)
        nx.draw_networkx_edges(info["sn"].graph, pos, ax=ax,
                               alpha=0.08, width=0.5)
        nx.draw_networkx_nodes(info["sn"].graph, pos, ax=ax,
                               node_color=node_colors, node_size=node_sizes,
                               edgecolors="black", linewidths=0.3)
        ax.set_title(f"{r['label']}\nFinal flip: {info['flip_frac']:.0%}",
                     fontsize=11)
        ax.axis("off")
    legend_handles = [Patch(facecolor=c, label=k) for k, c in COLOR_MAP.items()]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    plt.suptitle("F1. Three regimes of weighted-belief contagion on SBM "
                 "(N=100, zealots=30%, mod=3)", fontsize=13, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig1_regimes_network.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  ✓ wrote {path}")
    plt.close(fig)


def make_figS1(results, regimes, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, r, info in zip(axes, regimes, results):
        ax.stackplot(
            info["time_pts"],
            info["fracs"]["stableplus"], info["fracs"]["stableminus"],
            info["fracs"]["unstableplus"], info["fracs"]["unstableminus"],
            labels=["stable+", "stable−", "unstable+", "unstable−"],
            colors=[COLOR_MAP[k] for k in
                    ("stableplus", "stableminus", "unstableplus", "unstableminus")],
            alpha=0.85,
        )
        ax.set_xlabel("Time step", fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title(r["label"], fontsize=11)
    axes[0].set_ylabel("Fraction of non-zealots", fontsize=11)
    axes[-1].legend(loc="center right", fontsize=9)
    plt.suptitle("S1. Belief-state composition over time across three regimes",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"figS1_state_evolution.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  ✓ wrote {path}")
    plt.close(fig)


def main():
    print("Running three-regime demo simulations…")
    results = [run_one(r["alpha"], r["beta"], r["mod"], r["scenario"])
               for r in REGIMES]
    for r, info in zip(REGIMES, results):
        print(f"  {r['label'].splitlines()[0]:>14s}: "
              f"final flip = {info['flip_frac']:.1%}, T = {info['T']}")
    print(f"\nWriting figures to {FIG_DIR}/")
    make_fig1(results, REGIMES, FIG_DIR)
    make_figS1(results, REGIMES, FIG_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
