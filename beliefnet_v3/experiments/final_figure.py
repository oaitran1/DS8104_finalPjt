#!/usr/bin/env python3
"""Generate final publication-quality Figure 2C reproduction.

Runs the star-graph experiment with many ensembles split into repeats,
computes mean and standard error over repeats, then draws the curves
with shaded confidence bands. Saves PNG to both the experiments folder
and the documentation folder.
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from core.social_network import SocialNetwork

# Paper parameters
N: int = 40
ALPHA: float = 1.5
BETA: float = 1.0
SIGMA: float = 0.2
T: int = 2 * N
N_REPEATS: int = 10
N_TRIALS_PER_REPEAT: int = 500
N_FRACTIONS: int = N
N_CORES: int = 8


HubKind = Literal["unstable", "stableplus"]


def worker(args: tuple[HubKind, float, int]) -> str:
    hub_kind, fraction, seed = args

    # Re-import for subprocess
    import sys as _sys
    import numpy as _np
    if BASE not in _sys.path:
        _sys.path.insert(0, BASE)
    from core.social_network import SocialNetwork as _SN

    rng = _np.random.default_rng(seed)
    sn = _SN.make_star(N, hub_kind, fraction, alpha=ALPHA, beta=BETA, sigma=SIGMA, rng=rng)
    labels = sn.run_tracking_hub(T)
    return labels[-1]


def run_scenario(hub_kind: HubKind, target: str, fractions: np.ndarray) -> np.ndarray:
    """Return array of shape (n_repeats, n_fractions) of flip probabilities."""
    jobs: list[tuple[HubKind, float, int]] = []
    for rep in range(N_REPEATS):
        for fi, f in enumerate(fractions):
            for t in range(N_TRIALS_PER_REPEAT):
                seed = (rep * 10_000_000) + (fi * 100_000) + t
                jobs.append((hub_kind, float(f), seed))

    print(f"  {hub_kind}: {len(jobs):,} trials on {N_CORES} cores")
    t0 = time.time()
    with Pool(processes=N_CORES) as pool:
        results = pool.map(worker, jobs, chunksize=200)
    print(f"    done in {time.time() - t0:.1f}s")

    arr = np.array(results).reshape(N_REPEATS, len(fractions), N_TRIALS_PER_REPEAT)
    probs = (arr == target).mean(axis=2)  # (n_repeats, n_fractions)
    return probs


def main() -> None:
    fractions = np.array([i / N for i in range(N_FRACTIONS)])

    print("Final Figure 2C reproduction")
    print(f"  N={N}, alpha={ALPHA}, beta={BETA}, sigma={SIGMA}, T={T}")
    print(f"  repeats={N_REPEATS}, trials/repeat={N_TRIALS_PER_REPEAT}")
    print(f"  total trials per scenario = {N_REPEATS * N_TRIALS_PER_REPEAT * len(fractions):,}")
    print()

    s1_probs = run_scenario("unstable", "stableplus", fractions)
    s2_probs = run_scenario("stableplus", "stableminus", fractions)

    s1_mean = s1_probs.mean(axis=0)
    s1_sem = s1_probs.std(axis=0, ddof=1) / np.sqrt(N_REPEATS)
    s2_mean = s2_probs.mean(axis=0)
    s2_sem = s2_probs.std(axis=0, ddof=1) / np.sqrt(N_REPEATS)

    # Save
    out_npz = os.path.join(BASE, "experiments", "final_results.npz")
    np.savez(
        out_npz,
        fractions=fractions,
        s1_mean=s1_mean,
        s1_sem=s1_sem,
        s2_mean=s2_mean,
        s2_sem=s2_sem,
        N=N, alpha=ALPHA, beta=BETA, sigma=SIGMA, T=T,
        n_repeats=N_REPEATS, n_trials=N_TRIALS_PER_REPEAT,
    )
    print(f"\nSaved {out_npz}")

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(fractions, s1_mean, color="#ff8c1a", marker="o", markersize=5,
            linewidth=2.2, label="Simple contagion (unstable hub)")
    ax.fill_between(fractions, s1_mean - 1.96 * s1_sem, s1_mean + 1.96 * s1_sem,
                    color="#ff8c1a", alpha=0.22)
    ax.plot(fractions, s2_mean, color="#2e6fb6", marker="s", markersize=5,
            linewidth=2.2, label="Complex contagion (stable hub)")
    ax.fill_between(fractions, s2_mean - 1.96 * s2_sem, s2_mean + 1.96 * s2_sem,
                    color="#2e6fb6", alpha=0.22)

    ax.set_xlabel("Initial fraction of adopted neighbors", fontsize=13)
    ax.set_ylabel("Probability of hub flipping", fontsize=13)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_title(
        f"Reproduction of Figure 2C  (N={N}, T={T}, "
        f"{N_REPEATS}×{N_TRIALS_PER_REPEAT} trials, 95% CI)",
        fontsize=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle=":")
    plt.tight_layout()

    out_png_1 = os.path.join(BASE, "experiments", "fig2c_final.png")
    plt.savefig(out_png_1, dpi=220, bbox_inches="tight")

    out_png_2 = os.path.join(
        os.path.dirname(BASE), "documentation", "fig2c_reproduction_final.png"
    )
    plt.savefig(out_png_2, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"Saved {out_png_1}")
    print(f"Saved {out_png_2}")


if __name__ == "__main__":
    main()
