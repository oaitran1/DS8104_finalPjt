#!/usr/bin/env python3
"""
Star graph experiment — v3, matching original paper's code exactly.

Key differences from v1/v2:
  - Edge-based sampling (pick random edge, flip coin for direction)
  - T = 2*N steps per trial (not 50,000)
  - Tracks hub stability label over time
  - Many ensembles to get smooth curves

Usage:
    python experiments/star_graph.py
    python experiments/star_graph.py --ensembles 500 --cores 8
"""
import sys, os, time, argparse
import numpy as np
from multiprocessing import Pool

# Path setup
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from core.social_network import SocialNetwork


# ── Parameters (matching paper exactly) ──────────────────────────────
N     = 40
ALPHA = 1.5
BETA  = 1.0
SIGMA = 0.2
T     = 2 * N   # 80 steps — matching original


def worker(args):
    """Run one trial: build star, run T steps, return final hub stability."""
    hub_kind, zealot_fraction, seed = args

    import sys, numpy as np
    _base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _base not in sys.path:
        sys.path.insert(0, _base)
    from core.social_network import SocialNetwork

    rng = np.random.default_rng(seed)

    sn = SocialNetwork.make_star(
        N, hub_kind, zealot_fraction,
        alpha=ALPHA, beta=BETA, sigma=SIGMA, rng=rng
    )

    # Run and track hub stability at every step
    labels = sn.run_tracking_hub(T)

    # Return final stability label
    return labels[-1]


def run_experiment(hub_kind, target_label, fractions, n_ensembles, n_cores):
    """
    For each fraction, run n_ensembles trials.
    Count how many times the hub's final state matches target_label.
    Returns flip probability for each fraction.
    """
    jobs = []
    for fi, frac in enumerate(fractions):
        for ens in range(n_ensembles):
            seed = fi * 100_000 + ens
            jobs.append((hub_kind, frac, seed))

    total = len(jobs)
    print(f"  {hub_kind} hub: {total} simulations on {n_cores} cores")

    t0 = time.time()
    with Pool(processes=n_cores) as pool:
        results = pool.map(worker, jobs, chunksize=50)
    elapsed = time.time() - t0

    # Reshape: [n_fractions, n_ensembles]
    results = np.array(results).reshape(len(fractions), n_ensembles)

    # For each fraction, compute the probability the hub ended in target_label
    flip_probs = []
    for fi in range(len(fractions)):
        count = sum(1 for r in results[fi] if r == target_label)
        flip_probs.append(count / n_ensembles)

    flip_probs = np.array(flip_probs)
    print(f"  Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    return flip_probs


def main():
    parser = argparse.ArgumentParser(description="Star graph experiment v3 (matching original)")
    parser.add_argument("--cores",     type=int, default=8,   help="Number of parallel processes")
    parser.add_argument("--ensembles", type=int, default=500, help="Number of trials per fraction")
    parser.add_argument("--outdir",    type=str, default=None, help="Output directory")
    args = parser.parse_args()

    outdir = args.outdir or os.path.join(BASE, "experiments")

    # Fractions: 0/N, 1/N, 2/N, ..., (N-1)/N  (matching original)
    fractions = np.array([i / N for i in range(N)])

    print("=" * 60)
    print("Star Graph Experiment v3 — Matching Original Code")
    print("=" * 60)
    print(f"N={N}, alpha={ALPHA}, beta={BETA}, sigma={SIGMA}, T={T}")
    print(f"ensembles={args.ensembles}, fractions={len(fractions)}")
    print(f"cores={args.cores}")
    print()

    t_start = time.time()

    # Scenario 1: Simple contagion (unstable hub -> stable zealots)
    # Hub starts unstable, flips to stableplus = simple contagion
    print("Scenario 1: Simple contagion (unstable hub)...")
    s1_probs = run_experiment('unstable', 'stableplus', fractions, args.ensembles, args.cores)

    # Scenario 2: Complex contagion (stableplus hub -> stableminus zealots)
    # Hub starts stableplus, flips to stableminus = complex contagion
    print("Scenario 2: Complex contagion (stableplus hub)...")
    s2_probs = run_experiment('stableplus', 'stableminus', fractions, args.ensembles, args.cores)

    total_time = time.time() - t_start

    # Save results
    outfile = os.path.join(outdir, "star_graph_v3_results.npz")
    np.savez(outfile,
             fractions=fractions,
             s1_probs=s1_probs,
             s2_probs=s2_probs,
             N=N, alpha=ALPHA, beta=BETA, sigma=SIGMA, T=T,
             ensembles=args.ensembles)

    print()
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Saved to:   {outfile}")
    print()
    print("S1 probs:", np.round(s1_probs, 3))
    print("S2 probs:", np.round(s2_probs, 3))
    print("=" * 60)

    # ── Plot ──────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fractions, s1_probs,
                color="orange", marker="o", markersize=4,
                linewidth=2, label="Simple contagion (unstable hub)")
        ax.plot(fractions, s2_probs,
                color="steelblue", marker="s", markersize=4,
                linewidth=2, label="Complex contagion (stable+ hub)")
        ax.set_xlabel("Fraction of zealots", fontsize=13)
        ax.set_ylabel("Probability of hub flipping", fontsize=13)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False, fontsize=11)
        ax.set_title("Figure 2C Reproduction (v3 — matching original code)", fontsize=13)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        figpath = os.path.join(outdir, "fig2c_v3.png")
        plt.savefig(figpath, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Plot saved: {figpath}")
    except ImportError:
        print("matplotlib not available — skipping plot")


if __name__ == "__main__":
    main()
