#!/usr/bin/env python3
"""
Extension Experiment: Phase diagram of contagion type on SBM networks.

Sweeps (alpha/beta ratio) × (modularity) to produce a 2D heatmap showing
where simple vs complex contagion dominates. This goes BEYOND Figure 5 of
the original paper, which only swept modularity at fixed alpha=1.5, beta=1.0.

The paper never explores how the balance between social influence (alpha) and
cognitive consistency (beta) interacts with network structure to determine
contagion type. This experiment fills that gap.

Output:
  - phase_diagram_simple.npz / phase_diagram_complex.npz
  - phase_diagram.png (2-panel heatmap)

Usage:
    python experiments/sbm_phase_diagram.py
    python experiments/sbm_phase_diagram.py --cores 8 --ensembles 100
    python experiments/sbm_phase_diagram.py --cores 16 --ensembles 200 --outdir results/
"""
import sys, os, time, argparse
import numpy as np
from multiprocessing import Pool

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)


# ── Fixed parameters ─────────────────────────────────────────────────
N_NODES       = 100        # Total nodes in SBM
N_COMMUNITIES = 2          # Two communities
ZEALOT_FRAC   = 0.3        # 30% zealots (enough to see effect)
SIGMA         = 0.2        # Noise (matching paper)

# ── Sweep grid ───────────────────────────────────────────────────────
# Alpha values: social influence strength
ALPHAS = np.linspace(0.5, 3.0, 11)   # 11 points

# Beta values: cognitive consistency strength
BETAS  = np.linspace(0.5, 3.0, 11)   # 11 points

# Modularity via p_in / p_out ratio
# Higher p_in/p_out → more modular
# We parameterize by modularity index: p_in = base * Q_factor, p_out = base / Q_factor
# so that average degree stays roughly constant
P_BASE = 0.15  # baseline edge probability
MODULARITY_FACTORS = np.linspace(1.0, 5.0, 9)  # 1.0 = random graph, 5.0 = very modular


def compute_modularity(G, communities):
    """Compute Newman modularity Q for a partition."""
    try:
        partition = []
        for comm in communities:
            partition.append(comm)
        return nx.algorithms.community.modularity(G, partition)
    except:
        return 0.0


def worker_single(args):
    """Run one trial on SBM, return fraction of non-zealots that flipped."""
    alpha, beta, p_in, p_out, seed_kind, target_label, seed = args

    import sys, os, numpy as np
    _base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _base not in sys.path:
        sys.path.insert(0, _base)
    from core.social_network import SocialNetwork

    rng = np.random.default_rng(seed)

    sn, communities = SocialNetwork.make_sbm(
        n_nodes=N_NODES,
        n_communities=N_COMMUNITIES,
        p_in=p_in,
        p_out=p_out,
        seed_kind=seed_kind,
        zealot_fraction=ZEALOT_FRAC,
        zealot_placement='uniform',
        alpha=alpha,
        beta=beta,
        sigma=SIGMA,
        rng=rng,
    )

    # Time steps: 2 * number of edges (analogous to 2*N for star graph)
    n_edges = sn.graph.number_of_edges()
    T = max(2 * n_edges, 200)  # at least 200 steps

    sn.run(T)

    # Measure: fraction of non-zealots in target state
    flipped, total = sn.count_flipped(target_label)
    return flipped / total if total > 0 else 0.0


def run_phase_sweep(seed_kind, target_label, alpha_values, beta_values,
                    mod_factors, n_ensembles, n_cores):
    """
    For each (alpha, beta, modularity) triple, run n_ensembles trials.
    Returns 3D array: shape (len(alphas), len(betas), len(mod_factors))
    """
    # Build all jobs
    jobs = []
    grid_shape = (len(alpha_values), len(beta_values), len(mod_factors))
    total_cells = np.prod(grid_shape)

    for ai, alpha in enumerate(alpha_values):
        for bi, beta_ in enumerate(beta_values):
            for mi, mf in enumerate(mod_factors):
                p_in = min(P_BASE * mf, 0.95)
                p_out = max(P_BASE / mf, 0.01)
                for ens in range(n_ensembles):
                    seed = ai * 10_000_000 + bi * 100_000 + mi * 1000 + ens
                    jobs.append((alpha, beta_, p_in, p_out, seed_kind, target_label, seed))

    total = len(jobs)
    print(f"  {seed_kind} → {target_label}: {total} simulations "
          f"({total_cells} cells × {n_ensembles} ens) on {n_cores} cores")

    t0 = time.time()
    with Pool(processes=n_cores) as pool:
        results = pool.map(worker_single, jobs, chunksize=20)
    elapsed = time.time() - t0

    # Reshape into grid
    results = np.array(results)
    # Each cell has n_ensembles results, take the mean
    flip_grid = np.zeros(grid_shape)
    idx = 0
    for ai in range(len(alpha_values)):
        for bi in range(len(beta_values)):
            for mi in range(len(mod_factors)):
                cell_results = results[idx:idx + n_ensembles]
                flip_grid[ai, bi, mi] = np.mean(cell_results)
                idx += n_ensembles

    print(f"  Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    return flip_grid


def main():
    parser = argparse.ArgumentParser(description="SBM Phase Diagram Experiment")
    parser.add_argument("--cores",     type=int, default=4)
    parser.add_argument("--ensembles", type=int, default=50,
                        help="Ensembles per (alpha, beta, modularity) cell")
    parser.add_argument("--outdir",    type=str, default=None)
    # Allow smaller grids for quick testing
    parser.add_argument("--n-alpha",   type=int, default=11)
    parser.add_argument("--n-beta",    type=int, default=11)
    parser.add_argument("--n-mod",     type=int, default=9)
    args = parser.parse_args()

    outdir = args.outdir or os.path.join(BASE, "results")
    os.makedirs(outdir, exist_ok=True)

    alphas = np.linspace(0.5, 3.0, args.n_alpha)
    betas  = np.linspace(0.5, 3.0, args.n_beta)
    mod_factors = np.linspace(1.0, 5.0, args.n_mod)

    print("=" * 70)
    print("SBM Phase Diagram Experiment — Extension of Aiyappa et al. 2024")
    print("=" * 70)
    print(f"N_NODES={N_NODES}, N_COMMUNITIES={N_COMMUNITIES}, ZEALOT_FRAC={ZEALOT_FRAC}")
    print(f"SIGMA={SIGMA}, P_BASE={P_BASE}")
    print(f"Grid: {len(alphas)} alphas × {len(betas)} betas × {len(mod_factors)} modularity levels")
    print(f"Ensembles per cell: {args.ensembles}")
    print(f"Total simulations: {len(alphas) * len(betas) * len(mod_factors) * args.ensembles * 2}")
    print(f"Cores: {args.cores}")
    print()

    t_start = time.time()

    # Scenario 1: Simple contagion — unstable nodes, zealots push toward stableplus
    print("Scenario 1: Simple contagion (unstable → stableplus)...")
    s1_grid = run_phase_sweep(
        'unstable', 'stableplus',
        alphas, betas, mod_factors,
        args.ensembles, args.cores
    )

    # Scenario 2: Complex contagion — stableplus nodes, zealots push toward stableminus
    print("\nScenario 2: Complex contagion (stableplus → stableminus)...")
    s2_grid = run_phase_sweep(
        'stableplus', 'stableminus',
        alphas, betas, mod_factors,
        args.ensembles, args.cores
    )

    total_time = time.time() - t_start

    # Save results
    np.savez(os.path.join(outdir, "phase_diagram_results.npz"),
             alphas=alphas,
             betas=betas,
             mod_factors=mod_factors,
             s1_grid=s1_grid,
             s2_grid=s2_grid,
             n_nodes=N_NODES,
             n_communities=N_COMMUNITIES,
             zealot_fraction=ZEALOT_FRAC,
             sigma=SIGMA,
             p_base=P_BASE,
             ensembles=args.ensembles)

    print()
    print("=" * 70)
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Saved to: {outdir}/phase_diagram_results.npz")

    # ── Plotting ─────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm

        # For the 2D phase diagram, average over modularity to show alpha vs beta
        s1_ab = s1_grid.mean(axis=2)  # average across modularity levels
        s2_ab = s2_grid.mean(axis=2)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Panel 1: Simple contagion (alpha vs beta)
        im1 = axes[0].imshow(s1_ab, origin='lower', aspect='auto',
                             extent=[betas[0], betas[-1], alphas[0], alphas[-1]],
                             cmap='YlOrRd', vmin=0, vmax=1)
        axes[0].set_xlabel("β (cognitive consistency)", fontsize=12)
        axes[0].set_ylabel("α (social influence)", fontsize=12)
        axes[0].set_title("Simple Contagion\nP(flip to stableplus)", fontsize=13)
        plt.colorbar(im1, ax=axes[0], shrink=0.8)

        # Panel 2: Complex contagion (alpha vs beta)
        im2 = axes[1].imshow(s2_ab, origin='lower', aspect='auto',
                             extent=[betas[0], betas[-1], alphas[0], alphas[-1]],
                             cmap='YlGnBu', vmin=0, vmax=1)
        axes[1].set_xlabel("β (cognitive consistency)", fontsize=12)
        axes[1].set_ylabel("α (social influence)", fontsize=12)
        axes[1].set_title("Complex Contagion\nP(flip to stableminus)", fontsize=13)
        plt.colorbar(im2, ax=axes[1], shrink=0.8)

        # Panel 3: Difference (simple - complex) — where does one dominate?
        diff = s1_ab - s2_ab
        norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        im3 = axes[2].imshow(diff, origin='lower', aspect='auto',
                             extent=[betas[0], betas[-1], alphas[0], alphas[-1]],
                             cmap='RdBu', norm=norm)
        axes[2].set_xlabel("β (cognitive consistency)", fontsize=12)
        axes[2].set_ylabel("α (social influence)", fontsize=12)
        axes[2].set_title("Simple − Complex\n(red=simple wins, blue=complex wins)", fontsize=13)
        plt.colorbar(im3, ax=axes[2], shrink=0.8)

        plt.suptitle(f"Phase Diagram: Belief Dynamics on SBM (N={N_NODES}, zealots={ZEALOT_FRAC:.0%})",
                     fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "phase_diagram_alpha_beta.png"),
                    dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Plot saved: {outdir}/phase_diagram_alpha_beta.png")

        # Also plot modularity slices
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

        # For modularity plots: fix beta=1.0 (closest grid point), sweep alpha × modularity
        bi_fixed = np.argmin(np.abs(betas - 1.0))

        s1_am = s1_grid[:, bi_fixed, :]  # alpha × modularity
        s2_am = s2_grid[:, bi_fixed, :]

        im4 = axes2[0].imshow(s1_am, origin='lower', aspect='auto',
                              extent=[mod_factors[0], mod_factors[-1], alphas[0], alphas[-1]],
                              cmap='YlOrRd', vmin=0, vmax=1)
        axes2[0].set_xlabel("Modularity factor (p_in/p_out ratio)", fontsize=12)
        axes2[0].set_ylabel("α (social influence)", fontsize=12)
        axes2[0].set_title(f"Simple Contagion (β={betas[bi_fixed]:.1f})", fontsize=13)
        plt.colorbar(im4, ax=axes2[0], shrink=0.8)

        im5 = axes2[1].imshow(s2_am, origin='lower', aspect='auto',
                              extent=[mod_factors[0], mod_factors[-1], alphas[0], alphas[-1]],
                              cmap='YlGnBu', vmin=0, vmax=1)
        axes2[1].set_xlabel("Modularity factor (p_in/p_out ratio)", fontsize=12)
        axes2[1].set_ylabel("α (social influence)", fontsize=12)
        axes2[1].set_title(f"Complex Contagion (β={betas[bi_fixed]:.1f})", fontsize=13)
        plt.colorbar(im5, ax=axes2[1], shrink=0.8)

        plt.suptitle(f"α × Modularity Phase Diagram (β={betas[bi_fixed]:.1f} fixed)",
                     fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "phase_diagram_alpha_mod.png"),
                    dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Plot saved: {outdir}/phase_diagram_alpha_mod.png")

    except ImportError:
        print("matplotlib not available — skipping plots")

    print("=" * 70)


if __name__ == "__main__":
    main()
