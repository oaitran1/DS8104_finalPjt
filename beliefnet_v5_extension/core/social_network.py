import random
import numpy as np
import networkx as nx
from core.agent import Agent


class SocialNetwork:
    def __init__(self, graph, agents):
        self.graph = graph
        self.agents = agents
        self.rng = np.random.default_rng()

    def step(self):
        """
        One interaction step — matching original paper exactly:
        1. Pick a random EDGE from the social network
        2. Flip a coin to decide sender vs receiver
        3. Pick a random belief edge index (0, 1, or 2)
        4. Sender transmits that belief to receiver
        """
        edges = list(self.graph.edges())
        edge = edges[self.rng.integers(len(edges))]

        if self.rng.integers(2) == 0:
            receiver_id, sender_id = edge[0], edge[1]
        else:
            sender_id, receiver_id = edge[0], edge[1]

        if self.agents[receiver_id].zealot:
            return

        edge_idx = self.rng.integers(3)
        sender_value = self.agents[sender_id].get_belief(edge_idx)
        self.agents[receiver_id].receive_belief(edge_idx, sender_value)

    def run(self, T):
        """Run T time steps."""
        for t in range(T):
            self.step()

    def run_tracking(self, T, track_nodes=None):
        """
        Run T steps, tracking specified nodes' stability labels.
        If track_nodes is None, tracks all non-zealot nodes.
        Returns dict: {node_id: [labels_over_time]}
        """
        if track_nodes is None:
            track_nodes = [nid for nid, a in self.agents.items() if not a.zealot]

        history = {nid: [self.agents[nid].stability_label()] for nid in track_nodes}
        for t in range(T):
            self.step()
            for nid in track_nodes:
                history[nid].append(self.agents[nid].stability_label())
        return history

    def run_tracking_hub(self, T):
        """Run T steps, tracking the hub's stability label at each step."""
        labels = [self.agents[0].stability_label()]
        for t in range(T):
            self.step()
            labels.append(self.agents[0].stability_label())
        return labels

    def snapshot(self):
        return {nid: agent.beliefs() for nid, agent in self.agents.items()}

    def count_flipped(self, target_label):
        """Count how many non-zealot agents have the given stability label."""
        count = 0
        total = 0
        for nid, agent in self.agents.items():
            if not agent.zealot:
                total += 1
                if agent.stability_label() == target_label:
                    count += 1
        return count, total

    # ── Star graph factory (from v3, matching original) ──────────────
    @staticmethod
    def make_star(N, hub_kind, zealot_fraction, alpha=1.5, beta=1.0, sigma=0.2, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        G = nx.star_graph(N)

        if hub_kind == 'unstable':
            hub_beliefs = [-1.0, 1.0, 1.0]
            zealot_beliefs = [1.0, 1.0, 1.0]
        elif hub_kind == 'stable':
            hub_beliefs = [1.0, 1.0, 1.0]
            zealot_beliefs = [-1.0, 1.0, 1.0]
        elif hub_kind == 'stableplus':
            hub_beliefs = [1.0, 1.0, 1.0]
            zealot_beliefs = [-1.0, -1.0, 1.0]
        elif hub_kind == 'stableminus':
            hub_beliefs = [-1.0, -1.0, 1.0]
            zealot_beliefs = [1.0, 1.0, 1.0]
        else:
            raise ValueError(f"Unknown hub_kind: {hub_kind}")

        n_zealots = int(zealot_fraction * N)
        leaf_ids = list(range(1, N))
        zealot_ids = set(rng.choice(leaf_ids, size=min(n_zealots, len(leaf_ids)), replace=False)) if n_zealots > 0 else set()

        agents = {}
        agents[0] = Agent(hub_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=False, rng=rng)
        for i in range(1, N + 1):
            if i in zealot_ids:
                agents[i] = Agent(zealot_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=True, rng=rng)
            else:
                agents[i] = Agent(hub_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=False, rng=rng)
        return SocialNetwork(G, agents)

    # ── SBM factory (NEW — extension) ───────────────────────────────
    @staticmethod
    def make_sbm(n_nodes, n_communities, p_in, p_out,
                 seed_kind='unstable', zealot_fraction=0.0,
                 zealot_placement='uniform',
                 alpha=1.5, beta=1.0, sigma=0.2, rng=None):
        """
        Create a Stochastic Block Model network with belief dynamics.

        Parameters
        ----------
        n_nodes : int
            Total number of nodes (split evenly across communities).
        n_communities : int
            Number of communities in the SBM.
        p_in : float
            Intra-community edge probability.
        p_out : float
            Inter-community edge probability.
        seed_kind : str
            Initial belief configuration for non-zealot nodes:
            'unstable'    → [-1, 1, 1]  (1 negative, unstable)
            'stable'      → [1, 1, 1]   (0 negatives, stableplus)
            'stableplus'  → [1, 1, 1]
            'stableminus' → [-1, -1, 1]  (2 negatives, stableminus)
            'mixed'       → each community gets a different stable state
        zealot_fraction : float
            Fraction of nodes that are zealots (0 to 1).
        zealot_placement : str
            'uniform'   → zealots placed uniformly at random across all nodes
            'community' → zealots placed only in community 0
        alpha, beta, sigma : float
            Model parameters.
        rng : np.random.Generator or None

        Returns
        -------
        SocialNetwork, list[set]
            The network and the community membership sets.
        """
        rng = rng if rng is not None else np.random.default_rng()

        # Build community sizes (as even as possible)
        base_size = n_nodes // n_communities
        remainder = n_nodes % n_communities
        sizes = [base_size + (1 if i < remainder else 0) for i in range(n_communities)]

        # Generate the SBM graph
        # networkx stochastic_block_model wants a probability matrix
        probs = np.full((n_communities, n_communities), p_out)
        np.fill_diagonal(probs, p_in)

        G = nx.stochastic_block_model(
            sizes, probs.tolist(),
            seed=int(rng.integers(2**31))
        )

        # Get community membership
        communities = []
        offset = 0
        for s in sizes:
            communities.append(set(range(offset, offset + s)))
            offset += s

        # Define belief states
        belief_map = {
            'unstable':    [-1.0, 1.0, 1.0],
            'stable':      [1.0, 1.0, 1.0],
            'stableplus':  [1.0, 1.0, 1.0],
            'stableminus': [-1.0, -1.0, 1.0],
        }

        # For zealots: opposite stability class
        zealot_belief_map = {
            'unstable':    [1.0, 1.0, 1.0],      # zealots are stable
            'stable':      [-1.0, 1.0, 1.0],     # zealots are unstable
            'stableplus':  [-1.0, -1.0, 1.0],    # zealots are stableminus
            'stableminus': [1.0, 1.0, 1.0],      # zealots are stableplus
        }

        # For 'mixed' mode: each community gets a different state
        community_states = [
            [1.0, 1.0, 1.0],       # stableplus
            [-1.0, -1.0, 1.0],     # stableminus
            [1.0, -1.0, -1.0],     # another stableminus variant
            [-1.0, 1.0, -1.0],     # yet another
        ]

        # Place zealots
        all_nodes = list(G.nodes())
        n_zealots = int(zealot_fraction * n_nodes)

        if zealot_placement == 'community':
            # Zealots only from community 0
            pool = list(communities[0])
        else:
            pool = all_nodes

        if n_zealots > 0 and len(pool) > 0:
            zealot_ids = set(rng.choice(pool, size=min(n_zealots, len(pool)), replace=False))
        else:
            zealot_ids = set()

        # Create agents
        agents = {}
        for nid in G.nodes():
            # Determine which community this node belongs to
            comm_idx = None
            for ci, comm in enumerate(communities):
                if nid in comm:
                    comm_idx = ci
                    break

            if nid in zealot_ids:
                if seed_kind == 'mixed':
                    # Zealots get stableplus beliefs
                    beliefs = [1.0, 1.0, 1.0]
                else:
                    beliefs = zealot_belief_map[seed_kind]
                agents[nid] = Agent(beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=True, rng=rng)
            else:
                if seed_kind == 'mixed':
                    beliefs = community_states[comm_idx % len(community_states)]
                else:
                    beliefs = belief_map[seed_kind]
                agents[nid] = Agent(beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=False, rng=rng)

        return SocialNetwork(G, agents), communities

    def __repr__(self):
        n_zealots = sum(1 for a in self.agents.values() if a.zealot)
        return f"SocialNetwork(nodes={len(self.agents)}, edges={self.graph.number_of_edges()}, zealots={n_zealots})"
