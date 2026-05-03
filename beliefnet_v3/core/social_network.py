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
        # Pick a random edge (original: random.sample(sn.edges, 1))
        edges = list(self.graph.edges())
        edge = edges[self.rng.integers(len(edges))]

        # Flip a coin for direction (original: random.choice([0,1]))
        if self.rng.integers(2) == 0:
            receiver_id, sender_id = edge[0], edge[1]
        else:
            sender_id, receiver_id = edge[0], edge[1]

        # If receiver is a zealot, nothing happens
        if self.agents[receiver_id].zealot:
            return

        # Pick a random belief edge index (original: random.randint(0,2))
        edge_idx = self.rng.integers(3)

        # Get sender's belief value for that edge
        sender_value = self.agents[sender_id].get_belief(edge_idx)

        # Update receiver
        self.agents[receiver_id].receive_belief(edge_idx, sender_value)

    def run(self, T):
        """Run T time steps."""
        for t in range(T):
            self.step()

    def run_tracking_hub(self, T):
        """
        Run T steps, tracking the hub's stability label at each step.
        Returns list of stability labels (matching original output format).
        """
        labels = [self.agents[0].stability_label()]  # starting state
        for t in range(T):
            self.step()
            labels.append(self.agents[0].stability_label())
        return labels

    def snapshot(self):
        return {nid: agent.beliefs() for nid, agent in self.agents.items()}

    @staticmethod
    def make_star(N, hub_kind, zealot_fraction, alpha=1.5, beta=1.0, sigma=0.2, rng=None):
        """
        Create star graph matching original paper setup.

        hub_kind: 'unstable', 'stable', 'stableplus', 'stableminus'

        Original belief configurations:
          unstable hub: [-1, 1, 1], stable zealots: [1, 1, 1]
          stable hub: [1, 1, 1], unstable zealots: [-1, 1, 1]
          stableplus hub: [1, 1, 1], stableminus zealots: [-1, -1, 1]
          stableminus hub: [-1, -1, 1], stableplus zealots: [1, 1, 1]
        """
        rng = rng if rng is not None else np.random.default_rng()

        # MATCHING ORIGINAL EXACTLY:
        # Original: sn = nx.star_graph(N)  →  N+1 nodes (hub=0, leaves=1..N)
        # With N=40: 41 nodes, 40 edges
        G = nx.star_graph(N)

        # Set belief configurations based on hub_kind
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

        # MATCHING ORIGINAL EXACTLY:
        # Original: fixed_receiver = random.sample(range(1,N), stability_fixed_nodes)
        # range(1, N) = nodes 1..N-1 (39 candidates). Node N is NEVER a zealot.
        n_zealots = int(zealot_fraction * N)
        leaf_ids = list(range(1, N))  # 1..N-1 = 39 candidates (matching original)
        zealot_ids = set(rng.choice(leaf_ids, size=min(n_zealots, len(leaf_ids)), replace=False)) if n_zealots > 0 else set()

        agents = {}
        # Hub (node 0) — never a zealot
        agents[0] = Agent(hub_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=False, rng=rng)

        # ALL leaves 1..N (N leaves total, matching star_graph(N))
        for i in range(1, N + 1):
            if i in zealot_ids:
                agents[i] = Agent(zealot_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=True, rng=rng)
            else:
                agents[i] = Agent(hub_beliefs, alpha=alpha, beta=beta, sigma=sigma, zealot=False, rng=rng)

        return SocialNetwork(G, agents)

    def __repr__(self):
        n_zealots = sum(1 for a in self.agents.values() if a.zealot)
        return f"SocialNetwork(nodes={len(self.agents)}, edges={self.graph.number_of_edges()}, zealots={n_zealots})"
