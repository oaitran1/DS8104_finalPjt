import numpy as np
from core.belief_network import BeliefNetwork


class Agent:
    def __init__(self, belief_weights, alpha=1.5, beta=1.0, sigma=0.2, zealot=False, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.belief_network = BeliefNetwork(belief_weights, rng=self.rng)
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
        self.zealot = zealot

    def receive_belief(self, focal_idx, sender_value):
        """Receive a belief update. Zealots ignore it."""
        if self.zealot:
            return
        self.belief_network.update(focal_idx, sender_value, self.alpha, self.beta, self.sigma)

    def get_belief(self, edge_idx):
        """Get the value of a specific belief edge."""
        return self.belief_network.b[edge_idx]

    def stability_label(self):
        """Get the hub's stability label."""
        return self.belief_network.stability_label()

    def beliefs(self):
        return self.belief_network.b.copy()

    def is_stable(self):
        return self.belief_network.is_stable()

    def dissonance(self):
        return self.belief_network.dissonance()

    def has_flipped(self, target_state, tol=0.5):
        return np.all(np.abs(self.belief_network.b - np.array(target_state)) < tol)

    def __repr__(self):
        return f"Agent(beliefs={np.round(self.belief_network.b, 3)}, label={self.stability_label()}, zealot={self.zealot})"
