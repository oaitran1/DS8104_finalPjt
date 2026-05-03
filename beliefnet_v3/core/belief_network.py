import numpy as np


class BeliefNetwork:
    """
    Belief network with 3 edges (matching original paper representation).
    Edges are stored as a length-3 array: [w01, w02, w12]
    corresponding to edges (0,1), (0,2), (1,2) of a complete graph on 3 nodes.
    """

    def __init__(self, weights, rng=None):
        weights = np.array(weights, dtype=float)
        assert weights.shape == (3,), "Belief network requires exactly 3 edge weights"
        self.b = weights.copy()
        self.rng = rng if rng is not None else np.random.default_rng()

    def dissonance(self):
        """D = -(w01 * w02 * w12). Negative = stable, positive = unstable."""
        return -(self.b[0] * self.b[1] * self.b[2])

    def dissonance_gradient(self, focal_idx):
        """
        Derivative of internal energy w.r.t. focal edge.
        = -1 * product of the other two edge weights.
        Then multiplied by -1 again in the caller (matching original code).
        """
        others = [self.b[j] for j in range(3) if j != focal_idx]
        return -1.0 * (others[0] * others[1])

    def update(self, focal_idx, sender_value, alpha, beta, sigma):
        """
        Update rule matching the original paper exactly:
          der = -1.0 * derivative_internal_energy(...)  [double negative]
          mean = alpha * sender_belief + beta * der
          new_belief = old + Normal(mean, sigma)
          clip to [-1, 1]
        """
        # derivative_internal_energy returns -1 * product_of_others
        # then der = -1.0 * that = product_of_others
        deriv = self.dissonance_gradient(focal_idx)  # = -product_of_others
        der = -1.0 * deriv  # = product_of_others (matching original double negative)

        mean_ = alpha * sender_value + beta * der
        noise = self.rng.normal(loc=mean_, scale=sigma)

        self.b[focal_idx] = self.b[focal_idx] + noise
        self.b[focal_idx] = np.clip(self.b[focal_idx], -1.0, 1.0)

    def stability_label(self):
        """
        Infer stability label from signs of beliefs (matching original).
        Returns: 'stableplus', 'unstableplus', 'stableminus', 'unstableminus'
        """
        signs = [np.sign(w) for w in self.b]
        count_positive = sum(1 for s in signs if s > 0)

        if count_positive == 3:
            return 'stableplus'
        elif count_positive == 2:
            return 'unstableplus'
        elif count_positive == 1:
            return 'stableminus'
        else:
            return 'unstableminus'

    def is_stable(self):
        return self.dissonance() < 0

    def state(self):
        return tuple(np.round(self.b, 4))

    def copy(self):
        return BeliefNetwork(self.b.copy(), rng=self.rng)

    def __repr__(self):
        return f"BeliefNetwork(b={np.round(self.b, 3)}, D={self.dissonance():.3f}, label={self.stability_label()})"
