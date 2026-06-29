import numpy as np


class DCCController(object):
    """Distributed curtailment consensus controller.

    The controller implements the paper equations:
        f_i = P_i / P_i^MPPT
        f_i(k+1) = f_i(k) + sum_j w_ij(k) * (f_j(k) - f_i(k))
        V_tP,i = V_max + (1 - V_max) * (1 - f_i)
    """

    def __init__(
        self,
        n_agents,
        v_max=1.05,
        graph_type="ring",
        edges=None,
        dropout_prob=0.0,
        seed=0,
        p_eps=1e-6,
    ):
        self.n_agents = int(n_agents)
        self.v_max = float(v_max)
        self.graph_type = graph_type
        self.dropout_prob = float(dropout_prob)
        self.p_eps = float(p_eps)
        self.rng = np.random.default_rng(seed)
        self.edges = self._build_edges(edges)
        self.adjacency = self._build_adjacency()
        self.base_weights = self._build_metropolis_weights(self.adjacency)
        self.f = np.ones(self.n_agents, dtype=float)
        self.v_tp = self.threshold_from_f(self.f)
        self.last_weights = self.base_weights.copy()
        self.last_diagnostics = {}

    def _build_edges(self, edges):
        if edges is not None:
            return [tuple(map(int, edge)) for edge in edges]
        if self.n_agents <= 1:
            return []
        edges = [(i, i + 1) for i in range(self.n_agents - 1)]
        if self.graph_type == "ring" and self.n_agents > 2:
            edges.append((self.n_agents - 1, 0))
        elif self.graph_type != "chain":
            raise ValueError(f"Unsupported graph_type: {self.graph_type}")
        return edges

    def _build_adjacency(self):
        adjacency = np.zeros((self.n_agents, self.n_agents), dtype=bool)
        for i, j in self.edges:
            if i == j:
                continue
            adjacency[i, j] = True
            adjacency[j, i] = True
        return adjacency

    def _build_metropolis_weights(self, adjacency):
        degrees = adjacency.sum(axis=1)
        weights = np.zeros((self.n_agents, self.n_agents), dtype=float)
        for i in range(self.n_agents):
            for j in np.where(adjacency[i])[0]:
                weights[i, j] = 1.0 / (1.0 + max(degrees[i], degrees[j]))
        return weights

    def threshold_from_f(self, f):
        f = np.clip(np.asarray(f, dtype=float), 0.0, 1.0)
        v_tp = self.v_max + (1.0 - self.v_max) * (1.0 - f)
        return np.clip(v_tp, min(1.0, self.v_max), max(1.0, self.v_max))

    def compute_f(self, p_actual, p_mppt):
        p_actual = np.asarray(p_actual, dtype=float)
        p_mppt = np.asarray(p_mppt, dtype=float)
        active_mask = p_mppt > self.p_eps
        f = np.ones_like(p_mppt, dtype=float)
        f[active_mask] = np.clip(p_actual[active_mask] / p_mppt[active_mask], 0.0, 1.0)
        return f, active_mask

    def _sample_weights(self, active_mask):
        weights = self.base_weights.copy()
        attempted_edges = len(self.edges)
        dropped_edges = 0
        if self.dropout_prob > 0.0:
            for i, j in self.edges:
                if self.rng.random() < self.dropout_prob:
                    weights[i, j] = 0.0
                    weights[j, i] = 0.0
                    dropped_edges += 1

        active_pair_mask = np.outer(active_mask, active_mask)
        weights *= active_pair_mask
        active_edge_count = int(np.count_nonzero(np.triu(weights > 0.0, 1)))
        dropout_rate_actual = dropped_edges / attempted_edges if attempted_edges else 0.0
        return weights, active_edge_count, dropout_rate_actual

    def consensus_step(self, f, active_mask=None):
        f = np.clip(np.asarray(f, dtype=float), 0.0, 1.0)
        if active_mask is None:
            active_mask = np.ones(self.n_agents, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool)

        weights, active_edge_count, dropout_rate_actual = self._sample_weights(active_mask)
        f_next = f.copy()
        for i in range(self.n_agents):
            if not active_mask[i]:
                continue
            neighbors = np.where(weights[i] > 0.0)[0]
            if neighbors.size == 0:
                continue
            f_next[i] = f[i] + np.sum(weights[i, neighbors] * (f[neighbors] - f[i]))
        f_next = np.clip(f_next, 0.0, 1.0)
        f_next[~active_mask] = 1.0

        self.f = f_next
        self.v_tp = self.threshold_from_f(f_next)
        self.last_weights = weights
        self.last_diagnostics = {
            "active_edge_count": active_edge_count,
            "dropout_rate_actual": float(dropout_rate_actual),
            "attempted_edge_count": int(len(self.edges)),
        }
        return f_next, self.last_diagnostics.copy()

    def update_from_power(self, p_actual, p_mppt):
        f, active_mask = self.compute_f(p_actual, p_mppt)
        f_next, diagnostics = self.consensus_step(f, active_mask)
        diagnostics["active_agent_count"] = int(active_mask.sum())
        return f_next, active_mask, diagnostics

    def get_metadata(self):
        return {
            "graph_type": self.graph_type,
            "edges": [list(edge) for edge in self.edges],
            "dropout_prob": self.dropout_prob,
            "weight_rule": "metropolis",
            "v_max": self.v_max,
            "p_eps": self.p_eps,
        }
