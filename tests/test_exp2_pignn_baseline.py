import unittest

import numpy as np
import torch

from run_exp2_pignn_residual_baseline import (
    PIGNNResidual,
    build_feature_matrix,
    build_normalized_adjacency,
    project_delta_q,
)


class Exp2PIGNNBaselineTest(unittest.TestCase):
    def test_ring_adjacency_is_row_normalized_with_self_loops(self):
        adj = build_normalized_adjacency(n_agents=4, graph_type="ring", edges=None)

        self.assertEqual(adj.shape, (4, 4))
        np.testing.assert_allclose(adj.sum(axis=1), np.ones(4))
        self.assertGreater(adj[0, 0], 0.0)
        self.assertGreater(adj[0, 1], 0.0)
        self.assertGreater(adj[0, 3], 0.0)
        self.assertEqual(adj[0, 2], 0.0)

    def test_feature_matrix_contains_required_physical_inputs(self):
        features, names = build_feature_matrix(
            voltage=np.array([1.04, 1.07]),
            p_mppt=np.array([1.0, 0.0]),
            p_actual=np.array([0.8, 0.0]),
            q_dcc=np.array([0.1, -0.2]),
            q_cap=np.array([0.6, 0.4]),
            active_mask=np.array([True, False]),
            v_upper=1.05,
        )

        self.assertEqual(features.shape[0], 2)
        for required in [
            "voltage",
            "p_mppt",
            "p_actual",
            "q_dcc",
            "q_cap",
            "voltage_violation_margin",
            "active_mask",
        ]:
            self.assertIn(required, names)
        margin_idx = names.index("voltage_violation_margin")
        active_idx = names.index("active_mask")
        np.testing.assert_allclose(features[:, margin_idx], np.array([0.0, 0.02]), atol=1e-6)
        np.testing.assert_allclose(features[:, active_idx], np.array([1.0, 0.0]))

    def test_project_delta_q_clips_final_q_to_physical_capacity(self):
        q_final, q_residual = project_delta_q(
            q_dcc=np.array([0.55, -0.55, 0.0]),
            delta_q=np.array([0.2, -0.2, 0.1]),
            q_cap=np.array([0.6, 0.6, 0.05]),
        )

        np.testing.assert_allclose(q_final, np.array([0.6, -0.6, 0.05]))
        np.testing.assert_allclose(q_residual, np.array([0.05, -0.05, 0.05]))
        self.assertLessEqual(np.max(np.abs(q_final) - np.array([0.6, 0.6, 0.05])), 1e-12)

    def test_pignn_forward_supports_variable_node_counts(self):
        model = PIGNNResidual(input_dim=7, hidden_dim=8, message_layers=2, dropout=0.0)
        x_small = torch.randn(3, 7)
        adj_small = torch.eye(3)
        x_large = torch.randn(5, 7)
        adj_large = torch.eye(5)

        y_small = model(x_small, adj_small)
        y_large = model(x_large, adj_large)

        self.assertEqual(tuple(y_small.shape), (3,))
        self.assertEqual(tuple(y_large.shape), (5,))
        self.assertTrue(torch.all(y_small <= 1.0))
        self.assertTrue(torch.all(y_small >= -1.0))
        self.assertTrue(torch.all(y_large <= 1.0))
        self.assertTrue(torch.all(y_large >= -1.0))


if __name__ == "__main__":
    unittest.main()
