import unittest

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from run_exp3_pignn_safety_projection import (
    ABLATION_CONFIGS,
    PIGNNSafetyProjection,
    build_feature_matrix,
    build_normalized_adjacency,
    compute_physics_losses,
    project_delta_q,
)


class Exp3PIGNNSafetyProjectionTest(unittest.TestCase):
    def test_feature_matrix_contains_required_physics_and_degradation_inputs(self):
        features, names = build_feature_matrix(
            voltage=np.array([1.04, 1.08, 0.93]),
            p_mppt=np.array([1.0, 0.8, 0.0]),
            p_actual=np.array([0.9, 0.6, 0.0]),
            q_base=np.array([0.1, -0.2, 0.0]),
            q_cap=np.array([0.5, 0.4, 0.0]),
            active_mask=np.array([True, True, False]),
            dcc_iters=3,
            comm_dropout=0.5,
            v_lower=0.95,
            v_upper=1.05,
        )

        self.assertEqual(features.shape[0], 3)
        for required in [
            "voltage",
            "p_mppt",
            "p_actual",
            "q_base",
            "q_cap",
            "dcc_iters_norm",
            "comm_dropout",
            "active_mask",
            "over_voltage_margin",
            "under_voltage_margin",
        ]:
            self.assertIn(required, names)
        np.testing.assert_allclose(features[:, names.index("over_voltage_margin")], [0.0, 0.03, 0.0], atol=1e-6)
        np.testing.assert_allclose(features[:, names.index("under_voltage_margin")], [0.0, 0.0, 0.02], atol=1e-6)
        np.testing.assert_allclose(features[:, names.index("active_mask")], [1.0, 1.0, 0.0])

    def test_projection_clips_final_q_within_physical_capacity(self):
        result = project_delta_q(
            q_base=np.array([0.55, -0.55, 0.0]),
            delta_q=np.array([0.2, -0.2, 0.1]),
            q_cap=np.array([0.6, 0.6, 0.05]),
            use_projection=True,
        )

        np.testing.assert_allclose(result.q_pre, [0.75, -0.75, 0.1])
        np.testing.assert_allclose(result.q_final, [0.6, -0.6, 0.05])
        self.assertAlmostEqual(result.q_clip_fraction, 1.0)
        self.assertGreater(result.max_q_cap_violation_pre, 0.0)
        self.assertLessEqual(result.max_q_cap_violation_final, 1e-12)

    def test_no_projection_ablation_can_expose_constraint_violation(self):
        result = project_delta_q(
            q_base=np.array([0.55]),
            delta_q=np.array([0.2]),
            q_cap=np.array([0.6]),
            use_projection=False,
        )

        np.testing.assert_allclose(result.q_final, [0.75])
        self.assertGreater(result.max_q_cap_violation_final, 0.0)

    def test_physics_loss_penalizes_voltage_capacity_and_smoothness_terms(self):
        losses = compute_physics_losses(
            pred_delta_ratio=torch.tensor([[0.5, -0.8]], dtype=torch.float32),
            target_delta_ratio=torch.zeros(1, 2),
            active_mask=torch.ones(1, 2),
            q_base=torch.tensor([[0.5, -0.5]], dtype=torch.float32),
            q_cap=torch.tensor([[0.6, 0.55]], dtype=torch.float32),
            voltage=torch.tensor([[1.08, 0.93]], dtype=torch.float32),
            prev_delta_ratio=torch.zeros(1, 2),
            model=None,
            weights={
                "imitation": 1.0,
                "voltage": 2.0,
                "capacity": 3.0,
                "smoothness": 0.5,
                "l2": 0.0,
            },
        )

        for key in ["total_loss", "imitation_loss", "voltage_loss", "capacity_loss", "smoothness_loss", "l2_loss"]:
            self.assertIn(key, losses)
            self.assertTrue(torch.is_tensor(losses[key]))
        self.assertGreater(float(losses["voltage_loss"].item()), 0.0)
        self.assertGreater(float(losses["capacity_loss"].item()), 0.0)
        self.assertGreater(float(losses["smoothness_loss"].item()), 0.0)
        self.assertGreater(float(losses["total_loss"].item()), float(losses["imitation_loss"].item()))

    def test_ablation_configs_cover_required_experiment_matrix(self):
        expected = {
            "imitation_only": (False, False),
            "imitation_projection": (False, True),
            "physics_no_projection": (True, False),
            "full_physics_projection": (True, True),
        }

        for name, (uses_physics, uses_projection) in expected.items():
            self.assertIn(name, ABLATION_CONFIGS)
            self.assertEqual(ABLATION_CONFIGS[name]["use_physics_loss"], uses_physics)
            self.assertEqual(ABLATION_CONFIGS[name]["use_projection"], uses_projection)

    def test_pignn_forward_supports_variable_node_counts(self):
        model = PIGNNSafetyProjection(input_dim=12, hidden_dim=8, message_layers=2, dropout=0.0)
        x_small = torch.randn(3, 12)
        adj_small = build_normalized_adjacency(3)
        x_large = torch.randn(5, 12)
        adj_large = build_normalized_adjacency(5)

        y_small = model(x_small, torch.tensor(adj_small, dtype=torch.float32))
        y_large = model(x_large, torch.tensor(adj_large, dtype=torch.float32))

        self.assertEqual(tuple(y_small.shape), (3,))
        self.assertEqual(tuple(y_large.shape), (5,))
        self.assertTrue(torch.all(y_small <= 1.0))
        self.assertTrue(torch.all(y_small >= -1.0))
        self.assertTrue(torch.all(y_large <= 1.0))
        self.assertTrue(torch.all(y_large >= -1.0))


if __name__ == "__main__":
    unittest.main()
