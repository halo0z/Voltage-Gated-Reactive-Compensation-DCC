import unittest

import numpy as np

from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl


class HybridResidualActionTest(unittest.TestCase):
    def test_delta_vtp_action_is_clipped_and_added_to_dcc_threshold(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_v = 0.02
        env.vtp_residual_min = 1.0
        env.vtp_residual_max = 1.05
        env.delta_vtp_constraint = "symmetric"

        raw, clipped, delta_vtp, final_vtp = env._map_delta_vtp_action(
            np.array([-2.0, 0.5, 2.0]),
            np.array([1.03, 1.03, 1.03]),
        )

        np.testing.assert_allclose(raw, np.array([-2.0, 0.5, 2.0]))
        np.testing.assert_allclose(clipped, np.array([-1.0, 0.5, 1.0]))
        np.testing.assert_allclose(delta_vtp, np.array([-0.02, 0.01, 0.02]))
        np.testing.assert_allclose(final_vtp, np.array([1.01, 1.04, 1.05]))

    def test_raise_only_delta_vtp_blocks_negative_residuals(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_v = 0.02
        env.vtp_residual_min = 1.0
        env.vtp_residual_max = 1.05
        env.delta_vtp_constraint = "raise-only"

        _, clipped, delta_vtp, final_vtp = env._map_delta_vtp_action(
            np.array([-0.5, 0.0, 0.5]),
            np.array([1.03, 1.03, 1.03]),
        )

        np.testing.assert_allclose(clipped, np.array([0.0, 0.0, 0.5]))
        np.testing.assert_allclose(delta_vtp, np.array([0.0, 0.0, 0.01]))
        np.testing.assert_allclose(final_vtp, np.array([1.03, 1.03, 1.04]))

    def test_lower_only_delta_vtp_blocks_positive_residuals(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_v = 0.02
        env.vtp_residual_min = 1.0
        env.vtp_residual_max = 1.05
        env.delta_vtp_constraint = "lower-only"

        _, clipped, delta_vtp, final_vtp = env._map_delta_vtp_action(
            np.array([-0.5, 0.0, 0.5]),
            np.array([1.03, 1.03, 1.03]),
        )

        np.testing.assert_allclose(clipped, np.array([-0.5, 0.0, 0.0]))
        np.testing.assert_allclose(delta_vtp, np.array([-0.01, 0.0, 0.0]))
        np.testing.assert_allclose(final_vtp, np.array([1.02, 1.03, 1.03]))

    def test_delta_vtp_action_requires_one_action_per_agent(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_v = 0.02
        env.vtp_residual_min = 1.0
        env.vtp_residual_max = 1.05
        env.delta_vtp_constraint = "symmetric"

        with self.assertRaises(ValueError):
            env._map_delta_vtp_action(np.array([0.0, 0.1]), np.ones(3))

    def test_delta_q_bias_scales_by_physical_q_cap_and_clips_q_only(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_q = 0.1
        env.s_max = np.array([1.0, 1.0, 1.0])

        raw, clipped, q_cap, delta_q, q_final = env._map_delta_q_bias_action(
            np.array([-2.0, 0.5, 1.0]),
            p_actual=np.array([0.6, 0.8, 1.0]),
            q_before=np.array([-0.7, 0.59, 0.2]),
        )

        np.testing.assert_allclose(raw, np.array([-2.0, 0.5, 1.0]))
        np.testing.assert_allclose(clipped, np.array([-1.0, 0.5, 1.0]))
        np.testing.assert_allclose(q_cap, np.array([0.8, 0.6, 0.0]))
        np.testing.assert_allclose(delta_q, np.array([-0.08, 0.03, 0.0]))
        np.testing.assert_allclose(q_final, np.array([-0.78, 0.6, 0.0]))

    def test_delta_q_bias_action_requires_one_action_per_agent(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.n_agents = 3
        env.rho_q = 0.1
        env.s_max = np.ones(3)

        with self.assertRaises(ValueError):
            env._map_delta_q_bias_action(np.array([0.0, 0.1]), np.ones(3), np.zeros(3))

    def test_trainer_info_keeps_only_numeric_scalars(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)

        clean = env._scalar_info_for_trainer(
            {
                "reward": 1.25,
                "np_float": np.float64(0.5),
                "segments": {"deadband": 3},
                "mode": "delta_vtp",
                "vector": np.array([1.0, 2.0]),
            }
        )

        self.assertEqual(clean, {"reward": 1.25, "np_float": 0.5})

    def test_high_voltage_reactive_power_is_forced_to_absorption(self):
        env = HybridVoltageControl.__new__(HybridVoltageControl)
        env.p_eps = 1e-6
        env.p_mppt = np.array([1.0, 1.0, 0.0])

        q_mvar = env._enforce_high_voltage_q_absorption(
            voltage=np.array([1.01, 0.99, 1.02]),
            q_mvar=np.array([0.2, 0.1, 0.2]),
        )

        self.assertLess(q_mvar[0], 0.0)
        self.assertEqual(q_mvar[1], 0.1)
        self.assertEqual(q_mvar[2], 0.2)


if __name__ == "__main__":
    unittest.main()
