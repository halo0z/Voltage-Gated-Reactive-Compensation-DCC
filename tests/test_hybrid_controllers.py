import unittest

import numpy as np

from environments.var_voltage_control.controllers.dcc_controller import DCCController
from environments.var_voltage_control.controllers.gated_delta_q_compensation import (
    GatedDeltaQCompensator,
)
from environments.var_voltage_control.controllers.volt_var_watt_droop import VoltVarWattDroop


class DCCControllerTest(unittest.TestCase):
    def test_vtp_matches_paper_formula(self):
        controller = DCCController(n_agents=3, v_max=1.05, graph_type="chain", dropout_prob=0.0)

        vtp = controller.threshold_from_f(np.array([1.0, 0.0, 0.5]))

        np.testing.assert_allclose(vtp, np.array([1.05, 1.0, 1.025]))

    def test_chain_consensus_update_uses_neighbor_differences(self):
        controller = DCCController(n_agents=3, v_max=1.05, graph_type="chain", dropout_prob=0.0)

        f_next, diagnostics = controller.consensus_step(np.array([1.0, 0.0, 0.0]))

        np.testing.assert_allclose(f_next, np.array([2.0 / 3.0, 1.0 / 3.0, 0.0]))
        self.assertEqual(diagnostics["active_edge_count"], 2)

    def test_night_pv_is_masked_from_consensus_and_fairness(self):
        controller = DCCController(n_agents=2, v_max=1.05, graph_type="chain", p_eps=1e-5)

        f, active_mask = controller.compute_f(
            p_actual=np.array([0.0, 0.4]),
            p_mppt=np.array([0.0, 0.5]),
        )

        np.testing.assert_allclose(f, np.array([1.0, 0.8]))
        np.testing.assert_array_equal(active_mask, np.array([False, True]))


class VoltVarWattDroopTest(unittest.TestCase):
    def test_high_voltage_absorbs_reactive_power_and_curtails_active_power(self):
        droop = VoltVarWattDroop(v_min=0.95, v_aq=1.0, v_tq=1.0, v_max=1.05)
        p_mppt = np.array([1.0])
        s_max = np.array([1.2])

        p_actual, q_mvar, diagnostics = droop.compute(
            voltage=np.array([1.04]),
            p_mppt=p_mppt,
            s_max=s_max,
            v_tp=np.array([1.02]),
        )

        self.assertLess(q_mvar[0], 0.0)
        self.assertGreaterEqual(p_actual[0], 0.0)
        self.assertLessEqual(p_actual[0], p_mppt[0])
        self.assertLessEqual(p_actual[0] ** 2 + q_mvar[0] ** 2, s_max[0] ** 2 + 1e-9)
        self.assertEqual(diagnostics["segment_counts"]["curtail"], 1)

    def test_zero_mppt_pv_is_inactive(self):
        droop = VoltVarWattDroop(v_min=0.95, v_aq=1.0, v_tq=1.0, v_max=1.05, p_eps=1e-6)

        p_actual, q_mvar, diagnostics = droop.compute(
            voltage=np.array([1.06]),
            p_mppt=np.array([0.0]),
            s_max=np.array([1.2]),
            v_tp=np.array([1.05]),
        )

        self.assertEqual(p_actual[0], 0.0)
        self.assertEqual(q_mvar[0], 0.0)
        self.assertEqual(diagnostics["segment_counts"]["inactive"], 1)


class GatedDeltaQCompensatorTest(unittest.TestCase):
    def test_hv_absorb_beta_only_absorbs_on_active_high_voltage_agents(self):
        controller = GatedDeltaQCompensator(mode="hv_absorb_beta", beta=0.2, v_upper=1.05)

        result = controller.compute(
            voltage=np.array([1.051, 1.049, 1.06]),
            q_dcc=np.array([0.1, 0.2, 0.3]),
            q_physical_cap=np.array([0.5, 0.5, 0.5]),
            active_mask=np.array([True, True, False]),
        )

        np.testing.assert_allclose(result.delta_q, np.array([-0.1, 0.0, 0.0]))
        np.testing.assert_allclose(result.q_final, np.array([0.0, 0.2, 0.3]))
        self.assertEqual(result.high_voltage_agent_count, 1)

    def test_voltage_proportional_scales_by_margin_and_clips_q_only(self):
        controller = GatedDeltaQCompensator(
            mode="voltage_proportional",
            k=2.0,
            beta_max=0.4,
            voltage_margin=0.02,
            v_upper=1.05,
        )

        result = controller.compute(
            voltage=np.array([1.0525, 1.055, 1.06]),
            q_dcc=np.array([0.3, -0.7, 0.1]),
            q_physical_cap=np.array([0.4, 0.6, 0.2]),
            active_mask=np.array([True, True, False]),
        )

        np.testing.assert_allclose(result.delta_q, np.array([-0.1, -0.24, 0.0]))
        np.testing.assert_allclose(result.q_final, np.array([0.2, -0.6, 0.1]))
        np.testing.assert_allclose(result.beta_eff, np.array([0.25, 0.4, 0.0]))
        self.assertAlmostEqual(result.q_clip_fraction, 1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
