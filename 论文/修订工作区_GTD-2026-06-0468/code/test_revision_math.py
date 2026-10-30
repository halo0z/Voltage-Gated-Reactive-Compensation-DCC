import unittest
import numpy as np
from revision_math import (capability, gated_action, conventional_volt_var,
                           perturbed_mppt, delayed_consensus, mean_t_ci,
                           switching_diagnostics)


class RevisionProtocolTests(unittest.TestCase):
    def test_capacity_and_gate_at_threshold_saturation(self):
        q, beta, cap, _ = gated_action([1.05, 1.055, 1.06, 1.2], [3]*4, [0]*4, [5]*4)
        np.testing.assert_allclose(cap, 4)
        np.testing.assert_allclose(beta, [0, .1, .2, .2], atol=1e-12)
        np.testing.assert_allclose(q, [0, -.4, -.8, -.8], atol=1e-12)
        self.assertTrue(np.all(np.array([3]*4)**2 + q**2 <= 25 + 1e-12))
        with self.assertRaises(ValueError):
            capability([1], [1.1])

    def test_projection_on_nonzero_base_q_and_no_capacity(self):
        q, _, cap, _ = gated_action([1.2, 1.2], [3, 5], [-3.8, 0], [5, 5])
        np.testing.assert_allclose(q, [-4, 0])
        np.testing.assert_allclose(cap, [4, 0])

    def test_volt_var_uses_both_directions_full_range_and_deadband(self):
        q = conventional_volt_var([.94, .97, 1, 1.03, 1.06], [3]*5, [5]*5)
        np.testing.assert_allclose(q, [4, 2, 0, -2, -4], atol=1e-12)

    def test_delay_zero_equals_original_consensus(self):
        f = np.array([.2, .5, .8])
        w = np.array([[0, .25, .25], [.25, 0, .25], [.25, .25, 0]])
        original = np.array([f[i] + np.sum(w[i] * (f - f[i])) for i in range(3)])
        np.testing.assert_allclose(delayed_consensus(f, f, w, [1, 1, 1]), original)
        delayed = delayed_consensus(f, [1, 1, 1], w, [1, 1, 0])
        np.testing.assert_allclose(delayed, [.6, .75, 1])

    def test_pv_stream_reproducible_and_rating_not_rescaled(self):
        args = ([1, 2], [1.2, 2.4], 1.3, .1)
        a = perturbed_mppt(*args, np.random.default_rng(11))
        b = perturbed_mppt(*args, np.random.default_rng(11))
        for aa, bb in zip(a, b):
            np.testing.assert_array_equal(aa, bb)
        self.assertTrue(np.all(a[0] <= [1.2, 2.4]))
        np.testing.assert_allclose(a[0] + a[1], a[2])

    def test_ci_and_missing_values(self):
        result = mean_t_ci([1, 2, 3])
        self.assertEqual(result['n'], 3)
        self.assertAlmostEqual(result['mean'], 2)
        self.assertAlmostEqual(result['sd'], 1)
        self.assertAlmostEqual(result['ci_high'], 4.4841377, places=6)
        self.assertIsNone(mean_t_ci([2])['ci_high'])
        with self.assertRaises(ValueError):
            mean_t_ci([1, np.nan])

    def test_switching_requires_history(self):
        first, delta = switching_diagnostics([0, .1], None, None)
        self.assertEqual(first['gate_switches'], 0)
        next_stats, delta = switching_diagnostics([.1, .05], [0, .1], [0, .1])
        self.assertEqual(next_stats['gate_switches'], 1)
        self.assertEqual(next_stats['beta_reversals'], 1)


if __name__ == '__main__':
    unittest.main()
