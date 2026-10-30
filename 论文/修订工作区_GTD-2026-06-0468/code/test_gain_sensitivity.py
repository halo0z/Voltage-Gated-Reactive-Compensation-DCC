import unittest
import numpy as np
import run_gain_sensitivity as gs
import run_revision_validation as rv


class GainSensitivityTests(unittest.TestCase):
    def test_explicit_gain_reaches_action_and_no_default_leak(self):
        try:
            for gain,expected in [(.5,.04),(2.,.16),(4.,.2)]:
                gs.ACTIVE_GAIN={'k':gain,'margin':.05,'beta_max':.2}
                q,beta,cap,command=gs.parameterized_gated_action([1.054],[3],[0],[5])
                np.testing.assert_allclose(beta,[expected],atol=1e-12)
                np.testing.assert_allclose(q,[-4*expected],atol=1e-12)
            with self.assertRaises(ValueError):
                gs.parameterized_gated_action([1.054],[3],[0],[5],k=1.)
        finally:
            gs.ACTIVE_GAIN=None
        with self.assertRaises(RuntimeError):
            gs.parameterized_gated_action([1.054],[3],[0],[5])

    def test_18_distinct_jobs_prescribed_before_results(self):
        jobs=gs.jobs_for_manifest('dummy_source_sha')
        self.assertEqual(len(jobs),18)
        self.assertEqual(sum(len(j['days']) for j in jobs),54)
        self.assertEqual(len(set(j['job_id'] for j in jobs)),18)
        self.assertEqual(set(j['k'] for j in jobs),{.5,2.,4.})
        self.assertTrue(all(not j['diagnostics'] for j in jobs))
        self.assertTrue(all(j['rounds']==3 and j['dropout']==.5 and j['margin']==.05 and j['beta_max']==.2 for j in jobs))

    def test_action_override_installed_and_restored(self):
        original=rv.run_job
        original_action=rv.gated_action
        seen=[]
        def fake(payload):
            q,beta,_,_=rv.gated_action([1.054],[3],[0],[5])
            seen.append(float(beta[0]))
            return {'status':'fake'}
        try:
            rv.run_job=fake
            job=gs.jobs_for_manifest(rv.digest(gs.__file__))[3]
            gs.run_payload((job,{'out_dir':'nonexistent_test_folder'}))
            self.assertAlmostEqual(seen[0],.16)
            self.assertIs(rv.gated_action,original_action)
            self.assertIsNone(gs.ACTIVE_GAIN)
        finally:
            rv.run_job=original
            rv.gated_action=original_action
            gs.ACTIVE_GAIN=None


if __name__=='__main__':
    unittest.main()
