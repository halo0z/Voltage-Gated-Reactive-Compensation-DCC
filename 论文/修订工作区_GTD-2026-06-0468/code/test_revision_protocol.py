"""Audit-critical tests: stochastic keys, failure/missing-job reporting, indexing."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from run_revision_validation import (job_spec, extract_csv, summarize, json_write,
                                     METRICS, scopes_for)


class RevisionAuditTests(unittest.TestCase):
    def test_seed_is_part_of_resume_and_group_identity(self):
        a = job_spec('case33', [879,904], seed=0)
        b = job_spec('case33', [879,904], seed=1)
        c = job_spec('case33', [879,904], seed=0, delay=1)
        self.assertEqual(len({a['job_id'],b['job_id'],c['job_id']}), 3)

    def test_selected_day_starts_at_exact_row_and_never_duplicates_first_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'raw.csv'
            with path.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['time','pv'])
                import datetime
                base=datetime.datetime(2012,1,1,0,3)
                for i in range(483):
                    w.writerow([(base+datetime.timedelta(minutes=3*i)).isoformat(),i])
            values,ts,maximum,_=extract_csv(path,[1],3,compute_max=True)
            np.testing.assert_array_equal(values[0,:,0],[480,481,482])
            np.testing.assert_array_equal(maximum,[482])
            self.assertEqual(len(set(ts[0])),3)

    def test_missing_seed_and_failed_step_disable_ci(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            jobs=[job_spec('case33',[879],seed=s) for s in [0,1]]
            json_write(root/'manifest.json',{'jobs':jobs})
            per_day=[]
            for method in ['dcc','gated','local_volt_var']:
                row={k:v for k,v in jobs[0].items() if k not in ['days','diagnostics','max_steps']}
                row.update(day=879,method=method,expected_steps=480,attempted_steps=480,
                           successful_steps=480,failed_steps=0,complete=True)
                row.update({metric:1. for metric in METRICS})
                per_day.append(row)
            result={'job':jobs[0],'status':'completed','elapsed_sec':1.,'per_day':per_day,
                    'pf_failures':[],'diagnostics':[]}
            json_write(root/'jobs'/jobs[0]['job_id']/'result.json',result)
            summarize(root)
            with (root/'mean_ci_results.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertTrue(all(row['complete']=='False' for row in rows))
            self.assertTrue(all(row['ci_low']=='' for row in rows))
            json_write(root/'manifest.json',{'jobs':[jobs[0]]})
            per_day[1].update(successful_steps=479,failed_steps=1,complete=False)
            json_write(root/'jobs'/jobs[0]['job_id']/'result.json',result)
            summarize(root)
            with (root/'paired_effect_ci.csv').open(encoding='utf-8-sig') as f:
                paired=list(csv.DictReader(f))
            gated=[row for row in paired if row['comparison']=='gated']
            self.assertTrue(all(row['complete']=='False' for row in gated))
            self.assertTrue(all(row['mean']=='' for row in gated))


if __name__=='__main__':
    unittest.main()
