"""Server-only sampled static eligibility check; never alters completed results.

Replays each selected input independently with a fresh DCC controller. This is
not a chronological replay and cannot prove equivalence for the full dataset.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml
import run_revision_validation as rv
from revision_math import capability, gated_action, perturbed_mppt


def audit(args):
    rv.load_data(args.data_dir,['case33','case141'])
    PackedEnv,DCC,Droop,pp=rv.get_classes(args.project_root)
    config=yaml.safe_load((args.project_root/'args/env_args/hybrid_voltage_control.yaml').read_text())['env_args']
    config.update(seed=0,reset_action=False,episode_limit=480,residual_action_mode='none',
                  residual_action_weight=0.,droop_q_limit_ratio=.5)
    settings=[('base',1.,1.,0.),('r_half',.5,1.,0.),('r_high',1.5,1.,0.),
              ('pv_low',1.,.8,0.),('pv_high',1.,1.2,0.),('sigma_high',1.,1.,.1)]
    rows=[]
    failures=[]
    for case in ['case33','case141']:
        data=rv.CACHE[case]
        active=data['pv']>1e-6
        partial=active.any(axis=2)&~active.all(axis=2)
        selected=[(i,int(step),'partial_pv') for i,step in zip(*np.where(partial))]
        # One minimum-P-load all-off input per pressure day is a stress sample;
        # selecting a scalar load minimum does not guarantee maximum voltage.
        for i,day in enumerate(data['days']):
            off=np.where(~active[i].any(axis=1))[0]
            if len(off):
                step=int(off[np.argmin(data['load_p'][i,off].sum(axis=1))])
                selected.append((i,step,'all_pv_off_minimum_p_load'))
        for label,r_factor,pv_multiplier,sigma in settings:
            env=PackedEnv(case,config)
            env.base_powergrid.line.loc[:,'r_ohm_per_km']*=r_factor
            for seed in [0,1,2]:
                for rounds in [3,20]:
                    for i,step,sample_type in selected:
                        day=int(data['days'][i])
                        env.powergrid=copy.deepcopy(env.base_powergrid)
                        rng=np.random.default_rng(np.random.SeedSequence([seed,day,991]))
                        # Match the scheduled PV draw at this input row; no
                        # corresponding prior DCC history is claimed.
                        if sigma and step:
                            rng.standard_normal((step,env.n_agents))
                        env.p_mppt,_,_=perturbed_mppt(data['pv'][i,step],env.s_max,pv_multiplier,sigma,rng)
                        env.powergrid.load.loc[:,'p_mw']=data['load_p'][i,step]
                        env.powergrid.load.loc[:,'q_mvar']=data['load_q'][i,step]
                        ctrl=DCC(delay=0,n_agents=env.n_agents,v_max=1.05,graph_type='ring',
                                 dropout_prob=.5,seed=int(np.random.SeedSequence([seed,day,738]).generate_state(1)[0]))
                        job=rv.job_spec(case,[day],rounds=rounds,seed=seed)
                        ok,diag,_=rv.dcc_step(env,ctrl,Droop(q_limit_ratio=.5),job,failures,day,step)
                        row=dict(scenario=case,day=day,step=step,sample_type=sample_type,setting=label,
                                 seed=seed,rounds=rounds,r_factor=r_factor,pv_multiplier=pv_multiplier,
                                 pv_sigma=sigma,pf_success=ok)
                        if ok:
                            p=env.p_actual.copy()
                            q_dcc=env.powergrid.sgen.q_mvar.to_numpy(copy=True)
                            v=env._get_pv_bus_voltage()
                            q_unmasked,beta,cap,_=gated_action(v,p,q_dcc,env.s_max)
                            eligible=env.p_mppt>1e-6
                            beta_masked=np.where(eligible,beta,0.)
                            q_masked=np.clip(q_dcc-beta_masked*cap,-cap,cap)
                            row.update(pv_voltage_max=float(v.max()),
                                       inactive_count=int((~eligible).sum()),
                                       inactive_over_voltage_count=int(np.sum((~eligible)&(v>1.05))),
                                       max_inactive_beta=float(beta[~eligible].max()) if np.any(~eligible) else 0.,
                                       max_q_difference_mvar=float(np.max(np.abs(q_unmasked-q_masked))))
                        rows.append(row)
    valid=[r for r in rows if r['pf_success']]
    rv.json_write(args.out,dict(audit_type='sampled static gate-eligibility audit',
                               limitation='Fresh DCC per selected input; not chronological validation, not all communication/PV draws, not proof of complete eligibility equivalence.',
                               underlying_runner_sha256=rv.digest(rv.__file__),audit_source_sha256=rv.digest(__file__),
                               sample_count=len(rows),successful_samples=len(valid),failed_samples=len(rows)-len(valid),
                               samples_with_q_difference=sum(r['max_q_difference_mvar']>1e-12 for r in valid),
                               max_q_difference_mvar=max([r['max_q_difference_mvar'] for r in valid],default=None),
                               samples=rows,pf_failures=failures))
    print(json.dumps(dict(samples=len(rows),success=len(valid),
                          differences=sum(r['max_q_difference_mvar']>1e-12 for r in valid)),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    audit(p.parse_args())
