#!/usr/bin/env python3
"""Replay two default representative days with explicit dynamic capacity fields.

Uses the frozen supplementary runner and its exact paired state restoration.
Run on the authorized simulation server; does not edit the main runner.
"""
from __future__ import annotations
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import run_revision_validation as rv
from revision_math import capability, conventional_volt_var, gated_action, perturbed_mppt, switching_diagnostics


def utilization_fields(env):
    p = env.p_actual.copy()
    q = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
    cap = capability(env.s_max, p)
    active = env.p_mppt > 1e-6
    valid = active & (cap > 1e-12)
    ratio_all = np.divide(np.abs(q), cap, out=np.zeros_like(q), where=cap > 1e-12)
    vals = ratio_all[valid]
    return dict(active_agents=int(valid.sum()),
                q_utilization_all_agent_mean=float(ratio_all.mean()),
                q_utilization_active_mean=float(vals.mean()) if len(vals) else None,
                q_utilization_active_max=float(vals.max()) if len(vals) else None,
                cap_sum_mvar=float(cap.sum()), cap_active_sum_mvar=float(cap[active].sum()),
                p_actual_sum_mw=float(p.sum()), p_mppt_sum_mw=float(env.p_mppt.sum()),
                q_signed_sum_mvar=float(q.sum()), q_abs_sum_mvar=float(np.abs(q).sum()),
                curtailed_power_mw=float(env.curtailment.sum()),
                per_agent_p_actual=p.tolist(), per_agent_q=q.tolist(), per_agent_cap=cap.tolist(),
                per_agent_p_mppt=env.p_mppt.tolist())


def replay(args, case, day):
    PackedEnv, DCC, Droop, _ = rv.get_classes(args.project_root)
    import yaml
    config = yaml.safe_load((args.project_root/'args/env_args/hybrid_voltage_control.yaml').read_text(encoding='utf-8'))['env_args']
    config.update(seed=0, reset_action=False, episode_limit=480, residual_action_mode='none',
                  residual_action_weight=0., droop_q_limit_ratio=.5)
    env = PackedEnv(case, config)
    job = rv.job_spec(case, [day], experiment='communication', seed=0, rounds=3, dropout=.5)
    # Match run_job's start-of-day state; PackedEnv.reset supplies shape-only
    # fake result tables for construction and is not the simulation initial net.
    env.powergrid = copy.deepcopy(env.base_powergrid)
    ctrl = DCC(delay=0, n_agents=env.n_agents, v_max=1.05, graph_type='ring', dropout_prob=.5,
               seed=int(np.random.SeedSequence([0,day,738]).generate_state(1)[0]))
    droop = Droop(q_limit_ratio=.5)
    pdata = rv.CACHE[case]
    ix = pdata['lookup'][day]
    rng_pv = np.random.default_rng(np.random.SeedSequence([0,day,991]))
    rows, failures = [], []
    previous_beta = previous_delta = None
    for step in range(480):
        env.steps = step
        env.p_mppt, _, _ = perturbed_mppt(pdata['pv'][ix,step],env.s_max,1.,0.,rng_pv)
        env.powergrid.load.loc[:,'p_mw'] = pdata['load_p'][ix,step]
        env.powergrid.load.loc[:,'q_mvar'] = pdata['load_q'][ix,step]
        before_ctrl = (ctrl.v_tp.copy(),ctrl.f.copy())
        ok, diag, _ = rv.dcc_step(env,ctrl,droop,job,failures,day,step)
        common = dict(scenario=case,day=day,step=step,seed=0,rounds=3,dropout=.5,
                      timestamp=str(pdata['timestamps'][ix,step]))
        if not ok:
            for method in ['dcc','gated','local_volt_var']:
                rows.append(dict(**common,method=method,pf_success=False))
            env.powergrid = copy.deepcopy(env.base_powergrid)
            ctrl.v_tp,ctrl.f = before_ctrl
            previous_beta = previous_delta = None
            continue
        base = rv.snapshot(env)
        base_fields = utilization_fields(env)
        rows.append(dict(**common,method='dcc',pf_success=True,**diag,**rv.metrics(env),**base_fields))
        p = env.p_actual.copy()
        qbase = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
        v = env._get_pv_bus_voltage()
        q,beta,cap,command = gated_action(v,p,qbase,env.s_max)
        switch,delta = switching_diagnostics(beta,previous_beta,previous_delta)
        previous_beta,previous_delta = beta.copy(),delta.copy()
        ok_gate = rv.solve(env,p,q,failures,'gated',step,day)
        gate = dict(**common,method='gated',pf_success=ok_gate,**diag,
                    voltage_before_max=float(base[0].res_bus.vm_pu.max()),
                    voltage_before_min=float(base[0].res_bus.vm_pu.min()),
                    q_utilization_before_active_mean=base_fields['q_utilization_active_mean'],
                    q_utilization_before_active_max=base_fields['q_utilization_active_max'],
                    cap_sum_before_mvar=base_fields['cap_sum_mvar'],
                    q_correction_abs_mean=float(np.mean(np.abs(q-qbase))),
                    beta_mean=float(beta.mean()),beta_max=float(beta.max()),
                    projection_fraction=float(np.mean(np.abs(command-q)>1e-12)),**switch)
        if ok_gate:
            gate.update(**rv.metrics(env),**utilization_fields(env))
        rows.append(gate)
        rv.restore(env,base)
        ok_vv = rv.solve(env,p,conventional_volt_var(v,p,env.s_max),failures,'local_volt_var',step,day)
        rows.append(dict(**common,method='local_volt_var',pf_success=ok_vv,**diag,
                         **({**rv.metrics(env),**utilization_fields(env)} if ok_vv else {})))
        rv.restore(env,base)
    return dict(job=job,per_step=rows,pf_failures=failures,
                replay_sha256=rv.digest(__file__),runner_sha256=rv.digest(rv.__file__),
                expected_steps_per_method=480,
                successful_steps={m:sum(r['method']==m and r['pf_success'] for r in rows) for m in ['dcc','gated','local_volt_var']},
                limitation='Three-minute quasi-static replay; no fast inverter or protection dynamics. Active-agent utilization excludes no-active-agent steps; all-agent mean supplied separately.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--no-numba',action='store_true')
    args = parser.parse_args()
    rv.RUN_OPTIONS['numba'] = not args.no_numba
    rv.load_data(args.data_dir,{'case33','case141'})
    args.out_dir.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    for case,day in [('case33',904),('case141',865)]:
        result = replay(args,case,day)
        rv.csv_write(args.out_dir/f'{case}_day{day}_dynamic_detail.csv',result['per_step'])
        rv.json_write(args.out_dir/f'{case}_day{day}_dynamic_detail.json',result)
        print(json.dumps(dict(case=case,day=day,successful_steps=result['successful_steps'],
                              failures=len(result['pf_failures']),elapsed_sec=time.monotonic()-start)),flush=True)


if __name__=='__main__':
    main()
