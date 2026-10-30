"""Server-only operating-point diagnostics; primary experiment outputs stay intact."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml
import run_revision_validation as rv
from revision_math import capability, conventional_volt_var


def raw_pf(pp, net, algorithm, init, numba=False):
    try:
        pp.runpp(net, algorithm=algorithm, init=init, numba=numba,
                 tolerance_mva=1e-10, max_iteration=100)
        return {'success': bool(net.converged), 'max_v': float(net.res_bus.vm_pu.max()),
                'min_v': float(net.res_bus.vm_pu.min())}
    except Exception as exc:
        return {'success': False, 'error': type(exc).__name__, 'message':str(exc)[:350]}


def audit(args):
    rv.load_data(args.data_dir, ['case33','case141'])
    PackedEnv, DCC, Droop, pp = rv.get_classes(args.project_root)
    config = yaml.safe_load((args.project_root/'args/env_args/hybrid_voltage_control.yaml').read_text())['env_args']
    config.update(seed=0, reset_action=False, episode_limit=480,
                  residual_action_mode='none', residual_action_weight=0., droop_q_limit_ratio=.5)
    results = []
    for case, day in [('case33',904),('case141',865)]:
        env = PackedEnv(case, config)
        data = rv.CACHE[case]
        ix = data['lookup'][day]
        env.powergrid = copy.deepcopy(env.base_powergrid)
        ctrl = DCC(delay=0, n_agents=env.n_agents, v_max=1.05, graph_type='ring',
                   dropout_prob=.5, seed=int(np.random.SeedSequence([0,day,738]).generate_state(1)[0]))
        droop = Droop(q_limit_ratio=.5)
        job = rv.job_spec(case,[day])
        failures = []
        points = []
        peak = int(np.argmax(np.sum(data['pv'][ix],axis=1)))
        selected_steps = sorted(set([186,220,240,peak]))
        for step in range(max(selected_steps)+1):
            env.p_mppt = data['pv'][ix,step].copy()
            env.powergrid.load.loc[:,'p_mw'] = data['load_p'][ix,step]
            env.powergrid.load.loc[:,'q_mvar'] = data['load_q'][ix,step]
            ok,diag,_ = rv.dcc_step(env,ctrl,droop,job,failures,day,step)
            if not ok:
                raise RuntimeError(f'Primary baseline replay failed {case} {day} {step}')
            base = rv.snapshot(env)
            if step not in selected_steps:
                continue
            p = env.p_actual.copy()
            q = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
            vpv = env._get_pv_bus_voltage()
            vbase = env.powergrid.res_bus.vm_pu.to_numpy(copy=True)
            cap = capability(env.s_max,p)
            qvv = conventional_volt_var(vpv,p,env.s_max)
            check = []
            for algorithm,init,numba in [('nr','results',True),('nr','flat',True),
                                         ('nr','flat',False),('bfsw','flat',False)]:
                net = copy.deepcopy(base[0])
                net.sgen.loc[:,'q_mvar'] = qvv
                result = raw_pf(pp,net,algorithm,init,numba)
                check.append({'algorithm':algorithm,'init':init,'numba':numba,**result})
            sensitivities = []
            target = int(np.argmax(vbase))
            if step == peak:
                for j in range(env.n_agents):
                    for mode in ['p','q']:
                        eps = min(1e-4,.001*env.s_max[j])
                        source = p if mode=='p' else q
                        low,high = (0.,min(env.p_mppt[j],env.s_max[j])) if mode=='p' else (-cap[j],cap[j])
                        left = max(low,source[j]-eps)
                        right = min(high,source[j]+eps)
                        if right-left <= 1e-10:
                            sensitivities.append({'agent':j,'variable':mode,'available':False})
                            continue
                        vals = []
                        pf_checks = []
                        for value in [left,right]:
                            net = copy.deepcopy(base[0])
                            column = 'p_mw' if mode=='p' else 'q_mvar'
                            net.sgen.loc[net.sgen.index[j],column] = value
                            pf_result = raw_pf(pp,net,'nr','results',True)
                            pf_checks.append(pf_result)
                            vals.append(net.res_bus.vm_pu.to_numpy(copy=True) if pf_result['success'] else None)
                        valid = all(v is not None for v in vals)
                        item = {'agent':j,'variable':mode,'available':valid,'low':float(left),
                                'high':float(right),'units':'p.u./MW' if mode=='p' else 'p.u./MVAr',
                                'pf_checks':pf_checks}
                        if valid:
                            derivative = (vals[1]-vals[0])/(right-left)
                            item.update(dv_dinput_all_bus=derivative.tolist(),
                                        target_bus_index=int(base[0].bus.index[target]),
                                        derivative_at_target=float(derivative[target]),
                                        max_abs_derivative=float(np.max(np.abs(derivative))))
                        sensitivities.append(item)
            points.append({'step':step,'timestamp':str(data['timestamps'][ix,step]),
                           'dcc_max_v':float(vbase.max()),'p_mw':p.tolist(),'q_dcc_mvar':q.tolist(),
                           'q_volt_var_mvar':qvv.tolist(),'load_p_mw':data['load_p'][ix,step].tolist(),
                           'load_q_mvar':data['load_q'][ix,step].tolist(),
                           'local_volt_var_solver_rechecks':check,'sensitivities':sensitivities})
            rv.restore(env,base)
        r = env.base_powergrid.line.r_ohm_per_km.to_numpy()
        x = env.base_powergrid.line.x_ohm_per_km.to_numpy()
        ratio = np.divide(r,x,out=np.full_like(r,np.nan),where=x!=0)
        finite = ratio[np.isfinite(ratio)]
        net = env.base_powergrid
        results.append({'scenario':case,'day':day,'seed':0,'dropout':.5,'rounds':3,
                        'network':{'buses':len(net.bus),'lines':len(net.line),'transformers':len(net.trafo),
                                   'pv_agents':len(net.sgen),'sn_mva':float(net.sn_mva),
                                   'rx_nonweighted_min':float(finite.min()),
                                   'rx_nonweighted_max':float(finite.max()),
                                   'rx_nonweighted_mean':float(finite.mean())},
                        'peak_pv_step':peak,'points':points,'baseline_failures':failures})
    rv.json_write(args.out,{'audit_type':'fixed operating point diagnostics',
                           'limitation':'Local derivatives at one peak point per feeder; not a causal decomposition, global stability proof or a feeder-population generalization. Solver failure does not establish physical impossibility.',
                           'results':results})
    print(json.dumps({'completed':True,'output':str(args.out)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    audit(parser.parse_args())
