#!/usr/bin/env python3
"""Auditable supplementary experiments for GTD-2026-06-0468.

Existing source is imported, never edited. prepare-data/manifest do not import
pandapower. All power-flow simulation belongs on the authorized remote server.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from revision_math import (capability, conventional_volt_var, delayed_consensus,
                           gated_action, mean_t_ci, perturbed_mppt,
                           switching_diagnostics)

VERSION = "revision_validation_v1"
CASE33_DAYS = [879, 904, 905, 880, 878, 882, 856, 881, 868, 846, 840, 841]
CASE141_DAYS = [865, 856, 879]
CACHE = {}
CLASSES = None
RUN_OPTIONS = {'numba': True}


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def csv_write(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def extract_csv(path, days, steps, scale=1.0, compute_max=False):
    """Stream raw CSV once, retaining exact 480-point day slices and full maxima."""
    import pandas as pd
    selected, stamps = {}, {}
    maximum = None
    offset = 0
    needed = {day: (day * 480, day * 480 + steps) for day in days}
    for chunk in pd.read_csv(path, chunksize=16384):
        vals = chunk.iloc[:, 1:].to_numpy(dtype=float) * scale
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Nonfinite input in {path} at rows {offset}:{offset + len(chunk)}")
        if compute_max:
            local_max = vals.max(axis=0)
            maximum = local_max if maximum is None else np.maximum(maximum, local_max)
        end = offset + len(chunk)
        for day, (start, stop) in needed.items():
            lo, hi = max(start, offset), min(stop, end)
            if lo < hi:
                selected.setdefault(day, []).append(vals[lo - offset:hi - offset])
                stamps.setdefault(day, []).extend(chunk.iloc[lo - offset:hi - offset, 0].astype(str).tolist())
        offset = end
    values = np.stack([np.concatenate(selected[d]) for d in days])
    timestamps = np.asarray([stamps[d] for d in days])
    if values.shape[1] != steps:
        raise ValueError(f"Insufficient rows from {path}")
    # Explicitly verify the selected CSV timestamps instead of assuming the name.
    for day, ts in zip(days, timestamps):
        parsed = pd.to_datetime(ts)
        if len(parsed) > 1 and not np.all(np.diff(parsed.to_numpy()).astype('timedelta64[s]').astype(int) == 180):
            raise ValueError(f"Selected day {day} in {path} is not uniformly 3-minute")
    return values, timestamps, maximum, offset


def prepare_data(args):
    import yaml
    with (args.project_root / "args/env_args/hybrid_voltage_control.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)["env_args"]
    args.data_dir.mkdir(parents=True, exist_ok=True)
    meta = {"version": VERSION, "time_delta_minutes": 3, "steps": 480,
            "time_index": "day*480 + step; step=0..479; no duplicated first sample",
            "cases": {}}
    for case, days in [("case33", CASE33_DAYS), ("case141", CASE141_DAYS)]:
        raw = args.project_root / "environments/var_voltage_control/data" / f"{case}_3min_final"
        started = time.monotonic()
        pv, stamps, maxima, nrows = extract_csv(raw / "pv_active.csv", days, 480, config["pv_scale"], True)
        lp, lpstamps, _, _ = extract_csv(raw / "load_active.csv", days, 480, config["demand_scale"])
        lq, lqstamps, _, _ = extract_csv(raw / "load_reactive.csv", days, 480, config["demand_scale"])
        if not (np.array_equal(stamps, lpstamps) and np.array_equal(stamps, lqstamps)):
            raise ValueError(f"Time axis disagreement in {case}")
        path = args.data_dir / f"{case}_selected.npz"
        np.savez_compressed(path, days=days, pv=pv, load_p=lp, load_q=lq,
                            timestamps=stamps, s_max=1.2 * maxima)
        model_path = args.data_dir / f"{case}_model.p"
        import shutil
        shutil.copy2(raw / "model.p", model_path)
        meta['cases'][case] = {"days": days, "raw_rows": nrows, "pv_shape": list(pv.shape),
                               "s_max": (1.2 * maxima).tolist(), "packed_sha256": digest(path),
                               "model_sha256": digest(model_path),
                               "source_sha256": {name: digest(raw / name) for name in
                                                 ["pv_active.csv", "load_active.csv", "load_reactive.csv"]}}
        print(f"Prepared {case}: {path.stat().st_size / 1e6:.2f} MB in {time.monotonic() - started:.1f}s", flush=True)
    json_write(args.data_dir / "data_manifest.json", meta)


def job_spec(case, days, experiment="communication", seed=0, rounds=3, dropout=.5,
             delay=0, pv_sigma=0.0, r_factor=1.0, pv_multiplier=1.0,
             diagnostics=False, max_steps=480, start_step=0):
    job = dict(version=VERSION, scenario=case, days=list(days), experiment=experiment,
               seed=int(seed), rounds=int(rounds), dropout=float(dropout), delay=int(delay),
               pv_sigma=float(pv_sigma), r_factor=float(r_factor), pv_multiplier=float(pv_multiplier),
               diagnostics=bool(diagnostics), max_steps=int(max_steps),
               start_step=int(start_step),
               k=1.0, margin=.05, beta_max=.2)
    canonical = json.dumps(job, sort_keys=True, separators=(",", ":"))
    job['job_id'] = f"{case}_{experiment}_s{seed}_" + hashlib.sha256(canonical.encode()).hexdigest()[:12]
    return job


def make_manifest(args):
    jobs = []
    for case, days in [("case33", CASE33_DAYS), ("case141", CASE141_DAYS)]:
        top3 = days[:3]
        for dropout in [0.0, .3, .5, .7]:
            for seed in range(args.primary_seeds):
                jobs.append(job_spec(case, days, seed=seed, dropout=dropout))
        jobs.append(job_spec(case, days, experiment="full_dcc_reference", rounds=20, dropout=0, diagnostics=True))
        for seed in range(args.secondary_seeds):
            jobs.append(job_spec(case, top3, experiment="rounds20_dropout", rounds=20, seed=seed))
            for rounds in [3, 5, 10]:
                for delay in [0, 1, 2]:
                    if rounds == 3 and delay == 0:
                        continue  # Available as primary top3 subset at dropout=.5.
                    jobs.append(job_spec(case, top3, experiment="delay", rounds=rounds, delay=delay, seed=seed))
            for sigma in [.05, .1]:
                jobs.append(job_spec(case, top3, experiment="pv_uncertainty", pv_sigma=sigma, seed=seed))
            for factor in [.5, 1.5]:
                jobs.append(job_spec(case, top3, experiment="r_scaling", r_factor=factor, seed=seed))
            for mult in [.8, 1.2]:
                jobs.append(job_spec(case, top3, experiment="pv_penetration", pv_multiplier=mult, seed=seed))
        jobs.append(job_spec(case, top3, experiment="gate_diagnostics", diagnostics=True))
    if args.pilot:
        jobs = [job_spec(case, [days[0]], experiment="pilot", diagnostics=True,
                         max_steps=args.pilot_steps, start_step=args.pilot_start)
                for case, days in [("case33", CASE33_DAYS), ("case141", CASE141_DAYS)]]
    manifest = {"version": VERSION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "primary_seeds": args.primary_seeds, "secondary_seeds": args.secondary_seeds,
                "job_count": len(jobs), "day_count": sum(len(j['days']) for j in jobs), "jobs": jobs}
    json_write(args.manifest, manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != 'jobs'}, ensure_ascii=False), flush=True)


def load_data(data_dir, cases):
    for case in cases:
        z = np.load(Path(data_dir) / f"{case}_selected.npz", allow_pickle=False)
        CACHE[case] = {k: z[k] for k in z.files}
        CACHE[case]['net_path'] = str(Path(data_dir) / f"{case}_model.p")
        CACHE[case]['lookup'] = {int(day): i for i, day in enumerate(z['days'])}
        z.close()


def get_classes(project_root):
    global CLASSES
    if CLASSES is not None:
        return CLASSES
    sys.path.insert(0, str(project_root))
    import pandas as pd
    import pandapower as pp
    from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
    from environments.var_voltage_control.controllers.dcc_controller import DCCController
    from environments.var_voltage_control.controllers.volt_var_watt_droop import VoltVarWattDroop

    class PackedEnv(HybridVoltageControl):
        # The parent constructor invokes reset and would otherwise retry failed
        # random initial conditions forever. We initialize once without any PF;
        # every scheduled sample is solved and failure-audited in run_job.
        def __init__(self, case, config):
            self.packed = CACHE[case]
            super().__init__(config)

        def _load_network(self):
            return pp.from_pickle(self.packed['net_path'])

        def _load_pv_data(self):
            return pd.DataFrame(self.packed['pv'].reshape(-1, self.packed['pv'].shape[-1]))

        def _load_active_demand_data(self):
            return pd.DataFrame(self.packed['load_p'].reshape(-1, self.packed['load_p'].shape[-1]))

        def _load_reactive_demand_data(self):
            return pd.DataFrame(self.packed['load_q'].reshape(-1, self.packed['load_q'].shape[-1]))

        def _set_reactive_power_boundary(self):
            self.factor = 1.2
            self.s_max = self.packed['s_max'].copy()
            self.p_max = self.s_max / self.factor

        def reset(self, reset_time=True):
            self.steps = 0
            self.time_delta = 3
            self.powergrid = copy.deepcopy(self.base_powergrid)
            self.p_mppt = np.zeros(len(self.base_powergrid.sgen))
            self.p_actual = self.p_mppt.copy()
            self.curtailment = self.p_mppt.copy()
            self.f_ratio = np.ones_like(self.p_mppt)
            self.powergrid.sgen.loc[:, 'p_mw'] = 0
            self.powergrid.sgen.loc[:, 'q_mvar'] = 0
            # Parent last_v/get_obs/get_state require valid-shaped result tables.
            self.powergrid.res_bus = pd.DataFrame({'vm_pu': 1., 'va_degree': 0.}, index=self.powergrid.bus.index)
            self.powergrid.res_load = pd.DataFrame({'p_mw': 0., 'q_mvar': 0.}, index=self.powergrid.load.index)
            self.powergrid.res_sgen = pd.DataFrame({'p_mw': 0., 'q_mvar': 0.}, index=self.powergrid.sgen.index)
            return [np.zeros(1) for _ in range(self.n_agents)], np.zeros(1)

    class DelayedDCC(DCCController):
        def __init__(self, delay=0, **kwargs):
            self.delay = delay
            self.history_f = []
            super().__init__(**kwargs)

        def consensus_step(self, f, active_mask=None):
            f = np.clip(np.asarray(f, float), 0, 1)
            active_mask = np.ones(self.n_agents, bool) if active_mask is None else np.asarray(active_mask, bool)
            self.history_f.append(f.copy())
            stale = self.history_f[max(0, len(self.history_f) - 1 - self.delay)]
            w, edges, actual = self._sample_weights(active_mask)
            self.f = delayed_consensus(f, stale, w, active_mask)
            self.v_tp = self.threshold_from_f(self.f)
            self.last_weights = w
            self.last_diagnostics = {'active_edge_count': edges, 'dropout_rate_actual': float(actual),
                                     'attempted_edge_count': len(self.edges)}
            return self.f.copy(), self.last_diagnostics.copy()
    CLASSES = PackedEnv, DelayedDCC, VoltVarWattDroop, pp
    return CLASSES


def snapshot(env):
    return (copy.deepcopy(env.powergrid), env.p_actual.copy(), env.curtailment.copy(), env.f_ratio.copy())


def restore(env, snap):
    env.powergrid, env.p_actual, env.curtailment, env.f_ratio = copy.deepcopy(snap)


def solve(env, p, q, failures, stage, step, day, algorithm="nr", cold=False, tolerance=1e-8, numba=None):
    """Explicit solver, no implicit fallback/rollback that hides a failure."""
    pp = CLASSES[3]
    p = np.clip(np.asarray(p), 0, np.minimum(env.p_mppt, env.s_max))
    q = np.clip(q, -capability(env.s_max, p), capability(env.s_max, p))
    env.p_actual = p
    env.curtailment = np.maximum(env.p_mppt - p, 0)
    env.f_ratio = env._safe_f_ratio(p)
    env._ensure_hybrid_columns()
    env.powergrid.sgen.loc[:, 'p_mw'] = p
    env.powergrid.sgen.loc[:, 'q_mvar'] = q
    env.powergrid.sgen.loc[:, 'p_actual_mw'] = p
    env.powergrid.sgen.loc[:, 'p_mppt_mw'] = env.p_mppt
    env.powergrid.sgen.loc[:, 'curtailment_mw'] = env.curtailment
    env.powergrid.sgen.loc[:, 'f_ratio'] = env.f_ratio
    try:
        pp.runpp(env.powergrid, algorithm=algorithm, numba=RUN_OPTIONS['numba'] if numba is None else numba,
                 init="flat" if cold else "results", tolerance_mva=tolerance, max_iteration=100)
        if not bool(env.powergrid.converged) or not np.all(np.isfinite(env.powergrid.res_bus.vm_pu)):
            raise RuntimeError("Nonconverged or nonfinite PF result")
        return True
    except Exception as exc:
        failures.append(dict(day=day, step=step, stage=stage, algorithm=algorithm,
                             cold_init=bool(cold), error_type=type(exc).__name__, message=str(exc)[:500]))
        return False


def dcc_step(env, controller, droop, job, failures, day, step):
    controller.history_f = []  # Delay is within each inner-round solve, not across 3-minute samples.
    if not solve(env, env.p_mppt, np.zeros(env.n_agents), failures, 'dcc_initial', step, day):
        return False, {}, []
    previous_v = env._get_pv_bus_voltage()
    previous_t = controller.v_tp.copy()
    history = []
    for i in range(job['rounds']):
        p, q, _ = droop.compute(env._get_pv_bus_voltage(), env.p_mppt, env.s_max, controller.v_tp)
        p_now = env.powergrid.sgen.p_mw.to_numpy(copy=True)
        q_now = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
        if not solve(env, .9*p_now + .1*p, .9*q_now + .1*q, failures, f'dcc_round_{i}', step, day):
            return False, {}, history
        _, _, diag = controller.update_from_power(env.p_actual, env.p_mppt)
        voltage = env._get_pv_bus_voltage()
        dv = float(np.linalg.norm(voltage - previous_v))
        dt = float(np.max(np.abs(controller.v_tp - previous_t)))
        history.append(dict(round=i+1, voltage_delta=dv, threshold_delta=dt,
                            max_v=float(np.max(env.powergrid.res_bus.vm_pu)), dropout_actual=diag['dropout_rate_actual']))
        converged = i > 0 and dv < 1e-4 and dt < 1e-4
        # With delayed messages, allow at least delay+2 rounds before declaring
        # a fixed point; otherwise an initial stale buffer could end early.
        if converged and i >= job['delay'] + 1:
            break
        previous_v, previous_t = voltage.copy(), controller.v_tp.copy()
    return True, {'dcc_iters': len(history), 'dcc_converged': bool(converged),
                  'dropout_actual': float(np.mean([x['dropout_actual'] for x in history]))}, history


def metrics(env):
    v = env.powergrid.res_bus.vm_pu.to_numpy()
    p = env.p_actual
    q = env.powergrid.sgen.q_mvar.to_numpy()
    active = env.p_mppt > 1e-6
    f = env._safe_f_ratio()
    fa = f[active]
    return dict(max_v=float(v.max()), min_v=float(v.min()),
                high_step=int(np.any(v > 1.05)), low_step=int(np.any(v < .95)),
                out_step=int(np.any((v > 1.05) | (v < .95))),
                out_fraction=float(np.mean((v > 1.05) | (v < .95))),
                curtailment_mwh=float(np.sum(env.curtailment))*.05,
                line_loss_mwh=float(env.powergrid.res_line.pl_mw.sum())*.05,
                q_abs_mvar=float(np.mean(np.abs(q))),
                q_abs_mvarh=float(np.sum(np.abs(q)))*.05,
                q_utilization_mean=float(np.mean(np.divide(np.abs(q), capability(env.s_max,p),
                                                         out=np.zeros_like(q), where=capability(env.s_max,p)>1e-12))),
                fairness_var=float(np.var(fa)) if len(fa) else 0.,
                jain_fairness=float(np.sum(fa)**2/(len(fa)*np.sum(fa**2)+1e-12)) if len(fa) else 1.,
                capacity_violation=float(np.maximum(p*p+q*q-env.s_max**2, 0).max()))


def aggregate_day(records, method, expected_steps, clipped_energy):
    rows = [r for r in records if r['method'] == method]
    good = [r for r in rows if r['pf_success']]
    result = dict(method=method, expected_steps=expected_steps, attempted_steps=len(rows),
                  successful_steps=len(good), failed_steps=len(rows)-len(good),
                  complete=len(rows)==expected_steps and len(good)==expected_steps,
                  nameplate_clipped_mwh=clipped_energy)
    for output, source, op in [('high_steps', 'high_step', sum), ('low_steps', 'low_step', sum),
                               ('out_steps', 'out_step', sum), ('curtailment_mwh', 'curtailment_mwh', sum),
                               ('line_loss_mwh', 'line_loss_mwh', sum), ('q_abs_mvarh', 'q_abs_mvarh', sum),
                               ('mean_out_fraction', 'out_fraction', np.mean), ('q_abs_mvar', 'q_abs_mvar', np.mean),
                               ('fairness_var', 'fairness_var', np.mean), ('jain_fairness', 'jain_fairness', np.mean),
                               ('max_v', 'max_v', max), ('min_v', 'min_v', min),
                               ('capacity_violation', 'capacity_violation', max)]:
        result[output] = float(op([r[source] for r in good])) if good else None
    result['high_steps_upper_bound'] = (result['high_steps'] or 0) + result['failed_steps']
    result['gate_switches'] = sum(r.get('gate_switches', 0) for r in good)
    result['beta_total_variation'] = sum(r.get('beta_total_variation', 0.) for r in good)
    result['beta_reversals'] = sum(r.get('beta_reversals', 0) for r in good)
    result['mean_dcc_iters'] = float(np.mean([r['dcc_iters'] for r in good])) if good else None
    return result


def operating_point_diagnostics(env, base, job, failures, day, step):
    """Static solver cross-check + optional local action-map sensitivity."""
    restore(env, base)
    p = env.p_actual.copy()
    qbase = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
    vbase = env.powergrid.res_bus.vm_pu.to_numpy(copy=True)
    checks = []
    for algorithm, accelerated in [('nr', True), ('nr', False), ('bfsw', False)]:
        restore(env, base)
        ok = solve(env, p, qbase, failures, f'crosscheck_{algorithm}', step, day,
                   algorithm=algorithm, cold=True, tolerance=1e-10, numba=accelerated)
        checks.append(dict(algorithm=algorithm, numba=accelerated, pf_success=ok,
                           max_voltage_difference=float(np.max(np.abs(env.powergrid.res_bus.vm_pu.to_numpy()-vbase))) if ok else None))
    if job['experiment'] == 'full_dcc_reference':
        restore(env, base)
        return {'day': day, 'step': step, 'solver_checks': checks}
    restore(env, base)
    v = env._get_pv_bus_voltage()
    cap = capability(env.s_max, p)
    action, beta, _, command = gated_action(v, p, qbase, env.s_max)
    sensitivity = np.zeros((env.n_agents, env.n_agents))
    available = np.zeros(env.n_agents, dtype=bool)
    eps_used = []
    for j in range(env.n_agents):
        space = min(cap[j]-qbase[j], cap[j]+qbase[j])
        eps = min(1e-4, max(1e-8, .01*max(env.s_max[j], 1e-8)), .25*max(space, 0))
        eps_used.append(float(eps))
        if eps <= 1e-10:
            continue
        values = []
        for sign in [-1, 1]:
            restore(env, base)
            q = qbase.copy()
            q[j] += sign*eps
            ok = solve(env, p, q, failures, f'sensitivity_j{j}_{sign}', step, day)
            values.append(env._get_pv_bus_voltage().copy() if ok else None)
        if all(value is not None for value in values):
            sensitivity[:, j] = (values[1]-values[0])/(2*eps)
            available[j] = True
    slope_active = ((v > 1.05+1e-8) & (v < 1.06-1e-8) &
                    (command > -cap+1e-8) & (command < cap-1e-8))
    gate_derivative = -.0*cap
    gate_derivative[slope_active] = -cap[slope_active]/.05
    jac = gate_derivative[:, None]*sensitivity
    rho = float(np.max(np.abs(np.linalg.eigvals(jac)))) if np.all(available) else None
    restore(env, base)
    repeat = []
    old_q = qbase.copy()
    old_beta = None
    old_delta = None
    for i in range(20):
        # This diagnostic re-evaluates an anchored map, never accumulates Q.
        q, beta, _, _ = gated_action(env._get_pv_bus_voltage(), p, qbase, env.s_max)
        switch, delta = switching_diagnostics(beta, old_beta, old_delta)
        ok = solve(env, p, q, failures, f'anchored_gate_iteration_{i}', step, day)
        repeat.append(dict(iteration=i+1, pf_success=ok, max_delta_q=float(np.max(np.abs(q-old_q))),
                           beta_max=float(np.max(beta)), **switch,
                           max_v=float(np.max(env.powergrid.res_bus.vm_pu)) if ok else None))
        old_q, old_beta, old_delta = q.copy(), beta.copy(), delta.copy()
        if not ok:
            break
    result = dict(day=day, step=step, solver_checks=checks, derivative_available=available.tolist(),
                  sensitivity_dv_dq=sensitivity.tolist(), perturbation_mvar=eps_used,
                  slope_active=slope_active.tolist(), anchored_map_spectral_radius=rho,
                  gate_iterations=repeat,
                  limitation="Local finite-difference anchored action map; excludes DCC, sampling, and inverter dynamics; no global stability proof.")
    restore(env, base)
    return result


def run_job(payload):
    job, args = payload
    RUN_OPTIONS['numba'] = args.get('numba', True)
    job_dir = Path(args['out_dir']) / 'jobs' / job['job_id']
    script_sha = digest(__file__)
    if (job_dir / 'result.json').exists():
        prior = json.loads((job_dir / 'result.json').read_text(encoding='utf-8'))
        if (prior.get('job') == job and prior.get('script_sha256') == script_sha and
            prior.get('status') in ['completed', 'completed_with_pf_failures']):
            return {'job_id': job['job_id'], 'status': 'resumed'}
    started = time.monotonic()
    job_dir.mkdir(parents=True, exist_ok=True)
    json_write(job_dir / 'progress.json', {'status': 'running', 'job': job, 'pid': os.getpid()})
    failures, summaries, diagnostics = [], [], []
    try:
        PackedEnv, DCC, Droop, pp = get_classes(args['project_root'])
        import yaml
        config = yaml.safe_load((Path(args['project_root'])/'args/env_args/hybrid_voltage_control.yaml').read_text(encoding='utf-8'))['env_args']
        config.update(seed=job['seed'], reset_action=False, episode_limit=480,
                      residual_action_mode='none', residual_action_weight=0., droop_q_limit_ratio=.5)
        env = PackedEnv(job['scenario'], config)
        env.base_powergrid.line.loc[:, 'r_ohm_per_km'] *= job['r_factor']
        pdata = CACHE[job['scenario']]
        for di, day in enumerate(job['days']):
            rows = []
            ix = pdata['lookup'][day]
            env.powergrid = copy.deepcopy(env.base_powergrid)
            ctrl = DCC(delay=job['delay'], n_agents=env.n_agents, v_max=1.05,
                       graph_type='ring', dropout_prob=job['dropout'],
                       seed=int(np.random.SeedSequence([job['seed'], day, 738]).generate_state(1)[0]))
            droop = Droop(q_limit_ratio=.5)
            # Independent PV stream; identical across methods and other settings.
            rng_pv = np.random.default_rng(np.random.SeedSequence([job['seed'], day, 991]))
            previous_beta = previous_delta = None
            energy_clipped = 0.
            candidate = None
            start_step = job.get('start_step', 0)
            if start_step + job['max_steps'] > 480:
                raise ValueError('start_step + max_steps must stay within the selected 480-point day')
            peak_pv_step = int(np.argmax(np.sum(pdata['pv'][ix, start_step:start_step+job['max_steps']], axis=1)))+start_step
            methods = ['dcc'] if job['experiment']=='full_dcc_reference' else ['dcc','gated','local_volt_var']
            for step in range(start_step, start_step+job['max_steps']):
                env.steps = step
                mppt, clipped, _ = perturbed_mppt(pdata['pv'][ix, step], env.s_max,
                                                 job['pv_multiplier'], job['pv_sigma'], rng_pv)
                energy_clipped += float(clipped.sum())*.05
                env.p_mppt = mppt
                env.powergrid.load.loc[:, 'p_mw'] = pdata['load_p'][ix, step]
                env.powergrid.load.loc[:, 'q_mvar'] = pdata['load_q'][ix, step]
                before_ctrl = (ctrl.v_tp.copy(), ctrl.f.copy())
                ok, diag, history = dcc_step(env, ctrl, droop, job, failures, day, step)
                common = dict(day=day, step=step, timestamp=str(pdata['timestamps'][ix, step]))
                if not ok:
                    for method in methods:
                        rows.append(dict(**common, method=method, pf_success=False, dcc_iters=0))
                    env.powergrid = copy.deepcopy(env.base_powergrid)
                    ctrl.v_tp, ctrl.f = before_ctrl
                    previous_beta = previous_delta = None
                    continue
                base = snapshot(env)
                rows.append(dict(**common, method='dcc', pf_success=True, **diag, **metrics(env)))
                if job['diagnostics']:
                    selected = step == peak_pv_step if job['experiment'] == 'full_dcc_reference' else (
                        candidate is None or float(env.powergrid.res_bus.vm_pu.max()) > candidate[0])
                    if selected:
                        candidate = (float(env.powergrid.res_bus.vm_pu.max()), step, base, env.p_mppt.copy(), history)
                if job['experiment']=='full_dcc_reference':
                    continue
                p = env.p_actual.copy()
                qbase = env.powergrid.sgen.q_mvar.to_numpy(copy=True)
                v = env._get_pv_bus_voltage()
                q, beta, cap, command = gated_action(v, p, qbase, env.s_max)
                switch, delta = switching_diagnostics(beta, previous_beta, previous_delta)
                previous_beta, previous_delta = beta.copy(), delta.copy()
                ok_gate = solve(env, p, q, failures, 'gated', step, day)
                rows.append(dict(**common, method='gated', pf_success=ok_gate, **diag,
                                 voltage_before_max=float(base[0].res_bus.vm_pu.max()),
                                 q_dcc_abs_mean=float(np.mean(np.abs(qbase))),
                                 q_correction_abs_mean=float(np.mean(np.abs(q-qbase))),
                                 beta_mean=float(np.mean(beta)), beta_max=float(np.max(beta)),
                                 projection_fraction=float(np.mean(np.abs(command-q)>1e-12)), **switch,
                                 **(metrics(env) if ok_gate else {})))
                restore(env, base)
                qvv = conventional_volt_var(v, p, env.s_max)
                ok_vv = solve(env, p, qvv, failures, 'local_volt_var', step, day)
                rows.append(dict(**common, method='local_volt_var', pf_success=ok_vv, **diag,
                                 **(metrics(env) if ok_vv else {})))
                restore(env, base)
            for method in methods:
                summary = aggregate_day(rows, method, job['max_steps'], energy_clipped)
                summary.update({k:v for k,v in job.items() if k not in ['days', 'diagnostics', 'max_steps']})
                summary['day'] = day
                summaries.append(summary)
            if args['keep_timeseries'] or job['diagnostics'] or job['experiment']=='pilot' or (
                day in [904,865] and job['seed']==0 and job['dropout']==.5):
                csv_write(job_dir / f'day_{day}_timeseries.csv', rows)
            if candidate is not None:
                _, ds, base, mppt_selected, history = candidate
                env.p_mppt = mppt_selected
                point = operating_point_diagnostics(env, base, job, failures, day, ds)
                point['dcc_round_history'] = history
                diagnostics.append(point)
            json_write(job_dir / 'progress.json', {'status': 'running', 'job_id': job['job_id'],
                                                  'completed_days': di+1, 'total_days': len(job['days']),
                                                  'elapsed_sec': time.monotonic()-started, 'pf_failures': len(failures)})
        result = dict(job=job, status='completed_with_pf_failures' if failures else 'completed',
                      script_sha256=script_sha, solver=dict(algorithm='nr',numba=RUN_OPTIONS['numba'],
                                                            tolerance_mva=1e-8,max_iteration=100),
                      elapsed_sec=time.monotonic()-started, per_day=summaries,
                      pf_failures=failures, diagnostics=diagnostics,
                      runtime=dict(python=sys.version.split()[0], pandapower=pp.__version__, platform=platform.platform()))
        csv_write(job_dir/'per_day.csv', summaries)
        json_write(job_dir/'result.json', result)
        json_write(job_dir/'progress.json', {'status': result['status'], 'elapsed_sec': result['elapsed_sec'], 'pf_failures': len(failures)})
        return {'job_id': job['job_id'], 'status': result['status'], 'elapsed_sec': result['elapsed_sec']}
    except Exception:
        json_write(job_dir/'error.json', {'job': job, 'traceback': traceback.format_exc(),
                                         'elapsed_sec': time.monotonic()-started, 'pf_failures': failures})
        return {'job_id': job['job_id'], 'status': 'error', 'traceback': traceback.format_exc()[-1600:]}


def run(args):
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    jobs = manifest['jobs']
    if args.only_experiment:
        jobs = [j for j in jobs if j['experiment'] in args.only_experiment.split(',')]
    if args.job_index is not None:
        jobs = jobs[args.job_index:args.job_index+1]
    if args.limit_jobs:
        jobs = jobs[:args.limit_jobs]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_write(args.out_dir/'manifest.json', manifest)
    load_data(args.data_dir, {j['scenario'] for j in jobs})
    config = {'project_root': str(args.project_root), 'out_dir': str(args.out_dir),
              'keep_timeseries': args.keep_timeseries,'numba': not args.no_numba}
    if args.workers == 1:
        iterator = map(run_job, [(j, config) for j in jobs])
        for result in iterator:
            print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        # Linux fork shares preloaded arrays using copy-on-write. Windows spawn
        # would duplicate I/O; power-flow execution is expected on Linux server.
        if 'fork' not in mp.get_all_start_methods():
            raise RuntimeError("Use --workers 1 outside the Linux server")
        with mp.get_context('fork').Pool(processes=min(args.workers, 20)) as pool:
            for result in pool.imap_unordered(run_job, [(j, config) for j in jobs], chunksize=1):
                print(json.dumps(result, ensure_ascii=False), flush=True)
    summarize(args.out_dir)


METRICS = ['high_steps', 'low_steps', 'out_steps', 'max_v', 'min_v', 'mean_out_fraction',
           'curtailment_mwh', 'line_loss_mwh', 'q_abs_mvar', 'q_abs_mvarh', 'fairness_var',
           'jain_fairness', 'capacity_violation', 'gate_switches', 'beta_total_variation', 'beta_reversals']
SETTING_KEYS = ['scenario', 'experiment', 'rounds', 'dropout', 'delay', 'pv_sigma', 'r_factor', 'pv_multiplier']


def scopes_for(row):
    if row['scenario']=='case141':
        return ['top3']
    if row['experiment'] in ['communication','full_dcc_reference']:
        return ['top12','top3'] if row['day'] in CASE33_DAYS[:3] else ['top12']
    return ['top3']


def summarize(out_dir):
    out_dir = Path(out_dir)
    allrows, diagnostics, statuses = [], [], []
    manifest_path = out_dir/'manifest.json'
    expected_days = defaultdict(set)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for job in manifest['jobs']:
            methods = ['dcc'] if job['experiment']=='full_dcc_reference' else ['dcc','gated','local_volt_var']
            for day in job['days']:
                for scope in scopes_for({**job,'day':day}):
                    for method in methods:
                        key = tuple(job[k] for k in SETTING_KEYS)+(scope,job['seed'],method)
                        expected_days[key].add(day)
    for p in sorted((out_dir/'jobs').glob('*/result.json')):
        result = json.loads(p.read_text(encoding='utf-8'))
        allrows.extend(result['per_day'])
        diagnostics.extend({'job': result['job'], **d} for d in result['diagnostics'])
        statuses.append({'job_id': result['job']['job_id'], 'status': result['status'],
                         'elapsed_sec': result['elapsed_sec'], 'pf_failure_count': len(result['pf_failures'])})
    csv_write(out_dir/'per_day_results.csv', allrows)
    csv_write(out_dir/'job_status.csv', statuses)
    json_write(out_dir/'diagnostics.json', diagnostics)
    groups = defaultdict(list)
    for row in allrows:
        # Derive the preselected top3 subset from primary top12 data without rerunning.
        for scope in scopes_for(row):
            key = tuple(row[k] for k in SETTING_KEYS) + (scope, row['seed'], row['method'])
            groups[key].append(row)
    seeds = []
    for key in set(groups)|set(expected_days):
        rows = groups[key]
        record = dict(zip(SETTING_KEYS + ['scope','seed','method'], key))
        actual_days = {r['day'] for r in rows}
        wanted_days = expected_days.get(key, actual_days)
        complete = (actual_days==wanted_days and len(rows)==len(wanted_days) and bool(rows) and
                    all(r['complete'] for r in rows))
        record.update(days=len(rows), expected_days=len(wanted_days),
                      missing_days=len(wanted_days-actual_days),
                      successful_steps=sum(r['successful_steps'] for r in rows),
                      failed_steps=sum(r['failed_steps'] for r in rows), complete=complete)
        for metric in METRICS:
            values = [r[metric] for r in rows]
            if not values or any(v is None for v in values):
                record[metric] = None
            elif metric in ['max_v','capacity_violation']:
                record[metric] = max(values)
            elif metric=='min_v':
                record[metric] = min(values)
            elif metric.endswith('_steps') or metric.endswith('_mwh') or metric.endswith('_mvarh') or metric in ['gate_switches','beta_total_variation','beta_reversals']:
                record[metric] = sum(values)
            else:
                # Equal 480-sample days; weighted if there are failed samples.
                count = sum(r['successful_steps'] for r in rows)
                record[metric] = sum(r[metric]*r['successful_steps'] for r in rows)/count if count else None
        seeds.append(record)
    csv_write(out_dir/'per_seed_results.csv', seeds)
    grouped = defaultdict(list)
    for row in seeds:
        key = tuple(row[k] for k in SETTING_KEYS + ['scope','method'])
        grouped[key].append(row)
    statistical = []
    for key, rows in grouped.items():
        meta = dict(zip(SETTING_KEYS + ['scope','method'], key))
        complete = all(r['complete'] for r in rows)
        for metric in METRICS:
            values = [r[metric] for r in rows]
            ci = mean_t_ci(values) if complete and all(v is not None for v in values) else dict(n=len(rows), mean=None, sd=None, ci_low=None, ci_high=None)
            statistical.append(dict(**meta, metric=metric, complete=complete, **ci))
    csv_write(out_dir/'mean_ci_results.csv', statistical)
    pairs = defaultdict(dict)
    for row in seeds:
        key = tuple(row[k] for k in SETTING_KEYS + ['scope','seed'])
        pairs[key][row['method']] = row
    effects = defaultdict(list)
    incomplete = set()
    for key, methods in pairs.items():
        if 'dcc' not in methods:
            continue
        for comparison in ['gated','local_volt_var']:
            if comparison not in methods:
                continue
            for metric in METRICS:
                ekey = key[:-1]+(comparison,metric)
                a,b = methods[comparison],methods['dcc']
                if not(a['complete'] and b['complete']) or a[metric] is None or b[metric] is None:
                    incomplete.add(ekey)
                else:
                    effects[ekey].append(a[metric]-b[metric])
    paired = []
    for key in sorted(set(effects)|incomplete):
        meta = dict(zip(SETTING_KEYS+['scope','comparison','metric'],key))
        ci = mean_t_ci(effects[key]) if key not in incomplete else dict(n=len(effects[key]),mean=None,sd=None,ci_low=None,ci_high=None)
        paired.append(dict(**meta, effect_direction='comparison minus dcc', complete=key not in incomplete, **ci))
    csv_write(out_dir/'paired_effect_ci.csv', paired)
    print(f"Summarized {len(statuses)} jobs, {len(allrows)} day-method records", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare-data','manifest','run','summarize'])
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent/'packed_data')
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parent/'revision_manifest.json')
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent.parent/'results')
    parser.add_argument('--primary-seeds', type=int, default=10)
    parser.add_argument('--secondary-seeds', type=int, default=3)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--pilot-steps', type=int, default=480)
    parser.add_argument('--pilot-start', type=int, default=0, help='CSV offset within selected day, e.g. 200 for midday pilot')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--only-experiment', default='')
    parser.add_argument('--job-index', type=int)
    parser.add_argument('--limit-jobs', type=int)
    parser.add_argument('--keep-timeseries', action='store_true')
    parser.add_argument('--no-numba', action='store_true', help='Disable accelerated NR; diagnostics always compare both modes')
    args = parser.parse_args()
    if args.command=='prepare-data':
        prepare_data(args)
    elif args.command=='manifest':
        make_manifest(args)
    elif args.command=='run':
        run(args)
    else:
        summarize(args.out_dir)


if __name__=='__main__':
    main()
