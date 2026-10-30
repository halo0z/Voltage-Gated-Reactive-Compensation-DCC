"""Read archived JSON/CSV only; derive representative-day process evidence.

No project imports, power-flow execution, training, network access, or old-file writes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
WORK = OUT.parent
DT_MIN = 3
N_EXPECTED = 480
Q_TOL = 1e-12
METHODS = ("dcc", "gated", "local_volt_var")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def finite(v):
    return isinstance(v, (float, int)) and math.isfinite(v)


def sumdiff(a, b):
    assert len(a) == len(b)
    return math.fsum(abs(x - y) for x, y in zip(a, b))


def event_rows(values, source_rows, case, day, method, kind):
    """None is unknown; never connect positive runs across unknown steps."""
    runs = []
    i = 0
    while i < N_EXPECTED:
        if values[i] is not True:
            i += 1
            continue
        start = i
        while i + 1 < N_EXPECTED and values[i + 1] is True:
            i += 1
        end = i
        runs.append(dict(scenario=case, day=day, method=method, event_type=kind,
                         episode_index=len(runs) + 1, start_step=start, end_step=end,
                         samples=end-start+1, occupied_minutes=(end-start+1)*DT_MIN,
                         endpoint_span_minutes=(end-start)*DT_MIN,
                         start_relative_minute=start*DT_MIN,
                         end_relative_minute=end*DT_MIN,
                         start_timestamp=source_rows[start]["timestamp"],
                         end_timestamp=source_rows[end]["timestamp"],
                         unknown_before=start > 0 and values[start-1] is None,
                         unknown_after=end < N_EXPECTED-1 and values[end+1] is None,
                         touches_observation_boundary=start == 0 or end == N_EXPECTED-1))
        i += 1
    return runs


def main():
    for name in ("tables", "source_data", "sections"):
        (OUT/name).mkdir(exist_ok=True)
    definitions = {
        "scope": "Existing detailed representative-day JSON/CSV only. No power flow is run.",
        "protocol": {"rounds": 3, "dropout": 0.5, "communication_seed": 0, "delay_rounds": 0,
                     "method_version": "supplementary unmasked static paired repair"},
        "sample_axis": "step 0..479; relative t=3*step minutes=0.05*step hours; first stored timestamp is 00:03 and final timestamp next-day 00:00. Relative zero means first recorded sample, not midnight.",
        "hv": "pf_success and unrounded max_v>1.05. Failed/missing/nonfinite voltage is unknown, never False.",
        "lv": "pf_success and unrounded min_v<0.95; may coexist with HV.",
        "episode": "A maximal consecutive sequence of True samples at step distance 1. Unknown breaks a run. Full-day episode counts/longest are unresolved for incomplete methods; observed-run descriptors are separately labelled.",
        "duration": "Occupied-sample duration = n*3 minutes; endpoint span=(n-1)*3 minutes. Neither estimates physical transient settling time.",
        "first_hv": "Minimum step with HV; relative minutes=3*step. No event is NA, not zero. For incomplete methods only first observed HV is available.",
        "gate_time_fraction": "Count(beta_max>0)/480 for the gated method, from stored pre-correction gate coefficients. Denominator is all 480 expected network samples, not successful HV samples or active-agent samples.",
        "first_gate": "Minimum step with stored beta_max>0. beta_max>0 identifies any positive gate coefficient, distinct from an actual projected command change.",
        "per_agent_gate_fraction": "Per-agent beta was not stored directly. For these two days only, recover beta_i=(q_dcc_i-q_gated_i)/cap_i after verifying cap_i>0 and zero projection at every sample. Validate recovered means/maxima against stored beta_mean/beta_max. Count recovered beta_i>1e-12 over 480*N; also supply active-agent denominator. Recovery is conditional on these verified facts and cannot be assumed for projected or zero-capacity records.",
        "changed_command_agent_fraction": "sum_{t,i} 1(|q_gated[i,t]-q_dcc[i,t]|>1e-12 MVAr)/(480*N); separately report denominator restricted to p_mppt>1e-6 AND cap>1e-12. This is realized command-change occupancy, not beta-gate occupancy.",
        "q_tv": "TV_Q=sum_{t=1}^{479}sum_i|q_i,t-q_i,t-1| [MVAr], with all original agents, only consecutive successful finite vectors. No boundary link to preceding/following day. Full TV only if all 479 adjacencies exist. Incomplete localVV: full TV unresolved, contiguous-success partial TV shown separately; never reconnect across failures.",
        "q_field": "per_agent_q is the successful command passed into the static solve and retained by metrics; failed localVV rows have no stored vector.",
        "same_sample_pairing": "Match scenario/day/step/seed and common DCC P; pre=DCC, post=gated at the same operating input, not next sample. Count pre-HV/post-safe, residual HV, newly-HV and common-sample LV. No recovery time is inferred.",
        "failure": "A solver failure is unknown voltage and missing executed-Q vector. Record expected/actual/missing/failed separately; complete-day counts, energies, peaks, and TV are unresolved when any required sample fails.",
        "energy": "Stored per-step line_loss_mwh and curtailment_mwh are already MW*0.05h; sum once, do not multiply a second time.",
        "eligibility": "active utilization condition p_mppt>1e-6 MW and Qcap>1e-12 MVAr; all-agent command TV includes every inverter, also night/off agents. The supplementary gate itself has no active-PV mask."
    }
    # Write definitions before any derived numeric summary is calculated.
    dump(OUT/"tables/f5_metric_definitions.json", definitions)
    manifests, summaries, processes, pairs, episodes, normalized, agents, intervals, reconstructed = [], [], [], [], [], [], [], [], []
    checks = []
    for case, day in (("case33", 904), ("case141", 865)):
        jp = WORK/f"results/dynamic_detail/{case}_day{day}_dynamic_detail.json"
        cp = jp.with_suffix(".csv")
        hashes = {str(p): digest(p) for p in (jp, cp, WORK/"code/run_dynamic_detail.py", WORK/"code/revision_math.py")}
        d = json.loads(jp.read_text(encoding="utf-8"))
        rows = d["per_step"]
        assert len(rows) == 3*N_EXPECTED and d["expected_steps_per_method"] == N_EXPECTED
        index = {(r["method"], r["step"]): r for r in rows}
        assert len(index) == len(rows)
        csvrows = list(csv.DictReader(cp.open(encoding="utf-8-sig", newline="")))
        ci = {(r["method"], int(r["step"])): r for r in csvrows}
        assert set(ci) == set(index)
        for k, r in index.items():
            cr = ci[k]
            assert (cr["pf_success"].lower() == "true") == r["pf_success"]
            for field in ("max_v", "min_v", "beta_max", "beta_mean", "per_agent_q", "per_agent_p_actual", "per_agent_cap"):
                if field in r and r[field] is not None:
                    x = json.loads(cr[field]) if isinstance(r[field], list) else float(cr[field])
                    assert x == r[field], (k, field)
        stored_timestamps = [datetime.fromisoformat(index[("dcc", t)]["timestamp"]) for t in range(N_EXPECTED)]
        assert all((b-a).total_seconds() == 180 for a,b in zip(stored_timestamps, stored_timestamps[1:]))
        n_agents = len(index[("dcc", 0)]["per_agent_q"])
        assert n_agents == (6 if case == "case33" else 22)
        pmax, capmax, vmax, qmeanmax = 0.,0.,0.,0.
        recovered_beta_mean_error = recovered_beta_max_error = 0.
        min_cap = math.inf
        min_positive_beta = math.inf
        reconstructed_gate_count = reconstructed_active_gate_count = 0
        for method in METHODS:
            block = [index[(method,t)] for t in range(N_EXPECTED)]
            success = [r["pf_success"] and finite(r.get("max_v")) and finite(r.get("min_v")) for r in block]
            complete = all(success)
            hv = [r["max_v"] > 1.05 if ok else None for r,ok in zip(block, success)]
            lv = [r["min_v"] < 0.95 if ok else None for r,ok in zip(block, success)]
            hev = event_rows(hv,block,case,day,method,"HV_any_bus")
            lev = event_rows(lv,block,case,day,method,"LV_any_bus")
            fail = event_rows([not v for v in success],block,case,day,method,"solver_failure")
            episodes.extend(hev+lev+fail)
            first = next((t for t,v in enumerate(hv) if v is True), None)
            tv_parts = []
            for t in range(1,N_EXPECTED):
                a,b=block[t-1],block[t]
                good = success[t-1] and success[t] and "per_agent_q" in a and "per_agent_q" in b
                val = sumdiff(a["per_agent_q"], b["per_agent_q"]) if good else None
                if good: tv_parts.append(val)
                intervals.append(dict(scenario=case,day=day,method=method,start_step=t-1,end_step=t,
                                      valid_adjacent_q_pair=good,q_absolute_change_mvar=val))
            assert not complete or len(tv_parts) == 479
            observed_hv=sum(v is True for v in hv)
            observed_lv=sum(v is True for v in lv)
            s=dict(scenario=case,day=day,method=method,rounds=3,dropout=.5,seed=0,
                   n_agents=n_agents,expected_steps=480,actual_steps=len(block),missing_steps=0,
                   successful_steps=sum(success),failed_steps=480-sum(success),
                   full_day_status="complete" if complete else "unresolved_due_to_solver_failures",
                   first_hv_step=first if complete else None,
                   first_hv_relative_minute=3*first if complete and first is not None else None,
                   first_hv_timestamp=block[first]["timestamp"] if complete and first is not None else None,
                   hv_samples=observed_hv if complete else None,lv_samples=observed_lv if complete else None,
                   hv_episode_count=len(hev) if complete else None,
                   longest_hv_samples=max((v["samples"] for v in hev),default=0) if complete else None,
                   longest_hv_occupied_minutes=max((v["occupied_minutes"] for v in hev),default=0) if complete else None,
                   longest_hv_endpoint_span_minutes=max((v["endpoint_span_minutes"] for v in hev),default=0) if complete else None,
                   max_v=max(r["max_v"] for r,ok in zip(block,success) if ok) if complete else None,
                   min_v=min(r["min_v"] for r,ok in zip(block,success) if ok) if complete else None,
                   q_tv_mvar=math.fsum(tv_parts) if complete else None,
                   q_tv_valid_adjacent_pairs=len(tv_parts),q_tv_expected_adjacent_pairs=479,
                   observed_hv_samples=observed_hv,observed_lv_samples=observed_lv,
                   observed_first_hv_step=first,
                   observed_hv_run_count=len(hev),
                   observed_longest_hv_samples=max((v["samples"] for v in hev),default=0),
                   observed_q_tv_contiguous_success_mvar=math.fsum(tv_parts),
                   line_loss_mwh=math.fsum(r["line_loss_mwh"] for r in block) if complete else None,
                   curtailment_mwh=math.fsum(r["curtailment_mwh"] for r in block) if complete else None,
                   interpretation="Complete selected-day descriptor; not an independent statistical replicate" if complete else "Successful segments only; full-day metrics unresolved and excluded from full-day comparisons")
            summaries.append(s)
            for t,r in enumerate(block):
                nr={k:r.get(k) for k in ("scenario","day","method","step","timestamp","pf_success","max_v","min_v","beta_mean","beta_max","q_correction_abs_mean","q_abs_sum_mvar","q_signed_sum_mvar","active_agents","q_utilization_active_mean","q_utilization_active_max","line_loss_mwh","curtailment_mwh")}
                nr.update(relative_minute=t*3,relative_hour=t*.05,hv=hv[t],lv=lv[t],n_agents=n_agents)
                normalized.append(nr)
                if success[t]:
                    for i,(q,p,c,mppt) in enumerate(zip(r["per_agent_q"],r["per_agent_p_actual"],r["per_agent_cap"],r["per_agent_p_mppt"])):
                        agents.append(dict(scenario=case,day=day,method=method,step=t,agent_index=i,
                                           q_mvar=q,p_actual_mw=p,qcap_mvar=c,p_mppt_mw=mppt,
                                           active_for_utilization=mppt>1e-6 and c>1e-12))
        db=[index[("dcc",t)] for t in range(480)]
        gb=[index[("gated",t)] for t in range(480)]
        assert all(r["pf_success"] for r in db+gb)
        ga=[r["beta_max"]>0 for r in gb]
        ge=event_rows(ga,gb,case,day,"gated","any_gate_beta_positive")
        episodes.extend(ge)
        firstg=next((t for t,v in enumerate(ga) if v),None)
        changed_all=changed_active=active_den=0
        gate_q_correction_tv=[]
        corrections=[]
        for t,(a,b) in enumerate(zip(db,gb)):
            pmax=max(pmax,max(abs(x-y) for x,y in zip(a["per_agent_p_actual"],b["per_agent_p_actual"])))
            capmax=max(capmax,max(abs(x-y) for x,y in zip(a["per_agent_cap"],b["per_agent_cap"])))
            vmax=max(vmax,abs(a["max_v"]-b["voltage_before_max"]),abs(a["min_v"]-b["voltage_before_min"]))
            dq=[x-y for x,y in zip(b["per_agent_q"],a["per_agent_q"])]
            corrections.append(dq)
            assert b["projection_fraction"] == 0
            assert all(c > 0 for c in a["per_agent_cap"])
            rec_beta=[-x/c for x,c in zip(dq,a["per_agent_cap"])]
            assert all(-1e-12 <= v <= .2+1e-12 for v in rec_beta)
            min_cap=min(min_cap,min(a["per_agent_cap"]))
            min_positive_beta=min(min_positive_beta,min((v for v in rec_beta if v>1e-12),default=math.inf))
            recovered_beta_mean_error=max(recovered_beta_mean_error,abs(math.fsum(rec_beta)/n_agents-b["beta_mean"]))
            recovered_beta_max_error=max(recovered_beta_max_error,abs(max(rec_beta)-b["beta_max"]))
            qmeanmax=max(qmeanmax,abs(math.fsum(abs(x) for x in dq)/n_agents-b["q_correction_abs_mean"]))
            active=[p>1e-6 and c>1e-12 for p,c in zip(a["per_agent_p_mppt"],a["per_agent_cap"])]
            reconstructed_gate_count+=sum(v>1e-12 for v in rec_beta)
            reconstructed_active_gate_count+=sum(v>1e-12 and ok for v,ok in zip(rec_beta,active))
            changed_all+=sum(abs(x)>Q_TOL for x in dq)
            changed_active+=sum(abs(x)>Q_TOL and ok for x,ok in zip(dq,active))
            active_den+=sum(active)
            pre=a["max_v"]>1.05
            post=b["max_v"]>1.05
            pairs.append(dict(scenario=case,day=day,step=t,timestamp=a["timestamp"],relative_minute=3*t,
                              pre_max_v=a["max_v"],post_max_v=b["max_v"],pre_min_v=a["min_v"],post_min_v=b["min_v"],
                              pre_hv=pre,post_hv=post,pre_lv=a["min_v"]<.95,post_lv=b["min_v"]<.95,
                              beta_any_positive=ga[t],realized_q_change_agent_count=sum(abs(x)>Q_TOL for x in dq),
                              realized_abs_q_correction_sum_mvar=math.fsum(abs(x) for x in dq),
                              same_sample_max_voltage_change_pu=b["max_v"]-a["max_v"]))
            for i,v in enumerate(rec_beta):
                reconstructed.append(dict(scenario=case,day=day,method="gated_reconstructed_beta",step=t,agent_index=i,
                                   reconstructed_beta=v,beta_positive=v>1e-12,
                                   active_for_utilization=active[i],
                                   reconstruction_condition="cap>0 and no interval projection, verified for this day"))
        for a,b in zip(corrections,corrections[1:]): gate_q_correction_tv.append(sumdiff(a,b))
        pp=[p for p in pairs if p["scenario"]==case]
        processes.append(dict(scenario=case,day=day,method="gated_unmasked_static_paired",expected_samples=480,
                              successful_paired_samples=480,first_gate_step=firstg,
                              first_gate_relative_minute=3*firstg if firstg is not None else None,
                              first_gate_timestamp=gb[firstg]["timestamp"] if firstg is not None else None,
                              gate_active_time_samples=sum(ga),gate_active_time_denominator=480,
                              gate_active_time_fraction=sum(ga)/480,
                              gate_episode_count=len(ge),longest_gate_samples=max(v["samples"] for v in ge),
                              changed_command_agent_samples=changed_all,all_agent_sample_denominator=480*n_agents,
                              changed_command_all_agent_fraction=changed_all/(480*n_agents),
                              changed_command_active_agent_samples=changed_active,active_agent_sample_denominator=active_den,
                              changed_command_active_agent_fraction=changed_active/active_den,
                              reconstructed_beta_gate_agent_samples=reconstructed_gate_count,
                              reconstructed_beta_gate_all_agent_fraction=reconstructed_gate_count/(480*n_agents),
                              reconstructed_beta_gate_active_agent_samples=reconstructed_active_gate_count,
                              reconstructed_beta_gate_active_agent_fraction=reconstructed_active_gate_count/active_den,
                              reconstructed_beta_gate_definition="(QDCC-Qgated)/cap; valid only under verified cap>0 and zero projection. Numerical-positive threshold 1e-12; smallest observed positive beta is reported in verification.",
                              pre_hv_samples=sum(p["pre_hv"] for p in pp),post_hv_samples=sum(p["post_hv"] for p in pp),
                              same_sample_pre_hv_post_nonhv=sum(p["pre_hv"] and not p["post_hv"] for p in pp),
                              same_sample_pre_hv_post_hv=sum(p["pre_hv"] and p["post_hv"] for p in pp),
                              same_sample_new_hv=sum(not p["pre_hv"] and p["post_hv"] for p in pp),
                              pre_lv_samples=sum(p["pre_lv"] for p in pp),post_lv_samples=sum(p["post_lv"] for p in pp),
                              q_correction_tv_mvar=math.fsum(gate_q_correction_tv),
                              q_correction_tv_definition="sum across 479 adjacent samples of L1 change of (q_gated-q_dcc); not TV_Q of the total gated command",
                              interpretation="Single selected day, seed0, same-sample static correction; no physical settling-time inference"))
        assert pmax==0 and capmax==0 and vmax<1e-12 and qmeanmax<1e-12
        assert reconstructed_gate_count==changed_all and reconstructed_active_gate_count==changed_active
        assert recovered_beta_mean_error < 1e-12 and recovered_beta_max_error < 1e-12
        for path,h in hashes.items():
            assert digest(Path(path))==h
            manifests.append(dict(source_path=path,sha256=h))
        source_copy=OUT/f"source_data/f5_{case}_day{day}_original_dynamic_detail.json"
        shutil.copyfile(jp,source_copy)
        assert digest(source_copy)==hashes[str(jp)]
        checks.append(dict(scenario=case,day=day,rows=len(rows),unique_keys=len(index),csv_json_exact_fields_match=True,
                           timestamps_are_180s_apart=True,first_timestamp=stored_timestamps[0].isoformat(sep=" "),
                           last_timestamp=stored_timestamps[-1].isoformat(sep=" "),
                           max_p_pair_difference_mw=pmax,max_qcap_pair_difference_mvar=capmax,
                           max_stored_pre_voltage_difference_pu=vmax,max_qcorrection_mean_difference_mvar=qmeanmax,
                           minimum_qcap_mvar=min_cap,maximum_projection_fraction=0,
                           minimum_positive_reconstructed_beta=min_positive_beta,
                           max_reconstructed_beta_mean_error=recovered_beta_mean_error,
                           max_reconstructed_beta_max_error=recovered_beta_max_error,
                           reconstructed_beta_positive_count_matches_changed_q_count=True,
                           raw_source_copy_sha256_match=True))
    csv_write(OUT/"tables/f5_representative_day_process_summary.csv",summaries)
    csv_write(OUT/"tables/f5_gate_and_same_sample_pair_summary.csv",processes)
    csv_write(OUT/"tables/f5_episode_intervals.csv",episodes)
    csv_write(OUT/"tables/f5_q_tv_adjacent_intervals.csv",intervals)
    csv_write(OUT/"source_data/f5_normalized_step_source.csv",normalized)
    csv_write(OUT/"source_data/f5_normalized_agent_source.csv",agents)
    csv_write(OUT/"source_data/f5_reconstructed_beta_source.csv",reconstructed)
    csv_write(OUT/"source_data/f5_same_sample_prepost_source.csv",pairs)
    unique={r["source_path"]:r for r in manifests}
    dump(OUT/"tables/f5_source_hashes_and_verification.json",dict(definitions_file="f5_metric_definitions.json",
                                                               sources=list(unique.values()),checks=checks,
                                                               results=summaries,gate_process=processes,
                                                               no_power_flow_executed=True))
    print(json.dumps(dict(summary=summaries,gate_process=processes,checks=checks),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
