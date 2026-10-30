"""Independent NumPy check of saved F5 process tables; no project imports."""
import csv
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parents[1]
work = out.parent
summary = list(csv.DictReader((out/"tables/f5_representative_day_process_summary.csv").open(encoding="utf-8-sig")))
checks = []
for case, day in (("case33", 904), ("case141", 865)):
    obj = json.loads((work/f"results/dynamic_detail/{case}_day{day}_dynamic_detail.json").read_text(encoding="utf-8"))
    for method in ("dcc", "gated", "local_volt_var"):
        rows = sorted((r for r in obj["per_step"] if r["method"] == method), key=lambda r:r["step"])
        tab = next(s for s in summary if s["scenario"] == case and int(s["day"]) == day and s["method"] == method)
        ok = np.array([r["pf_success"] for r in rows])
        hv = np.array([r.get("max_v", 0)>1.05 if r["pf_success"] else False for r in rows])
        lv = np.array([r.get("min_v", 1)<.95 if r["pf_success"] else False for r in rows])
        assert all(r["high_step"] == int(hv[i]) and r["low_step"] == int(lv[i]) for i,r in enumerate(rows) if r["pf_success"])
        padded = np.diff(np.r_[False, hv, False].astype(int))
        starts, ends = np.flatnonzero(padded==1), np.flatnonzero(padded==-1)
        longest = max(ends-starts, default=0)
        n = len(next(r["per_agent_q"] for r in rows if r["pf_success"]))
        q = np.array([r.get("per_agent_q", [np.nan]*n) for r in rows])
        good = ok[:-1]&ok[1:]
        tv = np.abs(np.diff(q,axis=0)[good]).sum()
        assert np.isclose(tv,float(tab["observed_q_tv_contiguous_success_mvar"]),rtol=0,atol=1e-11)
        assert len(starts)==int(tab["observed_hv_run_count"])
        assert longest==int(tab["observed_longest_hv_samples"])
        assert hv.sum()==int(tab["observed_hv_samples"]) and lv.sum()==int(tab["observed_lv_samples"])
        assert good.sum()==int(tab["q_tv_valid_adjacent_pairs"])
        if not ok.all():
            assert all(tab[k]=="" for k in ("hv_samples","lv_samples","hv_episode_count","max_v","min_v","q_tv_mvar","line_loss_mwh","curtailment_mwh"))
        checks.append(dict(scenario=case,day=day,method=method,stored_high_low_flags_match=True,
                           independent_transition_count_match=True,independent_numpy_q_tv_match=True,
                           q_tv_numpy_mvar=float(tv),q_tv_valid_adjacent_pairs=int(good.sum()),
                           incomplete_full_day_metrics_remain_blank=not ok.all()))
result=dict(passed=True,checks=checks,limitations="Independent arithmetic verification only; no physical solve or new experiment.")
process=list(csv.DictReader((out/"tables/f5_gate_and_same_sample_pair_summary.csv").open(encoding="utf-8-sig")))
beta_checks=[]
for case,day in (("case33",904),("case141",865)):
    obj=json.loads((work/f"results/dynamic_detail/{case}_day{day}_dynamic_detail.json").read_text(encoding="utf-8"))
    block={m:sorted((r for r in obj["per_step"] if r["method"]==m),key=lambda r:r["step"]) for m in ("dcc","gated")}
    q0=np.array([r["per_agent_q"] for r in block["dcc"]])
    qg=np.array([r["per_agent_q"] for r in block["gated"]])
    c=np.array([r["per_agent_cap"] for r in block["dcc"]])
    cg=np.array([r["per_agent_cap"] for r in block["gated"]])
    p0=np.array([r["per_agent_p_actual"] for r in block["dcc"]])
    pg=np.array([r["per_agent_p_actual"] for r in block["gated"]])
    assert np.array_equal(p0,pg) and np.array_equal(c,cg) and (c>0).all()
    assert max(r["projection_fraction"] for r in block["gated"])==0
    beta=(q0-qg)/c
    saved_mean=np.array([r["beta_mean"] for r in block["gated"]])
    saved_max=np.array([r["beta_max"] for r in block["gated"]])
    assert np.max(np.abs(beta.mean(axis=1)-saved_mean))<1e-12
    assert np.max(np.abs(beta.max(axis=1)-saved_max))<1e-12
    count_by_tol={str(tol):int((beta>tol).sum()) for tol in (0,1e-14,1e-12,1e-10,1e-8)}
    assert len(set(count_by_tol.values()))==1
    qcount_by_tol={str(tol):int((np.abs(q0-qg)>tol).sum()) for tol in (0,1e-14,1e-12,1e-10,1e-8)}
    assert len(set(qcount_by_tol.values()))==1
    rec=next(r for r in process if r["scenario"]==case)
    assert int(rec["reconstructed_beta_gate_agent_samples"])==count_by_tol["0"]
    assert int(rec["changed_command_agent_samples"])==qcount_by_tol["0"]
    beta_checks.append(dict(scenario=case,day=day,all_qcap_positive=True,zero_projection=True,shared_baseline_p=True,
                            reconstructed_beta_count_by_threshold=count_by_tol,
                            changed_q_count_by_mvar_threshold=qcount_by_tol,
                            minimum_positive_beta=float(beta[beta>0].min()),
                            minimum_positive_abs_q_change_mvar=float(np.abs(q0-qg)[np.abs(q0-qg)>0].min()),
                            recovered_mean_max_match=True))
result["beta_reconstruction_checks"]=beta_checks
target=out/"tables/f5_independent_arithmetic_verification_v2.json"
with target.open("x",encoding="utf-8") as f:
    json.dump(result,f,ensure_ascii=False,indent=2)
    f.write("\n")
print(json.dumps(result,ensure_ascii=False,indent=2))
