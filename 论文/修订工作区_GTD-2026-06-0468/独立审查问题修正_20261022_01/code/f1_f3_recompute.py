"""Read archived evidence only; never import or execute a power-flow solver."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
import numpy as np

OUT = Path(__file__).resolve().parents[1]
W = OUT.parent
R = W.parent.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


inputs = [W / "results/diagnostics.json", W / "code/run_revision_validation.py",
          W / "code/revision_math.py", W / "transfer/packed_data/data_manifest.json",
          R / "environments/var_voltage_control/hybrid_voltage_control_env.py",
          R / "论文/初稿/WileyDesign/已投稿-初稿latex/Optimal-Design-layout.tex",
          W / "修订工作核对报告_GTD-2026-06-0468.docx",
          W / "GTD修订内容与审稿回应汇总.docx",
          R / "REVIEW_GTD-2026-06-0468.md"]
inputs += sorted(W.glob("0[0-5]_*.md"))
points = json.loads(inputs[0].read_text(encoding="utf-8"))
packed = {}
pv_records = []
for scenario in ("case33", "case141"):
    path = W / f"transfer/packed_data/{scenario}_selected.npz"
    inputs.append(path)
    with np.load(path, allow_pickle=False) as source:
        packed[scenario] = {k: source[k].copy() for k in source.files}
    p = packed[scenario]
    for index, day in enumerate(p["days"]):
        totals = p["pv"][index].sum(axis=1)
        for step, total in enumerate(totals):
            pv_records.append({"scenario": scenario, "day": int(day), "step": step,
                               "timestamp": str(p["timestamps"][index, step]),
                               "total_available_pv_mw": float(total)})

summary = []
iteration_rows = []
solver_rows = []
selection_rows = []
voltage_records = []
for point_index, point in enumerate(points, 1):
    job = point["job"]
    scenario, day, step = job["scenario"], point["day"], point["step"]
    source = packed[scenario]
    day_index = int(np.flatnonzero(source["days"] == day)[0])
    totals = source["pv"][day_index].sum(axis=1)
    first, last = job["start_step"], job["start_step"] + job["max_steps"]
    pv_peak = int(np.argmax(totals[first:last])) + first
    timeseries = W / f"results/jobs/{job['job_id']}/day_{day}_timeseries.csv"
    inputs.append(timeseries)
    with timeseries.open(encoding="utf-8-sig", newline="") as stream:
        dcc_rows = [row for row in csv.DictReader(stream) if row["method"] == "dcc"]
    dcc_rows.sort(key=lambda row: int(row["step"]))
    good = [row for row in dcc_rows if row["pf_success"].lower() == "true"]
    maximum = max(float(row["max_v"]) for row in good)
    max_step = next(int(row["step"]) for row in good if float(row["max_v"]) == maximum)
    if job["experiment"] == "gate_diagnostics":
        for row in dcc_rows:
            voltage_records.append({"scenario": scenario, "day": day, "step": int(row["step"]),
                                    "timestamp": row["timestamp"], "pf_success": row["pf_success"],
                                    "max_v_pu": row["max_v"], "job_id": job["job_id"]})
        selected_correctly = step == max_step
        selection_rule = "first_argmax_daily_DCC_max_bus_voltage"
        iterations = point["gate_iterations"]
        assert [row["iteration"] for row in iterations] == list(range(1, 21))
        for row in iterations:
            iteration_rows.append({"scenario": scenario, "day": day, "step": step,
                                   "job_id": job["job_id"], **row})
        summary.append({"scenario": scenario, "day": day, "step": step,
                        "iterations": len(iterations),
                        "successful_iterations": sum(bool(row["pf_success"]) for row in iterations),
                        "final_gate_switches": iterations[-1]["gate_switches"],
                        "cumulative_gate_switches": sum(row["gate_switches"] for row in iterations),
                        "final_beta_reversals": iterations[-1]["beta_reversals"],
                        "cumulative_beta_reversals": sum(row["beta_reversals"] for row in iterations),
                        "final_beta_total_variation": iterations[-1]["beta_total_variation"],
                        "cumulative_beta_total_variation": sum(row["beta_total_variation"] for row in iterations),
                        "final_max_delta_q_mvar": iterations[-1]["max_delta_q"],
                        "local_anchored_map_spectral_radius": point["anchored_map_spectral_radius"],
                        "first_iteration_counts_zero": iterations[0]["gate_switches"] == 0 and iterations[0]["beta_reversals"] == 0})
    else:
        selected_correctly = step == pv_peak
        selection_rule = "first_argmax_daily_total_available_PV"
    selection_rows.append({"point_index": point_index, "scenario": scenario, "day": day,
                           "experiment": job["experiment"], "job_id": job["job_id"],
                           "rounds": job["rounds"], "dropout": job["dropout"], "delay": job["delay"],
                           "selected_step": step, "selected_timestamp": str(source["timestamps"][day_index, step]),
                           "pv_total_peak_step": pv_peak,
                           "dcc_voltage_peak_step": max_step,
                           "selected_equals_pv_peak": step == pv_peak,
                           "selection_rule": selection_rule, "selection_rule_pass": selected_correctly,
                           "daily_expected_steps": job["max_steps"], "daily_dcc_rows": len(dcc_rows),
                           "daily_dcc_successes": len(good)})
    for check_index, check in enumerate(point["solver_checks"], 1):
        solver_rows.append({"point_index": point_index, "scenario": scenario, "day": day,
                            "experiment": job["experiment"], "step": step,
                            "check_index": check_index, **check})

assert len(points) == 21 and len(solver_rows) == 63
assert Counter(row["experiment"] for row in selection_rows) == {"full_dcc_reference": 15, "gate_diagnostics": 6}
assert all(row["selection_rule_pass"] for row in selection_rows)
assert all(row["pf_success"] for row in solver_rows)
assert all(row["daily_expected_steps"] == row["daily_dcc_rows"] == row["daily_dcc_successes"] == 480 for row in selection_rows)
write_csv(OUT / "tables/F1_repeated_map_summary.csv", summary)
write_csv(OUT / "source_data/F1_repeated_map_120_iterations.csv", iteration_rows)
write_csv(OUT / "tables/F2_solver_point_selection_21.csv", selection_rows)
write_csv(OUT / "source_data/F2_solver_checks_63.csv", solver_rows)
write_csv(OUT / "source_data/F2_daily_total_PV_7200.csv", pv_records)
write_csv(OUT / "source_data/F2_DCC_voltage_selection_2880.csv", voltage_records)
premises = [
    {"premise": "fixed_baseline_capacity_eligibility_and_external_state", "requirement": "fix q_DCC,p,S,a,loads,topology,other_regulators within repetition", "evidence_status": "diagnostic anchors fixed; no time-varying stability implication"},
    {"premise": "nonempty_complete_domain", "requirement": "nonempty closed K subset of finite-dimensional reactive command space; infinity-norm metric", "evidence_status": "not constructed or validated for studied repeated map"},
    {"premise": "single_valued_AC_solution_branch", "requirement": "specify one AC branch F(q) existing for every q in K", "evidence_status": "finite solver agreement does not establish branch existence throughout K"},
    {"premise": "self_map", "requirement": "T(K) subset K", "evidence_status": "not verified; clipping ensures capacity box membership only"},
    {"premise": "uniform_same_norm_Lipschitz", "requirement": "for every q,r in K, ||F(q)-F(r)||inf <= LF||q-r||inf", "evidence_status": "not verified by local finite differences or pointwise spectral radius"},
    {"premise": "strict_uniform_contraction", "requirement": "LF max_i(a_i c_i k/m) < 1 uniformly on K", "evidence_status": "not verified; no convergence certificate claimed"},
]
write_csv(OUT / "tables/F3_fixed_point_premise_audit.csv", premises)
unique_inputs = list(dict.fromkeys(inputs))
write_csv(OUT / "source_data/F1_F3_input_sha256.csv", [
    {"path_relative_to_project": str(path.relative_to(R)).replace("\\", "/"),
     "bytes": path.stat().st_size, "sha256": digest(path)} for path in unique_inputs
])
results = {
    "scope": "Archived JSON/CSV/NPZ arithmetic and mathematical premise audit only; no solver execution",
    "f1_points": 6, "f1_iteration_rows": len(iteration_rows), "f2_points": len(selection_rows),
    "f2_rule_counts": dict(Counter(row["experiment"] for row in selection_rows)),
    "f2_all_selection_rules_pass": all(row["selection_rule_pass"] for row in selection_rows),
    "f2_solver_checks": len(solver_rows), "f2_solver_successes": sum(row["pf_success"] for row in solver_rows),
    "f2_max_voltage_difference_pu": max(row["max_voltage_difference"] for row in solver_rows),
    "f2_gate_points_not_at_PV_peak": [{"scenario": row["scenario"], "day": row["day"],
        "selected_step": row["selected_step"], "pv_total_peak_step": row["pv_total_peak_step"]}
        for row in selection_rows if row["experiment"] == "gate_diagnostics" and not row["selected_equals_pv_peak"]],
    "f3_counterexample": {"domain": "(0,1)", "map": "T(x)=x/2", "Lipschitz_constant": 0.5,
        "invariant": True, "fixed_point_0_outside_domain": True, "complete": False},
    "input_hash_count": len(unique_inputs),
    "manuscript_integration": "not performed", "new_power_flow": False,
}
write_json(OUT / "tables/F1_F3_validation.json", results)
print(json.dumps(results, ensure_ascii=False, indent=2))
