"""Read existing / new revision CSVs without importing the simulation runtime.

All outputs are confined to the independent revision directory. Run with Python
having numpy, pandas, matplotlib and scipy. Existing source files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as student_t


METHODS = {
    "degraded_dcc_iter03_drop0p5": ("Degraded DCC", "#777777", "--", "o"),
    "gated_delta_q_voltage_proportional_k1_bmax0p2": ("Gated compensation", "#0072B2", "-", "s"),
    "full_dcc_iter20_drop0": ("Full DCC reference", "#D55E00", "-.", "^"),
}
METRICS = ["mean_out_pct", "max_v", "min_v", "high_steps", "low_steps", "out_steps", "q_abs", "line_loss", "line_loss_mwh", "q_abs_mvarh", "curtailment_mwh", "reward", "capacity_violation", "jain_fairness", "fairness_var", "gate_switches", "beta_total_variation", "beta_reversals"]
BASE = "degraded_dcc_iter03_drop0p5"
GATED = "gated_delta_q_voltage_proportional_k1_bmax0p2"
FULL = "full_dcc_iter20_drop0"


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .7, "legend.frameon": False, "svg.fonttype": "none",
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save_figure(fig, stem):
    for suffix in ("svg", "pdf", "png"):
        if suffix == "pdf":
            # Windows FreeType occasionally access-violates in PDF TTF text
            # layout. Standard PDF Helvetica keeps labels selectable while
            # avoiding that path; SVG/PNG retain the same sans-serif styling.
            with plt.rc_context({"pdf.use14corefonts": True,
                                 "font.sans-serif": ["Helvetica"]}):
                fig.savefig(stem.with_suffix("." + suffix), dpi=400, bbox_inches="tight", pad_inches=.08)
        else:
            fig.savefig(stem.with_suffix("." + suffix), dpi=400, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def normalized_summary(df):
    rename = {"case": "scenario", "case141_method": "method", "mean_q_abs": "q_abs",
              "mean_line_loss": "line_loss", "total_curtailment_mwh": "curtailment_mwh",
              "total_curtailment": "curtailment", "mean_reward": "reward",
              "mean_out_fraction": "mean_out_pct", "q_abs_mvar": "q_abs", "successful_steps": "completed_steps"}
    return df.rename(columns={a: b for a, b in rename.items() if a in df and b not in df}).copy()


def paired_ci(df, baseline, candidates, group_cols, unit_keys, cluster_seed=True):
    """Two-sided t intervals for matched differences: candidate minus baseline.

    If seed is available, average matched days within each seed, then use seeds
    as independent units. This avoids treating repeated days as independent
    communication seeds. With no seed, intervals describe selected-day variation.
    Duplicate pairing keys raise instead of silently averaging repeated runs.
    """
    result = []
    groups = df.groupby(group_cols, dropna=False) if group_cols else [((), df)]
    for values, block in groups:
        values = values if isinstance(values, tuple) else (values,)
        labels = dict(zip(group_cols, values))
        for method in candidates:
            for metric in METRICS:
                if metric not in block:
                    continue
                status_cols = [c for c in ["failed_steps", "completed_steps", "expected_steps", "steps", "status", "complete", "missing_days"] if c in block]
                b = block[block.method == baseline][unit_keys + [metric] + status_cols].copy()
                c = block[block.method == method][unit_keys + [metric] + status_cols].copy()
                if b.empty or c.empty:
                    continue
                if b.duplicated(unit_keys).any() or c.duplicated(unit_keys).any():
                    raise ValueError(f"Duplicate paired keys: {labels}, {method}, {metric}")
                pair = c.merge(b, on=unit_keys, suffixes=("_candidate", "_baseline"), validate="one_to_one", how="outer", indicator=True)
                if pair.empty:
                    continue
                issues = []
                if (pair._merge != "both").any():
                    issues.append("candidate/baseline pairing keys incomplete")
                if pair[[metric+"_candidate", metric+"_baseline"]].isna().any().any():
                    issues.append("missing metric value")
                for suffix in ["_candidate", "_baseline"]:
                    if "failed_steps" + suffix in pair and (pair["failed_steps"+suffix].fillna(1) > 0).any():
                        issues.append("one or more failed solver/control steps")
                    if "completed_steps" + suffix in pair and "expected_steps" + suffix in pair and (pair["completed_steps"+suffix] != pair["expected_steps"+suffix]).any():
                        issues.append("partial episode")
                    if "status"+suffix in pair and (~pair["status"+suffix].isin(["ok", "success", "complete", "completed"])).any():
                        issues.append("non-success episode status")
                    if "complete"+suffix in pair and (~pair["complete"+suffix].astype(str).str.lower().isin(["true", "1"])).any():
                        issues.append("incomplete prespecified day/seed coverage")
                    if "missing_days"+suffix in pair and (pair["missing_days"+suffix].fillna(1) > 0).any():
                        issues.append("missing prespecified day")
                if issues:
                    result.append({**labels, "baseline": baseline, "candidate": method, "metric": metric,
                                   "difference_candidate_minus_baseline": np.nan, "ci95_lower": np.nan,
                                   "ci95_upper": np.nan, "independent_units": 0, "matched_day_seed_rows": int((pair._merge == "both").sum()),
                                   "unit_definition": "unresolved; no incomplete or failed observation excluded",
                                   "interval": "not calculated", "analysis_status": "unresolved", "unresolved_reason": "; ".join(sorted(set(issues)))})
                    continue
                pair["difference"] = pair[metric + "_candidate"] - pair[metric + "_baseline"]
                if cluster_seed and "seed" in unit_keys:
                    diffs = pair.groupby("seed").difference.mean().to_numpy()
                    unit = "seed (mean paired day differences)" if "day" in unit_keys else "seed (aggregate over prespecified day set)"
                else:
                    diffs = pair.difference.to_numpy()
                    unit = "selected day (descriptive, non-random sample)"
                n = len(diffs)
                mean = float(np.mean(diffs))
                half = float(student_t.ppf(.975, n - 1) * np.std(diffs, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
                result.append({**labels, "baseline": baseline, "candidate": method, "metric": metric,
                               "difference_candidate_minus_baseline": mean, "ci95_lower": mean-half,
                               "ci95_upper": mean+half, "independent_units": n,
                               "matched_day_seed_rows": len(pair), "unit_definition": unit,
                               "interval": "two-sided paired Student t, no multiplicity adjustment",
                               "analysis_status": "complete", "unresolved_reason": ""})
    return pd.DataFrame(result)


def dynamic_utilization(df, p_eps=1e-6):
    indices = sorted(int(x[len("q_mvar_"):]) for x in df if x.startswith("q_mvar_") and x[len("q_mvar_"):].isdigit())
    if not indices:
        raise ValueError("No per-inverter q_mvar columns")
    q = df[[f"q_mvar_{i}" for i in indices]].to_numpy(float)
    cap_columns = [f"q_physical_cap_{i}" if f"q_physical_cap_{i}" in df else f"q_cap_{i}" for i in indices]
    cap = df[cap_columns].to_numpy(float)
    active = df[[f"p_mppt_{i}" for i in indices]].to_numpy(float) > p_eps
    valid = active & np.isfinite(cap) & (cap > 1e-12)
    ratio = np.divide(np.abs(q), cap, out=np.full_like(q, np.nan), where=valid)
    count = valid.sum(axis=1)
    # Avoid all-NaN warnings at night; undefined utilization stays NaN.
    mean = np.divide(np.nansum(ratio, axis=1), count, out=np.full(len(df), np.nan), where=count > 0)
    maximum = np.where(count > 0, np.max(np.where(valid, ratio, -np.inf), axis=1), np.nan)
    return pd.DataFrame({"mean_q_utilization_active": mean, "max_q_utilization_active": maximum,
                         "active_agents": count, "total_physical_q_capacity": cap.sum(axis=1),
                         "total_abs_q": np.abs(q).sum(axis=1),
                         "capacity_column_family": "q_physical_cap" if all(x.startswith("q_physical") for x in cap_columns) else "q_cap_fallback"}, index=df.index)


def plot_dynamics(data, case, day, figures, tables):
    data = data.sort_values(["method", "t"])
    data = pd.concat([data, dynamic_utilization(data)], axis=1)
    selected_cols = ["method", "day", "t", "timestamp", "max_v", "min_v", "curtailment_total",
                     "mean_q_utilization_active", "max_q_utilization_active", "active_agents",
                     "total_physical_q_capacity", "total_abs_q", "capacity_column_family"]
    write_csv(data[selected_cols], tables / f"{case}_day{day}_dynamic_source.csv")
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 115/25.4), layout="constrained")
    panels = [("max_v", "Maximum bus voltage (p.u.)", 1.),
              ("min_v", "Minimum bus voltage (p.u.)", 1.),
              ("mean_q_utilization_active", "Mean |Q| / physical Q capacity", 1.),
              ("curtailment_total", "Total curtailed power (MW)", 1.)]
    for method, block in data.groupby("method", sort=False):
        label, color, style, marker = METHODS[method]
        x = block.t.to_numpy(float) * 3/60 + 3/60
        for ax, (metric, ylabel, scale) in zip(axes.ravel(), panels):
            ax.plot(x, block[metric] * scale, label=label, color=color, linestyle=style,
                    marker=marker, markersize=2.3, markevery=35, linewidth=1.)
    for idx, (ax, (_, ylabel, _)) in enumerate(zip(axes.ravel(), panels)):
        ax.set(xlabel="Hour of day", ylabel=ylabel, xlim=(0, 24))
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.grid(axis="y", alpha=.18, linewidth=.5)
        ax.text(-.12, 1.02, "abcd"[idx], transform=ax.transAxes, fontweight="bold", fontsize=9)
    axes[0, 0].axhline(1.05, color="black", linestyle=":", linewidth=.7)
    axes[0, 1].axhline(.95, color="black", linestyle=":", linewidth=.7)
    axes[1, 0].axhline(1, color="black", linestyle=":", linewidth=.7)
    axes[0, 0].legend(loc="upper left", fontsize=6)
    fig.suptitle(f"{case.capitalize()}, day {day}: archived deterministic trajectories", fontsize=9)
    save_figure(fig, figures / f"{case}_day{day}_dynamics")
    # A separate capacity panel makes physical headroom visible and avoids
    # conflating a low average with the worst inverter utilization.
    fig, axc = plt.subplots(1, 2, figsize=(183/25.4, 65/25.4), layout="constrained")
    for method, block in data.groupby("method", sort=False):
        label, color, style, marker = METHODS[method]
        x = block.t.to_numpy(float)*3/60+3/60
        for ax, metric in zip(axc, ["total_physical_q_capacity", "max_q_utilization_active"]):
            ax.plot(x, block[metric], label=label, color=color, linestyle=style,
                    marker=marker, markersize=2.3, markevery=35, linewidth=1.)
    axc[0].set_ylabel("Sum physical Q capacity (MVAr)")
    axc[1].set_ylabel("Maximum active-inverter |Q| / capacity")
    axc[1].axhline(1, color="black", linestyle=":", linewidth=.7)
    for i, ax in enumerate(axc):
        ax.set(xlabel="Hour of day", xlim=(0,24))
        ax.set_xticks([0,6,12,18,24])
        ax.grid(axis="y", alpha=.18)
        ax.text(-.12,1.02,"ab"[i],transform=ax.transAxes,fontweight="bold",fontsize=9)
    axc[0].legend(fontsize=6)
    save_figure(fig, figures / f"{case}_day{day}_capacity")
    return data.groupby("method").agg(
        time_mean_of_active_agent_mean=("mean_q_utilization_active", "mean"),
        peak_of_active_agent_mean=("mean_q_utilization_active", "max"),
        peak_active_agent_utilization=("max_q_utilization_active", "max"),
        min_total_physical_capacity_mvar=("total_physical_q_capacity", "min"),
        max_total_physical_capacity_mvar=("total_physical_q_capacity", "max"),
    ).reset_index().assign(case=case, day=day)


def parameter_analysis(root, tables, figures):
    grid = pd.read_csv(root / "analysis_outputs/exp1_robustness_sweep/parameter_sweep.csv")
    grid["effective_slope_k_over_m"] = grid.gated_k / grid.gated_voltage_margin
    grid["saturation_excess_pu"] = grid.gated_beta_max * grid.gated_voltage_margin / grid.gated_k
    write_csv(grid, tables / "parameter_grid_36_points.csv")
    marginal = []
    for factor in ["gated_k", "gated_beta_max", "gated_voltage_margin"]:
        block = grid.groupby(factor, as_index=False)[["mean_out_pct", "max_v", "high_steps", "q_abs", "line_loss"]].mean()
        block = block.rename(columns={factor: "factor_value"})
        block["factor"] = factor
        block["definition"] = "equal-weight marginal mean over other two factors; max_v is mean of point maxima"
        marginal.append(block)
    write_csv(pd.concat(marginal), tables / "parameter_marginal_means.csv")
    default = grid[np.isclose(grid.gated_k, 1) & np.isclose(grid.gated_beta_max, .2) & np.isclose(grid.gated_voltage_margin, .05)]
    ranked = grid[(grid.high_steps == 0) & (grid.max_v <= 1.0505)].sort_values(["mean_out_pct", "high_steps", "max_v", "low_steps", "q_abs", "line_loss", "curtailment", "reward"], ascending=[1,1,1,1,1,1,1,0])
    chosen = pd.concat([default.assign(selection="prespecified paper default"), ranked.head(1).assign(selection="post-hoc grid best on same top12")])
    write_csv(chosen, tables / "parameter_default_vs_grid_best.csv")
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 70/25.4), layout="constrained")
    definitions = [("gated_k", "k", (np.isclose(grid.gated_beta_max,.2) & np.isclose(grid.gated_voltage_margin,.05))),
                   ("gated_voltage_margin", "m (p.u.)", (np.isclose(grid.gated_beta_max,.2) & np.isclose(grid.gated_k,1)))]
    for i, (factor, xlabel, mask) in enumerate(definitions):
        mean = grid.groupby(factor).mean_out_pct.mean().sort_index()
        conditional = grid[mask].sort_values(factor)
        axes[i].plot(mean.index, 100*mean, color="#777777", linestyle="--", marker="o", label="Marginal mean over other factors")
        axes[i].plot(conditional[factor], 100*conditional.mean_out_pct, color="#0072B2", linestyle="-", marker="s", label="Other factors fixed at default")
        axes[i].set(xlabel=xlabel, ylabel="Bus-time out-of-band (%)")
        axes[i].text(-.13,1.02,"ab"[i],transform=axes[i].transAxes,fontweight="bold",fontsize=9)
        axes[i].grid(axis="y",alpha=.18)
    axes[0].legend(fontsize=6)
    save_figure(fig, figures / "parameter_marginal_vs_default_slice")
    comm = pd.read_csv(root / "analysis_outputs/exp1_robustness_sweep/summary.csv")
    comm = comm[(comm.scenario == "case33_3min_final") & (comm.experiment == "communication_sweep")].copy()
    write_csv(comm, tables / "communication_grid_40_method_points.csv")
    comm_marginal = []
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 70/25.4), layout="constrained")
    for i, (factor, xlabel, mask) in enumerate([
        ("dcc_max_iters", "DCC iteration budget", np.isclose(comm.comm_dropout,.5)),
        ("comm_dropout", "Packet dropout probability", comm.dcc_max_iters == 3),
    ]):
        for controller, color, marker in [("degraded_dcc", "#777777", "o"), ("gated_delta_q", "#0072B2", "s")]:
            subset = comm[comm.controller == controller]
            marginal = subset.groupby(factor, as_index=False)[["mean_out_pct", "max_v", "high_steps", "q_abs", "line_loss"]].mean()
            comm_marginal.append(marginal.rename(columns={factor:"factor_value"}).assign(factor=factor, controller=controller,
                definition="equal-weight mean over the other communication factor; max_v is mean of point maxima"))
            conditional = comm[mask & (comm.controller == controller)].sort_values(factor)
            name = "DCC" if controller == "degraded_dcc" else "Gated"
            axes[i].plot(marginal[factor],100*marginal.mean_out_pct,color=color,linestyle="--",marker=marker,markersize=3,label=f"{name}: marginal")
            axes[i].plot(conditional[factor],100*conditional.mean_out_pct,color=color,linestyle="-",marker=marker,markersize=3,label=f"{name}: other factor fixed")
        axes[i].set(xlabel=xlabel, ylabel="Bus-time out-of-band (%)")
        axes[i].grid(axis="y",alpha=.18)
        axes[i].text(-.12,1.02,"ab"[i],transform=axes[i].transAxes,fontweight="bold",fontsize=9)
    axes[0].legend(fontsize=6)
    save_figure(fig, figures / "communication_marginal_vs_default_slice")
    write_csv(pd.concat(comm_marginal), tables / "communication_marginal_means.csv")
    return chosen


def gnn_audit(root, tables):
    archive = root / "论文/初稿"
    exp2 = pd.read_csv(archive / "实验2_PI-GNN对比算法/seed_summary.csv")
    exp3 = pd.read_csv(archive / "实验3_PI-GNN安全投影主方法/seed_summary.csv")
    cols = ["method", "ablation", "seed", "best_epoch", "best_val_loss", "epochs_ran", "train_time_sec", "device", "use_projection", "use_physics_loss"]
    joined = pd.concat([exp2.assign(experiment="Exp2"), exp3.assign(experiment="Exp3")], ignore_index=True)
    write_csv(joined[["experiment"] + [c for c in cols if c in joined]].drop_duplicates(), tables / "gnn_training_archive_audit.csv")
    results = []
    for left, right in [("imitation_only", "imitation_projection"), ("physics_no_projection", "full_physics_projection")]:
        a, b = exp3[exp3.ablation == left], exp3[exp3.ablation == right]
        keys = ["case", "scope", "seed"]
        pair = a.merge(b, on=keys, suffixes=("_off", "_on"), validate="one_to_one")
        for metric in ["mean_out_pct", "max_v", "high_steps", "low_steps", "q_abs", "line_loss", "physical_constraint_violation"]:
            results.append({"projection_off_ablation": left, "projection_on_ablation": right,
                            "metric": metric, "matched_case_seed_pairs": len(pair),
                            "max_abs_on_minus_off": float(np.max(np.abs(pair[metric+"_on"] - pair[metric+"_off"])))})
    write_csv(pd.DataFrame(results), tables / "projection_ablation_pair_audit.csv")


def analyze_existing(root, out):
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    sources = []
    summaries = []
    for case, rel in [("case33", "analysis_outputs/case33_final_reference_comparison/case33_top12_full_reference_comparison.csv"),
                      ("case141", "analysis_outputs/case141_top3_reference_comparison/case141_top3_reference_comparison.csv")]:
        path = root / rel
        df = pd.read_csv(path)
        df["case"] = case
        df["curtailment_mwh"] = df.curtailment * .05
        df["curtailment_unit_note"] = "step-summed MW x (3/60 h); not an instantaneous MW total"
        summaries.append(df)
        sources.append(path)
    write_csv(pd.concat(summaries), tables / "deterministic_reference_metrics.csv")
    chosen = parameter_analysis(root, tables, figures)
    sources.append(root / "analysis_outputs/exp1_robustness_sweep/parameter_sweep.csv")
    sources.append(root / "analysis_outputs/exp1_robustness_sweep/summary.csv")
    ts33 = []
    for method, rel in [
        (BASE, "analysis_outputs/case33_hybrid_gated_q_compensation_phase2e/day904/case33_day904_limitedq_iter03_drop0p5_none_timeseries.csv"),
        (GATED, "analysis_outputs/case33_hybrid_gated_q_compensation_phase2e/day904/case33_day904_limitedq_iter03_drop0p5_voltage_proportional_k1_bmax0p2_timeseries.csv"),
        (FULL, "analysis_outputs/case33_final_reference_comparison/day904/case33_day904_limitedq_iter20_drop0_hybrid_dcc_timeseries.csv")]:
        path = root / rel
        ts33.append(pd.read_csv(path, low_memory=False).copy().assign(method=method))
        sources.append(path)
    u33 = plot_dynamics(pd.concat(ts33, ignore_index=True), "case33", 904, figures, tables)
    path141 = root / "analysis_outputs/case141_top3_reference_comparison/case141_top3_method_timeseries.csv"
    ts141 = pd.read_csv(path141, low_memory=False).rename(columns={"case141_method": "method"})
    sources.append(path141)
    u141 = plot_dynamics(ts141[ts141.day == 865].copy().reset_index(drop=True), "case141", 865, figures, tables)
    write_csv(pd.concat([u33, u141]), tables / "representative_day_utilization_summary.csv")
    gnn_audit(root, tables)
    perday = []
    for case, rel in [("case33", "analysis_outputs/case33_final_reference_comparison/case33_top12_full_reference_per_day_summary.csv"),
                      ("case141", "analysis_outputs/case141_top3_reference_comparison/case141_top3_reference_per_day_summary.csv")]:
        path = root / rel
        frame = normalized_summary(pd.read_csv(path))
        frame["scenario"] = case
        if "curtailment_mwh" not in frame:
            frame["curtailment_mwh"] = frame.curtailment * .05
        perday.append(frame)
        sources.append(path)
    paired = paired_ci(pd.concat(perday), BASE, [GATED, FULL], ["scenario"], ["day"], cluster_seed=False)
    write_csv(paired, tables / "existing_selected_day_paired_descriptive_ci95.csv")
    sources += list((root / "论文/初稿").glob("实验[23]*/seed_summary.csv"))
    manifest = [{"source": str(p.relative_to(root)), "bytes": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]
    (tables / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"sources": len(manifest), "default_and_posthoc_best": chosen[["selection", "gated_k", "gated_beta_max", "gated_voltage_margin", "effective_slope_k_over_m", "saturation_excess_pu", "mean_out_pct", "max_v"]].to_dict("records")}


def analyze_new(paths, out):
    frames = [normalized_summary(pd.read_csv(p)).assign(source_file=p.name) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    if "method" not in df and "controller" in df:
        df = df.rename(columns={"controller": "method"})
    runner_schema = "mean_out_fraction" in pd.read_csv(paths[0], nrows=0).columns
    if runner_schema:
        seed_paths = list(dict.fromkeys(p.parent / "per_seed_results.csv" for p in paths))
        if any(not p.exists() for p in seed_paths):
            raise ValueError("Runner schema requires adjacent per_seed_results.csv with manifest completeness audit")
        # Runner aggregates worst voltage/max violation and sums counts/energy
        # over each prespecified day set. Recompute paired CIs across seed
        # aggregates rather than averaging daily maxima or counts.
        df = pd.concat([normalized_summary(pd.read_csv(p)) for p in seed_paths], ignore_index=True)
        required = {"method", "seed", "scope", "complete", "missing_days"}
    else:
        required = {"method", "day", "seed"}
    if not required.issubset(df):
        raise ValueError(f"New per-day CSV requires {sorted(required)}; received {list(df)}")
    groups = [c for c in ["scenario", "experiment", "scope", "setting_id", "variant", "dcc_max_iters", "comm_dropout", "delay_steps", "pv_scale", "noise_std", "r_x_scale", "penetration", "rounds", "dropout", "delay", "pv_sigma", "r_factor", "pv_multiplier"] if c in df]
    methods = sorted(df.method.unique())
    baseline = next((x for x in [BASE, "degraded_dcc", "dcc"] if x in methods), None)
    if baseline is None:
        raise ValueError("No degraded DCC baseline found in new CSV")
    paired = paired_ci(df, baseline, [x for x in methods if x != baseline], groups, ["seed"] if runner_schema else ["day", "seed"], cluster_seed=True)
    write_csv(paired, out / "tables/new_experiments_paired_seed_ci95.csv")
    write_csv(df, out / ("tables/new_experiments_consolidated_per_seed.csv" if runner_schema else "tables/new_experiments_consolidated_per_day.csv"))
    if runner_schema:
        summary=[]
        for values,block in df.groupby(groups+["method"],dropna=False):
            values=values if isinstance(values,tuple) else (values,)
            meta=dict(zip(groups+["method"],values))
            complete=(block.complete.astype(str).str.lower().isin(["true","1"]).all() and
                      (block.failed_steps==0).all() and (block.missing_days==0).all())
            for metric in METRICS:
                if metric not in block: continue
                vals=block[metric].to_numpy(float)
                valid=complete and np.all(np.isfinite(vals))
                mean=float(vals.mean()) if valid else np.nan
                n=len(vals)
                half=float(student_t.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n)) if valid and n>1 else np.nan
                summary.append({**meta,"metric":metric,"mean":mean,"ci95_lower":mean-half,"ci95_upper":mean+half,
                                "n_seeds":n,"failed_steps":int(block.failed_steps.sum()),"complete":bool(valid)})
        summary=pd.DataFrame(summary)
        write_csv(summary,out/"tables/new_method_mean_seed_ci95.csv")
        # A compact publication comparison for the prespecified communication
        # primary settings; unresolved methods are never plotted as successful.
        fig,axes=plt.subplots(2,2,figsize=(183/25.4,112/25.4),layout="constrained")
        for col,case in enumerate(["case33","case141"]):
            scope="top12" if case=="case33" else "top3"
            sub=summary[(summary.scenario==case)&(summary.experiment=="communication")&
                        (summary.scope==scope)&(summary.rounds==3)]
            for method,color,style,marker,label in [("dcc","#777777","--","o","Degraded DCC"),
                                                    ("gated","#0072B2","-","s","Gated compensation"),
                                                    ("local_volt_var","#D55E00","-.","^","Local Volt/Var")]:
                for row,(metric,ylabel,scale) in enumerate([("mean_out_pct","Bus-time out-of-band (%)",100.),
                                                          ("line_loss_mwh","Line-loss energy (MWh)",1.)]):
                    b=sub[(sub.method==method)&(sub.metric==metric)].sort_values("dropout")
                    y=scale*b["mean"].to_numpy()
                    err=[y-scale*b.ci95_lower.to_numpy(),scale*b.ci95_upper.to_numpy()-y]
                    axes[row,col].errorbar(b.dropout,y,yerr=err,color=color,linestyle=style,marker=marker,
                                          markersize=3,capsize=2,linewidth=.9,label=label)
                    axes[row,col].set(xlabel="Packet dropout probability",ylabel=ylabel)
                    axes[row,col].set_xticks([0,.3,.5,.7]);axes[row,col].grid(axis="y",alpha=.16)
            axes[0,col].set_title(f"{case}, {scope}, 10 independent communication seeds",fontsize=8)
            unresolved=sub[(sub.method=="local_volt_var")&(~sub.complete)]
            if not unresolved.empty:
                axes[1,col].text(.02,.5,"Local Volt/Var: unresolved PF failures",transform=axes[1,col].transAxes,
                                 va="center",fontsize=5,color="#D55E00",bbox=dict(facecolor="white",edgecolor="none",alpha=.85))
        for i,ax in enumerate(axes.ravel()):
            ax.text(-.12,1.02,"abcd"[i],transform=ax.transAxes,fontweight="bold",fontsize=8)
        axes[0,0].legend(fontsize=6)
        save_figure(fig,out/"figures/new_primary_communication_mean_ci95")
        # Cross-check independently recomputed means/intervals against runner.
        runner_ci=paths[0].parent/"paired_effect_ci.csv"
        if runner_ci.exists():
            reference=pd.read_csv(runner_ci)
            reference["metric"]=reference.metric.replace({"mean_out_fraction":"mean_out_pct","q_abs_mvar":"q_abs"})
            reference=reference.rename(columns={"comparison":"candidate"})
            keys=groups+["candidate","metric"]
            matching=paired.merge(reference,on=keys,suffixes=("_analysis","_runner"),how="outer",indicator=True,validate="one_to_one")
            matching["mean_abs_difference"]=np.abs(matching.difference_candidate_minus_baseline-matching["mean"])
            matching["ci_lower_abs_difference"]=np.abs(matching.ci95_lower-matching.ci_low)
            matching["ci_upper_abs_difference"]=np.abs(matching.ci95_upper-matching.ci_high)
            write_csv(matching,out/"tables/new_runner_ci_independent_crosscheck.csv")
    if paired.empty:
        return {"new_rows": len(df), "paired_intervals": 0}
    eligible = paired[(paired.metric == "mean_out_pct") & (paired.analysis_status == "complete")].copy()
    if runner_schema:
        # Primary mean plots already display all dropout probabilities. The
        # compact forest carries the default comparison and secondary stresses.
        eligible=eligible[(eligible.scope=="top3")&(eligible.independent_units>1)&
                          ((eligible.experiment!="communication")|np.isclose(eligible.dropout,.5))]
    if not eligible.empty:
        if runner_schema:
            labels=[]
            for _,r in eligible.iterrows():
                details=r.experiment
                if r.experiment=="communication": details="default"
                elif r.experiment=="delay": details=f"delay {r.delay:g}; {r.rounds:g} rounds"
                elif r.experiment=="pv_uncertainty": details=f"PV sigma {r.pv_sigma:g}"
                elif r.experiment=="r_scaling": details=f"R x{r.r_factor:g}"
                elif r.experiment=="pv_penetration": details=f"PV x{r.pv_multiplier:g}"
                elif r.experiment=="rounds20_dropout": details="20 rounds; dropout 0.5"
                labels.append(f"{r.scenario}: {r.candidate}; {details}")
            eligible["label"]=labels
        else:
            eligible["label"] = eligible.candidate + " | " + eligible[[c for c in groups if c in eligible]].astype(str).agg(" / ".join, axis=1)
        # Limit chart length while preserving the full CSV for all comparisons.
        for page, start in enumerate(range(0, len(eligible), 18), 1):
            chunk = eligible.iloc[start:start+18]
            fig, ax = plt.subplots(figsize=(183/25.4, max(42, 7*len(chunk)+25)/25.4))
            # Use a fixed label gutter: constrained layout can clip long stress
            # labels during the repeated PNG/PDF/SVG export draws on Windows.
            fig.subplots_adjust(left=.43, right=.98, bottom=.17, top=.90)
            mean = 100*chunk.difference_candidate_minus_baseline.to_numpy()
            lo, hi = 100*chunk.ci95_lower.to_numpy(), 100*chunk.ci95_upper.to_numpy()
            ax.errorbar(mean, np.arange(len(chunk)), xerr=[mean-lo, hi-mean], fmt="s", color="#0072B2", capsize=2, markersize=3)
            ax.axvline(0, color="black", linewidth=.7, linestyle=":")
            ax.set_yticks(np.arange(len(chunk)), chunk.label, fontsize=5)
            ax.set_xlabel("Paired change in out-of-band bus-time (percentage points)")
            ax.set_title("Candidate minus degraded DCC; 95% paired seed-level t interval", fontsize=8)
            save_figure(fig, out / f"figures/new_paired_out_of_band_ci95_page{page}")
    return {"new_rows": len(df), "paired_intervals": len(paired)}


def analyze_dynamic_detail(result_dir, out):
    """Draw replayed quasi-static trajectories, preserving failed samples as gaps."""
    paths = sorted((result_dir / "dynamic_detail").glob("*_dynamic_detail.csv"))
    if not paths:
        return {"new_dynamic_detail_files": 0}
    styles = {"dcc": ("Degraded DCC", "#777777", "--", "o"),
              "gated": ("Gated compensation", "#0072B2", "-", "s"),
              "local_volt_var": ("Local Volt/Var", "#D55E00", "-.", "^")}
    audits = []
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        case, day = df.scenario.iloc[0], int(df.day.iloc[0])
        success = df.pf_success.astype(str).str.lower().isin(["true", "1"])
        numeric = ["max_v", "min_v", "q_utilization_active_mean", "q_utilization_active_max", "cap_sum_mvar", "curtailed_power_mw"]
        df.loc[~success,numeric] = np.nan
        fig, axes = plt.subplots(2, 3, figsize=(183/25.4,112/25.4),layout="constrained")
        panels = [("max_v","Maximum bus voltage (p.u.)"),("min_v","Minimum bus voltage (p.u.)"),
                  ("cap_sum_mvar","Sum physical Q capacity (MVAr)"),
                  ("q_utilization_active_mean","Mean active-inverter |Q| / capacity"),
                  ("q_utilization_active_max","Maximum active-inverter |Q| / capacity"),
                  ("curtailed_power_mw","Total curtailed power (MW)")]
        for method, block in df.groupby("method",sort=False):
            label,color,style,marker = styles[method]
            x = block.step.to_numpy(float)*.05
            for ax,(metric,ylabel) in zip(axes.ravel(),panels):
                ax.plot(x,block[metric],label=label,color=color,linestyle=style,marker=marker,
                        markevery=40,markersize=2.2,linewidth=.9)
        for i,(ax,(_,ylabel)) in enumerate(zip(axes.ravel(),panels)):
            ax.set(xlabel="Hour from selected-day start",ylabel=ylabel,xlim=(0,24))
            ax.set_xticks([0,6,12,18,24])
            ax.grid(axis="y",alpha=.16,linewidth=.5)
            ax.text(-.15,1.02,"abcdef"[i],transform=ax.transAxes,fontweight="bold",fontsize=8)
        axes[0,0].axhline(1.05,color="black",linestyle=":",linewidth=.6)
        axes[0,1].axhline(.95,color="black",linestyle=":",linewidth=.6)
        for ax in axes[1,:2]:
            ax.axhline(1,color="black",linestyle=":",linewidth=.6)
        axes[0,0].legend(fontsize=5)
        fig.suptitle(f"{case}, day {day}: supplementary paired replay, seed 0",fontsize=9)
        save_figure(fig,out/f"figures/new_{case}_day{day}_dynamic_detail")
        gate = df[df.method=="gated"].copy()
        fig,axes = plt.subplots(1,2,figsize=(183/25.4,60/25.4),layout="constrained")
        for metric,label,color,style in [("beta_mean","Mean beta","#0072B2","-"),("beta_max","Maximum beta","#D55E00","--")]:
            axes[0].plot(gate.step*.05,gate[metric],label=label,color=color,linestyle=style)
        axes[1].plot(gate.step*.05,gate.q_correction_abs_mean,color="#0072B2",linestyle="-",label="Realized mean |delta Q|")
        axes[0].set(ylabel="Gate coefficient",xlabel="Hour from selected-day start")
        axes[1].set(ylabel="Mean |delta Q| (MVAr)",xlabel="Hour from selected-day start")
        for i,ax in enumerate(axes):
            ax.set_xlim(0,24);ax.grid(axis="y",alpha=.16);ax.legend(fontsize=6)
            ax.text(-.1,1.02,"ab"[i],transform=ax.transAxes,fontweight="bold",fontsize=8)
        save_figure(fig,out/f"figures/new_{case}_day{day}_gate_activity")
        for method,block in df.groupby("method"):
            ok=block.pf_success.astype(str).str.lower().isin(["true","1"])
            audits.append({"scenario":case,"day":day,"method":method,"expected_steps":480,
                           "actual_steps":len(block),"failed_steps":int((~ok).sum()),
                           "active_util_time_mean":block.q_utilization_active_mean.mean(),
                           "active_util_peak_inverter":block.q_utilization_active_max.max(),
                           "max_v":block.max_v.max(),"min_v":block.min_v.min(),
                           "interpretation":"illustrative selected day; failed samples retained as gaps"})
        export_columns=[c for c in df if not c.startswith("per_agent_")]
        write_csv(df[export_columns],out/f"tables/new_{case}_day{day}_dynamic_source.csv")
    write_csv(pd.DataFrame(audits),out/"tables/new_dynamic_detail_audit.csv")
    return {"new_dynamic_detail_files":len(paths)}


def analyze_operating_audit(result_dir,out):
    candidates=[result_dir/"audit/operating_point_audit.json",result_dir/"operating_point_audit.json"]
    path=next((p for p in candidates if p.exists()),None)
    if path is None:
        return {"operating_audit_available":False}
    content=json.loads(path.read_text(encoding="utf-8"))
    checks,derivatives,networks=[],[],[]
    for case in content["results"]:
        networks.append({"scenario":case["scenario"],**case["network"]})
        for point in case["points"]:
            for row in point["local_volt_var_solver_rechecks"]:
                checks.append({"scenario":case["scenario"],"day":case["day"],"step":point["step"],
                               "timestamp":point["timestamp"],"dcc_max_v":point["dcc_max_v"],**row})
            for row in point["sensitivities"]:
                derivatives.append({"scenario":case["scenario"],"day":case["day"],"step":point["step"],
                                    **{k:v for k,v in row.items() if k not in ["pf_checks","dv_dinput_all_bus"]}})
    check_df,derivative_df=pd.DataFrame(checks),pd.DataFrame(derivatives)
    write_csv(check_df,out/"tables/operating_point_solver_rechecks.csv")
    write_csv(derivative_df,out/"tables/operating_point_pq_sensitivities.csv")
    write_csv(pd.DataFrame(networks),out/"tables/operating_point_network_rx.csv")
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,70/25.4),layout="constrained")
    for i,case in enumerate(["case33","case141"]):
        block=derivative_df[(derivative_df.scenario==case)&derivative_df.available]
        for variable,color,marker in [("p","#0072B2","o"),("q","#D55E00","s")]:
            b=block[block.variable==variable].sort_values("agent")
            axes[i].plot(b.agent+1,b.derivative_at_target,color=color,marker=marker,markersize=3,
                         linestyle="-" if variable=="p" else "--",linewidth=.9,
                         label="dV/dP (p.u./MW)" if variable=="p" else "dV/dQ (p.u./MVAr)")
        axes[i].set(xlabel="PV inverter index",ylabel="Local target-bus voltage sensitivity",title=case)
        axes[i].grid(axis="y",alpha=.16)
        axes[i].text(-.12,1.02,"ab"[i],transform=axes[i].transAxes,fontweight="bold",fontsize=8)
    axes[0].legend(fontsize=6)
    save_figure(fig,out/"figures/new_operating_point_pq_sensitivity")
    return {"operating_audit_available":True,"solver_recheck_rows":len(check_df),
            "local_derivative_rows":len(derivative_df),"audit_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def analyze_gain(result_dir,gain_dir,out):
    primary=normalized_summary(pd.read_csv(result_dir/"per_seed_results.csv"))
    gain=normalized_summary(pd.read_csv(gain_dir/"per_seed_results.csv"))
    primary=primary[(primary.experiment=="communication")&(primary.scope=="top3")&
                    (primary.rounds==3)&np.isclose(primary.dropout,.5)&primary.seed.isin([0,1,2])].copy()
    primary["gain_k"]=1.
    gain["gain_k"]=gain.experiment.map({"gain_k0p5":.5,"gain_k2p0":2.,"gain_k4p0":4.})
    if gain.gain_k.isna().any():
        raise ValueError("Unrecognized gain experiment; do not infer or omit it")
    both=pd.concat([primary,gain],ignore_index=True)
    write_csv(both,out/"tables/new_gain_sensitivity_per_seed.csv")
    summary=[]
    for (case,k,method),block in both.groupby(["scenario","gain_k","method"]):
        complete=block.complete.astype(str).str.lower().isin(["true","1"]).all() and len(block)==3 and set(block.seed)=={0,1,2}
        for metric in ["high_steps","low_steps","max_v","mean_out_pct","q_abs","line_loss_mwh","curtailment_mwh","gate_switches","beta_reversals"]:
            if metric not in block: continue
            vals=block[metric].to_numpy(float)
            mean=float(np.mean(vals)) if complete and np.all(np.isfinite(vals)) else np.nan
            half=float(student_t.ppf(.975,2)*np.std(vals,ddof=1)/np.sqrt(3)) if np.isfinite(mean) else np.nan
            summary.append({"scenario":case,"gain_k":k,"method":method,"metric":metric,"mean":mean,
                            "ci95_lower":mean-half,"ci95_upper":mean+half,"n":len(block),"complete":complete,
                            "other_parameters":"m=.05; beta_max=.2; rounds=3; dropout=.5; same top3 and seeds0/1/2"})
    stats=pd.DataFrame(summary)
    write_csv(stats,out/"tables/new_gain_sensitivity_mean_ci95.csv")
    checks=[]
    baseline=primary[primary.method=="dcc"]
    for k,block in gain[gain.method=="dcc"].groupby("gain_k"):
        pairs=block.merge(baseline,on=["scenario","seed","scope"],suffixes=("_gain","_default"),validate="one_to_one",how="outer",indicator=True)
        for metric in ["high_steps","max_v","mean_out_pct","q_abs","line_loss_mwh"]:
            checks.append({"gain_k":k,"metric":metric,"complete_keys":bool((pairs._merge=="both").all()),
                           "max_abs_dcc_difference":float(np.nanmax(np.abs(pairs[metric+"_gain"]-pairs[metric+"_default"])))})
    write_csv(pd.DataFrame(checks),out/"tables/new_gain_baseline_pair_audit.csv")
    for case in ["case33","case141"]:
        fig,axes=plt.subplots(2,2,figsize=(183/25.4,105/25.4),layout="constrained")
        for i,(metric,ylabel) in enumerate([("high_steps","High-voltage steps (top3 total)"),("max_v","Worst bus voltage (p.u.)"),
                                            ("q_abs","Mean |Q| (MVAr)"),("line_loss_mwh","Line-loss energy (MWh)")]):
            b=stats[(stats.scenario==case)&(stats.method=="gated")&(stats.metric==metric)].sort_values("gain_k")
            vals=b["mean"].to_numpy()
            axes.ravel()[i].errorbar(b.gain_k,vals,yerr=[vals-b.ci95_lower,b.ci95_upper-vals],color="#0072B2",
                                    marker="s",linestyle="-",markersize=3,capsize=2,linewidth=.9)
            axes.ravel()[i].set(xlabel="k (m=0.05; beta max=0.2)",ylabel=ylabel)
            axes.ravel()[i].ticklabel_format(axis="y",useOffset=False,style="plain")
            axes.ravel()[i].set_xticks([.5,1,2,4])
            axes.ravel()[i].grid(axis="y",alpha=.16)
            axes.ravel()[i].text(-.12,1.02,"abcd"[i],transform=axes.ravel()[i].transAxes,fontweight="bold",fontsize=8)
        fig.suptitle(f"{case}: fixed-parameter gain stress test; 3 paired seeds; 95% t intervals",fontsize=8)
        save_figure(fig,out/f"figures/new_{case}_gain_sensitivity")
    return {"gain_seed_rows":len(both),"gain_settings":sorted(both.gain_k.unique().tolist())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--new-per-day", type=Path, action="append", default=[])
    parser.add_argument("--new-results", type=Path, default=None, help="Directory containing revision-runner per_day/per_seed files")
    parser.add_argument("--gain-results", type=Path, default=None, help="Separate fixed gain stress-test result directory")
    parser.add_argument("--new-only", action="store_true")
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.output_dir.resolve()
    if root == out or root in out.parents and "修订工作区" not in str(out):
        raise ValueError("Use an independent revision output directory")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()
    if args.new_results:
        args.new_per_day.append(args.new_results / "per_day_results.csv")
    audit = {} if args.new_only else analyze_existing(root, out)
    if args.new_per_day:
        audit.update(analyze_new(args.new_per_day, out))
    if args.new_results:
        audit.update(analyze_dynamic_detail(args.new_results,out))
        audit.update(analyze_operating_audit(args.new_results,out))
    if args.gain_results:
        if args.new_results is None:
            raise ValueError("Gain analysis requires the primary --new-results directory")
        audit.update(analyze_gain(args.new_results,args.gain_results,out))
    (out / "tables/analysis_execution_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
