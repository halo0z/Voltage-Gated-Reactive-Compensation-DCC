"""Redraw historical manuscript figures and separate supplementary replays.

Only saved CSV files are read. No power-flow or training module is imported.
"""
from pathlib import Path
import os
import sys
import json
import hashlib
import shutil
import re
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT / "_plot_deps"))
os.environ["MPLCONFIGDIR"] = str(OUT / "qa" / "f6_mpl_cache")
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = OUT.parents[2]
W = OUT.parent
FIG = OUT / "figures"
SRC = OUT / "source_data"
TAB = OUT / "tables"
SEC = OUT / "sections"
for d in (FIG, SRC, TAB, SEC, OUT / "qa"):
    d.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
                    "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                    "xtick.labelsize": 7, "ytick.labelsize": 7,
                    "axes.spines.top": False, "axes.spines.right": False,
                    "legend.frameon": False, "axes.linewidth": .8})
COL = {"deg": "#606060", "gate": "#0072B2", "base": "#D55E00", "proj": "#7B3294", "full": "#009E73", "ft": "#CC79A7", "vv": "#A6761D"}
STYLE = {"deg": ("--", "o", "//"), "gate": ("-", "s", "\\\\"), "base": ("-.", "^", ".."), "proj": (":", "D", "xx"), "full": ("-", "x", "++"), "ft": ("--", "P", "oo"), "vv": ("-.", "v", "--")}
LAB = {"deg": "Degraded DCC", "gate": "Gated compensation (active-PV)", "base": "PI-GNN baseline", "proj": "PI-GNN + projection", "full": "Full DCC reference", "ft": "PI-GNN + fine-tune (in-sample)", "vv": "Local Volt/Var"}
MAP = {"degraded_dcc_iter03_drop0p5": "deg", "gated_delta_q_voltage_proportional_k1_bmax0p2": "gate", "pignn_imitation_baseline_exp2": "base", "pignn_physics_safety_projection": "proj", "full_dcc_iter20_drop0": "full", "pignn_physics_safety_projection_finetune_case141": "ft"}
manifest = []
mapping = []
captions = []
qas = []

def source(relative, newname):
    p = ROOT / relative
    b = p.read_bytes()
    dest = SRC / newname
    dest.write_bytes(b)
    manifest.append({"source": p.as_posix(), "copy": dest.relative_to(OUT).as_posix(), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)})
    return pd.read_csv(dest)

def table(df, name):
    df.to_csv(TAB / name, index=False, encoding="utf-8-sig")
    return "tables/" + name

def save(fig, name, label, oldfile, sourcetext, methods, caption, protocol="historical_active_PV"):
    for ext in ("png", "pdf", "svg", "tiff"):
        kw = {"dpi": 400 if ext == "png" else 600} if ext in ("png", "tiff") else {}
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(FIG / (name + "." + ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    svg = ET.fromstring((FIG / (name + ".svg")).read_text(encoding="utf-8"))
    textcount = sum(1 for e in svg.iter() if e.tag.endswith("}text"))
    qas.append({"stem": name, "svg_text_nodes": textcount, "export_count": 4, "visual_check": "pending"})
    mapping.append({"original_label": label, "original_graphic": oldfile, "new_stem": "figures/" + name,
                    "source_data": sourcetext, "method_set": methods, "protocol": protocol,
                    "completion": "redrawn_from_saved_data_not_merged", "formats": "PNG; PDF; SVG; TIFF 600dpi"})
    captions.append("### " + label + "\n\n" + caption + "\n\nSource: " + sourcetext + ".\n")

def line(ax, x, y, key, label=None, markevery=None, lw=1.2):
    ls, mk, _ = STYLE[key]
    return ax.plot(x, y, color=COL[key], linestyle=ls, marker=mk, linewidth=lw,
                   markersize=3.7, markerfacecolor="white", markeredgewidth=.8,
                   markevery=markevery, label=label or LAB[key])[0]

def finish(axes):
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.grid(axis="y", color="#DDDDDD", linewidth=.45)
        ax.text(-.12, 1.04, chr(97+i), transform=ax.transAxes, weight="bold", size=9)

# These are the exact historical sources used by the submitted figure builder.
summ = source("论文/初稿/实验3_PI-GNN安全投影主方法/summary.csv", "f6_historical_method_summary.csv")
seed3 = source("论文/初稿/实验3_PI-GNN安全投影主方法/seed_summary.csv", "f6_historical_exp3_seed_summary.csv")
seed2 = source("论文/初稿/实验2_PI-GNN对比算法/seed_summary.csv", "f6_historical_exp2_seed_summary.csv")
comm = source("analysis_outputs/exp1_robustness_sweep/summary.csv", "f6_historical_exp1_summary.csv")
pars = source("analysis_outputs/exp1_robustness_sweep/parameter_sweep.csv", "f6_historical_parameter_grid.csv")
train2 = source("论文/初稿/实验2_PI-GNN对比算法/training_log.csv", "f6_historical_exp2_training_log.csv")
train3 = source("论文/初稿/实验3_PI-GNN安全投影主方法/training_log.csv", "f6_historical_exp3_training_log.csv")
day = source("analysis_outputs/case33_final_reference_comparison/case33_day904_three_method_timeseries.csv", "f6_historical_day904_timeseries.csv")
oldbase = "论文/初稿/WileyDesign/已投稿-初稿latex/images/en/"
metrics = [("high_steps", "HV steps"), ("mean_out_pct", "Bus-time violation (%)"), ("max_v", "Mean of seed maxima (p.u.)")]
summary_checks = []
for case, scope, keys, name, label in [
    ("case33_3min_final", "top12", ["deg", "gate", "base", "proj", "full"], "f6_hist_case33_comparison", "fig:case33"),
    ("case141_3min_final", "top3_zero_shot", ["deg", "gate", "base", "proj", "ft", "full"], "f6_hist_case141_comparison", "fig:case141")]:
    rows = []
    for key in keys:
        method = next(m for m,k in MAP.items() if k == key)
        sc = "top3_finetune" if key == "ft" else scope
        row = summ[(summ["case"] == case) & (summ["scope"] == sc) & (summ["method"] == method)].iloc[0].copy()
        row["plot_key"] = key
        row["n_training_seeds"] = 3 if key in ("base", "proj", "ft") else 1
        if key in ("base", "proj", "ft"):
            raw = seed2 if key == "base" else seed3
            rawmethod = "pignn_residual_baseline" if key == "base" else method
            sr = raw[(raw["case"] == case) & (raw["scope"] == sc) & (raw["method"] == rawmethod)]
            assert len(sr) == 3, (case,key,len(sr))
            for metric in ("high_steps", "low_steps", "mean_out_pct", "max_v"):
                diff = abs(float(sr[metric].mean()) - float(row[metric]))
                assert diff < 1e-10, (case,key,metric,diff)
                summary_checks.append({"case":case,"key":key,"metric":metric,"seed_mean":float(sr[metric].mean()),"saved_summary":float(row[metric]),"abs_diff":diff})
        rows.append(row)
    d = pd.DataFrame(rows)
    srcname = table(d, name + "_source.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.35), layout="constrained")
    x = np.arange(len(d))
    short = {"deg":"Degraded\nDCC", "gate":"Gated\n(active-PV)", "base":"PI-GNN\nbaseline", "proj":"PI-GNN\n+projection", "ft":"PI-GNN\n+fine-tune", "full":"Full DCC"}
    panels = metrics if "33" in case else [("high_steps", "HV steps"), ("low_steps", "LV steps"), ("max_v", "Mean of seed maxima (p.u.)")]
    for ax, (metric, ylabel) in zip(axes, panels):
        values = d[metric].to_numpy(float) * (100 if metric == "mean_out_pct" else 1)
        for j, (key,v) in enumerate(zip(keys,values)):
            _, mk, hatch = STYLE[key]
            if metric == "max_v":
                ax.plot(j,v,marker=mk,color=COL[key],ms=5,markerfacecolor="white",markeredgewidth=1.1,ls="none")
            else:
                ax.bar(j,v,color="white",edgecolor=COL[key],hatch=hatch,width=.65,linewidth=.9)
                ax.plot(j,v,marker=mk,color=COL[key],ms=3,ls="none")
                if metric.endswith("steps"):
                    ax.annotate(f"{v:.2f}".rstrip('0').rstrip('.'),(j,v),xytext=(0,3),textcoords="offset points",ha="center",size=6)
        ax.set_xticks(x,[short[k] for k in keys],rotation=40,ha="right")
        ax.set_ylabel(ylabel)
        ax.margins(y=.18)
        if metric == "max_v":
            ax.axhline(1.05,color="black",ls=":",lw=.8)
            ax.set_ylim(1.043, max(values)+.005)
    finish(axes)
    fig.suptitle(("case33 top12" if "33" in case else "case141 top3") + " | historical protocol",fontsize=10)
    fig.text(.5,-.01,"DCC/gated/full: saved single communication seed; PI-GNN: mean of 3 training seeds",ha="center",size=7)
    cap = ("Historical controller comparison on " + ("case33 top12" if "33" in case else "case141 top3") + ". Gated compensation uses the original active-PV eligibility. Hatched bars and different point symbols identify the methods without relying on color. PI-GNN baseline and PI-GNN + projection retain their distinct saved method identities; plotted PI-GNN values are arithmetic means over training seeds 0, 1 and 2, each evaluated with the historical environment seed 0. DCC, gated and full DCC are saved single-seed descriptive results. Maximum-voltage entries for the PI-GNN methods are means of per-seed maxima, not pooled maxima. No confidence interval or statistical ranking is inferred. The downstream environment clips all executed Q commands to capacity, so the projection label does not isolate a projection-removal causal effect. " + ("The fine-tuned case141 model was trained and evaluated on the same three days and is an in-sample adaptation, not independent generalization. " if "141" in case else "") + "These historical results are separate from the newer unmasked static-pairing supplement.")
    save(fig,name,label,oldbase+("fig_case33_comparison.png" if "33" in case else "fig_case141_generalization.png"),srcname,"; ".join(LAB[k] for k in keys),cap)
table(pd.DataFrame(summary_checks),"f6_seed_summary_crosscheck.csv")

grid = comm[(comm["experiment"] == "communication_sweep") & (comm["scenario"] == "case33_3min_final")].copy()
assert len(grid) == 40
table(grid,"f6_historical_comm_grid_40.csv")
degraded = grid[grid["controller"] == "degraded_dcc"]
trend = degraded.groupby("dcc_max_iters",as_index=False)[["high_steps","mean_out_pct","max_v"]].mean()
table(trend,"f6_historical_iteration_trend.csv")
fig,axes=plt.subplots(1,2,figsize=(7.2,2.7),layout="constrained")
for ax,metric,ylabel in zip(axes,["high_steps","mean_out_pct"],["Mean HV steps","Mean bus-time violation (%)"]):
    line(ax,trend.dcc_max_iters,trend[metric]*(100 if metric=="mean_out_pct" else 1),"deg")
    ax.set_xticks(trend.dcc_max_iters)
    ax.set_xlabel("Maximum consensus/local updates per step")
    ax.set_ylabel(ylabel)
finish(axes)
fig.suptitle("Degraded DCC | historical communication-grid marginal means",fontsize=10)
save(fig,"f6_hist_comm_iteration","fig:comm-iteration",oldbase+"fig_comm_iteration.png","tables/f6_historical_iteration_trend.csv; tables/f6_historical_comm_grid_40.csv",LAB["deg"],"Historical degraded-DCC trends averaged equally over the four dropout settings 0, 0.3, 0.5 and 0.7 at each iteration budget. The averages are over communication settings, not independent random-seed repeats; no confidence interval is implied. The budget also limits local control/power-flow updates, so the change cannot be attributed solely to consensus messages. Separate panels avoid mixing count and percentage units.")

iters=[1,3,5,10,20]
drops=[0.,.3,.5,.7]
a=grid[grid.controller=="degraded_dcc"].pivot(index="dcc_max_iters",columns="comm_dropout",values="high_steps").reindex(index=iters,columns=drops).to_numpy()
b=grid[grid.controller=="gated_delta_q"].pivot(index="dcc_max_iters",columns="comm_dropout",values="high_steps").reindex(index=iters,columns=drops).to_numpy()
assert np.isfinite(a).all() and np.isfinite(b).all()
reduction=np.divide(a-b,a,out=np.full(a.shape,np.nan,dtype=float),where=a>0)*100
redrows=[]
for i,iteration in enumerate(iters):
    for j,drop in enumerate(drops):
        redrows.append({"rounds":iteration,"dropout":drop,"dcc_hv":a[i,j],"gated_hv":b[i,j],"reduction_pct":reduction[i,j],"reduction_status":"not_defined_zero_baseline" if a[i,j]==0 else "defined"})
table(pd.DataFrame(redrows),"f6_historical_grid_values.csv")
for arr,slug,label,title in [(a,"degraded","fig:grid-degraded","Degraded DCC"),(b,"gated","fig:grid-gated","Gated compensation (active-PV)"),(reduction,"reduction","fig:grid-reduction","HV-step reduction")]:
    fig,ax=plt.subplots(figsize=(3.6,3.05),layout="constrained")
    im=ax.imshow(np.ma.masked_invalid(arr),vmin=0,vmax=100 if slug=="reduction" else max(a.max(),b.max()),cmap="cividis",aspect="auto")
    for i in range(5):
        for j in range(4):
            v=arr[i,j]
            txt="N/A*" if not np.isfinite(v) else (f"{v:.1f}" if slug=="reduction" else f"{v:.0f}")
            ax.text(j,i,txt,ha="center",va="center",size=7,color="white" if np.isfinite(v) and v < im.norm.vmax*.5 else "black")
    ax.set_xticks(range(4),[str(x) for x in drops]);ax.set_yticks(range(5),iters)
    ax.set_xlabel("Communication dropout probability")
    ax.set_ylabel("Maximum updates per sampling step")
    ax.set_title(title+" | historical",fontsize=9)
    fig.colorbar(im,ax=ax,label="Reduction (%)" if slug=="reduction" else "HV steps",fraction=.055,pad=.03)
    if slug=="reduction":
        fig.text(.5,-.015,"* N/A: baseline HV = 0 (0/0); not a failed solve",ha="center",size=7)
    cap="Historical case33 top12 communication grid, one saved communication seed per setting. Rows are the actual per-step update budgets and columns are dropout probabilities; this is not a five-controller color map. Degraded and gated HV maps use the identical 0-to-"+str(int(a.max()))+" count scale, with numeric cell annotations. "
    cap+=("Percentage reduction is 100(HV_DCC-HV_gated)/HV_DCC only when HV_DCC>0. Cells with both counts zero are labelled N/A, rather than presenting the undefined 0/0 as zero efficacy. No failed solver cell was present in this saved grid. " if slug=="reduction" else "Zero is a measured zero HV count, not missing data. ")
    cap+="The gated data use the historical active-PV protocol; this is a descriptive historical grid, not the newer ten-seed unmasked sweep."
    save(fig,"f6_hist_grid_"+slug,label,oldbase+"fig_gated_grid_"+slug+".png","tables/f6_historical_grid_values.csv; tables/f6_historical_comm_grid_40.csv","Degraded DCC; Gated compensation (active-PV)",cap)

for param,slug,label,display in [("gated_beta_max","beta","fig:beta",r"$\beta_{max}$"),("gated_voltage_margin","margin","fig:margin",r"$m$")]:
    marginal=pars.groupby(param,as_index=False)[["high_steps","q_abs","line_loss"]].mean()
    fixed=pars[np.isclose(pars.gated_k,1.) & (np.isclose(pars.gated_voltage_margin,.05) if slug=="beta" else np.isclose(pars.gated_beta_max,.2))].sort_values(param)
    assert len(fixed)==3
    m=marginal.copy();m["series"]="marginal_over_12_other_parameter_combinations"
    f=fixed[[param,"high_steps","q_abs","line_loss"]].copy();f["series"]="fixed_default_other_parameters"
    data=pd.concat([m,f],ignore_index=True)
    srcname=table(data,"f6_historical_"+slug+"_marginal_and_fixed.csv")
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.85),layout="constrained")
    for ax,metric,ylabel in zip(axes,["high_steps","q_abs","line_loss"],["HV steps","Mean |Q| (MVAr)","Mean line loss (MW)"]):
        line(ax,marginal[param],marginal[metric],"deg",label="Marginal mean (12 combinations)")
        line(ax,fixed[param],fixed[metric],"gate",label="Other parameters fixed at defaults")
        ax.set_xlabel(display);ax.set_ylabel(ylabel);ax.set_xticks(marginal[param])
    finish(axes)
    fig.suptitle("Gated compensation (active-PV) | historical "+slug+" sensitivity",fontsize=10)
    axes[0].legend(loc="upper right",fontsize=6)
    cap="Historical case33 top12 parameter sensitivity at three updates per step and dropout 0.5. Dashed circles reproduce the original marginal trend by averaging all 12 combinations of the other two parameters at each displayed value; solid squares show the conditional slice with k=1 and "+("m=0.05" if slug=="beta" else "beta_max=0.2")+". These two series have different conditioning and must not be interpreted as random-seed uncertainty. Every grid point covers the same 12 stress days. The Q and loss units are MVAr and MW, respectively, consistent with the source code and CSV; no system-base conversion to p.u. was applied. The historical active-PV results remain separate from the newer unmasked sensitivity supplement."
    save(fig,"f6_hist_"+slug+"_sensitivity",label,oldbase+"fig_"+slug+"_sensitivity.png",srcname+"; source_data/f6_historical_parameter_grid.csv","Gated compensation (active-PV); marginal and fixed-default views",cap)

assert all(day.groupby("method").size()==480)
assert day.groupby("method").t.apply(lambda x:set(x)==set(range(480))).all()
fig,axes=plt.subplots(3,1,figsize=(7.2,5.6),sharex=True)
fig.subplots_adjust(left=.12,right=.98,bottom=.09,top=.82,hspace=.28)
for ax,metric,ylabel in zip(axes,["max_v","mean_abs_q","line_loss"],["Max voltage (p.u.)","Mean |Q| (MVAr)","Line loss (MW)"]):
    for meth,key in [("degraded_dcc_iter03_drop0p5","deg"),("gated_delta_q_voltage_proportional_k1_bmax0p2","gate"),("full_dcc_iter20_drop0","full")]:
        d=day[day.method==meth].sort_values("t").set_index("t").reindex(range(480))
        line(ax,np.arange(480)*.05,d[metric],key,markevery=30)
    ax.set_ylabel(ylabel)
    if metric=="max_v":ax.axhline(1.05,color="black",ls=":",lw=.8)
finish(axes)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,fontsize=7,loc="upper center",bbox_to_anchor=(.54,.92))
axes[-1].set_xlabel("Elapsed time from saved step 0 (h; 3-min samples)")
axes[-1].set_xticks(np.arange(0,25,3));axes[-1].set_xlim(0,24)
fig.suptitle("case33 day904 | historical three-controller replay",fontsize=10,y=.98)
save(fig,"f6_hist_day904_timeseries","fig:day904",oldbase+"fig_day904_timeseries_3panel.png","source_data/f6_historical_day904_timeseries.csv","Degraded DCC; Gated compensation (active-PV); Full DCC reference","Historical case33 day904 trajectories for degraded DCC, original active-PV gated compensation and full DCC reference. Curves retain all 480 saved samples, sorted by the integer step t; markers are shown every 30 samples only for readability. Elapsed time is 0.05t h, while saved timestamps run from 00:03 to the next 00:00; sorting by the time-of-day clock would misplace the final sample and was not used. Mean |Q| is MVAr and line loss is MW. The horizontal dotted line marks 1.05 p.u. Full DCC uses a different communication budget and active-power policy, and is not a Pareto optimum or universal bound. The CSV has no explicit power-flow-success flag; all 1,440 plotted method-samples are finite, but that alone is not an independently verified solver-success certificate.")

records=[]
fig,ax=plt.subplots(figsize=(7.2,3.25),layout="constrained")
for d,key,label in [(train2,"base",LAB["base"]),(train3[train3.ablation=="full_physics_projection"],"proj",LAB["proj"])]:
    assert d.seed.nunique()==3
    for seed,sd in d.groupby("seed"):
        sd=sd.sort_values("epoch")
        ax.plot(sd.epoch,sd.val_loss,color=COL[key],lw=.35,alpha=.35)
    g=d.groupby("epoch",as_index=False).agg(mean_val_loss=("val_loss","mean"),seed_count=("seed","nunique"),minimum_val_loss=("val_loss","min"),maximum_val_loss=("val_loss","max"))
    assert (g.seed_count==3).all()
    g["method"]=label;records.append(g)
    line(ax,g.epoch,g.mean_val_loss,key,label=label+" (3-seed mean)",markevery=25)
ax.set_yscale("log");ax.set_xlabel("Epoch");ax.set_ylabel("Recorded validation objective (log scale)")
ax.set_title("PI-GNN historical training records",fontsize=10)
ax.legend(loc="upper right");ax.grid(axis="y",which="major",color="#DDDDDD",lw=.45)
training_src=table(pd.concat(records,ignore_index=True),"f6_historical_training_curves.csv")
save(fig,"f6_hist_pignn_training","fig:training",oldbase+"fig_pignn_training.png",training_src+"; source_data/f6_historical_exp2_training_log.csv; source_data/f6_historical_exp3_training_log.csv","PI-GNN baseline; PI-GNN + projection","Historical PI-GNN validation-objective logs. Thin lines are the three individual training seeds and marked thick lines are their arithmetic means at each epoch. The imitation-baseline and physics-regularized projection models optimize different recorded objectives, so their absolute loss values do not quantify relative controller quality or prove optimization of the AC system. These are the case33 validation histories; they do not describe the case141 fine-tuning log, where validation was not independent. Training-loss decrease is not a physical stability or power-flow convergence certificate.")

# Separate supplementary replays retain actual failures and never add absent GNN/full-DCC curves.
failure_rows=[]
for case,dayno in [("case33",904),("case141",865)]:
    raw=source(f"论文/修订工作区_GTD-2026-06-0468/tables/new_{case}_day{dayno}_dynamic_source.csv",f"f6_supp_{case}_day{dayno}_dynamic_source.csv")
    fig,axes=plt.subplots(4,1,figsize=(7.2,7.1),sharex=True)
    fig.subplots_adjust(left=.14,right=.98,bottom=.09,top=.81,hspace=.36)
    for method,key,lab in [("dcc","deg","Degraded DCC"),("gated","gate","Gated compensation (unmasked static pair)"),("local_volt_var","vv","Local Volt/Var")]:
        sub=raw[raw.method==method].set_index("step").sort_index().reindex(range(480))
        if sub.empty or sub["method"].notna().sum()==0:
            # Stored label spelling is not inferred into an invented curve.
            raise AssertionError((case,method,raw.method.unique().tolist()))
        success=sub.pf_success.eq(True)
        missing=sub.method.isna()
        failure_rows.append({"scenario":case,"day":dayno,"method":method,"expected":480,"observed":int(sub.method.notna().sum()),"pf_failed":int((~success&~missing).sum()),"missing":int(missing.sum()),"full_day_complete":bool(success.all())})
        for ax,metric in zip(axes,["max_v","min_v","q_utilization_active_mean","line_loss_mwh"]):
            y=sub[metric].copy()
            y[~success]=np.nan
            if metric=="line_loss_mwh":y=y/.05
            line(ax,np.arange(480)*.05,y,key,label=lab,markevery=30)
        bad=np.where((~success&~missing).to_numpy())[0]
        if len(bad):
            axes[0].plot(bad*.05,np.full(len(bad),-.07),ls="none",marker="x",ms=3,color=COL[key],transform=axes[0].get_xaxis_transform(),clip_on=False,label=f"{lab}: failed solve (crosses below a)")
    for ax,ylabel in zip(axes,["Max voltage (p.u.)","Min voltage (p.u.)","Active-agent mean |Q|/capacity","Line loss (MW)"]):ax.set_ylabel(ylabel)
    axes[0].axhline(1.05,color="black",ls=":",lw=.8)
    axes[1].axhline(.95,color="black",ls=":",lw=.8)
    axes[-1].set_xlabel("Elapsed time from saved step 0 (h; 3-min samples)")
    axes[-1].set_xticks(np.arange(0,25,3));axes[-1].set_xlim(0,24)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,fontsize=6,loc="upper center",bbox_to_anchor=(.54,.93))
    finish(axes)
    fig.suptitle(f"{case} day{dayno} | supplementary static-paired protocol",fontsize=10,y=.98)
    save(fig,f"f6_supp_{case}_day{dayno}",f"SUPP:{case}_day{dayno}","New supplementary figure; no original manuscript label",f"source_data/f6_supp_{case}_day{dayno}_dynamic_source.csv","Degraded DCC; Gated compensation (unmasked static pair); Local Volt/Var",f"Supplementary {case} day{dayno} static-paired replay, seed 0, three DCC updates per step and dropout 0.5. The gated rule is unmasked and evaluated against the same frozen post-DCC state; it is not a full-protocol active-PV reproduction. Only the three methods present in the saved data are shown; no PI-GNN or full-DCC trajectory is available under this supplementary replay protocol. All 480 expected integer steps are retained. A failed solve produces a line break and a separate failure mark; case141 local Volt/Var has 111 failed steps, so successful fragments do not define a complete-day performance ranking. Active-agent utilization uses Pmppt>1e-6 and positive capacity; no-active times remain NaN rather than zero. Three-minute energy records are divided by 0.05 h to show line-loss power in MW. This is a quasi-static replay and does not establish actuator dynamics, closed-loop stability or universal safety.","supplementary_unmasked_static_pair")

table(pd.DataFrame(failure_rows),"f6_supplementary_completeness.csv")
table(pd.DataFrame(mapping),"f6_original_new_source_method_status.csv")
(TAB/"f6_source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
(TAB/"f6_export_qa.json").write_text(json.dumps({"backend":"Python matplotlib", "figures":qas,"expected_original_result_labels":10,"redrawn_original_result_labels":10,"supplementary_figures":2,"new_power_flow_or_training":False},ensure_ascii=False,indent=2),encoding="utf-8")
(SEC/"F6_figure_captions.md").write_text("# F6 Figure captions for independent insertion drafts\n\nAll captions are prepared for possible insertion; the submitted figures have not been replaced.\n\n"+"\n".join(captions),encoding="utf-8")
print(json.dumps({"figures":len(mapping),"historical":10,"supplementary":2,"output":str(OUT),"completeness":failure_rows},ensure_ascii=False))
