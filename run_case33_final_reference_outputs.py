import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_final_reference_comparison"
PHASE2E_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_gated_q_compensation_phase2e"
TOP_SUBDIR = "top_candidates"

DEGRADED_LABEL = "degraded_dcc_iter03_drop0p5"
GATED_LABEL = "gated_delta_q_voltage_proportional_k1_bmax0p2"
FULL_DCC_LABEL = "full_dcc_iter20_drop0"

METRIC_COLUMNS = [
    "mean_out_pct",
    "max_v",
    "high_steps",
    "low_steps",
    "q_abs",
    "line_loss",
    "curtailment",
    "reward",
    "jain_fairness",
    "dcc_converged_ratio",
]


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _safe_source(path):
    path = Path(path)
    if path.is_absolute():
        try:
            return str(path.relative_to(ROOT_DIR))
        except ValueError:
            return str(path)
    return str(path)


def _aggregate_summary(df, method, source):
    return {
        "method": method,
        "source": _safe_source(source),
        "days": int(df["day"].nunique()),
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "reward": float(df["mean_reward"].mean()),
        "jain_fairness": float(df["jain_fairness"].mean()),
        "dcc_converged_ratio": float(df["dcc_converged_ratio"].mean())
        if "dcc_converged_ratio" in df
        else np.nan,
    }


def build_top12_table(out_dir):
    out_dir = Path(out_dir)
    paths = {
        DEGRADED_LABEL: PHASE2E_DIR
        / TOP_SUBDIR
        / "case33_top12_limitedq_iter03_drop0p5_none_summary.csv",
        GATED_LABEL: PHASE2E_DIR
        / TOP_SUBDIR
        / "case33_top12_limitedq_iter03_drop0p5_voltage_proportional_k1_bmax0p2_summary.csv",
        FULL_DCC_LABEL: out_dir
        / TOP_SUBDIR
        / "case33_top12_limitedq_iter20_drop0_hybrid_dcc_summary.csv",
    }
    rows = []
    per_day_parts = []
    for method, path in paths.items():
        df = _read_csv(path)
        rows.append(_aggregate_summary(df, method, path))
        per_day_parts.append(df.assign(method=method, source=_safe_source(path)))

    comparison = pd.DataFrame(rows)
    comparison = comparison[["method", "days"] + METRIC_COLUMNS + ["source"]]
    comparison.to_csv(out_dir / "case33_top12_full_reference_comparison.csv", index=False)

    per_day = pd.concat(per_day_parts, ignore_index=True, sort=False)
    per_day.to_csv(out_dir / "case33_top12_full_reference_per_day_summary.csv", index=False)
    return comparison, per_day


def _timeseries_subset(path, method):
    df = _read_csv(path)
    cols = {
        "method": method,
        "day": df["day"].astype(int),
        "t": df["t"].astype(int),
        "timestamp": df["timestamp"],
        "max_v": df["max_v"].astype(float),
        "mean_abs_q": df["q_abs_mean"].astype(float),
        "curtailment_total": df["curtailment_total"].astype(float),
        "line_loss": df["line_loss_total"].astype(float),
        "dcc_converged": df["dcc_converged"].astype(float) if "dcc_converged" in df else np.nan,
        "delta_q_abs_mean": df["delta_q_commanded_abs_mean"].astype(float)
        if "delta_q_commanded_abs_mean" in df
        else np.nan,
        "q_residual_abs_mean": df["q_residual_abs_mean"].astype(float)
        if "q_residual_abs_mean" in df
        else np.nan,
    }
    return pd.DataFrame(cols)


def build_day904_timeseries(out_dir):
    out_dir = Path(out_dir)
    paths = {
        DEGRADED_LABEL: PHASE2E_DIR
        / "day904"
        / "case33_day904_limitedq_iter03_drop0p5_none_timeseries.csv",
        GATED_LABEL: PHASE2E_DIR
        / "day904"
        / "case33_day904_limitedq_iter03_drop0p5_voltage_proportional_k1_bmax0p2_timeseries.csv",
        FULL_DCC_LABEL: out_dir
        / "day904"
        / "case33_day904_limitedq_iter20_drop0_hybrid_dcc_timeseries.csv",
    }
    timeseries = pd.concat(
        [_timeseries_subset(path, method) for method, path in paths.items()],
        ignore_index=True,
    )
    csv_path = out_dir / "case33_day904_three_method_timeseries.csv"
    timeseries.to_csv(csv_path, index=False)
    return timeseries, csv_path


def plot_day904(timeseries, out_dir):
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    colors = {
        DEGRADED_LABEL: "#b23a48",
        GATED_LABEL: "#2563eb",
        FULL_DCC_LABEL: "#111827",
    }
    labels = {
        DEGRADED_LABEL: "degraded DCC",
        GATED_LABEL: "gated delta-q",
        FULL_DCC_LABEL: "full DCC iter20",
    }
    metrics = [
        ("max_v", "Max voltage (p.u.)"),
        ("mean_abs_q", "Mean abs Q (Mvar)"),
        ("curtailment_total", "Curtailment total (MW)"),
        ("line_loss", "Line loss (MW)"),
    ]
    for ax, (column, ylabel) in zip(axes, metrics):
        for method in [DEGRADED_LABEL, GATED_LABEL, FULL_DCC_LABEL]:
            part = timeseries[timeseries["method"] == method]
            ax.plot(part["t"], part[column], label=labels[method], color=colors[method], linewidth=1.8)
        if column == "max_v":
            ax.axhline(1.05, color="#6b7280", linestyle="--", linewidth=1.0)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("3-minute step on day904")
    axes[0].legend(loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Case33 day904: degraded DCC vs gated delta-q vs full DCC", y=0.995)
    fig.tight_layout()
    png_path = out_dir / "case33_day904_three_method_timeseries.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return png_path


def _markdown_table(df):
    table = df.copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.to_numpy()]
    return "\n".join([header, divider] + rows)


def write_readme(out_dir, comparison, png_path, csv_path):
    readme = Path(out_dir) / "README.md"
    display_cols = ["method", "days"] + METRIC_COLUMNS
    lines = [
        "# Case33 Final Reference Comparison",
        "",
        "Scenario: `case33_3min_final`. Config: `limited-q`.",
        "",
        "Compared methods:",
        "",
        "- degraded DCC: `dcc_max_iters=3`, `comm_dropout=0.5`",
        "- gated delta-q: `voltage_proportional_k1_bmax0p2` on the degraded DCC base",
        "- full DCC reference: `dcc_max_iters=20`, `comm_dropout=0.0`",
        "",
        "## Top12 Aggregate",
        "",
        _markdown_table(comparison[display_cols]),
        "",
        "## Day904 Timeseries",
        "",
        f"- CSV: `{csv_path.name}`",
        f"- PNG: `{png_path.name}`",
        "",
        "## Conclusion",
        "",
        "The full DCC reference removes high-voltage excursions on the case33 top12 set, but it uses much more reactive power and line loss than the gated delta-q controller. The gated delta-q controller nearly closes the voltage-safety gap under the degraded communication setting while keeping curtailment identical to the degraded DCC baseline. The remaining top12 violations are low-voltage steps inherited from the stressed limited-q setting, not high-voltage failures.",
        "",
        "Residual MARL is not part of this comparison and should remain only as a negative ablation.",
    ]
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build case33 final reference tables and day904 plots.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    comparison, _ = build_top12_table(args.out_dir)
    timeseries, csv_path = build_day904_timeseries(args.out_dir)
    png_path = plot_day904(timeseries, args.out_dir)
    write_readme(args.out_dir, comparison, png_path, csv_path)
    print(comparison.to_string(index=False))
    print(f"Wrote {csv_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
