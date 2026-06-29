import argparse
import contextlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from run_hybrid_dcc_baseline import (
    DAY904,
    DEFAULT_TOP_K,
    HOUR,
    INTERVAL,
    MAX_STEPS,
    STRATEGY_DCC,
    SWEEP_CONFIGS,
    TOP_SUBDIR,
    _write_csv,
    load_screen_days,
    make_env,
    record_step,
    summarize_episode,
)


OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_phase2c_robustness"
CONFIG_NAME = "limited-q"
STRATEGY_RESIDUAL = "residual_matd3"
DEFAULT_DCC_MAX_ITERS = (1, 3, 5, 20)
DEFAULT_COMM_DROPOUTS = (0.0, 0.3, 0.5)
METRIC_COLUMNS = [
    "mean_out_pct",
    "max_v",
    "line_loss",
    "q_abs",
    "curtailment",
    "jain_fairness",
    "dcc_converged_ratio",
    "mean_dcc_iters",
    "mean_dropout_rate_actual",
    "mean_reward",
]


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def _parse_csv_numbers(value, cast):
    if isinstance(value, (list, tuple)):
        return [cast(v) for v in value]
    return [cast(item.strip()) for item in str(value).split(",") if item.strip()]


def dropout_label(dropout):
    text = f"{float(dropout):.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def setting_id(dcc_max_iters, comm_dropout):
    return f"limitedq_iter{int(dcc_max_iters):02d}_drop{dropout_label(comm_dropout)}"


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def run_dcc_episode(day, screen_rank, dcc_max_iters, comm_dropout, seed, max_steps):
    env_overrides = dict(SWEEP_CONFIGS[CONFIG_NAME]["env_overrides"])
    env_overrides.update(
        {
            "dcc_max_iters": int(dcc_max_iters),
            "dcc_dropout_prob": float(comm_dropout),
            "seed": int(seed),
        }
    )
    env, _ = make_env(env_overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)

    dcc = env.make_default_dcc_controller()
    droop = env.make_default_droop_controller()
    rows = []
    for t in range(int(max_steps)):
        reward, done, info = env.run_dcc_baseline_step(
            dcc_controller=dcc,
            droop_controller=droop,
            max_iters=int(dcc_max_iters),
            tol=getattr(env.args, "dcc_tol", 1.0e-4),
        )
        info = dict(info)
        info["screen_rank"] = screen_rank
        info["v_tp"] = dcc.v_tp.copy()
        info["control_converged"] = info.get("dcc_converged", 0.0)
        row = record_step(env, reward, day, t, info, CONFIG_NAME, STRATEGY_DCC)
        row["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
        row["dcc_max_iters_config"] = int(dcc_max_iters)
        row["comm_dropout"] = float(comm_dropout)
        rows.append(row)
        if done:
            break
        if t < int(max_steps) - 1:
            _advance_env(env)

    df = pd.DataFrame(rows)
    summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, STRATEGY_DCC)
    summary["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
    summary["dcc_max_iters"] = int(dcc_max_iters)
    summary["comm_dropout"] = float(comm_dropout)
    return df, summary


def aggregate_summaries(rows, scope, dcc_max_iters, comm_dropout, strategy=None):
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No rows available for {scope}.")
    strategy = strategy or str(df["strategy"].iloc[0])
    return {
        "scope": scope,
        "config": CONFIG_NAME,
        "strategy": strategy,
        "setting_id": setting_id(dcc_max_iters, comm_dropout),
        "days": int(df["day"].nunique()),
        "dcc_max_iters": int(dcc_max_iters),
        "comm_dropout": float(comm_dropout),
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "curtailment_mwh": float(df["total_curtailment_mwh"].sum()),
        "mean_curtailment_ratio": float(df["mean_curtailment_ratio"].mean()),
        "jain_fairness": float(df["jain_fairness"].mean()),
        "fairness_var": float(df["fairness_var"].mean()),
        "dcc_converged_ratio": float(df["dcc_converged_ratio"].mean()),
        "mean_dcc_iters": float(df["mean_dcc_iters"].mean()),
        "mean_dropout_rate_actual": float(df["mean_dropout_rate_actual"].mean()),
        "mean_active_edge_count": float(df["mean_active_edge_count"].mean()),
        "mean_reward": float(df["mean_reward"].mean()),
        "out_steps": int(df["out_steps"].sum()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "max_over_voltage_violation": float(df["max_over_voltage_violation"].max()),
    }


def choose_setting(table):
    top = table[table["scope"] == f"top{DEFAULT_TOP_K}"].copy()
    if top.empty:
        top = table[table["scope"].str.startswith("top")].copy()
    if top.empty:
        raise ValueError("No top-k rows available for setting selection.")

    base = top[(top["dcc_max_iters"] == 20) & (np.isclose(top["comm_dropout"], 0.0))]
    base_row = base.iloc[0] if not base.empty else top.iloc[0]
    candidates = top[
        ~((top["dcc_max_iters"] == int(base_row["dcc_max_iters"])) & (np.isclose(top["comm_dropout"], base_row["comm_dropout"])))
    ].copy()
    if candidates.empty:
        candidates = top.copy()

    not_collapsed = candidates[(candidates["mean_out_pct"] <= 0.05) & (candidates["max_v"] <= 1.08)].copy()
    if not_collapsed.empty:
        not_collapsed = candidates.copy()

    violation_candidates = not_collapsed[
        (not_collapsed["mean_out_pct"] > 0.0) | (not_collapsed["max_v"] > 1.05)
    ].copy()
    if not violation_candidates.empty:
        violation_candidates = violation_candidates.sort_values(
            ["mean_out_pct", "max_v", "comm_dropout"], ascending=[False, False, False]
        )
        selected = violation_candidates.iloc[0]
        reason = "selected strongest non-collapsed voltage degradation"
    else:
        base_line = max(abs(float(base_row["line_loss"])), 1.0e-12)
        base_q = max(abs(float(base_row["q_abs"])), 1.0e-12)
        base_curt = max(abs(float(base_row["curtailment"])), 1.0e-12)
        not_collapsed["degradation_score"] = (
            np.maximum(not_collapsed["line_loss"] / base_line - 1.0, 0.0)
            + np.maximum(not_collapsed["q_abs"] / base_q - 1.0, 0.0)
            + np.maximum(not_collapsed["curtailment"] / base_curt - 1.0, 0.0)
            + np.maximum(1.0 - not_collapsed["dcc_converged_ratio"], 0.0)
        )
        selected = not_collapsed.sort_values("degradation_score", ascending=False).iloc[0]
        reason = "selected largest non-collapsed cost/convergence degradation"

    return {
        "selected_at": datetime.now().isoformat(timespec="seconds"),
        "reason": reason,
        "scope": str(selected["scope"]),
        "config": CONFIG_NAME,
        "setting_id": str(selected["setting_id"]),
        "dcc_max_iters": int(selected["dcc_max_iters"]),
        "comm_dropout": float(selected["comm_dropout"]),
        "metrics": {col: float(selected[col]) for col in METRIC_COLUMNS if col in selected},
        "baseline_reference": {
            "setting_id": str(base_row["setting_id"]),
            "dcc_max_iters": int(base_row["dcc_max_iters"]),
            "comm_dropout": float(base_row["comm_dropout"]),
            "metrics": {col: float(base_row[col]) for col in METRIC_COLUMNS if col in base_row},
        },
    }


def build_baseline_grid(args):
    out_dir = Path(args.out_dir)
    day904_dir = out_dir / "day904"
    top_dir = out_dir / TOP_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    top_days = load_screen_days(args.top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1
    dcc_max_iters_values = _parse_csv_numbers(args.dcc_max_iters, int)
    dropout_values = _parse_csv_numbers(args.comm_dropouts, float)

    baseline_rows = []
    all_day_summaries = []
    metadata_settings = []

    for dcc_max_iters in dcc_max_iters_values:
        for comm_dropout in dropout_values:
            sid = setting_id(dcc_max_iters, comm_dropout)
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] baseline {sid}",
                flush=True,
            )
            day904_df, day904_summary = run_dcc_episode(
                DAY904, day904_rank, dcc_max_iters, comm_dropout, args.seed, args.max_steps
            )
            _write_csv(day904_df, day904_dir / f"case33_day904_{sid}_{STRATEGY_DCC}_timeseries.csv")
            _write_csv(pd.DataFrame([day904_summary]), day904_dir / f"case33_day904_{sid}_{STRATEGY_DCC}_summary.csv")

            top_rows = []
            top_dfs = []
            for rank, day in enumerate(top_days, start=1):
                if day == DAY904:
                    df = day904_df.copy()
                    df["screen_rank"] = rank
                    summary = dict(day904_summary)
                    summary["screen_rank"] = rank
                else:
                    df, summary = run_dcc_episode(day, rank, dcc_max_iters, comm_dropout, args.seed, args.max_steps)
                top_rows.append(summary)
                top_dfs.append(df)

            top_summary = pd.DataFrame(top_rows).sort_values(["screen_rank", "day"]).reset_index(drop=True)
            top_timeseries = pd.concat(top_dfs, ignore_index=True)
            _write_csv(top_summary, top_dir / f"case33_top{args.top_k}_{sid}_{STRATEGY_DCC}_summary.csv")
            _write_csv(top_timeseries, top_dir / f"case33_top{args.top_k}_{sid}_{STRATEGY_DCC}_timeseries.csv")

            baseline_rows.append(aggregate_summaries([day904_summary], "day904", dcc_max_iters, comm_dropout))
            baseline_rows.append(aggregate_summaries(top_rows, f"top{args.top_k}", dcc_max_iters, comm_dropout))
            all_day_summaries.append(pd.DataFrame([day904_summary]))
            all_day_summaries.append(top_summary.assign(scope=f"top{args.top_k}"))
            metadata_settings.append(
                {
                    "setting_id": sid,
                    "dcc_max_iters": int(dcc_max_iters),
                    "comm_dropout": float(comm_dropout),
                    "seed": int(args.seed),
                    "max_steps": int(args.max_steps),
                }
            )

    table = pd.DataFrame(baseline_rows).sort_values(["scope", "dcc_max_iters", "comm_dropout"]).reset_index(drop=True)
    _write_csv(table, out_dir / "degraded_dcc_baseline_table.csv")
    _write_csv(
        pd.concat(all_day_summaries, ignore_index=True),
        out_dir / "degraded_dcc_day_summaries.csv",
    )
    selected = choose_setting(table)
    with open(out_dir / "selected_setting.json", "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(out_dir / "phase2c_baseline_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": CONFIG_NAME,
                "top_days": [int(day) for day in top_days],
                "day904_rank_in_top": int(day904_rank),
                "settings": metadata_settings,
                "output_files": {
                    "baseline_table": str(out_dir / "degraded_dcc_baseline_table.csv"),
                    "day_summaries": str(out_dir / "degraded_dcc_day_summaries.csv"),
                    "selected_setting": str(out_dir / "selected_setting.json"),
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
    print(table.to_string(index=False))
    print(json.dumps(selected, indent=2, ensure_ascii=False, default=_json_default))
    return table, selected


def _summary_rows_to_metric_rows(rows, scope, dcc_max_iters, comm_dropout, strategy):
    return aggregate_summaries(rows, scope, dcc_max_iters, comm_dropout, strategy=strategy)


def compare_residual(args):
    out_dir = Path(args.out_dir)
    residual_out_dir = Path(args.residual_out_dir)
    baseline_table = pd.read_csv(out_dir / "degraded_dcc_baseline_table.csv")
    selected_path = Path(args.selected_setting_json) if args.selected_setting_json else out_dir / "selected_setting.json"
    with open(selected_path, "r", encoding="utf-8") as f:
        selected = json.load(f)
    dcc_max_iters = int(selected["dcc_max_iters"])
    comm_dropout = float(selected["comm_dropout"])

    day904_summary_path = residual_out_dir / "day904" / f"case33_day904_{CONFIG_NAME}_{STRATEGY_RESIDUAL}_summary.csv"
    top_summary_path = (
        residual_out_dir
        / TOP_SUBDIR
        / f"case33_top{args.top_k}_{CONFIG_NAME}_{STRATEGY_RESIDUAL}_summary.csv"
    )
    day904_residual = pd.read_csv(day904_summary_path)
    top_residual = pd.read_csv(top_summary_path)

    residual_rows = [
        _summary_rows_to_metric_rows(
            day904_residual.to_dict("records"), "day904", dcc_max_iters, comm_dropout, STRATEGY_RESIDUAL
        ),
        _summary_rows_to_metric_rows(
            top_residual.to_dict("records"), f"top{args.top_k}", dcc_max_iters, comm_dropout, STRATEGY_RESIDUAL
        ),
    ]
    residual_table = pd.DataFrame(residual_rows)

    baseline_selected = baseline_table[
        (baseline_table["dcc_max_iters"] == dcc_max_iters)
        & (np.isclose(baseline_table["comm_dropout"], comm_dropout))
        & (baseline_table["scope"].isin(["day904", f"top{args.top_k}"]))
    ].copy()
    if baseline_selected.empty:
        raise ValueError(f"No degraded DCC baseline row found for {selected['setting_id']}.")

    comparison_rows = []
    for scope in ["day904", f"top{args.top_k}"]:
        baseline_row = baseline_selected[baseline_selected["scope"] == scope].iloc[0].to_dict()
        residual_row = residual_table[residual_table["scope"] == scope].iloc[0].to_dict()
        comparison_rows.append(baseline_row)
        comparison_rows.append(residual_row)
        delta = dict(residual_row)
        delta["strategy"] = "residual_minus_dcc"
        for col in METRIC_COLUMNS + ["curtailment_mwh", "mean_curtailment_ratio", "out_steps", "high_steps", "low_steps"]:
            if col in baseline_row and col in residual_row:
                delta[col] = float(residual_row[col]) - float(baseline_row[col])
        comparison_rows.append(delta)

    comparison = pd.DataFrame(comparison_rows)
    _write_csv(residual_table, out_dir / "phase2c_residual_metric_table.csv")
    _write_csv(comparison, out_dir / "residual_vs_degraded_dcc_comparison.csv")
    print(comparison.to_string(index=False))
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Run Phase 2C degraded DCC robustness baselines and comparisons.")
    parser.add_argument("--mode", choices=("baseline", "compare"), default="baseline")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--dcc-max-iters", default=",".join(str(v) for v in DEFAULT_DCC_MAX_ITERS))
    parser.add_argument("--comm-dropouts", default=",".join(str(v) for v in DEFAULT_COMM_DROPOUTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--residual-out-dir", type=Path, default=None)
    parser.add_argument("--selected-setting-json", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "baseline":
        build_baseline_grid(args)
    else:
        if args.residual_out_dir is None:
            raise ValueError("--residual-out-dir is required for --mode compare.")
        compare_residual(args)


if __name__ == "__main__":
    main()
