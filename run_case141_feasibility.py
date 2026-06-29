import argparse
import contextlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
from run_hybrid_dcc_baseline import (
    HOUR,
    INTERVAL,
    _write_csv,
    record_step,
    summarize_episode,
)
from run_phase2c_robustness import setting_id
from run_phase2e_gated_q_compensation import apply_gated_delta_q, gated_policy_specs, make_compensator


SCENARIO = "case141_3min_final"
CONFIG_NAME = "limited-q"
OUT_DIR = ROOT_DIR / "analysis_outputs" / "case141_feasibility_check"
STRATEGY_DCC = "hybrid_dcc"
STRATEGY_GATED = "gated_delta_q_compensation"

DEGRADED_METHOD = "degraded_dcc_iter03_drop0p5"
GATED_METHOD = "gated_delta_q_voltage_proportional_k1_bmax0p2"
FULL_DCC_METHOD = "full_dcc_iter20_drop0"


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def _load_env_config(max_steps, dcc_max_iters=3, comm_dropout=0.5, seed=0):
    with open(ROOT_DIR / "args" / "env_args" / "hybrid_voltage_control.yaml", "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)["env_args"]
    data_path = Path(env_config["data_path"])
    env_config["data_path"] = str(data_path.parent / SCENARIO).replace("\\", "/")
    env_config.update(
        {
            "mode": "distributed",
            "reset_action": False,
            "episode_limit": int(max_steps),
            "droop_q_limit_ratio": 0.5,
            "dcc_max_iters": int(dcc_max_iters),
            "dcc_dropout_prob": float(comm_dropout),
            "seed": int(seed),
            "residual_action_mode": "none",
            "residual_action_weight": 0.0,
        }
    )
    return env_config


def make_env(max_steps, dcc_max_iters=3, comm_dropout=0.5, seed=0):
    config = _load_env_config(max_steps, dcc_max_iters, comm_dropout, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        env = HybridVoltageControl(config)
    return env, config


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def _available_days(env, max_steps):
    time_delta = (env.pv_data.index[1] - env.pv_data.index[0]).seconds // 60
    steps_per_day = 24 * (60 // time_delta)
    max_start = len(env.pv_data) - int(max_steps) - env.history - 2
    return max(0, int(max_start // steps_per_day))


def proxy_day_screen(env, top_n):
    time_delta = (env.pv_data.index[1] - env.pv_data.index[0]).seconds // 60
    steps_per_day = 24 * (60 // time_delta)
    available_days = _available_days(env, env.episode_limit)
    pv_total = env.pv_data.sum(axis=1).to_numpy(dtype=float)
    load_total = env.active_demand_data.sum(axis=1).to_numpy(dtype=float)
    rows = []
    for day in range(available_days):
        start = day * steps_per_day
        end = start + steps_per_day
        pv_day = pv_total[start:end]
        load_day = load_total[start:end]
        net_proxy = pv_day - load_day
        ratio_proxy = pv_day / np.maximum(load_day, 1.0e-9)
        peak_idx = int(np.argmax(net_proxy))
        rows.append(
            {
                "day": int(day),
                "date": str(pd.to_datetime(env.pv_data.index[start]).date()),
                "proxy_score": float(net_proxy[peak_idx]),
                "max_pv_total": float(np.max(pv_day)),
                "min_load_total": float(np.min(load_day)),
                "max_pv_to_load_ratio": float(np.max(ratio_proxy)),
                "proxy_peak_step": peak_idx,
                "proxy_peak_time": str(env.pv_data.index[start + peak_idx]),
            }
        )
    df = pd.DataFrame(rows).sort_values("proxy_score", ascending=False).reset_index(drop=True)
    df["proxy_rank"] = np.arange(1, len(df) + 1)
    return df.head(top_n).copy(), available_days, steps_per_day


def run_zero_q_day(env, day, max_steps):
    start_time = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)
    rows = []
    done = False
    for t in range(int(max_steps)):
        solvable = env._take_hybrid_control(env.p_mppt, np.zeros_like(env.p_mppt))
        reward, info = env._calc_reward({})
        if not solvable:
            info["destroy"] = 1.0
            done = True
        v = env.powergrid.res_bus["vm_pu"].sort_index().to_numpy(dtype=float, copy=True)
        rows.append(
            {
                "day": int(day),
                "t": int(t),
                "timestamp": str(env.pv_data.index[
                    day * 24 * (60 // env.time_delta) + t
                ]),
                "reward": float(reward),
                "max_v": float(np.max(v)),
                "min_v": float(np.min(v)),
                "high_pct": float(np.mean(v > env.v_upper)),
                "low_pct": float(np.mean(v < env.v_lower)),
                "out_pct": float(np.mean((v > env.v_upper) | (v < env.v_lower))),
                "line_loss_total": float(env.powergrid.res_line["pl_mw"].sum()),
                "curtailment_total": float(np.sum(env.curtailment)),
                "destroy": float(info.get("destroy", 0.0)),
            }
        )
        if done:
            break
        if t < int(max_steps) - 1:
            _advance_env(env)
    df = pd.DataFrame(rows)
    peak = df.loc[df["max_v"].idxmax()]
    return {
        "day": int(day),
        "date": str(pd.to_datetime(df["timestamp"].iloc[0]).date()),
        "steps": int(len(df)),
        "mean_out_pct": float(df["out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "min_v": float(df["min_v"].min()),
        "high_steps": int((df["high_pct"] > 0).sum()),
        "low_steps": int((df["low_pct"] > 0).sum()),
        "peak_time": str(peak["timestamp"]),
        "destroy_sum": float(df["destroy"].sum()),
        "elapsed_sec": float(time.perf_counter() - start_time),
    }


def run_dcc_episode(day, screen_rank, method, dcc_max_iters, comm_dropout, max_steps, seed):
    env, _ = make_env(max_steps, dcc_max_iters=dcc_max_iters, comm_dropout=comm_dropout, seed=seed)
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
        row["case141_method"] = method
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
    summary["case141_method"] = method
    summary["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
    summary["dcc_max_iters"] = int(dcc_max_iters)
    summary["comm_dropout"] = float(comm_dropout)
    return df, summary


def run_gated_episode(day, screen_rank, max_steps, seed):
    dcc_max_iters = 3
    comm_dropout = 0.5
    env, _ = make_env(max_steps, dcc_max_iters=dcc_max_iters, comm_dropout=comm_dropout, seed=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)
    spec = [item for item in gated_policy_specs(0.05) if item["policy"] == "voltage_proportional_k1_bmax0p2"][0]
    dcc = env.make_default_dcc_controller()
    droop = env.make_default_droop_controller()
    compensator = make_compensator(spec, env)
    rows = []
    for t in range(int(max_steps)):
        reward, done, info = env.run_dcc_baseline_step(
            dcc_controller=dcc,
            droop_controller=droop,
            max_iters=dcc_max_iters,
            tol=getattr(env.args, "dcc_tol", 1.0e-4),
        )
        info = dict(info)
        info["v_tp"] = dcc.v_tp.copy()
        info["control_converged"] = info.get("dcc_converged", 0.0)
        if not done:
            reward, done, info = apply_gated_delta_q(env, spec, compensator, reward, info)
        info["screen_rank"] = screen_rank
        row = record_step(env, reward, day, t, info, CONFIG_NAME, STRATEGY_GATED)
        row["case141_method"] = GATED_METHOD
        row["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
        row["dcc_max_iters_config"] = dcc_max_iters
        row["comm_dropout"] = comm_dropout
        row["gated_policy"] = spec["policy"]
        rows.append(row)
        if done:
            break
        if t < int(max_steps) - 1:
            _advance_env(env)
    df = pd.DataFrame(rows)
    summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, STRATEGY_GATED)
    summary["case141_method"] = GATED_METHOD
    summary["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
    summary["dcc_max_iters"] = dcc_max_iters
    summary["comm_dropout"] = comm_dropout
    summary["gated_policy"] = spec["policy"]
    return df, summary


def _summaries_to_metric_table(rows):
    df = pd.DataFrame(rows)
    return df[
        [
            "case141_method",
            "day",
            "steps",
            "mean_out_pct",
            "max_v",
            "high_steps",
            "low_steps",
            "mean_q_abs",
            "mean_line_loss",
            "total_curtailment",
            "mean_reward",
            "jain_fairness",
            "dcc_converged_ratio",
        ]
    ].rename(
        columns={
            "mean_q_abs": "q_abs",
            "mean_line_loss": "line_loss",
            "total_curtailment": "curtailment",
            "mean_reward": "reward",
        }
    )


def _markdown_table(df):
    table = df.copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.to_numpy()]
    return "\n".join([header, divider] + rows)


def write_readme(out_dir, metadata, screen_df, smoke_table):
    lines = [
        "# Case141 Feasibility Check",
        "",
        "No MARL training is included in this run.",
        "",
        "## Environment",
        "",
        f"- Instantiated: `{metadata['instantiated']}`",
        f"- Agent count: `{metadata.get('agent_count', 'n/a')}`",
        f"- Available full-day starts: `{metadata.get('available_days', 'n/a')}`",
        f"- Steps per day: `{metadata.get('steps_per_day', 'n/a')}`",
        "",
        "## Top High-Voltage Candidates",
        "",
        _markdown_table(screen_df.head(3)) if not screen_df.empty else "_No confirmed candidates._",
        "",
        "## Smoke Results",
        "",
        _markdown_table(smoke_table) if not smoke_table.empty else "_No smoke run completed._",
        "",
        "## Runtime Estimate",
        "",
        f"- Estimated top3 three-method run: `{metadata.get('estimated_top3_three_method_minutes', np.nan):.2f}` minutes",
        f"- Estimated top12 three-method run: `{metadata.get('estimated_top12_three_method_minutes', np.nan):.2f}` minutes",
        "",
        "## Status",
        "",
        metadata.get("status_note", ""),
    ]
    Path(out_dir, "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run case141 hybrid-env feasibility and smoke checks.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-steps", type=int, default=480)
    parser.add_argument("--proxy-top-n", type=int, default=12)
    parser.add_argument("--confirm-top-n", type=int, default=12)
    parser.add_argument("--run-days", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenario": SCENARIO,
        "config": CONFIG_NAME,
        "max_steps": int(args.max_steps),
        "instantiated": False,
    }
    screen_df = pd.DataFrame()
    smoke_table = pd.DataFrame()

    try:
        env, env_config = make_env(args.max_steps, dcc_max_iters=3, comm_dropout=0.5, seed=args.seed)
        metadata.update(
            {
                "instantiated": True,
                "agent_count": int(env.get_num_of_agents()),
                "obs_size": int(env.get_obs_size()),
                "action_dim": int(env.get_total_actions()),
                "data_path": env_config["data_path"],
            }
        )
        proxy_df, available_days, steps_per_day = proxy_day_screen(env, args.proxy_top_n)
        metadata["available_days"] = int(available_days)
        metadata["steps_per_day"] = int(steps_per_day)
        _write_csv(proxy_df, args.out_dir / "case141_proxy_day_screen.csv")

        confirm_rows = []
        confirm_days = proxy_df["day"].astype(int).head(args.confirm_top_n).tolist()
        for day in confirm_days:
            confirm_rows.append(run_zero_q_day(env, day, args.max_steps))
        screen_df = pd.DataFrame(confirm_rows).sort_values(
            ["mean_out_pct", "max_v"], ascending=[False, False]
        ).reset_index(drop=True)
        screen_df["confirmed_rank"] = np.arange(1, len(screen_df) + 1)
        _write_csv(screen_df, args.out_dir / "case141_zeroq_confirmed_top_days.csv")

        run_days = screen_df["day"].astype(int).head(args.run_days).tolist()
        metadata["smoke_days"] = [int(day) for day in run_days]
        smoke_rows = []
        smoke_dfs = []
        run_start = time.perf_counter()
        for rank, day in enumerate(run_days, start=1):
            degraded_df, degraded_summary = run_dcc_episode(
                day, rank, DEGRADED_METHOD, 3, 0.5, args.max_steps, args.seed
            )
            gated_df, gated_summary = run_gated_episode(day, rank, args.max_steps, args.seed)
            full_df, full_summary = run_dcc_episode(
                day, rank, FULL_DCC_METHOD, 20, 0.0, args.max_steps, args.seed
            )
            smoke_rows.extend([degraded_summary, gated_summary, full_summary])
            smoke_dfs.extend([degraded_df, gated_df, full_df])
        elapsed = time.perf_counter() - run_start
        if smoke_rows:
            smoke_table = _summaries_to_metric_table(smoke_rows)
            _write_csv(smoke_table, args.out_dir / f"case141_top{len(run_days)}_method_summary.csv")
            _write_csv(
                pd.concat(smoke_dfs, ignore_index=True, sort=False),
                args.out_dir / f"case141_top{len(run_days)}_method_timeseries.csv",
            )
            per_day_method_sec = elapsed / max(len(run_days) * 3, 1)
            metadata["smoke_elapsed_sec"] = float(elapsed)
            metadata["estimated_top3_three_method_minutes"] = float(per_day_method_sec * 3 * 3 / 60.0)
            metadata["estimated_top12_three_method_minutes"] = float(per_day_method_sec * 12 * 3 / 60.0)
            metadata["status_note"] = (
                "case141 instantiated and completed zero-q candidate confirmation plus top-day "
                "three-method smoke runs."
            )
    except Exception as exc:
        metadata["status_note"] = f"case141 feasibility failed: {type(exc).__name__}: {exc}"
        metadata["error"] = repr(exc)

    with open(args.out_dir / "case141_feasibility_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=_json_default)
    write_readme(args.out_dir, metadata, screen_df, smoke_table)
    if not screen_df.empty:
        print(screen_df.head(3).to_string(index=False))
    if not smoke_table.empty:
        print(smoke_table.to_string(index=False))
    print(json.dumps(metadata, indent=2, ensure_ascii=False, default=_json_default))


if __name__ == "__main__":
    main()
