import argparse
import contextlib
import copy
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


OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_phase2d_qbias"
CONFIG_NAME = "limited-q"
STRATEGY_ORACLE = "oracle_delta_q"
DEFAULT_DCC_MAX_ITERS = 3
DEFAULT_COMM_DROPOUT = 0.5


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def dropout_label(dropout):
    text = f"{float(dropout):.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def setting_id(dcc_max_iters, comm_dropout):
    return f"limitedq_iter{int(dcc_max_iters):02d}_drop{dropout_label(comm_dropout)}"


def correction_specs(include_voltage_proportional=False):
    specs = [{"policy": "none", "kind": "none", "beta": 0.0, "k": np.nan}]
    for beta in (0.05, 0.1, 0.2, 0.4):
        specs.append(
            {
                "policy": f"hv_absorb_beta_{str(beta).replace('.', 'p')}",
                "kind": "hv_absorb",
                "beta": float(beta),
                "k": np.nan,
            }
        )
    if include_voltage_proportional:
        for k in (5.0, 10.0):
            specs.append(
                {
                    "policy": f"hv_vprop_k_{str(k).replace('.', 'p')}",
                    "kind": "voltage_proportional",
                    "beta": np.nan,
                    "k": float(k),
                }
            )
    return specs


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def make_degraded_env(dcc_max_iters, comm_dropout, seed):
    env_overrides = dict(SWEEP_CONFIGS[CONFIG_NAME]["env_overrides"])
    env_overrides.update(
        {
            "dcc_max_iters": int(dcc_max_iters),
            "dcc_dropout_prob": float(comm_dropout),
            "seed": int(seed),
            "residual_action_mode": "none",
            "residual_action_weight": 0.0,
        }
    )
    env, _ = make_env(env_overrides)
    return env


def compute_delta_q(env, spec, voltage, q_cap):
    delta_q = np.zeros_like(q_cap, dtype=float)
    active_mask = env._get_active_mask()
    high_mask = (voltage > env.v_upper + 1.0e-12) & active_mask
    if spec["kind"] == "none":
        return delta_q
    if spec["kind"] == "hv_absorb":
        delta_q[high_mask] = -float(spec["beta"]) * q_cap[high_mask]
        return delta_q
    if spec["kind"] == "voltage_proportional":
        over_v = np.maximum(voltage - env.v_upper, 0.0)
        delta_q[active_mask] = -float(spec["k"]) * over_v[active_mask] * q_cap[active_mask]
        return delta_q
    raise ValueError(f"Unsupported oracle correction kind: {spec['kind']!r}")


def delta_q_diagnostics(env, spec, q_before, delta_q, q_final, q_cap, voltage_before, p_actual):
    q_residual = q_final - q_before
    q_unclipped = q_before + delta_q
    high_mask = (voltage_before > env.v_upper + 1.0e-12) & env._get_active_mask()
    s_violation = np.maximum(p_actual**2 + q_final**2 - env.s_max**2, 0.0)
    q_cap_violation = np.maximum(np.abs(q_final) - q_cap, 0.0)
    return {
        "residual_action_mode": "deterministic_delta_q_oracle",
        "rho_q": np.nan,
        "q_residual_min": float(np.min(q_residual)),
        "q_residual_max": float(np.max(q_residual)),
        "q_residual_mean": float(np.mean(q_residual)),
        "q_residual_abs_mean": float(np.mean(np.abs(q_residual))),
        "delta_q_commanded_min": float(np.min(delta_q)),
        "delta_q_commanded_max": float(np.max(delta_q)),
        "delta_q_commanded_mean": float(np.mean(delta_q)),
        "delta_q_commanded_abs_mean": float(np.mean(np.abs(delta_q))),
        "q_before_residual_mean": float(np.mean(q_before)),
        "q_before_residual_abs_mean": float(np.mean(np.abs(q_before))),
        "q_after_residual_mean": float(np.mean(q_final)),
        "q_after_residual_abs_mean": float(np.mean(np.abs(q_final))),
        "q_residual_clip_fraction": float(np.mean(np.abs(q_unclipped - q_final) > 1.0e-12)),
        "max_physical_constraint_violation": float(np.max(s_violation)) if s_violation.size else 0.0,
        "max_q_cap_violation": float(np.max(q_cap_violation)) if q_cap_violation.size else 0.0,
        "max_p_actual_minus_p_mppt": float(np.max(p_actual - env.p_mppt)) if p_actual.size else 0.0,
        "q_before_residual": q_before.copy(),
        "q_after_residual": q_final.copy(),
        "q_residual": q_residual.copy(),
        "q_physical_cap": q_cap.copy(),
        "oracle_policy": spec["policy"],
        "oracle_kind": spec["kind"],
        "oracle_beta": float(spec["beta"]) if not pd.isna(spec["beta"]) else np.nan,
        "oracle_k": float(spec["k"]) if not pd.isna(spec["k"]) else np.nan,
        "oracle_high_voltage_agent_count": int(np.sum(high_mask)),
    }


def apply_delta_q_oracle(env, spec, base_reward, base_info):
    info = dict(base_info)
    p_actual = env.p_actual.copy()
    q_before = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
    voltage_before = env._get_pv_bus_voltage()
    delta_q = compute_delta_q(env, spec, voltage_before, q_cap)
    q_final = np.clip(q_before + delta_q, -q_cap, q_cap)
    info.update(delta_q_diagnostics(env, spec, q_before, delta_q, q_final, q_cap, voltage_before, p_actual))

    if np.any(np.abs(q_final - q_before) > 1.0e-12):
        last_powergrid = copy.deepcopy(env.powergrid)
        last_p_actual = env.p_actual.copy()
        last_curtailment = env.curtailment.copy()
        last_f_ratio = env.f_ratio.copy()
        solvable = env._take_hybrid_control(p_actual, q_final)
        if not solvable:
            env.powergrid = last_powergrid
            env.p_actual = last_p_actual
            env.curtailment = last_curtailment
            env.f_ratio = last_f_ratio
            reward, info = env._calc_reward(info)
            info["destroy"] = 1.0
            return reward - 200.0, True, info

    info.update(env._physical_constraint_diagnostics())
    reward, info = env._calc_reward(info)
    return reward if spec["kind"] != "none" else base_reward, False, info


def run_oracle_episode(day, screen_rank, spec, dcc_max_iters, comm_dropout, seed, max_steps):
    env = make_degraded_env(dcc_max_iters, comm_dropout, seed)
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
        info["v_tp"] = dcc.v_tp.copy()
        info["control_converged"] = info.get("dcc_converged", 0.0)
        if not done:
            reward, done, info = apply_delta_q_oracle(env, spec, reward, info)

        info["screen_rank"] = screen_rank
        row = record_step(env, reward, day, t, info, CONFIG_NAME, STRATEGY_ORACLE)
        row["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
        row["dcc_max_iters_config"] = int(dcc_max_iters)
        row["comm_dropout"] = float(comm_dropout)
        row["oracle_policy"] = spec["policy"]
        row["oracle_kind"] = spec["kind"]
        row["oracle_beta"] = spec["beta"]
        row["oracle_k"] = spec["k"]
        row["oracle_high_voltage_agent_count"] = int(info.get("oracle_high_voltage_agent_count", 0))
        rows.append(row)

        if done:
            break
        if t < int(max_steps) - 1:
            _advance_env(env)

    df = pd.DataFrame(rows)
    summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, STRATEGY_ORACLE)
    summary["setting_id"] = setting_id(dcc_max_iters, comm_dropout)
    summary["dcc_max_iters"] = int(dcc_max_iters)
    summary["comm_dropout"] = float(comm_dropout)
    summary["oracle_policy"] = spec["policy"]
    summary["oracle_kind"] = spec["kind"]
    summary["oracle_beta"] = spec["beta"]
    summary["oracle_k"] = spec["k"]
    summary["destroy_sum"] = float(df["destroy"].sum()) if "destroy" in df else 0.0
    summary["max_physical_constraint_violation"] = (
        float(df["max_physical_constraint_violation"].max())
        if "max_physical_constraint_violation" in df
        else 0.0
    )
    return df, summary


def aggregate_scope(rows, scope, dcc_max_iters, comm_dropout):
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No oracle summary rows for scope={scope}.")
    return {
        "scope": scope,
        "config": CONFIG_NAME,
        "strategy": STRATEGY_ORACLE,
        "setting_id": setting_id(dcc_max_iters, comm_dropout),
        "oracle_policy": str(df["oracle_policy"].iloc[0]),
        "oracle_kind": str(df["oracle_kind"].iloc[0]),
        "oracle_beta": float(df["oracle_beta"].iloc[0]) if not pd.isna(df["oracle_beta"].iloc[0]) else np.nan,
        "oracle_k": float(df["oracle_k"].iloc[0]) if not pd.isna(df["oracle_k"].iloc[0]) else np.nan,
        "days": int(df["day"].nunique()),
        "dcc_max_iters": int(dcc_max_iters),
        "comm_dropout": float(comm_dropout),
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "curtailment_mwh": float(df["total_curtailment_mwh"].sum()),
        "reward": float(df["mean_reward"].mean()),
        "mean_reward": float(df["mean_reward"].mean()),
        "out_steps": int(df["out_steps"].sum()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "mean_abs_q_residual": float(df["mean_abs_q_residual"].mean())
        if "mean_abs_q_residual" in df
        else 0.0,
        "mean_q_residual_clip_fraction": float(df["mean_q_residual_clip_fraction"].mean())
        if "mean_q_residual_clip_fraction" in df
        else 0.0,
        "physical_constraint_violation": float(df["max_physical_constraint_violation"].max())
        if "max_physical_constraint_violation" in df
        else 0.0,
        "destroy_sum": float(df["destroy_sum"].sum()) if "destroy_sum" in df else 0.0,
    }


def run_sweep(args):
    out_dir = Path(args.out_dir)
    day904_dir = out_dir / "day904"
    top_dir = out_dir / TOP_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    top_days = load_screen_days(args.top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1
    specs = correction_specs(include_voltage_proportional=args.include_voltage_proportional)

    aggregate_rows = []
    day_summary_rows = []
    all_timeseries = []

    for spec in specs:
        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] oracle policy={spec['policy']} day904",
            flush=True,
        )
        day904_df, day904_summary = run_oracle_episode(
            DAY904,
            day904_rank,
            spec,
            args.dcc_max_iters,
            args.comm_dropout,
            args.seed,
            args.max_steps,
        )
        _write_csv(
            day904_df,
            day904_dir / f"case33_day904_{setting_id(args.dcc_max_iters, args.comm_dropout)}_{spec['policy']}_timeseries.csv",
        )
        _write_csv(
            pd.DataFrame([day904_summary]),
            day904_dir / f"case33_day904_{setting_id(args.dcc_max_iters, args.comm_dropout)}_{spec['policy']}_summary.csv",
        )

        top_rows = []
        top_dfs = []
        for rank, day in enumerate(top_days, start=1):
            if day == DAY904:
                df = day904_df.copy()
                df["screen_rank"] = rank
                summary = dict(day904_summary)
                summary["screen_rank"] = rank
            else:
                print(
                    f"[{datetime.now().isoformat(timespec='seconds')}] oracle policy={spec['policy']} top{args.top_k} "
                    f"rank={rank} day={day}",
                    flush=True,
                )
                df, summary = run_oracle_episode(
                    day,
                    rank,
                    spec,
                    args.dcc_max_iters,
                    args.comm_dropout,
                    args.seed,
                    args.max_steps,
                )
            top_rows.append(summary)
            top_dfs.append(df)
            day_summary_rows.append(summary)

        top_summary = pd.DataFrame(top_rows).sort_values(["screen_rank", "day"]).reset_index(drop=True)
        top_timeseries = pd.concat(top_dfs, ignore_index=True)
        _write_csv(
            top_summary,
            top_dir / f"case33_top{args.top_k}_{setting_id(args.dcc_max_iters, args.comm_dropout)}_{spec['policy']}_summary.csv",
        )
        _write_csv(
            top_timeseries,
            top_dir / f"case33_top{args.top_k}_{setting_id(args.dcc_max_iters, args.comm_dropout)}_{spec['policy']}_timeseries.csv",
        )

        aggregate_rows.append(aggregate_scope([day904_summary], "day904", args.dcc_max_iters, args.comm_dropout))
        aggregate_rows.append(aggregate_scope(top_rows, f"top{args.top_k}", args.dcc_max_iters, args.comm_dropout))
        all_timeseries.append(day904_df.assign(scope="day904"))
        all_timeseries.append(top_timeseries.assign(scope=f"top{args.top_k}"))

    sweep_table = pd.DataFrame(aggregate_rows).sort_values(["scope", "oracle_policy"]).reset_index(drop=True)
    day_summaries = pd.DataFrame(day_summary_rows).sort_values(["oracle_policy", "screen_rank", "day"]).reset_index(drop=True)
    timeseries = pd.concat(all_timeseries, ignore_index=True)
    _write_csv(sweep_table, out_dir / "oracle_delta_q_sweep_table.csv")
    _write_csv(day_summaries, out_dir / "oracle_delta_q_day_summaries.csv")
    _write_csv(timeseries, out_dir / "oracle_delta_q_timeseries.csv")
    with open(out_dir / "oracle_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": CONFIG_NAME,
                "setting_id": setting_id(args.dcc_max_iters, args.comm_dropout),
                "dcc_max_iters": int(args.dcc_max_iters),
                "comm_dropout": float(args.comm_dropout),
                "seed": int(args.seed),
                "max_steps": int(args.max_steps),
                "day904": int(DAY904),
                "top_days": [int(day) for day in top_days],
                "correction_specs": specs,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
    print(sweep_table.to_string(index=False))
    return sweep_table


def main():
    parser = argparse.ArgumentParser(description="Phase 2D deterministic delta-q oracle sweep for degraded DCC.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--dcc-max-iters", type=int, default=DEFAULT_DCC_MAX_ITERS)
    parser.add_argument("--comm-dropout", type=float, default=DEFAULT_COMM_DROPOUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-voltage-proportional", action="store_true")
    args = parser.parse_args()
    run_sweep(args)


if __name__ == "__main__":
    main()
