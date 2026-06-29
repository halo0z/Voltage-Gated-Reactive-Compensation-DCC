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

from environments.var_voltage_control.controllers.gated_delta_q_compensation import (
    GatedDeltaQCompensator,
)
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


OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_gated_q_compensation_phase2e"
CONFIG_NAME = "limited-q"
STRATEGY_GATED = "gated_delta_q_compensation"
DEFAULT_DCC_MAX_ITERS = 3
DEFAULT_COMM_DROPOUT = 0.5
DEFAULT_FULL_DCC_MAX_ITERS = 20
DEFAULT_FULL_DCC_COMM_DROPOUT = 0.0


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def _number_label(value):
    text = f"{float(value):.6g}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text.replace(".", "p").replace("-", "m")


def dropout_label(dropout):
    return _number_label(dropout)


def setting_id(dcc_max_iters, comm_dropout):
    return f"limitedq_iter{int(dcc_max_iters):02d}_drop{dropout_label(comm_dropout)}"


def gated_policy_specs(voltage_margin):
    specs = [
        {
            "policy": "none",
            "mode": "none",
            "beta": 0.0,
            "k": np.nan,
            "beta_max": np.nan,
            "voltage_margin": float(voltage_margin),
        }
    ]
    for beta in (0.05, 0.1, 0.2, 0.4):
        specs.append(
            {
                "policy": f"hv_absorb_beta_{_number_label(beta)}",
                "mode": "hv_absorb_beta",
                "beta": float(beta),
                "k": np.nan,
                "beta_max": np.nan,
                "voltage_margin": float(voltage_margin),
            }
        )
    for beta_max in (0.2, 0.4):
        for k in (1.0, 2.0, 4.0):
            specs.append(
                {
                    "policy": f"voltage_proportional_k{_number_label(k)}_bmax{_number_label(beta_max)}",
                    "mode": "voltage_proportional",
                    "beta": np.nan,
                    "k": float(k),
                    "beta_max": float(beta_max),
                    "voltage_margin": float(voltage_margin),
                }
            )
    return specs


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


def make_compensator(spec, env):
    voltage_margin = spec.get("voltage_margin")
    if voltage_margin is None or pd.isna(voltage_margin):
        droop_v_tq = float(getattr(env.args, "droop_v_tq", 1.0))
        voltage_margin = max(env.v_upper - droop_v_tq, 1e-6)
    return GatedDeltaQCompensator(
        mode=spec["mode"],
        beta=0.0 if pd.isna(spec.get("beta", np.nan)) else float(spec["beta"]),
        k=1.0 if pd.isna(spec.get("k", np.nan)) else float(spec["k"]),
        beta_max=0.0 if pd.isna(spec.get("beta_max", np.nan)) else float(spec["beta_max"]),
        voltage_margin=float(voltage_margin),
        v_upper=env.v_upper,
    )


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def _snapshot_hybrid_state(env):
    return (
        copy.deepcopy(env.powergrid),
        env.p_actual.copy(),
        env.curtailment.copy(),
        env.f_ratio.copy(),
    )


def _restore_hybrid_state(env, snapshot):
    powergrid, p_actual, curtailment, f_ratio = snapshot
    env.powergrid = copy.deepcopy(powergrid)
    env.p_actual = p_actual.copy()
    env.curtailment = curtailment.copy()
    env.f_ratio = f_ratio.copy()


def _annotate_row_with_spec(row, spec, dcc_max_iters, comm_dropout, info):
    row.update(
        {
            "setting_id": setting_id(dcc_max_iters, comm_dropout),
            "dcc_max_iters_config": int(dcc_max_iters),
            "comm_dropout": float(comm_dropout),
            "gated_policy": spec["policy"],
            "gated_mode": spec["mode"],
            "gated_beta": spec["beta"],
            "gated_k": spec["k"],
            "gated_beta_max": spec["beta_max"],
            "gated_voltage_margin": spec["voltage_margin"],
            "gated_high_voltage_agent_count": int(info.get("gated_high_voltage_agent_count", 0)),
            "gated_beta_eff_mean": float(info.get("gated_beta_eff_mean", 0.0)),
            "gated_beta_eff_max": float(info.get("gated_beta_eff_max", 0.0)),
        }
    )
    return row


def _annotate_summary_with_spec(summary, spec, dcc_max_iters, comm_dropout, df):
    summary.update(
        {
            "setting_id": setting_id(dcc_max_iters, comm_dropout),
            "dcc_max_iters": int(dcc_max_iters),
            "comm_dropout": float(comm_dropout),
            "gated_policy": spec["policy"],
            "gated_mode": spec["mode"],
            "gated_beta": spec["beta"],
            "gated_k": spec["k"],
            "gated_beta_max": spec["beta_max"],
            "gated_voltage_margin": spec["voltage_margin"],
            "destroy_sum": float(df["destroy"].sum()) if "destroy" in df else 0.0,
            "max_physical_constraint_violation": float(df["max_physical_constraint_violation"].max())
            if "max_physical_constraint_violation" in df
            else 0.0,
        }
    )
    return summary


def gated_delta_q_diagnostics(env, spec, result, q_before, q_cap, voltage_before, p_actual):
    q_residual = result.q_final - q_before
    s_violation = np.maximum(p_actual**2 + result.q_final**2 - env.s_max**2, 0.0)
    q_cap_violation = np.maximum(np.abs(result.q_final) - q_cap, 0.0)
    return {
        "residual_action_mode": "deterministic_gated_delta_q",
        "rho_q": np.nan,
        "q_residual_min": float(np.min(q_residual)),
        "q_residual_max": float(np.max(q_residual)),
        "q_residual_mean": float(np.mean(q_residual)),
        "q_residual_abs_mean": float(np.mean(np.abs(q_residual))),
        "delta_q_commanded_min": float(np.min(result.delta_q)),
        "delta_q_commanded_max": float(np.max(result.delta_q)),
        "delta_q_commanded_mean": float(np.mean(result.delta_q)),
        "delta_q_commanded_abs_mean": float(np.mean(np.abs(result.delta_q))),
        "q_before_residual_mean": float(np.mean(q_before)),
        "q_before_residual_abs_mean": float(np.mean(np.abs(q_before))),
        "q_after_residual_mean": float(np.mean(result.q_final)),
        "q_after_residual_abs_mean": float(np.mean(np.abs(result.q_final))),
        "q_residual_clip_fraction": float(result.q_clip_fraction),
        "max_physical_constraint_violation": float(np.max(s_violation)) if s_violation.size else 0.0,
        "max_q_cap_violation": float(np.max(q_cap_violation)) if q_cap_violation.size else 0.0,
        "max_p_actual_minus_p_mppt": float(np.max(p_actual - env.p_mppt)) if p_actual.size else 0.0,
        "q_before_residual": q_before.copy(),
        "q_after_residual": result.q_final.copy(),
        "q_residual": q_residual.copy(),
        "q_physical_cap": q_cap.copy(),
        "gated_policy": spec["policy"],
        "gated_mode": spec["mode"],
        "gated_beta": float(spec["beta"]) if not pd.isna(spec.get("beta", np.nan)) else np.nan,
        "gated_k": float(spec["k"]) if not pd.isna(spec.get("k", np.nan)) else np.nan,
        "gated_beta_max": float(spec["beta_max"])
        if not pd.isna(spec.get("beta_max", np.nan))
        else np.nan,
        "gated_voltage_margin": float(spec["voltage_margin"]),
        "gated_beta_eff_mean": float(np.mean(result.beta_eff)),
        "gated_beta_eff_max": float(np.max(result.beta_eff)) if result.beta_eff.size else 0.0,
        "gated_high_voltage_agent_count": int(result.high_voltage_agent_count),
        "gated_voltage_before_max": float(np.max(voltage_before)) if voltage_before.size else np.nan,
    }


def apply_gated_delta_q(env, spec, compensator, base_reward, base_info):
    info = dict(base_info)
    p_actual = env.p_actual.copy()
    q_before = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
    voltage_before = env._get_pv_bus_voltage()
    result = compensator.compute(
        voltage=voltage_before,
        q_dcc=q_before,
        q_physical_cap=q_cap,
        active_mask=env._get_active_mask(),
    )
    info.update(gated_delta_q_diagnostics(env, spec, result, q_before, q_cap, voltage_before, p_actual))

    if np.any(np.abs(result.q_final - q_before) > 1e-12):
        last_powergrid = copy.deepcopy(env.powergrid)
        last_p_actual = env.p_actual.copy()
        last_curtailment = env.curtailment.copy()
        last_f_ratio = env.f_ratio.copy()
        solvable = env._take_hybrid_control(p_actual, result.q_final)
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
    return reward if spec["mode"] != "none" else base_reward, False, info


def run_gated_episode(day, screen_rank, spec, dcc_max_iters, comm_dropout, seed, max_steps):
    env = make_degraded_env(dcc_max_iters, comm_dropout, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)

    dcc = env.make_default_dcc_controller()
    droop = env.make_default_droop_controller()
    compensator = make_compensator(spec, env)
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
            reward, done, info = apply_gated_delta_q(env, spec, compensator, reward, info)

        info["screen_rank"] = screen_rank
        row = record_step(env, reward, day, t, info, CONFIG_NAME, STRATEGY_GATED)
        rows.append(_annotate_row_with_spec(row, spec, dcc_max_iters, comm_dropout, info))

        if done:
            break
        if t < int(max_steps) - 1:
            _advance_env(env)

    df = pd.DataFrame(rows)
    summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, STRATEGY_GATED)
    return df, _annotate_summary_with_spec(summary, spec, dcc_max_iters, comm_dropout, df)


def run_gated_batch_episode(day, screen_rank, specs, dcc_max_iters, comm_dropout, seed, max_steps):
    env = make_degraded_env(dcc_max_iters, comm_dropout, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)

    dcc = env.make_default_dcc_controller()
    droop = env.make_default_droop_controller()
    compensators = {spec["policy"]: make_compensator(spec, env) for spec in specs}
    rows_by_policy = {spec["policy"]: [] for spec in specs}

    for t in range(int(max_steps)):
        reward, done, base_info = env.run_dcc_baseline_step(
            dcc_controller=dcc,
            droop_controller=droop,
            max_iters=int(dcc_max_iters),
            tol=getattr(env.args, "dcc_tol", 1.0e-4),
        )
        base_info = dict(base_info)
        base_info["v_tp"] = dcc.v_tp.copy()
        base_info["control_converged"] = base_info.get("dcc_converged", 0.0)
        post_dcc_snapshot = _snapshot_hybrid_state(env)

        for spec in specs:
            _restore_hybrid_state(env, post_dcc_snapshot)
            info = dict(base_info)
            policy_reward = reward
            policy_done = done
            if not done:
                policy_reward, policy_done, info = apply_gated_delta_q(
                    env,
                    spec,
                    compensators[spec["policy"]],
                    reward,
                    info,
                )
            info["screen_rank"] = screen_rank
            row = record_step(env, policy_reward, day, t, info, CONFIG_NAME, STRATEGY_GATED)
            rows_by_policy[spec["policy"]].append(
                _annotate_row_with_spec(row, spec, dcc_max_iters, comm_dropout, info)
            )
            if policy_done:
                _restore_hybrid_state(env, post_dcc_snapshot)

        if done:
            break
        if t < int(max_steps) - 1:
            _restore_hybrid_state(env, post_dcc_snapshot)
            _advance_env(env)

    outputs = {}
    for spec in specs:
        df = pd.DataFrame(rows_by_policy[spec["policy"]])
        summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, STRATEGY_GATED)
        outputs[spec["policy"]] = (
            df,
            _annotate_summary_with_spec(summary, spec, dcc_max_iters, comm_dropout, df),
        )
    return outputs


def aggregate_scope(rows, scope, dcc_max_iters, comm_dropout):
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No gated summary rows for scope={scope}.")
    first = df.iloc[0]
    return {
        "scope": scope,
        "config": CONFIG_NAME,
        "strategy": STRATEGY_GATED,
        "setting_id": setting_id(dcc_max_iters, comm_dropout),
        "gated_policy": str(first["gated_policy"]),
        "gated_mode": str(first["gated_mode"]),
        "gated_beta": float(first["gated_beta"]) if not pd.isna(first["gated_beta"]) else np.nan,
        "gated_k": float(first["gated_k"]) if not pd.isna(first["gated_k"]) else np.nan,
        "gated_beta_max": float(first["gated_beta_max"]) if not pd.isna(first["gated_beta_max"]) else np.nan,
        "gated_voltage_margin": float(first["gated_voltage_margin"]),
        "days": int(df["day"].nunique()),
        "dcc_max_iters": int(dcc_max_iters),
        "comm_dropout": float(comm_dropout),
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "curtailment_mwh": float(df["total_curtailment_mwh"].sum()),
        "mean_curtailment_ratio": float(df["mean_curtailment_ratio"].mean()),
        "jain_fairness": float(df["jain_fairness"].mean()),
        "fairness_var": float(df["fairness_var"].mean()),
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
        "max_q_cap_violation": float(df["max_q_cap_violation"].max()) if "max_q_cap_violation" in df else 0.0,
        "destroy_sum": float(df["destroy_sum"].sum()) if "destroy_sum" in df else 0.0,
    }


def _scope_file_prefix(top_k, dcc_max_iters, comm_dropout, policy):
    return f"case33_top{top_k}_{setting_id(dcc_max_iters, comm_dropout)}_{policy}"


def run_sweep(out_dir, specs, top_k, dcc_max_iters, comm_dropout, seed, max_steps, table_prefix):
    out_dir = Path(out_dir)
    day904_dir = out_dir / "day904"
    top_dir = out_dir / TOP_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    top_days = load_screen_days(top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1

    aggregate_rows = []
    day_summary_rows = []
    all_timeseries = []

    for spec in specs:
        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] gated policy={spec['policy']} "
            f"day904 iters={dcc_max_iters} dropout={comm_dropout}",
            flush=True,
        )
        day904_df, day904_summary = run_gated_episode(
            DAY904, day904_rank, spec, dcc_max_iters, comm_dropout, seed, max_steps
        )
        day_tag = f"case33_day904_{setting_id(dcc_max_iters, comm_dropout)}_{spec['policy']}"
        _write_csv(day904_df, day904_dir / f"{day_tag}_timeseries.csv")
        _write_csv(pd.DataFrame([day904_summary]), day904_dir / f"{day_tag}_summary.csv")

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
                    f"[{datetime.now().isoformat(timespec='seconds')}] gated policy={spec['policy']} "
                    f"top{top_k} rank={rank} day={day}",
                    flush=True,
                )
                df, summary = run_gated_episode(
                    day, rank, spec, dcc_max_iters, comm_dropout, seed, max_steps
                )
            top_rows.append(summary)
            top_dfs.append(df)
            day_summary_rows.append(dict(summary, scope=f"top{top_k}"))

        top_summary = pd.DataFrame(top_rows).sort_values(["screen_rank", "day"]).reset_index(drop=True)
        top_timeseries = pd.concat(top_dfs, ignore_index=True)
        top_prefix = _scope_file_prefix(top_k, dcc_max_iters, comm_dropout, spec["policy"])
        _write_csv(top_summary, top_dir / f"{top_prefix}_summary.csv")
        _write_csv(top_timeseries, top_dir / f"{top_prefix}_timeseries.csv")

        aggregate_rows.append(aggregate_scope([day904_summary], "day904", dcc_max_iters, comm_dropout))
        aggregate_rows.append(aggregate_scope(top_rows, f"top{top_k}", dcc_max_iters, comm_dropout))
        all_timeseries.append(day904_df.assign(scope="day904"))
        all_timeseries.append(top_timeseries.assign(scope=f"top{top_k}"))

    sweep_table = pd.DataFrame(aggregate_rows).sort_values(["scope", "gated_policy"]).reset_index(drop=True)
    day_summaries = (
        pd.DataFrame(day_summary_rows).sort_values(["gated_policy", "screen_rank", "day"]).reset_index(drop=True)
        if day_summary_rows
        else pd.DataFrame()
    )
    timeseries = pd.concat(all_timeseries, ignore_index=True) if all_timeseries else pd.DataFrame()
    _write_csv(sweep_table, out_dir / f"{table_prefix}_sweep_table.csv")
    _write_csv(day_summaries, out_dir / f"{table_prefix}_day_summaries.csv")
    _write_csv(timeseries, out_dir / f"{table_prefix}_timeseries.csv")
    print(sweep_table.to_string(index=False))
    return sweep_table


def run_batch_sweep(out_dir, specs, top_k, dcc_max_iters, comm_dropout, seed, max_steps, table_prefix):
    out_dir = Path(out_dir)
    day904_dir = out_dir / "day904"
    top_dir = out_dir / TOP_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    top_days = load_screen_days(top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1

    print(
        f"[{datetime.now().isoformat(timespec='seconds')}] batch gated day904 "
        f"policies={len(specs)} iters={dcc_max_iters} dropout={comm_dropout}",
        flush=True,
    )
    day904_outputs = run_gated_batch_episode(
        DAY904, day904_rank, specs, dcc_max_iters, comm_dropout, seed, max_steps
    )

    top_rows_by_policy = {spec["policy"]: [] for spec in specs}
    top_dfs_by_policy = {spec["policy"]: [] for spec in specs}
    day_summary_rows = []
    all_timeseries = []

    for spec in specs:
        policy = spec["policy"]
        day904_df, day904_summary = day904_outputs[policy]
        day_tag = f"case33_day904_{setting_id(dcc_max_iters, comm_dropout)}_{policy}"
        _write_csv(day904_df, day904_dir / f"{day_tag}_timeseries.csv")
        _write_csv(pd.DataFrame([day904_summary]), day904_dir / f"{day_tag}_summary.csv")
        all_timeseries.append(day904_df.assign(scope="day904"))

    for rank, day in enumerate(top_days, start=1):
        if day == DAY904:
            for spec in specs:
                policy = spec["policy"]
                df = day904_outputs[policy][0].copy()
                df["screen_rank"] = rank
                summary = dict(day904_outputs[policy][1])
                summary["screen_rank"] = rank
                top_rows_by_policy[policy].append(summary)
                top_dfs_by_policy[policy].append(df)
                day_summary_rows.append(dict(summary, scope=f"top{top_k}"))
            continue

        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] batch gated top{top_k} "
            f"rank={rank} day={day} policies={len(specs)}",
            flush=True,
        )
        outputs = run_gated_batch_episode(day, rank, specs, dcc_max_iters, comm_dropout, seed, max_steps)
        for spec in specs:
            policy = spec["policy"]
            df, summary = outputs[policy]
            top_rows_by_policy[policy].append(summary)
            top_dfs_by_policy[policy].append(df)
            day_summary_rows.append(dict(summary, scope=f"top{top_k}"))

    aggregate_rows = []
    for spec in specs:
        policy = spec["policy"]
        day904_summary = day904_outputs[policy][1]
        top_summary = (
            pd.DataFrame(top_rows_by_policy[policy])
            .sort_values(["screen_rank", "day"])
            .reset_index(drop=True)
        )
        top_timeseries = pd.concat(top_dfs_by_policy[policy], ignore_index=True)
        top_prefix = _scope_file_prefix(top_k, dcc_max_iters, comm_dropout, policy)
        _write_csv(top_summary, top_dir / f"{top_prefix}_summary.csv")
        _write_csv(top_timeseries, top_dir / f"{top_prefix}_timeseries.csv")
        all_timeseries.append(top_timeseries.assign(scope=f"top{top_k}"))
        aggregate_rows.append(aggregate_scope([day904_summary], "day904", dcc_max_iters, comm_dropout))
        aggregate_rows.append(aggregate_scope(top_rows_by_policy[policy], f"top{top_k}", dcc_max_iters, comm_dropout))

    sweep_table = pd.DataFrame(aggregate_rows).sort_values(["scope", "gated_policy"]).reset_index(drop=True)
    day_summaries = (
        pd.DataFrame(day_summary_rows).sort_values(["gated_policy", "screen_rank", "day"]).reset_index(drop=True)
        if day_summary_rows
        else pd.DataFrame()
    )
    timeseries = pd.concat(all_timeseries, ignore_index=True) if all_timeseries else pd.DataFrame()
    _write_csv(sweep_table, out_dir / f"{table_prefix}_sweep_table.csv")
    _write_csv(day_summaries, out_dir / f"{table_prefix}_day_summaries.csv")
    _write_csv(timeseries, out_dir / f"{table_prefix}_timeseries.csv")
    print(sweep_table.to_string(index=False))
    return sweep_table


def select_best_policy(sweep_table, top_k):
    top = sweep_table[sweep_table["scope"] == f"top{top_k}"].copy()
    top = top[top["gated_mode"] != "none"].copy()
    if top.empty:
        raise ValueError("No non-none gated policies available for selection.")

    safe = top[
        (top["destroy_sum"] <= 0.0)
        & (top["physical_constraint_violation"] <= 1e-9)
        & (top["max_q_cap_violation"] <= 1e-9)
        & (top["mean_out_pct"] <= 5e-4)
        & (top["max_v"] <= 1.0505)
    ].copy()
    candidates = safe if not safe.empty else top
    candidates = candidates.sort_values(
        ["mean_out_pct", "max_v", "q_abs", "line_loss", "curtailment", "mean_reward"],
        ascending=[True, True, True, True, True, False],
    )
    return candidates.iloc[0].to_dict(), not safe.empty


def top3_passes(best_row, degraded_row):
    reasons = []
    checks = {
        "max_v": best_row["max_v"] <= 1.0505,
        "mean_out_pct": best_row["mean_out_pct"] <= 5e-4,
        "curtailment": best_row["curtailment"] <= degraded_row["curtailment"] + 1e-9,
        "reward": best_row["mean_reward"] >= degraded_row["mean_reward"] - 1e-9,
        "physical_constraint_violation": best_row["physical_constraint_violation"] <= 1e-9,
        "destroy_sum": best_row["destroy_sum"] <= 0.0,
    }
    for name, ok in checks.items():
        if not ok:
            reasons.append(name)
    return all(checks.values()), reasons


def _metric_row_from_aggregate(row, controller, source):
    return {
        "scope": row.get("scope"),
        "controller": controller,
        "source": source,
        "mean_out_pct": float(row.get("mean_out_pct", np.nan)),
        "max_v": float(row.get("max_v", np.nan)),
        "high_steps": int(row.get("high_steps", 0)),
        "low_steps": int(row.get("low_steps", 0)),
        "q_abs": float(row.get("q_abs", row.get("mean_q_abs", np.nan))),
        "line_loss": float(row.get("line_loss", row.get("mean_line_loss", np.nan))),
        "curtailment": float(row.get("curtailment", row.get("total_curtailment", np.nan))),
        "jain_fairness": float(row.get("jain_fairness", row.get("mean_jain_fairness", np.nan))),
        "reward": float(row.get("mean_reward", row.get("reward", np.nan))),
        "physical_constraint_violation": float(
            row.get("physical_constraint_violation", row.get("max_physical_constraint_violation", 0.0))
        ),
        "destroy_sum": float(row.get("destroy_sum", 0.0)),
    }


def _aggregate_summary_file(path, scope, controller, source):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    row = {
        "scope": scope,
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "jain_fairness": float(df["jain_fairness"].mean()),
        "mean_reward": float(df["mean_reward"].mean()),
        "physical_constraint_violation": float(df["max_physical_constraint_violation"].max())
        if "max_physical_constraint_violation" in df
        else 0.0,
        "destroy_sum": float(df["destroy_sum"].sum()) if "destroy_sum" in df else 0.0,
    }
    return _metric_row_from_aggregate(row, controller, source)


def load_phase2c_row(scope, top_k):
    path = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_phase2c_robustness" / "phase2c_residual_metric_table.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[df["scope"] == scope]
    if row.empty and scope == f"top{top_k}":
        row = df[df["scope"] == "top3"]
    if row.empty:
        return None
    return _metric_row_from_aggregate(row.iloc[0], "delta_vtp_phase2c", str(path.relative_to(ROOT_DIR)))


def load_phase2d_qbias_row(scope, top_k):
    base = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_phase2d_qbias" / "qbias_rho010_short"
    if scope == "day904":
        path = base / "day904" / "case33_day904_limited-q_residual_matd3_summary.csv"
    else:
        path = base / TOP_SUBDIR / f"case33_top{top_k}_limited-q_residual_matd3_summary.csv"
        if not path.exists() and top_k != 3:
            path = base / TOP_SUBDIR / "case33_top3_limited-q_residual_matd3_summary.csv"
    return _aggregate_summary_file(
        path,
        scope,
        "delta_q_bias_phase2d_unconstrained_short",
        str(path.relative_to(ROOT_DIR)) if path.exists() else str(path),
    )


def load_full_dcc_row(scope, top_k):
    base = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_phase2c_robustness"
    if scope == "day904":
        path = base / "day904" / "case33_day904_limitedq_iter20_drop0_hybrid_dcc_summary.csv"
    else:
        path = base / "top_candidates" / f"case33_top{top_k}_limitedq_iter20_drop0_hybrid_dcc_summary.csv"
        if not path.exists() and top_k != 3:
            path = base / "top_candidates" / "case33_top3_limitedq_iter20_drop0_hybrid_dcc_summary.csv"
    return _aggregate_summary_file(
        path,
        scope,
        "full_dcc_iter20_drop0",
        str(path.relative_to(ROOT_DIR)) if path.exists() else str(path),
    )


def build_comparison_table(sweep_table, best_row, top_k, out_dir):
    scope = f"top{top_k}"
    rows = []
    degraded = sweep_table[(sweep_table["scope"] == scope) & (sweep_table["gated_policy"] == "none")]
    if not degraded.empty:
        rows.append(_metric_row_from_aggregate(degraded.iloc[0], "degraded_dcc_iter03_drop0p5", "phase2e_eval"))
    phase2c = load_phase2c_row(scope, top_k)
    if phase2c is not None:
        rows.append(phase2c)
    phase2d = load_phase2d_qbias_row(scope, top_k)
    if phase2d is not None:
        rows.append(phase2d)
    rows.append(_metric_row_from_aggregate(best_row, f"gated_delta_q_best::{best_row['gated_policy']}", "phase2e_eval"))
    full = load_full_dcc_row(scope, top_k)
    if full is not None:
        rows.append(full)
    comparison = pd.DataFrame(rows)
    _write_csv(comparison, Path(out_dir) / f"phase2e_top{top_k}_comparison.csv")
    return comparison


def write_metadata(out_dir, args, specs, top_days, best_row, top3_pass, top3_fail_reasons):
    with open(Path(out_dir) / "gated_delta_q_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "config": CONFIG_NAME,
                "setting_id": setting_id(args.dcc_max_iters, args.comm_dropout),
                "dcc_max_iters": int(args.dcc_max_iters),
                "comm_dropout": float(args.comm_dropout),
                "full_dcc_reference": {
                    "dcc_max_iters": int(args.full_dcc_max_iters),
                    "comm_dropout": float(args.full_dcc_comm_dropout),
                },
                "seed": int(args.seed),
                "max_steps": int(args.max_steps),
                "day904": int(DAY904),
                "top_days": [int(day) for day in top_days],
                "voltage_margin": float(args.voltage_margin),
                "top3_pass": bool(top3_pass),
                "top3_fail_reasons": top3_fail_reasons,
                "best_policy": best_row,
                "policy_specs": specs,
                "formula": {
                    "hv_absorb_beta": "if v_pv_i > v_upper: delta_q_i = -beta * q_physical_cap_i else 0",
                    "voltage_proportional": "delta_q_i = -clip(k * max(v_pv_i - v_upper, 0) / voltage_margin, 0, beta_max) * q_physical_cap_i",
                    "final_clip": "q_final_i = clip(q_dcc_i + delta_q_i, -q_physical_cap_i, q_physical_cap_i)",
                    "p_actual": "unchanged",
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )


def write_summary(out_dir, sweep_table, comparison, best_row, top12_table):
    out_dir = Path(out_dir)
    cols = [
        "scope",
        "gated_policy",
        "mean_out_pct",
        "max_v",
        "high_steps",
        "low_steps",
        "q_abs",
        "line_loss",
        "curtailment",
        "jain_fairness",
        "mean_reward",
        "physical_constraint_violation",
    ]
    def markdown_table(df):
        if df.empty:
            return ""
        table = df.copy()
        for col in table.columns:
            if pd.api.types.is_float_dtype(table[col]):
                table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{x:.6f}")
        header = "| " + " | ".join(table.columns) + " |"
        divider = "| " + " | ".join(["---"] * len(table.columns)) + " |"
        body = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.to_numpy()]
        return "\n".join([header, divider] + body)

    lines = [
        "# Phase 2E Gated Delta-q Compensation",
        "",
        "## Top3 sweep",
        "",
        markdown_table(sweep_table[cols]),
        "",
        "## Recommended policy",
        "",
        f"- `{best_row['gated_policy']}`",
        f"- top3 mean_out_pct `{best_row['mean_out_pct']:.6f}`",
        f"- top3 max_v `{best_row['max_v']:.6f}`",
        "",
        "## Comparison",
        "",
        markdown_table(comparison),
    ]
    if top12_table is not None and not top12_table.empty:
        lines.extend(["", "## Top12 best policy", "", markdown_table(top12_table[cols])])
    with open(out_dir / "phase2e_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Phase 2E deterministic gated delta-q compensation sweep.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--extended-top-k", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--dcc-max-iters", type=int, default=DEFAULT_DCC_MAX_ITERS)
    parser.add_argument("--comm-dropout", type=float, default=DEFAULT_COMM_DROPOUT)
    parser.add_argument("--full-dcc-max-iters", type=int, default=DEFAULT_FULL_DCC_MAX_ITERS)
    parser.add_argument("--full-dcc-comm-dropout", type=float, default=DEFAULT_FULL_DCC_COMM_DROPOUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--voltage-margin", type=float, default=0.05)
    parser.add_argument("--skip-top12", action="store_true")
    args = parser.parse_args()

    specs = gated_policy_specs(args.voltage_margin)
    top_days = load_screen_days(args.top_k)
    sweep_table = run_batch_sweep(
        out_dir=args.out_dir,
        specs=specs,
        top_k=args.top_k,
        dcc_max_iters=args.dcc_max_iters,
        comm_dropout=args.comm_dropout,
        seed=args.seed,
        max_steps=args.max_steps,
        table_prefix=f"gated_delta_q_top{args.top_k}",
    )
    _write_csv(sweep_table, Path(args.out_dir) / "gated_delta_q_sweep_table.csv")

    best_row, safe_best = select_best_policy(sweep_table, args.top_k)
    degraded_row = sweep_table[
        (sweep_table["scope"] == f"top{args.top_k}") & (sweep_table["gated_policy"] == "none")
    ].iloc[0]
    top3_pass, fail_reasons = top3_passes(best_row, degraded_row)
    top3_pass = bool(top3_pass and safe_best)

    comparison = build_comparison_table(sweep_table, best_row, args.top_k, args.out_dir)
    top12_table = None
    if top3_pass and not args.skip_top12:
        best_spec = [spec for spec in specs if spec["policy"] == best_row["gated_policy"]][0]
        top12_specs = [specs[0], best_spec] if best_spec["policy"] != "none" else [best_spec]
        top12_table = run_batch_sweep(
            out_dir=args.out_dir,
            specs=top12_specs,
            top_k=args.extended_top_k,
            dcc_max_iters=args.dcc_max_iters,
            comm_dropout=args.comm_dropout,
            seed=args.seed,
            max_steps=args.max_steps,
            table_prefix=f"best_vs_degraded_gated_delta_q_top{args.extended_top_k}",
        )
        _write_csv(top12_table, Path(args.out_dir) / f"phase2e_top{args.extended_top_k}_best_vs_degraded.csv")
        _write_csv(
            top12_table[top12_table["gated_policy"] == best_row["gated_policy"]],
            Path(args.out_dir) / f"phase2e_top{args.extended_top_k}_best_policy.csv",
        )

    write_metadata(args.out_dir, args, specs, top_days, best_row, top3_pass, fail_reasons)
    write_summary(args.out_dir, sweep_table, comparison, best_row, top12_table)
    print(f"Best top{args.top_k} policy: {best_row['gated_policy']}")
    print(f"Top{args.top_k} pass: {top3_pass}; fail_reasons={fail_reasons}")


if __name__ == "__main__":
    main()
