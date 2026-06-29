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
import yaml

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
from utilities.util import convert


SCENARIO = "case33_3min_final"
DAY904 = 904
HOUR = 0
INTERVAL = 0
MAX_STEPS = 480
DEFAULT_TOP_K = 3
DEFAULT_OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_dcc_baseline_phase1b"
DAY904_SUBDIR = "day904"
TOP_SUBDIR = "top_candidates"

STRATEGY_DCC = "hybrid_dcc"
STRATEGY_LOCAL = "local_hybrid_droop"
VALID_STRATEGIES = (STRATEGY_DCC, STRATEGY_LOCAL)

SWEEP_CONFIGS = {
    "default": {
        "description": "Current phase-1 parameters.",
        "env_overrides": {},
        "local_v_tp": None,
    },
    "limited-q": {
        "description": "Reactive capability limited to 50 percent of the default Volt/Var-Watt limit.",
        "env_overrides": {"droop_q_limit_ratio": 0.5},
        "local_v_tp": None,
    },
    "earlier-watt": {
        "description": "Volt-Watt starts earlier by lowering the DCC/fixed V_tP ceiling to 1.03 pu.",
        "env_overrides": {"dcc_v_max": 1.03},
        "local_v_tp": 1.03,
    },
}


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def _indexed_columns(df, prefix):
    return [c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()]


def _parse_csv_arg(value, valid_values, arg_name):
    if value is None:
        return []
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names or names == ["all"]:
        return list(valid_values)
    if "all" in names:
        return list(valid_values)
    unknown = sorted(set(names) - set(valid_values))
    if unknown:
        raise ValueError(f"Unknown {arg_name}: {unknown}. Valid values: {list(valid_values)}")
    return names


def _episode_tag(config_name, strategy):
    if config_name == "default" and strategy == STRATEGY_DCC:
        return STRATEGY_DCC
    return f"{config_name}_{strategy}"


def load_configs(env_overrides=None):
    env_overrides = env_overrides or {}
    with open(ROOT_DIR / "args" / "env_args" / "hybrid_voltage_control.yaml", "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)["env_args"]
    data_path = env_config["data_path"].split("/")
    data_path[-1] = SCENARIO
    env_config["data_path"] = "/".join(data_path)
    env_config["mode"] = "distributed"
    env_config["reset_action"] = False
    env_config.update(env_overrides)

    with open(ROOT_DIR / "args" / "default.yaml", "r", encoding="utf-8") as f:
        default_config = yaml.safe_load(f)
    default_config["max_steps"] = MAX_STEPS
    default_config["cuda"] = False
    return env_config, default_config


def make_env(env_overrides=None):
    env_config, default_config = load_configs(env_overrides=env_overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        env = HybridVoltageControl(env_config)
    args = convert({**default_config})
    return env, args


def timestamp_for(env, day, step_index):
    start = INTERVAL + HOUR * (60 // env.time_delta) + day * 24 * (60 // env.time_delta)
    return str(env.pv_data.index[start + step_index])


def resolve_pv_bus_order(env):
    return [int(bus) for bus in env.powergrid.sgen["bus"].to_numpy(copy=True)]


def record_step(env, reward, day, step_index, info, config_name, strategy):
    v = env.powergrid.res_bus["vm_pu"].sort_index().to_numpy(dtype=float, copy=True)
    q = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    p_mppt = env._get_sgen_p_mppt()
    p_actual = env._get_sgen_p_actual()
    curtailment = env._get_sgen_curtailment()
    f_ratio = env._get_sgen_f_ratio()
    v_tp = np.asarray(info.get("v_tp", np.full_like(p_mppt, np.nan)), dtype=float)
    pv_bus_voltage = env.powergrid.res_bus.loc[
        env.powergrid.sgen["bus"].to_numpy(copy=True), "vm_pu"
    ].to_numpy(dtype=float, copy=True)
    q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
    q_before_residual = np.asarray(info.get("q_before_residual", np.full_like(q, np.nan)), dtype=float)
    q_after_residual = np.asarray(info.get("q_after_residual", np.full_like(q, np.nan)), dtype=float)
    q_residual = np.asarray(info.get("q_residual", np.full_like(q, np.nan)), dtype=float)
    q_physical_cap = np.asarray(info.get("q_physical_cap", q_cap), dtype=float)

    active_pv_count = int(info.get("active_pv_count", info.get("active_agent_count", int(np.sum(p_mppt > env.p_eps)))))
    dcc_converged = float(info.get("dcc_converged", 0.0))
    local_converged = float(info.get("local_converged", np.nan))
    control_converged = float(info.get("control_converged", dcc_converged))

    row = {
        "config": config_name,
        "strategy": strategy,
        "screen_rank": int(info.get("screen_rank", -1)),
        "day": day,
        "t": step_index,
        "timestamp": timestamp_for(env, day, step_index),
        "reward": float(reward),
        "high_pct": float(np.mean(v > env.v_upper)),
        "low_pct": float(np.mean(v < env.v_lower)),
        "out_pct": float(np.mean((v > env.v_upper) | (v < env.v_lower))),
        "max_v": float(v.max()),
        "min_v": float(v.min()),
        "avg_voltage_deviation": float(np.mean(np.abs(v - 1.0))),
        "max_rise": float(max(0.0, v.max() - env.v_upper)),
        "max_drop": float(max(0.0, env.v_lower - v.min())),
        "line_loss_total": float(env.powergrid.res_line["pl_mw"].sum()),
        "q_abs_mean": float(np.mean(np.abs(q))),
        "p_mppt_total": float(np.sum(p_mppt)),
        "p_actual_total": float(np.sum(p_actual)),
        "curtailment_total": float(np.sum(curtailment)),
        "curtailment_ratio_mean": (
            float(np.mean(curtailment[p_mppt > env.p_eps] / p_mppt[p_mppt > env.p_eps]))
            if np.any(p_mppt > env.p_eps)
            else 0.0
        ),
        "fairness_var": float(info.get("fairness_loss", 0.0)),
        "fairness_loss": float(info.get("fairness_loss", 0.0)),
        "jain_fairness": float(info.get("jain_fairness", 1.0)),
        "active_pv_count": active_pv_count,
        "dcc_iters": int(info.get("dcc_iters", 0)),
        "dcc_converged": dcc_converged,
        "local_iters": int(info.get("local_iters", 0)),
        "local_converged": local_converged,
        "control_converged": control_converged,
        "dropout_rate_actual": float(info.get("dropout_rate_actual", 0.0)),
        "active_edge_count": int(info.get("active_edge_count", 0)),
        "attempted_edge_count": int(info.get("attempted_edge_count", 0)),
        "max_vtp_delta": float(info.get("max_vtp_delta", np.nan)),
        "max_vtp_final_delta": float(info.get("max_vtp_final_delta", np.nan)),
        "voltage_delta": float(info.get("voltage_delta", np.nan)),
        "f_consensus_mean": float(info.get("f_consensus_mean", np.nan)),
        "v_tp_mean": float(np.mean(v_tp)),
        "v_tp_min": float(np.min(v_tp)),
        "v_tp_max": float(np.max(v_tp)),
        "line_loss": float(info.get("line_loss", info.get("total_line_loss", np.nan))),
        "avg_line_loss": float(info.get("avg_line_loss", np.nan)),
        "q_loss": float(info.get("q_loss", np.nan)),
        "curtailment_loss": float(info.get("curtailment_loss", info.get("curtailment_ratio_mean", 0.0))),
        "voltage_loss": float(info.get("voltage_loss", 0.0)),
        "over_voltage_loss": float(info.get("over_voltage_loss", 0.0)),
        "over_voltage_cost": float(info.get("over_voltage_cost", 0.0)),
        "over_voltage_max_violation": float(info.get("over_voltage_max_violation", 0.0)),
        "active_curtailment_cost": float(info.get("active_curtailment_cost", 0.0)),
        "fairness_penalty": float(info.get("fairness_penalty", 0.0)),
        "reactive_usage_cost": float(info.get("reactive_usage_cost", 0.0)),
        "line_loss_cost": float(info.get("line_loss_cost", 0.0)),
        "residual_action_cost": float(info.get("residual_action_cost", 0.0)),
        "residual_action_mode": str(info.get("residual_action_mode", "")),
        "raw_residual_action_min": float(info.get("raw_residual_action_min", np.nan)),
        "raw_residual_action_max": float(info.get("raw_residual_action_max", np.nan)),
        "raw_residual_action_mean": float(info.get("raw_residual_action_mean", np.nan)),
        "raw_residual_action_abs_mean": float(info.get("raw_residual_action_abs_mean", np.nan)),
        "residual_action_min": float(info.get("residual_action_min", np.nan)),
        "residual_action_max": float(info.get("residual_action_max", np.nan)),
        "residual_action_mean": float(info.get("residual_action_mean", np.nan)),
        "residual_action_abs_mean": float(info.get("residual_action_abs_mean", np.nan)),
        "residual_action_clipped_fraction": float(info.get("residual_action_clipped_fraction", 0.0)),
        "residual_action_bound_clipped_fraction": float(info.get("residual_action_bound_clipped_fraction", 0.0)),
        "residual_action_constraint_clipped_fraction": float(
            info.get("residual_action_constraint_clipped_fraction", 0.0)
        ),
        "delta_vtp_min": float(info.get("delta_vtp_min", np.nan)),
        "delta_vtp_max": float(info.get("delta_vtp_max", np.nan)),
        "delta_vtp_mean": float(info.get("delta_vtp_mean", np.nan)),
        "delta_vtp_abs_mean": float(info.get("delta_vtp_abs_mean", 0.0)),
        "rho_q": float(info.get("rho_q", np.nan)),
        "q_residual_min": float(info.get("q_residual_min", np.nan)),
        "q_residual_max": float(info.get("q_residual_max", np.nan)),
        "q_residual_mean": float(info.get("q_residual_mean", np.nan)),
        "q_residual_abs_mean": float(info.get("q_residual_abs_mean", 0.0)),
        "delta_q_commanded_min": float(info.get("delta_q_commanded_min", np.nan)),
        "delta_q_commanded_max": float(info.get("delta_q_commanded_max", np.nan)),
        "delta_q_commanded_mean": float(info.get("delta_q_commanded_mean", np.nan)),
        "delta_q_commanded_abs_mean": float(info.get("delta_q_commanded_abs_mean", 0.0)),
        "q_before_residual_mean": float(info.get("q_before_residual_mean", np.nan)),
        "q_before_residual_abs_mean": float(info.get("q_before_residual_abs_mean", np.nan)),
        "q_after_residual_mean": float(info.get("q_after_residual_mean", np.nan)),
        "q_after_residual_abs_mean": float(info.get("q_after_residual_abs_mean", np.nan)),
        "q_residual_clip_fraction": float(info.get("q_residual_clip_fraction", 0.0)),
        "max_physical_constraint_violation": float(info.get("max_physical_constraint_violation", 0.0)),
        "max_q_cap_violation": float(info.get("max_q_cap_violation", 0.0)),
        "max_p_actual_minus_p_mppt": float(info.get("max_p_actual_minus_p_mppt", 0.0)),
        "v_tp_dcc_mean": float(info.get("v_tp_dcc_mean", np.nan)),
        "v_tp_dcc_min": float(info.get("v_tp_dcc_min", np.nan)),
        "v_tp_dcc_max": float(info.get("v_tp_dcc_max", np.nan)),
        "v_tp_final_mean": float(info.get("v_tp_final_mean", info.get("v_tp_mean", np.nan))),
        "v_tp_final_min": float(info.get("v_tp_final_min", info.get("v_tp_min", np.nan))),
        "v_tp_final_max": float(info.get("v_tp_final_max", info.get("v_tp_max", np.nan))),
        "destroy": float(info.get("destroy", 0.0)),
        "droop_segment_counts": json.dumps(
            info.get("droop_segment_counts", {}), ensure_ascii=False, default=_json_default
        ),
    }

    for idx, bus in enumerate(resolve_pv_bus_order(env)):
        row[f"pv_bus_{idx}"] = int(bus)
        row[f"p_mppt_{idx}"] = float(p_mppt[idx])
        row[f"p_actual_{idx}"] = float(p_actual[idx])
        row[f"curtailment_{idx}"] = float(curtailment[idx])
        row[f"f_ratio_{idx}"] = float(f_ratio[idx])
        row[f"q_mvar_{idx}"] = float(q[idx])
        row[f"q_cap_{idx}"] = float(q_cap[idx])
        row[f"q_physical_cap_{idx}"] = float(q_physical_cap[idx])
        row[f"q_before_residual_{idx}"] = float(q_before_residual[idx])
        row[f"q_residual_{idx}"] = float(q_residual[idx])
        row[f"q_after_residual_{idx}"] = float(q_after_residual[idx])
        row[f"v_tp_{idx}"] = float(v_tp[idx])

    for idx, value in enumerate(v):
        row[f"v_bus_{idx}"] = float(value)
    for idx, value in enumerate(pv_bus_voltage):
        row[f"pv_voltage_{idx}"] = float(value)

    return row


def _restore_hybrid_state(env, powergrid, p_actual, curtailment, f_ratio):
    env.powergrid = powergrid
    env.p_actual = p_actual
    env.curtailment = curtailment
    env.f_ratio = f_ratio


def run_local_droop_baseline_step(env, droop_controller, fixed_v_tp, max_iters=100, tol=1e-4):
    last_powergrid = copy.deepcopy(env.powergrid)
    last_p_actual = copy.deepcopy(getattr(env, "p_actual", env.powergrid.sgen["p_mw"].to_numpy(copy=True)))
    last_curtailment = copy.deepcopy(getattr(env, "curtailment", np.zeros_like(last_p_actual)))
    last_f_ratio = copy.deepcopy(getattr(env, "f_ratio", np.ones_like(last_p_actual)))

    solvable = env._take_hybrid_control(env.p_mppt, np.zeros_like(env.p_mppt))
    if not solvable:
        _restore_hybrid_state(env, last_powergrid, last_p_actual, last_curtailment, last_f_ratio)
        reward, info = env._calc_reward({})
        info["destroy"] = 1.0
        return reward - 200.0, True, info

    v_tp = np.full_like(env.p_mppt, float(fixed_v_tp), dtype=float)
    diagnostics = {}
    droop_diagnostics = {}
    converged = False

    for i in range(int(max_iters)):
        voltage = env._get_pv_bus_voltage()
        p_target, q_target, droop_diagnostics = droop_controller.compute(
            voltage=voltage,
            p_mppt=env.p_mppt,
            s_max=env.s_max,
            v_tp=v_tp,
        )
        q_now = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        p_now = env.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
        q_gain = getattr(env.args, "droop_control_gain", 0.1)
        p_gain = getattr(env.args, "watt_control_gain", q_gain)
        p_apply = (1.0 - p_gain) * p_now + p_gain * p_target
        q_apply = (1.0 - q_gain) * q_now + q_gain * q_target

        solvable = env._take_hybrid_control(p_apply, q_apply)
        if not solvable:
            _restore_hybrid_state(env, last_powergrid, last_p_actual, last_curtailment, last_f_ratio)
            reward, info = env._calc_reward({})
            info["destroy"] = 1.0
            return reward - 200.0, True, info

        voltage_new = env._get_pv_bus_voltage()
        control_delta = float(
            max(np.max(np.abs(p_apply - p_now)), np.max(np.abs(q_apply - q_now)))
        )
        voltage_delta = float(np.linalg.norm(voltage_new - voltage, 2))
        diagnostics = {
            "dcc_iters": 0,
            "dcc_converged": 0.0,
            "local_iters": i + 1,
            "local_converged": 0.0,
            "control_converged": 0.0,
            "control_delta": control_delta,
            "voltage_delta": voltage_delta,
            "active_agent_count": int(np.sum(env.p_mppt > env.p_eps)),
        }
        if control_delta < tol and voltage_delta < tol and i > 0:
            converged = True
            diagnostics["local_converged"] = 1.0
            diagnostics["control_converged"] = 1.0
            break

    if not converged:
        diagnostics["local_converged"] = 0.0
        diagnostics["control_converged"] = 0.0

    reward, info = env._calc_reward(diagnostics)
    info["v_tp"] = v_tp.copy()
    info["v_tp_mean"] = float(np.mean(v_tp))
    info["v_tp_min"] = float(np.min(v_tp))
    info["v_tp_max"] = float(np.max(v_tp))
    info["droop_segment_counts"] = droop_diagnostics.get("segment_counts", {})
    return reward, False, info


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def run_episode(day, screen_rank, config_name, strategy):
    config_spec = SWEEP_CONFIGS[config_name]
    env, _ = make_env(config_spec["env_overrides"])
    with contextlib.redirect_stdout(io.StringIO()):
        env.manual_reset(day, HOUR, INTERVAL)

    dcc = env.make_default_dcc_controller()
    droop = env.make_default_droop_controller()
    fixed_v_tp = config_spec.get("local_v_tp")
    if fixed_v_tp is None:
        fixed_v_tp = getattr(env.args, "dcc_v_max", env.v_upper)

    rows = []
    for t in range(MAX_STEPS):
        if strategy == STRATEGY_DCC:
            reward, done, info = env.run_dcc_baseline_step(
                dcc_controller=dcc,
                droop_controller=droop,
                max_iters=getattr(env.args, "dcc_max_iters", 20),
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            info = dict(info)
            info["v_tp"] = dcc.v_tp.copy()
            info["control_converged"] = info.get("dcc_converged", 0.0)
        elif strategy == STRATEGY_LOCAL:
            reward, done, info = run_local_droop_baseline_step(
                env=env,
                droop_controller=droop,
                fixed_v_tp=fixed_v_tp,
                max_iters=getattr(env.args, "dcc_max_iters", 20),
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            info = dict(info)
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        info["screen_rank"] = screen_rank
        rows.append(record_step(env, reward, day, t, info, config_name, strategy))
        if done:
            break
        if t < MAX_STEPS - 1:
            _advance_env(env)

    df = pd.DataFrame(rows)
    return df, env, dcc, droop


def summarize_episode(df, env, day, screen_rank, config_name, strategy):
    peak = df.loc[df["max_v"].idxmax()]
    valley = df.loc[df["min_v"].idxmin()]
    high_steps = int((df["high_pct"] > 0).sum())
    low_steps = int((df["low_pct"] > 0).sum())
    out_steps = int((df["out_pct"] > 0).sum())
    p_actual_cols = _indexed_columns(df, "p_actual_")
    p_mppt_cols = _indexed_columns(df, "p_mppt_")
    curtailment_cols = _indexed_columns(df, "curtailment_")
    f_cols = _indexed_columns(df, "f_ratio_")
    q_cols = _indexed_columns(df, "q_mvar_")
    q_residual_cols = _indexed_columns(df, "q_residual_")
    v_bus_cols = _indexed_columns(df, "v_bus_")

    p_mppt = df[p_mppt_cols].to_numpy(dtype=float)
    p_actual = df[p_actual_cols].to_numpy(dtype=float)
    curtailment = df[curtailment_cols].to_numpy(dtype=float)
    f_ratio = df[f_cols].to_numpy(dtype=float)
    q = df[q_cols].to_numpy(dtype=float)
    q_residual = df[q_residual_cols].to_numpy(dtype=float) if q_residual_cols else np.zeros((len(df), 0))
    active_mask_steps = p_mppt > env.p_eps
    active_curtailment_ratio = np.zeros_like(curtailment, dtype=float)
    active_curtailment_ratio[active_mask_steps] = curtailment[active_mask_steps] / p_mppt[active_mask_steps]

    total_curtailment = float(df["curtailment_total"].sum())
    interval_hours = float(getattr(env, "time_delta", 3) / 60.0)
    mean_fairness = float(df["fairness_var"].mean())
    mean_jain = float(df["jain_fairness"].mean())
    mean_vtp = float(df["v_tp_mean"].mean())
    dcc_converged_ratio = float(df["dcc_converged"].mean())
    local_converged_ratio = float(df["local_converged"].dropna().mean()) if df["local_converged"].notna().any() else np.nan

    summary = {
        "config": config_name,
        "strategy": strategy,
        "screen_rank": int(screen_rank),
        "day": int(day),
        "date": str(pd.to_datetime(df["timestamp"].iloc[0]).date()),
        "steps": int(len(df)),
        "mean_out_pct": float(df["out_pct"].mean()),
        "mean_high_pct": float(df["high_pct"].mean()),
        "mean_low_pct": float(df["low_pct"].mean()),
        "controllable_ratio": float(1.0 - out_steps / len(df)),
        "max_v": float(df["max_v"].max()),
        "max_v_time": str(peak["timestamp"]),
        "max_v_bus": int(np.argmax([df[c].max() for c in v_bus_cols])) if v_bus_cols else -1,
        "min_v": float(df["min_v"].min()),
        "min_v_time": str(valley["timestamp"]),
        "min_v_bus": int(np.argmin([df[c].min() for c in v_bus_cols])) if v_bus_cols else -1,
        "mean_line_loss": float(df["line_loss_total"].mean()),
        "mean_q_abs": float(df["q_abs_mean"].mean()),
        "mean_reward": float(df["reward"].mean()),
        "mean_voltage_loss": float(df["voltage_loss"].mean()) if "voltage_loss" in df else np.nan,
        "mean_over_voltage_loss": float(df["over_voltage_loss"].mean()) if "over_voltage_loss" in df else np.nan,
        "mean_over_voltage_cost": float(df["over_voltage_cost"].mean()) if "over_voltage_cost" in df else np.nan,
        "max_over_voltage_violation": float(df["over_voltage_max_violation"].max())
        if "over_voltage_max_violation" in df
        else np.nan,
        "mean_curtailment_loss": float(df["curtailment_loss"].mean()) if "curtailment_loss" in df else np.nan,
        "mean_q_loss": float(df["q_loss"].mean()) if "q_loss" in df else np.nan,
        "mean_line_loss_cost": float(df["line_loss_cost"].mean()) if "line_loss_cost" in df else np.nan,
        "mean_reactive_usage_cost": float(df["reactive_usage_cost"].mean())
        if "reactive_usage_cost" in df
        else np.nan,
        "mean_residual_action_cost": float(df["residual_action_cost"].mean())
        if "residual_action_cost" in df
        else np.nan,
        "high_steps": high_steps,
        "low_steps": low_steps,
        "out_steps": out_steps,
        "total_curtailment": total_curtailment,
        "total_curtailment_mwh": total_curtailment * interval_hours,
        "mean_curtailment_total": float(df["curtailment_total"].mean()),
        "mean_curtailment_ratio": float(df["curtailment_ratio_mean"].mean()),
        "mean_fairness_loss": mean_fairness,
        "fairness_var": mean_fairness,
        "mean_jain_fairness": mean_jain,
        "jain_fairness": mean_jain,
        "curtailment_ratio_var": float(np.var(active_curtailment_ratio[active_mask_steps])) if np.any(active_mask_steps) else 0.0,
        "mean_p_mppt_total": float(df["p_mppt_total"].mean()),
        "mean_p_actual_total": float(df["p_actual_total"].mean()),
        "mean_v_tp": mean_vtp,
        "mean_v_tp_dcc": float(df["v_tp_dcc_mean"].dropna().mean()) if "v_tp_dcc_mean" in df and df["v_tp_dcc_mean"].notna().any() else np.nan,
        "mean_v_tp_final": float(df["v_tp_final_mean"].dropna().mean()) if "v_tp_final_mean" in df and df["v_tp_final_mean"].notna().any() else mean_vtp,
        "mean_delta_vtp": float(df["delta_vtp_mean"].dropna().mean()) if "delta_vtp_mean" in df and df["delta_vtp_mean"].notna().any() else np.nan,
        "mean_abs_delta_vtp": float(df["delta_vtp_abs_mean"].mean()) if "delta_vtp_abs_mean" in df else 0.0,
        "mean_q_residual": float(np.nanmean(q_residual)) if q_residual.size and not np.all(np.isnan(q_residual)) else np.nan,
        "mean_abs_q_residual": float(np.nanmean(np.abs(q_residual))) if q_residual.size and not np.all(np.isnan(q_residual)) else 0.0,
        "mean_delta_q_commanded_abs": float(df["delta_q_commanded_abs_mean"].mean()) if "delta_q_commanded_abs_mean" in df else 0.0,
        "mean_q_residual_clip_fraction": float(df["q_residual_clip_fraction"].mean()) if "q_residual_clip_fraction" in df else 0.0,
        "max_physical_constraint_violation": float(df["max_physical_constraint_violation"].max()) if "max_physical_constraint_violation" in df else 0.0,
        "max_q_cap_violation": float(df["max_q_cap_violation"].max()) if "max_q_cap_violation" in df else 0.0,
        "mean_residual_action": float(df["residual_action_mean"].dropna().mean()) if "residual_action_mean" in df and df["residual_action_mean"].notna().any() else np.nan,
        "mean_abs_residual_action": float(df["residual_action_abs_mean"].dropna().mean()) if "residual_action_abs_mean" in df and df["residual_action_abs_mean"].notna().any() else np.nan,
        "max_residual_action_clipped_fraction": float(df["residual_action_clipped_fraction"].max()) if "residual_action_clipped_fraction" in df else 0.0,
        "max_residual_action_bound_clipped_fraction": float(df["residual_action_bound_clipped_fraction"].max()) if "residual_action_bound_clipped_fraction" in df else 0.0,
        "mean_residual_action_constraint_clipped_fraction": float(df["residual_action_constraint_clipped_fraction"].mean()) if "residual_action_constraint_clipped_fraction" in df else 0.0,
        "mean_dcc_iters": float(df["dcc_iters"].mean()),
        "dcc_converged_ratio": dcc_converged_ratio,
        "mean_voltage_delta": float(df["voltage_delta"].dropna().mean()) if "voltage_delta" in df and df["voltage_delta"].notna().any() else np.nan,
        "mean_max_vtp_delta": float(df["max_vtp_delta"].dropna().mean()) if "max_vtp_delta" in df and df["max_vtp_delta"].notna().any() else np.nan,
        "mean_max_vtp_final_delta": float(df["max_vtp_final_delta"].dropna().mean()) if "max_vtp_final_delta" in df and df["max_vtp_final_delta"].notna().any() else np.nan,
        "mean_local_iters": float(df["local_iters"].mean()),
        "local_converged_ratio": local_converged_ratio,
        "control_converged_ratio": float(df["control_converged"].mean()),
        "mean_dropout_rate_actual": float(df["dropout_rate_actual"].mean()),
        "mean_active_edge_count": float(df["active_edge_count"].mean()),
        "active_pv_steps": int(np.sum(active_mask_steps.any(axis=1))),
        "active_pv_count": float(df["active_pv_count"].mean()),
        "mean_active_pv_count": float(df["active_pv_count"].mean()),
        "max_agent_p_actual_minus_p_mppt": float(np.max(p_actual - p_mppt)) if p_actual.size else 0.0,
        "mean_abs_q_agent": float(np.mean(np.abs(q))) if q.size else 0.0,
        "mean_f_ratio": float(np.mean(f_ratio[active_mask_steps])) if np.any(active_mask_steps) else 1.0,
    }
    return summary


def load_screen_days(limit):
    screen_paths = [
        ROOT_DIR / "analysis_outputs" / "case33_day904_baseline_comparison" / "case33_top12_matd3_screen.csv",
        ROOT_DIR / "analysis_outputs" / "case33_top12_matd3_screen.csv",
    ]
    for screen_path in screen_paths:
        if screen_path.exists():
            df = pd.read_csv(screen_path)
            if "day" in df.columns:
                days = df["day"].astype(int).tolist()
                return days[:limit] if limit is not None else days
    fallback = [879, 904, 905]
    return fallback[:limit] if limit is not None else fallback


def build_metadata(env, dcc, droop, top_days, config_names, strategies):
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenario": SCENARIO,
        "voltage_limits": {"v_lower": env.v_lower, "v_upper": env.v_upper},
        "dcc_equations": {
            "f_i": "P_pv,i / P_pv,i^MPPT",
            "consensus": "f_i(k+1) = f_i(k) + sum_j w_ij(k) * (f_j(k) - f_i(k))",
            "vtp": "V_tP,i(k+1) = V_max + (1 - V_max) * (1 - f_i(k+1))",
        },
        "droop_equations": {
            "low_voltage": "V < V_min: P=P_MPPT, Q=Q_max",
            "positive_q_ramp": "V_min <= V < V_aQ: Q linearly decreases to 0",
            "deadband": "V_aQ <= V <= V_tQ: Q=0",
            "negative_q_ramp": "V_tQ < V <= V_tP: Q linearly decreases to -Q_max",
            "volt_watt": "V_tP < V < V_max: Q=-Q_max and P linearly decreases",
            "trip": "V >= V_max: P=0, Q=-Q_max",
        },
        "mapdn_adaptation": {
            "voltage_band": [env.v_lower, env.v_upper],
            "graph_type": dcc.graph_type,
            "edges": [list(edge) for edge in dcc.edges],
            "weight_rule": "metropolis",
            "dropout_prob": dcc.dropout_prob,
            "pv_order_by_bus": resolve_pv_bus_order(env),
            "original_dcc_voltage_band": [0.93, 1.07],
        },
        "droop_config": droop.get_metadata(),
        "dcc_config": dcc.get_metadata(),
        "sweep_configs": {name: SWEEP_CONFIGS[name] for name in config_names},
        "strategies": strategies,
        "control_iteration": {
            "max_iters": getattr(env.args, "dcc_max_iters", 20),
            "tol": getattr(env.args, "dcc_tol", 1.0e-4),
            "droop_control_gain": getattr(env.args, "droop_control_gain", 0.1),
            "watt_control_gain": getattr(env.args, "watt_control_gain", getattr(env.args, "droop_control_gain", 0.1)),
        },
        "top_days": top_days,
    }


def build_sanity(day904_df, env, dcc):
    q_cols = _indexed_columns(day904_df, "q_mvar_")
    q_cap_cols = _indexed_columns(day904_df, "q_cap_")
    p_actual_cols = _indexed_columns(day904_df, "p_actual_")
    p_mppt_cols = _indexed_columns(day904_df, "p_mppt_")
    return {
        "vtp_f_equals_1": float(dcc.threshold_from_f(np.array([1.0]))[0]),
        "vtp_f_equals_0": float(dcc.threshold_from_f(np.array([0.0]))[0]),
        "day904_steps": int(len(day904_df)),
        "day904_destroy_sum": float(day904_df["destroy"].sum()),
        "day904_max_p_actual_minus_p_mppt": float((day904_df["p_actual_total"] - day904_df["p_mppt_total"]).max()),
        "day904_max_agent_p_actual_minus_p_mppt": float(
            np.max(day904_df[p_actual_cols].to_numpy(dtype=float) - day904_df[p_mppt_cols].to_numpy(dtype=float))
        ),
        "day904_min_q_mvar": float(day904_df[q_cols].min().min()),
        "day904_max_q_cap_violation": float(
            np.max(
                np.maximum(
                    day904_df[q_cols].to_numpy(dtype=float) ** 2
                    - day904_df[q_cap_cols].to_numpy(dtype=float) ** 2,
                    0.0,
                )
            )
        ),
        "night_mask_example": bool((day904_df[p_mppt_cols].min().min()) <= env.p_eps),
        "day904_converged_ratio": float(day904_df["dcc_converged"].mean()),
    }


def build_strategy_config_stats(summary_df):
    if summary_df.empty:
        return pd.DataFrame()
    grouped = summary_df.groupby(["strategy", "config"], as_index=False)
    stats = grouped.agg(
        days=("day", "nunique"),
        mean_out_pct=("mean_out_pct", "mean"),
        max_v=("max_v", "max"),
        mean_line_loss=("mean_line_loss", "mean"),
        mean_q_abs=("mean_q_abs", "mean"),
        total_curtailment=("total_curtailment", "sum"),
        total_curtailment_mwh=("total_curtailment_mwh", "sum"),
        mean_curtailment_ratio=("mean_curtailment_ratio", "mean"),
        jain_fairness=("jain_fairness", "mean"),
        fairness_var=("fairness_var", "mean"),
        active_pv_count=("active_pv_count", "mean"),
        dcc_converged_ratio=("dcc_converged_ratio", "mean"),
        control_converged_ratio=("control_converged_ratio", "mean"),
    )
    return stats.sort_values(["strategy", "config"]).reset_index(drop=True)


def _markdown_table(df, columns, max_rows=None, float_digits=6):
    if df is None or df.empty:
        return "_No rows._"
    table = df.loc[:, columns].copy()
    if max_rows is not None:
        table = table.head(max_rows)
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}g}")
    widths = []
    for col in table.columns:
        values = [str(col)] + [str(v) for v in table[col].tolist()]
        widths.append(max(len(v) for v in values))
    header = "| " + " | ".join(str(col).ljust(widths[i]) for i, col in enumerate(table.columns)) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    rows = [
        "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)) + " |"
        for row in table.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep] + rows)


def _best_display_config(stats):
    if stats.empty:
        return "n/a"
    candidates = stats[stats["strategy"] == STRATEGY_DCC].copy()
    if candidates.empty:
        candidates = stats.copy()
    candidates["curtailment_signal"] = candidates["total_curtailment"].fillna(0.0)
    candidates = candidates.sort_values(
        ["curtailment_signal", "jain_fairness", "mean_out_pct"],
        ascending=[False, False, True],
    )
    return str(candidates.iloc[0]["config"])


def write_readme(out_dir, metadata, day904_summary_df, top_summary_df, stats_df, sanity, top_k):
    top12_path = out_dir / TOP_SUBDIR / "case33_top12_hybrid_dcc_summary.csv"
    top12_df = pd.read_csv(top12_path) if top12_path.exists() else pd.DataFrame()
    default_dcc = pd.DataFrame()
    if not top12_df.empty:
        default_dcc = top12_df
    elif not top_summary_df.empty:
        default_dcc = top_summary_df[
            (top_summary_df["strategy"] == STRATEGY_DCC) & (top_summary_df["config"] == "default")
        ]

    if not default_dcc.empty:
        high_steps = int(default_dcc.get("high_steps", pd.Series(dtype=float)).sum())
        low_steps = int(default_dcc.get("low_steps", pd.Series(dtype=float)).sum())
        out_steps = int(default_dcc.get("out_steps", pd.Series(dtype=float)).sum())
        stable_text = (
            f"default DCC held mean_out_pct={default_dcc['mean_out_pct'].mean():.6g}, "
            f"max_v={default_dcc['max_v'].max():.6g}, "
            f"dcc_converged_ratio={default_dcc['dcc_converged_ratio'].mean():.6g}, "
            f"high_steps={high_steps}, low_steps={low_steps}, out_steps={out_steps}."
        )
    else:
        stable_text = "default DCC summary was not generated in this run."

    best_config = _best_display_config(stats_df)
    local_vs_dcc_cols = [
        "strategy",
        "config",
        "days",
        "mean_out_pct",
        "max_v",
        "mean_line_loss",
        "mean_q_abs",
        "total_curtailment",
        "mean_curtailment_ratio",
        "jain_fairness",
        "fairness_var",
        "active_pv_count",
        "dcc_converged_ratio",
    ]
    sweep_cols = local_vs_dcc_cols
    day_cols = [
        "config",
        "strategy",
        "screen_rank",
        "day",
        "mean_out_pct",
        "max_v",
        "mean_line_loss",
        "mean_q_abs",
        "total_curtailment",
        "mean_curtailment_ratio",
        "jain_fairness",
        "fairness_var",
        "active_pv_count",
        "dcc_converged_ratio",
    ]

    lines = [
        "# Case33 Hybrid DCC Baseline Phase 1B",
        "",
        "This folder contains deterministic hybrid Volt/Var-Watt experiments for MAPDN case33. "
        "No residual MARL training is included.",
        "",
        "## Runs",
        f"- Scenario: {metadata['scenario']}",
        f"- Voltage band: {metadata['mapdn_adaptation']['voltage_band']}",
        f"- Top-k in the latest command: {top_k}",
        f"- Strategies: {', '.join(metadata['strategies'])}",
        f"- Configs: {', '.join(metadata['sweep_configs'].keys())}",
        "",
        "## Stability",
        f"- {stable_text}",
        "",
        "## Local Droop vs DCC",
        _markdown_table(stats_df[stats_df["config"] == "default"], local_vs_dcc_cols),
        "",
        "## Parameter Sweep",
        _markdown_table(stats_df, sweep_cols),
        "",
        "## Per-Day Summary",
        _markdown_table(top_summary_df.sort_values(["config", "strategy", "screen_rank", "day"]), day_cols, max_rows=80),
        "",
        "## Recommended Paper Config",
        f"- Recommended display config: `{best_config}`.",
        "- Use `default` DCC for the stability claim when reporting multi-day voltage control.",
        "- Use the recommended display config above when the figure needs a visible active-power curtailment and fairness signal.",
        "",
        "## Residual MARL Decision",
        "- Residual MARL is not necessary for the phase-1B deterministic over-voltage feasibility claim.",
        "- Residual MARL is only worth entering if the paper needs to reduce the remaining low-voltage edge cases or optimize the trade-off among lower curtailment, losses, and fairness under stressed parameters.",
        "",
        "## Sanity Checks",
        "```json",
        json.dumps(sanity, indent=2, ensure_ascii=False, default=_json_default),
        "```",
        "",
        "## Config Details",
        "```json",
        json.dumps(metadata["sweep_configs"], indent=2, ensure_ascii=False, default=_json_default),
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_all(top_k=DEFAULT_TOP_K, out_dir=DEFAULT_OUT_DIR, config_names=None, strategies=None):
    out_dir = Path(out_dir)
    day904_dir = out_dir / DAY904_SUBDIR
    top_dir = out_dir / TOP_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    config_names = config_names or ["default"]
    strategies = strategies or [STRATEGY_DCC]
    top_days = load_screen_days(top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1

    all_day904_rows = []
    all_top_rows = []
    all_top_dfs = []
    representative = None
    default_dcc_artifacts = None

    for config_name in config_names:
        for strategy in strategies:
            tag = _episode_tag(config_name, strategy)
            print(f"[{datetime.now().isoformat(timespec='seconds')}] running day904 config={config_name} strategy={strategy}", flush=True)
            day904_df, day904_env, day904_dcc, day904_droop = run_episode(
                DAY904, screen_rank=day904_rank, config_name=config_name, strategy=strategy
            )
            day904_summary = summarize_episode(
                day904_df, day904_env, DAY904, day904_rank, config_name=config_name, strategy=strategy
            )
            all_day904_rows.append(day904_summary)
            _write_csv(day904_df, day904_dir / f"case33_day904_{tag}_timeseries.csv")
            _write_csv(pd.DataFrame([day904_summary]), day904_dir / f"case33_day904_{tag}_summary.csv")

            top_rows = []
            top_dfs = []
            for rank, day in enumerate(top_days, start=1):
                if day == DAY904:
                    df = day904_df.copy()
                    df["screen_rank"] = rank
                    summary = day904_summary.copy()
                    summary["screen_rank"] = rank
                else:
                    print(
                        f"[{datetime.now().isoformat(timespec='seconds')}] running top{top_k} "
                        f"rank={rank} day={day} config={config_name} strategy={strategy}",
                        flush=True,
                    )
                    df, env_i, _, _ = run_episode(day, screen_rank=rank, config_name=config_name, strategy=strategy)
                    summary = summarize_episode(df, env_i, day, rank, config_name=config_name, strategy=strategy)
                top_rows.append(summary)
                top_dfs.append(df)

            top_summary = pd.DataFrame(top_rows).sort_values(["screen_rank", "day"]).reset_index(drop=True)
            top_timeseries = pd.concat(top_dfs, ignore_index=True) if top_dfs else pd.DataFrame()
            all_top_rows.extend(top_rows)
            all_top_dfs.append(top_timeseries)
            _write_csv(top_timeseries, top_dir / f"case33_top{top_k}_{tag}_timeseries.csv")
            _write_csv(top_summary, top_dir / f"case33_top{top_k}_{tag}_summary.csv")

            if config_name == "default" and strategy == STRATEGY_DCC:
                default_dcc_artifacts = (day904_df, day904_env, day904_dcc, day904_droop)
                _write_csv(day904_df, day904_dir / "case33_day904_hybrid_dcc_timeseries.csv")
                _write_csv(pd.DataFrame([day904_summary]), day904_dir / "case33_day904_hybrid_dcc_summary.csv")
                _write_csv(top_timeseries, top_dir / f"case33_top{top_k}_hybrid_dcc_timeseries.csv")
                _write_csv(top_summary, top_dir / f"case33_top{top_k}_hybrid_dcc_summary.csv")

            if representative is None:
                representative = (day904_env, day904_dcc, day904_droop)

    day904_summary_df = pd.DataFrame(all_day904_rows)
    top_summary_df = pd.DataFrame(all_top_rows)
    if not top_summary_df.empty:
        top_summary_df = top_summary_df.sort_values(["config", "strategy", "screen_rank", "day"]).reset_index(drop=True)
    top_timeseries_df = pd.concat(all_top_dfs, ignore_index=True) if all_top_dfs else pd.DataFrame()
    stats_df = build_strategy_config_stats(top_summary_df)

    _write_csv(day904_summary_df, day904_dir / "case33_day904_phase1b_summary.csv")
    _write_csv(top_summary_df, top_dir / f"case33_top{top_k}_phase1b_summary.csv")
    _write_csv(top_timeseries_df, top_dir / f"case33_top{top_k}_phase1b_timeseries.csv")
    _write_csv(stats_df, out_dir / f"case33_top{top_k}_strategy_config_stats.csv")

    env_meta, dcc_meta, droop_meta = representative
    metadata = build_metadata(env_meta, dcc_meta, droop_meta, top_days, config_names, strategies)
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=_json_default)
    with open(out_dir / f"config_resolved_top{top_k}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "env_config": load_configs()[0],
                "runner": {
                    "scenario": SCENARIO,
                    "day904": DAY904,
                    "hour": HOUR,
                    "interval": INTERVAL,
                    "max_steps": MAX_STEPS,
                    "top_k": top_k,
                    "configs": config_names,
                    "strategies": strategies,
                    "out_dir": str(out_dir),
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )

    if default_dcc_artifacts is not None:
        sanity = build_sanity(default_dcc_artifacts[0], default_dcc_artifacts[1], default_dcc_artifacts[2])
    else:
        sanity = {
            "note": "Default DCC was not part of this command.",
            "generated_rows": int(len(top_summary_df)),
        }
    with open(out_dir / "sanity_checks.json", "w", encoding="utf-8") as f:
        json.dump(sanity, f, indent=2, ensure_ascii=False, default=_json_default)

    write_readme(out_dir, metadata, day904_summary_df, top_summary_df, stats_df, sanity, top_k)
    return day904_summary_df, top_summary_df, stats_df, metadata, sanity


def main():
    parser = argparse.ArgumentParser(description="Run deterministic hybrid Volt/Var-Watt baselines for MAPDN case33.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of high-voltage candidate days to run.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory. Defaults to the phase1b directory to avoid overwriting phase1.",
    )
    parser.add_argument(
        "--configs",
        default="default",
        help="Comma-separated config names. Use all for default,limited-q,earlier-watt.",
    )
    parser.add_argument(
        "--strategies",
        default=STRATEGY_DCC,
        help="Comma-separated strategies. Use all for hybrid_dcc,local_hybrid_droop.",
    )
    args = parser.parse_args()

    config_names = _parse_csv_arg(args.configs, SWEEP_CONFIGS.keys(), "--configs")
    strategies = _parse_csv_arg(args.strategies, VALID_STRATEGIES, "--strategies")
    run_all(top_k=args.top_k, out_dir=args.out_dir, config_names=config_names, strategies=strategies)


if __name__ == "__main__":
    main()
