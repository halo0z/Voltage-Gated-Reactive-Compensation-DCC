import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
from models.model_registry import Model
from run_hybrid_dcc_baseline import (
    DAY904,
    HOUR,
    INTERVAL,
    STRATEGY_DCC,
    TOP_SUBDIR,
    _indexed_columns,
    _write_csv,
    load_screen_days,
    record_step,
    summarize_episode,
)
from utilities.util import convert, prep_obs, translate_action


DEFAULT_OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_matd3_smoke"
BASELINE_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_dcc_baseline_phase1b"
STRATEGY_RESIDUAL = "residual_matd3"


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def load_resolved_config(out_dir):
    with open(out_dir / "config_resolved.json", "r", encoding="utf-8") as f:
        return json.load(f)


def build_env_and_model(out_dir, model_path, max_steps, dcc_max_iters):
    resolved = load_resolved_config(out_dir)
    env_config = dict(resolved["env_config"])
    env_config["episode_limit"] = max(max_steps + 1, 2)
    env_config["dcc_max_iters"] = dcc_max_iters
    env_config["reset_action"] = False
    env_config["mode"] = "distributed"

    with contextlib.redirect_stdout(io.StringIO()):
        env = HybridVoltageControl(env_config)

    alg_config = dict(resolved["alg_config"])
    alg_config["cuda"] = False
    alg_config["max_steps"] = max_steps
    alg_config["agent_num"] = env.get_num_of_agents()
    alg_config["obs_size"] = env.get_obs_size()
    alg_config["action_dim"] = env.get_total_actions()
    args = convert(alg_config)

    if args.target:
        target_net = Model["matd3"](args)
        behaviour_net = Model["matd3"](args, target_net)
    else:
        behaviour_net = Model["matd3"](args)
    checkpoint = th.load(model_path, map_location="cpu")
    behaviour_net.load_state_dict(checkpoint["model_state_dict"])
    behaviour_net.eval()
    return env, args, behaviour_net, env_config


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def run_residual_episode(env, args, behaviour_net, day, screen_rank, config_name, max_steps, dcc_max_iters):
    with contextlib.redirect_stdout(io.StringIO()):
        state, _ = env.manual_reset(day, HOUR, INTERVAL)
    last_hid = behaviour_net.policy_dicts[0].init_hidden()
    rows = []
    with th.no_grad():
        for t in range(max_steps):
            state_ = prep_obs(state).contiguous().view(1, args.agent_num, args.obs_size)
            action, _, _, _, hid = behaviour_net.get_actions(
                state_,
                status="test",
                exploration=False,
                actions_avail=th.tensor(env.get_avail_actions()),
                target=False,
                last_hid=last_hid,
            )
            _, actual = translate_action(args, action, env)
            reward, done, info = env.run_residual_dcc_step(
                actual,
                max_iters=dcc_max_iters,
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            info = dict(info)
            info["screen_rank"] = screen_rank
            rows.append(record_step(env, reward, day, t, info, config_name, STRATEGY_RESIDUAL))
            if done:
                break
            if t < max_steps - 1:
                _advance_env(env)
                state = env.get_obs()
                last_hid = hid
    df = pd.DataFrame(rows)
    summary = summarize_episode(df, env, day, screen_rank, config_name, STRATEGY_RESIDUAL)
    return df, summary


def load_baseline_summary(config_name, top_k):
    day_path = (
        BASELINE_DIR
        / "day904"
        / f"case33_day904_{config_name}_{STRATEGY_DCC}_summary.csv"
    )
    top_path = (
        BASELINE_DIR
        / TOP_SUBDIR
        / f"case33_top{top_k}_{config_name}_{STRATEGY_DCC}_summary.csv"
    )
    return {
        "day904": pd.read_csv(day_path) if day_path.exists() else pd.DataFrame(),
        "top": pd.read_csv(top_path) if top_path.exists() else pd.DataFrame(),
    }


def build_sanity(df):
    q_cols = _indexed_columns(df, "q_mvar_")
    q_cap_cols = _indexed_columns(df, "q_cap_")
    p_actual_cols = _indexed_columns(df, "p_actual_")
    p_mppt_cols = _indexed_columns(df, "p_mppt_")
    pv_voltage_cols = _indexed_columns(df, "pv_voltage_")
    q_residual_cols = _indexed_columns(df, "q_residual_")

    q = df[q_cols].to_numpy(dtype=float) if q_cols else np.zeros((len(df), 0))
    q_cap = df[q_cap_cols].to_numpy(dtype=float) if q_cap_cols else np.zeros_like(q)
    p_actual = df[p_actual_cols].to_numpy(dtype=float) if p_actual_cols else np.zeros_like(q)
    p_mppt = df[p_mppt_cols].to_numpy(dtype=float) if p_mppt_cols else np.zeros_like(q)
    pv_voltage = df[pv_voltage_cols].to_numpy(dtype=float) if pv_voltage_cols else np.zeros_like(q)
    q_residual = df[q_residual_cols].to_numpy(dtype=float) if q_residual_cols else np.zeros((len(df), 0))
    high_mask = pv_voltage > 1.0 + 1e-9
    positive_q_at_high = int(np.sum((q > 1e-8) & high_mask)) if q.size and high_mask.size else 0

    return {
        "rows": int(len(df)),
        "destroy_sum": float(df["destroy"].sum()) if "destroy" in df else 0.0,
        "nan_count": int(df.isna().sum().sum()),
        "max_p_actual_minus_p_mppt": float(np.max(p_actual - p_mppt)) if p_actual.size else 0.0,
        "max_q_cap_violation": float(np.max(np.maximum(q**2 - q_cap**2, 0.0))) if q.size else 0.0,
        "min_q_mvar": float(np.min(q)) if q.size else 0.0,
        "positive_q_at_high_voltage_count": positive_q_at_high,
        "residual_action_clipped_fraction_max": float(df["residual_action_clipped_fraction"].max())
        if "residual_action_clipped_fraction" in df
        else 0.0,
        "residual_action_bound_clipped_fraction_max": float(df["residual_action_bound_clipped_fraction"].max())
        if "residual_action_bound_clipped_fraction" in df
        else 0.0,
        "residual_action_constraint_clipped_fraction_mean": float(
            df["residual_action_constraint_clipped_fraction"].mean()
        )
        if "residual_action_constraint_clipped_fraction" in df
        else 0.0,
        "delta_vtp_abs_mean": float(df["delta_vtp_abs_mean"].mean()) if "delta_vtp_abs_mean" in df else 0.0,
        "q_residual_abs_mean": float(np.nanmean(np.abs(q_residual)))
        if q_residual.size and not np.all(np.isnan(q_residual))
        else 0.0,
        "q_residual_clip_fraction_mean": float(df["q_residual_clip_fraction"].mean())
        if "q_residual_clip_fraction" in df
        else 0.0,
        "max_physical_constraint_violation": float(df["max_physical_constraint_violation"].max())
        if "max_physical_constraint_violation" in df
        else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate residual MATD3 against no-residual hybrid DCC.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--config", default="earlier-watt")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=480)
    parser.add_argument("--dcc-max-iters", type=int, default=5)
    argv = parser.parse_args()

    model_path = argv.model_path or argv.out_dir / "model.pt"
    env, args, behaviour_net, env_config = build_env_and_model(
        argv.out_dir, model_path, argv.max_steps, argv.dcc_max_iters
    )

    day904_dir = argv.out_dir / "day904"
    top_dir = argv.out_dir / TOP_SUBDIR
    day904_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    top_days = load_screen_days(argv.top_k)
    day904_rank = top_days.index(DAY904) + 1 if DAY904 in top_days else -1

    day904_df, day904_summary = run_residual_episode(
        env, args, behaviour_net, DAY904, day904_rank, argv.config, argv.max_steps, argv.dcc_max_iters
    )
    _write_csv(day904_df, day904_dir / f"case33_day904_{argv.config}_{STRATEGY_RESIDUAL}_timeseries.csv")
    day904_summary_df = pd.DataFrame([day904_summary])
    _write_csv(day904_summary_df, day904_dir / f"case33_day904_{argv.config}_{STRATEGY_RESIDUAL}_summary.csv")

    top_rows = []
    top_dfs = []
    for rank, day in enumerate(top_days, start=1):
        if day == DAY904:
            df = day904_df.copy()
            df["screen_rank"] = rank
            summary = dict(day904_summary)
            summary["screen_rank"] = rank
        else:
            df, summary = run_residual_episode(
                env, args, behaviour_net, day, rank, argv.config, argv.max_steps, argv.dcc_max_iters
            )
        top_rows.append(summary)
        top_dfs.append(df)

    top_summary_df = pd.DataFrame(top_rows).sort_values(["screen_rank", "day"]).reset_index(drop=True)
    top_timeseries_df = pd.concat(top_dfs, ignore_index=True)
    _write_csv(top_summary_df, top_dir / f"case33_top{argv.top_k}_{argv.config}_{STRATEGY_RESIDUAL}_summary.csv")
    _write_csv(top_timeseries_df, top_dir / f"case33_top{argv.top_k}_{argv.config}_{STRATEGY_RESIDUAL}_timeseries.csv")

    baseline = load_baseline_summary(argv.config, argv.top_k)
    if not baseline["day904"].empty:
        _write_csv(
            pd.concat([baseline["day904"], day904_summary_df], ignore_index=True, sort=False),
            day904_dir / f"case33_day904_{argv.config}_dcc_vs_residual_summary.csv",
        )
    if not baseline["top"].empty:
        _write_csv(
            pd.concat([baseline["top"], top_summary_df], ignore_index=True, sort=False),
            top_dir / f"case33_top{argv.top_k}_{argv.config}_dcc_vs_residual_summary.csv",
        )

    sanity = {
        "env_config": {
            "residual_action_mode": env_config.get("residual_action_mode"),
            "delta_vtp_constraint": env_config.get("delta_vtp_constraint"),
            "rho_v": env_config.get("rho_v"),
            "rho_q": env_config.get("rho_q"),
            "vtp_residual_min": env_config.get("vtp_residual_min"),
            "vtp_residual_max": env_config.get("vtp_residual_max"),
            "over_voltage_weight": env_config.get("over_voltage_weight"),
            "over_voltage_power": env_config.get("over_voltage_power"),
            "residual_action_weight": env_config.get("residual_action_weight"),
            "dcc_max_iters": env_config.get("dcc_max_iters"),
        },
        "day904": build_sanity(day904_df),
        f"top{argv.top_k}": build_sanity(top_timeseries_df),
    }
    with open(argv.out_dir / "eval_sanity_checks.json", "w", encoding="utf-8") as f:
        json.dump(sanity, f, indent=2, ensure_ascii=False, default=_json_default)

    print(day904_summary_df.to_string(index=False))
    print(top_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
