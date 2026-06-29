import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from run_hybrid_dcc_baseline import DEFAULT_TOP_K, MAX_STEPS, load_screen_days
from run_phase2e_gated_q_compensation import run_gated_batch_episode, setting_id


OUT_DIR = ROOT_DIR / "analysis_outputs" / "exp1_robustness_sweep"
CASE33_SCENARIO = "case33_3min_final"
CASE141_SCENARIO = "case141_3min_final"
CASE33_SCOPE = "case33_top12"
CASE141_SCOPE = "case141_top3"

DCC_MAX_ITERS_VALUES = (1, 3, 5, 10, 20)
COMM_DROPOUT_VALUES = (0.0, 0.3, 0.5, 0.7)
K_VALUES = (0.5, 1.0, 2.0, 4.0)
BETA_MAX_VALUES = (0.1, 0.2, 0.4)
VOLTAGE_MARGIN_VALUES = (0.03, 0.05, 0.08)

SELECTED_DCC_MAX_ITERS = 3
SELECTED_COMM_DROPOUT = 0.5
SELECTED_K = 1.0
SELECTED_BETA_MAX = 0.2
SELECTED_VOLTAGE_MARGIN = 0.05

METRIC_COLUMNS = [
    "mean_out_pct",
    "max_v",
    "high_steps",
    "low_steps",
    "q_abs",
    "line_loss",
    "curtailment",
    "reward",
    "dcc_converged_ratio",
    "physical_constraint_violation",
]


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def _json_sanitize(value):
    if isinstance(value, dict):
        return {key: _json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _number_label(value):
    text = f"{float(value):.6g}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text.replace(".", "p").replace("-", "m")


def selected_gated_spec():
    return {
        "policy": (
            f"voltage_proportional_k{_number_label(SELECTED_K)}_"
            f"bmax{_number_label(SELECTED_BETA_MAX)}_vm{_number_label(SELECTED_VOLTAGE_MARGIN)}"
        ),
        "mode": "voltage_proportional",
        "beta": np.nan,
        "k": SELECTED_K,
        "beta_max": SELECTED_BETA_MAX,
        "voltage_margin": SELECTED_VOLTAGE_MARGIN,
    }


def none_spec():
    return {
        "policy": "none",
        "mode": "none",
        "beta": 0.0,
        "k": np.nan,
        "beta_max": np.nan,
        "voltage_margin": SELECTED_VOLTAGE_MARGIN,
    }


def parameter_specs():
    specs = []
    for k in K_VALUES:
        for beta_max in BETA_MAX_VALUES:
            for voltage_margin in VOLTAGE_MARGIN_VALUES:
                specs.append(
                    {
                        "policy": (
                            f"voltage_proportional_k{_number_label(k)}_"
                            f"bmax{_number_label(beta_max)}_vm{_number_label(voltage_margin)}"
                        ),
                        "mode": "voltage_proportional",
                        "beta": np.nan,
                        "k": float(k),
                        "beta_max": float(beta_max),
                        "voltage_margin": float(voltage_margin),
                    }
                )
    return specs


def _safe_float(row, key, default=np.nan):
    value = row.get(key, default)
    if value is None:
        return float(default)
    try:
        if pd.isna(value):
            return float(default)
    except (TypeError, ValueError):
        pass
    return float(value)


def _safe_int(row, key, default=0):
    value = row.get(key, default)
    if value is None:
        return int(default)
    try:
        if pd.isna(value):
            return int(default)
    except (TypeError, ValueError):
        pass
    return int(value)


def normalize_day_summary(
    summary,
    *,
    scenario,
    scope,
    experiment,
    controller,
    dcc_max_iters,
    comm_dropout,
    spec=None,
):
    spec = spec or {}
    return {
        "scenario": scenario,
        "scope": scope,
        "experiment": experiment,
        "controller": controller,
        "setting_id": setting_id(dcc_max_iters, comm_dropout),
        "dcc_max_iters": int(dcc_max_iters),
        "comm_dropout": float(comm_dropout),
        "gated_policy": spec.get("policy", ""),
        "gated_mode": spec.get("mode", ""),
        "gated_k": _safe_float(spec, "k"),
        "gated_beta_max": _safe_float(spec, "beta_max"),
        "gated_voltage_margin": _safe_float(spec, "voltage_margin"),
        "screen_rank": _safe_int(summary, "screen_rank", -1),
        "day": _safe_int(summary, "day", -1),
        "date": str(summary.get("date", "")),
        "steps": _safe_int(summary, "steps", 0),
        "mean_out_pct": _safe_float(summary, "mean_out_pct"),
        "max_v": _safe_float(summary, "max_v"),
        "min_v": _safe_float(summary, "min_v"),
        "high_steps": _safe_int(summary, "high_steps"),
        "low_steps": _safe_int(summary, "low_steps"),
        "out_steps": _safe_int(summary, "out_steps"),
        "q_abs": _safe_float(summary, "mean_q_abs"),
        "line_loss": _safe_float(summary, "mean_line_loss"),
        "curtailment": _safe_float(summary, "total_curtailment"),
        "curtailment_mwh": _safe_float(summary, "total_curtailment_mwh"),
        "reward": _safe_float(summary, "mean_reward"),
        "jain_fairness": _safe_float(summary, "jain_fairness"),
        "dcc_converged_ratio": _safe_float(summary, "dcc_converged_ratio"),
        "mean_dcc_iters": _safe_float(summary, "mean_dcc_iters"),
        "mean_dropout_rate_actual": _safe_float(summary, "mean_dropout_rate_actual"),
        "physical_constraint_violation": _safe_float(summary, "max_physical_constraint_violation", 0.0),
        "max_q_cap_violation": _safe_float(summary, "max_q_cap_violation", 0.0),
        "destroy_sum": _safe_float(summary, "destroy_sum", 0.0),
        "mean_abs_q_residual": _safe_float(summary, "mean_abs_q_residual", 0.0),
        "mean_delta_q_commanded_abs": _safe_float(summary, "mean_delta_q_commanded_abs", 0.0),
    }


def aggregate_day_rows(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = [
        "scenario",
        "scope",
        "experiment",
        "controller",
        "setting_id",
        "dcc_max_iters",
        "comm_dropout",
        "gated_policy",
        "gated_mode",
        "gated_k",
        "gated_beta_max",
        "gated_voltage_margin",
    ]
    grouped = df.groupby(keys, dropna=False, as_index=False)
    out = grouped.agg(
        days=("day", "nunique"),
        steps=("steps", "sum"),
        mean_out_pct=("mean_out_pct", "mean"),
        max_v=("max_v", "max"),
        min_v=("min_v", "min"),
        high_steps=("high_steps", "sum"),
        low_steps=("low_steps", "sum"),
        out_steps=("out_steps", "sum"),
        q_abs=("q_abs", "mean"),
        line_loss=("line_loss", "mean"),
        curtailment=("curtailment", "sum"),
        curtailment_mwh=("curtailment_mwh", "sum"),
        reward=("reward", "mean"),
        jain_fairness=("jain_fairness", "mean"),
        dcc_converged_ratio=("dcc_converged_ratio", "mean"),
        mean_dcc_iters=("mean_dcc_iters", "mean"),
        mean_dropout_rate_actual=("mean_dropout_rate_actual", "mean"),
        physical_constraint_violation=("physical_constraint_violation", "max"),
        max_q_cap_violation=("max_q_cap_violation", "max"),
        destroy_sum=("destroy_sum", "sum"),
        mean_abs_q_residual=("mean_abs_q_residual", "mean"),
        mean_delta_q_commanded_abs=("mean_delta_q_commanded_abs", "mean"),
    )
    return out.sort_values(keys).reset_index(drop=True)


def _progress(message):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def _checkpoint_rows(out_dir, case33_day_rows, parameter_day_rows):
    out_dir = Path(out_dir)
    if case33_day_rows:
        _write_csv(pd.DataFrame(case33_day_rows), out_dir / "_checkpoint_case33_day_rows.csv")
    if parameter_day_rows:
        _write_csv(pd.DataFrame(parameter_day_rows), out_dir / "_checkpoint_parameter_day_rows.csv")


def _dedupe_rows(rows):
    if not rows:
        return []
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    key_cols = [
        col
        for col in [
            "scenario",
            "scope",
            "experiment",
            "controller",
            "setting_id",
            "day",
            "gated_policy",
        ]
        if col in df.columns
    ]
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="last")
    return df.to_dict("records")


def _checkpoint_dirs(out_dir, *, base_checkpoint_dir=None, chunk_root=None):
    dirs = []
    if base_checkpoint_dir is not None:
        dirs.append(Path(base_checkpoint_dir))
    if out_dir is not None:
        dirs.append(Path(out_dir))
    if chunk_root is not None:
        root = Path(chunk_root)
        if root.exists():
            dirs.extend(sorted(path for path in root.iterdir() if path.is_dir()))
    seen = set()
    unique = []
    for path in dirs:
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _load_checkpoint_rows(out_dir, *, base_checkpoint_dir=None, chunk_root=None):
    case33_day_rows = []
    parameter_day_rows = []
    for checkpoint_dir in _checkpoint_dirs(
        out_dir,
        base_checkpoint_dir=base_checkpoint_dir,
        chunk_root=chunk_root,
    ):
        case33_path = checkpoint_dir / "_checkpoint_case33_day_rows.csv"
        parameter_path = checkpoint_dir / "_checkpoint_parameter_day_rows.csv"
        if case33_path.exists():
            case33_day_rows.extend(pd.read_csv(case33_path).to_dict("records"))
        if parameter_path.exists():
            parameter_day_rows.extend(pd.read_csv(parameter_path).to_dict("records"))
    return _dedupe_rows(case33_day_rows), _dedupe_rows(parameter_day_rows)


def _has_completed_day(rows, *, setting, day, controllers):
    if not rows:
        return False
    df = pd.DataFrame(rows)
    if df.empty:
        return False
    subset = df[(df["setting_id"] == setting) & (df["day"].astype(int) == int(day))]
    if subset.empty:
        return False
    found = set(subset["controller"].astype(str).tolist())
    return all(controller in found for controller in controllers)


def _has_completed_parameter_day(rows, *, setting, day, expected_count):
    if not rows:
        return False
    df = pd.DataFrame(rows)
    if df.empty:
        return False
    subset = df[(df["setting_id"] == setting) & (df["day"].astype(int) == int(day))]
    return int(subset["gated_policy"].nunique()) >= int(expected_count)


def _case33_tasks(top_days):
    tasks = []
    task_index = 0
    for dcc_max_iters in DCC_MAX_ITERS_VALUES:
        for comm_dropout in COMM_DROPOUT_VALUES:
            sid = setting_id(dcc_max_iters, comm_dropout)
            for rank, day in enumerate(top_days, start=1):
                tasks.append(
                    {
                        "task_index": task_index,
                        "dcc_max_iters": int(dcc_max_iters),
                        "comm_dropout": float(comm_dropout),
                        "setting_id": sid,
                        "screen_rank": int(rank),
                        "day": int(day),
                    }
                )
                task_index += 1
    return tasks


def _filter_case33_tasks(tasks, *, only_setting=None, only_days=None, task_shard_index=None, task_shard_count=None):
    filtered = list(tasks)
    if only_setting:
        wanted = set(only_setting)
        filtered = [task for task in filtered if task["setting_id"] in wanted]
    if only_days:
        wanted_days = {int(day) for day in only_days}
        filtered = [task for task in filtered if int(task["day"]) in wanted_days]
    if task_shard_count is not None:
        if task_shard_count < 1:
            raise ValueError("--task-shard-count must be positive.")
        if task_shard_index is None:
            raise ValueError("--task-shard-index is required when --task-shard-count is set.")
        if task_shard_index < 0 or task_shard_index >= task_shard_count:
            raise ValueError("--task-shard-index must be in [0, --task-shard-count).")
        filtered = [task for task in filtered if task["task_index"] % task_shard_count == task_shard_index]
    return filtered


def run_case33_communication_and_parameter(
    top_k,
    seed,
    max_steps,
    out_dir=None,
    *,
    base_checkpoint_dir=None,
    chunk_root=None,
    only_setting=None,
    only_days=None,
    task_shard_index=None,
    task_shard_count=None,
    max_new_tasks=None,
):
    top_days = load_screen_days(top_k)
    selected_spec = selected_gated_spec()
    param_specs = parameter_specs()
    param_policy_map = {spec["policy"]: spec for spec in param_specs}
    day_rows = []
    parameter_day_rows = []
    if out_dir is not None:
        day_rows, parameter_day_rows = _load_checkpoint_rows(
            out_dir,
            base_checkpoint_dir=base_checkpoint_dir,
            chunk_root=chunk_root,
        )
        if day_rows or parameter_day_rows:
            _progress(
                f"resuming from checkpoint: case33_rows={len(day_rows)}, "
                f"parameter_rows={len(parameter_day_rows)}"
            )

    selected_setting = (SELECTED_DCC_MAX_ITERS, SELECTED_COMM_DROPOUT)
    tasks = _filter_case33_tasks(
        _case33_tasks(top_days),
        only_setting=only_setting,
        only_days=only_days,
        task_shard_index=task_shard_index,
        task_shard_count=task_shard_count,
    )
    task_by_setting = {}
    for task in tasks:
        task_by_setting.setdefault(task["setting_id"], []).append(task)
    new_tasks = 0
    stop_after_limit = False

    for dcc_max_iters in DCC_MAX_ITERS_VALUES:
        for comm_dropout in COMM_DROPOUT_VALUES:
            current_setting = (int(dcc_max_iters), float(comm_dropout))
            sid = setting_id(dcc_max_iters, comm_dropout)
            setting_tasks = task_by_setting.get(sid, [])
            if not setting_tasks:
                continue
            is_selected_setting = current_setting == selected_setting
            specs = [none_spec(), selected_spec]
            if is_selected_setting:
                selected_policy = selected_spec["policy"]
                specs = [none_spec()] + [
                    spec for spec in param_specs if spec["policy"] != selected_policy
                ] + [selected_spec]

            _progress(
                f"case33 top{top_k} setting={setting_id(dcc_max_iters, comm_dropout)} "
                f"tasks={len(setting_tasks)} policies={len(specs)}"
            )

            top_rows_by_policy = {spec["policy"]: [] for spec in specs}
            for task in setting_tasks:
                rank = task["screen_rank"]
                day = task["day"]
                completed_comm = _has_completed_day(
                    day_rows,
                    setting=sid,
                    day=day,
                    controllers=("degraded_dcc", "gated_delta_q"),
                )
                completed_param = (not is_selected_setting) or _has_completed_parameter_day(
                    parameter_day_rows,
                    setting=sid,
                    day=day,
                    expected_count=len(param_specs),
                )
                if completed_comm and completed_param:
                    _progress(
                        f"case33 top{top_k} day rank={rank}/{len(top_days)} day={day} "
                        f"setting={sid} already complete; skipping"
                    )
                    continue
                if max_new_tasks is not None and new_tasks >= int(max_new_tasks):
                    stop_after_limit = True
                    break
                _progress(
                    f"case33 top{top_k} day rank={rank}/{len(top_days)} day={day} "
                    f"setting={setting_id(dcc_max_iters, comm_dropout)}"
                )
                outputs = run_gated_batch_episode(
                    day=day,
                    screen_rank=rank,
                    specs=specs,
                    dcc_max_iters=dcc_max_iters,
                    comm_dropout=comm_dropout,
                    seed=seed,
                    max_steps=max_steps,
                )
                for spec in specs:
                    policy = spec["policy"]
                    _, summary = outputs[policy]
                    top_rows_by_policy[policy].append(summary)

                    if policy == "none":
                        day_rows.append(
                            normalize_day_summary(
                                summary,
                                scenario=CASE33_SCENARIO,
                                scope=CASE33_SCOPE,
                                experiment="communication_sweep",
                                controller="degraded_dcc",
                                dcc_max_iters=dcc_max_iters,
                                comm_dropout=comm_dropout,
                                spec=spec,
                            )
                        )
                    elif policy == selected_spec["policy"]:
                        day_rows.append(
                            normalize_day_summary(
                                summary,
                                scenario=CASE33_SCENARIO,
                                scope=CASE33_SCOPE,
                                experiment="communication_sweep",
                                controller="gated_delta_q",
                                dcc_max_iters=dcc_max_iters,
                                comm_dropout=comm_dropout,
                                spec=spec,
                            )
                        )

                    if is_selected_setting and policy != "none":
                        parameter_day_rows.append(
                            normalize_day_summary(
                                summary,
                                scenario=CASE33_SCENARIO,
                                scope=CASE33_SCOPE,
                                experiment="parameter_sensitivity",
                                controller="gated_delta_q",
                                dcc_max_iters=dcc_max_iters,
                                comm_dropout=comm_dropout,
                                spec=param_policy_map.get(policy, spec),
                            )
                        )
                if out_dir is not None:
                    day_rows = _dedupe_rows(day_rows)
                    parameter_day_rows = _dedupe_rows(parameter_day_rows)
                    _checkpoint_rows(out_dir, day_rows, parameter_day_rows)
                new_tasks += 1
            if out_dir is not None:
                day_rows = _dedupe_rows(day_rows)
                parameter_day_rows = _dedupe_rows(parameter_day_rows)
                _checkpoint_rows(out_dir, day_rows, parameter_day_rows)
            if stop_after_limit:
                _progress(f"stopping after {new_tasks} new case33 task(s)")
                return day_rows, parameter_day_rows, top_days

    return day_rows, parameter_day_rows, top_days


def load_case141_days():
    path = ROOT_DIR / "analysis_outputs" / "case141_feasibility_check" / "case141_zeroq_confirmed_top_days.csv"
    if path.exists():
        df = pd.read_csv(path)
        if "day" in df.columns:
            return df["day"].astype(int).head(3).tolist()
    return [865, 856, 879]


def run_case141_extension(seed, max_steps):
    from run_case141_feasibility import run_dcc_episode, run_gated_episode

    days = load_case141_days()
    day_rows = []
    selected = selected_gated_spec()
    none = none_spec()
    for rank, day in enumerate(days, start=1):
        _progress(f"case141 top3 degraded day rank={rank}/3 day={day}")
        _, degraded_summary = run_dcc_episode(
            day=day,
            screen_rank=rank,
            method="degraded_dcc_iter03_drop0p5",
            dcc_max_iters=SELECTED_DCC_MAX_ITERS,
            comm_dropout=SELECTED_COMM_DROPOUT,
            max_steps=max_steps,
            seed=seed,
        )
        day_rows.append(
            normalize_day_summary(
                degraded_summary,
                scenario=CASE141_SCENARIO,
                scope=CASE141_SCOPE,
                experiment="case141_extension",
                controller="degraded_dcc",
                dcc_max_iters=SELECTED_DCC_MAX_ITERS,
                comm_dropout=SELECTED_COMM_DROPOUT,
                spec=none,
            )
        )

        _progress(f"case141 top3 gated day rank={rank}/3 day={day}")
        _, gated_summary = run_gated_episode(day=day, screen_rank=rank, max_steps=max_steps, seed=seed)
        day_rows.append(
            normalize_day_summary(
                gated_summary,
                scenario=CASE141_SCENARIO,
                scope=CASE141_SCOPE,
                experiment="case141_extension",
                controller="gated_delta_q",
                dcc_max_iters=SELECTED_DCC_MAX_ITERS,
                comm_dropout=SELECTED_COMM_DROPOUT,
                spec=selected,
            )
        )

        _progress(f"case141 top3 full reference day rank={rank}/3 day={day}")
        _, full_summary = run_dcc_episode(
            day=day,
            screen_rank=rank,
            method="full_dcc_iter20_drop0",
            dcc_max_iters=20,
            comm_dropout=0.0,
            max_steps=max_steps,
            seed=seed,
        )
        day_rows.append(
            normalize_day_summary(
                full_summary,
                scenario=CASE141_SCENARIO,
                scope=CASE141_SCOPE,
                experiment="case141_extension",
                controller="full_dcc_reference",
                dcc_max_iters=20,
                comm_dropout=0.0,
                spec=none,
            )
        )
    return day_rows, days


def select_best_parameter(parameter_sweep):
    if parameter_sweep.empty:
        return {}
    candidates = parameter_sweep.copy()
    feasible = candidates[
        (candidates["physical_constraint_violation"] <= 1e-9)
        & (candidates["max_q_cap_violation"] <= 1e-9)
        & (candidates["destroy_sum"] <= 0.0)
    ].copy()
    if feasible.empty:
        feasible = candidates
    safe = feasible[(feasible["high_steps"] == 0) & (feasible["max_v"] <= 1.0505)].copy()
    ranked = safe if not safe.empty else feasible
    ranked = ranked.sort_values(
        [
            "mean_out_pct",
            "high_steps",
            "max_v",
            "low_steps",
            "q_abs",
            "line_loss",
            "curtailment",
            "reward",
        ],
        ascending=[True, True, True, True, True, True, True, False],
    )
    return ranked.iloc[0].to_dict()


def _markdown_table(df, columns, max_rows=None):
    if df is None or df.empty:
        return "_No rows._"
    table = df.loc[:, [col for col in columns if col in df.columns]].copy()
    if max_rows is not None:
        table = table.head(max_rows)
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.to_numpy()]
    return "\n".join([header, divider] + rows)


def build_readme(summary, parameter_sweep, case33_days, case141_days, best_parameter, out_dir):
    out_dir = Path(out_dir)
    expected_case33_groups = len(DCC_MAX_ITERS_VALUES) * len(COMM_DROPOUT_VALUES) * 2
    expected_parameter_groups = len(parameter_specs())
    case33_comm_summary = summary[
        (summary["scenario"] == CASE33_SCENARIO)
        & (summary["experiment"] == "communication_sweep")
    ].copy()
    complete_case33_groups = int((case33_comm_summary["days"].astype(int) >= len(case33_days)).sum())
    complete_parameter_groups = (
        int((parameter_sweep["days"].astype(int) >= len(case33_days)).sum())
        if not parameter_sweep.empty
        else 0
    )
    selected_setting_id = setting_id(SELECTED_DCC_MAX_ITERS, SELECTED_COMM_DROPOUT)
    selected_rows = summary[
        (summary["scenario"] == CASE33_SCENARIO)
        & (summary["experiment"] == "communication_sweep")
        & (summary["setting_id"] == selected_setting_id)
    ].copy()
    full_ref = summary[
        (summary["scenario"] == CASE33_SCENARIO)
        & (summary["experiment"] == "communication_sweep")
        & (summary["controller"] == "degraded_dcc")
        & (summary["dcc_max_iters"] == 20)
        & np.isclose(summary["comm_dropout"], 0.0)
    ].copy()
    if not full_ref.empty:
        full_ref = full_ref.assign(controller="full_dcc_reference")
    display_core = pd.concat([selected_rows, full_ref], ignore_index=True, sort=False)

    degraded = summary[
        (summary["scenario"] == CASE33_SCENARIO)
        & (summary["experiment"] == "communication_sweep")
        & (summary["controller"] == "degraded_dcc")
    ].copy()
    worst = (
        degraded.sort_values(["mean_out_pct", "max_v"], ascending=[False, False]).head(1)
        if not degraded.empty
        else pd.DataFrame()
    )

    by_iter = (
        degraded.groupby("dcc_max_iters", as_index=False)[["mean_out_pct", "high_steps", "max_v", "dcc_converged_ratio"]]
        .mean()
        .sort_values("dcc_max_iters")
        if not degraded.empty
        else pd.DataFrame()
    )
    by_dropout = (
        degraded.groupby("comm_dropout", as_index=False)[["mean_out_pct", "high_steps", "max_v", "dcc_converged_ratio"]]
        .mean()
        .sort_values("comm_dropout")
        if not degraded.empty
        else pd.DataFrame()
    )
    case141 = summary[summary["scenario"] == CASE141_SCENARIO].copy()

    best_text = "No parameter sweep rows were generated."
    if best_parameter:
        best_text = (
            f"`{best_parameter['gated_policy']}` "
            f"(k={best_parameter['gated_k']:.6g}, beta_max={best_parameter['gated_beta_max']:.6g}, "
            f"voltage_margin={best_parameter['gated_voltage_margin']:.6g}) with "
            f"mean_out_pct={best_parameter['mean_out_pct']:.6g}, max_v={best_parameter['max_v']:.6g}, "
            f"high_steps={int(best_parameter['high_steps'])}, low_steps={int(best_parameter['low_steps'])}, "
            f"q_abs={best_parameter['q_abs']:.6g}, line_loss={best_parameter['line_loss']:.6g}."
        )

    is_complete = (
        complete_case33_groups >= expected_case33_groups
        and complete_parameter_groups >= expected_parameter_groups
    )

    conclusion = (
        "在 case33_3min_final 的 top12 高压应力日上，通信受限的 limited-q DCC 在低迭代预算下"
        "出现明显过电压残留；代表性 iters=3、dropout=0.5 工况中，门控 delta-q 补偿在不改变"
        "DCC 有功削减逻辑的条件下显著降低高压越限，并保持物理约束违反为 0。参数敏感性实验表明，"
        "较小且受限的电压比例无功吸收能够稳定修复过电压，过强参数会增加无功和线损成本。需要强调的是，"
        "该补偿层只在高压侧触发，实验中剩余越限主要来自低压步，因此它恢复的是高压安全裕度，"
        "并不解决低压恢复问题，也不替代通信充分时的 full DCC reference。"
    )
    if not is_complete:
        conclusion = (
            "当前输出仍是部分 checkpoint 汇总，case33 通信扫频或参数敏感性尚未覆盖全部 top12 day。"
            "在完整性达到 40/40 个通信组和 36/36 个参数组之前，不应将该段作为论文结论引用。"
        )

    lines = [
        "# Experiment 1 Robustness Sweep",
        "",
        "No reinforcement-learning training was run. This experiment only evaluates deterministic DCC and gated delta-q control.",
        "",
        "## Outputs",
        "",
        "- `summary.csv`: aggregate rows for communication sweep and optional case141 extension.",
        "- `per_day_summary.csv`: per-day rows for all executed methods and parameter settings.",
        "- `parameter_sweep.csv`: case33 top12 gated delta-q parameter sensitivity at `dcc_max_iters=3`, `comm_dropout=0.5`.",
        "",
        "## Setup",
        "",
        f"- Case33 scenario: `{CASE33_SCENARIO}`; top12 days: `{case33_days}`.",
        f"- Communication sweep: dcc_max_iters `{list(DCC_MAX_ITERS_VALUES)}`, comm_dropout `{list(COMM_DROPOUT_VALUES)}`.",
        f"- Selected gated policy for communication sweep: `{selected_gated_spec()['policy']}`.",
        f"- Parameter sweep: k `{list(K_VALUES)}`, beta_max `{list(BETA_MAX_VALUES)}`, voltage_margin `{list(VOLTAGE_MARGIN_VALUES)}`.",
        f"- Case141 extension days: `{case141_days if case141_days else 'not run'}`.",
        "",
        "## Completeness",
        "",
        f"- Case33 communication complete groups: `{complete_case33_groups}/{expected_case33_groups}`.",
        f"- Case33 parameter complete groups: `{complete_parameter_groups}/{expected_parameter_groups}`.",
        "",
        "## Best Gated Parameters",
        "",
        best_text,
        "",
        "## Core Case33 Comparison",
        "",
        _markdown_table(
            display_core,
            [
                "controller",
                "setting_id",
                "days",
                *METRIC_COLUMNS,
                "curtailment_mwh",
                "jain_fairness",
            ],
        ),
        "",
        "## Communication-Limit Impact",
        "",
        "Worst degraded DCC row:",
        "",
        _markdown_table(
            worst,
            [
                "controller",
                "setting_id",
                "dcc_max_iters",
                "comm_dropout",
                "days",
                *METRIC_COLUMNS,
            ],
        ),
        "",
        "Mean degraded-DCC trend by iteration budget:",
        "",
        _markdown_table(by_iter, ["dcc_max_iters", "mean_out_pct", "high_steps", "max_v", "dcc_converged_ratio"]),
        "",
        "Mean degraded-DCC trend by dropout:",
        "",
        _markdown_table(by_dropout, ["comm_dropout", "mean_out_pct", "high_steps", "max_v", "dcc_converged_ratio"]),
        "",
        "## High-Voltage vs Low-Voltage",
        "",
        "The gated layer remains one-sided: it only adds reactive absorption when local voltage is above the upper limit. "
        "Therefore high-voltage steps are the intended target, while low-voltage steps are not directly repaired.",
        "",
        "## Case141 Extension",
        "",
        _markdown_table(
            case141,
            [
                "controller",
                "setting_id",
                "days",
                *METRIC_COLUMNS,
                "curtailment_mwh",
            ],
        ),
        "",
        "## Paper-Ready Conclusion",
        "",
        conclusion,
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return conclusion


def write_platform_plan(out_dir, *, shard_count=24):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slurm_script = [
        "#!/usr/bin/env bash",
        f"#SBATCH --array=0-{int(shard_count) - 1}",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=8G",
        "#SBATCH --time=24:00:00",
        "set -euo pipefail",
        "",
        "# cd /path/to/MAPDN-main",
        "# conda activate mapdn",
        "python run_exp1_robustness_sweep.py \\",
        "  --out-dir analysis_outputs/exp1_robustness_sweep/chunks/shard_${SLURM_ARRAY_TASK_ID} \\",
        "  --base-checkpoint-dir analysis_outputs/exp1_robustness_sweep \\",
        f"  --task-shard-count {int(shard_count)} \\",
        "  --task-shard-index ${SLURM_ARRAY_TASK_ID} \\",
        "  --skip-case141 \\",
        "  --max-steps 480",
        "",
    ]
    powershell_script = [
        f"$ShardCount = {int(shard_count)}",
        "for ($i = 0; $i -lt $ShardCount; $i++) {",
        "  python run_exp1_robustness_sweep.py `",
        "    --out-dir \"analysis_outputs/exp1_robustness_sweep/chunks/shard_$i\" `",
        "    --base-checkpoint-dir \"analysis_outputs/exp1_robustness_sweep\" `",
        "    --task-shard-count $ShardCount `",
        "    --task-shard-index $i `",
        "    --skip-case141 `",
        "    --max-steps 480",
        "}",
        "python run_exp1_robustness_sweep.py `",
        "  --out-dir \"analysis_outputs/exp1_robustness_sweep\" `",
        "  --merge-chunks `",
        "  --max-new-case33-tasks 0 `",
        "  --max-steps 480",
        "",
    ]
    plan = [
        "# CPU Shard Run Plan",
        "",
        "Use this when the full case33 top12 sweep is too long for one laptop process.",
        "Each shard writes its own checkpoint under `chunks/`; the final command merges all shard checkpoints.",
        "",
        "Generated helper files:",
        "",
        "- `run_cpu_array.slurm`",
        "- `run_cpu_shards.ps1`",
        "",
        "## Slurm array template",
        "",
        "```bash",
        *slurm_script,
        "```",
        "",
        "After all array jobs finish:",
        "",
        "```bash",
        "python run_exp1_robustness_sweep.py \\",
        "  --out-dir analysis_outputs/exp1_robustness_sweep \\",
        "  --merge-chunks \\",
        "  --max-new-case33-tasks 0 \\",
        "  --max-steps 480",
        "```",
        "",
        "## Windows sequential fallback",
        "",
        "```powershell",
        *powershell_script,
        "```",
    ]
    (out_dir / "run_cpu_array.slurm").write_text("\n".join(slurm_script), encoding="utf-8")
    (out_dir / "run_cpu_shards.ps1").write_text("\n".join(powershell_script), encoding="utf-8")
    (out_dir / "platform_run_commands.md").write_text("\n".join(plan), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run exp1 robustness sweep for gated delta-q compensation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--base-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--chunk-root", type=Path, default=None)
    parser.add_argument("--merge-chunks", action="store_true")
    parser.add_argument("--only-setting", action="append", default=None)
    parser.add_argument("--only-day", dest="only_days", action="append", type=int, default=None)
    parser.add_argument("--task-shard-index", type=int, default=None)
    parser.add_argument("--task-shard-count", type=int, default=None)
    parser.add_argument("--max-new-case33-tasks", type=int, default=None)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--write-platform-plan", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--platform-shard-count", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--skip-case141", action="store_true")
    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be positive.")
    if args.max_new_case33_tasks is not None and args.max_new_case33_tasks < 0:
        raise ValueError("--max-new-case33-tasks must be non-negative.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.write_platform_plan:
        write_platform_plan(args.out_dir, shard_count=args.platform_shard_count)
    if args.plan_only:
        _progress(f"wrote platform plan to {args.out_dir / 'platform_run_commands.md'}")
        return

    started = time.perf_counter()
    chunk_root = args.chunk_root
    if args.merge_chunks and chunk_root is None:
        chunk_root = args.out_dir / "chunks"

    if args.finalize_only:
        _progress("finalizing from checkpoints only")
        case33_day_rows, parameter_day_rows = _load_checkpoint_rows(
            args.out_dir,
            base_checkpoint_dir=args.base_checkpoint_dir,
            chunk_root=chunk_root if args.merge_chunks else None,
        )
        case33_days = load_screen_days(args.top_k)
        if args.merge_chunks:
            _checkpoint_rows(args.out_dir, case33_day_rows, parameter_day_rows)
    else:
        _progress("starting case33 communication and parameter sweeps")
        case33_day_rows, parameter_day_rows, case33_days = run_case33_communication_and_parameter(
            top_k=args.top_k,
            seed=args.seed,
            max_steps=args.max_steps,
            out_dir=args.out_dir,
            base_checkpoint_dir=args.base_checkpoint_dir,
            chunk_root=chunk_root if args.merge_chunks else None,
            only_setting=args.only_setting,
            only_days=args.only_days,
            task_shard_index=args.task_shard_index,
            task_shard_count=args.task_shard_count,
            max_new_tasks=args.max_new_case33_tasks,
        )
        if args.merge_chunks:
            _checkpoint_rows(args.out_dir, case33_day_rows, parameter_day_rows)

    case141_rows = []
    case141_days = []
    if not args.skip_case141 and not args.finalize_only:
        _progress("starting case141 top3 extension")
        case141_rows, case141_days = run_case141_extension(seed=args.seed, max_steps=args.max_steps)

    per_day = pd.DataFrame(case33_day_rows + parameter_day_rows + case141_rows)
    per_day = per_day.sort_values(
        [
            "scenario",
            "experiment",
            "controller",
            "dcc_max_iters",
            "comm_dropout",
            "gated_policy",
            "screen_rank",
            "day",
        ]
    ).reset_index(drop=True)

    summary_source = pd.DataFrame(case33_day_rows + case141_rows)
    summary = aggregate_day_rows(summary_source.to_dict("records"))
    parameter_sweep = aggregate_day_rows(parameter_day_rows)
    best_parameter = select_best_parameter(parameter_sweep)

    _write_csv(summary, args.out_dir / "summary.csv")
    _write_csv(per_day, args.out_dir / "per_day_summary.csv")
    _write_csv(parameter_sweep, args.out_dir / "parameter_sweep.csv")

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": float(time.perf_counter() - started),
        "case33_days": [int(day) for day in case33_days],
        "case141_days": [int(day) for day in case141_days],
        "case33_day_row_count": int(len(case33_day_rows)),
        "parameter_day_row_count": int(len(parameter_day_rows)),
        "expected_case33_day_rows": int(len(case33_days) * len(DCC_MAX_ITERS_VALUES) * len(COMM_DROPOUT_VALUES) * 2),
        "expected_parameter_day_rows": int(len(case33_days) * len(parameter_specs())),
        "max_steps": int(args.max_steps),
        "seed": int(args.seed),
        "selected_gated_spec": selected_gated_spec(),
        "parameter_grid": {
            "k": list(K_VALUES),
            "beta_max": list(BETA_MAX_VALUES),
            "voltage_margin": list(VOLTAGE_MARGIN_VALUES),
        },
    }
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(metadata), f, indent=2, ensure_ascii=False, allow_nan=False)

    conclusion = build_readme(
        summary=summary,
        parameter_sweep=parameter_sweep,
        case33_days=case33_days,
        case141_days=case141_days,
        best_parameter=best_parameter,
        out_dir=args.out_dir,
    )
    _progress(f"wrote outputs to {args.out_dir}")
    print(
        json.dumps(
            _json_sanitize({"best_parameter": best_parameter, "paper_conclusion": conclusion}),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
