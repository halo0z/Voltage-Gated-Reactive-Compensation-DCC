import argparse
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - handled at runtime in report generation
    plt = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:  # pragma: no cover - training environment supplies torch
    raise RuntimeError("Experiment 2 requires PyTorch. Use the server PyTorch environment.") from exc


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from environments.var_voltage_control.controllers.gated_delta_q_compensation import (  # noqa: E402
    GatedDeltaQCompensator,
)
from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl  # noqa: E402
from run_hybrid_dcc_baseline import (  # noqa: E402
    HOUR,
    INTERVAL,
    MAX_STEPS,
    _write_csv,
    load_screen_days,
    record_step,
    summarize_episode,
)


WINDOWS_OUT_DIR = Path("C:/Users/ASUS/Desktop/论文/初稿/实验2_PI-GNN对比算法")
FALLBACK_OUT_DIR = ROOT_DIR / "analysis_outputs" / "exp2_pignn_baseline_full"
CONFIG_NAME = "limited-q"
PIGNN_STRATEGY = "pignn_residual_baseline"
PIGNN_METHOD = "pignn_residual_baseline_mean3"
GATED_METHOD = "gated_delta_q_voltage_proportional_k1_bmax0p2"
DEGRADED_METHOD = "degraded_dcc_iter03_drop0p5"
FULL_DCC_METHOD = "full_dcc_iter20_drop0"
CASE33_SCENARIO = "case33_3min_final"
CASE141_SCENARIO = "case141_3min_final"
DEFAULT_DCC_MAX_ITERS = 3
DEFAULT_COMM_DROPOUT = 0.5
FULL_DCC_MAX_ITERS = 20
FULL_DCC_DROPOUT = 0.0
DEFAULT_EPOCHS = 400
DEFAULT_MIN_EPOCHS = 300
DEFAULT_PATIENCE = 80
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_CASE33_TRAIN_DAYS = [
    820,
    824,
    828,
    832,
    836,
    844,
    848,
    852,
    858,
    862,
    866,
    870,
    874,
    876,
    884,
    886,
    888,
    890,
    892,
    894,
    896,
    898,
    900,
    902,
    906,
    908,
    910,
    912,
]
DEFAULT_CASE33_VAL_DAYS = [914, 916, 918, 920]
DEFAULT_CASE141_TOP3_DAYS = [865, 856, 879]
FEATURE_EPS = 1.0e-6


@dataclass
class ImitationDataset:
    features: np.ndarray
    target_ratio: np.ndarray
    active_mask: np.ndarray
    feature_names: list
    days: list
    positive_fraction: float
    samples: int


class PIGNNLayer(nn.Module):
    def __init__(self, hidden_dim, dropout=0.0):
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.neigh_linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, h, adj):
        if h.dim() == 2:
            neigh = torch.matmul(adj, h)
        else:
            if adj.dim() == 2:
                neigh = torch.einsum("ij,bjh->bih", adj, h)
            else:
                neigh = torch.bmm(adj, h)
        out = self.self_linear(h) + self.neigh_linear(neigh)
        out = self.norm(out)
        return self.dropout(torch.relu(out))


class PIGNNResidual(nn.Module):
    """Lightweight PyTorch message-passing residual model.

    The network outputs a normalized delta-q ratio in [-1, 1]. Evaluation converts
    it to physical units as delta_q = ratio * q_cap and then projects q_final.
    """

    def __init__(self, input_dim, hidden_dim=64, message_layers=2, dropout=0.05):
        super().__init__()
        self.input = nn.Linear(int(input_dim), int(hidden_dim))
        self.layers = nn.ModuleList(
            [PIGNNLayer(hidden_dim=int(hidden_dim), dropout=dropout) for _ in range(int(message_layers))]
        )
        self.output = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
            nn.Tanh(),
        )

    def forward(self, x, adj):
        h = torch.relu(self.input(x))
        for layer in self.layers:
            h = layer(h, adj)
        return self.output(h).squeeze(-1)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def parse_csv_ints(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def resolve_output_dir(path_arg=None):
    if path_arg:
        return Path(path_arg), False
    if os.name == "nt" or WINDOWS_OUT_DIR.parent.exists():
        return WINDOWS_OUT_DIR, False
    return FALLBACK_OUT_DIR, True


def build_normalized_adjacency(n_agents, graph_type="ring", edges=None):
    n_agents = int(n_agents)
    adjacency = np.eye(n_agents, dtype=np.float32)
    if edges is None:
        if n_agents > 1:
            edges = [(i, i + 1) for i in range(n_agents - 1)]
            if graph_type == "ring" and n_agents > 2:
                edges.append((n_agents - 1, 0))
            elif graph_type != "chain":
                raise ValueError(f"Unsupported graph_type: {graph_type}")
    for i, j in edges:
        i, j = int(i), int(j)
        if i == j:
            continue
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    row_sum = np.maximum(adjacency.sum(axis=1, keepdims=True), 1.0)
    return adjacency / row_sum


def build_feature_matrix(voltage, p_mppt, p_actual, q_dcc, q_cap, active_mask, v_upper=1.05, p_eps=FEATURE_EPS):
    voltage = np.asarray(voltage, dtype=np.float32).reshape(-1)
    p_mppt = np.asarray(p_mppt, dtype=np.float32).reshape(-1)
    p_actual = np.asarray(p_actual, dtype=np.float32).reshape(-1)
    q_dcc = np.asarray(q_dcc, dtype=np.float32).reshape(-1)
    q_cap = np.asarray(q_cap, dtype=np.float32).reshape(-1)
    active_mask = np.asarray(active_mask, dtype=bool).reshape(-1)
    if not (voltage.size == p_mppt.size == p_actual.size == q_dcc.size == q_cap.size == active_mask.size):
        raise ValueError("All per-agent feature inputs must have the same length.")

    p_ratio = np.ones_like(p_mppt, dtype=np.float32)
    active = p_mppt > p_eps
    p_ratio[active] = np.clip(p_actual[active] / np.maximum(p_mppt[active], p_eps), 0.0, 1.5)
    q_utilization = q_dcc / np.maximum(q_cap, p_eps)
    voltage_margin = np.maximum(voltage - float(v_upper), 0.0)
    names = [
        "voltage",
        "voltage_centered",
        "p_mppt",
        "p_actual",
        "p_ratio",
        "q_dcc",
        "q_cap",
        "q_utilization",
        "voltage_violation_margin",
        "active_mask",
    ]
    features = np.stack(
        [
            voltage,
            voltage - 1.0,
            p_mppt,
            p_actual,
            p_ratio,
            q_dcc,
            q_cap,
            q_utilization,
            voltage_margin,
            active_mask.astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    return features, names


def project_delta_q(q_dcc, delta_q, q_cap):
    q_dcc = np.asarray(q_dcc, dtype=np.float64).reshape(-1)
    delta_q = np.asarray(delta_q, dtype=np.float64).reshape(-1)
    q_cap = np.maximum(np.asarray(q_cap, dtype=np.float64).reshape(-1), 0.0)
    q_unclipped = q_dcc + delta_q
    q_final = np.clip(q_unclipped, -q_cap, q_cap)
    q_residual = q_final - q_dcc
    return q_final, q_residual


def load_env_config(scenario, max_steps, env_overrides=None, seed=0):
    with open(ROOT_DIR / "args" / "env_args" / "hybrid_voltage_control.yaml", "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)["env_args"]
    data_path = Path(env_config["data_path"])
    env_config["data_path"] = str(data_path.parent / scenario).replace("\\", "/")
    env_config.update(
        {
            "mode": "distributed",
            "reset_action": False,
            "episode_limit": int(max_steps),
            "seed": int(seed),
            "residual_action_mode": "none",
            "residual_action_weight": 0.0,
        }
    )
    if env_overrides:
        env_config.update(env_overrides)
    return env_config


def make_env_for_scenario(scenario, max_steps, dcc_max_iters, comm_dropout, seed):
    env_config = load_env_config(
        scenario=scenario,
        max_steps=max_steps,
        env_overrides={
            "droop_q_limit_ratio": 0.5,
            "dcc_max_iters": int(dcc_max_iters),
            "dcc_dropout_prob": float(comm_dropout),
        },
        seed=seed,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        env = HybridVoltageControl(env_config)
    return env


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def make_gated_compensator(env):
    return GatedDeltaQCompensator(
        mode="voltage_proportional",
        beta=0.0,
        k=1.0,
        beta_max=0.2,
        voltage_margin=0.05,
        v_upper=env.v_upper,
    )


def collect_imitation_dataset(scenario, days, seed, max_steps, out_dir=None, tag="train"):
    x_rows = []
    y_rows = []
    active_rows = []
    feature_names = None
    positive_count = 0
    total_count = 0
    t0 = time.perf_counter()
    env = make_env_for_scenario(
        scenario=scenario,
        max_steps=max_steps,
        dcc_max_iters=DEFAULT_DCC_MAX_ITERS,
        comm_dropout=DEFAULT_COMM_DROPOUT,
        seed=seed,
    )
    compensator = make_gated_compensator(env)
    for rank, day in enumerate(days, start=1):
        with contextlib.redirect_stdout(io.StringIO()):
            env.manual_reset(day, HOUR, INTERVAL)
        dcc = env.make_default_dcc_controller()
        droop = env.make_default_droop_controller()
        for step in range(int(max_steps)):
            _, done, info = env.run_dcc_baseline_step(
                dcc_controller=dcc,
                droop_controller=droop,
                max_iters=DEFAULT_DCC_MAX_ITERS,
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            if info.get("destroy", 0.0) >= 1.0:
                break
            p_actual = env.p_actual.copy()
            q_dcc = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
            q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
            voltage = env._get_pv_bus_voltage()
            active_mask = env._get_active_mask()
            target = compensator.compute(
                voltage=voltage,
                q_dcc=q_dcc,
                q_physical_cap=q_cap,
                active_mask=active_mask,
            )
            features, feature_names = build_feature_matrix(
                voltage=voltage,
                p_mppt=env.p_mppt.copy(),
                p_actual=p_actual,
                q_dcc=q_dcc,
                q_cap=q_cap,
                active_mask=active_mask,
                v_upper=env.v_upper,
                p_eps=env.p_eps,
            )
            target_ratio = np.clip(target.delta_q / np.maximum(q_cap, FEATURE_EPS), -1.0, 1.0).astype(np.float32)
            x_rows.append(features)
            y_rows.append(target_ratio.astype(np.float32))
            active_rows.append(active_mask.astype(np.float32))
            positive_count += int(np.sum(np.abs(target_ratio) > 1.0e-7))
            total_count += int(target_ratio.size)
            if done:
                break
            if step < int(max_steps) - 1:
                _advance_env(env)

        print(
            f"[{datetime.now().isoformat(timespec='seconds')}] collected {tag} day {day} "
            f"({rank}/{len(days)})",
            flush=True,
        )
    dataset = ImitationDataset(
        features=np.stack(x_rows, axis=0).astype(np.float32),
        target_ratio=np.stack(y_rows, axis=0).astype(np.float32),
        active_mask=np.stack(active_rows, axis=0).astype(np.float32),
        feature_names=feature_names or [],
        days=[int(day) for day in days],
        positive_fraction=float(positive_count / max(total_count, 1)),
        samples=len(x_rows),
    )
    if out_dir is not None:
        dataset_dir = Path(out_dir) / "datasets"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dataset_dir / f"{tag}_dataset_seed{seed}.npz",
            features=dataset.features,
            target_ratio=dataset.target_ratio,
            active_mask=dataset.active_mask,
            feature_names=np.array(dataset.feature_names, dtype=object),
            days=np.array(dataset.days, dtype=int),
            positive_fraction=np.array([dataset.positive_fraction], dtype=float),
            elapsed_sec=np.array([time.perf_counter() - t0], dtype=float),
        )
    return dataset


def fit_feature_scaler(features):
    flat = features.reshape(-1, features.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std[std < 1.0e-6] = 1.0
    return mean, std


def scale_features(features, mean, std):
    return ((features - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)


def weighted_mse_loss(pred, target, active_mask, target_weight=12.0):
    weights = active_mask * (1.0 + float(target_weight) * (torch.abs(target) > 1.0e-7).float())
    loss = (pred - target) ** 2 * weights
    return loss.sum() / torch.clamp(weights.sum(), min=1.0)


def train_one_seed(seed, train_data, val_data, adj, args, out_dir):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    mean, std = fit_feature_scaler(train_data.features)
    x_train = torch.tensor(scale_features(train_data.features, mean, std), dtype=torch.float32)
    y_train = torch.tensor(train_data.target_ratio, dtype=torch.float32)
    a_train = torch.tensor(train_data.active_mask, dtype=torch.float32)
    x_val = torch.tensor(scale_features(val_data.features, mean, std), dtype=torch.float32).to(device)
    y_val = torch.tensor(val_data.target_ratio, dtype=torch.float32).to(device)
    a_val = torch.tensor(val_data.active_mask, dtype=torch.float32).to(device)
    adj_t = torch.tensor(adj, dtype=torch.float32).to(device)

    dataset = TensorDataset(x_train, y_train, a_train)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=True, drop_last=False)
    model = PIGNNResidual(
        input_dim=train_data.features.shape[-1],
        hidden_dim=args.hidden_dim,
        message_layers=args.message_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    rows = []
    ckpt_dir = Path(out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"best_seed{seed}.pt"
    train_start = time.perf_counter()

    for epoch in range(1, int(args.epochs) + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_losses = []
        for xb, yb, ab in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            ab = ab.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, adj_t)
            loss = weighted_mse_loss(pred, yb, ab, target_weight=args.target_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu().item()))
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val, adj_t)
            val_loss = weighted_mse_loss(val_pred, y_val, a_val, target_weight=args.target_weight)
        val_loss_f = float(val_loss.detach().cpu().item())
        train_loss_f = float(np.mean(train_losses)) if train_losses else np.nan
        improved = val_loss_f < best_val - float(args.min_delta)
        if improved:
            best_val = val_loss_f
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_mean": mean,
                    "feature_std": std,
                    "feature_names": train_data.feature_names,
                    "adjacency": adj,
                    "input_dim": int(train_data.features.shape[-1]),
                    "hidden_dim": int(args.hidden_dim),
                    "message_layers": int(args.message_layers),
                    "dropout": float(args.dropout),
                    "seed": int(seed),
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_val),
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
        rows.append(
            {
                "seed": int(seed),
                "epoch": int(epoch),
                "train_loss": train_loss_f,
                "val_loss": val_loss_f,
                "best_val_loss": float(best_val),
                "best_epoch": int(best_epoch),
                "improved": bool(improved),
                "epoch_time_sec": float(time.perf_counter() - epoch_start),
                "device": str(device),
            }
        )
        if epoch % int(args.log_every) == 0 or epoch == 1:
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] seed={seed} epoch={epoch} "
                f"train={train_loss_f:.6g} val={val_loss_f:.6g} best={best_val:.6g}",
                flush=True,
            )
        if epoch >= int(args.min_epochs) and bad_epochs >= int(args.patience):
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] seed={seed} early stop at epoch {epoch}; "
                f"best_epoch={best_epoch}",
                flush=True,
            )
            break
    train_time_sec = float(time.perf_counter() - train_start)
    log_df = pd.DataFrame(rows)
    log_df["train_time_sec_final"] = train_time_sec
    return ckpt_path, log_df, {
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "train_time_sec": train_time_sec,
        "epochs_ran": int(log_df["epoch"].max()),
        "device": str(device),
    }


def load_checkpoint_model(path, no_cuda=False):
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PIGNNResidual(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        message_layers=ckpt["message_layers"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, device


def pignn_delta_q_diagnostics(env, q_before, delta_q, q_final, q_cap, p_actual, ratio, inference_sec):
    q_residual = q_final - q_before
    q_unclipped = q_before + delta_q
    s_violation = np.maximum(p_actual**2 + q_final**2 - env.s_max**2, 0.0)
    q_cap_violation = np.maximum(np.abs(q_final) - q_cap, 0.0)
    return {
        "residual_action_mode": "pignn_delta_q",
        "raw_residual_action_min": float(np.min(ratio)),
        "raw_residual_action_max": float(np.max(ratio)),
        "raw_residual_action_mean": float(np.mean(ratio)),
        "raw_residual_action_abs_mean": float(np.mean(np.abs(ratio))),
        "residual_action_min": float(np.min(ratio)),
        "residual_action_max": float(np.max(ratio)),
        "residual_action_mean": float(np.mean(ratio)),
        "residual_action_abs_mean": float(np.mean(np.abs(ratio))),
        "residual_action_clipped_fraction": 0.0,
        "residual_action_bound_clipped_fraction": 0.0,
        "residual_action_constraint_clipped_fraction": 0.0,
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
        "q_residual_clip_fraction": float(np.mean(np.abs(q_unclipped - q_final) > 1e-12)),
        "max_physical_constraint_violation": float(np.max(s_violation)) if s_violation.size else 0.0,
        "max_q_cap_violation": float(np.max(q_cap_violation)) if q_cap_violation.size else 0.0,
        "max_p_actual_minus_p_mppt": float(np.max(p_actual - env.p_mppt)) if p_actual.size else 0.0,
        "q_before_residual": q_before.copy(),
        "q_after_residual": q_final.copy(),
        "q_residual": q_residual.copy(),
        "q_physical_cap": q_cap.copy(),
        "pignn_inference_time_sec": float(inference_sec),
    }


def apply_pignn_delta_q(env, model, ckpt, device, adj_t):
    p_actual = env.p_actual.copy()
    q_before = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
    voltage = env._get_pv_bus_voltage()
    active_mask = env._get_active_mask()
    features, _ = build_feature_matrix(
        voltage=voltage,
        p_mppt=env.p_mppt.copy(),
        p_actual=p_actual,
        q_dcc=q_before,
        q_cap=q_cap,
        active_mask=active_mask,
        v_upper=env.v_upper,
        p_eps=env.p_eps,
    )
    scaled = (features - ckpt["feature_mean"].reshape(1, -1)) / ckpt["feature_std"].reshape(1, -1)
    x = torch.tensor(scaled, dtype=torch.float32, device=device)
    start = time.perf_counter()
    with torch.no_grad():
        ratio = model(x, adj_t).detach().cpu().numpy().astype(float)
    inference_sec = float(time.perf_counter() - start)
    delta_q = ratio * q_cap
    q_final, _ = project_delta_q(q_before, delta_q, q_cap)
    info = pignn_delta_q_diagnostics(env, q_before, delta_q, q_final, q_cap, p_actual, ratio, inference_sec)

    if np.any(np.abs(q_final - q_before) > 1e-12):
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
    return reward, False, info


def evaluate_pignn_day(scenario, day, screen_rank, seed, checkpoint_path, max_steps, no_cuda=False):
    dfs, summaries = evaluate_pignn_days(
        scenario=scenario,
        days=[day],
        seed=seed,
        checkpoint_path=checkpoint_path,
        max_steps=max_steps,
        no_cuda=no_cuda,
        screen_ranks=[screen_rank],
    )
    return dfs[0], summaries[0]


def evaluate_pignn_days(scenario, days, seed, checkpoint_path, max_steps, no_cuda=False, screen_ranks=None):
    model, ckpt, device = load_checkpoint_model(checkpoint_path, no_cuda=no_cuda)
    env = make_env_for_scenario(
        scenario=scenario,
        max_steps=max_steps,
        dcc_max_iters=DEFAULT_DCC_MAX_ITERS,
        comm_dropout=DEFAULT_COMM_DROPOUT,
        seed=0,
    )
    adj = build_normalized_adjacency(
        env.get_num_of_agents(),
        graph_type=getattr(env.args, "dcc_graph_type", "ring"),
        edges=getattr(env.args, "dcc_edges", None),
    )
    adj_t = torch.tensor(adj, dtype=torch.float32, device=device)
    dfs = []
    summaries = []
    for idx, day in enumerate(days):
        screen_rank = int(screen_ranks[idx] if screen_ranks is not None else idx + 1)
        with contextlib.redirect_stdout(io.StringIO()):
            env.manual_reset(day, HOUR, INTERVAL)
        dcc = env.make_default_dcc_controller()
        droop = env.make_default_droop_controller()
        rows = []
        for step in range(int(max_steps)):
            _, done, base_info = env.run_dcc_baseline_step(
                dcc_controller=dcc,
                droop_controller=droop,
                max_iters=DEFAULT_DCC_MAX_ITERS,
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            base_info = dict(base_info)
            base_info["v_tp"] = dcc.v_tp.copy()
            base_info["control_converged"] = base_info.get("dcc_converged", 0.0)
            if done:
                reward, info = env._calc_reward(base_info)
                info.update(base_info)
            else:
                reward, pignn_done, pignn_info = apply_pignn_delta_q(env, model, ckpt, device, adj_t)
                info = dict(base_info)
                info.update(pignn_info)
                info["v_tp"] = dcc.v_tp.copy()
                info["control_converged"] = base_info.get("dcc_converged", 0.0)
                done = done or pignn_done
            info["screen_rank"] = int(screen_rank)
            row = record_step(env, reward, day, step, info, CONFIG_NAME, PIGNN_STRATEGY)
            row["case"] = scenario
            row["method"] = "pignn_residual_baseline"
            row["seed"] = int(seed)
            row["checkpoint"] = str(checkpoint_path)
            row["pignn_inference_time_sec"] = float(info.get("pignn_inference_time_sec", 0.0))
            rows.append(row)
            if done:
                break
            if step < int(max_steps) - 1:
                _advance_env(env)
        df = pd.DataFrame(rows)
        summary = summarize_episode(df, env, day, screen_rank, CONFIG_NAME, PIGNN_STRATEGY)
        summary.update(
            {
                "case": scenario,
                "method": "pignn_residual_baseline",
                "seed": int(seed),
                "checkpoint": str(checkpoint_path),
                "inference_time_sec_total": float(df["pignn_inference_time_sec"].sum()),
                "inference_time_ms_per_step": float(df["pignn_inference_time_sec"].mean() * 1000.0),
                "destroy_sum": float(df["destroy"].sum()) if "destroy" in df else 0.0,
            }
        )
        dfs.append(df)
        summaries.append(summary)
    return dfs, summaries


def aggregate_scope(summary_rows, case_name, scope, method, seed=None, train_info=None):
    df = pd.DataFrame(summary_rows)
    row = {
        "case": case_name,
        "scope": scope,
        "method": method,
        "seed": "" if seed is None else int(seed),
        "days": int(df["day"].nunique()) if "day" in df else 0,
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "curtailment_mwh": float(df["total_curtailment_mwh"].sum()),
        "reward": float(df["mean_reward"].mean()),
        "dcc_converged_ratio": float(df["dcc_converged_ratio"].mean()),
        "physical_constraint_violation": float(df["max_physical_constraint_violation"].max())
        if "max_physical_constraint_violation" in df
        else 0.0,
        "destroy_sum": float(df["destroy_sum"].sum()) if "destroy_sum" in df else 0.0,
        "inference_time_sec_total": float(df["inference_time_sec_total"].sum())
        if "inference_time_sec_total" in df
        else np.nan,
        "inference_time_ms_per_step": float(df["inference_time_ms_per_step"].mean())
        if "inference_time_ms_per_step" in df
        else np.nan,
    }
    if train_info:
        row.update(train_info)
    return row


def load_case33_reference_rows():
    path = ROOT_DIR / "analysis_outputs" / "case33_final_reference_comparison" / "case33_top12_full_reference_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.rename(columns={"source": "reference_source"})
    df["case"] = CASE33_SCENARIO
    df["scope"] = "top12"
    df["seed"] = ""
    df["curtailment_mwh"] = np.nan
    df["inference_time_sec_total"] = np.nan
    df["inference_time_ms_per_step"] = np.nan
    if "physical_constraint_violation" not in df:
        df["physical_constraint_violation"] = 0.0
    if "destroy_sum" not in df:
        df["destroy_sum"] = 0.0
    return df[
        [
            "case",
            "scope",
            "method",
            "seed",
            "days",
            "mean_out_pct",
            "max_v",
            "high_steps",
            "low_steps",
            "q_abs",
            "line_loss",
            "curtailment",
            "curtailment_mwh",
            "reward",
            "dcc_converged_ratio",
            "physical_constraint_violation",
            "destroy_sum",
            "inference_time_sec_total",
            "inference_time_ms_per_step",
            "reference_source",
        ]
    ]


def load_case141_reference_rows():
    path = ROOT_DIR / "analysis_outputs" / "case141_top3_reference_comparison" / "case141_top3_reference_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path).rename(columns={"case141_method": "method"})
    df["case"] = CASE141_SCENARIO
    df["scope"] = "top3_zero_shot"
    df["seed"] = ""
    df["curtailment_mwh"] = np.nan
    df["inference_time_sec_total"] = np.nan
    df["inference_time_ms_per_step"] = np.nan
    df["reference_source"] = str(path.relative_to(ROOT_DIR))
    return df[
        [
            "case",
            "scope",
            "method",
            "seed",
            "days",
            "mean_out_pct",
            "max_v",
            "high_steps",
            "low_steps",
            "q_abs",
            "line_loss",
            "curtailment",
            "curtailment_mwh",
            "reward",
            "dcc_converged_ratio",
            "physical_constraint_violation",
            "destroy_sum",
            "inference_time_sec_total",
            "inference_time_ms_per_step",
            "reference_source",
        ]
    ]


def load_reference_per_day(case141=False):
    if case141:
        path = ROOT_DIR / "analysis_outputs" / "case141_top3_reference_comparison" / "case141_top3_reference_per_day_summary.csv"
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path).rename(columns={"case141_method": "method"})
        df["case"] = CASE141_SCENARIO
        df["scope"] = "top3_zero_shot"
        return df
    path = ROOT_DIR / "analysis_outputs" / "case33_final_reference_comparison" / "case33_top12_full_reference_per_day_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["case"] = CASE33_SCENARIO
    df["scope"] = "top12"
    return df


def summarize_seed_mean(seed_summary_df, case_name, scope):
    df = seed_summary_df[(seed_summary_df["case"] == case_name) & (seed_summary_df["scope"] == scope)].copy()
    if df.empty:
        return None
    numeric_cols = [
        "days",
        "mean_out_pct",
        "max_v",
        "high_steps",
        "low_steps",
        "q_abs",
        "line_loss",
        "curtailment",
        "curtailment_mwh",
        "reward",
        "dcc_converged_ratio",
        "physical_constraint_violation",
        "destroy_sum",
        "inference_time_sec_total",
        "inference_time_ms_per_step",
        "train_time_sec",
        "best_val_loss",
        "best_epoch",
        "epochs_ran",
    ]
    row = {"case": case_name, "scope": scope, "method": PIGNN_METHOD, "seed": "0,1,2"}
    for col in numeric_cols:
        if col in df:
            row[col] = float(df[col].mean())
            row[f"{col}_std"] = float(df[col].std(ddof=0))
    row["reference_source"] = "computed_by_run_exp2_pignn_residual_baseline.py"
    return row


def select_top_days_case141():
    path = ROOT_DIR / "analysis_outputs" / "case141_top3_reference_comparison" / "case141_zeroq_confirmed_top_days.csv"
    if path.exists():
        df = pd.read_csv(path)
        if "day" in df:
            return df["day"].astype(int).head(3).tolist()
    return DEFAULT_CASE141_TOP3_DAYS


def plot_training_curves(training_log, out_dir):
    if plt is None or training_log.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    for seed, group in training_log.groupby("seed"):
        ax.plot(group["epoch"], group["train_loss"], alpha=0.55, label=f"seed {seed} train")
        ax.plot(group["epoch"], group["val_loss"], linewidth=2.0, label=f"seed {seed} val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted MSE")
    ax.set_title("PI-GNN Imitation Training Curves")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    path = Path(out_dir) / "training_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_case33_comparison(summary_df, out_dir):
    if plt is None or summary_df.empty:
        return None
    df = summary_df[(summary_df["case"] == CASE33_SCENARIO) & (summary_df["scope"] == "top12")].copy()
    order = [DEGRADED_METHOD, GATED_METHOD, "pignn_residual_baseline_mean3", FULL_DCC_METHOD]
    df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)
    df = df.sort_values("method")
    labels = [str(m).replace("_", "\n") for m in df["method"]]
    metrics = [
        ("mean_out_pct", "Mean Out-of-Band (%)", 100.0),
        ("max_v", "Max Voltage (p.u.)", 1.0),
        ("q_abs", "Mean |Q|", 1.0),
        ("reward", "Reward", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (col, title, scale) in zip(axes.ravel(), metrics):
        values = pd.to_numeric(df[col], errors="coerce") * scale
        ax.bar(np.arange(len(df)), values, color=["#7f8c8d", "#2c7fb8", "#d95f02", "#31a354"][: len(df)])
        ax.set_title(title)
        ax.set_xticks(np.arange(len(df)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Case33 Top12 Method Comparison")
    fig.tight_layout()
    path = Path(out_dir) / "case33_top12_method_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _fmt(value, digits=6):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}g}"


def conclusion_text(summary_df):
    case33 = summary_df[(summary_df["case"] == CASE33_SCENARIO) & (summary_df["scope"] == "top12")]
    gated = case33[case33["method"] == GATED_METHOD]
    pignn = case33[case33["method"] == PIGNN_METHOD]
    if gated.empty or pignn.empty:
        return {
            "is_better": False,
            "brief": "PI-GNN 与 gated delta-q 的直接比较数据不完整。",
            "paper_decision": "不建议写入主文；保留为补充实验或待复现实验。",
        }
    gated_row = gated.iloc[0]
    pignn_row = pignn.iloc[0]
    is_better = (
        float(pignn_row["mean_out_pct"]) < float(gated_row["mean_out_pct"])
        and float(pignn_row["max_v"]) <= float(gated_row["max_v"]) + 1.0e-6
    )
    if is_better:
        brief = (
            "PI-GNN 在 case33 top12 上的越限率和最大电压均优于 gated delta-q，"
            "但仍需结合 q_abs、line_loss 和 case141 零样本结果判断是否替代主方法。"
        )
        decision = "可以考虑进入主文，但应作为学习型对比而非替换 gated delta-q 的唯一证据。"
    else:
        brief = (
            "PI-GNN 没有优于 gated delta-q。"
            f"PI-GNN mean_out_pct={_fmt(pignn_row['mean_out_pct'])}, max_v={_fmt(pignn_row['max_v'])}; "
            f"gated delta-q mean_out_pct={_fmt(gated_row['mean_out_pct'])}, max_v={_fmt(gated_row['max_v'])}。"
        )
        decision = "不建议写进论文主文作为正结果；适合放在附录或消融部分，作为学习型 residual baseline 的负结果。"
    return {"is_better": bool(is_better), "brief": brief, "paper_decision": decision}


def write_readme(out_dir, summary_df, seed_summary, train_days, val_days, test_days, case141_days, conclusion):
    case33 = summary_df[(summary_df["case"] == CASE33_SCENARIO) & (summary_df["scope"] == "top12")]
    lines = [
        "# 实验2：PI-GNN Residual Baseline",
        "",
        "本目录是独立实验输出，不修改原初稿文件。",
        "",
        "## 实验目的",
        "",
        "将 PI-GNN 作为 gated delta-q 的学习型 residual baseline。控制律为：",
        "",
        "`q_final = clip(q_DCC + Δq_GNN, -q_cap, q_cap)`",
        "",
        "## 数据划分",
        "",
        f"- 训练集 case33 days: `{train_days}`",
        f"- 验证集 case33 days: `{val_days}`",
        f"- 测试集 case33 top12 days: `{test_days}`",
        f"- case141 top3 zero-shot days: `{case141_days if case141_days else 'not run'}`",
        "",
        "训练标签来自 gated delta-q 的 `voltage_proportional_k1_bmax0p2` 策略，PI-GNN 不替代主方法，只作为对比算法。",
        "",
        "## case33 top12 汇总",
        "",
        case33.to_markdown(index=False) if not case33.empty else "_No case33 summary rows._",
        "",
        "## 结论",
        "",
        f"- {conclusion['brief']}",
        f"- {conclusion['paper_decision']}",
        "",
        "## 输出文件",
        "",
        "- `summary.csv`：方法级汇总。",
        "- `per_day_summary.csv`：逐日结果。",
        "- `seed_summary.csv`：PI-GNN 三个随机种子的训练与测试结果。",
        "- `training_log.csv`：训练/验证曲线数据。",
        "- `training_curves.png`：训练曲线。",
        "- `case33_top12_method_comparison.png`：case33 top12 方法对比柱状图。",
        "- `实验2_PI-GNN对比算法_结果分析.docx`：中文结果分析文档。",
    ]
    (Path(out_dir) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_dataframe_table(document, df, columns, max_rows=12):
    table_df = df.loc[:, [c for c in columns if c in df.columns]].head(max_rows).copy()
    table = document.add_table(rows=1, cols=len(table_df.columns))
    table.style = "Table Grid"
    for idx, col in enumerate(table_df.columns):
        table.rows[0].cells[idx].text = str(col)
    for _, row in table_df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(table_df.columns):
            value = row[col]
            cells[idx].text = _fmt(value) if isinstance(value, (float, np.floating)) else str(value)


def write_docx_report(out_dir, summary_df, seed_summary, train_days, val_days, test_days, case141_days, conclusion):
    try:
        from docx import Document
        from docx.shared import Inches
    except Exception as exc:
        (Path(out_dir) / "实验2_PI-GNN对比算法_结果分析.docx.error.txt").write_text(str(exc), encoding="utf-8")
        return None

    doc = Document()
    doc.add_heading("实验2：PI-GNN 对比算法结果分析", level=0)
    doc.add_heading("1. 实验目的", level=1)
    doc.add_paragraph(
        "本实验将 PI-GNN 作为 gated delta-q 的 residual baseline，而不是替换主方法。"
        "目标是检验一个轻量 message-passing GNN 是否能够通过模仿 gated delta-q 学到可泛化的 Δq 补偿。"
    )
    doc.add_heading("2. 方法说明", level=1)
    doc.add_paragraph("PI-GNN 的控制律为 q_final = clip(q_DCC + Δq_GNN, -q_cap, q_cap)。")
    doc.add_paragraph(
        "训练标签来自 deterministic gated delta-q 策略 voltage_proportional_k1_bmax0p2。"
        "训练阶段拟合归一化 residual Δq/q_cap，评估阶段再恢复为物理单位。"
    )
    doc.add_heading("3. 网络结构与物理约束", level=1)
    doc.add_paragraph(
        "输入特征包括本地电压、p_mppt、p_actual、q_DCC、q_cap、高电压越限 margin、active_mask，"
        "并通过 DCC 通信图的归一化邻接矩阵进行 message passing。输出经过 tanh 限幅后乘以 q_cap，"
        "最终统一做容量投影，因此 physical_constraint_violation 应为 0。"
    )
    doc.add_heading("4. 训练设置", level=1)
    doc.add_paragraph(f"训练 seeds: {DEFAULT_SEEDS}。默认 epochs: {DEFAULT_EPOCHS}，最小 early-stop epoch: {DEFAULT_MIN_EPOCHS}。")
    doc.add_paragraph(f"训练 days: {train_days}")
    doc.add_paragraph(f"验证 days: {val_days}")
    doc.add_paragraph(f"case33 测试 top12 days: {test_days}")
    doc.add_heading("5. case33 top12 结果", level=1)
    case33 = summary_df[(summary_df["case"] == CASE33_SCENARIO) & (summary_df["scope"] == "top12")]
    add_dataframe_table(
        doc,
        case33,
        [
            "method",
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
            "destroy_sum",
        ],
    )
    png = Path(out_dir) / "case33_top12_method_comparison.png"
    if png.exists():
        doc.add_picture(str(png), width=Inches(6.5))
    doc.add_heading("6. case141 top3 结果", level=1)
    case141 = summary_df[(summary_df["case"] == CASE141_SCENARIO)]
    if case141.empty:
        doc.add_paragraph("本次未运行 case141 top3 零样本测试。")
    else:
        doc.add_paragraph(f"case141 zero-shot days: {case141_days}")
        add_dataframe_table(
            doc,
            case141,
            [
                "method",
                "mean_out_pct",
                "max_v",
                "high_steps",
                "low_steps",
                "q_abs",
                "line_loss",
                "curtailment",
                "reward",
                "physical_constraint_violation",
                "destroy_sum",
            ],
        )
    doc.add_heading("7. 与 gated delta-q 和 full DCC 的对比", level=1)
    doc.add_paragraph(conclusion["brief"])
    doc.add_paragraph(
        "full DCC 仍作为充足迭代通信条件下的 upper reference；gated delta-q 是低迭代 degraded DCC 下的主正结果。"
        "PI-GNN 仅用于回答学习型 residual 是否能超过该确定性安全滤波器。"
    )
    doc.add_heading("8. 是否值得写进论文主文", level=1)
    doc.add_paragraph(conclusion["paper_decision"])
    doc.add_heading("9. 可直接插入初稿的中文段落", level=1)
    if conclusion["is_better"]:
        paragraph = (
            "作为额外的学习型对比，我们实现了一个轻量 PI-GNN residual baseline。该模型以 degraded DCC 后的本地电压、"
            "有功出力、无功基值、无功能力边界和通信邻接图为输入，输出受容量约束的 Δq 补偿。实验显示，PI-GNN 在 case33 "
            "top12 压力日上能够达到或超过确定性 gated delta-q 的电压控制效果，但其结论仍应与 case141 零样本结果和无功/线损代价共同解读。"
        )
    else:
        paragraph = (
            "作为额外的学习型对比，我们实现了一个轻量 PI-GNN residual baseline，并使用 gated delta-q 的 Δq 作为 imitation target。"
            "该模型满足 q_final = clip(q_DCC + Δq_GNN, -q_cap, q_cap) 的物理投影约束。实验结果表明，PI-GNN 未能优于确定性 "
            "gated delta-q；因此本文不将其作为主方法，而将其作为负结果说明：在当前 degraded DCC 设置下，简单、可解释且受物理约束的 "
            "gated delta-q 比学习型 residual baseline 更稳健。"
        )
    doc.add_paragraph(paragraph)
    doc.add_heading("10. 不足与后续实验建议", level=1)
    doc.add_paragraph(
        "PI-GNN 使用 imitation learning，性能上限受 gated target 影响；训练样本仍集中在 case33 高光伏季节，"
        "对 case141 的泛化仅能作为 zero-shot 参考。后续可尝试加入多场景训练、按电气距离构图、对低电压样本单独建模，"
        "以及将 imitation loss 与电压/线损物理损失联合优化。"
    )
    curve = Path(out_dir) / "training_curves.png"
    if curve.exists():
        doc.add_picture(str(curve), width=Inches(6.5))
    path = Path(out_dir) / "实验2_PI-GNN对比算法_结果分析.docx"
    doc.save(path)
    return path


def build_export_folder(out_dir):
    out_dir = Path(out_dir)
    export_dir = out_dir / "export_exp2"
    export_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "summary.csv",
        "per_day_summary.csv",
        "seed_summary.csv",
        "training_log.csv",
        "README.md",
        "training_curves.png",
        "case33_top12_method_comparison.png",
        "实验2_PI-GNN对比算法_结果分析.docx",
    ]
    manifest = []
    for name in files:
        src = out_dir / name
        if src.exists():
            dst = export_dir / name
            shutil.copy2(src, dst)
            manifest.append({"file": name, "exists": True, "bytes": src.stat().st_size})
        else:
            manifest.append({"file": name, "exists": False, "bytes": 0})
    pd.DataFrame(manifest).to_csv(export_dir / "manifest.csv", index=False)
    (export_dir / "README_EXPORT.md").write_text(
        "将本文件夹内的全部文件下载到 Windows 目录："
        "C:\\Users\\ASUS\\Desktop\\论文\\初稿\\实验2_PI-GNN对比算法。\n",
        encoding="utf-8",
    )
    return export_dir


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: PI-GNN residual baseline for MAPDN gated delta-q.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--min-epochs", type=int, default=DEFAULT_MIN_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=1.0e-8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--train-days", default="")
    parser.add_argument("--val-days", default="")
    parser.add_argument("--run-case141", action="store_true")
    parser.add_argument("--skip-case141", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--message-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--target-weight", type=float, default=12.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--reuse-dataset", action="store_true")
    args = parser.parse_args()

    out_dir, needs_export_note = resolve_output_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    seeds = parse_csv_ints(args.seeds) or DEFAULT_SEEDS
    top12_days = load_screen_days(12)
    train_days = parse_csv_ints(args.train_days) or DEFAULT_CASE33_TRAIN_DAYS
    val_days = parse_csv_ints(args.val_days) or DEFAULT_CASE33_VAL_DAYS
    top12_set = set(int(day) for day in top12_days)
    train_days = [int(day) for day in train_days if int(day) not in top12_set]
    val_days = [int(day) for day in val_days if int(day) not in top12_set and int(day) not in set(train_days)]
    if not train_days or not val_days:
        raise ValueError("Non-overlapping train and validation days are required.")
    run_case141 = bool(args.run_case141 and not args.skip_case141)
    case141_days = select_top_days_case141() if run_case141 else []

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(out_dir),
        "seeds": seeds,
        "epochs": int(args.epochs),
        "min_epochs": int(args.min_epochs),
        "patience": int(args.patience),
        "case33_train_days": train_days,
        "case33_val_days": val_days,
        "case33_test_top12_days": top12_days,
        "case141_top3_days": case141_days,
        "formula": "q_final = clip(q_DCC + delta_q_GNN, -q_cap, q_cap)",
        "target": "gated delta-q voltage_proportional_k1_bmax0p2 imitation target",
        "fallback_export_folder_required": bool(needs_export_note),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{datetime.now().isoformat(timespec='seconds')}] output_dir={out_dir}", flush=True)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] collecting imitation datasets", flush=True)
    train_data = collect_imitation_dataset(
        CASE33_SCENARIO,
        train_days,
        seed=0,
        max_steps=args.max_steps,
        out_dir=out_dir,
        tag="case33_train",
    )
    val_data = collect_imitation_dataset(
        CASE33_SCENARIO,
        val_days,
        seed=0,
        max_steps=args.max_steps,
        out_dir=out_dir,
        tag="case33_val",
    )
    adj = build_normalized_adjacency(n_agents=train_data.features.shape[1], graph_type="ring", edges=None)

    all_training_logs = []
    seed_train_infos = {}
    checkpoint_paths = {}
    for seed in seeds:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] training seed={seed}", flush=True)
        ckpt_path, train_log, train_info = train_one_seed(seed, train_data, val_data, adj, args, out_dir)
        all_training_logs.append(train_log)
        seed_train_infos[int(seed)] = train_info
        checkpoint_paths[int(seed)] = ckpt_path
    training_log = pd.concat(all_training_logs, ignore_index=True)
    _write_csv(training_log, out_dir / "training_log.csv")

    per_day_rows = []
    timeseries_frames = []
    seed_summary_rows = []
    for seed in seeds:
        ckpt_path = checkpoint_paths[int(seed)]
        print(f"[{datetime.now().isoformat(timespec='seconds')}] evaluating case33 top12 seed={seed}", flush=True)
        case33_dfs, case33_rows = evaluate_pignn_days(
            scenario=CASE33_SCENARIO,
            days=top12_days,
            seed=seed,
            checkpoint_path=ckpt_path,
            max_steps=args.max_steps,
            no_cuda=args.no_cuda,
            screen_ranks=list(range(1, len(top12_days) + 1)),
        )
        for df, summary in zip(case33_dfs, case33_rows):
            per_day_rows.append(summary)
            timeseries_frames.append(df.assign(scope="top12"))
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] case33 seed={seed} day={summary['day']} "
                f"mean_out={summary['mean_out_pct']:.6g} max_v={summary['max_v']:.6g}",
                flush=True,
            )
        seed_summary_rows.append(
            aggregate_scope(
                case33_rows,
                CASE33_SCENARIO,
                "top12",
                "pignn_residual_baseline",
                seed=seed,
                train_info=seed_train_infos[int(seed)],
            )
        )
        if run_case141:
            print(f"[{datetime.now().isoformat(timespec='seconds')}] evaluating case141 top3 seed={seed}", flush=True)
            case141_dfs, case141_rows = evaluate_pignn_days(
                scenario=CASE141_SCENARIO,
                days=case141_days,
                seed=seed,
                checkpoint_path=ckpt_path,
                max_steps=args.max_steps,
                no_cuda=args.no_cuda,
                screen_ranks=list(range(1, len(case141_days) + 1)),
            )
            for df, summary in zip(case141_dfs, case141_rows):
                per_day_rows.append(summary)
                timeseries_frames.append(df.assign(scope="top3_zero_shot"))
                print(
                    f"[{datetime.now().isoformat(timespec='seconds')}] case141 seed={seed} day={summary['day']} "
                    f"mean_out={summary['mean_out_pct']:.6g} max_v={summary['max_v']:.6g}",
                    flush=True,
                )
            seed_summary_rows.append(
                aggregate_scope(
                    case141_rows,
                    CASE141_SCENARIO,
                    "top3_zero_shot",
                    "pignn_residual_baseline",
                    seed=seed,
                    train_info=seed_train_infos[int(seed)],
                )
            )

    seed_summary = pd.DataFrame(seed_summary_rows)
    _write_csv(seed_summary, out_dir / "seed_summary.csv")

    pignn_summary_rows = []
    case33_mean = summarize_seed_mean(seed_summary, CASE33_SCENARIO, "top12")
    if case33_mean:
        pignn_summary_rows.append(case33_mean)
    if run_case141:
        case141_mean = summarize_seed_mean(seed_summary, CASE141_SCENARIO, "top3_zero_shot")
        if case141_mean:
            pignn_summary_rows.append(case141_mean)
    pignn_summary = pd.DataFrame(pignn_summary_rows)

    reference_rows = [load_case33_reference_rows()]
    if run_case141:
        reference_rows.append(load_case141_reference_rows())
    summary_parts = [df for df in reference_rows if df is not None and not df.empty]
    summary_parts.append(pignn_summary)
    summary_df = pd.concat(summary_parts, ignore_index=True, sort=False)
    _write_csv(summary_df, out_dir / "summary.csv")

    ref_per_day = [load_reference_per_day(case141=False)]
    if run_case141:
        ref_per_day.append(load_reference_per_day(case141=True))
    per_day_df = pd.concat(
        [df for df in ref_per_day if df is not None and not df.empty] + [pd.DataFrame(per_day_rows)],
        ignore_index=True,
        sort=False,
    )
    _write_csv(per_day_df, out_dir / "per_day_summary.csv")
    if timeseries_frames:
        _write_csv(pd.concat(timeseries_frames, ignore_index=True), out_dir / "pignn_timeseries.csv")

    plot_training_curves(training_log, out_dir)
    plot_case33_comparison(summary_df, out_dir)
    conclusion = conclusion_text(summary_df)
    write_readme(out_dir, summary_df, seed_summary, train_days, val_days, top12_days, case141_days, conclusion)
    write_docx_report(out_dir, summary_df, seed_summary, train_days, val_days, top12_days, case141_days, conclusion)
    export_dir = build_export_folder(out_dir)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] export_dir={export_dir}", flush=True)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] conclusion={conclusion['brief']}", flush=True)


if __name__ == "__main__":
    main()
