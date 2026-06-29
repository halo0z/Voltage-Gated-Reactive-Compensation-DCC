# -*- coding: utf-8 -*-
import argparse
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - report generation can continue without plots
    plt = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - local Windows env may not have torch
    torch = None
    nn = object
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

WINDOWS_OUT_DIR = Path("C:/Users/ASUS/Desktop/论文/初稿/实验3_PI-GNN安全投影主方法")
FALLBACK_OUT_DIR = ROOT_DIR / "analysis_outputs" / "exp3_pignn_safety_projection_full"
CASE33_SCENARIO = "case33_3min_final"
CASE141_SCENARIO = "case141_3min_final"
CONFIG_NAME = "limited-q"
PIGNN_STRATEGY = "pignn_safety_projection"
PIGNN_METHOD = "pignn_physics_safety_projection"
GATED_METHOD = "gated_delta_q_voltage_proportional_k1_bmax0p2"
DEGRADED_METHOD = "degraded_dcc_iter03_drop0p5"
FULL_DCC_METHOD = "full_dcc_iter20_drop0"
EXP2_METHOD = "pignn_imitation_baseline_exp2"
DEFAULT_DCC_MAX_ITERS = 3
DEFAULT_COMM_DROPOUT = 0.5
FULL_DCC_MAX_ITERS = 20
FULL_DCC_DROPOUT = 0.0
DEFAULT_EPOCHS = 500
DEFAULT_MIN_EPOCHS = 500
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
DEFAULT_LOSS_WEIGHTS = {
    "imitation": 1.0,
    "voltage": 2.0,
    "capacity": 2.0,
    "smoothness": 0.05,
    "l2": 1.0e-6,
}
METHOD_BY_ABLATION = {
    "imitation_only": "pignn_imitation_only_no_projection",
    "imitation_projection": "pignn_imitation_projection",
    "physics_no_projection": "pignn_physics_no_projection",
    "full_physics_projection": PIGNN_METHOD,
}
ABLATION_CONFIGS = {
    "imitation_only": {
        "use_physics_loss": False,
        "use_projection": False,
        "loss_weights": {"imitation": 1.0, "voltage": 0.0, "capacity": 0.0, "smoothness": 0.0, "l2": 1.0e-6},
    },
    "imitation_projection": {
        "use_physics_loss": False,
        "use_projection": True,
        "loss_weights": {"imitation": 1.0, "voltage": 0.0, "capacity": 0.0, "smoothness": 0.0, "l2": 1.0e-6},
    },
    "physics_no_projection": {
        "use_physics_loss": True,
        "use_projection": False,
        "loss_weights": dict(DEFAULT_LOSS_WEIGHTS),
    },
    "full_physics_projection": {
        "use_physics_loss": True,
        "use_projection": True,
        "loss_weights": dict(DEFAULT_LOSS_WEIGHTS),
    },
}


@dataclass
class ProjectionResult:
    q_pre: np.ndarray
    q_final: np.ndarray
    q_residual: np.ndarray
    q_clip_fraction: float
    max_q_cap_violation_pre: float
    max_q_cap_violation_final: float


@dataclass
class ImitationDataset:
    features: np.ndarray
    target_delta_ratio: np.ndarray
    active_mask: np.ndarray
    q_base: np.ndarray
    q_cap: np.ndarray
    voltage: np.ndarray
    prev_delta_ratio: np.ndarray
    feature_names: list
    days: list
    positive_fraction: float
    samples: int


class PIGNNLayer(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, hidden_dim, dropout=0.0):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for PIGNNLayer.")
        super().__init__()
        self.self_linear = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.neigh_linear = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, h, adj):
        if h.dim() == 2:
            neigh = torch.matmul(adj, h)
        elif adj.dim() == 2:
            neigh = torch.einsum("ij,bjh->bih", adj, h)
        else:
            neigh = torch.bmm(adj, h)
        out = self.self_linear(h) + self.neigh_linear(neigh)
        return self.dropout(torch.relu(self.norm(out)))


class PIGNNSafetyProjection(nn.Module if TORCH_AVAILABLE else object):
    """Lightweight PI-GNN residual model.

    The model outputs normalized delta-q ratios in [-1, 1]. Evaluation converts
    ratio to Mvar by delta_q = ratio * q_cap and then applies safety projection.
    """

    def __init__(self, input_dim, hidden_dim=64, message_layers=2, dropout=0.05):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for PIGNNSafetyProjection.")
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


def require_torch():
    if not TORCH_AVAILABLE:
        raise RuntimeError("Experiment 3 requires PyTorch. Run training on the GPU server environment.")


def import_mapdn_runtime():
    from environments.var_voltage_control.controllers.gated_delta_q_compensation import GatedDeltaQCompensator
    from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
    from run_hybrid_dcc_baseline import HOUR, INTERVAL, MAX_STEPS, _write_csv, load_screen_days, record_step, summarize_episode

    return SimpleNamespace(
        GatedDeltaQCompensator=GatedDeltaQCompensator,
        HybridVoltageControl=HybridVoltageControl,
        HOUR=HOUR,
        INTERVAL=INTERVAL,
        MAX_STEPS=MAX_STEPS,
        _write_csv=_write_csv,
        load_screen_days=load_screen_days,
        record_step=record_step,
        summarize_episode=summarize_episode,
    )


def parse_csv_ints(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_csv_strings(value):
    if value is None or str(value).strip() == "":
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def resolve_output_dir(path_arg=None):
    if path_arg:
        return Path(path_arg), False
    if os.name == "nt" or WINDOWS_OUT_DIR.parent.exists():
        return WINDOWS_OUT_DIR, False
    return FALLBACK_OUT_DIR, True


def ensure_data_available():
    data_root = ROOT_DIR / "environments" / "var_voltage_control" / "data"
    required = [data_root / CASE33_SCENARIO, data_root / CASE141_SCENARIO]
    if all(path.exists() for path in required):
        return {"data_root": str(data_root), "extracted_from_zip": False}

    zip_path = ROOT_DIR / "voltage_control_data.zip"
    if not zip_path.exists():
        missing = [str(path) for path in required if not path.exists()]
        raise FileNotFoundError(f"Missing voltage-control data directories and no voltage_control_data.zip: {missing}")

    data_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            if not member.filename.startswith("voltage_control_data/"):
                continue
            relative = Path(member.filename).relative_to("voltage_control_data")
            if not relative.parts:
                continue
            target = data_root / relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    return {"data_root": str(data_root), "extracted_from_zip": True}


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


def build_feature_matrix(
    voltage,
    p_mppt,
    p_actual,
    q_base,
    q_cap,
    active_mask,
    dcc_iters,
    comm_dropout,
    v_lower=0.95,
    v_upper=1.05,
    max_dcc_iters_norm=20,
    p_eps=FEATURE_EPS,
):
    voltage = np.asarray(voltage, dtype=np.float32).reshape(-1)
    p_mppt = np.asarray(p_mppt, dtype=np.float32).reshape(-1)
    p_actual = np.asarray(p_actual, dtype=np.float32).reshape(-1)
    q_base = np.asarray(q_base, dtype=np.float32).reshape(-1)
    q_cap = np.asarray(q_cap, dtype=np.float32).reshape(-1)
    active_mask = np.asarray(active_mask, dtype=bool).reshape(-1)
    if not (voltage.size == p_mppt.size == p_actual.size == q_base.size == q_cap.size == active_mask.size):
        raise ValueError("All per-agent feature inputs must have the same length.")

    p_ratio = np.ones_like(p_mppt, dtype=np.float32)
    active = p_mppt > p_eps
    p_ratio[active] = np.clip(p_actual[active] / np.maximum(p_mppt[active], p_eps), 0.0, 1.5)
    q_utilization = q_base / np.maximum(q_cap, p_eps)
    over_margin = np.maximum(voltage - float(v_upper), 0.0)
    under_margin = np.maximum(float(v_lower) - voltage, 0.0)
    dcc_iters_norm = np.full_like(voltage, float(dcc_iters) / max(float(max_dcc_iters_norm), 1.0), dtype=np.float32)
    dropout = np.full_like(voltage, float(comm_dropout), dtype=np.float32)
    names = [
        "voltage",
        "voltage_centered",
        "over_voltage_margin",
        "under_voltage_margin",
        "p_mppt",
        "p_actual",
        "p_ratio",
        "q_base",
        "q_cap",
        "q_utilization",
        "dcc_iters_norm",
        "comm_dropout",
        "active_mask",
        "over_voltage_flag",
        "under_voltage_flag",
    ]
    features = np.stack(
        [
            voltage,
            voltage - 1.0,
            over_margin,
            under_margin,
            p_mppt,
            p_actual,
            p_ratio,
            q_base,
            q_cap,
            q_utilization,
            dcc_iters_norm,
            dropout,
            active_mask.astype(np.float32),
            (over_margin > 0.0).astype(np.float32),
            (under_margin > 0.0).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    return features, names


def project_delta_q(q_base, delta_q, q_cap, use_projection=True):
    q_base = np.asarray(q_base, dtype=np.float64).reshape(-1)
    delta_q = np.asarray(delta_q, dtype=np.float64).reshape(-1)
    q_cap = np.maximum(np.asarray(q_cap, dtype=np.float64).reshape(-1), 0.0)
    if not (q_base.size == delta_q.size == q_cap.size):
        raise ValueError("q_base, delta_q, and q_cap must have the same length.")
    q_pre = q_base + delta_q
    q_final = np.clip(q_pre, -q_cap, q_cap) if use_projection else q_pre.copy()
    q_residual = q_final - q_base
    violation_pre = np.maximum(np.abs(q_pre) - q_cap, 0.0)
    violation_final = np.maximum(np.abs(q_final) - q_cap, 0.0)
    return ProjectionResult(
        q_pre=q_pre,
        q_final=q_final,
        q_residual=q_residual,
        q_clip_fraction=float(np.mean(np.abs(q_pre - q_final) > 1.0e-12)),
        max_q_cap_violation_pre=float(np.max(violation_pre)) if violation_pre.size else 0.0,
        max_q_cap_violation_final=float(np.max(violation_final)) if violation_final.size else 0.0,
    )


def _weighted_mean(values, weights):
    denom = torch.clamp(weights.sum(), min=1.0)
    return (values * weights).sum() / denom


def compute_physics_losses(
    pred_delta_ratio,
    target_delta_ratio,
    active_mask,
    q_base,
    q_cap,
    voltage,
    prev_delta_ratio=None,
    model=None,
    weights=None,
    v_lower=0.95,
    v_upper=1.05,
    voltage_q_sensitivity=0.08,
):
    require_torch()
    weights = {**DEFAULT_LOSS_WEIGHTS, **(weights or {})}
    active_mask = active_mask.float()
    target_weight = active_mask * (1.0 + 12.0 * (torch.abs(target_delta_ratio) > 1.0e-7).float())
    imitation_loss = _weighted_mean((pred_delta_ratio - target_delta_ratio) ** 2, target_weight)

    delta_q = pred_delta_ratio * q_cap
    q_pre = q_base + delta_q
    capacity_loss = _weighted_mean(torch.relu(torch.abs(q_pre) - torch.clamp(q_cap, min=0.0)) ** 2, active_mask)

    voltage_proxy = voltage + float(voltage_q_sensitivity) * delta_q
    over = torch.relu(voltage_proxy - float(v_upper))
    under = torch.relu(float(v_lower) - voltage_proxy)
    voltage_loss = _weighted_mean(over**2 + under**2, active_mask)

    if prev_delta_ratio is None:
        smoothness_loss = torch.zeros((), dtype=pred_delta_ratio.dtype, device=pred_delta_ratio.device)
    else:
        smoothness_loss = _weighted_mean((pred_delta_ratio - prev_delta_ratio) ** 2, active_mask)

    l2_loss = torch.zeros((), dtype=pred_delta_ratio.dtype, device=pred_delta_ratio.device)
    if model is not None:
        terms = [param.pow(2).mean() for param in model.parameters() if param.requires_grad]
        if terms:
            l2_loss = torch.stack(terms).mean()

    total_loss = (
        float(weights.get("imitation", 0.0)) * imitation_loss
        + float(weights.get("voltage", 0.0)) * voltage_loss
        + float(weights.get("capacity", 0.0)) * capacity_loss
        + float(weights.get("smoothness", 0.0)) * smoothness_loss
        + float(weights.get("l2", 0.0)) * l2_loss
    )
    return {
        "total_loss": total_loss,
        "imitation_loss": imitation_loss,
        "voltage_loss": voltage_loss,
        "capacity_loss": capacity_loss,
        "smoothness_loss": smoothness_loss,
        "l2_loss": l2_loss,
    }


def load_env_config(scenario, max_steps, env_overrides=None, seed=0):
    import yaml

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


def make_env_for_scenario(runtime, scenario, max_steps, dcc_max_iters, comm_dropout, seed):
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
        env = runtime.HybridVoltageControl(env_config)
    return env


def _advance_env(env):
    env._set_demand_and_pv(add_noise=False)
    env.steps += 1


def make_gated_compensator(runtime, env):
    return runtime.GatedDeltaQCompensator(
        mode="voltage_proportional",
        beta=0.0,
        k=1.0,
        beta_max=0.2,
        voltage_margin=0.05,
        v_upper=env.v_upper,
    )


def collect_imitation_dataset(
    runtime,
    scenario,
    days,
    seed,
    max_steps,
    out_dir=None,
    tag="train",
    dcc_max_iters=DEFAULT_DCC_MAX_ITERS,
    comm_dropout=DEFAULT_COMM_DROPOUT,
):
    x_rows = []
    y_rows = []
    active_rows = []
    q_base_rows = []
    q_cap_rows = []
    voltage_rows = []
    prev_rows = []
    feature_names = None
    positive_count = 0
    total_count = 0
    t0 = time.perf_counter()
    env = make_env_for_scenario(
        runtime=runtime,
        scenario=scenario,
        max_steps=max_steps,
        dcc_max_iters=dcc_max_iters,
        comm_dropout=comm_dropout,
        seed=seed,
    )
    compensator = make_gated_compensator(runtime, env)
    for rank, day in enumerate(days, start=1):
        with contextlib.redirect_stdout(io.StringIO()):
            env.manual_reset(day, runtime.HOUR, runtime.INTERVAL)
        dcc = env.make_default_dcc_controller()
        droop = env.make_default_droop_controller()
        prev_ratio = np.zeros(env.get_num_of_agents(), dtype=np.float32)
        for step in range(int(max_steps)):
            _, done, info = env.run_dcc_baseline_step(
                dcc_controller=dcc,
                droop_controller=droop,
                max_iters=int(dcc_max_iters),
                tol=getattr(env.args, "dcc_tol", 1.0e-4),
            )
            if info.get("destroy", 0.0) >= 1.0:
                break
            p_actual = env.p_actual.copy()
            q_base = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
            q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
            voltage = env._get_pv_bus_voltage()
            active_mask = env._get_active_mask()
            target = compensator.compute(
                voltage=voltage,
                q_dcc=q_base,
                q_physical_cap=q_cap,
                active_mask=active_mask,
            )
            dcc_iters = int(info.get("dcc_iters", dcc_max_iters))
            features, feature_names = build_feature_matrix(
                voltage=voltage,
                p_mppt=env.p_mppt.copy(),
                p_actual=p_actual,
                q_base=q_base,
                q_cap=q_cap,
                active_mask=active_mask,
                dcc_iters=dcc_iters,
                comm_dropout=comm_dropout,
                v_lower=env.v_lower,
                v_upper=env.v_upper,
                p_eps=env.p_eps,
            )
            target_ratio = np.clip(target.delta_q / np.maximum(q_cap, FEATURE_EPS), -1.0, 1.0).astype(np.float32)
            x_rows.append(features)
            y_rows.append(target_ratio)
            active_rows.append(active_mask.astype(np.float32))
            q_base_rows.append(q_base.astype(np.float32))
            q_cap_rows.append(q_cap.astype(np.float32))
            voltage_rows.append(voltage.astype(np.float32))
            prev_rows.append(prev_ratio.copy())
            prev_ratio = target_ratio.copy()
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
        target_delta_ratio=np.stack(y_rows, axis=0).astype(np.float32),
        active_mask=np.stack(active_rows, axis=0).astype(np.float32),
        q_base=np.stack(q_base_rows, axis=0).astype(np.float32),
        q_cap=np.stack(q_cap_rows, axis=0).astype(np.float32),
        voltage=np.stack(voltage_rows, axis=0).astype(np.float32),
        prev_delta_ratio=np.stack(prev_rows, axis=0).astype(np.float32),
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
            target_delta_ratio=dataset.target_delta_ratio,
            active_mask=dataset.active_mask,
            q_base=dataset.q_base,
            q_cap=dataset.q_cap,
            voltage=dataset.voltage,
            prev_delta_ratio=dataset.prev_delta_ratio,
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


def tensorize_dataset(data, mean, std, device=None):
    x = torch.tensor(scale_features(data.features, mean, std), dtype=torch.float32)
    y = torch.tensor(data.target_delta_ratio, dtype=torch.float32)
    active = torch.tensor(data.active_mask, dtype=torch.float32)
    q_base = torch.tensor(data.q_base, dtype=torch.float32)
    q_cap = torch.tensor(data.q_cap, dtype=torch.float32)
    voltage = torch.tensor(data.voltage, dtype=torch.float32)
    prev = torch.tensor(data.prev_delta_ratio, dtype=torch.float32)
    if device is not None:
        return tuple(t.to(device) for t in (x, y, active, q_base, q_cap, voltage, prev))
    return x, y, active, q_base, q_cap, voltage, prev


def train_one_seed(seed, ablation_name, ablation_config, train_data, val_data, adj, args, out_dir):
    require_torch()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    mean, std = fit_feature_scaler(train_data.features)
    train_tensors = tensorize_dataset(train_data, mean, std, device=None)
    val_tensors = tensorize_dataset(val_data, mean, std, device=device)
    adj_t = torch.tensor(adj, dtype=torch.float32, device=device)

    dataset = TensorDataset(*train_tensors)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=True, drop_last=False)
    model = PIGNNSafetyProjection(
        input_dim=train_data.features.shape[-1],
        hidden_dim=args.hidden_dim,
        message_layers=args.message_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_weights = dict(ablation_config["loss_weights"])
    if not ablation_config["use_physics_loss"]:
        loss_weights.update({"voltage": 0.0, "capacity": 0.0, "smoothness": 0.0})

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    rows = []
    ckpt_dir = Path(out_dir) / "checkpoints" / ablation_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"best_seed{seed}.pt"
    train_start = time.perf_counter()

    for epoch in range(1, int(args.epochs) + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_rows = []
        for xb, yb, activeb, qbaseb, qcapb, voltageb, prevb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            activeb = activeb.to(device)
            qbaseb = qbaseb.to(device)
            qcapb = qcapb.to(device)
            voltageb = voltageb.to(device)
            prevb = prevb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, adj_t)
            losses = compute_physics_losses(
                pred_delta_ratio=pred,
                target_delta_ratio=yb,
                active_mask=activeb,
                q_base=qbaseb,
                q_cap=qcapb,
                voltage=voltageb,
                prev_delta_ratio=prevb,
                model=model,
                weights=loss_weights,
                voltage_q_sensitivity=args.voltage_q_sensitivity,
            )
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_rows.append({key: float(value.detach().cpu().item()) for key, value in losses.items()})

        model.eval()
        with torch.no_grad():
            x_val, y_val, active_val, qbase_val, qcap_val, voltage_val, prev_val = val_tensors
            val_pred = model(x_val, adj_t)
            val_losses = compute_physics_losses(
                pred_delta_ratio=val_pred,
                target_delta_ratio=y_val,
                active_mask=active_val,
                q_base=qbase_val,
                q_cap=qcap_val,
                voltage=voltage_val,
                prev_delta_ratio=prev_val,
                model=model,
                weights=loss_weights,
                voltage_q_sensitivity=args.voltage_q_sensitivity,
            )
        train_means = {
            key: float(np.mean([row[key] for row in train_loss_rows])) if train_loss_rows else np.nan
            for key in ["total_loss", "imitation_loss", "voltage_loss", "capacity_loss", "smoothness_loss", "l2_loss"]
        }
        val_means = {key: float(value.detach().cpu().item()) for key, value in val_losses.items()}
        val_loss_f = val_means["total_loss"]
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
                    "ablation": ablation_name,
                    "method": METHOD_BY_ABLATION[ablation_name],
                    "use_projection": bool(ablation_config["use_projection"]),
                    "use_physics_loss": bool(ablation_config["use_physics_loss"]),
                    "loss_weights": loss_weights,
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_val),
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        row = {
            "ablation": ablation_name,
            "method": METHOD_BY_ABLATION[ablation_name],
            "seed": int(seed),
            "epoch": int(epoch),
            "train_loss": train_means["total_loss"],
            "val_loss": val_means["total_loss"],
            "best_val_loss": float(best_val),
            "best_epoch": int(best_epoch),
            "improved": bool(improved),
            "epoch_time_sec": float(time.perf_counter() - epoch_start),
            "device": str(device),
        }
        for key, value in train_means.items():
            row[f"train_{key}"] = value
        for key, value in val_means.items():
            row[f"val_{key}"] = value
        rows.append(row)

        if epoch % int(args.log_every) == 0 or epoch == 1:
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] ablation={ablation_name} seed={seed} "
                f"epoch={epoch} train={train_means['total_loss']:.6g} val={val_loss_f:.6g} best={best_val:.6g}",
                flush=True,
            )
        if epoch >= int(args.min_epochs) and bad_epochs >= int(args.patience):
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] ablation={ablation_name} seed={seed} "
                f"early stop at epoch {epoch}; best_epoch={best_epoch}",
                flush=True,
            )
            break

    train_time_sec = float(time.perf_counter() - train_start)
    log_df = pd.DataFrame(rows)
    log_df["train_time_sec_final"] = train_time_sec
    return ckpt_path, log_df, {
        "ablation": ablation_name,
        "method": METHOD_BY_ABLATION[ablation_name],
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "train_time_sec": train_time_sec,
        "epochs_ran": int(log_df["epoch"].max()),
        "device": str(device),
        "use_projection": bool(ablation_config["use_projection"]),
        "use_physics_loss": bool(ablation_config["use_physics_loss"]),
    }


def load_checkpoint_model(path, no_cuda=False):
    require_torch()
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PIGNNSafetyProjection(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        message_layers=ckpt["message_layers"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, device


def pignn_delta_q_diagnostics(env, q_before, delta_q, projection, q_cap, p_actual, ratio, inference_sec):
    q_unprojected = projection.q_pre
    q_final = projection.q_final
    controller_s_violation = np.maximum(p_actual**2 + q_final**2 - env.s_max**2, 0.0)
    controller_q_cap_violation = np.maximum(np.abs(q_final) - q_cap, 0.0)
    return {
        "residual_action_mode": "pignn_delta_q_safety_projection",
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
        "residual_action_constraint_clipped_fraction": float(projection.q_clip_fraction),
        "rho_q": np.nan,
        "q_residual_min": float(np.min(projection.q_residual)),
        "q_residual_max": float(np.max(projection.q_residual)),
        "q_residual_mean": float(np.mean(projection.q_residual)),
        "q_residual_abs_mean": float(np.mean(np.abs(projection.q_residual))),
        "delta_q_commanded_min": float(np.min(delta_q)),
        "delta_q_commanded_max": float(np.max(delta_q)),
        "delta_q_commanded_mean": float(np.mean(delta_q)),
        "delta_q_commanded_abs_mean": float(np.mean(np.abs(delta_q))),
        "q_before_residual_mean": float(np.mean(q_before)),
        "q_before_residual_abs_mean": float(np.mean(np.abs(q_before))),
        "q_after_residual_mean": float(np.mean(q_final)),
        "q_after_residual_abs_mean": float(np.mean(np.abs(q_final))),
        "q_residual_clip_fraction": float(projection.q_clip_fraction),
        "max_physical_constraint_violation": float(np.max(controller_s_violation)) if controller_s_violation.size else 0.0,
        "max_q_cap_violation": float(np.max(controller_q_cap_violation)) if controller_q_cap_violation.size else 0.0,
        "controller_max_physical_constraint_violation": float(np.max(controller_s_violation))
        if controller_s_violation.size
        else 0.0,
        "controller_max_q_cap_violation": float(np.max(controller_q_cap_violation)) if controller_q_cap_violation.size else 0.0,
        "max_q_cap_violation_pre_projection": float(projection.max_q_cap_violation_pre),
        "max_p_actual_minus_p_mppt": float(np.max(p_actual - env.p_mppt)) if p_actual.size else 0.0,
        "q_before_residual": q_before.copy(),
        "q_after_residual": q_final.copy(),
        "q_unprojected": q_unprojected.copy(),
        "q_residual": projection.q_residual.copy(),
        "q_physical_cap": q_cap.copy(),
        "pignn_inference_time_sec": float(inference_sec),
    }


def apply_pignn_delta_q(env, model, ckpt, device, adj_t, use_projection=True):
    p_actual = env.p_actual.copy()
    q_before = env.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    q_cap = np.sqrt(np.maximum(env.s_max**2 - p_actual**2, 0.0))
    voltage = env._get_pv_bus_voltage()
    active_mask = env._get_active_mask()
    features, _ = build_feature_matrix(
        voltage=voltage,
        p_mppt=env.p_mppt.copy(),
        p_actual=p_actual,
        q_base=q_before,
        q_cap=q_cap,
        active_mask=active_mask,
        dcc_iters=DEFAULT_DCC_MAX_ITERS,
        comm_dropout=DEFAULT_COMM_DROPOUT,
        v_lower=env.v_lower,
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
    projection = project_delta_q(q_before, delta_q, q_cap, use_projection=use_projection)
    info = pignn_delta_q_diagnostics(env, q_before, delta_q, projection, q_cap, p_actual, ratio, inference_sec)
    info["projection_enabled"] = bool(use_projection)
    info["use_physics_loss"] = bool(ckpt.get("use_physics_loss", False))

    if np.any(np.abs(projection.q_final - q_before) > 1.0e-12):
        last_powergrid = copy.deepcopy(env.powergrid)
        last_p_actual = env.p_actual.copy()
        last_curtailment = env.curtailment.copy()
        last_f_ratio = env.f_ratio.copy()
        solvable = env._take_hybrid_control(p_actual, projection.q_final)
        if not solvable:
            env.powergrid = last_powergrid
            env.p_actual = last_p_actual
            env.curtailment = last_curtailment
            env.f_ratio = last_f_ratio
            reward, info = env._calc_reward(info)
            info["destroy"] = 1.0
            return reward - 200.0, True, info

    env_diag = env._physical_constraint_diagnostics()
    for key, value in env_diag.items():
        info[f"env_{key}"] = value
    info["max_physical_constraint_violation"] = max(
        float(info.get("controller_max_physical_constraint_violation", 0.0)),
        float(env_diag.get("max_physical_constraint_violation", 0.0)),
    )
    info["max_q_cap_violation"] = max(
        float(info.get("controller_max_q_cap_violation", 0.0)),
        float(env_diag.get("max_q_cap_violation", 0.0)),
    )
    reward, info = env._calc_reward(info)
    return reward, False, info


def evaluate_pignn_days(runtime, scenario, days, seed, checkpoint_path, max_steps, no_cuda=False, screen_ranks=None):
    model, ckpt, device = load_checkpoint_model(checkpoint_path, no_cuda=no_cuda)
    env = make_env_for_scenario(
        runtime=runtime,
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
    use_projection = bool(ckpt.get("use_projection", True))
    method = str(ckpt.get("method", PIGNN_METHOD))
    ablation = str(ckpt.get("ablation", "full_physics_projection"))
    dfs = []
    summaries = []
    for idx, day in enumerate(days):
        screen_rank = int(screen_ranks[idx] if screen_ranks is not None else idx + 1)
        with contextlib.redirect_stdout(io.StringIO()):
            env.manual_reset(day, runtime.HOUR, runtime.INTERVAL)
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
                reward, pignn_done, pignn_info = apply_pignn_delta_q(
                    env=env,
                    model=model,
                    ckpt=ckpt,
                    device=device,
                    adj_t=adj_t,
                    use_projection=use_projection,
                )
                info = dict(base_info)
                info.update(pignn_info)
                info["v_tp"] = dcc.v_tp.copy()
                info["control_converged"] = base_info.get("dcc_converged", 0.0)
                done = done or pignn_done
            info["screen_rank"] = int(screen_rank)
            row = runtime.record_step(env, reward, day, step, info, CONFIG_NAME, PIGNN_STRATEGY)
            row["case"] = scenario
            row["method"] = method
            row["ablation"] = ablation
            row["seed"] = int(seed)
            row["checkpoint"] = str(checkpoint_path)
            row["projection_enabled"] = bool(use_projection)
            row["use_physics_loss"] = bool(ckpt.get("use_physics_loss", False))
            row["pignn_inference_time_sec"] = float(info.get("pignn_inference_time_sec", 0.0))
            rows.append(row)
            if done:
                break
            if step < int(max_steps) - 1:
                _advance_env(env)
        df = pd.DataFrame(rows)
        summary = runtime.summarize_episode(df, env, day, screen_rank, CONFIG_NAME, PIGNN_STRATEGY)
        summary.update(
            {
                "case": scenario,
                "method": method,
                "ablation": ablation,
                "seed": int(seed),
                "checkpoint": str(checkpoint_path),
                "projection_enabled": bool(use_projection),
                "use_physics_loss": bool(ckpt.get("use_physics_loss", False)),
                "inference_time_sec_total": float(df["pignn_inference_time_sec"].sum()),
                "inference_time_ms_per_step": float(df["pignn_inference_time_sec"].mean() * 1000.0),
                "destroy_sum": float(df["destroy"].sum()) if "destroy" in df else 0.0,
            }
        )
        dfs.append(df)
        summaries.append(summary)
    return dfs, summaries


def aggregate_scope(summary_rows, case_name, scope, method, ablation="", seed=None, train_info=None):
    df = pd.DataFrame(summary_rows)
    row = {
        "case": case_name,
        "scope": scope,
        "method": method,
        "ablation": ablation,
        "seed": "" if seed is None else int(seed),
        "days": int(df["day"].nunique()) if "day" in df else 0,
        "mean_out_pct": float(df["mean_out_pct"].mean()),
        "max_v": float(df["max_v"].max()),
        "high_steps": int(df["high_steps"].sum()),
        "low_steps": int(df["low_steps"].sum()),
        "q_abs": float(df["mean_q_abs"].mean()),
        "line_loss": float(df["mean_line_loss"].mean()),
        "curtailment": float(df["total_curtailment"].sum()),
        "curtailment_mwh": float(df["total_curtailment_mwh"].sum()) if "total_curtailment_mwh" in df else np.nan,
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
    df = pd.read_csv(path).rename(columns={"source": "reference_source"})
    df["case"] = CASE33_SCENARIO
    df["scope"] = "top12"
    df["seed"] = ""
    df["ablation"] = ""
    df["curtailment_mwh"] = np.nan
    df["inference_time_sec_total"] = np.nan
    df["inference_time_ms_per_step"] = np.nan
    for col in ["physical_constraint_violation", "destroy_sum"]:
        if col not in df:
            df[col] = 0.0
    return normalize_summary_columns(df)


def load_case141_reference_rows():
    path = ROOT_DIR / "analysis_outputs" / "case141_top3_reference_comparison" / "case141_top3_reference_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path).rename(columns={"case141_method": "method"})
    df["case"] = CASE141_SCENARIO
    df["scope"] = "top3_zero_shot"
    df["seed"] = ""
    df["ablation"] = ""
    df["curtailment_mwh"] = np.nan
    df["inference_time_sec_total"] = np.nan
    df["inference_time_ms_per_step"] = np.nan
    df["reference_source"] = str(path.relative_to(ROOT_DIR))
    return normalize_summary_columns(df)


def load_exp2_baseline_rows():
    path = ROOT_DIR / "analysis_outputs" / "exp2_pignn_baseline_full" / "summary.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "method" not in df:
        return pd.DataFrame()
    df = df[df["method"] == "pignn_residual_baseline_mean3"].copy()
    if df.empty:
        return pd.DataFrame()
    df["method"] = EXP2_METHOD
    df["ablation"] = "exp2_imitation_reference"
    df["reference_source"] = str(path.relative_to(ROOT_DIR))
    return normalize_summary_columns(df)


def normalize_summary_columns(df):
    cols = [
        "case",
        "scope",
        "method",
        "ablation",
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
        "train_time_sec",
        "best_val_loss",
        "best_epoch",
        "epochs_ran",
        "inference_time_sec_total",
        "inference_time_ms_per_step",
        "reference_source",
    ]
    out = df.copy()
    for col in cols:
        if col not in out:
            out[col] = np.nan
    return out[cols]


def load_reference_per_day(case141=False):
    if case141:
        path = ROOT_DIR / "analysis_outputs" / "case141_top3_reference_comparison" / "case141_top3_reference_per_day_summary.csv"
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path).rename(columns={"case141_method": "method"})
        df["case"] = CASE141_SCENARIO
        df["scope"] = "top3_zero_shot"
        df["ablation"] = ""
        return df
    path = ROOT_DIR / "analysis_outputs" / "case33_final_reference_comparison" / "case33_top12_full_reference_per_day_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["case"] = CASE33_SCENARIO
    df["scope"] = "top12"
    df["ablation"] = ""
    return df


def summarize_seed_mean(seed_summary_df, case_name, scope, method, ablation):
    df = seed_summary_df[
        (seed_summary_df["case"] == case_name)
        & (seed_summary_df["scope"] == scope)
        & (seed_summary_df["method"] == method)
        & (seed_summary_df["ablation"] == ablation)
    ].copy()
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
    row = {"case": case_name, "scope": scope, "method": method, "ablation": ablation, "seed": "0,1,2"}
    for col in numeric_cols:
        if col in df:
            row[col] = float(df[col].mean())
            row[f"{col}_std"] = float(df[col].std(ddof=0))
    row["reference_source"] = "computed_by_run_exp3_pignn_safety_projection.py"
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
    fig, ax = plt.subplots(figsize=(10, 5))
    for (ablation, seed), group in training_log.groupby(["ablation", "seed"]):
        label = f"{ablation} seed {seed}"
        ax.plot(group["epoch"], group["val_loss"], linewidth=1.6, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation total loss")
    ax.set_title("Exp3 PI-GNN Training Curves")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    path = Path(out_dir) / "training_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_metric_bars(df, out_dir, case_name, scope, filename, title):
    if plt is None or df.empty:
        return None
    sub = df[(df["case"] == case_name) & (df["scope"] == scope)].copy()
    if sub.empty:
        return None
    order = [DEGRADED_METHOD, GATED_METHOD, EXP2_METHOD, PIGNN_METHOD, FULL_DCC_METHOD]
    sub["method"] = pd.Categorical(sub["method"], categories=order, ordered=True)
    sub = sub.sort_values("method")
    labels = [str(method).replace("_", "\n") for method in sub["method"]]
    metrics = [
        ("mean_out_pct", "Mean Out-of-Band (%)", 100.0),
        ("max_v", "Max Voltage (p.u.)", 1.0),
        ("q_abs", "Mean |Q|", 1.0),
        ("reward", "Reward", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    colors = ["#7f8c8d", "#2c7fb8", "#9467bd", "#d95f02", "#31a354"]
    for ax, (col, subtitle, scale) in zip(axes.ravel(), metrics):
        values = pd.to_numeric(sub[col], errors="coerce") * scale
        ax.bar(np.arange(len(sub)), values, color=colors[: len(sub)])
        ax.set_title(subtitle)
        ax.set_xticks(np.arange(len(sub)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(out_dir) / filename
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
            "brief": "PI-GNN + safety projection 与 gated delta-q 的直接比较数据不完整。",
            "paper_decision": "不建议作为主方法结论；需要补齐 case33 top12 对比后再判断。",
        }
    gated_row = gated.iloc[0]
    pignn_row = pignn.iloc[0]
    is_better = (
        float(pignn_row["mean_out_pct"]) < float(gated_row["mean_out_pct"])
        and float(pignn_row["max_v"]) <= float(gated_row["max_v"]) + 1.0e-6
        and float(pignn_row["physical_constraint_violation"]) <= 1.0e-9
    )
    if is_better:
        decision = "可考虑升级为论文主方法，但还需要同时报告 q_abs、line_loss、case141 泛化和训练稳定性。"
        brief = (
            "PI-GNN + safety projection 在 case33 top12 的越限率和最大电压优于 gated delta-q，"
            "且未产生物理约束违反。"
        )
    else:
        decision = "不建议替代当前 gated delta-q 主方法；更适合作为扩展实验、消融或负结果。"
        brief = (
            "PI-GNN + safety projection 没有明确优于 gated delta-q。"
            f"PI-GNN mean_out_pct={_fmt(pignn_row['mean_out_pct'])}, max_v={_fmt(pignn_row['max_v'])}; "
            f"gated delta-q mean_out_pct={_fmt(gated_row['mean_out_pct'])}, max_v={_fmt(gated_row['max_v'])}。"
        )
    return {"is_better": bool(is_better), "brief": brief, "paper_decision": decision}


def dataframe_to_markdown(df, max_rows=20):
    if df is None or df.empty:
        return "_No rows._"
    return df.head(max_rows).to_markdown(index=False)


def write_readme(out_dir, summary_df, ablation_summary, train_days, val_days, test_days, case141_days, conclusion, metadata):
    case33 = summary_df[(summary_df["case"] == CASE33_SCENARIO) & (summary_df["scope"] == "top12")]
    case141 = summary_df[summary_df["case"] == CASE141_SCENARIO]
    lines = [
        "# 实验3：PI-GNN + Safety Projection",
        "",
        "本目录是独立实验输出，不修改原初稿文件。",
        "",
        "## 实验目的",
        "",
        "训练 PI-GNN residual controller，并通过容量安全投影保证最终动作满足 `q_final ∈ [-q_cap, q_cap]`。",
        "",
        "```text",
        "q_pre = q_DCC + Δq_PI-GNN",
        "q_final = clip(q_pre, -q_cap, q_cap)",
        "```",
        "",
        "## 训练设置",
        "",
        f"- seeds: `{metadata['seeds']}`",
        f"- epochs: `{metadata['epochs']}`",
        f"- case33 train days: `{train_days}`",
        f"- case33 val days: `{val_days}`",
        f"- case33 top12 test days: `{test_days}`",
        f"- case141 top3 days: `{case141_days if case141_days else 'not run'}`",
        f"- Exp2 PI-GNN baseline source present: `{metadata['exp2_baseline_found']}`",
        "",
        "## case33 top12 方法对比",
        "",
        dataframe_to_markdown(
            case33[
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
                ]
            ]
            if not case33.empty
            else case33
        ),
        "",
        "## case141 泛化结果",
        "",
        dataframe_to_markdown(
            case141[
                [
                    "scope",
                    "method",
                    "mean_out_pct",
                    "max_v",
                    "high_steps",
                    "low_steps",
                    "q_abs",
                    "line_loss",
                    "reward",
                    "physical_constraint_violation",
                ]
            ]
            if not case141.empty
            else case141
        ),
        "",
        "## 消融实验",
        "",
        dataframe_to_markdown(ablation_summary),
        "",
        "## 结论",
        "",
        f"- {conclusion['brief']}",
        f"- {conclusion['paper_decision']}",
        "",
        "## 文件说明",
        "",
        "- `summary.csv`: 方法级汇总。",
        "- `per_day_summary.csv`: 每日评估汇总。",
        "- `seed_summary.csv`: 每个 seed 的训练与评估汇总。",
        "- `ablation_summary.csv`: 四种消融设置汇总。",
        "- `training_log.csv`: 每个 epoch 的训练和验证损失。",
        "- `training_curves.png`: 训练曲线。",
        "- `case33_method_comparison.png`: case33 top12 方法对比图。",
        "- `case141_generalization_comparison.png`: case141 zero-shot/fine-tune 对比图。",
        "- `实验3_PI-GNN安全投影主方法_结果分析.docx`: 中文分析文档。",
        "- `export_exp3/README_EXPORT.md`: 下载到 Windows 结果目录的说明。",
    ]
    (Path(out_dir) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_dataframe_table(document, df, columns, max_rows=12):
    table_df = df.loc[:, [c for c in columns if c in df.columns]].head(max_rows).copy()
    if table_df.empty:
        document.add_paragraph("无可用数据。")
        return
    table = document.add_table(rows=1, cols=len(table_df.columns))
    table.style = "Table Grid"
    for idx, col in enumerate(table_df.columns):
        table.rows[0].cells[idx].text = str(col)
    for _, row in table_df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(table_df.columns):
            value = row[col]
            cells[idx].text = _fmt(value) if isinstance(value, (float, np.floating)) else str(value)


def write_docx_report(out_dir, summary_df, ablation_summary, train_days, val_days, test_days, case141_days, conclusion):
    try:
        from docx import Document
        from docx.shared import Inches
    except Exception as exc:
        (Path(out_dir) / "实验3_PI-GNN安全投影主方法_结果分析.docx.error.txt").write_text(str(exc), encoding="utf-8")
        return None

    doc = Document()
    doc.add_heading("实验3：PI-GNN 安全投影主方法结果分析", level=0)
    doc.add_heading("1. 实验目的", level=1)
    doc.add_paragraph("验证 PI-GNN residual controller 在 degraded DCC 之后输出 Δq，并通过 safety projection 保证无功动作满足物理容量约束。")
    doc.add_heading("2. PI-GNN + safety projection 方法", level=1)
    doc.add_paragraph("控制律为 q_pre = q_DCC + Δq_PI-GNN，q_final = clip(q_pre, -q_cap, q_cap)。PI-GNN 使用轻量 PyTorch message passing，不依赖 torch_geometric。")
    doc.add_heading("3. 物理约束设计", level=1)
    doc.add_paragraph("q_cap 由 sqrt(s_max^2 - p_actual^2) 计算。完整方法在执行前投影，因此 physical_constraint_violation 应为 0；无投影消融单独报告投影前越界。")
    doc.add_heading("4. 损失函数说明", level=1)
    doc.add_paragraph("训练包含 imitation loss、近似 voltage violation loss、q capacity loss、smoothness loss 和 L2 正则。imitation target 来自 gated delta-q voltage_proportional_k1_bmax0p2。")
    doc.add_heading("5. 训练设置", level=1)
    doc.add_paragraph(f"训练 seeds: {DEFAULT_SEEDS}；默认 epochs: {DEFAULT_EPOCHS}。")
    doc.add_paragraph(f"case33 train days: {train_days}")
    doc.add_paragraph(f"case33 validation days: {val_days}")
    doc.add_paragraph(f"case33 top12 test days: {test_days}")
    doc.add_heading("6. case33 top12 结果", level=1)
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
            "physical_constraint_violation",
            "destroy_sum",
        ],
    )
    png = Path(out_dir) / "case33_method_comparison.png"
    if png.exists():
        doc.add_picture(str(png), width=Inches(6.5))
    doc.add_heading("7. case141 top3 泛化结果", level=1)
    case141 = summary_df[summary_df["case"] == CASE141_SCENARIO]
    doc.add_paragraph(f"case141 zero-shot days: {case141_days if case141_days else 'not run'}")
    add_dataframe_table(
        doc,
        case141,
        [
            "scope",
            "method",
            "mean_out_pct",
            "max_v",
            "high_steps",
            "low_steps",
            "q_abs",
            "line_loss",
            "reward",
            "physical_constraint_violation",
        ],
    )
    png = Path(out_dir) / "case141_generalization_comparison.png"
    if png.exists():
        doc.add_picture(str(png), width=Inches(6.5))
    doc.add_heading("8. 消融实验", level=1)
    doc.add_paragraph("消融包括 imitation only、imitation + projection、physics loss without projection、full: imitation + physics loss + safety projection。")
    add_dataframe_table(
        doc,
        ablation_summary,
        [
            "case",
            "scope",
            "method",
            "ablation",
            "mean_out_pct",
            "max_v",
            "q_abs",
            "reward",
            "physical_constraint_violation",
        ],
        max_rows=20,
    )
    doc.add_heading("9. 与 gated delta-q 和 full DCC 的对比", level=1)
    doc.add_paragraph(conclusion["brief"])
    doc.add_paragraph("gated delta-q 是当前确定性安全补偿基线；full DCC 是充足迭代和无丢包条件下的上界参考。")
    doc.add_heading("10. 是否建议替代当前论文主方法", level=1)
    doc.add_paragraph(conclusion["paper_decision"])
    doc.add_heading("11. 可直接插入初稿的中文段落", level=1)
    if conclusion["is_better"]:
        paragraph = (
            "进一步地，我们构建了带物理投影的 PI-GNN residual controller。该模型以 degraded DCC 后的节点电压、PV MPPT 有功、实际有功、"
            "DCC 无功基值、无功能力边界、DCC 迭代数、通信丢包率及电压越限 margin 为输入，经过轻量 message passing 输出 Δq。"
            "最终动作通过 q_final = clip(q_DCC + Δq_PI-GNN, -q_cap, q_cap) 投影，保证不产生物理不可行动作。实验表明该方法在 case33 top12 "
            "压力日上相对 gated delta-q 进一步降低越限率和最大电压，可作为主方法升级候选。"
        )
    else:
        paragraph = (
            "作为学习型 residual 扩展，我们实现了带物理投影的 PI-GNN controller。该模型满足 "
            "q_final = clip(q_DCC + Δq_PI-GNN, -q_cap, q_cap) 的容量约束，并使用 imitation 与物理损失联合训练。"
            "实验结果显示，其性能未稳定超过确定性的 gated delta-q 安全补偿。因此，当前论文不宜将 PI-GNN 替代为主方法，"
            "更适合将其作为扩展实验或负结果，用于说明在该退化 DCC 场景下可解释安全滤波仍更稳健。"
        )
    doc.add_paragraph(paragraph)
    doc.add_heading("12. 不足、风险和后续修改建议", level=1)
    doc.add_paragraph(
        "当前 physics loss 使用近似电压-无功敏感度而非可微潮流，训练目标仍受 gated target 上界影响；case141 zero-shot 只能说明跨拓扑泛化趋势。"
        "后续可加入可微 DistFlow 近似、更多 case141 训练日和低电压样本，并将 fine-tune 与 zero-shot 严格分开汇报。"
    )
    path = Path(out_dir) / "实验3_PI-GNN安全投影主方法_结果分析.docx"
    doc.save(path)
    return path


def build_export_folder(out_dir):
    out_dir = Path(out_dir)
    export_dir = out_dir / "export_exp3"
    export_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "summary.csv",
        "per_day_summary.csv",
        "seed_summary.csv",
        "ablation_summary.csv",
        "training_log.csv",
        "README.md",
        "training_curves.png",
        "case33_method_comparison.png",
        "case141_generalization_comparison.png",
        "实验3_PI-GNN安全投影主方法_结果分析.docx",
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
        "将本文件夹内的全部文件下载到 Windows 目录：\n"
        "C:\\Users\\ASUS\\Desktop\\论文\\初稿\\实验3_PI-GNN安全投影主方法\n\n"
        "不要覆盖或修改原初稿文件。\n",
        encoding="utf-8",
    )
    return export_dir


def run_experiment(args):
    require_torch()
    runtime = import_mapdn_runtime()
    data_status = ensure_data_available()
    out_dir, needs_export_note = resolve_output_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    seeds = parse_csv_ints(args.seeds) or DEFAULT_SEEDS
    ablations = parse_csv_strings(args.ablations) or list(ABLATION_CONFIGS.keys())
    unknown = [name for name in ablations if name not in ABLATION_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown ablations: {unknown}. Valid: {list(ABLATION_CONFIGS)}")

    top12_days = runtime.load_screen_days(12)
    train_days = parse_csv_ints(args.train_days) or DEFAULT_CASE33_TRAIN_DAYS
    val_days = parse_csv_ints(args.val_days) or DEFAULT_CASE33_VAL_DAYS
    top12_set = set(int(day) for day in top12_days)
    train_days = [int(day) for day in train_days if int(day) not in top12_set]
    val_days = [int(day) for day in val_days if int(day) not in top12_set and int(day) not in set(train_days)]
    if not train_days or not val_days:
        raise ValueError("Non-overlapping train and validation days are required.")
    run_case141 = bool(args.run_case141 and not args.skip_case141)
    case141_days = select_top_days_case141() if run_case141 else []
    exp2_found = (ROOT_DIR / "analysis_outputs" / "exp2_pignn_baseline_full" / "summary.csv").exists()

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(out_dir),
        "seeds": seeds,
        "ablations": ablations,
        "epochs": int(args.epochs),
        "min_epochs": int(args.min_epochs),
        "patience": int(args.patience),
        "case33_train_days": train_days,
        "case33_val_days": val_days,
        "case33_test_top12_days": top12_days,
        "case141_top3_days": case141_days,
        "formula": "q_final = clip(q_DCC + delta_q_PI-GNN, -q_cap, q_cap)",
        "loss": "imitation + voltage violation proxy + q capacity + smoothness + L2",
        "target": "gated delta-q voltage_proportional_k1_bmax0p2 imitation target",
        "fallback_export_folder_required": bool(needs_export_note),
        "exp2_baseline_found": bool(exp2_found),
        "data_status": data_status,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{datetime.now().isoformat(timespec='seconds')}] output_dir={out_dir}", flush=True)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] collecting case33 datasets", flush=True)
    train_data = collect_imitation_dataset(
        runtime,
        CASE33_SCENARIO,
        train_days,
        seed=0,
        max_steps=args.max_steps,
        out_dir=out_dir,
        tag="case33_train",
    )
    val_data = collect_imitation_dataset(
        runtime,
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
    for ablation_name in ablations:
        ablation_config = ABLATION_CONFIGS[ablation_name]
        for seed in seeds:
            print(f"[{datetime.now().isoformat(timespec='seconds')}] training ablation={ablation_name} seed={seed}", flush=True)
            ckpt_path, train_log, train_info = train_one_seed(
                seed=seed,
                ablation_name=ablation_name,
                ablation_config=ablation_config,
                train_data=train_data,
                val_data=val_data,
                adj=adj,
                args=args,
                out_dir=out_dir,
            )
            all_training_logs.append(train_log)
            seed_train_infos[(ablation_name, int(seed))] = train_info
            checkpoint_paths[(ablation_name, int(seed))] = ckpt_path
    training_log = pd.concat(all_training_logs, ignore_index=True) if all_training_logs else pd.DataFrame()
    runtime._write_csv(training_log, out_dir / "training_log.csv")

    per_day_rows = []
    timeseries_frames = []
    seed_summary_rows = []
    for ablation_name in ablations:
        method = METHOD_BY_ABLATION[ablation_name]
        for seed in seeds:
            ckpt_path = checkpoint_paths[(ablation_name, int(seed))]
            print(f"[{datetime.now().isoformat(timespec='seconds')}] evaluating case33 top12 {ablation_name} seed={seed}", flush=True)
            case33_dfs, case33_rows = evaluate_pignn_days(
                runtime=runtime,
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
                    f"[{datetime.now().isoformat(timespec='seconds')}] case33 {ablation_name} seed={seed} "
                    f"day={summary['day']} mean_out={summary['mean_out_pct']:.6g} max_v={summary['max_v']:.6g}",
                    flush=True,
                )
            seed_summary_rows.append(
                aggregate_scope(
                    case33_rows,
                    CASE33_SCENARIO,
                    "top12",
                    method,
                    ablation=ablation_name,
                    seed=seed,
                    train_info=seed_train_infos[(ablation_name, int(seed))],
                )
            )
            if run_case141:
                print(f"[{datetime.now().isoformat(timespec='seconds')}] evaluating case141 top3 {ablation_name} seed={seed}", flush=True)
                case141_dfs, case141_rows = evaluate_pignn_days(
                    runtime=runtime,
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
                        f"[{datetime.now().isoformat(timespec='seconds')}] case141 {ablation_name} seed={seed} "
                        f"day={summary['day']} mean_out={summary['mean_out_pct']:.6g} max_v={summary['max_v']:.6g}",
                        flush=True,
                    )
                seed_summary_rows.append(
                    aggregate_scope(
                        case141_rows,
                        CASE141_SCENARIO,
                        "top3_zero_shot",
                        method,
                        ablation=ablation_name,
                        seed=seed,
                        train_info=seed_train_infos[(ablation_name, int(seed))],
                    )
                )

    seed_summary = pd.DataFrame(seed_summary_rows)
    runtime._write_csv(seed_summary, out_dir / "seed_summary.csv")

    pignn_summary_rows = []
    for ablation_name in ablations:
        method = METHOD_BY_ABLATION[ablation_name]
        case33_mean = summarize_seed_mean(seed_summary, CASE33_SCENARIO, "top12", method, ablation_name)
        if case33_mean:
            pignn_summary_rows.append(case33_mean)
        if run_case141:
            case141_mean = summarize_seed_mean(seed_summary, CASE141_SCENARIO, "top3_zero_shot", method, ablation_name)
            if case141_mean:
                pignn_summary_rows.append(case141_mean)
    pignn_summary = pd.DataFrame(pignn_summary_rows)
    ablation_summary = pignn_summary.copy()
    runtime._write_csv(ablation_summary, out_dir / "ablation_summary.csv")

    reference_rows = [load_case33_reference_rows(), load_exp2_baseline_rows()]
    if run_case141:
        reference_rows.append(load_case141_reference_rows())
    summary_parts = [df for df in reference_rows if df is not None and not df.empty]
    full_summary = pignn_summary[pignn_summary["ablation"] == "full_physics_projection"].copy()
    summary_parts.append(normalize_summary_columns(full_summary) if not full_summary.empty else full_summary)
    summary_df = pd.concat(summary_parts, ignore_index=True, sort=False) if summary_parts else pd.DataFrame()
    runtime._write_csv(summary_df, out_dir / "summary.csv")

    ref_per_day = [load_reference_per_day(case141=False)]
    if run_case141:
        ref_per_day.append(load_reference_per_day(case141=True))
    per_day_df = pd.concat(
        [df for df in ref_per_day if df is not None and not df.empty] + [pd.DataFrame(per_day_rows)],
        ignore_index=True,
        sort=False,
    )
    runtime._write_csv(per_day_df, out_dir / "per_day_summary.csv")
    if timeseries_frames:
        runtime._write_csv(pd.concat(timeseries_frames, ignore_index=True), out_dir / "pignn_timeseries.csv")

    plot_training_curves(training_log, out_dir)
    plot_metric_bars(summary_df, out_dir, CASE33_SCENARIO, "top12", "case33_method_comparison.png", "Case33 Top12 Method Comparison")
    plot_metric_bars(
        summary_df,
        out_dir,
        CASE141_SCENARIO,
        "top3_zero_shot",
        "case141_generalization_comparison.png",
        "Case141 Top3 Generalization Comparison",
    )
    conclusion = conclusion_text(summary_df)
    write_readme(out_dir, summary_df, ablation_summary, train_days, val_days, top12_days, case141_days, conclusion, metadata)
    write_docx_report(out_dir, summary_df, ablation_summary, train_days, val_days, top12_days, case141_days, conclusion)
    export_dir = build_export_folder(out_dir)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] export_dir={export_dir}", flush=True)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] conclusion={conclusion['brief']}", flush=True)
    return out_dir


def build_parser():
    parser = argparse.ArgumentParser(description="Experiment 3: PI-GNN + physics loss + safety projection for MAPDN.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--min-epochs", type=int, default=DEFAULT_MIN_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=1.0e-8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ablations", default="imitation_only,imitation_projection,physics_no_projection,full_physics_projection")
    parser.add_argument("--max-steps", type=int, default=480)
    parser.add_argument("--train-days", default="")
    parser.add_argument("--val-days", default="")
    parser.add_argument("--run-case141", action="store_true", default=True)
    parser.add_argument("--skip-case141", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--message-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--voltage-q-sensitivity", type=float, default=0.08)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--no-cuda", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
