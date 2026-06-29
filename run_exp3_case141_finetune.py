# -*- coding: utf-8 -*-
"""Small case141 fine-tune pass for Exp3 PI-GNN safety projection.

This script starts from the completed Exp3 full-method checkpoints trained on
case33, fine-tunes them on case141 top3 gated-delta-q targets, then appends a
separate `top3_finetune` scope to the existing Exp3 outputs.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import run_exp3_pignn_safety_projection as exp3


CASE141_FINETUNE_METHOD = "pignn_physics_safety_projection_finetune_case141"
CASE141_FINETUNE_SCOPE = "top3_finetune"
CASE141_FINETUNE_ABLATION = "case141_finetune"


def _write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def train_finetune_seed(seed, source_ckpt_path, train_data, args, out_dir):
    exp3.require_torch()
    torch = exp3.torch
    model, ckpt, device = exp3.load_checkpoint_model(source_ckpt_path, no_cuda=args.no_cuda)
    mean = ckpt["feature_mean"]
    std = ckpt["feature_std"]
    tensors = exp3.tensorize_dataset(train_data, mean, std, device=None)
    dataset = exp3.TensorDataset(*tensors)
    loader = exp3.DataLoader(dataset, batch_size=int(args.batch_size), shuffle=True, drop_last=False)
    adj = exp3.build_normalized_adjacency(train_data.features.shape[1], graph_type="ring", edges=None)
    adj_t = torch.tensor(adj, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_weights = dict(exp3.DEFAULT_LOSS_WEIGHTS)

    best_loss = float("inf")
    best_epoch = 0
    rows = []
    ckpt_dir = Path(out_dir) / "checkpoints" / CASE141_FINETUNE_ABLATION
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"best_seed{seed}.pt"
    t0 = time.perf_counter()
    for epoch in range(1, int(args.epochs) + 1):
        epoch_start = time.perf_counter()
        model.train()
        batch_rows = []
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
            losses = exp3.compute_physics_losses(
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
            batch_rows.append({key: float(value.detach().cpu().item()) for key, value in losses.items()})
        train_loss = float(np.mean([row["total_loss"] for row in batch_rows]))
        if train_loss < best_loss:
            best_loss = train_loss
            best_epoch = epoch
            ft_ckpt = dict(ckpt)
            ft_ckpt.update(
                {
                    "model_state": model.state_dict(),
                    "adjacency": adj,
                    "seed": int(seed),
                    "ablation": CASE141_FINETUNE_ABLATION,
                    "method": CASE141_FINETUNE_METHOD,
                    "use_projection": True,
                    "use_physics_loss": True,
                    "loss_weights": loss_weights,
                    "source_checkpoint": str(source_ckpt_path),
                    "fine_tune_epochs": int(args.epochs),
                    "best_epoch": int(best_epoch),
                    "best_val_loss": float(best_loss),
                }
            )
            torch.save(ft_ckpt, ckpt_path)
        row = {
            "ablation": CASE141_FINETUNE_ABLATION,
            "method": CASE141_FINETUNE_METHOD,
            "seed": int(seed),
            "epoch": int(epoch),
            "train_loss": train_loss,
            "val_loss": train_loss,
            "best_val_loss": float(best_loss),
            "best_epoch": int(best_epoch),
            "epoch_time_sec": float(time.perf_counter() - epoch_start),
            "device": str(device),
            "train_time_sec_final": float(time.perf_counter() - t0),
        }
        for key in ["imitation_loss", "voltage_loss", "capacity_loss", "smoothness_loss", "l2_loss"]:
            row[f"train_{key}"] = float(np.mean([batch[key] for batch in batch_rows]))
            row[f"val_{key}"] = row[f"train_{key}"]
        rows.append(row)
        if epoch % int(args.log_every) == 0 or epoch == 1:
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] finetune seed={seed} "
                f"epoch={epoch} loss={train_loss:.6g} best={best_loss:.6g}",
                flush=True,
            )
    train_time = float(time.perf_counter() - t0)
    log_df = pd.DataFrame(rows)
    train_info = {
        "ablation": CASE141_FINETUNE_ABLATION,
        "method": CASE141_FINETUNE_METHOD,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_loss),
        "train_time_sec": train_time,
        "epochs_ran": int(args.epochs),
        "device": str(device),
        "use_projection": True,
        "use_physics_loss": True,
    }
    return ckpt_path, log_df, train_info


def build_case141_generalization_plot(summary_df, out_dir):
    if exp3.plt is None:
        return None
    sub = summary_df[summary_df["case"] == exp3.CASE141_SCENARIO].copy()
    if sub.empty:
        return None
    sub = sub[sub["scope"].isin(["top3_zero_shot", CASE141_FINETUNE_SCOPE])]
    sub["label"] = sub["method"].astype(str) + "\n" + sub["scope"].astype(str)
    metrics = [
        ("mean_out_pct", "Mean Out-of-Band (%)", 100.0),
        ("max_v", "Max Voltage (p.u.)", 1.0),
        ("q_abs", "Mean |Q|", 1.0),
        ("reward", "Reward", 1.0),
    ]
    fig, axes = exp3.plt.subplots(2, 2, figsize=(12, 7))
    for ax, (col, title, scale) in zip(axes.ravel(), metrics):
        values = pd.to_numeric(sub[col], errors="coerce") * scale
        ax.bar(np.arange(len(sub)), values)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(sub)))
        ax.set_xticklabels(sub["label"], rotation=25, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Case141 Zero-Shot and Fine-Tune Comparison")
    fig.tight_layout()
    path = Path(out_dir) / "case141_generalization_comparison.png"
    fig.savefig(path, dpi=200)
    exp3.plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Exp3 full PI-GNN safety projection on case141 top3.")
    parser.add_argument("--output-dir", default=str(exp3.FALLBACK_OUT_DIR))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--max-steps", type=int, default=480)
    parser.add_argument("--voltage-q-sensitivity", type=float, default=0.08)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    runtime = exp3.import_mapdn_runtime()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = exp3.parse_csv_ints(args.seeds) or exp3.DEFAULT_SEEDS
    case141_days = exp3.select_top_days_case141()
    print(f"[{datetime.now().isoformat(timespec='seconds')}] collecting case141 fine-tune dataset", flush=True)
    ft_data = exp3.collect_imitation_dataset(
        runtime,
        exp3.CASE141_SCENARIO,
        case141_days,
        seed=0,
        max_steps=args.max_steps,
        out_dir=out_dir,
        tag="case141_finetune",
    )

    training_logs = []
    seed_rows = []
    per_day_rows = []
    timeseries = []
    for seed in seeds:
        source_ckpt = out_dir / "checkpoints" / "full_physics_projection" / f"best_seed{seed}.pt"
        ckpt_path, log_df, train_info = train_finetune_seed(seed, source_ckpt, ft_data, args, out_dir)
        training_logs.append(log_df)
        dfs, summaries = exp3.evaluate_pignn_days(
            runtime,
            exp3.CASE141_SCENARIO,
            case141_days,
            seed=seed,
            checkpoint_path=ckpt_path,
            max_steps=args.max_steps,
            no_cuda=args.no_cuda,
            screen_ranks=list(range(1, len(case141_days) + 1)),
        )
        for df, summary in zip(dfs, summaries):
            summary["scope"] = CASE141_FINETUNE_SCOPE
            summary["method"] = CASE141_FINETUNE_METHOD
            summary["ablation"] = CASE141_FINETUNE_ABLATION
            per_day_rows.append(summary)
            timeseries.append(df.assign(scope=CASE141_FINETUNE_SCOPE, method=CASE141_FINETUNE_METHOD))
        seed_rows.append(
            exp3.aggregate_scope(
                summaries,
                exp3.CASE141_SCENARIO,
                CASE141_FINETUNE_SCOPE,
                CASE141_FINETUNE_METHOD,
                ablation=CASE141_FINETUNE_ABLATION,
                seed=seed,
                train_info=train_info,
            )
        )

    ft_training = pd.concat(training_logs, ignore_index=True)
    existing_training = pd.read_csv(out_dir / "training_log.csv") if (out_dir / "training_log.csv").exists() else pd.DataFrame()
    _write_csv(pd.concat([existing_training, ft_training], ignore_index=True, sort=False), out_dir / "training_log.csv")

    existing_seed = pd.read_csv(out_dir / "seed_summary.csv") if (out_dir / "seed_summary.csv").exists() else pd.DataFrame()
    seed_df = pd.concat([existing_seed, pd.DataFrame(seed_rows)], ignore_index=True, sort=False)
    _write_csv(seed_df, out_dir / "seed_summary.csv")

    ft_mean = exp3.summarize_seed_mean(
        seed_df,
        exp3.CASE141_SCENARIO,
        CASE141_FINETUNE_SCOPE,
        CASE141_FINETUNE_METHOD,
        CASE141_FINETUNE_ABLATION,
    )
    existing_summary = pd.read_csv(out_dir / "summary.csv") if (out_dir / "summary.csv").exists() else pd.DataFrame()
    summary_df = pd.concat([existing_summary, pd.DataFrame([ft_mean])], ignore_index=True, sort=False)
    _write_csv(summary_df, out_dir / "summary.csv")

    existing_ablation = pd.read_csv(out_dir / "ablation_summary.csv") if (out_dir / "ablation_summary.csv").exists() else pd.DataFrame()
    ablation_df = pd.concat([existing_ablation, pd.DataFrame([ft_mean])], ignore_index=True, sort=False)
    _write_csv(ablation_df, out_dir / "ablation_summary.csv")

    existing_per_day = pd.read_csv(out_dir / "per_day_summary.csv") if (out_dir / "per_day_summary.csv").exists() else pd.DataFrame()
    _write_csv(pd.concat([existing_per_day, pd.DataFrame(per_day_rows)], ignore_index=True, sort=False), out_dir / "per_day_summary.csv")

    if timeseries:
        existing_ts = pd.read_csv(out_dir / "pignn_timeseries.csv") if (out_dir / "pignn_timeseries.csv").exists() else pd.DataFrame()
        _write_csv(pd.concat([existing_ts] + timeseries, ignore_index=True, sort=False), out_dir / "pignn_timeseries.csv")

    metadata_path = out_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata["case141_finetune"] = {
        "days": case141_days,
        "epochs": int(args.epochs),
        "seeds": seeds,
        "source": "full_physics_projection case33 checkpoints",
        "scope": CASE141_FINETUNE_SCOPE,
        "note": "Fine-tune uses case141 top3 days; compare separately from zero-shot.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    conclusion = exp3.conclusion_text(summary_df)
    exp3.write_readme(
        out_dir,
        summary_df,
        ablation_df,
        metadata.get("case33_train_days", []),
        metadata.get("case33_val_days", []),
        metadata.get("case33_test_top12_days", []),
        case141_days,
        conclusion,
        metadata,
    )
    build_case141_generalization_plot(summary_df, out_dir)
    exp3.write_docx_report(
        out_dir,
        summary_df,
        ablation_df,
        metadata.get("case33_train_days", []),
        metadata.get("case33_val_days", []),
        metadata.get("case33_test_top12_days", []),
        case141_days,
        conclusion,
    )
    export_dir = exp3.build_export_folder(out_dir)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] case141_finetune_export_dir={export_dir}", flush=True)
    print(pd.DataFrame([ft_mean]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
