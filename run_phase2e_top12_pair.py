from pathlib import Path

import pandas as pd

from run_phase2e_gated_q_compensation import (
    gated_policy_specs,
    run_batch_sweep,
    write_summary,
)


def main():
    base = Path("analysis_outputs/case33_hybrid_gated_q_compensation_phase2e")
    specs = gated_policy_specs(0.05)
    selected = [s for s in specs if s["policy"] in ("none", "voltage_proportional_k1_bmax0p2")]
    top12 = run_batch_sweep(
        base,
        selected,
        top_k=12,
        dcc_max_iters=3,
        comm_dropout=0.5,
        seed=0,
        max_steps=480,
        table_prefix="best_vs_degraded_gated_delta_q_top12",
    )
    top12.to_csv(base / "phase2e_top12_best_vs_degraded.csv", index=False)
    top12[top12["gated_policy"] == "voltage_proportional_k1_bmax0p2"].to_csv(
        base / "phase2e_top12_best_policy.csv",
        index=False,
    )

    sweep = pd.read_csv(base / "gated_delta_q_sweep_table.csv")
    comparison = pd.read_csv(base / "phase2e_top3_comparison.csv")
    best = sweep[(sweep["scope"] == "top3") & (sweep["gated_policy"] == "voltage_proportional_k1_bmax0p2")].iloc[0].to_dict()
    write_summary(base, sweep, comparison, best, top12)
    print(top12.to_string(index=False))


if __name__ == "__main__":
    main()
