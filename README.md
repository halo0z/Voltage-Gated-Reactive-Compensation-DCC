# Voltage-Gated Constraint-Aware Reactive Compensation for Photovoltaic Inverters under Communication-Limited Consensus Control

Official code and experiment data for the paper:

> **Yige Peng, Chunwei Gong, Sheng Wang, Peng Zhao, Tianjun Jing.**
> *Voltage-Gated Constraint-Aware Reactive Compensation for Photovoltaic Inverters under Communication-Limited Consensus Control.*
> IET Generation, Transmission & Distribution, 2026 (under review).

This repository implements a **voltage-deadband-triggered, constraint-aware gated reactive compensation layer** that repairs the residual over-voltage left by **communication-limited distributed consensus control (DCC)** of photovoltaic (PV) inverters in high-PV-penetration distribution networks.

---

## ✨ Highlights

- A **gated reactive compensation layer** that uses the degraded DCC command as a baseline action, activates only when the local voltage exceeds its upper limit, bounds the residual by the instantaneous inverter reactive capability, and projects the final command into the feasible interval.
- On the **case33 top12** high-voltage stress set: high-voltage steps **1148 → 0**, maximum voltage **1.0779 → 1.0500 p.u.**, with active-power curtailment unchanged.
- **case141 top3** extension: high-voltage steps **385 → 7** (−98.18 %).
- Communication-limit and parameter sweeps delineate the effective interval; physics-informed graph neural network (PI-GNN) comparison experiments show the explicit constraint-aware layer outperforms the tested learning-based residual.

---

## 📁 Repository Structure

```
.
├── environments/                 # Active voltage control environment (MAPDN-based)
│   └── var_voltage_control/
│       ├── controllers/          # DCC, Volt/Var-Watt droop, gated delta-q compensator  <-- proposed layer
│       ├── hybrid_voltage_control_env.py
│       └── voltage_control_env.py
├── agents/ critics/ models/      # MARL actor/critic/algorithm modules
├── learning_algorithms/          # DDPG / PPO training loops
├── utilities/                    # trainer, tester, replay buffer
├── args/                         # YAML configs (env_args, alg_args)
│
├── run_hybrid_dcc_baseline.py            # Degraded & full DCC baseline
├── run_phase2e_gated_q_compensation.py   # PROPOSED gated reactive compensation
├── run_exp1_robustness_sweep.py          # Experiment 1: communication-limit & parameter sweep
├── run_exp2_pignn_residual_baseline.py   # Experiment 2: PI-GNN residual baseline
├── run_exp3_pignn_safety_projection.py   # Experiment 3: PI-GNN safety projection (main ablation)
├── run_exp3_case141_finetune.py          # Experiment 3: case141 fine-tune
├── run_case33_final_reference_outputs.py # case33 full-DCC reference
├── run_case141_feasibility.py            # case141 feasibility check
│
├── checkpoints/                 # Pre-trained PI-GNN weights (exp2 & exp3, ~1.7 MB)
│   ├── exp2_pignn_baseline/
│   └── exp3_pignn_safety_projection/
├── results/                     # Exported tables, figures, CSVs (reproduce paper outputs)
│   ├── exp2_pignn_baseline/
│   └── exp3_pignn_safety_projection/
│
├── tests/                       # Unit / smoke tests
├── traditional_control/         # MATLAB droop & OPF (MATPOWER)
├── environment.yml              # conda environment (Linux)
├── environment_win.yml          # conda environment (Windows)
└── requirements.txt             # pip alternative
```

---

## 🔧 Installation

**Python 3.10** is required.

### Option A — conda (recommended, matches the original MAPDN environment)
```bash
conda env create -f environment.yml        # Linux
conda env create -f environment_win.yml    # Windows (run as Administrator)
conda activate MAPDN
```

### Option B — pip
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For GPU acceleration, install PyTorch manually, e.g.:
```bash
pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

---

## 📦 Data

The environment is driven by a large public dataset that is **not bundled in this repository** (≈10 GB). Download it once and place it as shown:

1. Download `voltage_control_data.zip` from
   <https://huggingface.co/datasets/hsvgbkhgbv/Multi-Agent-Power-Distribution-Networks/resolve/main/voltage_control_data.zip>
2. Unzip; you will get three folders: `case33_3min_final`, `case141_3min_final`, `case322_3min_final`.
3. Move them into:
   ```
   environments/var_voltage_control/data/
   ```

This dataset is the **MAPDN** benchmark released by Wang, Xu, Gu, Song & Green (NeurIPS 2021):
<https://github.com/Future-Power-Networks/MAPDN>

The network topologies are the public **IEEE 33-bus** and **IEEE 141-bus** radial distribution test feeders.

---

## 🚀 Quick Start

### Reproduce the proposed gated compensation (case33 top12)
```bash
python run_phase2e_gated_q_compensation.py --scenario case33_3min_final --mode distributed
```

### Reproduce the degraded / full DCC baseline
```bash
python run_hybrid_dcc_baseline.py --scenario case33_3min_final --max-iter 3 --dropout 0.5   # degraded
python run_hybrid_dcc_baseline.py --scenario case33_3min_final --max-iter 20 --dropout 0.0  # full
```

### Experiment 1 — communication-limit & parameter sweep
```bash
python run_exp1_robustness_sweep.py
```

### Experiment 2 — PI-GNN residual baseline
Pre-trained checkpoints are provided under `checkpoints/exp2_pignn_baseline/`:
```bash
python run_exp2_pignn_residual_baseline.py --eval-only
```

### Experiment 3 — PI-GNN safety projection (ablation) + case141 fine-tune
```bash
python run_exp3_pignn_safety_projection.py --eval-only
python run_exp3_case141_finetune.py --eval-only
```

All figures and tables in the paper can be regenerated from the CSVs under `results/`.

---

## 📊 Key Results (case33 top12)

| Method | Mean out-of-band /% | Max voltage /p.u. | HV steps | Curtailment /MWh |
|---|---|---|---|---|
| Degraded DCC | 2.3195 | 1.0779 | 1148 | 62.7624 |
| **Proposed gated compensation** | **0.0463** | **1.0500** | **0** | **62.7624** |
| PI-GNN baseline | 0.0507 | 1.0500 | 7.33 | 62.7624 |
| PI-GNN + projection | 0.0473 | 1.0500 | 2.67 | 62.7624 |
| Full DCC reference | 0.0089 | 1.0475 | 0 | 17.7859 |

---

## 📄 Citation

If you use this code, please cite our paper and the original MAPDN benchmark:

```bibtex
@article{Peng2026GatedCompensation,
  title   = {Voltage-Gated Constraint-Aware Reactive Compensation for Photovoltaic Inverters under Communication-Limited Consensus Control},
  author  = {Peng, Yige and Gong, Chunwei and Wang, Sheng and Zhao, Peng and Jing, Tianjun},
  journal = {IET Generation, Transmission \& Distribution},
  year    = {2026},
  note    = {Under review}
}

@inproceedings{wang2021mapdn,
  title     = {Multi-Agent Reinforcement Learning for Active Voltage Control on Power Distribution Networks},
  author    = {Wang, Jianhong and Xu, Wangkun and Gu, Yunjie and Song, Wenbin and Green, Tim C.},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {3271--3284},
  year      = {2021}
}
```

---

## 📬 Contact

**Corresponding author:** Tianjun Jing — `jtjy11@cau.edu.cn`
College of Information and Electrical Engineering, China Agricultural University, Beijing, China.

---

## 📝 License

This work extends the open-source [MAPDN](https://github.com/Future-Power-Networks/MAPDN) environment. See [LICENSE](LICENSE) for terms.
