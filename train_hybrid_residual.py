import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import torch as th
import yaml
from tensorboardX import SummaryWriter

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from environments.var_voltage_control.hybrid_voltage_control_env import HybridVoltageControl
from models.model_registry import Model
from utilities.trainer import PGTrainer
from utilities.util import convert, dict2str


SCENARIO = "case33_3min_final"
DEFAULT_OUT_DIR = ROOT_DIR / "analysis_outputs" / "case33_hybrid_residual_matd3_smoke"
DELTA_VTP_CONSTRAINTS = ("symmetric", "raise-only", "lower-only")
RESIDUAL_ACTION_MODES = ("delta_vtp", "delta_q_bias")

PHASE2_CONFIGS = {
    "default": {},
    "limited-q": {"droop_q_limit_ratio": 0.5},
    "earlier-watt": {"dcc_v_max": 1.03},
}


def _json_default(value):
    try:
        import numpy as np

        if isinstance(value, (np.floating, np.integer)):
            return value.item()
    except ImportError:
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unserializable value: {type(value)!r}")


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_configs(args):
    env_config = load_yaml(ROOT_DIR / "args" / "env_args" / "hybrid_voltage_control.yaml")["env_args"]
    data_path = env_config["data_path"].split("/")
    data_path[-1] = args.scenario
    env_config["data_path"] = "/".join(data_path)
    env_config["mode"] = "distributed"
    env_config["reset_action"] = False
    env_config["seed"] = args.seed
    env_config["episode_limit"] = max(args.max_steps + 1, 2)
    env_config["action_bias"] = 0.0
    env_config["action_scale"] = 1.0
    env_config["residual_action_mode"] = args.residual_action_mode
    env_config["delta_vtp_constraint"] = args.delta_vtp_constraint
    env_config["rho_v"] = args.rho_v
    env_config["rho_q"] = args.rho_q
    env_config["vtp_residual_min"] = args.vtp_min
    env_config["vtp_residual_max"] = args.vtp_max
    env_config["residual_action_weight"] = args.residual_action_weight
    env_config["over_voltage_weight"] = args.over_voltage_weight
    env_config["over_voltage_power"] = args.over_voltage_power
    env_config["dcc_max_iters"] = args.dcc_max_iters
    env_config["dcc_dropout_prob"] = args.dcc_dropout_prob
    env_config.update(PHASE2_CONFIGS[args.config])
    if args.voltage_weight is not None:
        env_config["voltage_weight"] = args.voltage_weight
    if args.curtailment_weight is not None:
        env_config["curtailment_weight"] = args.curtailment_weight
    if args.reactive_weight is not None:
        env_config["reactive_weight"] = args.reactive_weight
    if args.hybrid_line_weight is not None:
        env_config["hybrid_line_weight"] = args.hybrid_line_weight

    default_config = load_yaml(ROOT_DIR / "args" / "default.yaml")
    alg_config = load_yaml(ROOT_DIR / "args" / "alg_args" / "matd3.yaml")["alg_args"]
    alg_config = {**default_config, **alg_config}
    alg_config["cuda"] = bool(args.cuda)
    alg_config["train_episodes_num"] = args.episodes
    alg_config["max_steps"] = args.max_steps
    alg_config["save_model_freq"] = args.save_model_freq
    alg_config["batch_size"] = args.batch_size
    alg_config["replay_warmup"] = args.replay_warmup
    alg_config["behaviour_update_freq"] = args.update_freq
    alg_config["target_update_freq"] = args.target_update_freq
    alg_config["eval_freq"] = args.eval_freq
    alg_config["num_eval_episodes"] = args.num_eval_episodes
    alg_config["policy_update_epochs"] = args.policy_update_epochs
    alg_config["value_update_epochs"] = args.value_update_epochs
    alg_config["fixed_policy_std"] = args.fixed_policy_std
    alg_config["action_bias"] = env_config["action_bias"]
    alg_config["action_scale"] = env_config["action_scale"]
    return env_config, alg_config


def save_checkpoint(trainer, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    th.save({"model_state_dict": trainer.behaviour_net.state_dict()}, path)


def main():
    parser = argparse.ArgumentParser(description="Train residual MATD3 on the hybrid DCC environment.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--scenario", default=SCENARIO)
    parser.add_argument("--config", choices=sorted(PHASE2_CONFIGS.keys()), default="earlier-watt")
    parser.add_argument("--alias", default="residual-delta-vtp")
    parser.add_argument("--residual-action-mode", choices=RESIDUAL_ACTION_MODES, default="delta_vtp")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta-vtp-constraint", choices=DELTA_VTP_CONSTRAINTS, default="symmetric")
    parser.add_argument("--rho-v", type=float, default=0.01)
    parser.add_argument("--rho-q", type=float, default=0.0)
    parser.add_argument("--vtp-min", type=float, default=1.0)
    parser.add_argument("--vtp-max", type=float, default=1.05)
    parser.add_argument("--residual-action-weight", type=float, default=0.01)
    parser.add_argument("--over-voltage-weight", type=float, default=0.0)
    parser.add_argument("--over-voltage-power", type=float, default=1.0)
    parser.add_argument("--voltage-weight", type=float, default=None)
    parser.add_argument("--curtailment-weight", type=float, default=None)
    parser.add_argument("--reactive-weight", type=float, default=None)
    parser.add_argument("--hybrid-line-weight", type=float, default=None)
    parser.add_argument("--dcc-max-iters", type=int, default=5)
    parser.add_argument("--dcc-dropout-prob", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--replay-warmup", type=int, default=0)
    parser.add_argument("--update-freq", type=int, default=1)
    parser.add_argument("--target-update-freq", type=int, default=4)
    parser.add_argument("--eval-freq", type=int, default=20)
    parser.add_argument("--num-eval-episodes", type=int, default=1)
    parser.add_argument("--policy-update-epochs", type=int, default=1)
    parser.add_argument("--value-update-epochs", type=int, default=1)
    parser.add_argument("--fixed-policy-std", type=float, default=0.2)
    parser.add_argument("--save-model-freq", type=int, default=1)
    parser.add_argument("--cuda", action="store_true")
    argv = parser.parse_args()

    env_config, alg_config = build_configs(argv)
    argv.out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        env = HybridVoltageControl(env_config)

    alg_config["agent_num"] = env.get_num_of_agents()
    alg_config["obs_size"] = env.get_obs_size()
    alg_config["action_dim"] = env.get_total_actions()
    train_args = convert(alg_config)

    log_name = "-".join(
        [
            "hybrid_residual",
            argv.scenario,
            "distributed",
            "matd3",
            argv.config,
            argv.alias,
        ]
    )
    model_dir = argv.out_dir / "model_save" / log_name
    tb_dir = argv.out_dir / "tensorboard" / log_name
    model_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    with open(tb_dir / "log.txt", "w", encoding="utf-8") as f:
        f.write(dict2str(alg_config, "alg_params") + "\n")
        f.write(dict2str(env_config, "env_params") + "\n")

    with open(argv.out_dir / "config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "env_config": env_config,
                "alg_config": alg_config,
                "log_name": log_name,
                "model_dir": str(model_dir),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger = SummaryWriter(str(tb_dir))
    trainer = PGTrainer(train_args, Model["matd3"], env, logger)
    last_stat = {}
    try:
        for episode in range(train_args.train_episodes_num):
            stat = {}
            trainer.run(stat, episode)
            trainer.logging(stat)
            last_stat = stat
            if episode % train_args.save_model_freq == train_args.save_model_freq - 1:
                trainer.print_info(stat)
                save_checkpoint(trainer, model_dir / "model.pt")
                save_checkpoint(trainer, argv.out_dir / "model.pt")
                print("The model is saved!")
    finally:
        save_checkpoint(trainer, model_dir / "model.pt")
        save_checkpoint(trainer, argv.out_dir / "model.pt")
        logger.close()

    with open(argv.out_dir / "last_train_stat.json", "w", encoding="utf-8") as f:
        json.dump(last_stat, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"Final model: {argv.out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
