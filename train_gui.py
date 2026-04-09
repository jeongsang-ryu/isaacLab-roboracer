"""Train with GUI: watch multiple vehicles learning to race in real-time.

Run:
  cd /home/js/isaacworkspace/f1tenth_rl
  conda run -n isaaclab --no-capture-output python train_gui.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--max_iterations", type=int, default=500)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = False       # GUI mode!
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from envs.f1tenth_env import F1TenthEnv, F1TenthEnvCfg

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


@configclass
class MultimodalPolicyCfg:
    class_name: str = "MultimodalActorCritic"
    init_noise_std: float = 0.3
    noise_std_type: str = "log"
    actor_obs_normalization: bool = True
    critic_obs_normalization: bool = False
    actor_hidden_dims: list = [256, 256, 128]
    critic_hidden_dims: list = [256, 256, 128]
    activation: str = "elu"


@configclass
class GUITrainRunnerCfg(RslRlOnPolicyRunnerCfg):
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 48
    max_iterations: int = 500
    save_interval: int = 50
    experiment_name: str = "f1tenth_gui_train"
    logger: str = "tensorboard"

    obs_groups: dict = {
        "policy": ["policy", "camera"],
        "critic": ["policy", "camera"],
    }

    policy: MultimodalPolicyCfg = MultimodalPolicyCfg()

    algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=8,
        learning_rate=1e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.02,
        desired_kl=0.01,
        max_grad_norm=0.5,
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


def main():
    env_cfg = F1TenthEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 15.0
    env_cfg.use_camera = True

    print(f"\n[INFO] GUI Training: {args.num_envs} vehicles on Austin track")
    print(f"[INFO] You can watch the vehicles learning in real-time!")

    env = F1TenthEnv(env_cfg)

    runner_cfg = GUITrainRunnerCfg()
    runner_cfg.max_iterations = args.max_iterations

    env_wrapper = RslRlVecEnvWrapper(env)

    # Register multimodal policy
    from models.multimodal_ac import MultimodalActorCritic
    import rsl_rl.runners.on_policy_runner as runner_mod
    runner_mod.MultimodalActorCritic = MultimodalActorCritic

    runner = OnPolicyRunner(env_wrapper, runner_cfg.to_dict(), log_dir=LOG_DIR, device=runner_cfg.device)

    print(f"[INFO] Starting training for {args.max_iterations} iterations...")
    print(f"[INFO] Look at the Isaac Sim window to see vehicles racing!\n")

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    print(f"\n[SUCCESS] Training done!")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
