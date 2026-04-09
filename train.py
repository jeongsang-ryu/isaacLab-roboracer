"""Train F1Tenth racing agent with PPO + Multimodal (LiDAR + Camera).

Run:
  cd /home/js/isaacworkspace/f1tenth_rl
  conda run -n isaaclab --no-capture-output python train.py [--num_envs 16] [--max_iterations 1000]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--max_iterations", type=int, default=1000)
parser.add_argument("--no_camera", action="store_true", help="Disable camera (LiDAR only)")
parser.add_argument("--resume", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = not args.no_camera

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
    """Placeholder — actual policy is registered via class_name."""
    class_name: str = "MultimodalActorCritic"
    init_noise_std: float = 0.3
    noise_std_type: str = "log"
    actor_obs_normalization: bool = True
    critic_obs_normalization: bool = False
    # Not used by multimodal but required by runner
    actor_hidden_dims: list = [256, 256, 128]
    critic_hidden_dims: list = [256, 256, 128]
    activation: str = "elu"


@configclass
class LidarOnlyPolicyCfg:
    """Standard MLP policy for LiDAR-only mode."""
    class_name: str = "ActorCritic"
    init_noise_std: float = 1.0
    noise_std_type: str = "scalar"
    actor_obs_normalization: bool = True
    critic_obs_normalization: bool = True
    actor_hidden_dims: list = [256, 256, 128]
    critic_hidden_dims: list = [256, 256, 128]
    activation: str = "elu"


@configclass
class F1TenthRunnerCfg(RslRlOnPolicyRunnerCfg):
    seed: int = 42
    device: str = "cuda:0"
    num_steps_per_env: int = 48
    max_iterations: int = 1000
    save_interval: int = 50
    experiment_name: str = "f1tenth_multimodal"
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
    use_camera = not args.no_camera

    env_cfg = F1TenthEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 15.0
    env_cfg.use_camera = use_camera

    print(f"\n[INFO] Mode: {'Multimodal (LiDAR + Camera)' if use_camera else 'LiDAR only'}")
    print(f"[INFO] Creating F1Tenth env with {args.num_envs} envs...")

    env = F1TenthEnv(env_cfg)

    runner_cfg = F1TenthRunnerCfg()
    runner_cfg.max_iterations = args.max_iterations
    runner_cfg.resume = args.resume

    if not use_camera:
        runner_cfg.experiment_name = "f1tenth_lidar_only"
        runner_cfg.obs_groups = {"policy": ["policy"], "critic": ["policy"]}
        runner_cfg.policy = LidarOnlyPolicyCfg()
        runner_cfg.algorithm.learning_rate = 3e-4

    env_wrapper = RslRlVecEnvWrapper(env)

    # Register custom policy class in rsl_rl's namespace so eval() can find it
    if use_camera:
        from models.multimodal_ac import MultimodalActorCritic
        import rsl_rl.modules
        rsl_rl.modules.MultimodalActorCritic = MultimodalActorCritic
        # Also inject into the runner module's namespace
        import rsl_rl.runners.on_policy_runner as runner_mod
        runner_mod.MultimodalActorCritic = MultimodalActorCritic

    runner = OnPolicyRunner(env_wrapper, runner_cfg.to_dict(), log_dir=LOG_DIR, device=runner_cfg.device)

    print(f"[INFO] Starting PPO for {args.max_iterations} iters...")
    print(f"[INFO] Logs: {LOG_DIR}/{runner_cfg.experiment_name}")

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    print(f"\n[SUCCESS] Training complete!")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
