"""GUI demo: F1TenthRaceEnv with 8 envs, 2 vehicles each, full sensors."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=False, enable_cameras=True)
simulation_app = app_launcher.app

from envs.f1tenth_race_env import F1TenthRaceEnv, F1TenthRaceEnvCfg
import numpy as np, math

cfg = F1TenthRaceEnvCfg()
cfg.scene.num_envs = 8
cfg.use_camera = True

print("[INFO] Creating F1TenthRaceEnv: 8 envs, 16 vehicles, Mid360 LiDAR, 2x cameras 640x480")
env = F1TenthRaceEnv(cfg)
obs, _ = env.reset()
print(f"[INFO] policy: {obs['policy'].shape} | front_cam: {obs['front_camera'].shape} | rear_cam: {obs['rear_camera'].shape}")
print("[INFO] Watch the GUI! Ctrl+C to stop.\n")

step = 0
try:
    while simulation_app.is_running():
        actions = torch.zeros(8, 2, device="cuda:0")
        actions[:, 0] = 0.1 * math.sin(step * 0.01)  # gentle steering
        actions[:, 1] = 0.5  # moderate speed

        obs, reward, terminated, truncated, info = env.step(actions)

        if step % 500 == 0:
            ep = env.ego.data.root_pos_w[0].cpu().numpy()
            op = env.opp.data.root_pos_w[0].cpu().numpy()
            spd = torch.norm(env.ego.data.root_lin_vel_w[0, :2]).item()
            dist = np.linalg.norm(ep[:2] - op[:2])
            print(f"  step {step:5d} | ego=({ep[0]:.1f},{ep[1]:.1f}) spd={spd:.1f} | "
                  f"opp=({op[0]:.1f},{op[1]:.1f}) | dist={dist:.1f}m | r={reward[0]:.2f}")

        step += 1
except KeyboardInterrupt:
    print("\nStopped.")

env.close()
simulation_app.close()
