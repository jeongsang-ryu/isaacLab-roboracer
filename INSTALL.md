# F1Tenth Head-to-Head Racing RL Environment

## Prerequisites

1. **NVIDIA GPU**: RTX 3080+ with 16GB+ VRAM recommended
2. **Isaac Sim 5.1**: Install from NVIDIA Omniverse
3. **Isaac Lab**: Latest main branch (v0.54.3+, needs MultiMeshRayCaster)

## Installation

### Step 1: Install Isaac Sim & Isaac Lab

Follow official guides:
- Isaac Sim: https://docs.omniverse.nvidia.com/isaacsim/latest/installation/
- Isaac Lab: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/

Make sure Isaac Lab is on the **main branch** (not a release tag):
```bash
cd /path/to/IsaacLab
git checkout main
git pull origin main
pip install -e source/isaaclab
```

### Step 2: Clone this repo

```bash
cd /path/to/your/workspace
git clone <repo-url> f1tenth_rl
```

### Step 3: Download track data

```bash
# Clone the f1tenth racetracks repository
git clone https://github.com/f1tenth/f1tenth_racetracks.git /path/to/f1tenth_racetracks
```

Update the path in `envs/duct_track_builder.py` and `envs/f1tenth_race_env.py`:
```python
TRACKS_DIR = "/path/to/f1tenth_racetracks"
```

### Step 4: Verify

```bash
conda activate isaaclab

# Quick test (headless, no camera)
python -c "
import sys; sys.path.insert(0, '.')
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=False).app
from envs.f1tenth_race_env import F1TenthRaceEnv, F1TenthRaceEnvCfg
import torch
cfg = F1TenthRaceEnvCfg(); cfg.scene.num_envs = 2; cfg.use_camera = False
env = F1TenthRaceEnv(cfg); obs, _ = env.reset()
print(f'OK! obs shape: {obs[\"policy\"].shape}')
env.close(); app.close()
"

# GUI demo (8 envs, full sensors)
python demo_race_gui.py
```

## Environment Details

- **Vehicles**: 2 per env (ego + opponent)
- **Track**: Duct track (dual orange pipes + black ribs)
- **LiDAR**: Mid360 3D pattern, 5000 rays via MultiMeshRayCaster
  - Detects static environment AND dynamic opponent
- **Cameras**: Front + Rear, 640x480 RGB
- **Action**: [steering (-1..1), speed (-1..1)]
- **Observation**: 360 LiDAR bins + speed + steering + (optional) camera images
- **Reward**: speed + alive - wall_penalty

## GPU Memory Usage (RTX 4080 Super 16GB)

| Config | GPU Usage | Max Envs |
|--------|-----------|----------|
| LiDAR only, no camera | ~5.4 GB (4 envs) | ~16 |
| LiDAR + 2 cameras (640x480) | ~8.6 GB (8 envs) | ~8-10 |
