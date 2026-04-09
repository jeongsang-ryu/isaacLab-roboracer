"""F1Tenth Racing RL Environment for Isaac Lab.

DirectRLEnv with:
  - Observation: LiDAR (downsampled distances) + vehicle state (speed, steering)
  - Action: [steering_angle, target_speed]
  - Reward: progress along centerline + speed bonus - collision penalty - steering smoothness
  - Termination: collision with wall or timeout
"""

from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg, save_images_to_file
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

# Add parent dir to path for sensor imports
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sensors.mid360_pattern_cfg import Mid360PatternCfg

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
USD_PATH = os.path.join(ASSET_DIR, "f1tenth_mid360", "f1tenth_mid360.usd")
TRACKS_DIR = "/home/js/End2Race/f1tenth_racetracks"

WHEEL_RADIUS = 0.0365
MAX_STEER = 0.6  # rad (from URDF joint limit)


@configclass
class F1TenthEnvCfg(DirectRLEnvCfg):
    """Configuration for the F1Tenth racing environment."""

    # Environment
    decimation = 2
    episode_length_s = 15.0  # shorter episodes for faster learning

    # Simulation
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=decimation,
        device="cuda:0",
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=16,
        env_spacing=0.0,  # all envs share same track
        replicate_physics=True,
    )

    # Track
    track_name: str = "Austin"
    wall_height: float = 0.5

    # Robot
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True, max_linear_velocity=20.0,
                max_angular_velocity=2000.0, max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16, solver_velocity_iteration_count=8,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05)),
        actuators={
            "steering": ImplicitActuatorCfg(
                joint_names_expr=["front_.*_steering_joint"],
                effort_limit_sim=50.0, stiffness=200.0, damping=20.0,
            ),
            "drive": ImplicitActuatorCfg(
                joint_names_expr=["rear_.*_wheel_joint"],
                effort_limit_sim=500.0, stiffness=0.0, damping=200.0,
            ),
            "front_wheels": ImplicitActuatorCfg(
                joint_names_expr=["front_.*_wheel_joint"],
                effort_limit_sim=0.0, stiffness=0.0, damping=0.5,
            ),
        },
    )

    # LiDAR
    num_lidar_bins: int = 360  # downsample 20K rays to 360 angular bins
    lidar_max_range: float = 30.0

    lidar_cfg: RayCasterCfg = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        update_period=0.0,
        offset=RayCasterCfg.OffsetCfg(pos=(0.05, 0.0, 0.2)),
        pattern_cfg=Mid360PatternCfg(
            points_per_frame=20000, frame_index=0, downsample=4,
        ),
        max_distance=40.0,
        mesh_prim_paths=["/World/envs/env_0/Track/mesh"],  # cloned track mesh
    )

    # Camera (env root for RTX rendering)
    use_camera: bool = True
    camera_width: int = 160
    camera_height: int = 90

    camera_cfg: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/FrontCamera",
        update_period=0.0,
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.122, 0.0, 0.257),  # camera_link position
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=44.73, clipping_range=(0.01, 300.0)),
        data_types=["rgb"],
        width=160,
        height=90,
    )

    # Action: [steering (-1..1), speed (0..1)]
    action_space = 2
    # Observation: "policy" = lidar + state (362), "camera" = (3, 90, 160)
    observation_space = 362  # policy obs dim (lidar+state)
    state_space = 0

    # Action scaling
    max_speed: float = 5.0  # m/s
    min_speed: float = 0.0

    # Reward weights — racing: fast + survive
    speed_weight: float = 1.0           # go fast
    alive_weight: float = 0.5           # survive each step
    wall_hit_penalty: float = -50.0     # big one-time penalty for wall proximity
    wall_hit_threshold: float = 0.15    # meters
    off_track_threshold: float = 2.0
    collision_dist_threshold: float = 0.08

    def __post_init__(self):
        super().__post_init__()
        self.observation_space = self.num_lidar_bins + 2  # lidar + speed + steer


class F1TenthEnv(DirectRLEnv):
    """F1Tenth racing environment using Isaac Lab DirectRLEnv."""

    cfg: F1TenthEnvCfg

    def __init__(self, cfg: F1TenthEnvCfg, render_mode: str | None = None, **kwargs):
        # Load centerline before super().__init__ (which calls _setup_scene)
        self._load_track_data(cfg.track_name)

        super().__init__(cfg, render_mode, **kwargs)

        # Find joint indices
        self._steer_ids = [i for i, n in enumerate(self.robot.joint_names) if "steering" in n]
        self._drive_ids = [i for i, n in enumerate(self.robot.joint_names) if "rear" in n and "wheel" in n]

        # State tracking (per env)
        self._prev_progress = torch.zeros(self.num_envs, device=self.device)
        self._total_progress = torch.zeros(self.num_envs, device=self.device)
        self._prev_action = torch.zeros(self.num_envs, 2, device=self.device)
        self._min_lidar_dist = torch.ones(self.num_envs, device=self.device) * 10.0

        # Centerline data on GPU
        self._centerline_gpu = torch.tensor(self._centerline, device=self.device, dtype=torch.float32)
        self._cum_lengths_gpu = torch.tensor(self._cum_lengths, device=self.device, dtype=torch.float32)

    def _load_track_data(self, track_name: str):
        """Load centerline for progress tracking."""
        csv_path = os.path.join(TRACKS_DIR, track_name, f"{track_name}_centerline.csv")
        data = np.loadtxt(csv_path, delimiter=",", comments="#")
        self._centerline = data[:, :2].astype(np.float32)

        # Compute cumulative lengths
        diffs = np.diff(self._centerline, axis=0)
        lengths = np.sqrt((diffs ** 2).sum(axis=1))
        self._cum_lengths = np.zeros(len(self._centerline), dtype=np.float32)
        self._cum_lengths[1:] = np.cumsum(lengths)
        self._total_length = float(self._cum_lengths[-1])

    def _setup_scene(self):
        """Setup scene with robot, track, ground, LiDAR, and lights."""
        from envs.track_builder import spawn_track
        from isaacsim.core.api.objects import GroundPlane
        from pxr import UsdShade, UsdPhysics, Gf, Sdf
        from sensors.mid360_pattern_cfg import Mid360PatternCfg

        # Robot
        self.robot = Articulation(self.cfg.robot_cfg)

        # LiDAR
        self.lidar = RayCaster(self.cfg.lidar_cfg)

        # Camera
        if self.cfg.use_camera:
            self.camera = TiledCamera(self.cfg.camera_cfg)

        # Ground with friction (global — shared by all envs)
        GroundPlane("/World/ground", size=500, z_position=0)
        stage = self.sim.stage
        gp_col = stage.GetPrimAtPath("/World/ground/collisionPlane")
        if gp_col:
            phys_mat = UsdShade.Material.Define(stage, "/World/ground/PhysMat")
            p_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
            p_api.CreateStaticFrictionAttr(1.0)
            p_api.CreateDynamicFrictionAttr(1.0)
            p_api.CreateRestitutionAttr(0.0)
            binding = UsdShade.MaterialBindingAPI.Apply(gp_col)
            binding.Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

        # Track — spawn inside env_0 so it gets cloned with the environment
        track_prim_path = "/World/envs/env_0/Track"
        spawn_track(track_prim_path, track_name=self.cfg.track_name, wall_height=self.cfg.wall_height)

        # Track material
        mp = stage.GetPrimAtPath(f"{track_prim_path}/mesh")
        if mp:
            mat = UsdShade.Material.Define(stage, f"{track_prim_path}/Mat")
            sh = UsdShade.Shader.Define(stage, f"{track_prim_path}/Mat/S")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.45, 0.5))
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mp).Bind(mat)

        # Clone environments (copies robot + track into env_1, env_2, ...)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        # Register with scene
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["lidar"] = self.lidar
        if self.cfg.use_camera:
            self.scene.sensors["camera"] = self.camera

        # Lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process actions: [steering (-1..1), speed (0..1)]."""
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        """Apply steering and drive velocity to the robot."""
        steer_cmd = self.actions[:, 0] * MAX_STEER  # scale to ±0.6 rad
        # Map action[-1..1] → speed[0..max_speed]
        speed_normalized = (self.actions[:, 1] + 1.0) * 0.5  # -1→0, +1→1
        speed_cmd = speed_normalized.clamp(0, 1) * self.cfg.max_speed
        wheel_vel = speed_cmd / WHEEL_RADIUS  # convert to angular velocity

        # Set steering position targets
        n_joints = self.robot.num_joints
        steer_targets = torch.zeros(self.num_envs, n_joints, device=self.device)
        for idx in self._steer_ids:
            steer_targets[:, idx] = steer_cmd
        self.robot.set_joint_position_target(steer_targets)

        # Set drive velocity targets
        vel_targets = torch.zeros(self.num_envs, n_joints, device=self.device)
        for idx in self._drive_ids:
            vel_targets[:, idx] = wheel_vel
        self.robot.set_joint_velocity_target(vel_targets)

    def _get_observations(self) -> dict:
        """Observation: normalized LiDAR distances + speed + steering angle."""
        # LiDAR: ray_hits_w is (num_envs, num_rays, 3) in world frame
        lidar_hits = self.lidar.data.ray_hits_w
        robot_pos = self.robot.data.root_pos_w  # (num_envs, 3)

        # Compute distances from robot to hit points
        rel_hits = lidar_hits - robot_pos.unsqueeze(1)  # (N, R, 3)
        distances = torch.norm(rel_hits, dim=-1)  # (N, R)

        # Downsample to num_lidar_bins by taking min distance in each bin
        num_rays = distances.shape[1]
        bin_size = num_rays // self.cfg.num_lidar_bins
        if bin_size > 1:
            # Reshape and take min per bin (closest obstacle)
            trimmed = distances[:, :bin_size * self.cfg.num_lidar_bins]
            binned = trimmed.reshape(self.num_envs, self.cfg.num_lidar_bins, bin_size)
            lidar_obs = binned.min(dim=-1).values
        else:
            lidar_obs = distances[:, :self.cfg.num_lidar_bins]

        # Normalize to [0, 1]
        lidar_obs = (lidar_obs.clamp(0, self.cfg.lidar_max_range) / self.cfg.lidar_max_range)

        # Vehicle state
        lin_vel = self.robot.data.root_lin_vel_w  # (N, 3)
        speed = torch.norm(lin_vel[:, :2], dim=-1, keepdim=True)  # (N, 1)
        speed_norm = speed / self.cfg.max_speed

        # Current steering angle (average of both steering joints)
        joint_pos = self.robot.data.joint_pos
        steer_angle = torch.zeros(self.num_envs, 1, device=self.device)
        for idx in self._steer_ids:
            steer_angle += joint_pos[:, idx:idx+1]
        steer_angle /= len(self._steer_ids)
        steer_norm = steer_angle / MAX_STEER

        # Concatenate: [lidar(360), speed(1), steer(1)]
        policy_obs = torch.cat([lidar_obs, speed_norm, steer_norm], dim=-1)

        result = {"policy": policy_obs}

        # Camera observation (if enabled)
        if self.cfg.use_camera:
            cam_data = self.camera.data.output.get("rgb")
            if cam_data is not None:
                # (B, H, W, C) → keep as is, MultimodalActorCritic handles permutation
                # Normalize to [0, 1] float
                cam_obs = cam_data.float()
                if cam_obs.max() > 1.0:
                    cam_obs = cam_obs / 255.0
                result["camera"] = cam_obs
            else:
                # Fallback: zero image
                result["camera"] = torch.zeros(
                    self.num_envs, self.cfg.camera_height, self.cfg.camera_width, 3,
                    device=self.device, dtype=torch.float32,
                )

        return result

    def _compute_progress(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute progress, nearest_idx, and dist_to_centerline."""
        pos_xy = self.robot.data.root_pos_w[:, :2]  # (N, 2)

        diffs = pos_xy.unsqueeze(1) - self._centerline_gpu.unsqueeze(0)  # (N, M, 2)
        dists = torch.norm(diffs, dim=-1)  # (N, M)
        nearest_idx = dists.argmin(dim=-1)  # (N,)
        dist_to_center = dists[torch.arange(self.num_envs, device=self.device), nearest_idx]

        progress = self._cum_lengths_gpu[nearest_idx]
        return progress, nearest_idx, dist_to_center

    def _get_rewards(self) -> torch.Tensor:
        """Racing reward: go fast + survive + avoid walls."""
        # LiDAR min distance
        lidar_hits = self.lidar.data.ray_hits_w
        robot_pos = self.robot.data.root_pos_w
        rel_hits = lidar_hits - robot_pos.unsqueeze(1)
        distances = torch.norm(rel_hits, dim=-1)
        self._min_lidar_dist = distances.min(dim=-1).values

        # 1. Speed: go fast
        speed = torch.norm(self.robot.data.root_lin_vel_w[:, :2], dim=-1)
        speed_r = self.cfg.speed_weight * speed

        # 2. Alive: reward for surviving (forces learning to steer)
        alive_r = self.cfg.alive_weight * torch.ones(self.num_envs, device=self.device)

        # 3. Wall hit: big penalty
        wall_hit = (self._min_lidar_dist < self.cfg.wall_hit_threshold).float()
        wall_r = self.cfg.wall_hit_penalty * wall_hit

        reward = speed_r + alive_r + wall_r

        self._prev_action = self.actions.clone()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Termination: wall collision or off-track. Truncation: timeout."""
        root_pos = self.robot.data.root_pos_w

        # 1. Fell through ground or flipped
        fallen = root_pos[:, 2] < -0.1

        # 2. Off track
        pos_xy = root_pos[:, :2]
        diffs = pos_xy.unsqueeze(1) - self._centerline_gpu.unsqueeze(0)
        min_dist = torch.norm(diffs, dim=-1).min(dim=-1).values
        off_track = min_dist > self.cfg.off_track_threshold

        # 3. Wall collision (LiDAR too close)
        wall_collision = self._min_lidar_dist < self.cfg.collision_dist_threshold

        terminated = fallen | off_track | wall_collision

        # Truncation: timeout only
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        truncated = time_out

        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None):
        """Reset specific environments to random positions on the track."""
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        num_reset = len(env_ids)

        # Random start position along centerline
        n_pts = len(self._centerline)
        random_idx = torch.randint(0, n_pts, (num_reset,), device=self.device)

        # Get position from centerline
        start_xy = self._centerline_gpu[random_idx]  # (num_reset, 2)

        # Compute heading from centerline direction
        next_idx = (random_idx + 1) % n_pts
        direction = self._centerline_gpu[next_idx] - start_xy
        heading = torch.atan2(direction[:, 1], direction[:, 0])

        # Build root state
        default_state = self.robot.data.default_root_state[env_ids].clone()
        default_state[:, 0] = start_xy[:, 0] + self.scene.env_origins[env_ids, 0]
        default_state[:, 1] = start_xy[:, 1] + self.scene.env_origins[env_ids, 1]
        default_state[:, 2] = 0.05  # slightly above ground

        # Set orientation from heading (quaternion: w, x, y, z for rotation about Z)
        default_state[:, 3] = torch.cos(heading / 2)  # w
        default_state[:, 4] = 0.0  # x
        default_state[:, 5] = 0.0  # y
        default_state[:, 6] = torch.sin(heading / 2)  # z

        # Zero velocity
        default_state[:, 7:] = 0.0

        # Write to sim
        self.robot.write_root_pose_to_sim(default_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_state[:, 7:], env_ids)

        # Reset joints
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Reset tracking state
        self._prev_progress[env_ids] = self._cum_lengths_gpu[random_idx]
        self._total_progress[env_ids] = 0.0
        self._prev_action[env_ids] = 0.0
