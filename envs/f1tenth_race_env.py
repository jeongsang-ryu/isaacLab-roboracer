"""F1Tenth Head-to-Head Racing RL Environment.

Features:
  - Duct track (dual-pipe with ribs)
  - 2 vehicles per env: ego + opponent
  - Mid360 3D LiDAR via MultiMeshRayCaster (detects dynamic opponent)
  - Front + Rear cameras
  - Observation: LiDAR bins + vehicle state + (optional) camera images
  - Action: [steering, speed]
  - Reward: speed + alive - wall penalty
  - Termination: collision, off-track, fallen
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
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sensors.mid360_pattern_cfg import Mid360PatternCfg

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
USD_PATH = os.path.join(ASSET_DIR, "f1tenth_mid360", "f1tenth_mid360.usd")
TRACKS_DIR = "/home/js/End2Race/f1tenth_racetracks"

WHEEL_RADIUS = 0.0365
MAX_STEER = 0.6


def _robot_cfg(prim_path: str) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=prim_path,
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


@configclass
class F1TenthRaceEnvCfg(DirectRLEnvCfg):
    """Config for the head-to-head racing environment."""

    decimation = 2
    episode_length_s = 15.0

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=2,
        device="cuda:0",
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8,
        env_spacing=0.0,
        replicate_physics=True,
    )

    # Track
    track_name: str = "Austin"
    pipe_radius: float = 0.2
    pipe_offset: float = 1.0

    # Ego + Opponent
    ego_cfg: ArticulationCfg = _robot_cfg("/World/envs/env_.*/Ego")
    opp_cfg: ArticulationCfg = _robot_cfg("/World/envs/env_.*/Opponent")

    # Opponent behavior
    opp_speed: float = 2.0  # constant speed for opponent

    # LiDAR — MultiMeshRayCaster (detects static track + dynamic opponent)
    num_lidar_bins: int = 360
    lidar_max_range: float = 10.0

    lidar_cfg: MultiMeshRayCasterCfg = MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_.*/Ego/base_link",
        update_period=0.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.05, 0.0, 0.2)),
        pattern_cfg=Mid360PatternCfg(points_per_frame=20000, frame_index=0, downsample=4),
        max_distance=10.0,
        mesh_prim_paths=[
            "/World/ground/geom",
            "/World/Track/duct",
            "/World/Track/ribs",
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/Opponent/base_link",
                track_mesh_transforms=True,
                is_shared=False,
                merge_prim_meshes=True,
            ),
        ],
    )

    # Front Camera
    use_camera: bool = True
    camera_width: int = 640
    camera_height: int = 480

    front_camera_cfg: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/FrontCamera",
        update_period=0.0,
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.122, 0.0, 0.257),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=44.73, clipping_range=(0.01, 300.0)),
        data_types=["rgb"],
        width=640, height=480,
    )

    # Rear Camera
    rear_camera_cfg: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/RearCamera",
        update_period=0.0,
        offset=TiledCameraCfg.OffsetCfg(
            pos=(-0.1, 0.0, 0.257),
            rot=(0.0, 0.0, 0.0, 1.0),  # 180 deg about Z (looking backward)
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=44.73, clipping_range=(0.01, 300.0)),
        data_types=["rgb"],
        width=640, height=480,
    )

    # Action / Observation
    action_space = 2
    observation_space = 362  # overridden in __post_init__
    state_space = 0

    max_speed: float = 5.0
    speed_weight: float = 1.0
    alive_weight: float = 0.5
    wall_hit_penalty: float = -50.0
    wall_hit_threshold: float = 0.15
    off_track_threshold: float = 2.0
    collision_dist_threshold: float = 0.08

    def __post_init__(self):
        super().__post_init__()
        self.observation_space = self.num_lidar_bins + 2  # lidar + speed + steer


class F1TenthRaceEnv(DirectRLEnv):
    """Head-to-head F1Tenth racing with duct track, 3D LiDAR, and cameras."""

    cfg: F1TenthRaceEnvCfg

    def __init__(self, cfg: F1TenthRaceEnvCfg, render_mode: str | None = None, **kwargs):
        self._load_track_data(cfg.track_name)
        super().__init__(cfg, render_mode, **kwargs)

        # Joint indices
        self._steer_ids = [i for i, n in enumerate(self.ego.joint_names) if "steering" in n]
        self._drive_ids = [i for i, n in enumerate(self.ego.joint_names) if "rear" in n and "wheel" in n]
        self._opp_steer_ids = [i for i, n in enumerate(self.opp.joint_names) if "steering" in n]
        self._opp_drive_ids = [i for i, n in enumerate(self.opp.joint_names) if "rear" in n and "wheel" in n]

        # State tracking
        self._prev_action = torch.zeros(self.num_envs, 2, device=self.device)
        self._min_lidar_dist = torch.ones(self.num_envs, device=self.device) * 10.0

        # Opponent tracking along centerline
        self._opp_progress_idx = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Centerline on GPU
        self._centerline_gpu = torch.tensor(self._centerline, device=self.device, dtype=torch.float32)
        self._cum_lengths_gpu = torch.tensor(self._cum_lengths, device=self.device, dtype=torch.float32)

    def _load_track_data(self, track_name: str):
        csv_path = os.path.join(TRACKS_DIR, track_name, f"{track_name}_centerline.csv")
        data = np.loadtxt(csv_path, delimiter=",", comments="#")
        self._centerline = data[:, :2].astype(np.float32)
        diffs = np.diff(self._centerline, axis=0)
        lengths = np.sqrt((diffs ** 2).sum(axis=1))
        self._cum_lengths = np.zeros(len(self._centerline), dtype=np.float32)
        self._cum_lengths[1:] = np.cumsum(lengths)
        self._total_length = float(self._cum_lengths[-1])

        # Compute headings
        tangents = np.zeros_like(self._centerline)
        for i in range(len(self._centerline)):
            fwd = self._centerline[(i + 1) % len(self._centerline)] - self._centerline[(i - 1) % len(self._centerline)]
            tangents[i] = fwd / max(np.linalg.norm(fwd), 1e-8)
        self._headings = np.arctan2(tangents[:, 1], tangents[:, 0]).astype(np.float32)

    def _setup_scene(self):
        from envs.duct_track_builder import spawn_duct_track
        from isaacsim.core.api.objects import GroundPlane
        from pxr import UsdShade, UsdPhysics, Gf, Sdf

        # Robots
        self.ego = Articulation(self.cfg.ego_cfg)
        self.opp = Articulation(self.cfg.opp_cfg)

        # LiDAR
        self.lidar = MultiMeshRayCaster(self.cfg.lidar_cfg)

        # Cameras
        if self.cfg.use_camera:
            self.front_camera = TiledCamera(self.cfg.front_camera_cfg)
            self.rear_camera = TiledCamera(self.cfg.rear_camera_cfg)

        # Ground
        GroundPlane("/World/ground", size=500, z_position=0)
        stage = self.sim.stage
        gp_col = stage.GetPrimAtPath("/World/ground/collisionPlane")
        if gp_col:
            phys_mat = UsdShade.Material.Define(stage, "/World/ground/PhysMat")
            p_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
            p_api.CreateStaticFrictionAttr(1.0)
            p_api.CreateDynamicFrictionAttr(1.0)
            UsdShade.MaterialBindingAPI.Apply(gp_col).Bind(
                phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

        # Duct track (global, shared by all envs)
        spawn_duct_track(
            "/World/Track", track_name=self.cfg.track_name,
            pipe_radius=self.cfg.pipe_radius, pipe_offset=self.cfg.pipe_offset,
            pipe_resolution=16, rib_spacing=0.5, rib_thickness=0.008,
            rib_height=0.015, rib_resolution=16,
            duct_color=(1.0, 0.5, 0.0), rib_color=(0.05, 0.05, 0.05),
        )

        # Clone environments
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        # Register with scene
        self.scene.articulations["ego"] = self.ego
        self.scene.articulations["opp"] = self.opp
        self.scene.sensors["lidar"] = self.lidar
        if self.cfg.use_camera:
            self.scene.sensors["front_camera"] = self.front_camera
            self.scene.sensors["rear_camera"] = self.rear_camera

        # Lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        n_j = self.ego.num_joints

        # === Ego ===
        steer_cmd = self.actions[:, 0] * MAX_STEER
        speed_norm = (self.actions[:, 1] + 1.0) * 0.5
        speed_cmd = speed_norm.clamp(0, 1) * self.cfg.max_speed
        wheel_vel = speed_cmd / WHEEL_RADIUS

        steer_targets = torch.zeros(self.num_envs, n_j, device=self.device)
        vel_targets = torch.zeros(self.num_envs, n_j, device=self.device)
        for idx in self._steer_ids:
            steer_targets[:, idx] = steer_cmd
        for idx in self._drive_ids:
            vel_targets[:, idx] = wheel_vel
        self.ego.set_joint_position_target(steer_targets)
        self.ego.set_joint_velocity_target(vel_targets)

        # === Opponent (follows centerline at constant speed) ===
        opp_wvel = self.cfg.opp_speed / WHEEL_RADIUS
        opp_vel = torch.zeros(self.num_envs, n_j, device=self.device)
        opp_steer = torch.zeros(self.num_envs, n_j, device=self.device)
        for idx in self._opp_drive_ids:
            opp_vel[:, idx] = opp_wvel

        # Simple steering: steer toward next centerline point
        opp_pos = self.opp.data.root_pos_w[:, :2]
        opp_quat = self.opp.data.root_quat_w
        # Find nearest centerline point for opponent
        diffs = opp_pos.unsqueeze(1) - self._centerline_gpu.unsqueeze(0)
        nearest = torch.norm(diffs, dim=-1).argmin(dim=-1)
        target_idx = (nearest + 5) % len(self._centerline)  # look ahead 5 points
        target_xy = self._centerline_gpu[target_idx]
        to_target = target_xy - opp_pos
        target_heading = torch.atan2(to_target[:, 1], to_target[:, 0])

        # Current heading from quaternion (w, x, y, z)
        w, x, y, z = opp_quat[:, 0], opp_quat[:, 1], opp_quat[:, 2], opp_quat[:, 3]
        current_heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        heading_err = target_heading - current_heading
        # Wrap to [-pi, pi]
        heading_err = (heading_err + math.pi) % (2 * math.pi) - math.pi
        opp_steer_cmd = heading_err.clamp(-MAX_STEER, MAX_STEER)
        for idx in self._opp_steer_ids:
            opp_steer[:, idx] = opp_steer_cmd

        self.opp.set_joint_velocity_target(opp_vel)
        self.opp.set_joint_position_target(opp_steer)

    def _get_observations(self) -> dict:
        lidar_hits = self.lidar.data.ray_hits_w
        robot_pos = self.ego.data.root_pos_w

        rel_hits = lidar_hits - robot_pos.unsqueeze(1)
        distances = torch.norm(rel_hits, dim=-1)

        num_rays = distances.shape[1]
        bin_size = num_rays // self.cfg.num_lidar_bins
        if bin_size > 1:
            trimmed = distances[:, :bin_size * self.cfg.num_lidar_bins]
            binned = trimmed.reshape(self.num_envs, self.cfg.num_lidar_bins, bin_size)
            lidar_obs = binned.min(dim=-1).values
        else:
            lidar_obs = distances[:, :self.cfg.num_lidar_bins]

        lidar_obs = lidar_obs.clamp(0, self.cfg.lidar_max_range) / self.cfg.lidar_max_range

        lin_vel = self.ego.data.root_lin_vel_w
        speed = torch.norm(lin_vel[:, :2], dim=-1, keepdim=True) / self.cfg.max_speed

        joint_pos = self.ego.data.joint_pos
        steer_angle = torch.zeros(self.num_envs, 1, device=self.device)
        for idx in self._steer_ids:
            steer_angle += joint_pos[:, idx:idx+1]
        steer_angle /= len(self._steer_ids)
        steer_norm = steer_angle / MAX_STEER

        policy_obs = torch.cat([lidar_obs, speed, steer_norm], dim=-1)
        result = {"policy": policy_obs}

        if self.cfg.use_camera:
            for name, cam in [("front_camera", self.front_camera), ("rear_camera", self.rear_camera)]:
                cam_data = cam.data.output.get("rgb")
                if cam_data is not None:
                    cam_obs = cam_data.float()
                    if cam_obs.max() > 1.0:
                        cam_obs = cam_obs / 255.0
                    result[name] = cam_obs
                else:
                    result[name] = torch.zeros(
                        self.num_envs, self.cfg.camera_height, self.cfg.camera_width, 3,
                        device=self.device, dtype=torch.float32)

        return result

    def _get_rewards(self) -> torch.Tensor:
        lidar_hits = self.lidar.data.ray_hits_w
        robot_pos = self.ego.data.root_pos_w
        rel_hits = lidar_hits - robot_pos.unsqueeze(1)
        distances = torch.norm(rel_hits, dim=-1)
        self._min_lidar_dist = distances.min(dim=-1).values

        speed = torch.norm(self.ego.data.root_lin_vel_w[:, :2], dim=-1)
        speed_r = self.cfg.speed_weight * speed

        alive_r = self.cfg.alive_weight * torch.ones(self.num_envs, device=self.device)

        wall_hit = (self._min_lidar_dist < self.cfg.wall_hit_threshold).float()
        wall_r = self.cfg.wall_hit_penalty * wall_hit

        self._prev_action = self.actions.clone()
        return speed_r + alive_r + wall_r

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        root_pos = self.ego.data.root_pos_w

        fallen = root_pos[:, 2] < -0.1

        pos_xy = root_pos[:, :2]
        diffs = pos_xy.unsqueeze(1) - self._centerline_gpu.unsqueeze(0)
        min_dist = torch.norm(diffs, dim=-1).min(dim=-1).values
        off_track = min_dist > self.cfg.off_track_threshold

        wall_collision = self._min_lidar_dist < self.cfg.collision_dist_threshold

        terminated = fallen | off_track | wall_collision
        truncated = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.ego._ALL_INDICES
        super()._reset_idx(env_ids)

        num_reset = len(env_ids)
        n_pts = len(self._centerline)

        # === Reset Ego: random position ===
        ego_rand_idx = torch.randint(0, n_pts, (num_reset,), device=self.device)
        ego_xy = self._centerline_gpu[ego_rand_idx]
        ego_heading = torch.tensor(
            self._headings[ego_rand_idx.cpu().numpy()], device=self.device, dtype=torch.float32)

        ego_state = self.ego.data.default_root_state[env_ids].clone()
        ego_state[:, 0] = ego_xy[:, 0] + self.scene.env_origins[env_ids, 0]
        ego_state[:, 1] = ego_xy[:, 1] + self.scene.env_origins[env_ids, 1]
        ego_state[:, 2] = 0.05
        ego_state[:, 3] = torch.cos(ego_heading / 2)
        ego_state[:, 4] = 0.0
        ego_state[:, 5] = 0.0
        ego_state[:, 6] = torch.sin(ego_heading / 2)
        ego_state[:, 7:] = 0.0
        self.ego.write_root_pose_to_sim(ego_state[:, :7], env_ids)
        self.ego.write_root_velocity_to_sim(ego_state[:, 7:], env_ids)
        self.ego.write_joint_state_to_sim(
            self.ego.data.default_joint_pos[env_ids],
            torch.zeros_like(self.ego.data.default_joint_pos[env_ids]),
            None, env_ids)

        # === Reset Opponent: 1-3m ahead of ego on centerline ===
        offset_pts = torch.randint(3, 10, (num_reset,), device=self.device)  # ~1-3m ahead
        opp_idx = (ego_rand_idx + offset_pts) % n_pts
        opp_xy = self._centerline_gpu[opp_idx]
        opp_heading = torch.tensor(
            self._headings[opp_idx.cpu().numpy()], device=self.device, dtype=torch.float32)

        opp_state = self.opp.data.default_root_state[env_ids].clone()
        opp_state[:, 0] = opp_xy[:, 0] + self.scene.env_origins[env_ids, 0]
        opp_state[:, 1] = opp_xy[:, 1] + self.scene.env_origins[env_ids, 1]
        opp_state[:, 2] = 0.05
        opp_state[:, 3] = torch.cos(opp_heading / 2)
        opp_state[:, 4] = 0.0
        opp_state[:, 5] = 0.0
        opp_state[:, 6] = torch.sin(opp_heading / 2)
        opp_state[:, 7:] = 0.0
        self.opp.write_root_pose_to_sim(opp_state[:, :7], env_ids)
        self.opp.write_root_velocity_to_sim(opp_state[:, 7:], env_ids)
        self.opp.write_joint_state_to_sim(
            self.opp.data.default_joint_pos[env_ids],
            torch.zeros_like(self.opp.data.default_joint_pos[env_ids]),
            None, env_ids)

        self._prev_action[env_ids] = 0.0
