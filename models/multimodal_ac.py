"""Multimodal Actor-Critic for F1Tenth: CNN (camera) + MLP (LiDAR + state).

Architecture:
  Camera Branch:  (3, 90, 160) → CNN → 128-dim
  LiDAR Branch:   (360,) → MLP → 128-dim
  State Branch:   (2,) [speed, steer] → MLP → 32-dim
  Fusion:         cat(128, 128, 32) = 288 → MLP → actions

Compatible with rsl_rl 3.x ActorCritic interface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal
from typing import Any, NoReturn

from rsl_rl.networks import EmpiricalNormalization


class CameraEncoder(nn.Module):
    """Small CNN encoder for downscaled camera images (90x160x3)."""

    def __init__(self, output_dim: int = 128):
        super().__init__()
        # Input: (B, 3, 90, 160) — aggressive downsampling to keep params small
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=4, padding=0),   # → (16, 21, 39)
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=0),  # → (32, 9, 18)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),                           # → (32, 4, 4) = 512
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: (B, 3, 90, 160) float32 [0, 1]. Output: (B, output_dim)."""
        return self.fc(self.conv(x))


class LidarEncoder(nn.Module):
    """MLP encoder for LiDAR distance bins."""

    def __init__(self, input_dim: int = 360, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, output_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateEncoder(nn.Module):
    """Small MLP for vehicle state (speed, steering)."""

    def __init__(self, input_dim: int = 2, output_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ELU(),
            nn.Linear(64, output_dim),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalActorCritic(nn.Module):
    """Multimodal Actor-Critic compatible with rsl_rl OnPolicyRunner.

    Observation dict must have:
      - "policy": (B, lidar_dim + state_dim) = (B, 362) — LiDAR 360 + speed + steer
      - "camera": (B, 3, 90, 160) — downscaled RGB image (normalized to [0,1])

    The obs_groups mapping should be:
      obs_groups = {"policy": ["policy", "camera"], "critic": ["policy", "camera"]}
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        # Custom params
        lidar_dim: int = 360,
        state_dim: int = 2,
        camera_shape: tuple = (3, 90, 160),
        lidar_embed_dim: int = 128,
        camera_embed_dim: int = 128,
        state_embed_dim: int = 32,
        fusion_hidden_dims: list = [256, 128],
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            print(f"MultimodalActorCritic got unexpected args: {list(kwargs.keys())}")

        self.obs_groups = obs_groups
        self.lidar_dim = lidar_dim
        self.state_dim = state_dim
        self.noise_std_type = noise_std_type

        # Encoders
        self.camera_encoder = CameraEncoder(output_dim=camera_embed_dim)
        self.lidar_encoder = LidarEncoder(input_dim=lidar_dim, output_dim=lidar_embed_dim)
        self.state_encoder = StateEncoder(input_dim=state_dim, output_dim=state_embed_dim)

        fusion_dim = lidar_embed_dim + camera_embed_dim + state_embed_dim  # 288

        # Actor head (with tanh output to bound actions to [-1, 1])
        actor_layers = []
        prev_dim = fusion_dim
        for dim in fusion_hidden_dims:
            actor_layers.extend([nn.Linear(prev_dim, dim), nn.ELU()])
            prev_dim = dim
        actor_layers.append(nn.Linear(prev_dim, num_actions))
        actor_layers.append(nn.Tanh())  # bound output to [-1, 1]
        self.actor = nn.Sequential(*actor_layers)

        # Critic head
        critic_layers = []
        prev_dim = fusion_dim
        for dim in fusion_hidden_dims:
            critic_layers.extend([nn.Linear(prev_dim, dim), nn.ELU()])
            prev_dim = dim
        critic_layers.append(nn.Linear(prev_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

        # LiDAR obs normalization (camera is already 0-1, state is already normalized)
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.lidar_normalizer = EmpiricalNormalization(lidar_dim)
        else:
            self.lidar_normalizer = nn.Identity()

        self.critic_obs_normalization = critic_obs_normalization

        # Noise
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))

        self.distribution = None
        Normal.set_default_validate_args(False)

        total_params = sum(p.numel() for p in self.parameters())
        print(f"MultimodalActorCritic: {total_params:,} params "
              f"(camera={sum(p.numel() for p in self.camera_encoder.parameters()):,}, "
              f"lidar={sum(p.numel() for p in self.lidar_encoder.parameters()):,})")

    def _encode(self, obs: TensorDict) -> torch.Tensor:
        """Encode multimodal observation into a fused feature vector."""
        # Extract components from "policy" group: (B, 362) = lidar(360) + state(2)
        policy_obs = obs["policy"]  # (B, 362)
        lidar = policy_obs[:, :self.lidar_dim]  # (B, 360)
        state = policy_obs[:, self.lidar_dim:]  # (B, 2)

        # Camera: (B, 3, 90, 160)
        camera = obs["camera"]  # (B, 3, 90, 160) or (B, 90, 160, 3)
        if camera.shape[-1] == 3 and camera.dim() == 4:
            camera = camera.permute(0, 3, 1, 2)  # NHWC → NCHW
        camera = camera.float() / 255.0 if camera.max() > 1.0 else camera.float()

        # Encode each modality
        lidar_feat = self.lidar_encoder(self.lidar_normalizer(lidar))
        camera_feat = self.camera_encoder(camera)
        state_feat = self.state_encoder(state)

        return torch.cat([lidar_feat, camera_feat, state_feat], dim=-1)

    def reset(self, dones=None):
        pass

    def forward(self) -> NoReturn:
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _update_distribution(self, features: torch.Tensor):
        mean = self.actor(features)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        features = self._encode(obs)
        self._update_distribution(features)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        features = self._encode(obs)
        return self.actor(features)

    def evaluate(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        features = self._encode(obs)
        return self.critic(features)

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        """Required by rsl_rl for normalization updates."""
        return obs["policy"]

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        return obs["policy"]

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict):
        if self.actor_obs_normalization:
            lidar = obs["policy"][:, :self.lidar_dim]
            self.lidar_normalizer.update(lidar)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
