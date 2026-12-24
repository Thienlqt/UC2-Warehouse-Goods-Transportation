"""Encode scan history while giving the actor direct access to goal and motion features."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from uc2_learning.limits import MAX_VEL_THETA, MAX_VEL_X


class GoalEncoder(BaseFeaturesExtractor):
    def __init__(self, space):
        full = hasattr(space, "spaces")
        super().__init__(space, features_dim=74 if full else 42)
        self.scan = nn.Sequential(nn.Flatten(), nn.Linear(4 * 72, 64), nn.Tanh(),
                                  nn.Linear(64, 32), nn.Tanh())
        if full:
            self.image = nn.Sequential(nn.Conv2d(4, 8, 5, 3), nn.ReLU(),
                                       nn.Conv2d(8, 16, 3, 2), nn.ReLU(),
                                       nn.AvgPool2d(3), nn.Flatten(), nn.Linear(144, 32), nn.Tanh())

    def forward(self, obs):
        history = obs["vector"] if isinstance(obs, dict) else obs
        frame = history[:, -1]
        xy = frame[:, 74:76]
        distance = xy.square().sum(dim=1, keepdim=True).sqrt()
        motion = frame[:, 72:74]
        commands = frame[:, 126:128]
        goal = torch.cat((xy / 4., xy / distance.clamp_min(.05), frame[:, 76:78],
                          motion[:, :1] / MAX_VEL_X, motion[:, 1:] / MAX_VEL_THETA,
                          commands[:, :1] / MAX_VEL_X, commands[:, 1:] / MAX_VEL_THETA), dim=1)
        features = [goal, self.scan(1. - history[:, :, :72])]
        if isinstance(obs, dict):
            features.append(self.image(obs["map"]))
        return torch.cat(features, dim=1)


class _CircularConv1d(nn.Module):
    """ONNX-safe circular 1D convolution over 360-degree lidar rings (no circular pad op)."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1):
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=0)

    def forward(self, x):
        if self.pad > 0:
            x = torch.cat((x[..., -self.pad:], x, x[..., :self.pad]), dim=-1)
        return self.conv(x)


class TemporalLidarEncoder(BaseFeaturesExtractor):
    """V12 Apex encoder: circular 1D CNN over 4-frame lidar + explicit closing velocity."""

    def __init__(self, space):
        full = hasattr(space, "spaces")
        # 14 goal/motion/quadrant features + 96 conv features (+ 32 map if full)
        super().__init__(space, features_dim=142 if full else 110)
        self.conv = nn.Sequential(
            _CircularConv1d(7, 24, kernel_size=5, stride=2),
            nn.SiLU(),
            _CircularConv1d(24, 32, kernel_size=5, stride=2),
            nn.SiLU(),
            _CircularConv1d(32, 32, kernel_size=3, stride=2),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 9, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        if full:
            self.image = nn.Sequential(nn.Conv2d(4, 8, 5, 3), nn.ReLU(),
                                       nn.Conv2d(8, 16, 3, 2), nn.ReLU(),
                                       nn.AvgPool2d(3), nn.Flatten(), nn.Linear(144, 32), nn.Tanh())

    def forward(self, obs):
        history = obs["vector"] if isinstance(obs, dict) else obs
        scans = history[:, :, :72]                          # (B, 4, 72), normalized r / 6.0
        prox = 1.0 - scans                                  # (B, 4, 72), high near obstacles
        latest_scan = scans[:, -1:, :]                      # (B, 1, 72)
        near = torch.clamp(1.0 - latest_scan * 3.0, 0.0, 1.0)  # razor-sharp within 2.0 m
        # Positive closing velocity = obstacle moving closer to the robot in that direction
        vel_short = torch.clamp((scans[:, -2:-1, :] - latest_scan) * 10.0, -3.0, 3.0)
        vel_long = torch.clamp((scans[:, 0:1, :] - latest_scan) * 6.0, -3.0, 3.0)
        ring = torch.cat((prox, near, vel_short, vel_long), dim=1)  # (B, 7, 72)
        scan_feat = self.proj(self.conv(ring))

        # 4-quadrant max proximity (front/left/rear/right) for instant danger awareness
        latest_prox = prox[:, -1, :]                        # (B, 72): 0=front, 18=left, 36=rear, 54=right
        front_p = torch.cat((latest_prox[:, :9], latest_prox[:, 63:]), dim=1).amax(dim=1, keepdim=True)
        left_p = latest_prox[:, 9:27].amax(dim=1, keepdim=True)
        rear_p = latest_prox[:, 27:45].amax(dim=1, keepdim=True)
        right_p = latest_prox[:, 45:63].amax(dim=1, keepdim=True)

        frame = history[:, -1]
        xy = frame[:, 74:76]
        distance = xy.square().sum(dim=1, keepdim=True).sqrt()
        motion = frame[:, 72:74]
        commands = frame[:, 126:128]
        goal = torch.cat((
            xy / 4.0,
            xy / distance.clamp_min(0.05),
            frame[:, 76:78],
            motion[:, :1] / MAX_VEL_X,
            motion[:, 1:] / MAX_VEL_THETA,
            commands[:, :1] / MAX_VEL_X,
            commands[:, 1:] / MAX_VEL_THETA,
            front_p, left_p, rear_p, right_p,
        ), dim=1)
        features = [goal, scan_feat]
        if isinstance(obs, dict):
            features.append(self.image(obs["map"]))
        return torch.cat(features, dim=1)
