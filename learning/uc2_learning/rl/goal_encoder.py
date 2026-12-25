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
