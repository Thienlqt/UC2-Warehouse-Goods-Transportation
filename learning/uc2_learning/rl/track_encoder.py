"""Lidar-track feature extractor and observation wrapper for vector-only PPO."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from uc2_learning.env.observations import FRAME_STACK, VECTOR_DIM
from uc2_learning.rl.goal_encoder import GoalEncoder
from uc2_learning.rl.motion_probe import TRACK_FEATURE_DIM, track_features

OBSERVATION_VERSION = "scratch-lidar-tracks-1"
TRACK_START = 78
TRACK_END = TRACK_START + TRACK_FEATURE_DIM
TRACK_SCALE = 5.0


class TrackEncoder(GoalEncoder):
    def __init__(self, space):
        if hasattr(space, "spaces"):
            raise ValueError("TrackEncoder supports vector observations only")
        super().__init__(space)
        self.tracks = nn.Linear(TRACK_FEATURE_DIM, 32, bias=False)
        nn.init.zeros_(self.tracks.weight)

    def forward(self, obs):
        if isinstance(obs, dict):
            raise ValueError("TrackEncoder supports vector observations only")
        features = super().forward(obs)
        tracks = self.tracks(obs[:, -1, TRACK_START:TRACK_END] * TRACK_SCALE)
        return torch.cat((features[:, :-32], features[:, -32:] + tracks), dim=1)


class TrackObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        if hasattr(env.observation_space, "spaces"):
            raise ValueError("TrackObsWrapper supports vector observations only")
        super().__init__(env)

    def observation(self, obs):
        if isinstance(obs, dict):
            raise ValueError("TrackObsWrapper supports vector observations only")
        out = np.asarray(obs, dtype=np.float32).copy()
        if out.shape != (FRAME_STACK, VECTOR_DIM):
            raise ValueError(f"Expected vector observation shape {(FRAME_STACK, VECTOR_DIM)}, got {out.shape}")
        sim = self.env.unwrapped
        planner = getattr(self.env, "_predictive_planner", None)
        tracks = () if planner is None else planner._prev_tracks
        out[-1, TRACK_START:TRACK_END] = track_features(sim.get_robot_pose(), tracks, sim._elapsed_s)
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("Non-finite observation produced by TrackObsWrapper")
        return out
