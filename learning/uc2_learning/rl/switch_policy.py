"""Inference-only SB3 ActorCriticPolicy that gates between a parent actor and a specialist."""
from __future__ import annotations

import copy
import math

from stable_baselines3.common.policies import ActorCriticPolicy
import torch
from torch import nn

from uc2_learning.rl import aisle

GATE_THRESHOLD = math.log(19.0)
OBS_SHAPE = (4, 128)


def make_gate():
    return nn.Sequential(
        nn.Linear(72, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


def _actor_seq(policy):
    return nn.Sequential(
        copy.deepcopy(policy.pi_features_extractor),
        copy.deepcopy(policy.mlp_extractor.policy_net),
        copy.deepcopy(policy.action_net),
    )


def _check_vector_obs(obs):
    if not torch.is_tensor(obs) or obs.ndim != 3 or tuple(obs.shape[1:]) != OBS_SHAPE:
        raise ValueError(f"SwitchPolicy requires vector observations shaped (B, 4, 128), got {type(obs).__name__}")


class SwitchPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        if tuple(getattr(observation_space, "shape", ())) != OBS_SHAPE:
            raise ValueError(f"SwitchPolicy requires vector observation space {OBS_SHAPE}, got {observation_space!r}")
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        # Attach extras after super().__init__ so self.optimizer keeps only parent parameters.
        self.specialist_actor = _actor_seq(self)
        self.aisle_gate = make_gate()
        self.eval()

    def train(self, mode=True):
        if mode and not torch.onnx.is_in_onnx_export():
            raise RuntimeError("SwitchPolicy is inference-only and cannot enter training mode")
        return super().train(False)

    def _predict(self, observation, deterministic=False):
        if not deterministic:
            raise ValueError("SwitchPolicy supports deterministic inference only")
        if self.training:
            raise RuntimeError("SwitchPolicy is inference-only and cannot run in training mode")
        _check_vector_obs(observation)
        parent_mean = self.action_net(self.mlp_extractor.forward_actor(self.pi_features_extractor(observation)))
        specialist_mean = self.specialist_actor(observation)
        logit = self.aisle_gate(1.0 - observation[:, -1, :72])
        return torch.where(logit > GATE_THRESHOLD, specialist_mean, parent_mean)

    def forward(self, obs, deterministic=False):
        raise RuntimeError("SwitchPolicy is inference-only; use deterministic predict")

    def evaluate_actions(self, obs, actions):
        raise RuntimeError("SwitchPolicy is inference-only and cannot evaluate actions for training")

    def get_distribution(self, obs):
        raise RuntimeError("SwitchPolicy is inference-only and has no stochastic distribution")

    def predict_values(self, obs):
        raise RuntimeError("SwitchPolicy is inference-only and cannot predict training values")


def check_compatible(source, specialist):
    for name, model in (("checkpoint", source), ("specialist", specialist)):
        pilot = getattr(model, "pilot", {})
        if isinstance(model.policy, SwitchPolicy) or pilot.get("inference_only") or pilot.get("switch_policy"):
            raise ValueError(f"Nested switch policies are not supported ({name})")
        aisle._check_contract(model)
        if tuple(getattr(model.observation_space, "shape", ())) != OBS_SHAPE:
            raise ValueError(f"Expected vector observation space {OBS_SHAPE} for {name}")
    if source.observation_space != specialist.observation_space:
        raise ValueError("Observation space mismatch between checkpoint and specialist")
    if source.action_space != specialist.action_space:
        raise ValueError("Action space mismatch between checkpoint and specialist")


def build_switch_model(source, specialist, gate, *, seed, parent_sha, specialist_sha):
    check_compatible(source, specialist)
    policy = SwitchPolicy(
        source.observation_space,
        source.action_space,
        source.lr_schedule,
        **source.policy_kwargs,
    )
    missing, unexpected = policy.load_state_dict(source.policy.state_dict(), strict=False)
    extra_keys = {
        *(f"specialist_actor.{k}" for k in policy.specialist_actor.state_dict()),
        *(f"aisle_gate.{k}" for k in policy.aisle_gate.state_dict()),
    }
    if unexpected or set(missing) != extra_keys:
        raise RuntimeError(
            f"Unexpected parent state mismatch (missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )
    policy.specialist_actor.load_state_dict(_actor_seq(specialist.policy).state_dict())
    policy.aisle_gate.load_state_dict(gate.state_dict())
    policy.eval()

    model = copy.copy(source)
    model.policy = policy
    model.policy_class = SwitchPolicy
    model.pilot = dict(
        source.pilot,
        inference_only=True,
        switch_policy=True,
        switch_threshold=GATE_THRESHOLD,
        switch_seed=int(seed),
        switch_parent_sha256=parent_sha,
        switch_specialist_sha256=specialist_sha,
    )
    model.probe_action = model.predict(model.probe_obs, deterministic=True)[0]
    return model
