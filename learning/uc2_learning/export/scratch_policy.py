"""Export a verified scratch job as a single self-describing ONNX policy."""
import argparse
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np

from uc2_learning.env.scratch_inputs import OBSERVATION_VERSION
from uc2_learning.limits import VELOCITY_LIMITS


def open_policy(path):
    """Load only the artifact format used by the guard-free Unity policy node."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    contract = json.loads(session.get_modelmeta().custom_metadata_map["uc2_policy"])
    if (contract.get("recipe") != "scratch" or contract.get("guard_enabled") is not False
            or contract.get("observation_version") != OBSERVATION_VERSION
            or contract.get("velocity_limits") != VELOCITY_LIMITS
            or contract.get("mode") not in ("full", "vector")):
        raise ValueError("Incompatible scratch PPO artifact")
    names = {item.name for item in session.get_inputs()}
    expected = {"vector", "map"} if contract["mode"] == "full" else {"vector"}
    if names != expected or [item.name for item in session.get_outputs()] != ["action"]:
        raise ValueError("Unexpected scratch PPO inputs or output")
    return session, contract


def predict(session, obs):
    inputs = obs if isinstance(obs, dict) else {"vector": obs}
    return session.run(["action"], {name: value[None] for name, value in inputs.items()})[0][0]


def export(checkpoint, destination):
    import onnx
    import torch
    from stable_baselines3 import PPO
    from uc2_learning.rl.mixed import MixedWarehouse, fixed_suite

    torch.set_num_threads(1)
    model = PPO.load(checkpoint, device="cpu")
    contract = getattr(model, "pilot", {})
    if (contract.get("recipe") != "scratch" or contract.get("guard_enabled") is not False
            or contract.get("observation_version") != OBSERVATION_VERSION):
        raise ValueError("Export requires a compatible guard-free scratch checkpoint")
    mode = contract["mode"]
    reward_version = contract.get("reward_version")
    predictive_ft = bool(contract.get("predictive_planner")) or reward_version == 13
    include_warehouse = bool(contract.get("global_planner")) or predictive_ft
    probes = []
    for family, seed in fixed_suite("validation", include_warehouse=include_warehouse, predictive_ft=predictive_ft):
        kwargs = dict(fixed=("validation", family, seed))
        if reward_version is not None:
            kwargs["reward_version"] = reward_version
        with_env = MixedWarehouse(mode, seed, **kwargs)
        probes.append(with_env.reset()[0])
        with_env.close()
    model.policy.eval()

    class Actor(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, vector, image=None):
            obs = vector if image is None else {"vector": vector, "map": image}
            return self.policy._predict(obs, deterministic=True).clamp(-1., 1.)

    sample = probes[0] if mode == "full" else {"vector": probes[0]}
    names = list(sample)
    args = tuple(torch.from_numpy(sample[name][None]) for name in names)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "policy.onnx"
        kwargs = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(Actor(model.policy), args, str(path), input_names=names,
                          output_names=["action"], opset_version=17, **kwargs)
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, {"uc2_policy": json.dumps(dict(contract, step=model.num_timesteps))})
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        session, _ = open_policy(path)
        error = 0.
        for probe in probes:
            expected, _ = model.predict(probe, deterministic=True)
            actual = predict(session, probe)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            error = max(error, float(np.max(np.abs(actual - expected))))
        path.replace(destination)
    return error


def main():
    # This CLI is reached by learning/train.py, which verifies the source job first.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    error = export(args.checkpoint, args.destination)
    print(f"Exported {args.destination} (max ONNX action error {error:.2g})")


if __name__ == "__main__":
    main()
