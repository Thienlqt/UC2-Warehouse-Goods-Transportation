"""Fit on Unity Play Mode guard replays, then score a separate capture."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from uc2_learning.env.geometry import DT_PHYSICS, PHYSICS_TICKS
from uc2_learning.env.physics import step_unicycle


def load_runs(path, guard):
    runs = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["maneuver"], int(row["repeat"])
            samples = runs.setdefault(key, [])
            if int(row["step"]) != len(samples) + 1:
                raise ValueError(f"Out of order trace {key}")
            samples.append([float(row[k]) for k in ("x", "y", "yaw")])
    if set(runs) != {(name, i) for name in guard for i in range(3)}:
        raise ValueError("Expected three repetitions per maneuver")
    result = {}
    for name, record in guard.items():
        cmds = np.array([[c["v"], c["w"]] for c in record["guarded_commands"]])
        poses = np.array([runs[name, i] for i in range(3)])
        if poses.shape != (3, len(cmds), 3) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid trace for {name}")
        result[name] = cmds, poses
    return result


def fit_axis(runs, axis):
    # Unit-gain step responses are linear in gain at each candidate lag.
    lags = np.arange(1, 301) * .01
    alpha = np.minimum(1., DT_PHYSICS / lags)
    designs, targets = [], []
    for cmd, poses in runs.values():
        if not cmd[:, axis].any():
            continue
        delta = np.diff(poses, axis=1, prepend=np.zeros((3, 1, 3)))
        heading = poses[:, :, 2] - 0.5 * delta[:, :, 2]
        distance = delta[:, :, 0] * np.cos(heading) + delta[:, :, 1] * np.sin(heading)
        targets.extend((poses[:, :, 2] if axis else distance.cumsum(axis=1)).mean(axis=0))
        speed, position = np.zeros_like(lags), np.zeros_like(lags)
        for request in cmd[:, axis]:
            for _ in range(PHYSICS_TICKS):
                speed += alpha * (request - speed)
                position += DT_PHYSICS * speed
            designs.append(position.copy())
    x = np.array(designs)
    gains = (x.T @ targets) / np.sum(x*x, axis=0)
    best = np.argmin(np.sum((x*gains - np.array(targets)[:, None])**2, axis=0))
    return round(float(lags[best]), 3), round(float(gains[best]), 5)


def simulate(commands, response):
    state = (0.,) * 5
    trajectory = []
    for v, w in commands:
        for _ in range(PHYSICS_TICKS):
            state = step_unicycle(*state, v, w, **response)
        trajectory.append(state[:3])
    return np.array(trajectory)


def errors(pred, poses):
    diff = pred - poses
    return np.stack([np.linalg.norm(diff[:, :, :2], axis=2), np.abs(diff[:, :, 2])], axis=2)


def fit(runs):
    lag, gain = fit_axis(runs, 0)
    angular_lag, angular_gain = fit_axis(runs, 1)
    response = dict(lag=lag, linear_gain=gain, angular_lag=angular_lag, angular_gain=angular_gain)
    limits = {}
    for name, (commands, poses) in runs.items():
        residual = errors(simulate(commands, response), poses).max(axis=(0, 1))
        spread = max_errors_between_repeats(poses)
        limits[name] = np.ceil((residual + spread)*1000).astype(int).tolist()
    return {"response": response, "limits_mm_mrad": limits}


def max_errors_between_repeats(poses):
    return np.max([errors(p, poses).max(axis=(0, 1)) for p in poses], axis=0)


def score(runs, model):
    results = {}
    for name, (commands, poses) in runs.items():
        pred = simulate(commands, model["response"])
        peak = errors(pred, poses).max(axis=(0, 1))
        row = dict(peak_m_rad=peak.round(5).tolist(),
                   default_peak_m_rad=errors(simulate(commands, {}), poses).max(axis=(0, 1)).round(5).tolist(),
                   passed=bool(np.all(peak*1000 <= model["limits_mm_mrad"][name])))
        if name == "braking_guard_wall":
            i = np.flatnonzero(commands[:, 0] < commands[0, 0])[0] - 1
            row["distance_after_first_reduction_m"] = dict(
                unity=round(float((poses[:, -1, 0] - poses[:, i, 0]).mean()), 5),
                predicted=round(float(pred[-1, 0] - pred[i, 0]), 5))
        results[name] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guard", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    runs = load_runs(args.capture, json.loads(args.guard.read_text()))
    digest = hashlib.sha256(args.guard.read_bytes()).hexdigest()
    if args.fit:
        model = fit(runs)
        model["guard_sha256"] = digest
        model["fit_sha256"] = hashlib.sha256(args.capture.read_bytes()).hexdigest()
        with args.model.open("x") as stream:
            json.dump(model, stream, indent=2)
            stream.write("\n")
    else:
        model = json.loads(args.model.read_text())
        if digest != model["guard_sha256"]:
            parser.error("Guard commands differ from calibration")
        if hashlib.sha256(args.capture.read_bytes()).hexdigest() == model["fit_sha256"]:
            parser.error("Validation requires a separate capture")
        result = score(runs, model)
        print(json.dumps(result, indent=2))
        if not all(row["passed"] for row in result.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
