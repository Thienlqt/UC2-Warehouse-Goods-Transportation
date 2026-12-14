"""Step 3 episode recording schema, strict JSON serialization, and command-stage matching."""

from __future__ import annotations

import json
import math
import os

from uc2_learning.data.splits import assert_no_ground_truth_in_observation

SCHEMA_VERSION = "1.0"
FUTURE_HORIZONS_S = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)

REQUIRED_EPISODE_META_KEYS = (
    "episode_id",
    "parent_scenario_id",
    "split",
    "scene",
    "seed",
    "scan_noise_seed",
    "map",
    "source_simulator",
    "software_revision",
    "model_hashes",
    "decision_period_s",
)


def sanitize_for_json(obj):
    """Recursively convert non-finite floats (NaN, +/-Inf) to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def make_command_stage(
    vx=None,
    wz=None,
    receipt_time=None,
    receipt_mono=None,
    decision_sim_time=None,
    missing=False,
    count_since_prev=0,
):
    """Build one command-stage dict with receipt time, age, and missing flag."""
    if missing or vx is None or wz is None or receipt_time is None:
        return {
            "vx": None,
            "wz": None,
            "receipt_time": None,
            "receipt_mono": None,
            "age": None,
            "missing": True,
            "count_since_prev": int(count_since_prev),
        }
    age = None if decision_sim_time is None else float(decision_sim_time - receipt_time)
    return {
        "vx": float(vx),
        "wz": float(wz),
        "receipt_time": float(receipt_time),
        "receipt_mono": None if receipt_mono is None else float(receipt_mono),
        "age": age,
        "missing": False,
        "count_since_prev": int(count_since_prev),
    }


def classify_command_stages(
    dwa,
    selected,
    nav,
    guarded,
    decision_sim_time,
    chosen_speed_fraction=None,
    stale_threshold_s=0.25,
    pipeline_delay_max_s=0.05,
):
    """Classify DWA -> selected -> reverse_limit -> guard command stages and ambiguity."""
    dwa_s = dwa if dwa is not None else make_command_stage(missing=True)
    sel_s = selected if selected is not None else make_command_stage(missing=True)
    nav_s = nav if nav is not None else make_command_stage(missing=True)
    grd_s = guarded if guarded is not None else make_command_stage(missing=True)

    reasons = []
    for name, stage in (("dwa_proposal", dwa_s), ("reverse_limited_twist", nav_s), ("guarded_cmd_vel", grd_s)):
        if stage["missing"]:
            reasons.append(f"{name}_missing")
        elif stage["age"] is not None and stage["age"] > stale_threshold_s:
            reasons.append(f"{name}_stale({stage['age']:.3f}s)")

    dwa_m = dwa_s.get("receipt_mono")
    nav_m = nav_s.get("receipt_mono")
    grd_m = grd_s.get("receipt_mono")
    if dwa_m is not None and nav_m is not None and dwa_m > nav_m + 1e-6:
        reasons.append("pipeline_order_inverted_dwa_after_nav")
    if nav_m is not None and grd_m is not None and nav_m > grd_m + 1e-6:
        reasons.append("pipeline_order_inverted_nav_after_guard")
    if dwa_m is not None and grd_m is not None and (grd_m - dwa_m) > pipeline_delay_max_s:
        reasons.append(f"pipeline_delay_exceeded({grd_m - dwa_m:.3f}s)")

    match_ambiguous = bool(reasons)
    dwa_stopped = (
        not dwa_s["missing"]
        and abs(dwa_s["vx"]) < 0.02
        and abs(dwa_s["wz"]) < 0.02
    )
    dwa_no_forward = not dwa_s["missing"] and abs(dwa_s["vx"]) < 0.02
    reverse_limit_active = (
        not match_ambiguous
        and dwa_s["vx"] < -1e-4
        and abs(nav_s["vx"] - dwa_s["vx"]) > 1e-3
    )
    guard_intervened = (
        not match_ambiguous
        and (
            abs(grd_s["vx"] - nav_s["vx"]) > 1e-3
            or abs(grd_s["wz"] - nav_s["wz"]) > 1e-3
        )
    )

    proposed_twist = (
        {"vx": sel_s["vx"], "wz": sel_s["wz"], "receipt_time": sel_s["receipt_time"], "missing": False}
        if not sel_s["missing"]
        else {
            "vx": dwa_s["vx"],
            "wz": dwa_s["wz"],
            "receipt_time": dwa_s["receipt_time"],
            "missing": dwa_s["missing"],
        }
    )

    return {
        "dwa_proposal": dwa_s,
        "chosen_speed_fraction": None if chosen_speed_fraction is None else float(chosen_speed_fraction),
        "proposed_twist": proposed_twist,
        "reverse_limited_twist": nav_s,
        "guarded_cmd_vel": grd_s,
        "measured_next_velocity": {
            "vx": None,
            "wz": None,
            "measurement_time": None,
            "missing": True,
        },
        "match_ambiguous": match_ambiguous,
        "exclude_from_action_labels": match_ambiguous,
        "ambiguity_reasons": reasons,
        "dwa_stopped": bool(dwa_stopped),
        "dwa_no_forward": bool(dwa_no_forward),
        "reverse_limit_active": bool(reverse_limit_active),
        "guard_intervened": bool(guard_intervened),
    }


def _validate_episode_meta(meta):
    for key in REQUIRED_EPISODE_META_KEYS:
        if key not in meta:
            raise ValueError(f"episode_meta missing required key: {key!r}")


class EpisodeWriter:
    """Writes one complete episode with separated observations and simulator training labels."""

    def __init__(self, output_dir, episode_meta):
        _validate_episode_meta(episode_meta)
        self.output_dir = os.path.abspath(output_dir)
        self.meta = dict(episode_meta)
        self.meta.setdefault("schema_version", SCHEMA_VERSION)
        self.steps = []
        self.labels = []
        self._last_decision_id = 0
        self._last_sim_time = None
        self._finalized = False

    def append_step(
        self,
        decision_sim_time,
        decision_wall_time,
        observation,
        command_stages,
        outcome,
        sim_label,
    ):
        """Validate and buffer one 0.1 s decision step."""
        if self._finalized:
            raise RuntimeError("Cannot append_step after finalize()")
        sim_t = float(decision_sim_time)
        if not math.isfinite(sim_t):
            raise ValueError(f"Non-finite decision_sim_time: {decision_sim_time!r}")
        if self._last_sim_time is not None and sim_t <= self._last_sim_time:
            raise ValueError(
                f"decision_sim_time must strictly increase: {sim_t} <= {self._last_sim_time}"
            )
        assert_no_ground_truth_in_observation(observation)

        self._last_decision_id += 1
        self._last_sim_time = sim_t
        decision_id = self._last_decision_id

        obs_copy = dict(observation)
        obs_copy.setdefault("observation_timestamp", sim_t)

        step_record = {
            "decision_id": decision_id,
            "decision_sim_time": sim_t,
            "decision_wall_time": float(decision_wall_time),
            "observation": obs_copy,
            "command_stages": dict(command_stages),
            "outcome": dict(outcome),
        }
        label_record = {
            "decision_id": decision_id,
            "decision_sim_time": sim_t,
            "sim_robot_pose": dict(sim_label.get("sim_robot_pose", {})),
            "actors": list(sim_label.get("actors", [])),
            "contact_events": list(sim_label.get("contact_events", [])),
            "future_states": [],
        }
        self.steps.append(step_record)
        self.labels.append(label_record)
        return decision_id

    def finalize(self, goal_result="unknown", terminal_reason="unknown"):
        """Backfill next velocities and future states, then write meta, observations, and labels."""
        if self._finalized:
            return
        self._finalized = True

        n = len(self.steps)
        period = float(self.meta.get("decision_period_s", 0.1))

        # Backfill measured_next_velocity from step k+1's odom observation
        for k in range(n - 1):
            next_obs = self.steps[k + 1]["observation"]
            next_odom = next_obs.get("odom") or {}
            next_meta = (next_obs.get("messages_meta") or {}).get("odom") or {}
            if not next_meta.get("missing", True) and next_odom.get("vx") is not None:
                self.steps[k]["command_stages"]["measured_next_velocity"] = {
                    "vx": float(next_odom["vx"]),
                    "wz": float(next_odom["wz"]),
                    "measurement_time": next_meta.get("acquisition_time"),
                    "missing": False,
                }

        # Populate future_states in the separate label stream
        for k in range(n):
            t0 = self.labels[k]["decision_sim_time"]
            futures = []
            for h in FUTURE_HORIZONS_S:
                idx = k + int(round(h / period))
                if idx < n:
                    lbl = self.labels[idx]
                    futures.append(
                        {
                            "horizon_s": h,
                            "sim_time": lbl["decision_sim_time"],
                            "dt_actual_s": round(lbl["decision_sim_time"] - t0, 4),
                            "sim_robot_pose": lbl["sim_robot_pose"],
                            "actors": lbl["actors"],
                            "contact_events": lbl["contact_events"],
                        }
                    )
            self.labels[k]["future_states"] = futures

        if n > 0:
            self.steps[-1]["outcome"]["goal_result"] = goal_result
            self.steps[-1]["outcome"]["terminal_reason"] = terminal_reason

        self.meta["started_sim_time"] = self.steps[0]["decision_sim_time"] if n else None
        self.meta["ended_sim_time"] = self.steps[-1]["decision_sim_time"] if n else None
        self.meta["num_steps"] = n
        self.meta["goal_result"] = goal_result
        self.meta["terminal_reason"] = terminal_reason

        os.makedirs(self.output_dir, exist_ok=True)
        meta_path = os.path.join(self.output_dir, "episode_meta.json")
        obs_path = os.path.join(self.output_dir, "observations.jsonl")
        lbl_path = os.path.join(self.output_dir, "labels.jsonl")

        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(sanitize_for_json(self.meta), handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")

        with open(obs_path, "w", encoding="utf-8") as handle:
            for step in self.steps:
                handle.write(json.dumps(sanitize_for_json(step), allow_nan=False))
                handle.write("\n")

        with open(lbl_path, "w", encoding="utf-8") as handle:
            for lbl in self.labels:
                handle.write(json.dumps(sanitize_for_json(lbl), allow_nan=False))
                handle.write("\n")
