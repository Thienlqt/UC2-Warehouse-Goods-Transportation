"""Step 3 episode loader, timestamp/leakage verifier, replay iterator, and command tracer."""

from __future__ import annotations

import argparse
import json
import os
import sys

from uc2_learning.data.splits import assert_no_ground_truth_in_observation


def _restore_scan_ranges(step):
    """Restore JSON null scan ranges back to float('inf')."""
    obs = step.get("observation", {})
    scan = obs.get("scan")
    if isinstance(scan, dict) and isinstance(scan.get("ranges"), list):
        scan["ranges"] = [float("inf") if v is None else float(v) for v in scan["ranges"]]
    return step


def load_episode(episode_dir):
    """Load (meta, steps, labels) from an episode directory."""
    episode_dir = os.path.abspath(episode_dir)
    with open(os.path.join(episode_dir, "episode_meta.json"), "r", encoding="utf-8") as handle:
        meta = json.load(handle)

    steps = []
    with open(os.path.join(episode_dir, "observations.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                steps.append(_restore_scan_ranges(json.loads(line)))

    labels = []
    with open(os.path.join(episode_dir, "labels.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                labels.append(json.loads(line))

    return meta, steps, labels


def verify_episode(episode_dir):
    """Verify monotonic timestamps, causality, zero label leakage, and command-stage completeness."""
    meta, steps, labels = load_episode(episode_dir)
    if not steps:
        raise ValueError(f"Episode has 0 steps: {episode_dir}")
    if len(steps) != len(labels):
        raise ValueError(f"Step count ({len(steps)}) != label count ({len(labels)})")

    prev_id = 0
    prev_t = None
    unambiguous = 0
    ambiguous = 0
    dwa_stops = 0
    guard_interventions = 0
    reverse_limits = 0
    traffic_waits = 0
    stalls = 0
    contacts = 0

    map_sequence = None
    for step, label in zip(steps, labels):
        did = step["decision_id"]
        sim_t = float(step["decision_sim_time"])
        if did != prev_id + 1:
            raise ValueError(f"Non-monotonic decision_id: expected {prev_id + 1}, got {did}")
        if label["decision_id"] != did:
            raise ValueError(f"Label decision_id {label['decision_id']} != step {did}")
        if prev_t is not None and sim_t <= prev_t:
            raise ValueError(f"Non-increasing decision_sim_time at step {did}: {sim_t} <= {prev_t}")
        prev_id = did
        prev_t = sim_t

        obs = step["observation"]
        assert_no_ground_truth_in_observation(obs)
        update = obs.get("map_update") or {}
        if "map_sequence" in update:
            if "grid_int8_zlib" in update:
                map_sequence = update["map_sequence"]
            if map_sequence != update["map_sequence"]:
                raise ValueError(f"Missing map snapshot at step {did}")
        if obs.get("full_observation_available"):
            from uc2_learning.data.map_record import decode_ego_map
            from uc2_learning.env.observations import VECTOR_DIM

            if len(obs.get("normalized_features") or []) != VECTOR_DIM:
                raise ValueError(f"Invalid observation vector at step {did}")
            decode_ego_map(update)

        for stream_name, m in (obs.get("messages_meta") or {}).items():
            if not m.get("missing", True):
                acq = m.get("acquisition_time")
                rec = m.get("receipt_time")
                if acq is not None and acq > sim_t + 1e-6:
                    raise ValueError(
                        f"Future acquisition_time in {stream_name} at step {did}: {acq} > {sim_t}"
                    )
                if rec is not None and rec > sim_t + 1e-6:
                    raise ValueError(
                        f"Future receipt_time in {stream_name} at step {did}: {rec} > {sim_t}"
                    )

        cmd = step["command_stages"]
        if cmd.get("match_ambiguous"):
            ambiguous += 1
            if not cmd.get("exclude_from_action_labels"):
                raise ValueError(f"Ambiguous step {did} must have exclude_from_action_labels=True")
        else:
            unambiguous += 1
        if cmd.get("dwa_stopped"):
            dwa_stops += 1
        if cmd.get("guard_intervened"):
            guard_interventions += 1
        if cmd.get("reverse_limit_active"):
            reverse_limits += 1

        out = step.get("outcome", {})
        if out.get("traffic_wait"):
            traffic_waits += 1
        if out.get("stall"):
            stalls += 1
        if out.get("contact"):
            contacts += 1

    # Verify measured_next_velocity back-fill on steps 1..N-1
    if len(steps) >= 2:
        populated = sum(
            1
            for s in steps[:-1]
            if not s["command_stages"]["measured_next_velocity"].get("missing", True)
        )
        if populated == 0:
            raise ValueError("measured_next_velocity was not populated on any step")

    if len(labels) >= 3 and not any(row.get("future_states") for row in labels):
        raise ValueError("future_states not populated in labels.jsonl")

    return {
        "episode_id": meta["episode_id"],
        "schema_version": meta.get("schema_version", "1.0"),
        "navigation_mode": meta.get("navigation_mode", "baseline"),
        "scene": meta["scene"],
        "split": meta["split"],
        "seed": meta["seed"],
        "num_steps": len(steps),
        "duration_s": round(steps[-1]["decision_sim_time"] - steps[0]["decision_sim_time"], 3),
        "goal_result": meta.get("goal_result"),
        "terminal_reason": meta.get("terminal_reason"),
        "unambiguous_steps": unambiguous,
        "ambiguous_steps": ambiguous,
        "dwa_stop_steps": dwa_stops,
        "guard_intervention_steps": guard_interventions,
        "reverse_limit_steps": reverse_limits,
        "traffic_wait_steps": traffic_waits,
        "stall_steps": stalls,
        "contacts": contacts,
    }


def replay_episode(episode_dir):
    """Yield (step, label) in verified timestamp order."""
    verify_episode(episode_dir)
    _, steps, labels = load_episode(episode_dir)
    for step, label in zip(steps, labels):
        yield step, label


def trace_command(step):
    """Extract a structured trace from proposal (DWA or RL) to measured next velocity."""
    cmd = step["command_stages"]
    return {
        "decision_id": step["decision_id"],
        "sim_time": step["decision_sim_time"],
        "navigation_mode": cmd.get("navigation_mode", "baseline"),
        "raw_action": cmd.get("raw_action"),
        "scaled_request": cmd.get("scaled_request"),
        "dwa_proposal": cmd["dwa_proposal"],
        "rl_proposal": cmd.get("rl_proposal"),
        "chosen_speed_fraction": cmd.get("chosen_speed_fraction"),
        "proposed_twist": cmd.get("proposed_twist"),
        "reverse_limited_twist": cmd["reverse_limited_twist"],
        "guarded_cmd_vel": cmd["guarded_cmd_vel"],
        "measured_next_velocity": cmd["measured_next_velocity"],
        "match_ambiguous": cmd["match_ambiguous"],
        "exclude_from_action_labels": cmd["exclude_from_action_labels"],
        "ambiguity_reasons": cmd["ambiguity_reasons"],
        "dwa_stopped": cmd["dwa_stopped"],
        "reverse_limit_active": cmd["reverse_limit_active"],
        "guard_intervened": cmd["guard_intervened"],
    }


def _fmt_vw(stage):
    if stage is None or stage.get("missing", True) or stage.get("vx") is None:
        return "MISSING"
    return f"({stage['vx']:+.3f}, {stage['wz']:+.3f})"


def format_command_trace(step):
    """Return a concise human-readable command trace for one decision."""
    t = trace_command(step)
    frac_str = (
        f" frac={t['chosen_speed_fraction']:.2f}"
        if t["chosen_speed_fraction"] is not None
        else ""
    )
    flags = []
    if t["match_ambiguous"]:
        flags.append("AMBIGUOUS:" + ",".join(t["ambiguity_reasons"]))
    if t["dwa_stopped"] and t["navigation_mode"] != "rl":
        flags.append("DWA_STOP")
    if t["reverse_limit_active"]:
        flags.append("REV_LIMIT")
    if t["guard_intervened"]:
        flags.append("GUARD_INTERVENED")
    flag_str = " [" + " ".join(flags) + "]" if flags else ""
    if t["navigation_mode"] == "rl":
        rl_stage = t["rl_proposal"] or t["proposed_twist"]
        return (
            f"step={t['decision_id']:04d} t={t['sim_time']:.2f}s "
            f"rl={_fmt_vw(rl_stage)} "
            f"guard={_fmt_vw(t['guarded_cmd_vel'])} -> "
            f"next_meas={_fmt_vw(t['measured_next_velocity'])}{flag_str}"
        )
    return (
        f"step={t['decision_id']:04d} t={t['sim_time']:.2f}s "
        f"dwa={_fmt_vw(t['dwa_proposal'])}{frac_str} "
        f"rev={_fmt_vw(t['reverse_limited_twist'])} "
        f"guard={_fmt_vw(t['guarded_cmd_vel'])} -> "
        f"next_meas={_fmt_vw(t['measured_next_velocity'])}{flag_str}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify and replay a recorded Step 3 episode.")
    parser.add_argument("episode_dir", help="Directory containing episode_meta.json, observations.jsonl, labels.jsonl")
    parser.add_argument("--trace-step", type=int, default=0, help="Print full JSON trace for this decision_id")
    parser.add_argument("--show-samples", type=int, default=5, help="Print N sample command traces across the episode")
    args = parser.parse_args(argv)

    summary = verify_episode(args.episode_dir)
    print("EPISODE VERIFIED:")
    print(json.dumps(summary, indent=2, sort_keys=True))

    steps_list = [step for step, _ in replay_episode(args.episode_dir)]
    if args.trace_step > 0:
        matches = [s for s in steps_list if s["decision_id"] == args.trace_step]
        if not matches:
            print(f"ERROR: decision_id {args.trace_step} not found", file=sys.stderr)
            return 1
        print("\nTRACE STEP:")
        print(json.dumps(trace_command(matches[0]), indent=2, sort_keys=True))

    if args.show_samples > 0 and steps_list:
        # Pick representative non-trivial steps first (moving, guard, stop), else evenly spaced
        moving = [s for s in steps_list if not s["command_stages"]["dwa_stopped"] and not s["command_stages"]["match_ambiguous"]]
        pool = moving if moving else steps_list
        count = min(args.show_samples, len(pool))
        indices = sorted({int(i * (len(pool) - 1) / max(1, count - 1)) for i in range(count)})
        print(f"\nCOMMAND TRACES ({len(indices)} samples):")
        for idx in indices:
            print(" ", format_command_trace(pool[idx]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
