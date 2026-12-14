"""Step 4 baseline ROS benchmark aggregator and report generator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import statistics


def load_jsonl(path):
    """Load non-empty JSON lines from a JSONL file."""
    records = []
    if not path or not os.path.isfile(path):
        return records
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _safe_min(values):
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(min(clean), 3) if clean else None


def _safe_max(values):
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(max(clean), 3) if clean else None


def _safe_mean(values):
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(sum(clean) / len(clean), 2) if clean else None


def _safe_median(values):
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(statistics.median(clean), 2) if clean else None


def summarize_scene_trials(trials):
    """Aggregate per-scene metrics preserving crashes and timeouts in the denominator."""
    total = len(trials)
    reached = sum(1 for r in trials if r.get("ok"))
    crashes = sum(1 for r in trials if r.get("crashed"))
    timeouts = sum(1 for r in trials if r.get("timed_out"))
    contacts = sum(
        1
        for r in trials
        if r.get("clearance") is not None and float(r["clearance"]) <= 0.0
    )
    ok_times = [r.get("time") for r in trials if r.get("ok")]
    all_times = [r.get("time") for r in trials]

    causes_all = {}
    causes_over_3s = {}
    stall_samples_total = 0
    stall_samples_dwa_zero = 0
    for r in trials:
        sc = r.get("stall_causes") or {}
        for k, v in (sc.get("causes_all") or {}).items():
            causes_all[k] = causes_all.get(k, 0) + int(v)
        for k, v in (sc.get("causes_over_3s") or {}).items():
            causes_over_3s[k] = causes_over_3s.get(k, 0) + int(v)
        for iv in sc.get("intervals") or []:
            n_s = int(iv.get("samples", 0))
            stall_samples_total += n_s
            stall_samples_dwa_zero += int(iv.get("dwa_zero_samples", 0))

    total_guard_steps = sum(int(r.get("guard_intervention_steps", 0)) for r in trials)
    total_rev_steps = sum(int(r.get("reverse_limit_steps", 0)) for r in trials)
    total_sim_min = sum(float(r.get("time") or 0.0) for r in trials) / 60.0

    return {
        "total_runs": total,
        "reached": reached,
        "crashes": crashes,
        "timeouts": timeouts,
        "contacts": contacts,
        "mean_time_all_s": _safe_mean(all_times),
        "mean_time_ok_s": _safe_mean(ok_times),
        "median_time_ok_s": _safe_median(ok_times),
        "max_time_s": _safe_max(all_times),
        "runs_with_stall_over_3s": sum(
            1 for r in trials if int(r.get("stalls_over_3s") or 0) > 0
        ),
        "total_stalls_over_3s": sum(int(r.get("stalls_over_3s") or 0) for r in trials),
        "max_longest_stall_s": _safe_max([r.get("longest_stall") for r in trials]),
        "mean_wait_total_s": _safe_mean([r.get("wait_total") for r in trials]),
        "max_wait_longest_s": _safe_max([r.get("wait_longest") for r in trials]),
        "min_clearance_m": _safe_min([r.get("clearance") for r in trials]),
        "min_mover_clearance_m": _safe_min([r.get("mover_clearance") for r in trials]),
        "empty_plan_total": sum(int(r.get("empty_plan", 0)) for r in trials),
        "no_path_total": sum(int(r.get("no_path", 0)) for r in trials),
        "recoveries_total": sum(int(r.get("recoveries", 0)) for r in trials),
        "tf_failures_total": sum(int(r.get("tf_failures", 0)) for r in trials),
        "reverse_limit_steps_total": total_rev_steps,
        "guard_intervention_steps_total": total_guard_steps,
        "guard_interventions_per_min": (
            round(total_guard_steps / total_sim_min, 2) if total_sim_min > 0.0 else 0.0
        ),
        "stall_causes_all": causes_all,
        "stall_causes_over_3s": causes_over_3s,
        "dwa_zero_fraction_during_stalls": (
            round(stall_samples_dwa_zero / stall_samples_total, 3)
            if stall_samples_total > 0
            else None
        ),
    }


def _group_by_scene(trials):
    by_scene = {}
    for r in trials:
        by_scene.setdefault(r["scene"], []).append(r)
    return {scene: summarize_scene_trials(items) for scene, items in by_scene.items()}


def _pick_first(all_trials, key, predicate):
    for r in all_trials:
        ev = (r.get("example_events") or {}).get(key)
        if ev is not None and predicate(r, ev):
            out = dict(ev)
            if key == "stall_over_3s":
                out["scene"] = r.get("scene")
                out["seed"] = r.get("seed")
            return out
    return None


def _pick_examples(all_trials):
    examples = {}
    tw = (
        _pick_first(all_trials, "traffic_wait", lambda r, _: r.get("scene") == "busy" and (r.get("wait_longest") or 0.0) >= 1.0)
        or _pick_first(all_trials, "traffic_wait", lambda r, _: (r.get("wait_longest") or 0.0) >= 1.0)
        or _pick_first(all_trials, "traffic_wait", lambda _r, _e: True)
    )
    if tw is not None:
        examples["traffic_wait"] = tw

    ds = (
        _pick_first(all_trials, "dwa_stop", lambda _r, ev: float(ev.get("sim_elapsed_s") or 0.0) >= 1.0)
        or _pick_first(all_trials, "dwa_stop", lambda _r, _e: True)
    )
    if ds is not None:
        examples["dwa_stop"] = ds

    gi = (
        _pick_first(
            all_trials,
            "guard_intervention",
            lambda _r, ev: (
                abs(float((ev.get("guarded_cmd") or {}).get("vx", 1.0))) < 1e-6
                and abs(float((ev.get("guarded_cmd") or {}).get("wz", 1.0))) < 1e-6
            ),
        )
        or _pick_first(all_trials, "guard_intervention", lambda _r, _e: True)
    )
    if gi is not None:
        examples["guard_intervention"] = gi

    st = _pick_first(all_trials, "stall_over_3s", lambda _r, _e: True)
    if st is not None:
        examples["stall_over_3s"] = st
    return examples


def _aggregate_stall_causes(trials):
    causes_all = {}
    causes_over_3s = {}
    total_samples = 0
    dwa_zero_samples = 0
    dwa_turn_samples = 0
    guard_samples = 0
    rev_samples = 0
    for r in trials:
        sc = r.get("stall_causes") or {}
        for k, v in (sc.get("causes_all") or {}).items():
            causes_all[k] = causes_all.get(k, 0) + int(v)
        for k, v in (sc.get("causes_over_3s") or {}).items():
            causes_over_3s[k] = causes_over_3s.get(k, 0) + int(v)
        for iv in sc.get("intervals") or []:
            total_samples += int(iv.get("samples", 0))
            dwa_zero_samples += int(iv.get("dwa_zero_samples", 0))
            dwa_turn_samples += int(iv.get("dwa_turn_samples", 0))
            guard_samples += int(iv.get("guard_samples", 0))
            rev_samples += int(iv.get("reverse_limit_samples", 0))
    dwa_zero_frac = round(dwa_zero_samples / total_samples, 3) if total_samples > 0 else None
    return {
        "causes_all": causes_all,
        "causes_over_3s": causes_over_3s,
        "total_stall_samples": total_samples,
        "dwa_zero_samples": dwa_zero_samples,
        "dwa_turn_samples": dwa_turn_samples,
        "guard_samples": guard_samples,
        "reverse_limit_samples": rev_samples,
        "dwa_zero_fraction": dwa_zero_frac,
        "dwa_already_zero_most_stalls": (
            dwa_zero_frac is not None and dwa_zero_frac >= 0.5
        ),
    }


def build_benchmark_report(known_map_trials, slam_trials):
    """Build structured Step 4 report keeping known-map and live SLAM runs separate."""
    known_scenes = _group_by_scene(known_map_trials)
    slam_scenes = _group_by_scene(slam_trials)
    stall_summary = _aggregate_stall_causes(known_map_trials)
    examples = _pick_examples(known_map_trials + slam_trials)

    busy = known_scenes.get("busy")
    published_comparison = {
        "published_busy_oct_2026": {
            "reached": "15/15",
            "mean_time_s": 119.0,
            "runs_with_stall_over_3s": 4,
            "min_mover_clearance_m": 0.19,
        },
        "measured_busy": busy,
    }

    difficult_situations = {
        "stall_or_no_path_scenes": {
            s: {
                "runs_with_stall_over_3s": m["runs_with_stall_over_3s"],
                "max_longest_stall_s": m["max_longest_stall_s"],
                "no_path_total": m["no_path_total"],
            }
            for s, m in known_scenes.items()
            if m["runs_with_stall_over_3s"] > 0 or m["no_path_total"] > 0
        },
        "reversing_scenes": {
            s: {"reverse_limit_steps_total": m["reverse_limit_steps_total"]}
            for s, m in known_scenes.items()
            if m["reverse_limit_steps_total"] > 0
        },
        "guard_intervention_scenes": {
            s: {
                "guard_intervention_steps_total": m["guard_intervention_steps_total"],
                "guard_interventions_per_min": m["guard_interventions_per_min"],
            }
            for s, m in known_scenes.items()
            if m["guard_intervention_steps_total"] > 0
        },
        "contact_cases": {
            s: {"contacts": m["contacts"], "min_clearance_m": m["min_clearance_m"]}
            for s, m in known_scenes.items()
            if m["contacts"] > 0
        },
        "localization_failures_slam": slam_scenes,
    }

    return {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "known_map_total_trials": len(known_map_trials),
        "slam_total_trials": len(slam_trials),
        "known_map_by_scene": known_scenes,
        "slam_by_scene": slam_scenes,
        "stall_classification_known_map": stall_summary,
        "difficult_situations": difficult_situations,
        "example_events": examples,
        "published_comparison": published_comparison,
    }


def _fmt(val, suffix=""):
    if val is None:
        return "—"
    return f"{val}{suffix}"


def render_markdown_report(report):
    """Render a human-readable Markdown summary of the Step 4 benchmark."""
    lines = [
        "# Step 4 Local ROS Benchmark Report",
        "",
        f"Generated: `{report['created_utc']}`",
        "",
        "## Known-Map Trials (Core, Busy, Stress)",
        "",
        "| Scene | Reached | Crashes | Timeouts | Mean all (s) | Mean ok (s) | Max (s) | Stalls > 3s (runs) | Max stall (s) | Min clear (m) | Min movers (m) | Rev steps | Guard / min | Empty plan | No path | Recoveries | TF fail |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, s in report["known_map_by_scene"].items():
        lines.append(
            f"| `{scene}` | {s['reached']}/{s['total_runs']} | {s['crashes']} | {s['timeouts']} | "
            f"{_fmt(s['mean_time_all_s'])} | {_fmt(s['mean_time_ok_s'])} | {_fmt(s['max_time_s'])} | "
            f"{s['runs_with_stall_over_3s']} | {_fmt(s['max_longest_stall_s'])} | "
            f"{_fmt(s['min_clearance_m'])} | {_fmt(s['min_mover_clearance_m'])} | "
            f"{s['reverse_limit_steps_total']} | {s['guard_interventions_per_min']} | "
            f"{s['empty_plan_total']} | {s['no_path_total']} | "
            f"{s['recoveries_total']} | {s['tf_failures_total']} |"
        )

    lines += [
        "",
        "## Live SLAM Trials (`busy --slam`, Separate)",
        "",
        "| Scene | Reached | Crashes | Timeouts | Mean all (s) | Mean ok (s) | Max (s) | Stalls > 3s (runs) | Max stall (s) | Min clear (m) | Rev steps | Empty plan | No path | Recoveries | TF fail |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, s in report["slam_by_scene"].items():
        lines.append(
            f"| `{scene}` | {s['reached']}/{s['total_runs']} | {s['crashes']} | {s['timeouts']} | "
            f"{_fmt(s['mean_time_all_s'])} | {_fmt(s['mean_time_ok_s'])} | {_fmt(s['max_time_s'])} | "
            f"{s['runs_with_stall_over_3s']} | {_fmt(s['max_longest_stall_s'])} | "
            f"{_fmt(s['min_clearance_m'])} | {s['reverse_limit_steps_total']} | "
            f"{s['empty_plan_total']} | {s['no_path_total']} | "
            f"{s['recoveries_total']} | {s['tf_failures_total']} |"
        )

    sc = report["stall_classification_known_map"]
    pub = report["published_comparison"]["published_busy_oct_2026"]
    meas_busy = report["published_comparison"].get("measured_busy")
    ds = report.get("difficult_situations", {})
    lines += [
        "",
        "## Difficult Situations & Baseline Comparison (Known-Map + SLAM)",
        "",
        f"- Total non-traffic stall samples: `{sc['total_stall_samples']}`",
        f"- DWA zero `(vx=0, wz=0)` samples during stalls: `{sc['dwa_zero_samples']}` (fraction: `{_fmt(sc['dwa_zero_fraction'])}`)",
        f"- DWA turn-in-place samples during stalls: `{sc['dwa_turn_samples']}`",
        f"- Reverse-limit samples during stalls: `{sc['reverse_limit_samples']}`",
        f"- Guard intervention samples during stalls: `{sc['guard_samples']}`",
        f"- Stall interval causes (all): `{json.dumps(sc['causes_all'], sort_keys=True)}`",
        f"- Stall interval causes (> 3 s): `{json.dumps(sc['causes_over_3s'], sort_keys=True)}`",
        f"- Reversing scenes: `{json.dumps(ds.get('reversing_scenes', {}), sort_keys=True)}`",
        f"- Guard intervention scenes: `{json.dumps(ds.get('guard_intervention_scenes', {}), sort_keys=True)}`",
        f"- Contact stress cases retained: `{json.dumps(ds.get('contact_cases', {}), sort_keys=True)}`",
        f"- Published `busy` baseline (Oct 2026): `{pub['reached']}`, mean `{pub['mean_time_s']} s`, `{pub['runs_with_stall_over_3s']}` stalls > 3 s, min mover clearance `{pub['min_mover_clearance_m']} m`.",
    ]
    if meas_busy:
        lines.append(
            f"- Measured `busy` (known map): `{meas_busy['reached']}/{meas_busy['total_runs']}`, "
            f"mean `{_fmt(meas_busy['mean_time_all_s'])} s`, `{meas_busy['runs_with_stall_over_3s']}` stalls > 3 s, "
            f"min mover clearance `{_fmt(meas_busy['min_mover_clearance_m'])} m`."
        )
    lines += [
        "",
        "## Identified Example Events",
        "",
    ]
    for label, key in (
        ("Traffic wait", "traffic_wait"),
        ("DWA stop", "dwa_stop"),
        ("Guard intervention", "guard_intervention"),
        ("Stall > 3 s", "stall_over_3s"),
    ):
        ev = report["example_events"].get(key)
        if ev is None:
            lines.append(f"- **{label}:** not observed")
        else:
            lines.append(f"- **{label}:** `{json.dumps(ev, sort_keys=True)}`")

    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate Step 4 JSONL trial logs into a baseline report.")
    parser.add_argument("--known-map", nargs="+", required=True, help="JSONL files for known-map trials")
    parser.add_argument("--slam", nargs="*", default=[], help="JSONL files for live SLAM trials")
    parser.add_argument("--out-json", required=True, help="Output JSON report path")
    parser.add_argument("--out-md", required=True, help="Output Markdown report path")
    args = parser.parse_args(argv)

    known_trials = []
    for p in args.known_map:
        known_trials.extend(load_jsonl(p))
    slam_trials = []
    for p in args.slam:
        slam_trials.extend(load_jsonl(p))

    report = build_benchmark_report(known_trials, slam_trials)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as handle:
        handle.write(render_markdown_report(report))

    print(f"Wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
