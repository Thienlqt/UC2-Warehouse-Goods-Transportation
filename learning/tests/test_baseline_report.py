"""Unit tests for Step 4 stall classification and baseline benchmark aggregation."""

import os
import sys

import pytest

SCENARIO_TEST_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "catkin_ws", "src", "unity_slam_example", "test")
)
if SCENARIO_TEST_DIR not in sys.path:
    sys.path.insert(0, SCENARIO_TEST_DIR)

from scenarios import classify_stalls  # noqa: E402
from uc2_learning.evaluation.baseline_report import (  # noqa: E402
    build_benchmark_report,
    render_markdown_report,
    summarize_scene_trials,
)


def test_classify_stalls_dwa_zero_vs_guard():
    goal = (10.0, 0.0)
    # 0..1s moving, 1..5s stalled (DWA zero), 5..7s stalled (guard intervention), 7..8s moving
    trace = []
    cmd_trace = []
    x = 0.0
    for k in range(80):
        t = k * 0.1
        if k < 10 or k >= 70:
            v = 0.2
            x += v * 0.1
            cmd_trace.append({"dwa_vx": 0.2, "dwa_wz": 0.0, "nav_vx": 0.2, "nav_wz": 0.0, "grd_vx": 0.2, "grd_wz": 0.0, "ambiguous": False})
        elif k < 50:
            v = 0.0
            cmd_trace.append({"dwa_vx": 0.0, "dwa_wz": 0.0, "nav_vx": 0.0, "nav_wz": 0.0, "grd_vx": 0.0, "grd_wz": 0.0, "ambiguous": False})
        else:
            v = 0.0
            cmd_trace.append({"dwa_vx": 0.15, "dwa_wz": 0.0, "nav_vx": 0.15, "nav_wz": 0.0, "grd_vx": 0.0, "grd_wz": 0.0, "ambiguous": False})
        trace.append((t, x, 0.0, v, False))

    res = classify_stalls(trace, cmd_trace, goal)
    assert res["total_stalls"] == 1
    assert res["stalls_over_3s"] == 1
    # 40 of 60 stall samples are dwa_zero (0.667), 20 are guard -> mixed (below 0.7 threshold)
    assert res["intervals"][0]["dwa_zero_samples"] == 40
    assert res["intervals"][0]["guard_samples"] == 20
    assert res["dwa_zero_fraction_during_stalls"] == pytest.approx(40 / 60, abs=0.01)


def test_baseline_report_preserves_failures_in_denominator_and_separates_slam():
    known = [
        {
            "scene": "busy",
            "seed": 0,
            "ok": True,
            "crashed": False,
            "timed_out": False,
            "time": 100.0,
            "stalls_over_3s": 0,
            "longest_stall": 1.0,
            "wait_total": 2.0,
            "wait_longest": 2.0,
            "clearance": 0.3,
            "mover_clearance": 0.3,
            "empty_plan": 0,
            "no_path": 0,
            "recoveries": 0,
            "tf_failures": 0,
            "reverse_limit_steps": 3,
            "guard_intervention_steps": 5,
            "stall_causes": {"causes_all": {"dwa_zero": 1}, "causes_over_3s": {}, "intervals": [{"samples": 10, "dwa_zero_samples": 10, "dwa_turn_samples": 0, "guard_samples": 0, "reverse_limit_samples": 0}]},
            "example_events": {
                "traffic_wait": {"scene": "busy", "seed": 0, "sim_elapsed_s": 5.0},
                "dwa_stop": {"scene": "busy", "seed": 0, "sim_elapsed_s": 0.1},
                "guard_intervention": {"scene": "busy", "seed": 0, "guarded_cmd": {"vx": 0.1, "wz": 0.0}},
            },
        },
        {
            "scene": "busy",
            "seed": 1,
            "ok": False,
            "crashed": False,
            "timed_out": True,
            "time": 240.0,
            "stalls_over_3s": 1,
            "longest_stall": 5.0,
            "wait_total": 0.0,
            "wait_longest": 0.0,
            "clearance": 0.25,
            "mover_clearance": 0.25,
            "empty_plan": 2,
            "no_path": 1,
            "recoveries": 1,
            "tf_failures": 0,
            "reverse_limit_steps": 0,
            "guard_intervention_steps": 1,
            "stall_causes": {"causes_all": {"dwa_zero": 1}, "causes_over_3s": {"dwa_zero": 1}, "intervals": [{"samples": 50, "dwa_zero_samples": 45, "dwa_turn_samples": 0, "guard_samples": 5, "reverse_limit_samples": 0}]},
            "example_events": {
                "dwa_stop": {"scene": "busy", "seed": 1, "sim_elapsed_s": 12.0},
                "guard_intervention": {"scene": "busy", "seed": 1, "guarded_cmd": {"vx": 0.0, "wz": 0.0}},
            },
        },
    ]
    slam = [
        {
            "scene": "busy",
            "seed": 0,
            "ok": False,
            "crashed": True,
            "timed_out": False,
            "time": 0.0,
            "stalls_over_3s": 0,
            "longest_stall": None,
            "wait_total": None,
            "wait_longest": None,
            "clearance": None,
            "mover_clearance": None,
            "empty_plan": 10,
            "no_path": 0,
            "recoveries": 0,
            "tf_failures": 3,
            "reverse_limit_steps": 0,
            "guard_intervention_steps": 0,
            "stall_causes": {},
            "example_events": {},
        }
    ]

    summary = summarize_scene_trials(known)
    assert summary["reached"] == 1
    assert summary["total_runs"] == 2
    assert summary["timeouts"] == 1
    assert summary["reverse_limit_steps_total"] == 3
    assert summary["mean_time_all_s"] == pytest.approx(170.0)
    assert summary["mean_time_ok_s"] == pytest.approx(100.0)

    report = build_benchmark_report(known, slam)
    assert report["known_map_total_trials"] == 2
    assert report["slam_total_trials"] == 1
    assert report["slam_by_scene"]["busy"]["crashes"] == 1
    assert report["stall_classification_known_map"]["dwa_already_zero_most_stalls"] is True
    assert "busy" in report["difficult_situations"]["reversing_scenes"]
    assert set(report["example_events"]) >= {"traffic_wait", "dwa_stop", "guard_intervention"}
    assert report["example_events"]["dwa_stop"]["sim_elapsed_s"] == 12.0
    assert report["example_events"]["guard_intervention"]["guarded_cmd"] == {"vx": 0.0, "wz": 0.0}
    md = render_markdown_report(report)
    assert "Live SLAM Trials" in md
    assert "Difficult Situations" in md
