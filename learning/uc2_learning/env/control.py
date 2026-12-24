"""Continuous action scaling, validation, and cmd_vel_guard wrapper (Step 10, pure Python + NumPy)."""

from __future__ import annotations

import math

import numpy as np

from uc2_learning.env.geometry import (
    RADIUS,
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    guard_twist,
    scan_points,
)
from uc2_learning.limits import MAX_VEL_THETA, MAX_VEL_X, MIN_VEL_X


def scale_action(
    action,
    max_vel_x=MAX_VEL_X,
    min_vel_x=MIN_VEL_X,
    max_vel_theta=MAX_VEL_THETA,
    deadband=0.0,
):
    """Clip and scale normalized [drive, turn] in [-1, 1]^2 to physical (v, w)."""
    arr = np.asarray(action, dtype=np.float32)
    if arr.shape != (2,):
        raise ValueError(f"Expected action shape (2,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite action values: {arr.tolist()}")

    clipped = np.clip(arr, -1.0, 1.0).astype(np.float32)
    drive = float(clipped[0])
    turn = float(clipped[1])

    if deadband > 0.0:
        if abs(drive) < deadband:
            drive = 0.0
        if abs(turn) < deadband:
            turn = 0.0

    v = drive * (float(max_vel_x) if drive >= 0.0 else abs(float(min_vel_x)))
    w = turn * float(max_vel_theta)
    return float(v), float(w), clipped


def safe_scale_action(
    action,
    max_vel_x=MAX_VEL_X,
    min_vel_x=MIN_VEL_X,
    max_vel_theta=MAX_VEL_THETA,
    deadband=0.0,
):
    """Like scale_action, returning (0, 0, zeros, False, reason) on invalid input."""
    try:
        v, w, clipped = scale_action(
            action,
            max_vel_x=max_vel_x,
            min_vel_x=min_vel_x,
            max_vel_theta=max_vel_theta,
            deadband=deadband,
        )
        return v, w, clipped, True, ""
    except (TypeError, ValueError, OverflowError) as exc:
        return 0.0, 0.0, np.zeros(2, dtype=np.float32), False, str(exc)


def apply_guard(
    v_req,
    w_req,
    scan_ranges,
    angle_min=0.0,
    angle_increment=math.radians(1),
    range_min=SCAN_RANGE_MIN,
    range_max=SCAN_RANGE_MAX,
    moving_tracks_base=(),
    radius=RADIUS,
    horizon=1.2,
    step=0.1,
    min_points=6,
    cancelled=False,
    watchdog_expired=False,
    scan_offset_x=0.0,
):
    """Apply cmd_vel_guard calculations (with optional manual cancellation or watchdog stop)."""
    if cancelled:
        return 0.0, 0.0, True, "cancelled"
    if watchdog_expired:
        return 0.0, 0.0, True, "watchdog"

    pts = scan_points(scan_ranges, angle_min, angle_increment, range_min, range_max, x=scan_offset_x)
    v_grd, w_grd = guard_twist(
        float(v_req),
        float(w_req),
        pts,
        radius=float(radius),
        horizon=float(horizon),
        step=float(step),
        min_points=int(min_points),
        movers=moving_tracks_base,
    )
    intervened = (abs(v_grd - float(v_req)) > 1e-6) or (abs(w_grd - float(w_req)) > 1e-6)
    reason = "guard_limit" if intervened else ""
    return float(v_grd), float(w_grd), bool(intervened), reason
