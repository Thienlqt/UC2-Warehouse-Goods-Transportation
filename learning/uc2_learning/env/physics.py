"""Unicycle physics with first-order motor lag and synthetic scan-based tracker (Step 8)."""

from __future__ import annotations

import math

import numpy as np

from uc2_learning.env.geometry import (
    DT_PHYSICS,
    LAG,
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    Track,
    scan_points,
)


def step_unicycle(x, y, yaw, v, w, cmd_v, cmd_w, dt=DT_PHYSICS, lag=LAG, *,
                  angular_lag=None, linear_gain=1.0, angular_gain=1.0):
    """Advance unicycle state by one physics tick with first-order motor lag."""
    a = min(1.0, dt / lag) if lag > 0.0 else 1.0
    b = a if angular_lag is None else min(1.0, dt / angular_lag)
    v_new = v + a * (linear_gain * cmd_v - v)
    w_new = w + b * (angular_gain * cmd_w - w)
    x_new = x + v_new * math.cos(yaw) * dt
    y_new = y + v_new * math.sin(yaw) * dt
    yaw_new = yaw + w_new * dt
    return x_new, y_new, yaw_new, v_new, w_new


class SyntheticTracker:
    """Produces persistent-ID odom-frame Track objects for movers visible in the scan."""

    def __init__(self, max_misses=3, vel_noise=0.0, hit_margin=0.20, min_hits_visible=1):
        self.max_misses = int(max_misses)
        self.vel_noise = float(vel_noise)
        self.hit_margin = float(hit_margin)
        self.min_hits_visible = int(min_hits_visible)
        self._actor_to_id = {}
        self._misses = {}
        self._hits = {}
        self._next_id = 1

    def reset(self):
        """Clear all track IDs, hit/miss counters, and history."""
        self._actor_to_id.clear()
        self._misses.clear()
        self._hits.clear()
        self._next_id = 1

    def update(
        self,
        robot_x,
        robot_y,
        robot_yaw,
        scan_ranges,
        movers,
        mover_velocities,
        rng=None,
        angle_min=0.0,
        angle_increment=math.radians(1),
        range_min=SCAN_RANGE_MIN,
        range_max=SCAN_RANGE_MAX,
    ):
        """Match current scan points to movers and return list of (track_id, Track_in_odom)."""
        if not movers:
            for k in list(self._misses.keys()):
                self._misses[k] += 1
                if self._misses[k] > self.max_misses:
                    self._actor_to_id.pop(k, None)
                    self._misses.pop(k, None)
                    self._hits.pop(k, None)
            return []

        pts_base = scan_points(scan_ranges, angle_min, angle_increment, range_min, range_max)
        if len(pts_base):
            c, s = math.cos(robot_yaw), math.sin(robot_yaw)
            pts_odom = np.column_stack(
                (
                    robot_x + c * pts_base[:, 0] - s * pts_base[:, 1],
                    robot_y + s * pts_base[:, 0] + c * pts_base[:, 1],
                )
            )
        else:
            pts_odom = np.zeros((0, 2), dtype=np.float64)

        out = []
        seen_keys = set()
        for idx, (box, (vx, vy)) in enumerate(zip(movers, mover_velocities)):
            cx, cy, hx, hy = box[:4]
            if len(pts_odom):
                dx = np.maximum(np.abs(pts_odom[:, 0] - cx) - hx, 0.0)
                dy = np.maximum(np.abs(pts_odom[:, 1] - cy) - hy, 0.0)
                dist = np.hypot(dx, dy)
                n_hits = int(np.count_nonzero(dist <= self.hit_margin))
            else:
                n_hits = 0

            key = idx
            if n_hits >= self.min_hits_visible:
                seen_keys.add(key)
                if key not in self._actor_to_id:
                    self._actor_to_id[key] = str(self._next_id)
                    self._next_id += 1
                    self._hits[key] = 0
                self._hits[key] += 1
                self._misses[key] = 0

                nvx, nvy = float(vx), float(vy)
                if self.vel_noise > 0.0 and rng is not None:
                    if hasattr(rng, "gauss"):
                        nvx += rng.gauss(0.0, self.vel_noise)
                        nvy += rng.gauss(0.0, self.vel_noise)
                    else:
                        nvx += float(rng.normal(0.0, self.vel_noise))
                        nvy += float(rng.normal(0.0, self.vel_noise))

                # Confirmed velocity after >=2 hits (matching Tracker in tracking.py)
                confirmed_vx, confirmed_vy = (nvx, nvy) if self._hits[key] >= 2 else (0.0, 0.0)
                conf = min(1.0, 0.4 * min(1.0, n_hits / 10.0) + 0.2 + 0.4 * min(1.0, self._hits[key] / 5.0))
                tr = Track(
                    x=float(cx),
                    y=float(cy),
                    yaw=0.0,
                    length=float(2.0 * hx),
                    width=float(2.0 * hy),
                    vx=confirmed_vx,
                    vy=confirmed_vy,
                    label="obstacle",
                    score=round(conf, 3),
                )
                out.append((self._actor_to_id[key], tr))

        for key in list(self._actor_to_id.keys()):
            if key not in seen_keys:
                self._misses[key] = self._misses.get(key, 0) + 1
                if self._misses[key] > self.max_misses:
                    self._actor_to_id.pop(key, None)
                    self._misses.pop(key, None)
                    self._hits.pop(key, None)

        return out
