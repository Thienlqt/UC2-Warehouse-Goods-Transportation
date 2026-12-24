"""Shared A* global-path lookahead helper for A* + PPO training and Unity ROS inference."""

from __future__ import annotations

import math

from uc2_learning.env.geometry import RADIUS
from uc2_learning.env.reference_controller import astar_path

PLAN_LOOKAHEAD_M = 2.0
APEX_LOOKAHEAD_M = 1.6
PLAN_INFLATION_M = 0.35
TIGHT_INFLATION_M = 0.255
DETOUR_RATIO_LIMIT = 1.35


def path_length(path_xy):
    if not path_xy or len(path_xy) < 2:
        return 0.0
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(path_xy, path_xy[1:])
    )


def compute_astar_plan(occ_map, start_xy, goal_xy, inflation_radius=PLAN_INFLATION_M):
    """Compute an 8-connected A* path [(x, y), ...] with smart tight-gap fallback.

    Plans with comfortable clearance (`inflation_radius`) and with tight clearance
    (`TIGHT_INFLATION_M` / `RADIUS`). Uses the tight path whenever the wider inflation
    either fails or forces an absurd detour (> 1.35x longer, e.g. backing out of a tight aisle).
    """
    if occ_map is None:
        return []
    safe_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=inflation_radius)
    if inflation_radius <= RADIUS:
        return safe_path

    tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=TIGHT_INFLATION_M)
    if not tight_path:
        tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=RADIUS)
    if not tight_path and not safe_path:
        # Tight-bay escape fallback (matches WarehouseEnv smooth_progress 0.15 m footprint)
        tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=0.15)

    if not safe_path:
        return tight_path
    if tight_path:
        safe_len = path_length(safe_path)
        tight_len = path_length(tight_path)
        if tight_len > 0.0 and safe_len > DETOUR_RATIO_LIMIT * tight_len:
            return tight_path
    return safe_path


def path_is_blocked(occ_map, path_xy, pose_xy, inflation_radius=RADIUS, horizon_m=3.0):
    """True when any cell along the upcoming `horizon_m` of `path_xy` is now occupied."""
    if occ_map is None or not path_xy:
        return False
    blocked = occ_map.inflated_obstacles(inflation_radius)
    rx, ry = pose_xy
    best_i = min(range(len(path_xy)), key=lambda i: math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry))
    acc = 0.0
    for i in range(best_i, len(path_xy)):
        if i > best_i:
            acc += math.hypot(path_xy[i][0] - path_xy[i - 1][0], path_xy[i][1] - path_xy[i - 1][1])
            if acc > horizon_m:
                break
        ix, iy = occ_map.world_to_cell(path_xy[i][0], path_xy[i][1])
        if occ_map.in_bounds(ix, iy) and blocked[iy, ix]:
            return True
    return False


def plan_lookahead_pose(path_xy, robot_pose, goal_pose, lookahead=PLAN_LOOKAHEAD_M):
    """Return a moving (wx, wy, wyaw) carrot `lookahead` m ahead along `path_xy`, or `goal_pose`."""
    rx, ry, _ryaw = robot_pose
    gx, gy, gyaw = goal_pose
    if not path_xy or math.hypot(gx - rx, gy - ry) <= lookahead:
        return (float(gx), float(gy), float(gyaw))

    best_i = min(range(len(path_xy)), key=lambda i: math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry))
    acc = 0.0
    for i in range(best_i, len(path_xy) - 1):
        x0, y0 = path_xy[i]
        x1, y1 = path_xy[i + 1]
        acc += math.hypot(x1 - x0, y1 - y0)
        if acc >= lookahead:
            nx, ny = path_xy[min(i + 2, len(path_xy) - 1)]
            dx, dy = (nx - x1, ny - y1) if math.hypot(nx - x1, ny - y1) > 1e-6 else (x1 - rx, y1 - ry)
            wyaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else gyaw
            return (float(x1), float(y1), float(wyaw))
    return (float(gx), float(gy), float(gyaw))


def min_distance_to_path(path_xy, xy):
    if not path_xy:
        return float("inf")
    rx, ry = xy
    return min(math.hypot(px - rx, py - ry) for px, py in path_xy)
